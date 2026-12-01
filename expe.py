"""Small-scale experiment: does step-level verification pay off for an LLM agent?

Task: keep a running total over a sequence of invoices, one invoice per step.
Each step the agent must output the invoice amount and the new running total.
The ground truth is known exactly, so every step can be scored.

Conditions (same as the paper):
  A  no verification: every answer is accepted as is
  B  cheap deterministic checks (format, step number, total == previous total + amount,
     amount <= quantity * unit price); on failure the step is retried with a hint
  C  checks of B plus a critic call (same model, temperature 0) that recomputes the step
     and answers OK / ERREUR; on ERREUR the step is retried

Every model call is logged with its token counts, so cost can be computed afterwards.
"""
import argparse, json, os, random, re, time, urllib.request, zlib

# ---------------------------------------------------------------- tasks
# Difficulty knobs (pilot 1 with 3-digit prices and discounts was far too hard for a 1.5B model)
DISCOUNTS = [0]
Q_RANGE = (2, 9)
P_RANGE = (10, 99)


def make_task(task_id, length, seed):
    rng = random.Random(f"{seed}-{task_id}")
    start = rng.randint(100, 999) * 100     # whole euros, in cents
    steps = []
    for _ in range(length):
        q = rng.randint(*Q_RANGE)
        p = rng.randint(*P_RANGE)
        d = rng.choice(DISCOUNTS)
        cents = q * p * (100 - d)          # amount in cents, exact
        steps.append(dict(q=q, p=p, d=d, amount_c=cents))
    return dict(task_id=task_id, length=length, start=start, steps=steps)


def fmt(c):
    """cents (int) -> '1234.50'"""
    s = "-" if c < 0 else ""
    c = abs(int(round(c)))
    return f"{s}{c // 100}.{c % 100:02d}"


# ---------------------------------------------------------------- prompts
SYSTEM = (
    "Tu es un assistant comptable. Tu tiens un total cumulé de factures, une facture à la fois. "
    "Pour chaque facture : montant = quantité x prix unitaire. Nouveau total = ancien total + montant. "
    "Écris d'abord une ligne de calcul de la forme « quantité x prix = montant ; ancien total + montant = nouveau total », avec les vrais nombres de la facture, "
    "puis termine OBLIGATOIREMENT par une ligne JSON exactement de la forme "
    '{"etape": N, "montant": 0.00, "total": 0.00}'
)


def step_prompt(task, i, total_c):
    s = task["steps"][i]
    return (f"Étape {i + 1}/{task['length']}. Ancien total : {fmt(total_c)} €. "
            f"Facture : {s['q']} articles à {s['p']} € l'unité.")


CRITIC_SYSTEM = (
    "Tu es un relecteur comptable. On te donne une facture, l'ancien total et le calcul proposé. "
    "Refais le calcul toi-même : montant = quantité x prix unitaire, "
    "nouveau total = ancien total + montant. Écris une ligne de calcul, puis termine par "
    "exactement une ligne : VERDICT: OK si le montant ET le total proposés sont justes, sinon VERDICT: ERREUR."
)


def critic_prompt(task, i, total_c, ans):
    return (step_prompt(task, i, total_c) +
            f"\nCalcul proposé : montant = {fmt(ans['montant_c'])} €, nouveau total = {fmt(ans['total_c'])} €.")


# ---------------------------------------------------------------- parsing and checks
JSON_RE = re.compile(r"\{[^{}]*\}")


def to_cents(x):
    if isinstance(x, str):
        x = x.replace("€", "").replace(" ", "").replace(",", ".")
    return int(round(float(x) * 100))


def parse(text):
    for m in reversed(JSON_RE.findall(text or "")):
        try:
            o = json.loads(m)
            return dict(etape=int(o["etape"]), montant_c=to_cents(o["montant"]), total_c=to_cents(o["total"]))
        except Exception:
            continue
    return None


def cheap_checks(task, i, total_c, ans):
    """Condition B: checks that need no model call and no ground truth."""
    if ans is None:
        return False, "Ta réponse ne contient pas la ligne JSON demandée. Recommence et termine par la ligne JSON."
    if ans["etape"] != i + 1:
        return False, f"Le numéro d'étape doit être {i + 1}. Recommence."
    s = task["steps"][i]
    if ans["montant_c"] < 0 or ans["montant_c"] > s["q"] * s["p"] * 100:
        return False, "Le montant est impossible (négatif ou supérieur à quantité x prix). Recalcule."
    if abs(ans["total_c"] - (total_c + ans["montant_c"])) > 1:
        return False, "Le nouveau total n'est pas égal à l'ancien total plus le montant. Recalcule."
    return True, ""


def is_correct(task, i, total_c, ans):
    if ans is None:
        return False
    true_amt = task["steps"][i]["amount_c"]
    return abs(ans["montant_c"] - true_amt) <= 1 and abs(ans["total_c"] - (total_c + true_amt)) <= 1


VERDICT_RE = re.compile(r"VERDICT\s*:\s*(OK|ERREUR)", re.I)


def parse_verdict(text):
    m = VERDICT_RE.findall(text or "")
    if not m:
        return None
    return m[-1].upper() == "OK"


# ---------------------------------------------------------------- backends
class Ollama:
    def __init__(self, model, url="http://127.0.0.1:11434"):
        self.model, self.url = model, url

    def chat(self, messages, temperature, seed, num_predict):
        body = dict(model=self.model, messages=messages, stream=False,
                    options=dict(temperature=temperature, seed=seed, num_predict=num_predict, num_ctx=4096))
        req = urllib.request.Request(self.url + "/api/chat", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    o = json.loads(r.read())
                return o["message"]["content"], o.get("prompt_eval_count", 0), o.get("eval_count", 0)
            except Exception as e:
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))


class Mock:
    """Fake model for local testing: errs with a task-dependent probability."""

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def chat(self, messages, temperature, seed, num_predict):
        last = messages[-1]["content"]
        rng = random.Random(f"{seed}-{last}")
        nums = [x + ("0",) for x in re.findall(r"Étape (\d+)/\d+\. Ancien total : ([\d.]+) €\. Facture : (\d+) articles à (\d+) € l'unité", last)]
        if messages[0]["content"].startswith("Tu es un relecteur"):
            prop = re.findall(r"montant = ([\d.]+) €, nouveau total = ([\d.]+)", last)[0]
            n = nums[0]
            ok = abs(to_cents(prop[0]) - int(n[2]) * int(n[3]) * (100 - int(n[4]))) <= 1
            ok = ok if rng.random() < 0.85 else not ok
            return f"calcul... VERDICT: {'OK' if ok else 'ERREUR'}", 150, 30
        n = nums[-1]
        step, tot, q, p, d = int(n[0]), to_cents(n[1]), int(n[2]), int(n[3]), int(n[4])
        amt = q * p * (100 - d)
        hard = (q * p) % 7 == 0
        if rng.random() < (0.35 if hard else 0.06):
            amt += rng.choice([-100, 100, 1000, -5])
        total = tot + amt
        if rng.random() < 0.03:
            total += 10
        if rng.random() < 0.02:
            return "je ne sais pas", 200, 10
        return f'{q}x{p}... {{"etape": {step}, "montant": {fmt(amt)}, "total": {fmt(total)}}}', 200, 40


# ---------------------------------------------------------------- agent loop
def run_task(model, task, cond, cfg, log):
    total_c = task["start"]                 # the agent's own running total (may be wrong)
    history = []                            # accepted (user, assistant) exchanges
    ok_all = True
    attempts_used = 0
    budget = cfg["cap"] * task["length"]    # T_max = cap * T, as in the simulations
    for i in range(task["length"]):
        user = step_prompt(task, i, total_c)
        feedback = None
        accepted = None
        tries = 0
        while True:
            tries += 1
            attempts_used += 1
            msgs = [{"role": "system", "content": SYSTEM}]
            for u, a in history[-cfg["window"]:]:
                msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
            msgs.append({"role": "user", "content": user + (f"\n{feedback}" if feedback else "")})
            seed = zlib.crc32(f"{task['task_id']}|{cond}|{i}|{tries}".encode()) % (2 ** 31)
            t_call = time.time()
            text, pin, pout = model.chat(msgs, cfg["temperature"], seed, cfg["max_tokens"])
            secs = round(time.time() - t_call, 2)
            ans = parse(text)
            correct = is_correct(task, i, total_c, ans)
            rec = dict(kind="actor", task_id=task["task_id"], length=task["length"], cond=cond, step=i, try_=tries,
                       prompt_tokens=pin, completion_tokens=pout, secs=secs, parsed=ans is not None, correct=correct,
                       raw=text[-300:])
            accept = True
            if cond in ("B", "C"):
                passed, hint = cheap_checks(task, i, total_c, ans)
                rec["check_pass"] = passed
                if not passed:
                    accept, feedback = False, hint
            if cond == "C" and accept:
                cm = [{"role": "system", "content": CRITIC_SYSTEM},
                      {"role": "user", "content": critic_prompt(task, i, total_c, ans)}]
                ctext, cin, cout = model.chat(cm, 0.0, seed + 1, cfg["max_tokens"])
                verdict = parse_verdict(ctext)
                log.write(json.dumps(dict(kind="critic", task_id=task["task_id"], length=task["length"], cond=cond,
                                          step=i, try_=tries, prompt_tokens=cin, completion_tokens=cout,
                                          verdict=verdict, step_correct=correct)) + "\n")
                rec["critic_ok"] = verdict
                if verdict is False:
                    accept, feedback = False, "Un relecteur pense que ton calcul est faux. Refais le calcul avec soin."
            out_of_tries = tries > cfg["retries"] or attempts_used >= budget
            rec["accepted"] = accept or out_of_tries
            log.write(json.dumps(rec) + "\n")
            if accept or out_of_tries:
                accepted = ans
                ok_all &= correct
                break
        if accepted is None:                # unparsable final answer: the agent loses its state
            ok_all = False
            history.append((user, text))
        else:
            history.append((user, json.dumps(dict(etape=i + 1, montant=float(fmt(accepted["montant_c"])),
                                                  total=float(fmt(accepted["total_c"]))), ensure_ascii=False)))
            total_c = accepted["total_c"]
    true_total = task["start"] + sum(s["amount_c"] for s in task["steps"])
    return dict(kind="task", task_id=task["task_id"], length=task["length"], cond=cond, success=bool(ok_all),
                final_match=abs(total_c - true_total) <= 1, attempts=attempts_used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--backend", default="ollama", choices=["ollama", "mock"])
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    model = Ollama(cfg["model"]) if a.backend == "ollama" else Mock()
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    tid = 0
    for L in cfg["lengths"]:
        for n in range(cfg["tasks_per_length"]):
            jobs.append(make_task(f"L{L}-{n}", L, cfg["seed"]))
            tid += 1
    jobs = [t for k, t in enumerate(jobs) if k % a.nshards == a.shard]
    path = os.path.join(a.out, f"log_{a.shard:02d}.jsonl")
    done = set()
    if os.path.exists(path):
        for line in open(path):
            o = json.loads(line)
            if o["kind"] == "task":
                done.add((o["task_id"], o["cond"]))
    t0 = time.time()
    with open(path, "a") as log:
        for t in jobs:
            for c in cfg["conditions"]:
                if (t["task_id"], c) in done:
                    continue
                res = run_task(model, t, c, cfg, log)
                res["config_name"] = cfg["name"]
                log.write(json.dumps(res) + "\n")
                log.flush()
                print(f"[{time.time() - t0:7.0f}s] {t['task_id']:8s} {c} success={res['success']}", flush=True)


if __name__ == "__main__":
    main()
