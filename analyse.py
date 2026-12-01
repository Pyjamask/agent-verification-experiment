"""Analysis of the experiment logs: success by length, horizons h50/h80, R, verifier recall/false
positives, token cost per successful task. Usage: python analyse.py results/<run>/ [--out summary.json]"""
import argparse, glob, json, math, os
import numpy as np
from scipy import optimize

# prices normalised to one input token = 1 (same convention as the paper's simulations)
C_OUT = 5.0


def load(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def logistic_fit(L, y):
    """P(success) = 1 / (1 + exp(-(a - b*log2 L))) by maximum likelihood (METR's method)."""
    x = np.log2(L)

    def nll(p):
        eta = p[0] - p[1] * x
        return np.sum(np.logaddexp(0, -eta) * y + np.logaddexp(0, eta) * (1 - y))

    r = optimize.minimize(nll, [1.0, 0.5], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=4000))
    a, b = r.x
    if b <= 0:
        return None
    h50 = 2 ** (a / b)
    h80 = 2 ** ((a - math.log(4)) / b)
    return dict(a=a, b=b, h50=h50, h80=h80, R=h50 / h80)


def frailty_fit(L, y):
    """P(success | L) = (1 + theta L)^(-k)  (gamma frailty), returns k and the implied R."""
    def nll(p):
        k, th = np.exp(p)
        ps = np.clip((1 + th * L) ** (-k), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(ps) + (1 - y) * np.log(1 - ps))
    r = optimize.minimize(nll, [0.0, -2.0], method="Nelder-Mead")
    k, th = np.exp(r.x)
    R = (2 ** (1 / k) - 1) / (1.25 ** (1 / k) - 1)
    return dict(k=k, theta=th, R=R, nll=r.fun)


def const_hazard_fit(L, y):
    def nll(p):
        lam = math.exp(p[0])
        ps = np.clip(np.exp(-lam * L), 1e-12, 1 - 1e-12)
        return -np.sum(y * np.log(ps) + (1 - y) * np.log(1 - ps))
    r = optimize.minimize(nll, [-2.0], method="Nelder-Mead")
    return dict(lam=math.exp(r.x[0]), nll=r.fun)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=500)
    a = ap.parse_args()
    rows = load(a.dir)
    tasks = [r for r in rows if r["kind"] == "task"]
    actor = [r for r in rows if r["kind"] == "actor"]
    critic = [r for r in rows if r["kind"] == "critic"]
    conds = sorted({t["cond"] for t in tasks})
    lengths = sorted({t["length"] for t in tasks})
    rng = np.random.default_rng(20261201)
    out = dict(n_tasks=len(tasks), conditions={})
    print(f"{len(tasks)} task runs, {len(actor)} actor calls, {len(critic)} critic calls")
    for c in conds:
        T = [t for t in tasks if t["cond"] == c]
        L = np.array([t["length"] for t in T], float)
        y = np.array([t["success"] for t in T], float)
        o = dict(n=len(T), success_by_length={int(l): float(y[L == l].mean()) for l in lengths if (L == l).any()},
                 n_by_length={int(l): int((L == l).sum()) for l in lengths})
        lf = logistic_fit(L, y)
        o["logistic"] = lf
        o["frailty"] = frailty_fit(L, y)
        o["const_hazard"] = const_hazard_fit(L, y)
        if lf:
            bs = []
            for _ in range(a.boot):
                idx = rng.integers(0, len(T), len(T))
                f = logistic_fit(L[idx], y[idx])
                if f:
                    bs.append([f["h50"], f["h80"], f["R"]])
            bs = np.array(bs)
            o["logistic_ci95"] = dict(h50=list(np.percentile(bs[:, 0], [2.5, 97.5])),
                                      h80=list(np.percentile(bs[:, 1], [2.5, 97.5])),
                                      R=list(np.percentile(bs[:, 2], [2.5, 97.5])))
        # per-step error of first attempts
        A1 = [r for r in actor if r["cond"] == c and r["try_"] == 1]
        o["first_try_step_error"] = 1 - float(np.mean([r["correct"] for r in A1]))
        o["unparsable_rate"] = 1 - float(np.mean([r["parsed"] for r in actor if r["cond"] == c]))
        # verifier quality on all attempts: recall = flagged wrong / wrong, fp = flagged correct / correct
        att = [r for r in actor if r["cond"] == c]
        if c in ("B", "C"):
            wrong = [r for r in att if not r["correct"]]
            right = [r for r in att if r["correct"]]
            flag = lambda r: (not r.get("check_pass", True)) or (r.get("critic_ok") is False)
            o["verifier_recall"] = float(np.mean([flag(r) for r in wrong])) if wrong else None
            o["verifier_false_pos"] = float(np.mean([flag(r) for r in right])) if right else None
            o["checks_recall"] = float(np.mean([not r.get("check_pass", True) for r in wrong])) if wrong else None
            if c == "C":
                cw = [r for r in critic if r["cond"] == c and not r["step_correct"]]
                cr = [r for r in critic if r["cond"] == c and r["step_correct"]]
                o["critic_recall"] = float(np.mean([r["verdict"] is False for r in cw])) if cw else None
                o["critic_false_pos"] = float(np.mean([r["verdict"] is False for r in cr])) if cr else None
                o["critic_no_verdict"] = float(np.mean([r["verdict"] is None for r in critic if r["cond"] == c]))
        # cost (normalised): input tokens + C_OUT * output tokens, actor + critic
        calls = att + [r for r in critic if r["cond"] == c]
        cost_by_task = {}
        for r in calls:
            cost_by_task[r["task_id"]] = cost_by_task.get(r["task_id"], 0) + r["prompt_tokens"] + C_OUT * r["completion_tokens"]
        o["cost_per_task"] = float(np.mean(list(cost_by_task.values())))
        o["cost_per_success_by_length"] = {}
        for l in lengths:
            ids = [t["task_id"] for t in T if t["length"] == l]
            s = sum(t["success"] for t in T if t["length"] == l)
            tot = sum(cost_by_task.get(i, 0) for i in ids)
            o["cost_per_success_by_length"][int(l)] = tot / s if s else None
        o["calls_per_step"] = len(calls) / sum(t["length"] for t in T)
        out["conditions"][c] = o
        sb = "  ".join(f"L{l}:{v:.2f}" for l, v in o["success_by_length"].items())
        print(f"\n== {c}  n={len(T)}  {sb}")
        print(f"   first-try step error {o['first_try_step_error']:.3f}  unparsable {o['unparsable_rate']:.3f}  calls/step {o['calls_per_step']:.2f}")
        if lf:
            ci = o["logistic_ci95"]
            print(f"   logistic h50={lf['h50']:.2f} [{ci['h50'][0]:.2f},{ci['h50'][1]:.2f}]  h80={lf['h80']:.2f}  R={lf['R']:.2f} [{ci['R'][0]:.2f},{ci['R'][1]:.2f}]")
        fr = o["frailty"]
        print(f"   frailty k={fr['k']:.2f} R(k)={fr['R']:.2f} nll={fr['nll']:.1f} | const hazard nll={o['const_hazard']['nll']:.1f}")
        if c in ("B", "C"):
            print(f"   verifier recall={o['verifier_recall']}  false-pos={o['verifier_false_pos']}  checks recall={o['checks_recall']}")
        if c == "C":
            print(f"   critic recall={o['critic_recall']}  critic false-pos={o['critic_false_pos']}  no verdict={o['critic_no_verdict']:.3f}")
        print("   cost/success by length:", {k: (round(v) if v else None) for k, v in o["cost_per_success_by_length"].items()})
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
