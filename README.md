# agent-verification-experiment

Small-scale, fully reproducible experiment for the paper on reliability and cost of LLM agents.

An open model (Qwen2.5, run with Ollama on GitHub's free CPU runners) keeps a running total over a
sequence of synthetic invoices, one invoice per step (tasks of 1 to 32 steps). The ground truth is
known exactly. Three conditions are compared:

- **A**: no verification
- **B**: cheap deterministic checks (format, step number, total = previous total + amount, amount bounds), retry on failure
- **C**: B plus a critic call (same model, temperature 0) that recomputes the step, retry on rejection

Measured: success by task length, 50 % and 80 % horizons and their ratio R, verifier recall and
false-positive rate, token cost per successful task.

- `expe.py`: task generator, agent loop, conditions, logging (`--backend mock` for a local dry run)
- `analyse.py`: analysis of the logs
- `config.json`: the run to execute; pushing a change to it starts the workflow
- `results/<name>/`: logs (`log_XX.jsonl`), `summary.txt`, `summary.json`

All tasks are synthetic. No personal data is used.
