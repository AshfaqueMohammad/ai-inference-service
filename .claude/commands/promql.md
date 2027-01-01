---
description: Run a read-only PromQL query or named recipe against Prometheus and explain the result in terms of the control plane's behavior.
argument-hint: "<PromQL expression | recipe name | alert name> [--range 30m]"
---

Query Prometheus for: $ARGUMENTS

1. If the argument is a recipe name or alert bundle listed by `python .claude/skills/incident-runbooks/scripts/promql.py --list`, run it with `--recipe` or `--alert`; otherwise pass the expression as-is (quote it for the shell). Pass through `--range`/`--step` if given.
2. If the query fails to connect, tell the user how to set `PROMETHEUS_URL` (or port-forward Prometheus, which asks for permission) instead of guessing values.
3. Explain the result: what the metric measures (from the observability contract), how the values compare to CLAUDE.md thresholds (alert levels, KV ceilings, the 90–95% utilization band), and any series that stand out. Empty results usually mean the metric is not exported yet; check `--recipe scrape_health`.
