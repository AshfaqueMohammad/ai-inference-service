---
name: load-test
description: 'Plans, runs and analyzes Locust load tests against the inference service and records a summary comparable with earlier runs. Measures TTFT, inter-token latency, throughput, shed rate (429/503), queueing, KV-cache pressure, Mooncake transfer, KEDA scaling and GPU utilization. Use when the user wants to benchmark, stress test, soak test or capacity-plan; to compare configurations (PD ratio, HAMi slices, vLLM flags, admission limits); or asks how many users the service can handle or whether a change made it faster.'
argument-hint: "<chat-short|long-prompt|long-gen|tenants|burst> [users] [duration]"
---

# Load test

A load test answers one question about one change. Settle the question and the baseline before running; afterwards you can't tell whether a difference came from the change or from the setup.

Input: `$ARGUMENTS`. Scenario definitions and measurement rules are in `.claude/rules/loadtest.md`.

## 1. Frame it

- **The question**, for example "does a 2:1 prefill:decode ratio cut TTFT p95 for long prompts?", plus the single variable that differs from the baseline.
- **The baseline**: the most recent `loadtest/results/*/summary.md` for the same scenario. If there isn't one, this run becomes the baseline; say so.

## 2. Preflight

- `python3 scripts/smoke_test.py` passes, and `helmfile -f deploy/helmfile.yaml diff` is empty. Otherwise you're testing an unknown config.
- Snapshot the config:
  - the git SHA and the `deploy/models.yaml` entries
  - replicas per role (`kubectl get deploy -n inference -L role`)
  - HAMi resources and vLLM args from the pod specs
  - admission limits
- Decide where Locust runs. Prefer an in-cluster Job (`loadtest/k8s/`) or a host in the same region; use the laptop for functional checks only.

## 3. Run

```bash
cd loadtest && uv run locust -f locustfile.py --headless <ScenarioUser> \
  -u <users> -r <spawn-rate> -t <duration> --host "$GATEWAY_URL" \
  --csv results/<YYYYMMDD-HHMM>-<scenario>/locust --html results/<YYYYMMDD-HHMM>-<scenario>/report.html
```

- Run for at least 10 minutes to reach steady state, and leave the first 1–2 minutes (warm-up, KEDA reaction) out of the analysis.
- For runs longer than a couple of minutes, start Locust with `run_in_background` and check its CSV instead of blocking.
- Use `LOADTEST_API_KEY` (the `loadtest` tenant) so the run's traffic is attributable and doesn't eat other tenants' quota.

## 4. Collect evidence

- **Client side**: `locust_stats.csv`, which has rows for the requests plus the `ttft`, `itl` and tokens/s custom events; `locust_stats_history.csv`; and failures broken down by status code.
- **Server side**: right after the run, evaluate the queries in `.claude/skills/observability/references/promql.md` over the test window. For example: `scripts/promql.sh 'max_over_time(sum(cp_queue_depth)[10m:15s])'`.
- **Analysis**: when the signals don't point at one obvious cause, give both sets of evidence to the `perf-analyst` agent.

## 5. Write the summary

Write `loadtest/results/<YYYYMMDD-HHMM>-<scenario>/summary.md`. It's committed; the raw CSV and HTML are gitignored.

```markdown
# <scenario>, <YYYY-MM-DD HH:MM>: <one-line verdict>

## Question
<the question; the single variable changed vs. baseline <path>>

## Config
- git <sha>, helmfile diff clean: yes/no
- model(s): <ids>; prefill × <n> (<gpumem> MiB, <gpucores>%), decode × <n> (...)
- vLLM flags that matter: <...>; admission limits: <...>
- Locust: <users> users, spawn <r>/s, <duration>, <workers> workers, ran from <where>, target <gateway|control-plane|vllm>

## Results (steady state, warm-up excluded)
| metric | p50 | p95 | p99 | baseline p95 | Δ |
|---|---|---|---|---|---|
| TTFT | | | | | |
| ITL | | | | | |
| E2E | | | | | |
Throughput: <req/s>, <output tok/s>. Shed: 429 <x>%, 503 <y>%. Errors: <z>% (by status).

## Server-side evidence
<PromQL and values: queue depth and wait, vLLM running/waiting, KV usage, prefix-cache hit rate,
Mooncake transfer p95 and failures, GPU utilization, replicas over time>

## Bottleneck and next experiment
<what limited throughput or latency, with evidence; the next single-variable experiment>
```
