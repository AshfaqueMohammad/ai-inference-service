---
name: incident-runbooks
description: Triage protocol and runbooks for the four mandatory alerts (PaidAgentSLOBreach, VLLMDecodeKVThrashing, ControlPlaneGhostCacheDrift, DisaggregatedHopBottleneck) plus no-warm-workers, retry storms and silent KV recompute, with a read-only PromQL helper (promql.py). Use when an alert fires, when SLOs or GPU utilization look wrong, or when asked to investigate production behavior of the inference cluster.
---

# Incident runbooks

## Triage protocol
1. **Read-only first.** Gather evidence with `promql.py`, `kubectl get/describe/logs/top`, and Grafana. Anything that mutates the cluster (scale, drain, rollout, config change, Redis writes) is proposed to the user with the expected effect and rollback, and runs only after approval. The guard hook asks for these anyway, and blocks them outright on protected contexts.
2. **Identify which clause fired.** Each alert is an OR of conditions; run `promql.py --alert <Name>` and read the first two results (the alert clauses) before anything else.
3. **Localize.** By pool (prefill/decode), by node, by tier/priority class, by tenant, by traffic class. Most incidents are one node, one tenant, or one pool.
4. **Mitigate with the least invasive lever** listed in the runbook. Never mitigate by editing spec thresholds in `config.py` (KV ceilings, WRED curves, alert thresholds come from CLAUDE.md); operational levers are capacity, draining, tenant isolation, and unspecified knobs logged in `docs/tuning-log.md`.
5. **Verify recovery** with the same queries over `--range 30m`, and confirm the alert resolves.
6. **Write it down** in `docs/incidents/YYYY-MM-DD-<alert>.md`: timeline, clause that fired, root cause, mitigation, follow-ups (tests to add, SI to revisit).

## Query helper
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --firing
python .claude/skills/incident-runbooks/scripts/promql.py --alert DisaggregatedHopBottleneck
python .claude/skills/incident-runbooks/scripts/promql.py --recipe p99_spread_ttft --range 1h
python .claude/skills/incident-runbooks/scripts/promql.py 'topk(5, sum by (tenant_id) (rate(llm_cp_tenant_compute_tokens_total[5m])))'
python .claude/skills/incident-runbooks/scripts/promql.py --list
```
URL from `--url`, `$PROMETHEUS_URL`, or `http://localhost:9090`; optional `$PROMETHEUS_BEARER_TOKEN`. Empty results usually mean the metric is not exported yet (check `scrape_health`) rather than "zero".

## Runbooks
| Alert / symptom | Severity | Runbook |
|---|---|---|
| `PaidAgentSLOBreach` | critical | [runbooks/PaidAgentSLOBreach.md](runbooks/PaidAgentSLOBreach.md) |
| `VLLMDecodeKVThrashing` | critical | [runbooks/VLLMDecodeKVThrashing.md](runbooks/VLLMDecodeKVThrashing.md) |
| `ControlPlaneGhostCacheDrift` | warning | [runbooks/ControlPlaneGhostCacheDrift.md](runbooks/ControlPlaneGhostCacheDrift.md) |
| `DisaggregatedHopBottleneck` | warning | [runbooks/DisaggregatedHopBottleneck.md](runbooks/DisaggregatedHopBottleneck.md) |
| `no_warm_workers` rejections | symptom | [runbooks/NoWarmWorkers.md](runbooks/NoWarmWorkers.md) |
| Retry storm / rejection feedback loop | symptom | [runbooks/RetryStorm.md](runbooks/RetryStorm.md) |
| Hit rate high in CP, low in vLLM | symptom | [runbooks/SilentKVRecompute.md](runbooks/SilentKVRecompute.md) |

## Cluster facts to check early
- Control plane: `kubectl -n <cp-ns> get pods,svc,endpoints` and `/readyz`; only one active replica owns the in-process `GlobalBlockIndex`.
- Workers: readiness reflects the Declare-Warm state, so NotReady vLLM pods are usually COLD/LOADING, not crashed.
- DCGM metrics need the profiling fields; if `DCGM_FI_PROF_*` are empty, the classifier and pressure index run on stale or missing inputs.

## Rehearsing without GPUs
Each mandatory alert and each symptom runbook has a scenario in `fakes/scenarios/` that reproduces it on the compose or kind stack (fake-stack → `reference/scenarios.md`): `decode-kv-thrashing`, `ghost-drift`, `slow-rdma`, `paid-slo-breach`, `silent-recompute`, `worker-restart`, `retry-storm`. Run `/scenario <name>`, then follow the runbook with `promql.py --url http://localhost:9090`. When a runbook step changes, rerun its scenario. Local rehearsals check the queries and the control plane's reactions; real-cluster causes (NIC faults, driver issues, RDMA misconfiguration) still need Tier 4.
