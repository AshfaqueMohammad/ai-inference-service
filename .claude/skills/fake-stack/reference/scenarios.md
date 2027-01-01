# Scenarios: scripted load + faults with expected reactions

A scenario is a YAML file under `fakes/scenarios/` that drives `tools/loadgen.py`, injects faults through the fakes' `/fake/*` APIs, and checks control-plane reactions through Prometheus. Each scenario is a functional test of one behavior and, for the alert scenarios, a rehearsal of the matching incident runbook. Fake timings come from illustrative profiles, so a scenario tests whether the right mechanism fires, never how fast the real cluster is.

## File format
```yaml
name: decode-kv-thrashing
description: Shrink decode KV capacity under steady agent load; expect the preemption guard, then the alert.
duration_s: 600
seed: 42
load:                                  # tools/loadgen.py arguments
  mix: {interactive: 0.4, agent: 0.4, rag_agent: 0.15, batch: 0.05}
  tiers: {paid: 0.5, free: 0.5}
  tenants: {paid: 4, free: 20}
  rate_rps: 6
  profile: tiny-pressure               # fake worker profile the stack must be running
faults:
  - {at_s: 120, target: vllm-decode-0, kind: kv_pressure, params: {num_gpu_blocks: 600}, duration_s: 300}
  - {at_s: 120, target: vllm-decode-0, kind: force_preempt, params: {count: 60, interval_s: 1}, duration_s: 240}
expect:
  alerts_firing: [VLLMDecodeKVThrashing]           # at any time during the run
  alerts_not_firing: [ControlPlaneGhostCacheDrift]  # at no time during the run
  metrics:
    - {query: 'sum(increase(llm_cp_kv_blocks_protected_total{mechanism="preemption_guard_drain"}[10m]))', op: ">", value: 0}
    - {query: 'sum(increase(llm_cp_requests_rejected_total{tier="paid",stage!="guard"}[10m])) / clamp_min(sum(increase(llm_cp_requests_outcome_total{tier="paid"}[10m])), 1)', op: "<", value: 0.01}
```
- `target` is a compose service or `<namespace>/<pod>` on kind; `kind` and `params` are the fake fault kinds (fake-vllm-worker, fake-components).
- `expect.metrics` queries are evaluated at the end of the run, unless they set `at_s`. Write them against `llm_cp_*` and `vllm:*` names from the catalog only.
- The runner is `python -m fakes.scenarios <file> [--target compose|kind] [--prometheus URL]`. It prints a pass/fail table and exits non-zero on any failed expectation. It only talks to local stacks: it refuses any target whose kube context is not `kind-llm-cp-dev`.

## Catalog
| Scenario | Load and faults | Expected control-plane reaction | Alert |
|---|---|---|---|
| `steady-mixed` | all classes at moderate rate, no faults | no paid rejections, interactive `p99_spread` > 0, inter-turn pins and `mooncake_pinned_hits` | none |
| `burst-3x` | 3× rate for 60 s | free-tier WRED shedding by `P5` → `P3` order, paid admitted, queue evictions by RetentionScore, quota released (`leaked_tenant_quota` ghosts prevented) | none |
| `prefill-bound` | long uncached free RAG prompts + `sm_contention` on prefill | phase-split: uncached free RAG shed, cache-warm admitted, `scale_prefill` recommendation | none |
| `decode-bound` | long outputs + `latency.decode_mult` | `max_tokens` clamping, high-output free shed, `decode_burst_yield`, `scale_decode` | none |
| `decode-kv-thrashing` | `kv_pressure` + `force_preempt` on one decode | node DRAINING, `preemption_guard_drain`, lowest-retention free streams shed | `VLLMDecodeKVThrashing` |
| `ghost-drift` | `overflow_kv_events` and `delay_kv_events` on a prefill | node purge, `llm_cp_ghost_index_drift_total` rises, routing avoids stale entries | `ControlPlaneGhostCacheDrift` |
| `slow-rdma` | `slow_link` (bandwidth × 0.02) for one P→D pair | placement steers away from the pair, P99 `llm_cp_kv_transfer_latency_ms` for the pair rises | `DisaggregatedHopBottleneck` |
| `silent-recompute` | `ignore_kv_params` on one decode (behaves as if the contract were wrong), then `fail_pull` | decode `request_prefill_kv_computed_tokens` ≈ full prompt, zero Mooncake bytes, the warm-up P→D probe keeps or returns the pair to COLD | runbook SilentKVRecompute |
| `worker-restart` | `restart` on a prefill mid-run | COLD → WARM re-probe, engine id refresh, KV-event reconnect + purge, no requests routed while COLD | runbook NoWarmWorkers (transient) |
| `client-disconnects` | loadgen cancels 20% of streams at random points | `mid_decode_stream` and `queue_exit` gates, `AtomicKVEvictor` cleanup, `orphaned_kv_block` ghosts prevented, `finished_reason="abort"` on workers | none |
| `tenant-flood` | one free tenant at 10× its share | guard compute bucket and admit KV share cap isolate it, DRR yields, Jain's index stays high for others | none |
| `agent-tool-loops` | paid agents with `p_tool_call` 0.9, 8-turn sessions | inter-turn pins, restores on turn k+1, TTL sweeper reclaims abandoned pins (`ttl_expired`) | none |
| `paid-slo-breach` | `latency.prefill_mult` 6 on all prefill workers | paid rejection/TTFT SLO breached, scaling advisor recommends prefill | `PaidAgentSLOBreach` |
| `retry-storm` | loadgen clients ignore `Retry-After` | jittered backoff headers present, shed rate stable, no rejection amplification | runbook RetryStorm |

Keep one firing scenario per mandatory alert and the runbook named in the table in sync: when a runbook step changes, rerun its scenario and follow the runbook against the local stack (`promql.py --url http://localhost:9090`).

## Writing new scenarios
- Start from the behavior in CLAUDE.md, then pick the smallest fault that triggers it. Prefer the `tiny-pressure` profile so the run finishes in under 10 minutes.
- Assert on the mechanism counter (the `llm_cp_*` metric CLAUDE.md names for it), not on latency numbers from the fake.
- Alert expectations need `duration_s` long enough for the rule's `for: 2m` plus the rate window.
- A scenario that passes on the fake stack is necessary, not sufficient: the same scenario should be rerun on Tier 4 before relying on the behavior in production.
