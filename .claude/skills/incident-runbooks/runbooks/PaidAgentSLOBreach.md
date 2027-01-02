# PaidAgentSLOBreach (critical, for 2m)

Fires when Paid-tier non-guard rejections exceed 1% of Paid outcomes, **or** interactive Paid P99 TTFT exceeds 500 ms.

## Impact
Paying customers' agents are being shed after passing guard, or interactive turns are slow. Guard rejections (rate limits, invalid payloads) are excluded because they are the tenant's own limits.

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert PaidAgentSLOBreach
```
1. `paid_reject_ratio` vs `paid_interactive_p99_ttft`: which clause fired.
2. Rejections branch: `paid_rejections_by_stage_reason` tells you the stage.
   - `admit/kv_ceiling_exceeded` or `admit/shed_pressure` for P0–P2: the cluster is above Paid thresholds (Ψ ≥ 0.92–0.96). Check `pool_pressure` and `--recipe kv_usage_by_instance`.
   - `admit/shed_slo_slack`: predicted E2E latency exceeds agent JCT budget; placement predictions or deadlines may be off (compare predicted vs observed TTFT in logs).
   - `admit/shed_turn1_gate`: trajectory reservation says not enough KV for new Paid sessions; capacity problem.
   - `admit/tenant_kv_share_exceeded`: one Paid tenant above 15% of cluster KV (`--recipe tenant_kv_share_top`); working as designed unless the cap is mis-computed.
   - `place/no_warm_workers` / `place/oom_watermark_exceeded`: for the first, see NoWarmWorkers.md. For the second, every usable pair would exceed 0.92 KV usage (0.96 for P0) on its prefill or its decode node; check `--recipe kv_usage_by_instance`.
   - `queue/*`: queue overflow or TTFT deadline expiry; check `p99_queue_wait_by_class`.
3. Latency branch: `p99_ttft_by_class`, `p99_queue_wait_by_class`, `fasttrack_by_mechanism`.
   - Queue wait dominates: interactive bypass not firing (fast-track counter flat) or too few prefill replicas.
   - Prefill execution dominates: low prefix-hit rate (`--recipe vllm_prefix_hit_rate`) or straggler prefill nodes (`limiter_state` shows `prefill_sm_compute`).
   - Transfer dominates: see DisaggregatedHopBottleneck.md.

## Mitigate (least invasive first)
1. If Free-tier load is the cause, confirm Free shedding is active (`admit_unmet_demand` by reason shows P3–P5 shedding). If not, that is a bug in admit; do not hand-tune thresholds.
2. Capacity: follow `scaling_recommendation`. Propose scaling the indicated pool (asks for approval).
3. One bad node: propose marking it DRAINING via the control plane admin path or cordoning (asks).
4. One tenant: verify DRR fairness and KV share cap are enforced (`tenant_isolation`).

## Verify
`paid_reject_ratio` < 0.01 and `paid_interactive_p99_ttft` < 500 over `--range 15m`; `p99_spread_ttft` back to its normal band.
