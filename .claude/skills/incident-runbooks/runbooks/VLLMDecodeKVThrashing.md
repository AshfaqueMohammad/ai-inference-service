# VLLMDecodeKVThrashing (critical, for 2m)

Fires when any vLLM instance preempts more than 0.5 sequences/s, **or** protected P0/P1 KV exceeds 88% of Decode HBM on average.

## Impact
Preempted sequences are swapped or recomputed: TPOT spikes, P0 agents stall, and prefill work is wasted. A high protected ratio means there is almost no headroom left for anything but Paid agents.

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert VLLMDecodeKVThrashing
```
1. `decode_preemptions_by_instance`: one node or all? One node points to a placement or OOM-barrier bug (Φ_OOM should have stopped routing there above 0.92/0.96). All nodes means a capacity problem.
2. `kv_usage_by_instance`: nodes above 0.94 should already be DRAINING via the preemption guard. Check `kv_protection_by_mechanism` for `preemption_guard_drain`. If it is flat while preemptions occur, the lifecycle loop is not running or not seeing vLLM metrics (check `scrape_health`, and that the collector reads `vllm:kv_cache_usage_perc` and `vllm:num_preemptions_total` from each decode node).
3. `protected_hbm_ratio`: high protected share plus preemptions means P0/P1 sessions are long and pinned; check pin TTL sweeps (`kv_evictions` should show `mooncake_pool/ttl_expired`) and whether inter-turn pins are being offloaded instead of held in HBM.
4. `tenant_kv_share_top`: one tenant near its cap can push nodes over.

## Mitigate
1. Confirm the preemption guard's actions: drained nodes receive no new hops, lowest-RetentionScore Free streams are shed or clamped. If not happening, that is the bug to fix (add a regression test).
2. Capacity: decode scale-out if `scaling_recommendation` says `scale_decode` / `scale_both` (approval required).
3. Short-term relief: drain the worst node (approval required) so existing streams finish without new arrivals.
4. Do **not** raise the 0.92/0.96 OOM watermarks or the KV ceilings to "fix" rejections; they exist to prevent exactly this alert.

## Verify
Preemptions per instance < 0.5/s and `protected_hbm_ratio{node_role="decode"}` < 0.88 over `--range 15m`; vLLM aborts (`vllm_aborts`) return to baseline.
