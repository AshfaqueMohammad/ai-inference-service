# ControlPlaneGhostCacheDrift (warning, for 2m)

Fires when ghost index drift plus wasted prefill tokens exceed 5% of all prompt tokens.

## Impact
The control plane routes requests to nodes for cached prefixes that are gone (ghost entries), so cache-aware placement makes worse decisions than random; or prefill work is being thrown away after it ran (wasted prefill from aborts after prefill).

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert ControlPlaneGhostCacheDrift
```
1. Which term dominates: `ghost_drift_by_node` (index drift) vs `wasted_vs_saved_prefill`.
2. Drift concentrated on one node: that node's KV event stream (ZMQ) is disconnected or lagging, so the index only learns about evictions on the slower poll diff. Check control-plane logs for that `node_id` and the vLLM pod's KV events port.
3. Drift on all nodes: HBM is churning (high `kv_usage_by_instance`), or the reverse-sync loop interval is too long. Compare `cache_drift_ratio` (predicted shared_hbm vs vLLM hits) with `vllm_prefix_hit_rate`.
4. Wasted prefill high: requests are aborted between prefill and decode. `timeout_work_prevented` by gate shows whether `pre_decode_hop` aborts dominate (deadlines too tight for prefill+transfer) or clients disconnect after prefill.
5. Block hashing mismatch: if the CP's block hashes never match vLLM's (block size or hash seed mismatch), drift is permanent and hits never materialize; see SilentKVRecompute.md.

## Mitigate
1. Restart the KV event subscription for the affected node (control-plane admin action or rolling the CP pod; both need approval).
2. Shorten the reconciliation interval only within the spec's 250–1000 ms polling range.
3. If wasted prefill comes from too-tight deadlines, check the queue-exit gate predictions (they should have stopped the work before prefill).

## Verify
`ghost_drift_ratio` < 0.05 over `--range 30m`; `cache_drift_ratio` trending down; prefix hit rate recovers.
