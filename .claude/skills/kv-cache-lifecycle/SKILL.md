---
name: kv-cache-lifecycle
user-invocable: false
description: KV-cache state management across vLLM HBM and the Mooncake pool - GlobalBlockIndex design and block hashing, vLLM KV-event reverse-sync and ghost purging, HopPlan delta-copy masking, pre-decode and mid-decode abort gates, AtomicKVEvictor index-first cleanup, P0/P1 inter-turn pinning with TTL sweeps, preemption guard, and the router contract for vLLM MooncakeConnector P/D requests. Use when working on hop.py, collector.py reconciliation, lifecycle.py sweeps, or anything that creates, moves, pins or frees KV blocks.
---

# KV-cache lifecycle

## GlobalBlockIndex (in-process, one owner)
- Key: control-plane chained hash `h_i = H(h_{i-1}, token_ids[i·B:(i+1)·B])` over full blocks of size B (`model.block_size_tokens`, 576), computed for prompts and for `BlockStored.token_ids` (SI-029). Keep a `vllm_hash → cp_hash` map per node to apply `BlockRemoved`.
- Entry: `nodes_hbm: set[node_id]`, `in_pool: bool`, `pool_pin_until_ms`, `session_ids`, `protected: bool` (P0/P1), `last_seen_ms`. Per-node reverse sets enable O(changed) reconciliation.
- `longest_prefix(hashes, node, tier) -> n_tokens` stops at the first missing attention block (prefix caching is contiguous). For the hybrid serving target it is then cut back to the last block boundary where every state group also holds a saved state (SI-037). Without that second check the index promises hits that vLLM cannot serve. Decode nodes are the exception: only attention blocks count there, because every transfer brings a state (SI-058).
- Track entries per cache group. `BlockStored` carries `group_idx` and `kv_cache_spec_kind` (`"mamba"` for state groups); `BlockRemoved` carries only `group_idx` and the hashes, so remember each group's kind per node.
- All mutation methods are **synchronous** (no `await` inside), which makes each one atomic under asyncio. Never `await` between reading the index and acting on it in the same decision.

## Reverse-sync with vLLM (collector.py)
- Run vLLM with `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}'` and subscribe to every worker (msgpack `KVEventBatch` of `BlockStored`, `BlockRemoved`, `AllBlocksCleared`; `medium` distinguishes GPU/CPU).
- `BlockStored` → add (HBM). `BlockRemoved` → purge, then `llm_cp_kv_evictions_total{layer="vllm_hbm_lru", reason="capacity_lru"}` and `llm_cp_ghost_entries_prevented_total{ghost_type="stale_cache_route"}`. `AllBlocksCleared`, worker restart or engine-id change → purge the node.
- Sequence gap or reconnect → replay/snapshot, then diff: `ghost_hashes = cp_tracked_hashes − vllm_live_hashes`; purge immediately and increment `llm_cp_ghost_index_drift_total{node_id, ghost_type="stale_cache_route"}` plus `llm_cp_kv_evictions_total{layer="vllm_hbm_lru"}`.
- Drift check, on prefill nodes only (SI-033): predicted `shared_hbm` tokens vs `vllm:prefix_cache_hits_total` delta → `llm_cp_cache_drift_tokens_total`. In V1 that counter covers local HBM hits only; pool hits through the connector are `vllm:external_prefix_cache_hits_total` (compare with predicted `shared_pool`).

## HopPlan and delta-copy masking (hop.py)
`HopPlan(hop_type, source_node, target_node, blocks_to_copy, blocks_not_copied: dict[hash, reason])`, built deterministically from the placement and the index:
- `colocated_no_hop` (N_total < 512 and spare KV on P*, SI-026): every block `colocated_local_execution`.
- `prefill_queue_migration` (straggler re-target before execution, SI-027).
- `prefill_to_decode`: prompt blocks within `longest_prefix(hashes, D*, HBM)` are `already_resident_on_decode`, others in D*'s local Mooncake segment are `local_mooncake_zero_copy`, the rest are `blocks_to_copy`. On a decode node the prefix counts only attention blocks and needs no saved state, because every transfer brings one (SI-058). Decode workers have no Mooncake segment, so `local_mooncake_zero_copy` can only occur for `prefill_queue_migration`.
- The recurrent state (3 blocks, 56.6 MB) moves with every `prefill_to_decode` hop. It is in neither set, so add `s_state_bytes` when predicting copy bytes (SI-035).
- vLLM's connector, not the control plane, moves the bytes (the decode engine matches its local prefix cache first and pulls only the rest). The HopPlan is the control plane's prediction and accounting; compare predicted copy bytes with `vllm:mooncake_bytes_transferred_sum` and alert on persistent divergence.
- Emit `llm_cp_hop_decisions_total{hop_type}`, `llm_cp_kv_blocks_transferred_total`, `llm_cp_kv_blocks_skipped_copy_total{reason}`, `llm_cp_kv_transfer_latency_ms{source_node,target_node}` (prefill response → decode first token minus decode compute, or connector xfer time when exported).

## Gates and aborts
- **Pre-decode gate** (after prefill returns): `await http_req.is_disconnected()` or `deadline.remaining_ms() < predicted_decode_ms` → do not call decode; tag remaining blocks `aborted_pre_hop`; increment `llm_cp_timeout_work_prevented_total{gate="pre_decode_hop"}` and `llm_cp_wasted_prefill_tokens_total` (N_compute); run `AtomicKVEvictor`. The prefill-side KV is held until the connector lease expires, so set `kv_connector_extra_config.kv_lease_duration` short on both P and D (and know `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`, default 480 s).
- **Mid-decode stream abort**:
  ```python
  resp = await client.send(decode_req, stream=True)
  try:
      async for line in resp.aiter_lines():
          if await http_req.is_disconnected():
              record_abort(gate="mid_decode_stream", reason="client_disconnected"); break
          if deadline.remaining_ms() <= 0:
              record_abort(gate="mid_decode_stream", reason="deadline_expired"); break
          yield line + "\n"
  finally:
      await resp.aclose()        # closes the socket so vLLM aborts the request
  ```
  Never catch and swallow `asyncio.CancelledError` (Starlette cancels the generator on disconnect). Ask vLLM for `stream_options: {"include_usage": true}` so token counts arrive at the end. Log client disconnects as status 499.

## AtomicKVEvictor (index first, then physical free)
```python
async def evict_blocks(self, *, node_id, block_hashes, layer, reason, tier, ghost_type) -> EvictionReceipt:
    purged = self.index.purge(node_id, block_hashes)          # sync, pool entries only: routing can no longer see them
    # The tenant's reservation is not released here but by main, per request (SI-060).
    self.metrics.record_eviction(layer, reason, tier, ghost_type, purged)
    try:
        await self.backend.free(node_id, purged)              # Mooncake remove; vLLM cannot free single blocks
    except Exception:
        self.retry_queue.put(node_id, purged)                 # sweeper retries; never re-add to the index
    return EvictionReceipt(purged=len(purged), bytes=len(purged) * self.block_bytes)
```
Idempotent (second call is a no-op). It frees blocks in Mooncake only (SI-059). Triggers: pre-decode abort, mid-decode disconnect (499), TTL expiry. Spare pool blocks that another request or pin uses. On `finish_reason == "stop"`, free nothing: hop releases the session's pins and main the tenant's reservation, because the next turn reuses the blocks. Blocks in vLLM's HBM leave the index only through vLLM's own events. Metrics: `llm_cp_ghost_entries_prevented_total{ghost_type="orphaned_kv_block"|"abandoned_session_pin"}`, `llm_cp_orphaned_kv_reclaimed_bytes_total{tier}`.

## Inter-turn pinning for P0/P1 (KV Protection #2)
- On `finish_reason == "tool_calls"` for P0/P1 sessions, pin the session's prefix blocks in the Mooncake pool with `ttl_sec=60` (SI-028) and increment `llm_cp_kv_blocks_protected_total{mechanism="mooncake_inter_turn_pin"}` by the pinned block count. Practical route: the prompt prefix is already in the pool if prefill runs the store connector as `kv_both`; pinning extends the lease of those keys, and only the turn's generated tokens are recomputed next turn.
- On turn k+1, prefix hits on pinned blocks increment `llm_cp_mooncake_pinned_hits_total{tier}`; renew or release the pin.
- Sweeper (lifecycle.py): expired pins and abandoned sessions → `AtomicKVEvictor` (index first) → `llm_cp_kv_evictions_total{layer="mooncake_pool", reason="ttl_expired"}`.

## Preemption guard (KV Protection #4, lifecycle.py)
When a decode node crosses `gpu/kv cache usage ≥ 0.94` or `num_preemptions_total` increases: mark it `DRAINING` for new hops, increment `llm_cp_kv_blocks_protected_total{mechanism="preemption_guard_drain"}`, and shed or clamp the lowest-RetentionScore Free streams on that node so P0 never hits swap/recompute. Return it to `WARM` with hysteresis (e.g. usage < 0.90 for 3 consecutive polls).

Router payloads, Mooncake store config and P/D composition: [reference/mooncake-router-contract.md](reference/mooncake-router-contract.md).

Testing these paths without GPUs: the fake vLLM worker emits KV events in the v0.34.0 wire format (with faults for dropped, delayed and overflowed batches and restarts), holds and leases P→D transfers, and silently recomputes on a bad contract; the fake Mooncake implements exists/pin/TTL/remove. Tier 1 tests can therefore assert index-equals-live-set after reconciliation, evictor ordering, pin restores and lease expiry end to end (fake-stack and deterministic-testing skills).
