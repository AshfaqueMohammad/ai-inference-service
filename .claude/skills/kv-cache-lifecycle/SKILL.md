---
name: kv-cache-lifecycle
user-invocable: false
description: KV-cache state management across vLLM HBM and the Mooncake pool - GlobalBlockIndex design and block hashing, vLLM KV-event reverse-sync and ghost purging, HopPlan delta-copy masking, pre-decode and mid-decode abort gates, AtomicKVEvictor index-first cleanup, P0/P1 inter-turn pinning with TTL sweeps, preemption guard, and the router contract for vLLM MooncakeConnector P/D requests. Use when working on hop.py, collector.py reconciliation, lifecycle.py sweeps, or anything that creates, moves, pins or frees KV blocks.
---

# KV-cache lifecycle

## GlobalBlockIndex (in-process, one owner)
- Key: control-plane chained hash `h_i = H(h_{i-1}, token_ids[i·B:(i+1)·B])` over full blocks of size B (`model.block_size_tokens`, 576), computed for prompts and for `BlockStored.token_ids` (SI-029). Keep a `vllm_hash → cp_hash` map per node to apply `BlockRemoved`.
- Entry: `nodes_hbm: set[node_id]`, `in_pool: bool`, the block's pool keys, `protected: bool` (P0/P1), `last_seen_ms`. Session pins are not in the index (SI-063). Per-node reverse sets enable O(changed) reconciliation.
- `longest_prefix(hashes, node, tier) -> n_tokens` stops at the first missing attention block (prefix caching is contiguous). For the hybrid serving target it is then cut back to the last block boundary where every state group also holds a saved state (SI-037). Without that second check the index promises hits that vLLM cannot serve. Decode nodes are the exception: only attention blocks count there, because every transfer brings a state (SI-058).
- Track entries per cache group. `BlockStored` carries `group_idx` and `kv_cache_spec_kind` (`"mamba"` for state groups); `BlockRemoved` carries only `group_idx` and the hashes, so remember each group's kind per node.
- **Pool keys** (`pool_keys(hashes)`): one entry per cache group with what `add` needs to restore it (SI-064). The key is `{model}@tp_rank:0@pcp0@dcp0@pp_rank:0@group:{g}@{vllm_block_hash_hex}`. It contains vLLM's hash, not ours, so the keys come from the `BlockStored` events with `medium="cpu"`. By default these events carry only the low 64 bits of the hash, which is not enough to build a key: run prefill workers with `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0`. No event reports that Mooncake evicted a block, so the collector has to check the pool itself.
- All mutation methods are **synchronous** (no `await` inside), which makes each one atomic under asyncio. Never `await` between reading the index and acting on it in the same decision.

## Reverse-sync with vLLM (collector.py)
- Run vLLM with `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}'` and subscribe to every worker (msgpack `KVEventBatch` of `BlockStored`, `BlockRemoved`, `AllBlocksCleared`; `medium` distinguishes GPU/CPU).
- `BlockStored` → add (HBM). `BlockRemoved` → purge, then `llm_cp_kv_evictions_total{layer="vllm_hbm_lru", reason="capacity_lru"}` and `llm_cp_ghost_entries_prevented_total{ghost_type="stale_cache_route"}`. `AllBlocksCleared`, worker restart or engine-id change → purge the node.
- Sequence gap or reconnect → replay/snapshot, then diff: `ghost_hashes = cp_tracked_hashes − vllm_live_hashes`; purge immediately and increment `llm_cp_ghost_index_drift_total{node_id, ghost_type="stale_cache_route"}` plus `llm_cp_kv_evictions_total{layer="vllm_hbm_lru"}`.
- Drift check, on prefill nodes only (SI-033): predicted `shared_hbm` tokens vs `vllm:prefix_cache_hits_total` delta → `llm_cp_cache_drift_tokens_total`. In V1 that counter covers local HBM hits only; pool hits through the connector are `vllm:external_prefix_cache_hits_total` (compare with predicted `shared_pool`).

## HopPlan and delta-copy masking (hop.py)
`HopPlan(hop_type, source_node, target_node, blocks_to_copy, blocks_not_copied: dict[hash, reason], tail_blocks)`, built deterministically from the placement and the index. `tail_blocks` is the partial block at the end of a prompt: it has no hash, but it is copied and counted too (SI-026).
- `colocated_no_hop` (N_total < 512 and spare KV on P*, SI-026): every block `colocated_local_execution`.
- `prefill_queue_migration` (straggler re-target before execution, SI-027): prefill workers cannot copy from each other, so it copies nothing. Blocks that the new worker loads from the pool are `local_mooncake_zero_copy`. The normal hop from the new worker follows as a second plan.
- `prefill_to_decode`: prompt blocks within `longest_prefix(hashes, D*, HBM)` are `already_resident_on_decode`, others in D*'s local Mooncake segment are `local_mooncake_zero_copy`, the rest are `blocks_to_copy`. On a decode node the prefix counts only attention blocks and needs no saved state, because every transfer brings one (SI-058). Decode workers have no Mooncake segment, so `local_mooncake_zero_copy` can only occur for `prefill_queue_migration`.
- The recurrent state (3 blocks, 56.6 MB) moves with every `prefill_to_decode` hop. It is in neither set, so add `s_state_bytes` when predicting copy bytes (SI-035).
- vLLM's connector, not the control plane, moves the bytes (the decode engine matches its local prefix cache first and pulls only the rest). The HopPlan is the control plane's prediction and accounting; compare predicted copy bytes with `vllm:mooncake_bytes_transferred_sum` and alert on persistent divergence.
- Emit `llm_cp_hop_decisions_total{hop_type}`, `llm_cp_kv_blocks_transferred_total`, `llm_cp_kv_blocks_skipped_copy_total{reason}`, `llm_cp_kv_transfer_latency_ms{source_node,target_node}` (decode request sent → first event, minus one predicted decode step, SI-067).

## Gates and aborts
- **Pre-decode gate** (after prefill returns): `await http_req.is_disconnected()` or `deadline.remaining_ms() < predicted_decode_ms` → do not call decode; tag remaining blocks `aborted_pre_hop`; increment `llm_cp_timeout_work_prevented_total{gate="pre_decode_hop"}` and `llm_cp_wasted_prefill_tokens_total` (N_compute); run `AtomicKVEvictor`. The prefill-side KV is held until the connector lease expires, so set `kv_connector_extra_config.kv_lease_duration` short on both P and D (and know `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`, default 480 s).
- **Mid-decode stream abort**:
  (shortened; hop also runs one watcher per request, because a worker that sends nothing never reaches these checks, SI-067)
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
  Never catch and swallow `asyncio.CancelledError` (Starlette cancels the generator on disconnect). The caller must close the generator (`aclosing`), because Starlette does not. Ask vLLM for `stream_options: {"include_usage": true}` so token counts arrive at the end. Log client disconnects as status 499.

## AtomicKVEvictor (index first, then physical free)
```python
async def evict_blocks(self, *, block_hashes, reason, tier, ghost_type) -> EvictionReceipt:
    blocks = self.not_held_or_pinned(block_hashes)            # other requests and sessions keep theirs
    keys = self.index.pool_keys(blocks)                       # before the purge, which forgets them
    purged = self.index.purge(POOL_NODE, blocks)              # sync, pool entries only: routing can no longer see them
    # The tenant's reservation is not released here but by main, per request (SI-060).
    self.metrics.record_eviction(reason, tier, ghost_type, purged)
    self.remember(blocks)                                     # late, leased or failed: sweep() tries again (SI-064)
    removed = await self.backend.remove(keys)                 # Mooncake only; vLLM cannot free single blocks
```
Idempotent (second call is a no-op). It frees blocks in Mooncake only (SI-059). Triggers: pre-decode abort, mid-decode disconnect (499), TTL expiry. It spares pool blocks that another request or pin uses. On `finish_reason == "stop"`, free nothing: hop releases the session's pins and main the tenant's reservation, because the next turn reuses the blocks. Blocks in vLLM's HBM leave the index only through vLLM's own events. Metrics: `llm_cp_ghost_entries_prevented_total{ghost_type="orphaned_kv_block"|"abandoned_session_pin"}`, `llm_cp_orphaned_kv_reclaimed_bytes_total{tier}`.

## Inter-turn pinning for P0/P1 (KV Protection #2)
- On `finish_reason == "tool_calls"` for P0/P1 sessions, pin the session's prefix blocks in the Mooncake pool with `ttl_sec=60` and increment `llm_cp_kv_blocks_protected_total{mechanism="mooncake_inter_turn_pin"}` by the pinned block count. Practical route: the prompt prefix is already in the pool if prefill runs the store connector as `kv_both`; only the turn's generated tokens are recomputed next turn.
- Mooncake v0.3.14 cannot pin an existing object. The `store` adapter takes a 10 s read lease with `batch_is_exist`, and the sweeper renews it until the pin expires (SI-028). `batch_exists` uses `batch_probe_key`, which grants no lease. The registry of pins is in process (SI-063).
- On turn k+1, prefix hits on pinned blocks that were loaded from the pool increment `llm_cp_mooncake_pinned_hits_total{tier}`. The end of the turn replaces or releases the pin (table in SI-064).
- Sweeper (lifecycle.py), more often than every 10 s: expired pins and abandoned sessions → `AtomicKVEvictor` (index first) → `llm_cp_kv_evictions_total{layer="mooncake_pool", reason="ttl_expired"}`; renew the live pins; `AtomicKVEvictor.sweep()` for blocks that could not be freed yet.

## Preemption guard (KV Protection #4, lifecycle.py)
When a decode node crosses `gpu/kv cache usage ≥ 0.94` or `num_preemptions_total` increases: mark it `DRAINING` for new hops, increment `llm_cp_kv_blocks_protected_total{mechanism="preemption_guard_drain"}`, and shed or clamp the lowest-RetentionScore Free streams on that node so P0 never hits swap/recompute. Return it to `WARM` with hysteresis (e.g. usage < 0.90 for 3 consecutive polls).

Router payloads, Mooncake store config and P/D composition: [reference/mooncake-router-contract.md](reference/mooncake-router-contract.md).

Testing these paths without GPUs: the fake vLLM worker emits KV events in the v0.34.0 wire format (with faults for dropped, delayed and overflowed batches and restarts), holds and leases P→D transfers, and recomputes or fails on a bad contract like v0.34.0; the fake Mooncake implements exists/pin/TTL/remove. Tier 1 tests can therefore assert index-equals-live-set after reconciliation, evictor ordering, pin restores and lease expiry end to end (fake-stack and deterministic-testing skills).
