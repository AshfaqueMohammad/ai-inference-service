# Fake vLLM worker specification (v0.34.0 surface)

What the fake must reproduce, and how. Verified against the `v0.34.0` source tag: `vllm/distributed/kv_events.py` (event classes and ZMQ publisher), `vllm/v1/metrics/loggers.py` (metric names and labels), and `kv_connector/v1/mooncake/mooncake_connector.py` (P/D request fields, bootstrap `/query`, lease, `mooncake_protocol`). Metric names and the router contract also live in the vllm-mooncake-serving and kv-cache-lifecycle skills. If this file and those skills disagree, those skills win; fix this file.

## Process, flags and environment
```bash
python -m fakes.vllm_worker --model /models/Qwen3.5-4B --served-model-name qwen3.5-4b --port 8000 --block-size 576 \
  --enable-prefix-caching \
  --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":30,"mooncake_protocol":"tcp"}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}]}}' \
  --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}' \
  --fake-profile fakes/vllm_worker/profiles/a100-40gb-qwen3.5-4b.yaml --fake-seed 7 --fake-dcgm-port 9400 --enable-fault-api
```
- The role comes from the `kv_role` of MooncakeConnector, which is an entry of `MultiConnector` on prefill and the only connector on decode (SI-058): `kv_producer` → prefill, `kv_consumer` → decode. With no `--kv-transfer-config` the worker serves normal requests only, like a plain vLLM instance. The role is reported on `/fake/state`.
- Read `kv_lease_duration` and `mooncake_protocol` from the MooncakeConnector entry's own `kv_connector_extra_config`. Under `MultiConnector`, v0.34.0 builds each child from its entry alone, so values at the top level are ignored; the fake must ignore them too, so a misplaced setting shows up as the `rdma` default and no lease. `mooncake_protocol` (default `rdma`) picks the link-bandwidth preset.
- `VLLM_MOONCAKE_BOOTSTRAP_PORT` (default 8998) is the bootstrap HTTP port. `MOONCAKE_CONFIG_PATH` is the store JSON; `master_server_address` becomes the fake Mooncake base URL (`http://<address>`). A missing file fails startup when the store connector is configured, as in v0.34.0.
- Fake-only settings use `--fake-*` flags or `FAKE_*` env: `FAKE_PROFILE`, `FAKE_SEED`, `FAKE_TIME_SCALE` (1.0), `FAKE_STARTUP_DELAY_S`, `FAKE_SCENARIO`, `FAKE_FAULT_API=1`, `FAKE_DCGM_PORT`, `FAKE_TOKENIZER` (`bytes` | `hf:<path/to/tokenizer.json>`).
- Other real flags (`--tensor-parallel-size`, `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens`, `--port`, `--host`) are parsed. `--max-model-len` overrides the profile, and unknown flags are logged once and ignored.
- As in v0.34.0, a `--block-size` too small for the profile's state page is raised (64 → 576 for the default profile) and logged. `BlockStored.block_size` reports the raised value.

## Endpoints
| Endpoint | Behavior |
|---|---|
| `POST /v1/chat/completions` | Chat template → tokens → engine. SSE when `stream: true`. |
| `POST /v1/completions` | `prompt` string or token list → engine. Used by the prefill leg when the control plane sends completions. |
| `GET /v1/models` | `{"object":"list","data":[{"id":"<served name>","object":"model","owned_by":"vllm","max_model_len":<n>}]}` |
| `GET /health` | `200`, empty body. The HTTP listener binds only after `startup_delay_s`; as with real vLLM, probes see connection refused while the "model loads". |
| `GET /metrics` | Prometheus text from `prometheus_client`; see the metrics table. |
| `GET :<bootstrap>/query` | prefill/colocated only: `{"0": {"engine_id": "<id>", "worker_addr": {"0": {"0": "tcp://<host>:<port>"}}}}` (dp rank → engine id and tp → pp → address, as v0.34.0 decode parses it). |
| `POST :<bootstrap>/fake/pull` | fake-only, used by fake decode workers to take held KV for a `transfer_id`. |
| `GET /fake/state`, `POST|DELETE /fake/faults`, `POST /fake/restart` | only with `--enable-fault-api`; never called by the control plane. |

Record the exact error body and any optional fields from a real CPU-image run (`fakes/tests/fixtures/`) and copy them; the control plane relies only on status codes and the fields below.

### Responses
- Non-streaming chat: `{"id":"chatcmpl-<hex>","object":"chat.completion","created":<unix>,"model":"<served>","choices":[{"index":0,"message":{"role":"assistant","content":"...","tool_calls":[...]},"finish_reason":"stop|length|tool_calls","logprobs":null}],"usage":{"prompt_tokens":n,"completion_tokens":m,"total_tokens":n+m},"kv_transfer_params":null}`. In v0.34.0 the prefill leg returns no `kv_transfer_params` (the connector's `request_finished` returns `None`), so the router builds the decode parameters itself.
- Streaming: the first chunk carries `delta: {"role": "assistant", "content": ""}`, then one chunk per token (`object: "chat.completion.chunk"`), then a chunk with `finish_reason`. With `stream_options.include_usage` a final chunk with `"choices": []` and `usage` follows, then `data: [DONE]`.
- `prompt_tokens + max_tokens > max_model_len` → 400. `n > 1` → 400 with a message that the fake supports `n = 1` (surfaces unexpected control-plane usage).
- Unknown top-level fields are accepted and ignored, as in vLLM. The fake also counts them per field name on `/fake/state` (`unexpected_fields`), so a Tier 1 test can assert the control plane stripped its `cp` extension.

### Tokens and content
- Tokenizer mode must match the control plane's (SI-030). In `hf:<tokenizer.json>` mode, the model's chat template is rendered from `tokenizer_config.json`. In `bytes` mode, the prompt is rendered as `"<|{role}|>\n{content}\n"` per message plus `"<|assistant|>\n"`, and token ids are the UTF-8 bytes. A mismatch shows up at once as `llm_cp_cache_drift_tokens_total`.
- Output length is `max_tokens` when `ignore_eos`; otherwise `min(max_tokens, L)`, where L is drawn from the profile's `output_len` distribution with an RNG seeded from `(seed, hash(prompt token ids))`. Text comes from a fixed word list, and `stop` strings are honored.
- `tools` present and `tool_choice != "none"`: with probability `p_tool_call` (same seeded draw) the worker returns one `tool_calls` entry for the first tool with arguments `{}` and `finish_reason: "tool_calls"`. This drives inter-turn pinning.
- Client disconnect or `aclose()` mid-stream aborts the request in the engine. Blocks return to the cache as evictable, and `vllm:request_success_total{finished_reason="abort"}` increments.

## Metrics (names and labels from v0.34.0 `loggers.py`)
Declare metrics with `prometheus_client` using the documented names; counters export `_total` and histograms `_bucket`/`_sum`/`_count`. Every series carries `model_name=<served name>` and `engine="0"`. The list is `vllm_exported_metrics` in `observability-contract/metrics_catalog.json`, and `check_contract.py --section fakes` and `surface_diff.py --catalog` enforce it.
| Name (declared) | Type | Extra labels | Fake semantics |
|---|---|---|---|
| `vllm:num_requests_running` / `vllm:num_requests_waiting` | gauge | — | scheduler queues after each step |
| `vllm:num_requests_waiting_by_reason` | gauge | `reason` ∈ `capacity`, `deferred` | decode requests waiting on a KV pull are `deferred` |
| `vllm:kv_cache_usage_perc` | gauge | — | referenced blocks / total blocks (cached-but-free blocks count as free) |
| `vllm:num_preemptions` | counter | — | recompute preemptions |
| `vllm:prefix_cache_queries` / `vllm:prefix_cache_hits` | counter | — | tokens queried / matched in the local cache at first scheduling |
| `vllm:external_prefix_cache_queries` / `vllm:external_prefix_cache_hits` | counter | — | tokens queried / loaded from the fake Mooncake pool |
| `vllm:prompt_tokens` / `vllm:generation_tokens` | counter | — | processed prompt / generated tokens |
| `vllm:request_success` | counter | `finished_reason` ∈ `stop`, `length`, `abort` | one per finished request |
| `vllm:request_prefill_kv_computed_tokens` | histogram | — | uncached tokens actually computed per request |
| `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:request_queue_time_seconds` | histogram | — | engine-side timings in (virtual) seconds |
| `vllm:mooncake_xfer_time_seconds`, `vllm:mooncake_bytes_transferred`, `vllm:mooncake_num_descriptors` | histogram | (verify on Tier 4) | one observation per completed pull on decode |
| `vllm:mooncake_num_failed_transfers`, `vllm:mooncake_num_failed_recvs`, `vllm:mooncake_num_kv_expired_reqs` | counter | (verify on Tier 4) | failed sends (prefill), failed pulls (decode), lease expiries (prefill) |
Histogram buckets: copy them from a CPU-image recording when available. The control plane and alerts use `histogram_quantile` and `_sum`/`_count`, so exact bucket parity is a nicety, not a gate.

## Engine model
State per worker: `num_gpu_blocks` blocks of `block_size` (576) tokens, shared by attention KV and recurrent state; a prefix-cache map `(group_idx, block_hash) → block`; refcounts; an LRU list of cached, unreferenced (evictable) blocks; running and waiting queues; and held transfers (`transfer_id → blocks, lease deadline`).
- **Block hash:** `h_i = sha256(h_{i-1} ‖ token_ids[i·B:(i+1)·B])` over full blocks. Events carry hashes as `bytes` by default; `--fake-kv-hash-format int` emits 64-bit ints instead, to prove the control plane treats them as opaque (v0.34.0 `ExternalBlockHash` is `bytes | int`; SI-029).
- **Recurrent state (hybrid models):** group 0 is attention; groups 1 to `state_groups` hold state, one block per group per copy. While it prefills, a request holds up to `state_copies_prefill` copies. When the prefill finishes, free all but the final state, so that it holds 1 copy until decode has pulled its KV. While it decodes, it holds `state_copies_decode` (SI-035). Save a copy at the last full block boundary of the prompt and where a new prompt branches off a cached prefix, but none at the boundaries that decoding passes. A decode worker receives only the state after N_total − 1 tokens, so it can save a copy only when that is a block boundary. Copies are cached, evicted and published like any block, with their `group_idx`. Profiles with `state_groups: 0` behave like an attention-only model.
- **Scheduling step** (FCFS, V1 default):
  1. Admit from `waiting` while `running < max_num_seqs` and blocks exist for the next chunk. At first scheduling, add `prompt_tokens` to `prefix_cache_queries` and add the contiguous full-block hit (capped so at least one token is computed) to `prefix_cache_hits`. With state groups, cut the hit back to the last boundary where every group has a saved state. The exception is a decode leg (`do_remote_prefill`) on a worker with MooncakeConnector alone: there the attention prefix counts, because the pull brings the state (SI-058). With the store connector, unless it has `enable_lookup: false`, continue the lookup in the pool: `external_prefix_cache_queries/hits`, loaded at `b_pool_bytes_per_s`.
  2. Token budget `max_num_batched_tokens`: one token per running decode sequence first, the rest to prefill chunks (chunked prefill).
  3. Duration: `t_step = step_overhead_ms + t_prefill + t_decode`, with `t_prefill = prefill_tokens / (r_base · (1 − eta · rho_contention))` (`rho_contention` is 0 unless the `sm_contention` fault sets it) and `t_decode = (bytes_weights + Σ_running (tokens·s_token + s_state)) / b_hbm_peak` when any sequence decodes. Sum the two terms, not max, to stay conservative and simple.
  4. Emit one token per decoding sequence; record TTFT, ITL, TPOT and queue time; finish at length, stop or tool call.
  5. When a block fills, register it in the prefix cache and publish `BlockStored`. When an evictable block is reused, remove its hash and publish `BlockRemoved`.
  6. **Preemption:** if a running sequence needs a block and none are free or evictable, preempt the most recently admitted running request (free its blocks, push it to the front of `waiting`, increment `num_preemptions`). It recomputes later, reusing any of its blocks still cached.
- **Prefill role with `do_remote_decode`:** after the last prompt token the request finishes, but its blocks stay held under `transfer_id` until a decode pull or lease expiry (`kv_lease_duration` s). Expiry frees them and increments `vllm:mooncake_num_kv_expired_reqs_total`.
- **Warm-up:** the first `warmup_requests` requests run `warmup_penalty` times slower (CUDA-graph/JIT stand-in), so `warm.py` has something to wait for.
- **DCGM feed:** per 1 s window, `sm_active = t_prefill_time / window`, `dram_active = t_decode_time / window` (clamped to [0, 1]), plus PCIe bytes from pulls and pool loads (NVLink stays 0 with one GPU per worker). The embedded DCGM exporter reads these (fake-components).

### Profiles (`fakes/vllm_worker/profiles/*.yaml`)
```yaml
# a100-40gb-qwen3.5-4b.yaml: ILLUSTRATIVE numbers, not calibration (replace from docs/tuning-log.md after Tier 4)
served_model_name: qwen3.5-4b
block_size: 576
num_gpu_blocks: 1430             # ≈ 27 GB left for KV / (576 × 32,768 B)
max_num_seqs: 128
max_num_batched_tokens: 2304     # 4 blocks
max_model_len: 131072
s_token_bytes: 32768             # 2·8 full-attention layers·4 kv heads·256·2 B (BF16)
state_groups: 3                  # 24 recurrent layers in groups of 8; one block per group per copy
state_copies_prefill: 3          # copies a request holds while it prefills (9 blocks)
state_copies_decode: 1           # and on a decode worker (3 blocks)
s_state_bytes: 56623104          # one copy: 3 × 576 × 32,768 B
bytes_weights: 8410000000        # text weights only
b_hbm_peak_bytes_per_s: 1.555e12
r_base_tokens_per_s: 15000
eta: 0.5
step_overhead_ms: 2.0
b_pool_bytes_per_s: 1.25e9       # assumed 10 Gbit/s Ethernet
links: {rdma_bytes_per_s: 12.5e9, tcp_bytes_per_s: 1.25e9, overhead_ms: 1.5}
output_len: {dist: lognormal, median: 300, sigma: 0.8, max: 4096}
p_tool_call: 0.6
startup_delay_s: 20
warmup_requests: 3
warmup_penalty: 4.0
```
Keep a `tiny-pressure.yaml` with the same physics but `num_gpu_blocks: 240` and `r_base_tokens_per_s: 5000`, so a laptop load generator can reach KV ceilings, WRED shedding and preemption within minutes. 240 blocks still fit one full-length request (228 attention + 9 state blocks), which vLLM needs to start; about 21 requests of 4K tokens decode at once.

## KV events (v0.34.0 wire format)
- PUB socket bound to `endpoint`. Each batch is sent as `send_multipart([topic.encode(), seq.to_bytes(8, "big"), payload])`; `seq` starts at 0 when the process starts and grows by 1 per batch.
- `payload` = msgpack of `KVEventBatch`, an array-like struct encoded as `[ts: float, events: list, data_parallel_rank: int]`. The publisher fills `data_parallel_rank` (0 here), so the third element is present.
- Events are tagged structs, encoded as maps with `"type"` set to the class name:
  - `BlockStored`: always `block_hashes`, `parent_block_hash` (null for the first block), `token_ids` (all tokens of those blocks), `block_size`, `lora_id` (null), `medium` (`"GPU"`) and `lora_name` (null). Optional fields (`extra_keys`, `group_idx`, `kv_cache_spec_kind`, `kv_cache_spec_sliding_window`, `locality`, `ownership`, `session_id`, `lookahead_token_ids`) are omitted when unset. Hybrid profiles set `group_idx` on every event and `kv_cache_spec_kind: "mamba"` on state blocks.
  - `BlockRemoved`: `block_hashes` and `medium` (optional `group_idx`, `locality`, `ownership`). `AllBlocksCleared`: no fields.
- Encode with `msgspec` structs defined in the fake with the same names, fields, `tag=True`, `omit_defaults=True` and `array_like=True` on the batch. Don't import vLLM.
- Replay: a ROUTER socket on `replay_endpoint`. A DEALER client sends `[b"", start_seq(8 bytes big-endian)]` and receives `[b"", topic, seq, payload]` for every buffered batch with `seq ≥ start`, then the end marker `[b"", b"", (-1).to_bytes(8, "big", signed=True), b""]`. The buffer keeps the last `buffer_steps` batches (10,000 by default).
- In-process mode: `InMemoryKVEventBus` delivers the same `(topic, seq_bytes, payload)` triples, so Tier 1 still exercises the control plane's real decoder.
- Fake diagnostics: `/fake/state` lists the live block hashes per medium, so tests can assert that the control plane's index equals the fake's live set after reconciliation. Real vLLM has no such endpoint, so the control plane must not use it.

## P/D emulation (MooncakeConnector contract)
- **Prefill leg:** `kv_transfer_params` with `do_remote_decode: true` and `transfer_id`. The request runs to `max_tokens` exactly as real vLLM would (the control plane must send 1; a Tier 1 test asserts it), the blocks are held, and the response carries `kv_transfer_params: null`.
- **Decode leg:** `do_remote_prefill: true` plus all of `remote_engine_id`, `remote_bootstrap_addr` and `transfer_id`:
  1. Query `<remote_bootstrap_addr>/query` (cached per address) and check that the engine id is present.
  2. Match the local prefix cache first, then pull only the missing attention blocks plus one state copy (`s_state_bytes`) with `POST <bootstrap>/fake/pull {"transfer_id", "first_block"}`.
  3. Wait `bytes / (link_bw · (1 − congestion)) + overhead_ms`. Meanwhile the request counts as `waiting` with reason `deferred`.
  4. Observe `mooncake_xfer_time_seconds`, `mooncake_bytes_transferred` and `mooncake_num_descriptors`, then decode. The prefill side releases its held blocks when the pull completes.
  - `link_bw` comes from the `mooncake_protocol` preset (`rdma` / `tcp`) and per-pair overrides in the profile or `slow_link` faults, keyed by `(source_node, target_node)`.
- **No `do_remote_prefill` → silent recompute:** the decode worker computes the whole prompt locally (a full `request_prefill_kv_computed_tokens` observation, zero Mooncake bytes, no failure counter).
- **One of the three remote fields is missing → the request hangs** in `waiting` until it is aborted.
- **Unknown `transfer_id` →** the pull waits `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480 s) for that prefill, then fails as below.
- **Wrong contract or failed pull → the request fails** (SI-066): an unknown engine id, an expired `transfer_id`, the `fail_pull` fault or a prefill worker that is gone increments `vllm:mooncake_num_failed_recvs_total`. Then `kv_load_failure_policy` decides: `fail` (the default in v0.34.0) ends the request with a 5xx, or in a stream with the role chunk, an `error` event and `[DONE]`; `recompute` computes the prompt locally.
- **Colocated (`colocated_no_hop`):** a normal streaming request without `kv_transfer_params` to a prefill-role worker is prefilled and decoded locally.
- **Store connector:** with `MooncakeStoreConnector` configured, prefill (`kv_both`) puts full blocks to the fake Mooncake asynchronously, and continues prefix lookups in the pool unless `enable_lookup` is false (SI-002). Decode workers run without it (SI-058). If a decode worker is configured with both connectors, reproduce what v0.34.0 does: cut its local hit back to a saved state, so that it pulls nearly the whole prompt. Keys are `<served_model_name>/<block_hash_hex>` until the real store connector's key format is confirmed on Tier 4 or from source; record the assumption as an SI entry.

## Faults (`POST /fake/faults`)
Body: `{"kind": "...", "params": {...}, "duration_s": 60}`. `DELETE /fake/faults` clears all faults; `GET /fake/state` lists the active ones. Scenario files apply the same kinds on a schedule.
| Kind | Params | Effect | Exercises |
|---|---|---|---|
| `latency` | `prefill_mult`, `decode_mult` | scale step times | SLO alerts, placement steering, PaidAgentSLOBreach |
| `http_error` | `status` (500/503), `rate` | fail before work | hop error paths, outcome counting |
| `stall_stream` | `after_tokens`, `stall_s` | stop emitting tokens | mid-decode deadline abort |
| `drop_stream` | `after_tokens` | close the connection mid-SSE | partial-stream handling, 499 accounting |
| `kv_pressure` | `num_gpu_blocks` | shrink capacity live (evicts cached blocks, may preempt) | KV ceilings, preemption guard, VLLMDecodeKVThrashing |
| `force_preempt` | `count`, `interval_s` | preempt running requests | preemption guard drain |
| `drop_kv_events` | `count` | skip N batches but advance `seq` (the gap can be replayed) | replay path |
| `overflow_kv_events` | `count` > `buffer_steps` | gap beyond the replay buffer | node purge, `llm_cp_ghost_index_drift_total` |
| `delay_kv_events` | `ms` | deliver batches late | cache drift, ControlPlaneGhostCacheDrift |
| `restart` | — | new engine id, empty cache, `seq` reset, listener down for `startup_delay_s` | reconnect + purge, warm.py re-probe |
| `slow_link` | `target`, `bandwidth_mult` | slower pulls for one P→D pair | DisaggregatedHopBottleneck |
| `fail_pull` | `rate` | pull fails → failed recv, request fails (recompute only with that policy) | hop error paths, warm.py P→D probe |
| `ignore_kv_params` | `rate` | decode ignores `kv_transfer_params` → silent full recompute, no counter | warm.py P→D probe, SilentKVRecompute runbook |
| `sm_contention` | `rho` | prefill throughput × (1 − η·rho) | ρ_SM paths, phase-split shedding |
| `startup` | `delay_s`, `warmup_requests`, `warmup_penalty` | slow start | COLD → LOADING → WARM |

## In-process use (Tier 1)
- `FakeWorker(config, clock, event_bus, mooncake)` exposes `async handle(method, path, headers, body) -> FakeResponse(status, headers, body: AsyncIterator[bytes])`. The FastAPI app in service mode is a thin wrapper over it.
- `InProcessTransport({"vllm-prefill-0:8000": worker, ...})` is an `httpx.AsyncBaseTransport` that returns `httpx.Response(stream=...)` iterating `body` lazily, so chunks arrive at their virtual times. Closing the response cancels the generator, and the engine records an abort. `httpx.ASGITransport` collects the full body before returning (httpx 0.28), which hides TTFT and mid-stream aborts; check the installed httpx before relying on either behavior.
- `SimClock` (virtual time) is shared by the control plane and all fakes. `monotonic_ms()` returns virtual time, and `sleep_ms(ms)` parks the caller on a timer heap. The test driver calls `await sim.run_for(ms)`, which repeatedly lets ready tasks run (`settle()`, a bounded number of `await asyncio.sleep(0)`) and then jumps to the next timer. Nothing sleeps on the wall clock. It satisfies the same `Clock` protocol as the unit-test `FakeClock`.
- A Tier 1 harness builds: control-plane app with injected `SimClock`, `InProcessTransport`, `InMemoryKVEventBus` subscriber, `InMemoryMooncakeBackend`/fake pool and `fakeredis`; N prefill and M decode `FakeWorker`s; and a seeded request script. Assertions use the isolated `CollectorRegistry` plus `/fake/state`.

## Fake tests (`fakes/tests/`)
- `test_vllm_surface.py`: every catalog vLLM family, its type and the base labels appear on `/metrics`, and no name outside v0.34.0 does. Same logic as `surface_diff.py --catalog`.
- `test_openai_shapes.py`: SSE chunk order (role chunk, content, finish, usage, `[DONE]`), non-streaming shape, 400 on an over-long prompt, tool calls. Compare with `fixtures/` recordings when present.
- `test_kv_events_wire.py`: round-trip encode/decode with an independent msgpack decoder, tagged-map shape, sequence and replay semantics, end marker.
- `test_pd_contract.py`: held blocks, lease expiry counter, pull releases blocks, one test per row of the table in SI-066, the failures under both policies, `/query` shape.
- `test_engine_model.py`: prefix hits cap, no hit without a saved state except on a decode leg (SI-058), state blocks counted in KV usage, LRU eviction order and `BlockRemoved`, preemption choice, step-time formulas against hand-computed values, determinism (same seed → identical transcript and event bytes).
