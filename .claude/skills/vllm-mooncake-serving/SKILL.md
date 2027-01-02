---
name: vllm-mooncake-serving
user-invocable: false
description: Verified facts for running disaggregated vLLM prefill/decode workers on the required image vllm/vllm:v0.34.0 (or vllm/vllm-openai:v0.34.0) with Mooncake - v0.34.0 upgrade notes, engine flags (prefix caching, MooncakeConnector producer/consumer, KV events, MultiConnector with Mooncake Store), vLLM V1 /metrics names as exported (including Mooncake connector metrics) and the collector name map, the Qwen3.5-4B on A100 40GB serving target (flags, hybrid KV cache, KV size and throughput constants for the cost model), CUDA-graph warm-up and P-to-D transfer probes, and failure modes. Use when writing vllm-prefill/decode manifests, collector scrapers, warm.py, or debugging vLLM/Mooncake behavior.
---

# vLLM + Mooncake serving

## Required version: `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (CLAUDE.md Part 2 §3)
Every prefill, decode and vLLM-hosting Ray pod runs v0.34.0 under either name. `vllm/vllm:v0.34.0` is the release's documented short alias of `vllm/vllm-openai:v0.34.0`; both resolve to the same manifest digest `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` (amd64 + arm64, CUDA 13.0). Pick one name and use it on both roles; append `@sha256:20fdb089…1ce1` to either if you want digest pinning. Everything below was checked against the `v0.34.0` source tag (`vllm/v1/metrics/loggers.py`, `vllm/envs.py`, `vllm/config/kv_events.py`, `vllm/distributed/mooncake_store.py`, `kv_connector/factory.py`, `kv_connector/v1/mooncake/`). Moving to another version means editing CLAUDE.md first and re-checking every name here against the new tag.

v0.34.0 changes that matter here:
- Default `--block-size` is 64 (was 16), but v0.34.0 raises it for hybrid models until one attention page can hold a recurrent-state page (`vllm/platforms/interface.py`, `_align_hybrid_block_size`; the log says "Setting attention block size to …"). For Qwen3.5-4B that is 576. Pass `--block-size 576` explicitly on both roles; `config.py` and the control plane's block hashing use the same value.
- The extensible KV cache is on by default and sizes the cache from memory free after warm-up; leave `--gpu-memory-utilization` unset (an explicit value in (0.8, 1.0) that withholds ≥ 1 GiB logs a warning). Read KV capacity from the startup log, not from GPU memory size.
- Model Runner V2 is the only GPU runner; `VLLM_USE_V2_MODEL_RUNNER` set to anything but `1` fails at startup, so never set it.
- The image is built for CUDA 13.0: host drivers must support CUDA 13.0 (R580 branch or newer; `nvidia-smi` shows `CUDA Version: 13.0` or higher).
- Bundled `mooncake-transfer-engine` is 0.3.14; run `mooncake_master` from the same Mooncake release so master and clients speak the same RPC version.
- Ray is not in v0.34.0's requirements files. Check with `python3 -c "import ray; print(ray.__version__)"` inside the image before relying on it (see ray-kuberay).

## Serving target: Qwen3.5-4B on one A100 40GB (CLAUDE.md Part 2 §3)
- **Model:** `Qwen/Qwen3.5-4B` (Apache-2.0, not gated). It is the instruct release; there is no `-Instruct` repo. Serve it as `qwen3.5-4b`.
- **Flags:** `--dtype bfloat16 --tensor-parallel-size 1 --language-model-only --max-model-len 131072 --max-num-seqs 128 --max-num-batched-tokens 2304 --block-size 576`. `--language-model-only` skips the vision weights. 2,304 is four blocks; v0.34.0's own A100 default is 2,048, which leaves only three whole blocks per step.
- **BF16 only:** the A100 has no FP8 tensor cores. Don't use FP8 weights or an FP8 KV cache.
- **Thinking is on by default in the model** and off here: `--default-chat-template-kwargs '{"enable_thinking": false}'`. The control plane's tokenizer must render the template with the same value or block hashes won't match (SI-030).
- **Tool calls:** `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder` (from v0.34.0's `recipes/models/Qwen/Qwen3.5-4B.yaml`). Inter-turn pinning depends on `finish_reason="tool_calls"`. That recipe does not list the A100 as verified hardware.
- Leave MTP speculative decoding off. If startup fails on CUDA-graph or Mamba cache size, lower `--max-cudagraph-capture-size` (the recipe's advice).

### Hybrid KV cache
Of the 32 layers, 8 are full attention and 24 are Gated DeltaNet, which keep a fixed-size recurrent state. vLLM puts them in four cache groups (one attention, three state) that draw from one block pool:
- **A block** is 576 tokens of attention KV, or the state of one 8-layer group: 18,874,368 bytes either way.
- **One saved state copy** is 3 blocks (56.6 MB, `s_state_bytes`), whatever the prompt length. On top of its attention blocks, a request holds 1 to 4 copies while it prefills, then 1 copy (3 blocks) until decode has pulled its KV, and 1 on the decode worker (SI-035).
- **A prefix hit** needs the attention blocks and a saved state at the same block boundary (SI-037). On a decode worker that pulls from prefill, the attention blocks are enough, because the transfer brings the state (SI-058). Prefixes shorter than 576 tokens never hit.
- **KV events** carry `group_idx`, and `BlockStored` carries `kv_cache_spec_kind` (`"mamba"` for state groups). Attention and state blocks share block hashes.
- MooncakeConnector, MooncakeStoreConnector and MultiConnector all support this layout in the v0.34.0 source. It has not been run here yet, so the P→D probe below is the first real check.

Estimated capacity with 27 GB left for KV (about 1,430 blocks; not measured): a decode worker holds 130 requests at 4K tokens (`--max-num-seqs` stops at 128), 79 at 8K, 44 at 16K, 23 at 32K and 6 at 131K.

## Engine flags (both roles)
- `--enable-prefix-caching` (CLAUDE.md requires it; exports `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`).
- Prefill: `--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'`; decode: `"kv_role":"kv_consumer"`. Add `"kv_connector_extra_config":{"kv_lease_duration": ...}` on **both** sides. The P→D transport is `kv_connector_extra_config.mooncake_protocol` (default `rdma`, NIC via `device_name`), separate from the store JSON `protocol` below; Ethernet-only clusters, including the A100 40GB target, set both to `tcp`.
- KV events for reverse-sync: `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}'`.
- Shared pool (CLAUDE.md Part 2 §3): prefill runs `MultiConnector` = [MooncakeConnector, MooncakeStoreConnector] (store role `kv_both`). Decode runs MooncakeConnector alone, because the store connector would keep vLLM from reusing attention blocks of earlier turns, and every turn would send the whole prompt (SI-058). `mooncake_protocol` and `kv_lease_duration` go inside the MooncakeConnector entry's own `kv_connector_extra_config`: MultiConnector builds each child from its entry alone, so at the top level they are ignored and the transport falls back to `rdma`. Each connector creates its own transfer engine in v0.34.0; there is no engine-sharing option, so do not add `reuse_pd_transfer_engine` (v0.34.0 ignores it). `enable_lookup: false` in the store entry's own `kv_connector_extra_config` stops a prefill worker from loading pool hits, for the whole worker; use it only where the pool link fails the gate in CLAUDE.md Part 3 §2 (SI-002). `MOONCAKE_CONFIG_PATH` is mandatory for the store connector (startup fails without it) and points at the store JSON: `metadata_server`, `master_server_address` (`mooncake-store:50051`, served by `mooncake_master`), `protocol`, `device_name`, `mode`, `global_segment_size`, `local_buffer_size`, `enable_offload`, `tenant_id`. `protocol` defaults to `rdma`, so Ethernet-only clusters must set `tcp` explicitly (and `mooncake_protocol: tcp` for the P→D connector).
- Topology: one vLLM instance per single-GPU node with `--tensor-parallel-size 1`. Add capacity with more replicas; no replica spans GPUs or nodes. The first deployment is one prefill and one decode replica (SI-038).
- Env: unique `VLLM_MOONCAKE_BOOTSTRAP_PORT` per instance on a host (default 8998). Never set `WITH_NVIDIA_PEERMEM=1`: v0.34.0 defaults it to `0` and refuses `1` while the extensible KV cache is on, registering KV memory through DMA-BUF instead.
- Router payloads for the two legs: kv-cache-lifecycle → `reference/mooncake-router-contract.md`.

## Metric names (vLLM v0.34.0, as exported; CLAUDE.md Part 2 §3 and Part 3 §1)
Every name below is defined in v0.34.0 (`vllm/v1/metrics/loggers.py`; Mooncake ones in `kv_connector/v1/mooncake/stats.py`). The vLLM docs list counters without `_total` (e.g. `vllm:num_preemptions`); the Prometheus client appends `_total` on export, so scrapers and PromQL use the `_total` name. Histograms export `_bucket`, `_sum` and `_count`.

| Signal | V1 metric | Notes |
|---|---|---|
| U_KV | `vllm:kv_cache_usage_perc` | gauge, fraction 0–1 |
| Waiting / running requests, \|B_decode(D_j)\| | `vllm:num_requests_waiting`, `vllm:num_requests_running` | gauges; on decode, waiting includes requests deferred on KV transfer (`vllm:num_requests_waiting_by_reason`) |
| Q_tokens(P_i) | none in V1 | control plane in-flight prefill ledger (uncached tokens dispatched to P_i, not yet prefilled); cross-check against `vllm:num_requests_waiting` × `rate(vllm:request_prefill_kv_computed_tokens_sum[1m]) / rate(vllm:request_prefill_kv_computed_tokens_count[1m])` |
| Uncached prefill tokens per request | `vllm:request_prefill_kv_computed_tokens_bucket` | histogram; excludes cached tokens |
| Preemptions | `vllm:num_preemptions_total` | counter |
| Local prefix cache | `vllm:prefix_cache_hits_total`, `vllm:prefix_cache_queries_total` | counters in tokens; local HBM only, so compare with predicted `shared_hbm` |
| Connector (Mooncake pool) prefix cache | `vllm:external_prefix_cache_hits_total`, `vllm:external_prefix_cache_queries_total` | counters in tokens; compare with predicted `shared_pool` |
| Token throughput | `vllm:prompt_tokens_total`, `vllm:generation_tokens_total` | counters |
| Aborts | `vllm:request_success_total{finished_reason="abort"}` | `finished_reason` ∈ `stop`, `length`, `abort` |
| Latency | `vllm:time_to_first_token_seconds_bucket`, `vllm:request_queue_time_seconds_bucket` | histograms |
| TPOT | `vllm:inter_token_latency_seconds_bucket` (one sample per streamed output), `vllm:request_time_per_output_token_seconds_bucket` (per request; 0 for requests with ≤ 1 output token) | histograms |
| Mooncake P→D transfers | `vllm:mooncake_xfer_time_seconds_bucket`, `vllm:mooncake_bytes_transferred_sum` / `_count`, `vllm:mooncake_num_descriptors_bucket` | histograms from vLLM's `kv_connector/v1/mooncake/stats.py` |
| Mooncake failures | `vllm:mooncake_num_failed_transfers_total`, `vllm:mooncake_num_failed_recvs_total`, `vllm:mooncake_num_kv_expired_reqs_total` | counters; expired = lease ran out before decode pulled |

Pre-V1 names (`gpu_cache_usage_perc`, `cpu_cache_usage_perc`, `time_per_output_token_seconds`, `gpu_prefix_cache_*`) and `num_prefill_tokens` (not exported by V1) are not used anywhere; `check_contract.py --section legacy` flags them.

Collector pattern: one V1 sample name per signal. Match on sample names, which keep the `_total` / `_sum` / `_count` suffixes, and mark the node's telemetry stale (never zero) when a required sample is missing.
```python
VLLM_SAMPLES: dict[str, str] = {
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "requests_waiting": "vllm:num_requests_waiting",
    "requests_running": "vllm:num_requests_running",
    "preemptions": "vllm:num_preemptions_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "external_prefix_cache_hits": "vllm:external_prefix_cache_hits_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "prefill_computed_tokens_sum": "vllm:request_prefill_kv_computed_tokens_sum",
    "prefill_computed_tokens_count": "vllm:request_prefill_kv_computed_tokens_count",
    "mooncake_bytes_sum": "vllm:mooncake_bytes_transferred_sum",
    "mooncake_failed_transfers": "vllm:mooncake_num_failed_transfers_total",
}
```
Alert expressions stay verbatim from CLAUDE.md. If a deployed worker does not export one of these names, first confirm it really runs the v0.34.0 image; if it does, tell the user and propose a CLAUDE.md edit instead of changing the alert on your own.

## Constants for the cost model
- KV bytes/token: `S_token = 2 · full_attention_layers · num_kv_heads · head_dim · dtype_bytes`. Qwen3.5-4B in BF16: 2·8·4·256·2 = 32,768 B.
- Recurrent state: `S_state = 56,623,104` B per saved copy (3 blocks; the raw state is 51,511,296 B and vLLM pads it to the page size) and `c_state` copies per request: 3 on a prefill worker (a cautious value), 1 on a decode worker (SI-035).
- `Bytes_weights` = 8.41 GB (text weights in BF16). The full checkpoint is 9.32 GB with the vision and MTP parts.
- `KV_capacity_bytes` per replica = `num_gpu_blocks` × block_size (576) × S_token (read from the startup log or `vllm:cache_config_info`), not GPU memory size. Don't use the log's "GPU KV cache size: N tokens" here: for hybrid models it already subtracts state blocks. With v0.34.0's extensible KV cache this number can change between restarts, so re-read it whenever a worker becomes WARM.
- `R_base` (prefill tokens/s) and decode TPOT vs batch size come from load tests (`vllm bench serve`), recorded in `docs/tuning-log.md` and loaded from `config.py`.
- `B_HBM_peak`: A100 40GB ≈ 1.555 TB/s. Use measured goodput when available.

## Declare Warm (warm.py)
1. `COLD` → pod scheduled; `LOADING` → `/health` passes (weights loaded; CUDA graphs captured at startup unless `--enforce-eager`).
2. Warm-up: send a few dummy prompts at several lengths (short, ~2K, ~8K tokens) to exercise every captured batch-size bucket.
3. For each new prefill/decode worker, run a P→D probe with a prompt longer than one block (> 576 tokens) through the router contract and assert `vllm:mooncake_bytes_transferred_sum` increased and `vllm:mooncake_num_failed_transfers_total` did not; cache `remote_engine_id` from the bootstrap `/query`.
4. Only then `WARM` (eligible for placement). `DRAINING` on preStop, scale-in or preemption guard; never place new hops on DRAINING nodes.

## Failure modes to recognize
- Decode request without `do_remote_prefill` → silent full recompute (correct output, high TTFT, zero Mooncake bytes). Without one of the other three fields → it hangs. Wrong engine id or expired transfer → it fails, because `kv_load_failure_policy` defaults to `fail` (table in SI-066).
- Mismatched block size/model/dtype between P and D → transfers fail (`vllm:mooncake_num_failed_recvs_total`).
- `vllm:mooncake_num_kv_expired_reqs_total` rising → decode legs arrive after lease expiry (slow hops or aborted pre-decode).
- Preemptions on decode → KV thrashing; the preemption guard (lifecycle.py) should drain the node before P0 is affected.

## Without GPUs
The fake vLLM worker (`fakes/vllm_worker`, fake-stack skill) reproduces this surface: the same flags and env, the metric names and labels above (`vllm_exported_metrics` in the observability catalog), KV events in the v0.34.0 ZMQ wire format, the bootstrap `/query` and MooncakeConnector contract including silent recompute and failed pulls, and every failure mode in this list as an injectable fault. For a real v0.34.0 API server without a GPU, use `vllm/vllm-openai-cpu:v0.34.0` (digest `sha256:1640fdc27ae499572f611ffd4dc55e0b07ce97608f33566d5834c98671b115d4`) with a small model to record parity fixtures; it cannot exercise the Mooncake connector path.
