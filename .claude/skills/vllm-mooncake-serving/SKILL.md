---
name: vllm-mooncake-serving
user-invocable: false
description: Verified facts for running disaggregated vLLM prefill/decode workers on the required image vllm/vllm:v0.34.0 (or vllm/vllm-openai:v0.34.0) with Mooncake - v0.34.0 upgrade notes, engine flags (prefix caching, MooncakeConnector producer/consumer, KV events, MultiConnector with Mooncake Store), vLLM V1 /metrics names as exported (including Mooncake connector metrics) and the collector name map, KV size and throughput constants for the cost model, CUDA-graph warm-up and P-to-D transfer probes, and failure modes. Use when writing vllm-prefill/decode manifests, collector scrapers, warm.py, or debugging vLLM/Mooncake behavior.
---

# vLLM + Mooncake serving

## Required version: `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (CLAUDE.md Part 2 §3)
Every prefill, decode and vLLM-hosting Ray pod runs v0.34.0 under either name. `vllm/vllm:v0.34.0` is the release's documented short alias of `vllm/vllm-openai:v0.34.0`; both resolve to the same manifest digest `sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` (amd64 + arm64, CUDA 13.0). Pick one name and use it on both roles; append `@sha256:20fdb089…1ce1` to either if you want digest pinning. Everything below was checked against the `v0.34.0` source tag (`vllm/v1/metrics/loggers.py`, `vllm/envs.py`, `vllm/config/kv_events.py`, `vllm/distributed/mooncake_store.py`, `kv_connector/factory.py`, `kv_connector/v1/mooncake/`). Moving to another version means editing CLAUDE.md first and re-checking every name here against the new tag.

v0.34.0 changes that matter here:
- Default `--block-size` is 64 (was 16). Pass `--block-size 64` explicitly on both roles; `config.py` and the control plane's block hashing use the same value.
- The extensible KV cache is on by default and sizes the cache from memory free after warm-up; leave `--gpu-memory-utilization` unset (an explicit value in (0.8, 1.0) that withholds ≥ 1 GiB logs a warning). Read KV capacity from the startup log, not from GPU memory size.
- Model Runner V2 is the only GPU runner; `VLLM_USE_V2_MODEL_RUNNER` set to anything but `1` fails at startup, so never set it.
- The image is built for CUDA 13.0: host drivers must support CUDA 13.0 (R580 branch or newer; `nvidia-smi` shows `CUDA Version: 13.0` or higher).
- Bundled `mooncake-transfer-engine` is 0.3.14; run `mooncake_master` from the same Mooncake release so master and clients speak the same RPC version.
- Ray is not in v0.34.0's requirements files. Check with `python3 -c "import ray; print(ray.__version__)"` inside the image before relying on it (see ray-kuberay).

## Engine flags (both roles)
- `--enable-prefix-caching` (CLAUDE.md requires it; exports `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total`).
- Prefill: `--kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'`; decode: `"kv_role":"kv_consumer"`. Add `"kv_connector_extra_config":{"kv_lease_duration": ...}` on **both** sides. The P→D transport is `kv_connector_extra_config.mooncake_protocol` (default `rdma`, NIC via `device_name`), separate from the store JSON `protocol` below; Ethernet-only clusters set both to `tcp`.
- KV events for reverse-sync: `--kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}'`.
- Shared pool (required by CLAUDE.md Part 2 §3): `MultiConnector` = [MooncakeConnector, MooncakeStoreConnector] (store role `kv_both` on prefill, `kv_consumer` on decode). Each connector creates its own transfer engine in v0.34.0; there is no engine-sharing option, so do not add `reuse_pd_transfer_engine` (v0.34.0 ignores it). `MOONCAKE_CONFIG_PATH` is mandatory for the store connector (startup fails without it) and points at the store JSON: `metadata_server`, `master_server_address` (`mooncake-store:50051`, served by `mooncake_master`), `protocol`, `device_name`, `mode`, `global_segment_size`, `local_buffer_size`, `enable_offload`, `tenant_id`. `protocol` defaults to `rdma`, so Ethernet-only clusters must set `tcp` explicitly (and `mooncake_protocol: tcp` for the P→D connector).
- One vLLM instance per 8-GPU node with `--tensor-parallel-size 8` is the default topology. Replicas spanning nodes need Ray (`--distributed-executor-backend ray`; see ray-kuberay).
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
- KV bytes/token: `S_token = 2 · num_layers · num_kv_heads · head_dim · dtype_bytes` (e.g. Llama-3-70B FP16/BF16: 2·80·8·128·2 = 327,680 B). With TP the per-GPU share is S_token/TP; use whole-replica values consistently.
- `KV_capacity_bytes` per replica = KV blocks reported at startup × block_size (64) × S_token (read from vLLM logs or `/metrics` cache config), not GPU memory size. With v0.34.0's extensible KV cache this number can change between restarts, so re-read it whenever a worker becomes WARM.
- `R_base` (prefill tokens/s) and decode TPOT vs batch size come from load tests (`vllm bench serve`), recorded in `docs/tuning-log.md` and loaded from `config.py`.
- `B_HBM_peak`: H100 SXM ≈ 3.35 TB/s per GPU; B200 ≈ 8 TB/s per GPU (multiply by TP). Use measured goodput when available.

## Declare Warm (warm.py)
1. `COLD` → pod scheduled; `LOADING` → `/health` passes (weights loaded; CUDA graphs captured at startup unless `--enforce-eager`).
2. Warm-up: send a few dummy prompts at several lengths (short, ~2K, ~8K tokens) to exercise every captured batch-size bucket.
3. For each new prefill/decode worker, run a P→D probe through the router contract and assert `vllm:mooncake_bytes_transferred_sum` increased and `vllm:mooncake_num_failed_transfers_total` did not; cache `remote_engine_id` from the bootstrap `/query`.
4. Only then `WARM` (eligible for placement). `DRAINING` on preStop, scale-in or preemption guard; never place new hops on DRAINING nodes.

## Failure modes to recognize
- Wrong P/D contract → silent full recompute on decode (correct output, high TTFT, zero Mooncake bytes).
- Mismatched block size/model/TP between P and D → transfers fail (`vllm:mooncake_num_failed_recvs_total`).
- `vllm:mooncake_num_kv_expired_reqs_total` rising → decode legs arrive after lease expiry (slow hops or aborted pre-decode).
- Preemptions on decode → KV thrashing; the preemption guard (lifecycle.py) should drain the node before P0 is affected.

## Without GPUs
The fake vLLM worker (`fakes/vllm_worker`, fake-stack skill) reproduces this surface: the same flags and env, the metric names and labels above (`vllm_exported_metrics` in the observability catalog), KV events in the v0.34.0 ZMQ wire format, the bootstrap `/query` and MooncakeConnector contract including silent recompute, and every failure mode in this list as an injectable fault. For a real v0.34.0 API server without a GPU, use `vllm/vllm-openai-cpu:v0.34.0` (digest `sha256:1640fdc27ae499572f611ffd4dc55e0b07ce97608f33566d5834c98671b115d4`) with a small model to record parity fixtures; it cannot exercise the Mooncake connector path.
