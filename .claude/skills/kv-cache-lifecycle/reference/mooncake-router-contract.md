# vLLM + Mooncake P/D router contract

Verified against the `v0.34.0` source of `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/` and `vllm/distributed/mooncake_store.py`, the version CLAUDE.md Part 2 §3 requires (`vllm/vllm:v0.34.0`). Re-verify only if CLAUDE.md moves to another tag.

## Engine flags
Prefill (`role=prefill`):
```
vllm serve Qwen/Qwen3.5-4B --dtype bfloat16 --enable-prefix-caching --block-size 576 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer"}'
```
Decode (`role=decode`): same with `"kv_role":"kv_consumer"`. Both sides use `MooncakeConnector` (in v0.34.0 the decode side pulls KV from prefill; there is no separate pull connector and no `transfer_mode` option) with the same model/dtype/block size. Full flag list: vllm-mooncake-serving → "Serving target".
- `VLLM_MOONCAKE_BOOTSTRAP_PORT` (default 8998) must be unique per vLLM instance on a host.
- `kv_connector_extra_config.kv_lease_duration` (seconds, positive) must be set on both P and D; it bounds how long prefill holds KV for a decode that never arrives (aborted hops). In v0.34.0 decode renews the lease while a request waits to be scheduled.
- `kv_connector_extra_config.mooncake_protocol` selects the P→D transfer-engine transport (default `rdma`; `device_name` picks the NIC). It is independent of the store JSON `protocol`, so Ethernet-only clusters set `"mooncake_protocol": "tcp"` here as well as `"protocol": "tcp"` in the store JSON.
- Never set `WITH_NVIDIA_PEERMEM=1`: v0.34.0 defaults it to `0` and refuses to start with `1` while the extensible KV cache is on (the default), because `nvidia-peermem` cannot register that memory. Mooncake registers the KV cache through DMA-BUF instead.
- The image bundles `mooncake-transfer-engine` 0.3.14 (CUDA 13); no separate install.

## Prefill request (control plane → P*)
Copy the client's OpenAI body (minus the `cp` extension), then:
```json
{
  "stream": false,
  "max_tokens": 1,
  "max_completion_tokens": 1,
  "ignore_eos": true,
  "kv_transfer_params": {
    "do_remote_decode": true,
    "do_remote_prefill": false,
    "transfer_id": "xfer-<request_id>"
  }
}
```
Delete `stream_options`, `min_tokens`, `stop` and `stop_token_ids`. Prefill keeps the KV only if the request ends at its length limit, and v0.34.0 checks for a stop token first, so a first token that happens to be one would lose the KV. Everything that the chat template sees must be the same as in the decode request (SI-065). Headers: `X-Request-Id: <request_id>`, `X-data-parallel-rank: <rank>` when P* runs data parallel.

## Decode request (control plane → D*)
Original body (streaming as requested, with `stream_options.include_usage: true`), the output limit after all clamps in both `max_tokens` and `max_completion_tokens`, `min_tokens` not above it, plus:
```json
{
  "kv_transfer_params": {
    "do_remote_decode": false,
    "do_remote_prefill": true,
    "remote_bootstrap_addr": "http://<prefill-host>:<VLLM_MOONCAKE_BOOTSTRAP_PORT>",
    "remote_engine_id": "<engine id>",
    "transfer_id": "xfer-<request_id>"
  }
}
```
`remote_engine_id` comes from `GET http://<prefill-host>:<bootstrap-port>/query`, which returns `{"<dp_rank>": {"engine_id": "<id>", "worker_addr": {"<tp_rank>": {"<pp_rank>": "tcp://host:port"}}}}`; cache it per prefill worker in `warm.py` and refresh when the worker restarts (a restart changes the engine id). In v0.34.0 the prefill response carries no `kv_transfer_params` (the connector's `request_finished` returns `None` for them), so the control plane always builds the decode parameters itself; if a later version starts returning them, merge them into the decode request.

**Failure modes to test for:**
- **`do_remote_prefill` is missing or false:** no error. The decoder silently recomputes the prompt. Outputs stay correct but TTFT and decode load jump.
- **`remote_engine_id`, `remote_bootstrap_addr` or `transfer_id` is missing:** the decoder logs a warning, and the request hangs until somebody aborts it.
- **Unknown engine id, expired transfer or failed pull:** the request ends with an error, because `kv_load_failure_policy` in the `--kv-transfer-config` defaults to `fail`: a 5xx, or in a stream the role chunk, an `error` event and `[DONE]`. With `recompute`, it recomputes instead. Keep `fail` (SI-066).
- **`transfer_id` that the prefill worker does not know:** it waits for that prefill for `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480 s), then the request fails.

Warm-up must include a P→D probe, with a timeout, that asserts transfer happened (`vllm:mooncake_bytes_transferred_sum` increases and `vllm:mooncake_num_failed_transfers_total` does not) before a pair is marked WARM. The fake vLLM worker reproduces this behavior (including the `ignore_kv_params` and `fail_pull` faults), so the probe and the SilentKVRecompute runbook can be tested without GPUs (fake-stack skill).

## Shared pool (Mooncake Store) and composition
- Master: `mooncake_master --port 50051` (CLAUDE.md Part 2 §2). Port 50051 serves only the Store master; P→D transfers use each prefill worker's bootstrap port.
- Store connector config via `MOONCAKE_CONFIG_PATH` (mandatory; the store connector fails at startup without it):
  ```json
  {"mode": "embedded", "metadata_server": "P2PHANDSHAKE", "master_server_address": "mooncake-store:50051",
   "global_segment_size": "64GB", "local_buffer_size": "4GB", "protocol": "tcp", "device_name": "", "enable_offload": false}
  ```
  `protocol` defaults to `rdma` when omitted, so `"protocol": "tcp"` must be explicit on Ethernet-only clusters such as the A100 40GB target (CLAUDE.md Part 1 §2), together with `mooncake_protocol: tcp` for the P→D connector; expect higher transfer latency there. `mode` is `embedded` (each vLLM rank with the store connector contributes `global_segment_size` of host DRAM, so budget it per rank; 64GB fits a host with about 220 GiB of RAM) or `standalone-store` (`global_segment_size` must be 0; an external `mooncake_client` owns the pool and the SSD tier). `device_name_per_gpu` (list indexed by physical GPU) replaces `device_name` when each GPU has its own RDMA NIC.
- P/D plus pool (prefill only): `MultiConnector` with `MooncakeConnector` listed first and a store entry with `kv_role: kv_both`. Decode runs `MooncakeConnector` alone, so that it can reuse the attention blocks it holds (SI-058). On prefill, put `mooncake_protocol` and `kv_lease_duration` inside the MooncakeConnector entry's own `kv_connector_extra_config`; MultiConnector does not pass top-level values to its children. Each connector creates its own transfer engine in v0.34.0; `reuse_pd_transfer_engine` is not a v0.34.0 option.
- NVMe tier: back `global_segment_size`/offload with `/mnt/nvme/mooncake` on `role=kv-store` nodes (CLAUDE.md Part 1 §2).

## Metrics exported by the connector
`vllm:mooncake_xfer_time_seconds_bucket`, `vllm:mooncake_bytes_transferred_sum` / `_count` (histograms), `vllm:mooncake_num_failed_transfers_total`, `vllm:mooncake_num_failed_recvs_total`, `vllm:mooncake_num_kv_expired_reqs_total` (lease expiries; a rising value means aborted or slow hops).
