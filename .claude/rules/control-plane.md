---
paths:
  - "control-plane/**"
  - "images/control-plane/**"
---

# Control plane (Python)

One async service does admission, queueing, routing and PD dispatch. It can run as several replicas, so anything that must stay consistent across requests lives in Redis, never in process memory.

## Stack and layout

Python 3.13 with uv, FastAPI on uvicorn, one shared `httpx.AsyncClient` (pooled keep-alive to vLLM), `redis.asyncio`, `prometheus_client`, pydantic-settings (env prefix `CP_`), and Hugging Face `tokenizers` for prompt token counts.

```
control-plane/src/control_plane/
  app.py        two listeners: :8080 API (/v1/chat/completions, /v1/completions, /healthz, /readyz)
                and :8081 admin (/metrics, /admin/errors, /admin/queue, /admin/endpoints, /admin/tenants/{id})
  config.py     Settings (CP_*); model registry read from the ConfigMap rendered from deploy/models.yaml
  admission/    tenant limits, token estimation, overload shedding
  queue/        Redis priority queue; waiting with a deadline and disconnect handling
  router/       endpoint discovery (EndpointSlices labelled role=prefill|decode), load snapshots, scoring
  dispatch/     PD two-phase calls, SSE relay, usage accounting
  errorlog/     structured records into the Redis error stream
  redis/        keys.py (the only place key names are built), lua/*.lua, client factory
  metrics.py    every cp_* metric is defined here
control-plane/tests/{unit,integration,fakes}/   fakes/fake_vllm.py emulates OpenAI SSE and the PD handshake
```

The admin port is never routed through the gateway. A NetworkPolicy admits traffic to :8080 only from the Envoy proxy pods, and that's what makes it safe to trust `x-tenant-id`. The service needs RBAC to list and watch EndpointSlices in `inference`.

## Redis contract

This is the initial design. Change it deliberately, updating this table and `redis/keys.py` in the same change.

All keys start with `CP_REDIS_PREFIX` (default `cp`). This is a single Redis, not Cluster; moving to Cluster needs hash tags on the keys that one script touches together.

| Subsystem | Key | Type | Notes |
|---|---|---|---|
| admission | `adm:inflight:{tenant}` | counter | Lua increments only while below the limit; release decrements and clamps at 0, because counters reset if Redis restarts |
| admission | `adm:tokens:{tenant}` | hash (token bucket) | reserve prompt + `max_tokens`; refund the unused part on completion |
| queue | `q:{model}` | ZSET | member is the request id; score is the priority band, then enqueue time |
| queue | `req:{request_id}` | hash | tenant, model, priority, estimated tokens, enqueued_at; TTL = queue deadline + margin |
| router | `rt:ep:{model}:{role}` | hash endpoint → JSON | running, waiting, kv_usage and ts scraped from vLLM `/metrics`; ignore snapshots older than a few seconds |
| router | `rt:inflight:{endpoint}` | counter | dispatched and not yet finished; the capacity check reads this |
| router | `rt:affinity:{model}:{prefix_hash}` | string → endpoint | prefill prefix-cache affinity; TTL in minutes |
| error log | `errors` | stream | `XADD … MAXLEN ~ 100000`; fields below |

Error record fields: `ts`, `request_id`, `tenant`, `model`, `phase` (one of admission, queue, route, prefill, kv_transfer, decode, stream, client), `endpoint`, `error_type`, `upstream_status`, `message` (at most 500 chars, never prompt text), `elapsed_ms`. `/admin/errors` and `/triage` rely on these names.

- Build keys only through `redis/keys.py`, so this table stays the complete picture.
- Any read-modify-write across keys is a Lua script in `redis/lua/`, registered once with `register_script`. Don't use WATCH/MULTI retry loops.
- Every key has a TTL or a bound (streams use MAXLEN). Redis runs with `maxmemory-policy noeviction`, because eviction would silently reset admission counters.
- Tests use a random prefix and delete only their own keys. Never call FLUSHDB.

## Request lifecycle

- **Reservations.** Admission slots, the queue entry and endpoint in-flight counts are acquired through async context managers, so release runs in `finally` on success, upstream error, timeout, `asyncio.CancelledError` and client disconnect. TTLs are only a backstop. Tests must cover a client disconnecting mid-stream.
- **Client disconnect** (for example the Open WebUI stop button): close the upstream httpx stream so vLLM aborts the request and frees its KV blocks, remove the request from the queue, and release its reservations.
- **Token estimate.** Count prompt tokens with the model's tokenizer (`asyncio.to_thread` for large prompts), then add `max_tokens`, or the registry default when the client omits it. If prompt plus `max_tokens` exceeds the model's `max_model_len`, reject early with 400 instead of letting vLLM fail.
- **Pass-through.** Unknown sampling fields go through unchanged, for example vLLM's `ignore_eos`, which load tests rely on. Drop any client-supplied `kv_transfer_params`; only the router sets them.
- **Streaming relay.** Forward SSE events as they arrive, without buffering. Inject `stream_options.include_usage=true` for accounting, and strip the usage-only final chunk if the client didn't ask for it.

## PD dispatch with Mooncake

vLLM V1 ships two Mooncake connectors: `MooncakeConnector` (prefill pushes KV into decode's memory) and `MooncakePullConnector` (decode pulls it). Both instances use the same connector name; `kv_role` is `kv_producer` on prefill and `kv_consumer` on decode.

The exchange follows vLLM's NIXL toy proxy (`tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`):
1. **Prefill request**: the client body with `max_tokens=1` (and `max_completion_tokens=1` if present) and `stream=false`. Remove `stream_options`, hold back `min_tokens`, and add `kv_transfer_params={"do_remote_decode": true, "do_remote_prefill": false, ...}`.
2. **Prefill response**: carries `kv_transfer_params`.
3. **Decode request**: the original body, with `stream` and `min_tokens` restored, plus those `kv_transfer_params`.
4. Send the same `X-Request-Id` on both phases.

Mooncake needs two things the toy proxy doesn't send (vllm PR 31034):

- a `transfer_id` shared by both phases
- the prefill pod's bootstrap address (pod IP and `VLLM_MOONCAKE_BOOTSTRAP_PORT`, default 8998) forwarded to decode

Without them, decode silently recomputes the prefill. Take the exact field names from the pinned vLLM version's `docs/features/mooncake_connector_usage.md` and the connector source under `vllm/distributed/kv_transfer/kv_connector/v1/`, not from memory. The integration test against real pods must assert that `vllm:mooncake_bytes_transferred` grew.

Decode has to pick up the KV before `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (default 480 s) expires on the prefiller. A rising `vllm:mooncake_num_kv_expired_reqs` means the router is delaying phase 2. If prefill fails, falling back to sending the full request to a decode pod is fine only if the pinned version lets a `kv_consumer` run its own prefill. Log `phase=prefill` either way.

## Errors and metrics

| Situation | Status | `error.code` |
|---|---|---|
| malformed request | 400 | `invalid_request` |
| prompt + max_tokens over `max_model_len` | 400 | `context_length_exceeded` |
| tenant over concurrency or token budget | 429 + `Retry-After` | `rate_limit_exceeded` |
| queue deadline, no healthy endpoint, shedding | 503 + `Retry-After` | `overloaded` |
| vLLM error or connection failure | 502 | `upstream_error` |
| vLLM timeout | 504 | `upstream_timeout` |

Metrics use the `cp_` prefix and low-cardinality labels: `model`, `role`, `phase`, `outcome`, `reason`, plus `tenant` only while tenants are a small fixed set. Never use request ids or prompt-derived values as labels. KEDA and the dashboards depend on these names:

- `cp_requests_total{model,outcome}`
- `cp_admission_rejections_total{model,reason}`
- `cp_queue_depth{model}`
- `cp_queue_wait_seconds{model}`
- `cp_ttft_seconds{model}`
- `cp_upstream_seconds{model,role}`
- `cp_inflight{model,role}`
- `cp_errors_total{model,phase}`

Latency histograms need buckets up to at least 600 s.

## Testing

- Unit tests do no I/O.
- Integration tests (`@pytest.mark.integration`) use a real Redis at `CP_TEST_REDIS_URL` (default `redis://localhost:6379/0`), because Lua and blocking semantics differ in fakes.
- `tests/fakes/fake_vllm.py` is an ASGI app that serves OpenAI-compatible SSE with configurable TTFT, inter-token delay and error injection, and echoes the prefill/decode `kv_transfer_params`. Admission, queue, router and dispatch must be fully testable on the laptop without a GPU.
- Concurrency tests run many simulated clients against fake_vllm and assert that counters return to zero and the queue drains.
