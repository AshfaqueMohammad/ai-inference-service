---
paths:
  - "control_plane/**/*.py"
  - "pyproject.toml"
---

# Python control plane conventions

## Types and data
- Python 3.11+, `mypy --strict` clean. No `Any` in public signatures; use `Protocol` for injected collaborators (clock, RNG, HTTP client, state store, vLLM/Mooncake clients).
- Pydantic v2 models only at I/O boundaries (`models.py`: request bodies, scraped telemetry, config via `pydantic-settings`). Hot-path values (`NodeTelemetry`, `PlacementScore`, `HopPlan`, `RequestDeadline`) are `@dataclass(frozen=True, slots=True)`.
- Enumerations from the spec (`traffic_class`, `PriorityClass` P0–P5, `ConcurrencyBottleneck`, `ScaleTarget`, `hop_type`, rejection `stage`/`reason`, worker state `COLD→LOADING→WARM→DRAINING`) are `StrEnum`s whose values equal the spec strings, so they can be used directly as Prometheus label values.

## Async and time
- Never block the event loop: no `time.sleep`, `requests`, sync Redis, or heavy CPU in request handlers. Use `httpx.AsyncClient` (one shared client per upstream, explicit timeouts), `redis.asyncio`, `asyncio.TaskGroup` for supervised background loops (collector, lifecycle, sweeper, scaling advisor).
- All time comes from an injected `Clock` exposing `monotonic_ms()`. `RequestDeadline` uses monotonic ms only; wall-clock is for logs. All randomness (WRED drop, Retry-After jitter) comes from an injected `random.Random`.
- Never swallow `asyncio.CancelledError`; streaming paths use `try/finally` with `await resp.aclose()`.

## Structure
- Dependency direction: `telemetry` ← `capabilities` ← `main`. Capabilities do not import FastAPI. `main.py` wires objects and owns lifespan.
- Placement, admission, WRED, retention score, limiter classification and scaling math are **pure functions** over snapshots (inputs in, numbers out) so `spec_oracle.py` and tests can check them directly. Side effects (metrics, Redis, HTTP) happen in thin orchestration code around them.
- Shared mutable state (`GlobalBlockIndex`, tenant KV reservations, pin registry) has one owner with synchronous mutation methods (atomic under asyncio); no awaits between "check" and "mutate".
- No fake-specific code paths (CLAUDE.md Part 4 §5): never branch on "fake", "dev" or "test", never call `/fake/*` endpoints, never import `fakes`. Environment differences are configuration only: upstream discovery (`kubernetes` | `static`, SI-031), the Mooncake backend adapter (`store` | `fake-http` | `memory`, SI-032), the tokenizer (`hf` | `bytes`, SI-030) and the KV-event transport (ZMQ or an injected in-memory bus).

## Rejections and metrics
- Every rejection raises one `Rejection(stage, reason, http_status, priority_class, retry_after_s)` type. A single FastAPI exception handler sets `X-CP-Reject-Stage`, `X-CP-Reject-Reason`, `X-CP-Priority-Class`, jittered `Retry-After`, increments `llm_cp_requests_rejected_total` + `llm_cp_requests_outcome_total`, and emits one structured JSON audit log line. Capabilities never build HTTP responses themselves.
- Prometheus metrics are declared only in `telemetry/metrics.py` and `telemetry/token_tracker.py`, with literal names, label tuples and bucket lists matching `metrics_catalog.json`. Construct them through a `build_metrics(registry)` factory so tests get an isolated `CollectorRegistry`.
- Keep label cardinality bounded: `tenant_id`/`agent_id` labels go through a top-N allowlist with `__other__` overflow; never use request ids, session ids or prompt hashes as labels.
- Never log prompt text, completions, tool arguments or credentials; log token counts and block-hash prefixes.
