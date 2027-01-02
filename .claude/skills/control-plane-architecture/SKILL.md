---
name: control-plane-architecture
user-invocable: false
description: Architecture map of the Python asyncio control plane - request lifecycle through guard/admit/place/queue/hop, module interfaces, state ownership, background loops, request metadata contract (gateway headers and the `cp` body extension), rejection pipeline, config layout, and the SI-xxx defaults for ambiguous CLAUDE.md points. Use before designing or changing any control_plane module, when wiring main.py, or when unsure how capabilities interact.
---

# Control-plane architecture

## Request lifecycle
```
client ─► Envoy AI Gateway ─► control plane  POST /v1/chat/completions (OpenAI-compatible, SSE)
          authn, stamps x-tenant-id / x-tier, coarse per-tenant token budget (Redis RLS)
  guard.py   validate payload + max_model_len · compute-weighted token bucket (cost_units = n_compute_prefill + 4·max_tokens)
             · stamp RequestDeadline(created_mono_ms, deadline_mono_ms) · tag traffic_class
  admit.py   PriorityClass P0–P5 · Ψ · degrade (RAG chunk truncation, max_tokens clamp) · tenant KV share cap
             · tiered KV ceiling · turn-1 trajectory gate · phase-split shedding · effective-compute WRED · slack
             · reserve tenant KV tokens
  place.py   argmin Cost(P_i, D_j) over WARM, non-DRAINING nodes
  queue.py   lanes interactive > rag_heavy > batch (bounded aging) × DRR across tenants · RetentionScore eviction
             · queue-exit gate (disconnect, deadline ≥ predicted prefill+decode) · atomic quota release
             · at dispatch: place again, then count_steering once (SI-006, SI-057)
  hop.py     HopPlan (prefill_to_decode | prefill_queue_migration | colocated_no_hop) · delta-copy masking
             · prefill call (max_tokens=1, kv_transfer_params) · pre-decode gate · decode SSE with mid-stream abort
             · AtomicKVEvictor on abort, blocks kept on stop · Mooncake inter-turn pin on tool_calls
  ◄─ SSE to client; TTFT/TPOT/queue-wait histograms by traffic_class; outcome + tenant compute counters
```
Background (supervised `asyncio.TaskGroup` in `main.py` lifespan): collector poll (250–1000 ms) → EWMA → immutable `ClusterSnapshot`; KV-event subscriber (reverse-sync, ghost purge); limiter classifier; `lifecycle.py` (preemption guard, TTL/orphan sweeper, idle scale-in, scaling advisor every 10 s); `warm.py` state machine `COLD → LOADING → WARM → DRAINING`.

## Module interfaces (keep these seams stable)
| Module | Core API (pure unless noted) |
|---|---|
| `config.py` | `CPConfig` (pydantic-settings, env prefix `CP_`, nested delimiter `__`), grouped: `slo`, `admit`, `place`, `queue`, `hop`, `lifecycle`, `telemetry`, `redis`, `upstreams` (discovery, SI-031), `mooncake` (backend adapter, SI-032), `tokenizer` (SI-030) |
| `models.py` | Pydantic I/O: `ChatCompletionRequest` (+ `cp` extension), `NodeTelemetry`, `NodeConcurrencySnapshot`, `DisaggregatedPoolMetrics`; enums `TrafficClass`, `PriorityClass`, `Tier`, `WorkerState`, `HopType`, `ConcurrencyBottleneck`, `ScaleTarget`, `RejectStage` |
| `telemetry/ewma.py` | `Ewma(alpha, initial=None).update(x) -> float` (without an initial value, the first sample initializes) |
| `telemetry/collector.py` | `Collector.run()` (I/O); `snapshot() -> ClusterSnapshot`; `classify_gpu_concurrency_limiter(snap) -> (ConcurrencyBottleneck, theoretical_max)`; `reconcile(node_id, live_hashes) -> set[ghost]` |
| `telemetry/token_tracker.py` | `segment_blocks(messages, cp_meta, block_size) -> list[Segment]`; `attribute(segments, n_hbm, n_pool) -> Attribution`; `record(...)` |
| `capabilities/guard.py` | `validate(req, cfg) -> RequestContext`; `TokenBucket.try_consume(tenant, cost_units, now_ms)` (Redis Lua) |
| `capabilities/admit.py` | `classify(ctx) -> PriorityClass`; `cluster_pressure(snap) -> float`; pure `admit(ctx, snap, tenant_state, rng, cfg, pending_kv_tokens=...) -> AdmitDecision`; `AdmissionController.admit(ctx)`, `check_slack` and `dispatched`; `retention_score(...)`; `TenantKVLedger.reserve/release` |
| `capabilities/place.py` | pure `score_pairs(features, snap, cfg) -> PairScores` and `place(features, snap, cfg) -> Placement \| PlaceRejectReason`; `Placer.place(decision, snap, tokens_ahead=..., yielding_decode=...) -> Placement` (index lookups, raises `Rejection`; `try_place` returns the reason instead); `Placer.count_steering(placement, tier)` (once per request, at dispatch); `OutputLengths.observe/estimate` (N̂_out, SI-055) |
| `capabilities/queue.py` | `Dispatcher.wait_turn(decision, placement, receipt, http_req) -> Placement` (waits, runs the exit gate, raises `Rejection` or `ClientDisconnected` and then leaves nothing behind); `Dispatcher.tokens_ahead/waiting_tokens/migrated/colocated/prefilled/decoding/finished/run`; `FairQueue.push/pop_ready/evict_lowest_retention` (order only, no I/O); `exit_gate(item, http_req) -> GateResult` |
| `capabilities/hop.py` | pure `plan_hop(placement, index, snap, ctx=, cfg=) -> HopPlan`, `plan_migration`, `prefill_request` and `decode_request`; `HopExecutor.execute(decision, placement, body, http_req)` (I/O; an async generator that the caller must close; raises `ClientDisconnected`, `DeadlineExceeded` or `WorkerError` before its first yield); `AtomicKVEvictor.evict_blocks/sweep` and its session pins; `InteractiveStreams.yielding(snap, now_ms)` |
| `capabilities/warm.py` | `WorkerRegistry` (state machine, warm-up prompts, P→D transfer probe) |
| `capabilities/lifecycle.py` | `evaluate_disaggregated_scaling(pool_metrics) -> ScalingDecision`; preemption guard; sweeper loop |

## State ownership
| State | Owner | Store |
|---|---|---|
| `GlobalBlockIndex` (block hash → node set, tier HBM/pool, last_seen) | collector (writes from KV events/polls), hop evictor (purges) | in-process; rebuilt from vLLM KV-event replay on start |
| Tenant KV reservations | `admit.TenantKVLedger` | Redis (shared by CP replicas) with in-memory `StateStore` for tests |
| Compute token buckets | `guard.TokenBucket` | Redis Lua (`TIME`-based refill) |
| Inter-turn pins (session → blocks, expiry) | `hop` (create, release), `lifecycle` sweeper (renew, expire) | in-process (SI-063) + Mooncake read lease (SI-028) |
| `PendingRequests`: admitted requests that telemetry does not show yet, and the in-flight prefill ledger (source of Q_tokens, U_pending and the placed requests of SI-057) | `collector.py`; written by `admit` (add), the queue's `Dispatcher` (dispatch, and progress reported by `hop`) and the collector (fading) | in-process |
| Waiting requests, their lanes and DRR deficits | `queue.Dispatcher` | in-process |
| Mean output length per workload type (source of N̂_out) | `place.OutputLengths`, fed by `hop` when a stream ends normally | in-process |
| Worker states | `warm.WorkerRegistry` | in-process; exported via `/readyz` |
| Telemetry snapshot | collector | immutable dataclass swapped atomically each poll |

Run **one active control-plane replica per cluster** (plus a standby) unless tenants are consistently hashed to replicas at the gateway; DRR fairness and queue eviction assume a single queue.

## Request metadata contract (SI-019)
- Trusted headers set by Envoy (client-supplied copies are stripped at the gateway): `x-tenant-id`, `x-tier` (`paid|free`), optional `x-traffic-class`.
- Body extension `cp` (removed before forwarding to vLLM): `session_id`, `session_turn` (int ≥ 1), `agent_id`, `workload_type` (`chat|agent|rag_agent`), `is_rag`, `rag_tokens`, `rag_chunk_offsets` (list of `[start, end]` token offsets in descending relevance), `tool_schema_offset`, `deadline_ms`, `jct_budget_ms`, `traffic_class_hint` (can only lower the class, SI-018).
- Responses: OpenAI-compatible; rejections carry `X-CP-Reject-Stage`, `X-CP-Reject-Reason`, `X-CP-Priority-Class`, jittered `Retry-After`, and an OpenAI-style error body `{"error": {"type": "...", "code": "<reason>", "message": "..."}}`.

## Rejection pipeline
Capabilities raise `Rejection(stage, reason, http_status, priority_class, retry_after_s, tier, workload_type)`; the single FastAPI handler writes headers, increments `llm_cp_requests_rejected_total` and `llm_cp_requests_outcome_total{outcome="rejected"}`, and logs one JSON audit line (`event`, `stage`, `reason`, `tenant_id`, `tier`, `priority_class`, `traffic_class`, `n_total`, `n_compute`, `psi`, `retry_after_s`, `request_id`). Status codes: guard `invalid_payload`/`max_context_exceeded` → 400, `tenant_compute_bucket_exhausted` → 429, admit `tenant_kv_share_exceeded` → 429, every other shed/ceiling/place/queue rejection → 503.

## Where to look next
- Ambiguity defaults (units, Ψ aggregation, check ordering, counters): [reference/spec-interpretations.md](reference/spec-interpretations.md). Record adopted decisions as `### SI-NNN` in `docs/spec-interpretations.md`.
- Math: placement-cost-model and admission-control-policy skills; numbers: spec-oracle.
- KV state, hops, Mooncake contract: kv-cache-lifecycle. Tests: deterministic-testing. Metrics: observability-contract.
- Running without GPUs (fake vLLM workers, fake Mooncake/DCGM, compose and kind stacks): fake-stack. The control plane has no fake-specific code; environments differ only in the `upstreams`, `mooncake` and `tokenizer` config groups.
