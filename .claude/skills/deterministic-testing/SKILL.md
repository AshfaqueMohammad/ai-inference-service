---
name: deterministic-testing
user-invocable: false
description: How to write deterministic pytest suites for the control plane - FakeClock and seeded RNG injection, isolated Prometheus CollectorRegistry assertions (histogram le labels), httpx MockTransport fakes for vLLM prefill/decode SSE and Mooncake, ASGITransport ingress tests, simulated client disconnects, fakeredis Lua, hypothesis invariants, oracle golden vectors, Tier 1 integration tests against in-process fake vLLM workers (SimClock, streaming InProcessTransport, in-memory KV-event bus), pytest markers for the test tiers, and the CLAUDE.md coverage map. Use when writing or fixing anything under control_plane/tests or fakes/tests or adding test fixtures.
---

# Deterministic testing

## Tooling (pyproject.toml)
```toml
[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio>=0.23", "hypothesis>=6", "fakeredis[lua]>=2.20", "asgi-lifespan>=2", "ruff", "mypy"]
fakes = ["uvicorn[standard]>=0.30", "pyzmq>=26", "msgspec>=0.18", "pyyaml>=6"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["control_plane/tests", "fakes/tests"]
markers = [
  "integration: control plane + in-process fakes (Tier 1)",
  "stack: needs dev/docker-compose.yaml running (Tier 2)",
  "kind: needs the kind cluster with k8s/overlays/dev-fake (Tier 3)",
]
addopts = "-q --strict-markers -m 'not stack and not kind'"
```
Tiers (CLAUDE.md Part 4 §2): Tier 0 unit and Tier 1 `integration` run on every change (the Stop hook runs them); `stack` and `kind` tests run only on request (`python -m pytest -m stack`) and skip with a clear message when the stack is not reachable.

## Core fixtures (control_plane/tests/conftest.py)
```python
@dataclass
class FakeClock:
    now_ms: float = 1_000_000.0
    def monotonic_ms(self) -> float: return self.now_ms
    def advance(self, ms: float) -> None: self.now_ms += ms
    async def sleep_ms(self, ms: float) -> None:      # background loops call clock.sleep_ms
        self.now_ms += ms
        await asyncio.sleep(0)

class FixedRandom(random.Random):
    def __init__(self, value: float) -> None: super().__init__(0); self.value = value
    def random(self) -> float: return self.value          # WRED draw u, Retry-After jitter

@pytest.fixture
def clock() -> FakeClock: return FakeClock()

@pytest.fixture
def registry() -> CollectorRegistry: return CollectorRegistry()

@pytest.fixture
def metrics(registry): return build_metrics(registry)     # never the global REGISTRY

class FakeHTTPRequest:                                     # stands in for starlette Request
    def __init__(self, disconnect_after_calls: int | None = None) -> None:
        self.calls, self.limit = 0, disconnect_after_calls
    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.limit is not None and self.calls > self.limit
```

## Asserting metrics
```python
assert registry.get_sample_value(
    "llm_cp_requests_rejected_total",
    {"stage": "admit", "reason": "kv_ceiling_exceeded", "tier": "free", "priority_class": "P4", "workload_type": "agent"},
) == 1.0
assert registry.get_sample_value(
    "llm_cp_ttft_ms_bucket", {"traffic_class": "interactive", "tier": "paid", "priority_class": "P0", "le": "500.0"}
) == 1.0                                   # le is a formatted float: "15.0", "10000.0", "+Inf"
```
`get_sample_value` returns `None` for never-touched label sets; assert `in (None, 0.0)` for "not incremented". For p99_spread, observe known TTFTs per `traffic_class` and assert the bucket counts on both sides of the relevant boundary.

## Faking upstreams with httpx
```python
def vllm_handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    if body.get("kv_transfer_params", {}).get("do_remote_decode"):          # prefill leg
        assert body["max_tokens"] == 1 and body["stream"] is False
        return httpx.Response(200, json={"id": "x", "choices": [{"text": "", "finish_reason": "length"}],
                                         "usage": {"prompt_tokens": 4000, "completion_tokens": 1}})
    async def sse():                                                         # decode leg
        for tok in ("Hel", "lo"):
            yield f'data: {{"choices":[{{"delta":{{"content":"{tok}"}}}}]}}\n\n'.encode()
        yield b"data: [DONE]\n\n"
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse())

client = httpx.AsyncClient(transport=httpx.MockTransport(vllm_handler), base_url="http://vllm")
```
- Ingress tests: `httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://cp")`. ASGITransport does not run lifespan; wrap with `asgi_lifespan.LifespanManager(app)` or build the app with injected collaborators and no background loops.
- Mid-stream disconnect: pass `FakeHTTPRequest(disconnect_after_calls=1)` into the hop streamer and assert `aclose` happened (wrap the response stream and record close) and `llm_cp_timeout_work_prevented_total{gate="mid_decode_stream", reason="client_disconnected"}` incremented.
- Deadline gates: build `RequestDeadline` from the FakeClock, `clock.advance(...)` past `predicted_prefill_ms + predicted_decode_ms`, and assert the queue-exit / pre-decode abort plus saved/wasted token counters.
- Redis: `fakeredis.FakeAsyncRedis()` (Lua via the `[lua]` extra) or the in-memory `StateStore` implementation for unit tests.

## Tier 1: the control plane against in-process fake workers
Unit tests with `MockTransport` check one capability; Tier 1 tests (`control_plane/tests/integration/`, marker `integration`) run the whole app against `FakeWorker`s from `fakes/vllm_worker` (spec: fake-stack → `reference/fake-vllm-worker.md`). Nothing touches the network or the wall clock.
```python
@pytest.fixture
async def cluster(sim: SimClock, registry):
    bus = InMemoryKVEventBus()
    pool = InMemoryMooncakeBackend(clock=sim)
    workers = {
        "vllm-prefill-0:8000": FakeWorker.prefill("prefill-0", profile="tiny-pressure", seed=1, clock=sim, bus=bus, pool=pool),
        "vllm-decode-0:8000": FakeWorker.decode("decode-0", profile="tiny-pressure", seed=2, clock=sim, bus=bus, pool=pool),
    }
    app = build_app(CPConfig(_env_file=None, upstreams={"discovery": "static", "static_workers": static_workers(workers)},
                             mooncake={"backend": "memory"}, tokenizer={"mode": "bytes"}),
                    clock=sim, registry=registry, transport=InProcessTransport(workers), kv_event_source=bus,
                    mooncake=pool, state_store=InMemoryStateStore())
    async with LifespanManager(app):
        await sim.run_for(30_000)                      # startup delay + warm-up probes, in virtual time
        yield app, workers

@pytest.mark.integration
async def test_second_turn_routes_to_cached_prefill(cluster, sim, registry):
    ...
```
- `SimClock` replaces `FakeClock` here: background loops and fake engines call `await clock.sleep_ms(ms)` and park on a timer heap; `await sim.run_for(ms)` advances virtual time event by event. `FakeClock.sleep_ms` (instant advance) is only for single-task unit tests.
- Send client requests through `InProcessTransport` to the ingress as well, so SSE chunks arrive at their virtual times; `httpx.ASGITransport` buffers whole responses and hides TTFT and mid-stream disconnects.
- Assert mechanisms, not speed: counters in `registry`, the chosen `(P, D)` pair, `/fake/state` (live block hashes, held transfers, `unexpected_fields` such as a leaked `cp` key), and that the control-plane index equals the fake's live set after reconciliation. Latencies are profile artifacts.
- Good Tier 1 cases: P→D contract end to end (prefill `max_tokens=1`, decode params, zero recompute), ghost purge after `overflow_kv_events`, `worker-restart` re-warm, silent-recompute detection by the warm-up probe, mid-decode disconnect cleanup, inter-turn pin and restore, preemption guard on `kv_pressure`, queue-exit and pre-decode deadline gates with real predicted times.
- Fakes have their own tests in `fakes/tests/` (surface parity, SSE shapes, KV-event wire format, P/D contract, engine model). A Tier 1 failure caused by a fake that disagrees with vLLM v0.34.0 is fixed in the fake.

## Golden values and invariants
- Expected numbers come from CLAUDE.md or `python .claude/skills/spec-oracle/scripts/spec_oracle.py ...`, pasted as literals with the formula term in a comment.
- Hypothesis invariants worth having: placement cost never NaN and non-decreasing in Q_tokens/ρ/U_KV; `P_shed` non-decreasing in Ψ and in N_compute (γ > 0); exactly one label at 1.0 in each one-hot gauge; tenant ledger never negative and equal to active reservations after any reserve/release/evict sequence (`RuleBasedStateMachine`); after `AtomicKVEvictor.evict_blocks`, `longest_prefix` never counts purged hashes even when the physical free raises; DRR served tokens per backlogged tenant differ by at most quantum + max request size.

## CLAUDE.md coverage map
| Required by CLAUDE.md | File |
|---|---|
| placement math, eviction-risk, fast-lane bias | test_placement.py |
| WRED curves, chunk truncation, tiered KV ceilings, tenant KV caps, phase shedding | test_admit.py |
| DRR fair queuing, queue-exit deadline gate, quota release | test_admit.py or test_queue.py |
| HopPlan delta-copy masking, prefill_queue_migration, pre-decode/mid-decode gates, inter-turn pinning, AtomicKVEvictor index-first | test_placement.py / test_hop.py |
| vLLM HBM reverse-sync reconciliation, limiter classification, scaling advisor | test_telemetry.py / test_lifecycle.py |
| shared vs unique attribution, stage rejection headers, p99_spread histograms | test_telemetry.py |
| end-to-end flows across capabilities (hop contract, reverse-sync, deadline gates, pinning, preemption guard) | integration/ (Tier 1, marker `integration`) |
| fake fidelity to vLLM v0.34.0 / DCGM (metrics, SSE, KV events, P/D contract, engine) | fakes/tests/ |
The three CLAUDE.md files must exist and stay green; additional files are welcome.
