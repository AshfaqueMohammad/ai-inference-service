---
paths:
  - "control_plane/tests/**"
  - "fakes/tests/**"
  - "tests/**"
---

# Test conventions

- Tiers and markers (CLAUDE.md Part 4 §2): unit tests (Tier 0) and `integration` tests (Tier 1, `control_plane/tests/integration/`) run by default and never need Docker or a network; `stack` (compose) and `kind` tests are deselected by default (`-m "not stack and not kind"`) and must skip cleanly when their stack is not running.
- Tests are deterministic: inject `FakeClock` (unit) or `SimClock` (Tier 1) and a seeded `random.Random`; never `sleep`, never hit the network, never depend on wall-clock or test order. `asyncio_mode = "auto"`.
- Every metric assertion uses a fresh `CollectorRegistry` from `build_metrics(registry)` and `registry.get_sample_value(...)`. Histogram `le` labels are formatted floats (`"500.0"`, `"+Inf"`).
- Unit tests fake HTTP upstreams (vLLM prefill/decode, Mooncake, Prometheus) with `httpx.MockTransport`. Tier 1 tests route the control plane's clients to in-process `FakeWorker`s through the streaming `InProcessTransport` (not `httpx.ASGITransport`, which buffers whole responses) and feed KV events through `InMemoryKVEventBus`. The ingress is exercised with `httpx.ASGITransport` only for non-streaming assertions. Client disconnects are simulated with a fake `is_disconnected` coroutine or by closing the streamed response.
- Redis-backed logic uses `fakeredis` (with Lua support) or an in-memory `StateStore` implementation.
- Expected numbers come from CLAUDE.md or from `spec_oracle.py` golden vectors, written as literals with a comment naming the formula term (e.g. `# Ψ_evict = max(0, ΔB_new − B_free)·(1+10·R_prot)`). Never compute the expected value with the code under test.
- Required coverage areas are listed in CLAUDE.md "Coding Standards & Execution Order"; keep them in `test_placement.py`, `test_admit.py`, `test_telemetry.py` (add focused files such as `test_queue.py`, `test_hop.py`, `test_lifecycle.py` when those grow).
- Test boundaries on both sides of every threshold (e.g. U_KV = 0.9199 vs 0.9201; Ψ exactly at Ψmin and Ψmax).
- Tier 1 tests assert control-plane mechanisms (counters, routing choices, gates, index state against `/fake/state`), never absolute latencies from fake profiles.
- Do not loosen assertions, add `skip`/`xfail`, or widen tolerances to get green; fix the code or ask.
