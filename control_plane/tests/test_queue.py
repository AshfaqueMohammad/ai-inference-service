"""Lanes, DRR, retention eviction, the exit gate and dispatch (CLAUDE.md Part 3 §4 `queue.py`; SI-023, SI-060, SI-061).

Unless a test says otherwise, a request has 1,000 uncached prompt tokens and at most 200 output tokens. It reserves
1,000 + 200 + 1,728 = 2,928 KV tokens, is charged 1,000 + 4 * 200 = 1,800 units, and comes from the Paid `tenant-a`.
"""

from __future__ import annotations

import asyncio
import gc
import itertools
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from control_plane.capabilities.guard import charge_compute
from control_plane.capabilities.place import Placement, PlacementTerms, Steering
from control_plane.capabilities.queue import FairQueue, GateResult, QueueItem, exit_gate
from control_plane.config import CPConfig, QueueConfig
from control_plane.models import (
    ClientDisconnected,
    PriorityClass,
    Rejection,
    RequestContext,
    Tier,
    TimeoutReason,
    TrafficClass,
    WorkerState,
)
from control_plane.state_store import InMemoryStateStore
from control_plane.telemetry.metrics import CPMetrics, build_metrics
from control_plane.tests.conftest import (
    FakeClock,
    FakeHTTPRequest,
    Flow,
    PrefixIndex,
    admitted,
    cluster,
    decode_node,
    make_context,
    occupy,
    prefill_node,
    prompt,
    touched,
)

P0, P1, P2, P3, P4, P5 = PriorityClass
INTERACTIVE, RAG_HEAVY, BATCH = TrafficClass

FORECAST = Placement(  # takes 300 ms until decoding starts, and 1,000 ms in total
    prefill="p0",
    decode="d0",
    n_hit_hbm=0,
    n_hit_pool=0,
    n_compute=1000,
    n_out_est=200,
    prefill_blocks=11,
    decode_blocks=6,
    terms=PlacementTerms(ttft_ms=300.0, tpot_penalty_ms=0.0, phi_oom=2.0, psi_evict=0.0, psi_fastlane=0.0, cost=400.0),
    predicted_decode_ms=700.0,
    steering=Steering(eviction_avoided_blocks=0, fast_lane_reserved=False),
)


@pytest.fixture
def cfg(cfg: CPConfig) -> CPConfig:
    """Buckets do not refill, so that their level shows exactly what was charged and refunded."""
    guard = cfg.guard.model_copy(update={"bucket_refill_units_per_s": {Tier.PAID: 0.0, Tier.FREE: 0.0}})
    return cfg.model_copy(update={"guard": guard})


def test_queue_constants_match_spec(cfg: CPConfig) -> None:
    assert (cfg.queue.aging_promotion_ms, cfg.queue.quantum_tokens) == (2000.0, 4096)  # Part 3 §4
    assert cfg.model.max_num_seqs == 128  # Part 2 §3
    assert cfg.queue.prefill_window_tokens == 2304  # one step of --max-num-batched-tokens (SI-060)


# --------------------------------------------------------------------------- FairQueue: lanes and aging


@pytest.fixture
def queue(cfg: CPConfig, clock: FakeClock, metrics: CPMetrics) -> FairQueue:
    return FairQueue(cfg.queue, clock=clock, metrics=metrics)


def waiting(
    clock: FakeClock,
    request_id: str,
    n_compute: int = 1000,
    *,
    tenant: str = "a",
    tier: Tier = Tier.PAID,
    traffic_class: TrafficClass = INTERACTIVE,
    score: float = 0.0,
) -> QueueItem:
    """A request that joins the queue now."""
    ctx = make_context(clock, request_id=request_id, tenant_id=tenant, tier=tier, n_total=n_compute)
    return QueueItem(admitted(replace(ctx, traffic_class=traffic_class)), FORECAST, score, clock.now_ms)


def anyone(item: QueueItem, lane: int) -> Placement | None:
    return FORECAST


def everyone_but(*tenants: str) -> Callable[[QueueItem, int], Placement | None]:
    return lambda item, lane: None if item.ctx.identity.tenant_id in tenants else FORECAST


def drain(
    queue: FairQueue, judge: Callable[[QueueItem, int], Placement | None] = anyone, n: int | None = None
) -> list[str]:
    """Pop up to `n` items and return their ids."""
    items = itertools.islice(iter(lambda: queue.pop_ready(judge), None), n)
    return [item.ctx.request_id for item in items if item is not None]


def test_lanes_go_by_traffic_class(queue: FairQueue, clock: FakeClock) -> None:
    for request_id, traffic_class in (("batch", BATCH), ("rag", RAG_HEAVY), ("chat", INTERACTIVE)):
        queue.push(waiting(clock, request_id, traffic_class=traffic_class))
        clock.advance(1.0)
    assert len(queue) == 3
    assert drain(queue) == ["chat", "rag", "batch"]
    assert len(queue) == 0


def test_a_tenant_is_served_by_arrival_then_by_size(queue: FairQueue, clock: FakeClock) -> None:
    queue.push(waiting(clock, "long", 3000))
    queue.push(waiting(clock, "short", 1000))  # in the same millisecond
    queue.push(waiting(clock, "middle", 2000))
    clock.advance(1.0)
    queue.push(waiting(clock, "late", 10))
    assert drain(queue) == ["short", "middle", "long", "late"]


@pytest.mark.parametrize(("waited_ms", "order"), [(1999.0, ["rag", "batch"]), (2000.0, ["batch", "rag"])])
def test_batch_ages_into_the_rag_lane(queue: FairQueue, clock: FakeClock, waited_ms: float, order: list[str]) -> None:
    """Once there, it is ordered by arrival like everything else of its tenant."""
    queue.push(waiting(clock, "batch", traffic_class=BATCH))
    clock.advance(waited_ms)
    queue.push(waiting(clock, "rag", traffic_class=RAG_HEAVY))
    assert drain(queue) == order


def test_only_the_aged_items_of_a_tenant_move(queue: FairQueue, clock: FakeClock) -> None:
    for request_id in ("batch 1", "batch 2"):
        queue.push(waiting(clock, request_id, traffic_class=BATCH))
        clock.advance(1000.0)
    queue.push(waiting(clock, "rag", tenant="b", traffic_class=RAG_HEAVY))
    lanes: dict[str, int] = {}

    def remember_lane(item: QueueItem, lane: int) -> None:
        lanes[item.ctx.request_id] = lane

    assert queue.pop_ready(remember_lane) is None
    assert lanes == {"batch 1": 1, "rag": 1, "batch 2": 2}


def test_no_wait_is_long_enough_to_pass_interactive_requests(queue: FairQueue, clock: FakeClock) -> None:
    queue.push(waiting(clock, "batch", 1, tenant="b", traffic_class=BATCH))
    queue.push(waiting(clock, "rag", 1, tenant="c", traffic_class=RAG_HEAVY))
    clock.advance(1e6)
    queue.push(waiting(clock, "chat", 100_000))
    assert drain(queue)[0] == "chat"


# --------------------------------------------------------------------------- FairQueue: deficit round-robin


def test_long_request_waits_for_its_share(queue: FairQueue, clock: FakeClock, registry: CollectorRegistry) -> None:
    """30,000 tokens need 8 quanta of 4,096. Before its 8th visit, the other tenant has had 7: 28 requests of 1,000."""
    queue.push(waiting(clock, "long", 30_000, tenant="heavy", tier=Tier.FREE))
    for i in range(40):
        queue.push(waiting(clock, f"s{i}", tenant="light"))
    assert drain(queue) == [*(f"s{i}" for i in range(28)), "long", *(f"s{i}" for i in range(28, 40))]
    assert touched(registry) == {  # each of them let the other one go first 7 times
        "llm_cp_tenant_isolated_total{queue_drr_yield,free}": 7.0,
        "llm_cp_tenant_isolated_total{queue_drr_yield,paid}": 7.0,
    }


def test_tenants_take_turns_after_a_quantum(queue: FairQueue, clock: FakeClock) -> None:
    """4,096 tokens pay for two requests of 2,048 each, or for one of 3,000. The 1,096 left count for the next visit."""
    for i in range(4):
        queue.push(waiting(clock, f"a{i}", 2048, tenant="a"))
    for i in range(4):
        queue.push(waiting(clock, f"b{i}", 3000, tenant="b"))
    # b has 4,096, 1,096 + 4,096 = 5,192 and then, alone, enough for the rest
    assert drain(queue) == ["a0", "a1", "b0", "a2", "a3", "b1", "b2", "b3"]


def test_tenant_on_its_own_is_not_held_back(queue: FairQueue, clock: FakeClock, registry: CollectorRegistry) -> None:
    """Nobody is protected by letting it wait, so nothing is counted either, and it saves up less than a quantum."""
    queue.push(waiting(clock, "long", 30_000))
    clock.advance(1.0)
    queue.push(waiting(clock, "next", 2769))
    assert drain(queue, n=1) == ["long"]
    queue.push(waiting(clock, "other", tenant="b"))
    assert drain(queue) == ["other", "next"]  # 8 * 4,096 - 30,000 = 2,768
    assert touched(registry) == {"llm_cp_tenant_isolated_total{queue_drr_yield,paid}": 1.0}  # only now


def test_tenant_without_items_loses_its_deficit(queue: FairQueue, clock: FakeClock) -> None:
    queue.push(waiting(clock, "a1", tenant="a"))
    assert drain(queue) == ["a1"]  # 3,096 tokens are left over
    queue.push(waiting(clock, "a2", 5000, tenant="a"))
    queue.push(waiting(clock, "b1", tenant="b"))
    assert drain(queue) == ["b1", "a2"]


@pytest.mark.parametrize(("n_compute", "order"), [(3096, ["a2", "b3"]), (3097, ["b3", "a2"])])
def test_tenant_that_cannot_run_keeps_its_deficit_and_its_place(
    queue: FairQueue, clock: FakeClock, registry: CollectorRegistry, n_compute: int, order: list[str]
) -> None:
    """a1 leaves 4,096 - 1,000 = 3,096 tokens. Being passed over adds nothing to that, and counts as no yield."""
    queue.push(waiting(clock, "a1", tenant="a"))
    queue.push(waiting(clock, "a2", n_compute, tenant="a"))
    for i in (1, 2, 3):
        queue.push(waiting(clock, f"b{i}", tenant="b"))
    assert drain(queue, n=1) == ["a1"]
    assert drain(queue, everyone_but("a"), n=2) == ["b1", "b2"]
    assert queue.pop_ready(everyone_but("a", "b")) is None
    assert touched(registry) == {}
    assert drain(queue) == order


def test_each_tenant_is_judged_once_per_pop(queue: FairQueue, clock: FakeClock) -> None:
    """Judging is a placement. Only the first item of a tenant is asked about, and then only while nobody runs."""
    queue.push(waiting(clock, "a1", 30_000, tenant="a"))
    queue.push(waiting(clock, "b1", 20_000, tenant="b"))
    clock.advance(1.0)
    queue.push(waiting(clock, "b2", tenant="b"))
    queue.push(waiting(clock, "c1", tenant="c", traffic_class=BATCH))
    judged = []

    def judge(item: QueueItem, lane: int) -> Placement | None:
        judged.append((item.ctx.request_id, lane))
        return FORECAST if lane == 0 else None

    popped = queue.pop_ready(judge)
    assert popped is not None
    assert popped.ctx.request_id == "b1"  # 5 quanta against 8
    assert judged == [("a1", 0), ("b1", 0)]


def test_popped_item_carries_its_new_placement(queue: FairQueue, clock: FakeClock) -> None:
    queue.push(waiting(clock, "r1"))
    elsewhere = replace(FORECAST, prefill="p1")
    item = queue.pop_ready(lambda item, lane: elsewhere)
    assert item is not None
    assert item.placement is elsewhere


@settings(derandomize=True, max_examples=200, deadline=None)
@given(
    backlogs=st.lists(
        st.lists(st.integers(1, 20_000), min_size=1, max_size=30),
        min_size=2,
        max_size=5,
    )
)
def test_backlogged_tenants_get_equal_service(backlogs: list[list[int]]) -> None:
    """Served tokens of tenants that always had work differ by at most a quantum and the largest request."""
    clock = FakeClock()
    queue = FairQueue(QueueConfig(), clock=clock, metrics=build_metrics(CollectorRegistry()))
    for tenant, sizes in enumerate(backlogs):
        for i, n_compute in enumerate(sizes):
            queue.push(waiting(clock, f"{tenant}-{i}", n_compute, tenant=str(tenant)))
        clock.advance(1.0)
    left = {str(tenant): len(sizes) for tenant, sizes in enumerate(backlogs)}
    served = dict.fromkeys(left, 0)
    bound = 4096 + max(map(max, backlogs))
    while all(left.values()):
        item = queue.pop_ready(anyone)
        assert item is not None
        served[item.ctx.identity.tenant_id] += item.ctx.n_compute
        left[item.ctx.identity.tenant_id] -= 1
        assert max(served.values()) - min(served.values()) <= bound
    assert len(drain(queue)) == sum(left.values())


# --------------------------------------------------------------------------- FairQueue: eviction


def test_full_queue_keeps_the_highest_scores(clock: FakeClock, metrics: CPMetrics) -> None:
    queue = FairQueue(QueueConfig(max_depth=3), clock=clock, metrics=metrics)
    low, middle, high = (waiting(clock, name, score=score) for name, score in (("l", 1.0), ("m", 2.0), ("h", 3.0)))
    assert [queue.push(item) for item in (low, high, middle)] == [None] * 3
    too_low, equal = waiting(clock, "too low", score=0.9), waiting(clock, "equal", score=1.0)
    assert queue.push(too_low) is too_low
    assert queue.push(equal) is equal  # it needs a strictly higher score
    better = waiting(clock, "better", score=1.1)
    assert queue.push(better) is low
    assert {item.ctx.request_id for item in queue} == {"m", "h", "better"}


def test_of_equal_scores_the_last_one_goes(clock: FakeClock, metrics: CPMetrics) -> None:
    queue = FairQueue(QueueConfig(max_depth=3), clock=clock, metrics=metrics)
    for request_id in ("first", "second", "third"):
        queue.push(waiting(clock, request_id, score=1.0))
        clock.advance(1.0)
    lost = queue.push(waiting(clock, "fourth", score=2.0))
    assert lost is not None
    assert lost.ctx.request_id == "third"


def test_eviction_goes_up_to_the_best_score(queue: FairQueue, clock: FakeClock) -> None:
    for request_id, score in (("a", 2.0), ("b", 1.0), ("c", 3.0), ("d", 1.0), ("e", 3.0)):
        queue.push(waiting(clock, request_id, score=score, tenant=request_id))
    evicted = [item.ctx.request_id for item in iter(queue.evict_lowest_retention, None) if item is not None]
    assert evicted == ["d", "b", "a"]
    assert drain(queue) == ["c", "e"]  # nothing is left that scores higher than these
    assert queue.evict_lowest_retention() is None


def test_removed_items_do_not_run(queue: FairQueue, clock: FakeClock) -> None:
    for request_id, traffic_class in (("a1", INTERACTIVE), ("a2", INTERACTIVE), ("a3", BATCH), ("a4", BATCH)):
        queue.push(waiting(clock, request_id, traffic_class=traffic_class))
    for request_id in ("a1", "a3", "a3", "unknown"):
        queue.remove(request_id)
    assert len(queue) == 2
    clock.advance(2000.0)
    queue.remove("a4")  # also after it has aged
    assert drain(queue) == ["a2"]


# --------------------------------------------------------------------------- FairQueue: tokens ahead


@pytest.mark.parametrize(
    ("tenant", "n_compute", "ahead"),
    [
        ("new", 1000, 4596),  # one round: a quantum for the heavy tenant and the 500 of the light one
        ("new", 4096, 4596),
        ("new", 4097, 8692),  # two rounds
        ("light", 1000, 4596),  # its own 500 and a quantum
        ("light", 3597, 8692),  # 500 + 3,597 = 4,097: two rounds
        ("heavy", 1000, 80_500),  # its own backlog, which takes 20 rounds
    ],
)
def test_tokens_ahead_within_a_lane(
    queue: FairQueue, clock: FakeClock, tenant: str, n_compute: int, ahead: int
) -> None:
    """A light tenant does not have to wait for the 80,000 tokens of a heavy one."""
    for i in range(20):
        queue.push(waiting(clock, f"h{i}", 4000, tenant="heavy"))
    queue.push(waiting(clock, "l", 500, tenant="light"))
    queue.push(waiting(clock, "b", 9000, tenant="batch", traffic_class=BATCH))
    assert queue.tokens_ahead(waiting(clock, "x", n_compute, tenant=tenant).ctx) == ahead


def test_tokens_ahead_in_the_lanes_above(queue: FairQueue, clock: FakeClock) -> None:
    """They count in full, whoever they belong to."""

    def ahead_of(traffic_class: TrafficClass) -> int:
        return queue.tokens_ahead(waiting(clock, "x", tenant="x", traffic_class=traffic_class).ctx)

    assert ahead_of(BATCH) == 0
    queue.push(waiting(clock, "batch", 300, tenant="c", traffic_class=BATCH))
    clock.advance(1999.0)
    queue.push(waiting(clock, "chat", 10_000, tenant="a"))
    queue.push(waiting(clock, "rag", 20_000, tenant="b", traffic_class=RAG_HEAVY))
    assert ahead_of(INTERACTIVE) == 4096
    assert ahead_of(RAG_HEAVY) == 14_096
    assert ahead_of(BATCH) == 30_300
    clock.advance(1.0)  # the batch request ages
    assert ahead_of(RAG_HEAVY) == 14_396


# --------------------------------------------------------------------------- exit gate


@pytest.mark.parametrize(
    ("waited_ms", "gone", "reason"),
    [
        (59_000.0, False, None),  # exactly the 1,000 ms of the placement are left
        (59_001.0, False, "insufficient_e2e_slack"),
        (59_999.0, False, "insufficient_e2e_slack"),
        (60_000.0, False, "deadline_expired"),
        (0.0, True, "client_disconnected"),
        (60_000.0, True, "client_disconnected"),
    ],
)
async def test_exit_gate(clock: FakeClock, waited_ms: float, gone: bool, reason: str | None) -> None:
    item = waiting(clock, "r1")
    clock.advance(waited_ms)
    gate = await exit_gate(item, FakeHTTPRequest(disconnect_after_calls=0 if gone else None))
    assert gate == GateResult(passed=reason is None, reason=TimeoutReason(reason) if reason else None)


# --------------------------------------------------------------------------- Dispatcher


@pytest.fixture
def busy(flow: Flow) -> str:
    """A request that fills the window of p0. New requests wait until the test reports its prefill."""
    return occupy(flow.pending, "p0", 2304)


async def settle() -> None:
    """Let every handler run until it ends or waits again."""
    for _ in range(5):
        await asyncio.sleep(0)


async def enqueue(
    flow: Flow,
    request_id: str,
    n_total: int = 1000,
    *,
    pclass: PriorityClass = P2,
    traffic_class: TrafficClass = INTERACTIVE,
    http_req: FakeHTTPRequest | None = None,
    **fields: Any,
) -> asyncio.Task[Placement]:
    """Start the handler of a charged, admitted and placed request where it joins the queue."""
    ctx = replace(prompt(flow.clock, n_total, request_id=request_id, **fields), traffic_class=traffic_class)
    receipt = await charge_compute(
        ctx, flow.cfg, bucket=flow.bucket, clock=flow.clock, rng=flow.rng, metrics=flow.metrics
    )
    decision = admitted(ctx, pclass)
    await flow.ledger.reserve(
        ctx.identity, request_id, decision.kv_tokens, lease_ms=65_000.0, cap_tokens=None, cluster_kv_tokens=823_680
    )
    flow.pending.add(request_id, decision.kv_tokens, expires_mono_ms=ctx.deadline.deadline_mono_ms + 5000.0)
    handler = asyncio.create_task(flow.dispatcher.wait_turn(decision, FORECAST, receipt, http_req or FakeHTTPRequest()))
    await settle()
    return handler


async def outcome(handler: asyncio.Task[Placement]) -> Placement:
    """Return the dispatched pair, or raise what the handler raised. Fails, rather than hangs, if it still waits."""
    await settle()
    assert handler.done()
    return handler.result()


async def refusal(handler: asyncio.Task[Placement]) -> Rejection:
    with pytest.raises(Rejection) as caught:
        await outcome(handler)
    assert (caught.value.stage, caught.value.http_status) == ("queue", 503)
    return caught.value


def with_queue(cfg: CPConfig, **fields: int) -> CPConfig:
    return cfg.model_copy(update={"queue": cfg.queue.model_copy(update=fields)})


PAID_UNITS, FREE_UNITS = 2_000_000.0, 600_000.0  # guard.bucket_capacity_units


@pytest.mark.parametrize(("queued", "runs"), [(0, True), (2303, True), (2304, False)])
async def test_prefill_window(flow: Flow, queued: int, runs: bool) -> None:
    occupied = occupy(flow.pending, "p0", queued)
    request = await enqueue(flow, "r1")
    assert request.done() is runs
    flow.dispatcher.prefilled(occupied)
    assert (await outcome(request)).prefill == "p0"
    assert flow.pending.queued_tokens("p0") == 1000


async def test_request_of_any_size_runs_on_an_idle_worker(flow: Flow) -> None:
    oversized, following = await enqueue(flow, "r1", 30_000), await enqueue(flow, "r2")
    assert (oversized.done(), following.done()) == (True, False)
    flow.dispatcher.prefilled("r1")
    await settle()
    assert following.done()


async def test_window_is_shared_in_priority_order(flow: Flow, busy: str) -> None:
    """Three requests of 1,000 tokens fit: the window opens at 2,000, and closes at 3,000."""
    batch = [await enqueue(flow, f"b{i}", traffic_class=BATCH, tenant_id="b") for i in range(2)]
    chats = [await enqueue(flow, f"c{i}") for i in range(2)]
    flow.dispatcher.prefilled(busy)
    await settle()
    assert [request.done() for request in (*chats, *batch)] == [True, True, True, False]


@pytest.mark.parametrize(
    ("running", "pending", "runs"), [(127, 0, True), (128, 0, False), (126, 1, True), (127, 1, False)]
)
async def test_decode_slots(flow: Flow, running: int, pending: int, runs: bool) -> None:
    """Above --max-num-seqs, vLLM itself would queue the request."""
    flow.snap = cluster(prefill_node(), decode_node())
    if pending:
        await enqueue(flow, "r0", 100)
    flow.poll(d0={"running_seqs": running})
    request = await enqueue(flow, "r1")
    assert request.done() is runs
    flow.poll(d0={"running_seqs": 100})
    flow.dispatcher.pump()
    assert (await outcome(request)).decode == "d0"


async def test_full_decode_worker_is_left_out(flow: Flow) -> None:
    """d0 is cheaper, but vLLM would let the request wait there."""
    flow.snap = cluster(prefill_node(), decode_node("d0", kv_cache_usage=0.3, running_seqs=128), decode_node("d1"))
    batch = await enqueue(flow, "batch", traffic_class=BATCH)
    assert (await outcome(batch)).decode == "d1"


async def test_request_waits_for_memory(flow: Flow, index: PrefixIndex, busy: str) -> None:
    """It is judged once per snapshot, because nothing changes for it in between."""
    request = await enqueue(flow, "r1")
    flow.poll(d0={"kv_cache_usage": 0.93})  # the OOM limit is 0.92
    flow.dispatcher.prefilled(busy)
    await settle()
    lookups = len(index.lookups)
    assert lookups > 0
    flow.dispatcher.pump()
    assert not request.done()
    assert len(index.lookups) == lookups
    flow.poll(d0={"kv_cache_usage": 0.91})
    flow.dispatcher.pump()
    assert (await outcome(request)).decode == "d0"


@pytest.mark.parametrize("state", [WorkerState.COLD, WorkerState.DRAINING])
async def test_request_waits_for_a_warm_worker(flow: Flow, busy: str, state: WorkerState) -> None:
    request = await enqueue(flow, "r1")
    flow.poll(d0={"state": state})
    flow.dispatcher.prefilled(busy)
    flow.poll(d0={"state": WorkerState.WARM}, p0={"state": state})
    flow.dispatcher.pump()
    await settle()
    assert not request.done()
    flow.poll(p0={"state": WorkerState.WARM})
    flow.dispatcher.pump()
    assert (await outcome(request)).prefill == "p0"


async def test_lower_lanes_do_not_take_the_memory_that_a_request_waits_for(flow: Flow, busy: str) -> None:
    """0.85 + 61,928 / 823,680 = 0.925 is beyond 0.92. Everybody else would fit."""
    big = await enqueue(flow, "big", 60_000)
    same_lane = await enqueue(flow, "chat", 500, tenant_id="b")
    batch = await enqueue(flow, "batch", 500, tenant_id="c", traffic_class=BATCH)
    batch_p0 = await enqueue(flow, "batch P0", 500, pclass=P0, tenant_id="d", traffic_class=BATCH)
    flow.poll(d0={"kv_cache_usage": 0.85})
    flow.dispatcher.prefilled(busy)
    await settle()
    # P0 may use memory up to 0.96, but what it takes has to drain again before the big request fits.
    assert [r.done() for r in (big, same_lane, batch, batch_p0)] == [False, True, False, False]
    big.cancel()
    await settle()
    assert (batch.done(), batch_p0.done()) == (True, True)  # at once, and not only with the next snapshot


@pytest.mark.parametrize(("waited_ms", "runs"), [(1999.0, True), (2000.0, False)])
async def test_aged_request_holds_back_the_lane_it_left(flow: Flow, busy: str, waited_ms: float, runs: bool) -> None:
    """At once, although it was judged in its old lane and the snapshot is still the same."""
    big = await enqueue(flow, "big", 60_000, traffic_class=BATCH)
    flow.poll(d0={"kv_cache_usage": 0.85})
    flow.dispatcher.prefilled(busy)
    flow.clock.advance(waited_ms)
    small = await enqueue(flow, "small", 500, tenant_id="b", traffic_class=BATCH)
    assert (big.done(), small.done()) == (False, runs)


async def test_p0_holds_back_p0(flow: Flow, busy: str) -> None:
    """0.89 + 65,184 / 823,680 = 0.969 is beyond the 0.96 of P0 on the prefill node. The batch request would fit."""
    big = await enqueue(flow, "big", 60_000, pclass=P0)
    batch = await enqueue(flow, "batch", 500, pclass=P0, tenant_id="b", traffic_class=BATCH)
    flow.poll(p0={"kv_cache_usage": 0.89})
    flow.dispatcher.prefilled(busy)
    await settle()
    assert (big.done(), batch.done()) == (False, False)
    flow.poll(p0={"kv_cache_usage": 0.80})
    flow.dispatcher.pump()
    await settle()
    assert (big.done(), batch.done()) == (True, False)  # the big one fills the window


async def test_closed_window_holds_nobody_back(flow: Flow, index: PrefixIndex, busy: str) -> None:
    """The chat waits for p0, which holds 28,800 of its 30,000 tokens. Meanwhile, the batch request can use p1."""
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node())
    index.tokens = {"p0": 28_800}
    chat = await enqueue(flow, "chat", 30_000)
    batch = await enqueue(flow, "batch", 500, traffic_class=BATCH)
    assert (await outcome(batch)).prefill == "p1"
    assert not chat.done()
    flow.dispatcher.prefilled(busy)
    assert (await outcome(chat)).prefill == "p0"
    assert flow.pending.queued_tokens("p0") == 1200  # only uncached tokens count in the window


async def test_request_declines_a_free_worker_once(flow: Flow, index: PrefixIndex, busy: str) -> None:
    """Judging is a placement, and every event of every request would otherwise repeat it for the whole queue."""
    flow.snap = cluster(*(prefill_node(p) for p in ("p0", "p1", "p2")), decode_node())
    other = occupy(flow.pending, "p2", 2304)
    index.tokens = {"p0": 28_800}
    chat = await enqueue(flow, "chat", 30_000)
    lookups = len(index.lookups)
    flow.dispatcher.pump()
    assert len(index.lookups) == lookups  # it has declined p1
    flow.dispatcher.prefilled(other)
    assert len(index.lookups) > lookups  # p2 is new
    lookups = len(index.lookups)
    flow.dispatcher.pump()
    assert len(index.lookups) == lookups
    flow.poll(p0={"sm_active": 0.5})
    flow.dispatcher.pump()
    assert len(index.lookups) > lookups  # a new snapshot can change everything
    assert not chat.done()


async def test_request_remembers_every_worker_it_declined(flow: Flow, index: PrefixIndex, busy: str) -> None:
    flow.snap = cluster(*(prefill_node(p) for p in ("p0", "p1", "p2")), decode_node())
    other = occupy(flow.pending, "p2", 2304)
    index.tokens = {"p0": 28_800}
    chat = await enqueue(flow, "chat", 30_000)  # declines p1
    flow.pending.discard(other)
    other = occupy(flow.pending, "p1", 2304)
    flow.dispatcher.pump()  # declines p2
    lookups = len(index.lookups)
    occupy(flow.pending, "p2", 2304)
    flow.dispatcher.finished(other)
    assert len(index.lookups) == lookups  # p1 is free again, and it has declined that one already
    assert not chat.done()


async def test_draining_worker_is_not_free(flow: Flow, index: PrefixIndex, busy: str) -> None:
    """No request can run there, so there is nothing to judge while the other worker is busy."""
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1", state=WorkerState.DRAINING), decode_node())
    request = await enqueue(flow, "r1")
    assert (request.done(), index.lookups) == (False, [])


async def test_request_takes_a_worker_that_becomes_free_first(flow: Flow) -> None:
    """It prefers p0, which has less to do, until p1 is done."""
    flow.snap = cluster(*(prefill_node(p) for p in ("p0", "p1", "p2")), decode_node())
    occupy(flow.pending, "p0", 2304)
    long = occupy(flow.pending, "p1", 30_000)
    flow.poll(p2={"kv_cache_usage": 0.93})  # free, but without memory
    request = await enqueue(flow, "r1")
    assert not request.done()
    flow.dispatcher.prefilled(long)
    assert (await outcome(request)).prefill == "p1"


# --------------------------------------------------------------------------- Dispatcher: memory pressure


@pytest.mark.parametrize(("n_total", "evicted"), [(1072, False), (1073, True)])
async def test_memory_pressure(flow: Flow, registry: CollectorRegistry, busy: str, n_total: int, evicted: bool) -> None:
    """U_KV + U_pending = 0.90 + (3,000 + n_total + 1,928) / 100,000 is 0.96, or just above it."""
    flow.poll(d0={"kv_cache_usage": 0.90, "kv_token_capacity": 100_000})
    low = await enqueue(flow, "low", 1072, pclass=P4, tier=Tier.FREE, tenant_id="free")
    high = await enqueue(flow, "high", n_total)
    assert (low.done(), high.done()) == (evicted, False)
    if evicted:
        assert (await refusal(low)).reason == "evicted_by_higher_retention"
        assert touched(registry) == {
            "llm_cp_ghost_entries_prevented_total{leaked_tenant_quota,evicted_by_higher_retention}": 1.0
        }
        assert await flow.held("free", Tier.FREE) == (0, FREE_UNITS)
        assert flow.pending.kv_tokens(flow.snap) == 3001


async def test_memory_pressure_evicts_no_more_than_needed(flow: Flow, busy: str) -> None:
    """Five requests of 2,928 tokens. 0.90 + 0.05856 is the most that stays below 0.96, which leaves two."""
    classes = {"r1": P2, "r2": P5, "r3": P0, "r4": P4, "r5": P1}
    requests = {request_id: await enqueue(flow, request_id, pclass=pclass) for request_id, pclass in classes.items()}
    flow.poll(d0={"kv_cache_usage": 0.90, "kv_token_capacity": 100_000})
    flow.dispatcher.pump()
    await settle()
    assert {request_id for request_id, request in requests.items() if not request.done()} == {"r3", "r5"}


@pytest.mark.parametrize("state", [WorkerState.WARM, WorkerState.DRAINING])
async def test_memory_bound_for_a_drained_worker_is_no_pressure(flow: Flow, state: WorkerState) -> None:
    """The draining worker leaves U_KV and the capacity, so what is on its way there has to leave U_pending."""
    flow.snap = cluster(prefill_node(), decode_node("d0", kv_cache_usage=0.5), decode_node("d1", kv_cache_usage=0.85))
    assert (await outcome(await enqueue(flow, "on its way", 96_000, pclass=P0))).decode == "d0"
    waiting = [await enqueue(flow, f"r{i}", 1000, pclass=pclass, tenant_id="b") for i, pclass in enumerate((P0, P2))]
    # Draining: 0.85 + 2 * 2,928 / 823,680 = 0.857. With the 97,928 tokens bound for d0, it would be 0.976.
    flow.poll(d0={"state": state})
    flow.dispatcher.pump()
    await settle()
    assert [request.done() for request in waiting] == [False, False]


async def test_memory_pressure_spares_requests_that_nobody_outranks(flow: Flow, busy: str) -> None:
    requests = [await enqueue(flow, f"r{i}", tenant_id=f"t{i}") for i in range(3)]
    flow.poll(d0={"kv_cache_usage": 0.99})
    flow.dispatcher.pump()
    await settle()
    assert not any(request.done() for request in requests)
    flow.poll(d0={"state": WorkerState.DRAINING})  # no WARM decode node, so no pressure is known
    flow.dispatcher.pump()
    await settle()
    assert not any(request.done() for request in requests)


@pytest.mark.parametrize(
    ("pclass", "session_turn", "survives"),
    [
        # w_tier + ln(1 + N_sunk) + 2 * 576 / 1,000 - 0.5 * 424 / 1,024, against 4 - 0.5 * 1,000 / 1,024 = 3.512
        (P4, 1, False),  # 2.945: a cached system prompt is no work of this session
        (P3, 2, True),  # 10.303: N_sunk is 576
        (P4, 2, True),  # 9.303: like the first one, so N_sunk alone decides
    ],
)
async def test_retention_counts_the_work_of_earlier_turns(
    cfg: CPConfig,
    clock: FakeClock,
    metrics: CPMetrics,
    index: PrefixIndex,
    pclass: PriorityClass,
    session_turn: int,
    survives: bool,
) -> None:
    flow = Flow(with_queue(cfg, max_depth=1), clock, metrics, index)
    occupy(flow.pending, "p0", 2304)
    session = await enqueue(flow, "session", pclass=pclass, tier=Tier.FREE, n_hit=576, session_turn=session_turn)
    newcomer = await enqueue(flow, "newcomer", tenant_id="b")
    assert (session.done(), newcomer.done()) == (not survives, survives)


# --------------------------------------------------------------------------- Dispatcher: every outcome


async def test_dispatch_keeps_what_the_request_holds(flow: Flow, registry: CollectorRegistry, busy: str) -> None:
    request = await enqueue(flow, "r1")
    flow.clock.advance(30.0)
    flow.dispatcher.prefilled(busy)
    placement = await outcome(request)
    assert (placement.prefill, placement.decode, placement.n_compute) == ("p0", "d0", 1000)
    assert await flow.held() == (2928, PAID_UNITS - 1800)
    assert touched(registry) == {}
    wait = {"traffic_class": "interactive", "tier": "paid"}
    assert registry.get_sample_value("llm_cp_queue_wait_ms_bucket", {**wait, "le": "25.0"}) == 0.0
    assert registry.get_sample_value("llm_cp_queue_wait_ms_bucket", {**wait, "le": "50.0"}) == 1.0
    # ΔU_in and ΔU_total: 1,000 + 5,184 and 1,000 + 200 + 1,728 tokens; 2 + 9 and 3 + 3 blocks
    loaded = flow.pending.added_to(flow.snap, tokens_ahead=0).nodes
    assert loaded["p0"].kv_cache_usage == pytest.approx(0.4 + 6184 / 823_680)
    assert loaded["d0"].kv_cache_usage == pytest.approx(0.5 + 2928 / 823_680)
    assert (loaded["p0"].free_blocks, loaded["d0"].free_blocks) == (89, 94)
    flow.dispatcher.finished("r1")
    assert flow.pending.kv_tokens(flow.snap) == 0


async def test_decode_worker_is_loaded_with_the_expected_output(flow: Flow) -> None:
    """ΔU_total uses N_out = min(max_tokens, 256) (SI-055), and the KV reservation the 4,000 tokens it may write."""
    await enqueue(flow, "r1", max_tokens=4000)
    loaded = flow.pending.added_to(flow.snap, tokens_ahead=0).nodes["d0"]
    assert loaded.kv_cache_usage == pytest.approx(0.5 + 2984 / 823_680)  # 1,000 + 256 + 1,728
    assert flow.pending.kv_tokens(flow.snap) == 6728  # 1,000 + 4,000 + 1,728


async def test_queue_wait_starts_when_the_request_joins(flow: Flow, registry: CollectorRegistry, busy: str) -> None:
    """Not on arrival: guard and admission have taken 1,000 ms before that (SI-021)."""
    ctx = prompt(flow.clock, 1000, request_id="r1")
    receipt = await charge_compute(
        ctx, flow.cfg, bucket=flow.bucket, clock=flow.clock, rng=flow.rng, metrics=flow.metrics
    )
    flow.clock.advance(1000.0)
    request = asyncio.create_task(flow.dispatcher.wait_turn(admitted(ctx), FORECAST, receipt, FakeHTTPRequest()))
    await settle()
    flow.clock.advance(30.0)
    flow.dispatcher.prefilled(busy)
    await outcome(request)
    wait = {"traffic_class": "interactive", "tier": "paid"}
    assert registry.get_sample_value("llm_cp_queue_wait_ms_sum", wait) == 30.0


async def test_start_of_the_transfer_ends_the_prefill(flow: Flow, busy: str) -> None:
    """Also when hop has not reported `prefilled`: the window opens at once. And the request starts to fade."""
    request = await enqueue(flow, "r1")
    flow.dispatcher.decoding(busy)
    assert (await outcome(request)).prefill == "p0"
    flow.pending.polled("d0")
    assert flow.pending.kv_tokens(flow.snap) == 2928
    flow.dispatcher.decoding("r1")
    flow.pending.polled("d0")
    assert flow.pending.kv_tokens(flow.snap) == pytest.approx(2049.6)  # (1 - 0.3) * 2,928


async def test_migrated_request_frees_its_first_worker(flow: Flow) -> None:
    """Hop sends r1 to p1, which finds 576 tokens in its cache. r2 can have p0 at once (SI-027)."""
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node())
    occupied = occupy(flow.pending, "p1", 2304)
    first = (await enqueue(flow, "r1", 2304)).result()
    second = await enqueue(flow, "r2")
    assert first.prefill == "p0"
    assert not second.done()
    flow.pending.discard(occupied)
    ctx = prompt(flow.clock, 2304, request_id="r1")
    flow.dispatcher.migrated(ctx, replace(first, prefill="p1", n_compute=1728))
    assert (await outcome(second)).prefill == "p0"
    assert (flow.pending.queued_tokens("p0"), flow.pending.queued_tokens("p1")) == (1000, 1728)
    assert flow.pending.sequences("d0") == 2


async def test_colocated_request_frees_the_decode_worker(flow: Flow) -> None:
    """r1 takes the last of 128 slots on d0, until hop runs all of it on p0 (SI-026)."""
    flow.snap = cluster(prefill_node(), decode_node(running_seqs=127))
    first = (await enqueue(flow, "r1", 400)).result()
    second = await enqueue(flow, "r2", 400)
    flow.poll()  # a request without a slot is tried again with every snapshot
    flow.dispatcher.pump()
    await settle()
    assert not second.done()
    flow.dispatcher.colocated(prompt(flow.clock, 400, request_id="r1"), first)
    flow.poll()
    flow.dispatcher.pump()
    await outcome(second)
    assert (flow.pending.sequences("p0"), flow.pending.sequences("d0")) == (1, 1)
    loaded = flow.pending.added_to(flow.snap, tokens_ahead=0).nodes["p0"]
    # r1 with its output and one state copy, 400 + 200 + 1,728, and r2 with three copies for its prefill, 400 + 5,184
    assert loaded.kv_cache_usage == pytest.approx(0.4 + (2328 + 5584) / 823_680)
    assert loaded.queued_prefill_tokens == 800
    assert flow.pending.kv_tokens(flow.snap) == 2328  # only r2: 400 + 200 + 1,728


@pytest.fixture
def small(cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, index: PrefixIndex) -> Flow:
    """A queue with one place, whose worker is busy."""
    flow = Flow(with_queue(cfg, max_depth=1), clock, metrics, index)
    occupy(flow.pending, "p0", 2304)
    return flow


async def test_refused_by_a_full_queue(small: Flow, registry: CollectorRegistry) -> None:
    first = await enqueue(small, "r1")
    second = await enqueue(small, "r2", pclass=P4, tier=Tier.FREE, tenant_id="free")
    rejection = await refusal(second)
    assert rejection.reason == "queue_full_low_retention"
    assert (rejection.priority_class, rejection.tier, rejection.workload_type) == ("P4", "free", "agent")
    assert rejection.retry_after_s == 16  # 2^4 s for P4 at psi 0.5
    assert rejection.message == "the queue is full"
    assert touched(registry) == {}  # main's handler counts the rejection
    assert await small.held("free", Tier.FREE) == (0, FREE_UNITS)
    assert small.pending.kv_tokens(small.snap) == 2928  # only r1
    assert not first.done()


async def test_evicted_from_a_full_queue(small: Flow, registry: CollectorRegistry) -> None:
    first = await enqueue(small, "r1", pclass=P4, tier=Tier.FREE, tenant_id="free")
    assert await small.held("free", Tier.FREE) == (2928, FREE_UNITS - 1800)
    second = await enqueue(small, "r2")
    assert (await refusal(first)).reason == "evicted_by_higher_retention"
    assert touched(registry) == {
        "llm_cp_ghost_entries_prevented_total{leaked_tenant_quota,evicted_by_higher_retention}": 1.0
    }
    assert await small.held("free", Tier.FREE) == (0, FREE_UNITS)
    assert small.pending.kv_tokens(small.snap) == 2928
    assert not second.done()


async def test_quota_that_was_already_free_is_not_counted(small: Flow, registry: CollectorRegistry) -> None:
    first = await enqueue(small, "r1", pclass=P4)
    await small.ledger.release("tenant-a", "r1")  # for example because its lease has ended
    await enqueue(small, "r2", tenant_id="b")
    assert (await refusal(first)).reason == "evicted_by_higher_retention"
    assert touched(registry) == {}


@pytest.mark.parametrize(
    ("waited_ms", "reason"),
    [
        # 133.3 ms of prefill, 89.4 ms of transfer and 2,828.9 ms of decoding: 3,051.6 ms in total
        (56_948.0, None),
        (56_949.0, "insufficient_e2e_slack"),
        (60_000.0, "deadline_expired"),
    ],
)
async def test_deadline_at_dispatch(
    flow: Flow, registry: CollectorRegistry, busy: str, waited_ms: float, reason: str | None
) -> None:
    """The gate uses the new placement. The forecast of 1,000 ms would let all but the last one pass."""
    request = await enqueue(flow, "r1", n_hit=576)  # charged 424 + 800 units
    flow.clock.advance(waited_ms)
    flow.dispatcher.prefilled(busy)
    await settle()
    if reason is None:
        assert (await outcome(request)).prefill == "p0"
        assert touched(registry) == {}
        return
    assert (await refusal(request)).reason == "queue_ttft_deadline_expired"
    assert touched(registry) == {
        f"llm_cp_timeout_work_prevented_total{{queue_exit,{reason},paid}}": 1.0,
        "llm_cp_saved_prefill_tokens_total{queue_exit,paid}": 424.0,
        "llm_cp_ghost_entries_prevented_total{leaked_tenant_quota,queue_ttft_deadline_expired}": 1.0,
    }
    assert await flow.held() == (0, PAID_UNITS)
    assert (flow.pending.kv_tokens(flow.snap), flow.pending.queued_tokens("p0")) == (0, 0)


async def test_client_that_left(flow: Flow, registry: CollectorRegistry, busy: str) -> None:
    """Not a rejection: nobody is left to answer, and it keeps its charge (SI-046)."""
    older = await enqueue(flow, "older", 3000, traffic_class=BATCH, tenant_id="b")
    flow.clock.advance(1.0)
    request = await enqueue(flow, "r1", http_req=FakeHTTPRequest(disconnect_after_calls=0))
    flow.dispatcher.prefilled(busy)
    await settle()
    with pytest.raises(ClientDisconnected):
        await outcome(request)
    assert touched(registry) == {  # and no bypass, because it did not run
        "llm_cp_timeout_work_prevented_total{queue_exit,client_disconnected,paid}": 1.0,
        "llm_cp_saved_prefill_tokens_total{queue_exit,paid}": 1000.0,
    }
    assert await flow.held() == (0, PAID_UNITS - 1800)
    assert older.done()


# --------------------------------------------------------------------------- Dispatcher: cancellation


class HangingRequest(FakeHTTPRequest):
    """Its connection check never returns."""

    async def is_disconnected(self) -> bool:
        await asyncio.Event().wait()
        raise AssertionError


async def cancel_while_waiting(flow: Flow, request: asyncio.Task[Placement]) -> None:
    request.cancel()
    await settle()
    flow.dispatcher.prefilled("busy-p0")


async def cancel_just_before_its_turn(flow: Flow, request: asyncio.Task[Placement]) -> None:
    """Its turn comes before its handler has noticed the cancellation."""
    request.cancel()
    flow.dispatcher.prefilled("busy-p0")
    assert flow.pending.queued_tokens("p0") == 3000


async def cancel_just_after_its_turn(flow: Flow, request: asyncio.Task[Placement]) -> None:
    flow.dispatcher.prefilled("busy-p0")
    assert flow.pending.queued_tokens("p0") == 3000
    request.cancel()


async def cancel_in_the_gate(flow: Flow, request: asyncio.Task[Placement]) -> None:
    flow.dispatcher.prefilled("busy-p0")
    await settle()
    assert flow.pending.queued_tokens("p0") == 3000
    assert not request.done()
    request.cancel()


@pytest.mark.parametrize(
    "cancel", [cancel_while_waiting, cancel_just_before_its_turn, cancel_just_after_its_turn, cancel_in_the_gate]
)
async def test_cancelled_request_leaves_nothing_behind(
    flow: Flow,
    registry: CollectorRegistry,
    busy: str,
    cancel: Callable[[Flow, asyncio.Task[Placement]], Any],
) -> None:
    """And the next one runs at once, without a new snapshot or another event."""
    problems: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _, context: problems.append(context))
    request = await enqueue(flow, "r1", 3000, http_req=HangingRequest())
    following = await enqueue(flow, "r2", tenant_id="b")
    await cancel(flow, request)
    await settle()
    with pytest.raises(asyncio.CancelledError):
        await outcome(request)
    assert (await outcome(following)).prefill == "p0"
    assert flow.pending.queued_tokens("p0") == 1000
    assert flow.pending.kv_tokens(flow.snap) == 2928  # of r2
    assert await flow.held() == (0, PAID_UNITS - 3800)  # 3,000 + 800 units: a cancelled request keeps its charge
    assert touched(registry) == {}
    del request, following
    gc.collect()
    await settle()
    assert problems == []  # such as "Future exception was never retrieved"


async def test_cancelled_while_its_session_is_recorded(
    flow: Flow, registry: CollectorRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last wait before it runs. It already has its worker then."""

    async def hang(*_: object) -> None:
        await asyncio.Event().wait()

    monkeypatch.setattr(InMemoryStateStore, "record_session", hang)
    request = await enqueue(flow, "r1", session_id="s")
    assert flow.pending.queued_tokens("p0") == 1000
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outcome(request)
    assert (flow.pending.kv_tokens(flow.snap), flow.pending.queued_tokens("p0")) == (0, 0)
    assert await flow.held() == (0, PAID_UNITS - 1800)
    assert touched(registry) == {}


async def test_cancelled_just_after_its_eviction(small: Flow, registry: CollectorRegistry) -> None:
    first = await enqueue(small, "r1", pclass=P4)
    ctx = prompt(small.clock, 1000, request_id="r2", tenant_id="b")
    receipt = await charge_compute(
        ctx, small.cfg, bucket=small.bucket, clock=small.clock, rng=small.rng, metrics=small.metrics
    )
    second = asyncio.create_task(small.dispatcher.wait_turn(admitted(ctx), FORECAST, receipt, FakeHTTPRequest()))
    asyncio.get_running_loop().call_soon(first.cancel)  # right after r2 has taken the place
    await settle()
    with pytest.raises(asyncio.CancelledError):
        await outcome(first)
    assert await small.held() == (0, PAID_UNITS - 1800)
    assert touched(registry) == {}
    assert not second.done()


@pytest.mark.parametrize(("gone", "charged"), [(True, 3800), (False, 0)])  # only a rejection is refunded
async def test_cancelled_during_the_release(
    flow: Flow, busy: str, monkeypatch: pytest.MonkeyPatch, gone: bool, charged: int
) -> None:
    """Redis does not answer for r1. The next request does not wait for that, and no capacity is lost."""
    release = flow.ledger.release

    async def hang(tenant_id: str, request_id: str) -> int:
        if request_id == "r1":
            await asyncio.Event().wait()
        return await release(tenant_id, request_id)

    request = await enqueue(flow, "r1", 3000, http_req=FakeHTTPRequest(disconnect_after_calls=0 if gone else None))
    flow.clock.advance(59_000.0)  # too late for r1, if its client is still there
    following = await enqueue(flow, "r2", tenant_id="b")
    monkeypatch.setattr(flow.ledger, "release", hang)
    flow.dispatcher.prefilled(busy)
    await settle()
    assert (request.done(), following.done()) == (False, True)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await outcome(request)
    assert flow.pending.kv_tokens(flow.snap) == 2928  # of r2
    assert (await flow.held())[1] == PAID_UNITS - charged


async def test_nothing_of_an_ended_request_is_kept(small: Flow) -> None:
    """A context holds the hashes of the whole prompt, so a leak would grow with every request."""
    evicted = await enqueue(small, "ended 1", pclass=P4)
    cancelled = await enqueue(small, "ended 2")
    cancelled.cancel()
    await settle()
    dispatched = await enqueue(small, "ended 3")
    small.dispatcher.prefilled("busy-p0")
    await outcome(dispatched)
    small.dispatcher.finished("ended 3")
    gone = await enqueue(small, "ended 4", http_req=FakeHTTPRequest(disconnect_after_calls=0))
    assert [type(request.exception()) for request in (evicted, gone)] == [Rejection, ClientDisconnected]
    del evicted, cancelled, dispatched, gone
    gc.collect()
    left = {o.request_id for o in gc.get_objects() if type(o) is RequestContext}
    assert left.isdisjoint({"ended 1", "ended 2", "ended 3", "ended 4"})


# --------------------------------------------------------------------------- Dispatcher: placement at dispatch


async def test_request_is_placed_again_at_dispatch(flow: Flow) -> None:
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node("d0"), decode_node("d1"))
    for prefill in ("p0", "p1"):
        occupy(flow.pending, prefill, 2304)
    request = await enqueue(flow, "r1")  # forecast: p0 and d0
    flow.poll(p0={"sm_active": 0.9}, d0={"dram_active": 0.9})
    for prefill in ("p0", "p1"):
        flow.pending.prefilled(f"busy-{prefill}")
    flow.dispatcher.pump()
    placement = await outcome(request)
    assert (placement.prefill, placement.decode) == ("p1", "d1")
    assert (flow.pending.queued_tokens("p0"), flow.pending.queued_tokens("p1")) == (0, 1000)
    assert (flow.pending.sequences("d0"), flow.pending.sequences("d1")) == (0, 1)


async def test_steering_is_counted_once(flow: Flow, registry: CollectorRegistry) -> None:
    """Judged against three snapshots, and each time p1 wins only because p0 is a fast lane."""
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node(dram_active=0.95, running_seqs=128))
    occupy(flow.pending, "p1", 1500)
    request = await enqueue(flow, "r1", traffic_class=BATCH)
    for running in (128, 127):
        assert not request.done()
        flow.poll(d0={"running_seqs": running})
        flow.dispatcher.pump()
        await settle()
    assert (await outcome(request)).prefill == "p1"
    assert touched(registry) == {"llm_cp_interactive_fasttrack_total{placement_fast_lane_reserve}": 1.0}


async def test_yielding_decode_nodes_are_avoided(flow: Flow, registry: CollectorRegistry, busy: str) -> None:
    flow.snap = cluster(prefill_node(), decode_node("d0"), decode_node("d1", dram_active=0.8))
    batch = await enqueue(flow, "batch", traffic_class=BATCH)
    flow.yielding = frozenset({"d0"})
    flow.dispatcher.prefilled(busy)
    assert (await outcome(batch)).decode == "d1"
    assert touched(registry) == {"llm_cp_interactive_fasttrack_total{decode_burst_yield}": 1.0}


async def test_burst_is_spread_over_the_workers(flow: Flow) -> None:
    flow.snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node("d0"), decode_node("d1"))
    requests = [await enqueue(flow, f"r{i}", 8000, tenant_id=f"t{i}") for i in range(4)]
    assert [request.done() for request in requests] == [True, True, False, False]
    flow.dispatcher.prefilled("r1")
    flow.dispatcher.prefilled("r0")
    placements = [await outcome(request) for request in requests]
    assert [placement.prefill for placement in placements] == ["p0", "p1", "p1", "p0"]
    assert [flow.pending.sequences(d) for d in ("d0", "d1")] == [2, 2]


# --------------------------------------------------------------------------- Dispatcher: head-of-line bypass (SI-024)


@pytest.mark.parametrize(
    ("first", "ms_later", "second", "bypasses"),
    [
        (BATCH, 1.0, INTERACTIVE, 1),
        (RAG_HEAVY, 1.0, INTERACTIVE, 1),
        (BATCH, 5000.0, INTERACTIVE, 1),  # it has aged, but not past the interactive lane
        (BATCH, 0.0, INTERACTIVE, 0),  # not older
        (INTERACTIVE, 1.0, INTERACTIVE, 0),
        (BATCH, 1.0, RAG_HEAVY, 0),
        (INTERACTIVE, 1.0, BATCH, 0),
    ],
)
async def test_bypass_counter(
    flow: Flow,
    registry: CollectorRegistry,
    busy: str,
    first: TrafficClass,
    ms_later: float,
    second: TrafficClass,
    bypasses: int,
) -> None:
    requests = [await enqueue(flow, "r1", traffic_class=first)]
    flow.clock.advance(ms_later)
    requests.append(await enqueue(flow, "r2", traffic_class=second, tenant_id="b"))
    flow.dispatcher.prefilled(busy)
    for request in requests:
        await outcome(request)
    counter = "llm_cp_interactive_fasttrack_total{queue_head_of_line_bypass}"
    assert touched(registry) == ({counter: float(bypasses)} if bypasses else {})


# --------------------------------------------------------------------------- Dispatcher: queue depth (SI-062)


def depth(registry: CollectorRegistry) -> list[float | None]:
    """Waiting requests of the classes interactive, rag_heavy and batch."""
    return [
        registry.get_sample_value("llm_cp_queue_depth", {"traffic_class": c}) for c in (INTERACTIVE, RAG_HEAVY, BATCH)
    ]


async def test_queue_depth(flow: Flow, registry: CollectorRegistry, busy: str) -> None:
    assert depth(registry) == [0, 0, 0]  # exported before the first request, or the alert could not add it up
    chat = await enqueue(flow, "chat")
    for i in range(2):
        await enqueue(flow, f"batch{i}", 1000, tenant_id=f"t{i}", traffic_class=BATCH)
    rag = await enqueue(flow, "rag", traffic_class=RAG_HEAVY)
    assert depth(registry) == [1, 1, 2]
    flow.clock.advance(2000.0)
    assert flow.dispatcher.tokens_ahead(prompt(flow.clock, 1)) == 1000  # this call moves aged requests to the next lane
    assert depth(registry) == [1, 1, 2]  # an aged batch request is still one
    rag.cancel()
    await settle()
    assert depth(registry) == [1, 0, 2]
    flow.dispatcher.prefilled(busy)
    await outcome(chat)
    assert depth(registry) == [0, 0, 0]  # 3 * 1,000 tokens, because the window is open below 2,304


@pytest.mark.parametrize(("first", "second", "expected"), [(P4, P2, [0, 0, 1]), (P2, P4, [1, 0, 0])])
async def test_queue_depth_of_a_full_queue(
    small: Flow, registry: CollectorRegistry, first: PriorityClass, second: PriorityClass, expected: list[int]
) -> None:
    """Two requests and one place. The one that loses it does not count, whether it is evicted or refused."""
    await enqueue(small, "r1", pclass=first)
    await enqueue(small, "r2", pclass=second, traffic_class=BATCH)
    assert depth(registry) == expected


# --------------------------------------------------------------------------- Dispatcher: backoff and background loop


async def test_rejections_back_off_until_a_dispatch(small: Flow) -> None:
    """P4 at psi 0.5: 2^4 s, doubled by every rejection in a row, at most 60 s (SI-012, SI-053)."""
    first = await enqueue(small, "r0", tenant_id="other")

    async def attempt(request_id: str) -> asyncio.Task[Placement]:
        return await enqueue(small, request_id, 100, pclass=P4, tier=Tier.FREE)

    waits = [(await refusal(await attempt(f"r{i}"))).retry_after_s for i in range(1, 4)]
    assert waits == [16, 32, 60]
    small.dispatcher.prefilled("busy-p0")
    await outcome(first)
    assert (await attempt("r4")).done()
    busy = occupy(small.pending, "p0", 2304)
    await enqueue(small, "r5", tenant_id="other")
    assert (await refusal(await attempt("r6"))).retry_after_s == 16
    small.dispatcher.finished(busy)


async def test_session_becomes_active_at_dispatch(flow: Flow, busy: str) -> None:
    """SI-054. Until then the queue can still shed the turn."""

    async def second_turn(request_id: str) -> PriorityClass:
        ctx = prompt(flow.clock, 1000, request_id=request_id, session_id="s", session_turn=2)
        decision = await flow.admission.admit(ctx)
        flow.dispatcher.finished(request_id)
        return decision.priority_class

    first = await enqueue(flow, "r1", session_id="s")
    assert await second_turn("r2") is P2
    flow.dispatcher.prefilled(busy)
    await outcome(first)
    assert await second_turn("r3") is P0


async def test_backoff_follows_the_current_pressure(small: Flow) -> None:
    await enqueue(small, "r0", pclass=P0, tenant_id="other")
    small.poll(d0={"dram_active": 0.9})
    request = await enqueue(small, "r1")
    assert (await refusal(request)).retry_after_s == 12  # 2^2 * (1 + 4 * (0.9 - 0.8) / 0.2) s for P2


@pytest.mark.parametrize("gone", [False, True])
@pytest.mark.parametrize(("waited_ms", "ended"), [(59_499.0, False), (59_500.0, True)])
async def test_run_ends_waits_at_their_deadline(
    flow: Flow, registry: CollectorRegistry, busy: str, waited_ms: float, ended: bool, gone: bool
) -> None:
    """One round, 500 ms later (`telemetry.poll_interval_ms`). No worker has room, so nothing else would end it."""
    request = await enqueue(flow, "r1", http_req=FakeHTTPRequest(disconnect_after_calls=0 if gone else None))
    flow.clock.advance(waited_ms)
    loop = asyncio.create_task(flow.dispatcher.run())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    loop.cancel()
    await settle()
    assert request.done() is ended
    if not ended:
        assert flow.pending.kv_tokens(flow.snap) == 2928
        return
    with pytest.raises(ClientDisconnected if gone else Rejection):
        await outcome(request)
    reason = "client_disconnected" if gone else "deadline_expired"
    assert touched(registry)[f"llm_cp_timeout_work_prevented_total{{queue_exit,{reason},paid}}"] == 1.0
    assert flow.pending.kv_tokens(flow.snap) == 0
    assert await flow.held() == (0, PAID_UNITS - 1800 if gone else PAID_UNITS)


async def test_run_frees_capacity_whose_request_has_vanished(flow: Flow, caplog: pytest.LogCaptureFixture) -> None:
    """5 s after its deadline. Nobody called `finished` for it."""
    await outcome(await enqueue(flow, "lost", 3000))
    flow.clock.advance(30_000.0)
    request = await enqueue(flow, "r1", tenant_id="b")
    flow.clock.advance(34_499.0)
    loop = asyncio.create_task(flow.dispatcher.run())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert (request.done(), caplog.messages) == (False, [])  # one round, 64,999 ms after the lost request came
    await settle()
    assert request.done()
    assert caplog.messages == ["the end of 1 requests was not reported; their capacity is free again"]
    loop.cancel()


async def test_waiting_tokens(flow: Flow, busy: str) -> None:
    """Only what waits here. The 2,304 tokens of the busy worker are in its Q_tokens already."""
    assert flow.dispatcher.waiting_tokens == 0
    for i, traffic_class in enumerate((INTERACTIVE, RAG_HEAVY, BATCH)):
        await enqueue(flow, f"r{i}", 1000 + i, traffic_class=traffic_class)
    assert flow.dispatcher.waiting_tokens == 3003
    flow.dispatcher.prefilled(busy)
    assert flow.dispatcher.waiting_tokens == 0


async def test_run_tries_again_with_every_snapshot(flow: Flow, busy: str) -> None:
    request = await enqueue(flow, "r1")
    flow.poll(d0={"kv_cache_usage": 0.93})
    flow.dispatcher.prefilled(busy)
    loop = asyncio.create_task(flow.dispatcher.run())
    await settle()
    assert not request.done()
    flow.poll(d0={"kv_cache_usage": 0.5})
    await settle()
    assert request.done()
    loop.cancel()
    with pytest.raises(asyncio.CancelledError):
        await loop


async def test_second_request_with_the_same_id_is_an_error(flow: Flow, busy: str) -> None:
    """It would make `pump` hand out the same turn for ever. The first request is not affected."""
    first = await enqueue(flow, "r1")
    with pytest.raises(ValueError, match="this id"):
        await outcome(await enqueue(flow, "r1"))
    flow.dispatcher.prefilled(busy)
    assert (await outcome(first)).prefill == "p0"


async def test_reports_about_unknown_requests_are_ignored(flow: Flow) -> None:
    for report in (flow.dispatcher.prefilled, flow.dispatcher.decoding, flow.dispatcher.finished):
        report("unknown")
        report("unknown")
    assert (await enqueue(flow, "r1")).done()


# --------------------------------------------------------------------------- the whole flow


async def test_requests_from_arrival_to_their_end(flow: Flow, registry: CollectorRegistry) -> None:
    """Guard, admission, placement, slack and queue with real collaborators, and the reports that hop will make."""
    first = await flow(prompt(flow.clock, 30_000, request_id="r1", tenant_id="b"))
    assert first.prefill == "p0"
    batch = asyncio.create_task(flow(replace(prompt(flow.clock, request_id="r2"), traffic_class=BATCH)))
    await settle()
    flow.clock.advance(10.0)
    chat = asyncio.create_task(flow(prompt(flow.clock, request_id="r3")))
    await settle()
    assert (batch.done(), chat.done()) == (False, False)
    assert flow.pending.kv_tokens(flow.snap) == 43_784  # 31,928 + 2 * 5,928
    assert await flow.held() == (11_856, PAID_UNITS - 9600)  # both wait, and are charged and reserved for

    flow.dispatcher.prefilled("r1")
    assert (await outcome(chat)).prefill == "p0"
    assert not batch.done()  # 4,000 tokens are in the window again
    assert touched(registry) == {"llm_cp_interactive_fasttrack_total{queue_head_of_line_bypass}": 1.0}
    flow.dispatcher.decoding("r1")
    flow.dispatcher.prefilled("r3")
    await outcome(batch)
    for request_id in ("r1", "r2", "r3"):
        flow.dispatcher.finished(request_id)
    assert (flow.pending.kv_tokens(flow.snap), flow.pending.queued_tokens("p0"), flow.pending.sequences("d0")) == (
        0,
        0,
        0,
    )


async def test_burst_through_every_stage(flow: Flow) -> None:
    """The burst of SI-050 and SI-057: 30 Free RAG requests of 30,000 tokens at U_KV 0.5, at once.

    Each reserves 30,000 + 200 + 1,728 = 31,928 tokens. The ceiling of 0.82 lets 8 of them in, of which one runs.
    """
    burst = [
        asyncio.create_task(
            flow(prompt(flow.clock, 30_000, request_id=f"r{i}", tenant_id=f"t{i}", tier=Tier.FREE, rag_tokens=20_000))
        )
        for i in range(30)
    ]
    await settle()
    results = [task.exception() for task in burst if task.done()]
    assert results.count(None) == 1
    assert [str(failure) for failure in results if failure] == ["admit:kv_ceiling_exceeded"] * 22
    assert flow.pending.kv_tokens(flow.snap) == 255_424  # 8 * 31,928
    for i in range(8):
        flow.dispatcher.prefilled(f"r{i}")
        await settle()
    assert [task.exception() for task in burst[:8]] == [None] * 8
    assert flow.pending.sequences("d0") == 8


@pytest.mark.parametrize(("tenant_id", "ok"), [("heavy", False), ("light", True)])
async def test_slack_check_sees_the_queue(flow: Flow, busy: str, tenant_id: str, ok: bool) -> None:
    """The heavy tenant has 40,000 tokens waiting, 5.3 s of prefill. At most one quantum of them delays others.

    Without a queue, the request needs 133.3 + 89.4 + 2,828.9 = 3,051.6 ms. The 2,304 tokens in the window add 307.2 ms,
    and a quantum 546.1 ms: 3,905 ms.
    """
    backlog = [
        asyncio.create_task(flow(prompt(flow.clock, 8000, request_id=f"h{i}", tenant_id="heavy"))) for i in range(5)
    ]
    await settle()
    request = asyncio.create_task(
        flow(prompt(flow.clock, 1000, request_id="r1", tenant_id=tenant_id, jct_budget_ms=3906.0))
    )
    await settle()
    assert request.done() is not ok
    if not ok:
        with pytest.raises(Rejection, match="shed_slo_slack"):
            await outcome(request)
        assert flow.pending.kv_tokens(flow.snap) == 49_640  # 5 * 9,928: nothing of the shed request
    assert not any(task.done() for task in backlog)
