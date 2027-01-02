"""Hop plans, request bodies, pool eviction, burst yield and execution (CLAUDE.md Part 3 §4 `hop.py`; SI-063 to SI-067).

Unless a test says otherwise, a Paid P2 request has 4,000 uncached prompt tokens: 6 full blocks and a partial one. It
streams at most 200 output tokens from p0 to d0, and decoding is predicted to take 2,000 ms for 100 tokens.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Sequence
from dataclasses import replace
from typing import Any, TypeAlias

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry
from pydantic import JsonValue

from control_plane.capabilities.hop import (
    AtomicKVEvictor,
    HopExecutor,
    HopPlan,
    InteractiveStreams,
    KVSource,
    SessionPin,
    SessionPins,
    _each,
    decode_request,
    plan_hop,
    plan_migration,
    prefill_request,
)
from control_plane.capabilities.place import OutputLengths, Placement, PlacementTerms, Steering
from control_plane.capabilities.warm import WorkerRegistry
from control_plane.config import REFUSED_REQUEST_FIELDS, CPConfig, PlaceConfig
from control_plane.models import (
    BlockHash,
    CacheTier,
    ChatCompletionRequest,
    ClientDisconnected,
    DeadlineExceeded,
    EvictionReason,
    GhostType,
    HopType,
    NodeRole,
    PriorityClass,
    RequestContext,
    SkippedCopyReason,
    Tier,
    TrafficClass,
    WorkerEndpoint,
    WorkerError,
    WorkloadType,
)
from control_plane.telemetry.collector import POOL_NODE, PairLoad
from control_plane.telemetry.metrics import CPMetrics, build_metrics
from control_plane.tests.conftest import (
    FakeHTTPRequest,
    FakeMooncake,
    Flow,
    PoolIndex,
    SteppedClock,
    admitted,
    cluster,
    decode_node,
    keys_of,
    occupy,
    pool_keys_of,
    prefill_node,
    prompt,
    touched,
)

P0, P1, P2, P3, P4, P5 = PriorityClass
INTERACTIVE, RAG_HEAVY, BATCH = TrafficClass
RESIDENT, ZERO_COPY = SkippedCopyReason.ALREADY_RESIDENT_ON_DECODE, SkippedCopyReason.LOCAL_MOONCAKE_ZERO_COPY
COLOCATED = SkippedCopyReason.COLOCATED_LOCAL_EXECUTION
ORPHANED, ABANDONED = GhostType.ORPHANED_KV_BLOCK, GhostType.ABANDONED_SESSION_PIN
ABORTED, EXPIRED = EvictionReason.HOP_ABORTED, EvictionReason.TTL_EXPIRED

KEY_BYTES = 18_874_368  # 576 tokens * 32,768 bytes

PLACEMENT = Placement(
    prefill="p0",
    decode="d0",
    n_hit_hbm=0,
    n_hit_pool=0,
    n_compute=4000,
    n_out_est=100,
    prefill_blocks=16,
    decode_blocks=11,
    terms=PlacementTerms(ttft_ms=300.0, tpot_penalty_ms=0.0, phi_oom=2.0, psi_evict=0.0, psi_fastlane=0.0, cost=400.0),
    predicted_decode_ms=2000.0,
    steering=Steering(eviction_avoided_blocks=0, fast_lane_reserved=False),
)


@pytest.fixture
def clock() -> SteppedClock:
    return SteppedClock()


@pytest.fixture
def index() -> PoolIndex:
    return PoolIndex()


@pytest.fixture
def pool(index: PoolIndex) -> FakeMooncake:
    return FakeMooncake(index)


@pytest.fixture
def evictor(
    cfg: CPConfig, index: PoolIndex, pool: FakeMooncake, clock: SteppedClock, metrics: CPMetrics
) -> AtomicKVEvictor:
    return AtomicKVEvictor(cfg, index=index, backend=pool, clock=clock, metrics=metrics)


# --------------------------------------------------------------------------- plans


def test_plan_copies_what_the_decode_worker_does_not_have(cfg: CPConfig, clock: SteppedClock, index: PoolIndex) -> None:
    ctx = prompt(clock, 4000)
    index.tokens["d0"] = 1152
    plan = plan_hop(PLACEMENT, index, cluster(prefill_node(), decode_node()), ctx=ctx, cfg=cfg)
    assert (plan.hop_type, plan.source_node, plan.target_node) == (HopType.PREFILL_TO_DECODE, "p0", "d0")
    assert plan.blocks_to_copy == ctx.block_hashes[2:]
    assert plan.blocks_not_copied == dict.fromkeys(ctx.block_hashes[:2], RESIDENT)
    assert (plan.copied, plan.skipped) == (5, {RESIDENT: 2})  # four blocks and the partial one


def test_plan_copies_the_block_of_the_last_token(cfg: CPConfig, clock: SteppedClock, index: PoolIndex) -> None:
    """Prefill computes at least one token, so the block that ends with the prompt is never reused (SI-004)."""
    ctx = prompt(clock, 3456)  # 6 * 576
    index.tokens["d0"] = 3456
    plan = plan_hop(PLACEMENT, index, cluster(prefill_node(), decode_node()), ctx=ctx, cfg=cfg)
    assert plan.blocks_to_copy == ctx.block_hashes[5:]
    assert (plan.tail_blocks, plan.copied, plan.skipped) == (0, 1, {RESIDENT: 5})


@pytest.mark.parametrize(
    ("n_total", "kv", "capacity", "colocated"),
    [
        (511, 0.5, 823_680, True),
        (512, 0.5, 823_680, False),
        # The snapshot has N_total and the prefill worker's 5,184 state tokens, but not the 100 output tokens, and the
        # states of a running request are only 1,728: dU_total = U_KV + (100 + 1,728 - 5,184) / 823,680 = U_KV - 0.00407
        (511, 0.8040, 823_680, True),
        (511, 0.8041, 823_680, False),
        (511, 0.5, 0, False),
    ],
)
def test_short_prompts_stay_where_they_are(
    cfg: CPConfig, clock: SteppedClock, index: PoolIndex, n_total: int, kv: float, capacity: int, colocated: bool
) -> None:
    snap = cluster(prefill_node(kv_cache_usage=kv, kv_token_capacity=capacity), decode_node())
    plan = plan_hop(PLACEMENT, index, snap, ctx=prompt(clock, n_total), cfg=cfg)
    if colocated:
        assert plan == HopPlan(HopType.COLOCATED_NO_HOP, "p0", "p0", (), {}, 1)
        assert (plan.copied, plan.skipped) == (0, {COLOCATED: 1})
    else:
        assert plan == HopPlan(HopType.PREFILL_TO_DECODE, "p0", "d0", (), {}, 1)
        assert (plan.copied, plan.skipped) == (1, {})


def test_vanished_prefill_worker_decodes_nothing(cfg: CPConfig, clock: SteppedClock, index: PoolIndex) -> None:
    plan = plan_hop(PLACEMENT, index, cluster(decode_node()), ctx=prompt(clock, 100), cfg=cfg)
    assert plan.hop_type == "prefill_to_decode"


def test_migration_loads_from_the_pool(cfg: CPConfig, clock: SteppedClock) -> None:
    ctx = prompt(clock, 4000)
    moved = replace(PLACEMENT, prefill="p1", n_hit_hbm=576, n_hit_pool=1152, n_compute=2272)
    assert plan_migration("p0", moved, ctx, cfg) == HopPlan(
        HopType.PREFILL_QUEUE_MIGRATION, "p0", "p1", (), dict.fromkeys(ctx.block_hashes[1:3], ZERO_COPY), 0
    )


@given(n_total=st.integers(1, 6000), resident=st.integers(0, 12), kv=st.floats(0.0, 1.0))
def test_plan_partitions_the_prompt(n_total: int, resident: int, kv: float) -> None:
    index = PoolIndex()
    index.tokens["d0"] = resident * 576
    ctx = prompt(SteppedClock(), n_total)
    snap = cluster(prefill_node(kv_cache_usage=kv), decode_node())
    plan = plan_hop(PLACEMENT, index, snap, ctx=ctx, cfg=CPConfig(_env_file=None))
    assert {*plan.blocks_to_copy} | plan.blocks_not_copied.keys() == {*ctx.block_hashes}
    assert not {*plan.blocks_to_copy} & plan.blocks_not_copied.keys()
    assert plan.copied + plan.skipped.total() == -(-n_total // 576)  # the partial block counts as one


# --------------------------------------------------------------------------- what the workers receive

MESSAGES: list[JsonValue] = [{"role": "user", "content": "Grüße"}]
TOOLS: list[JsonValue] = [{"type": "function", "function": {"name": "search"}}]
RENDERED: dict[str, JsonValue] = {  # what the chat template sees
    "messages": MESSAGES,
    "tools": TOOLS,
    "tool_choice": "auto",
    "response_format": {"type": "json_object"},
    "chat_template_kwargs": {"enable_thinking": True},
    "reasoning_effort": "low",
}
SOURCE = KVSource("http://p0:8998", "engine-p0")


def chat(**fields: Any) -> ChatCompletionRequest:
    return ChatCompletionRequest.model_validate({"model": "qwen3.5-4b", "messages": MESSAGES, **fields})


def full_body() -> ChatCompletionRequest:
    """A body with every field that hop treats in some way, and all refused fields with their neutral values."""
    return chat(
        **RENDERED,
        **REFUSED_REQUEST_FIELDS,
        temperature=0.2,
        max_tokens=300,
        max_completion_tokens=400,
        min_tokens=50,
        stop=["\n"],
        stop_token_ids=[7],
        stream=True,
        stream_options={"include_usage": True, "continuous_usage_stats": True},
        cp={"session_turn": 2},
    )


def test_prefill_request(clock: SteppedClock) -> None:
    expected: dict[str, JsonValue] = {
        "model": "qwen3.5-4b",
        **RENDERED,
        "temperature": 0.2,
        "stream": False,
        "max_tokens": 1,
        "max_completion_tokens": 1,
        "ignore_eos": True,
        "kv_transfer_params": {"do_remote_decode": True, "do_remote_prefill": False, "transfer_id": "xfer-req-1"},
    }
    assert prefill_request(full_body(), prompt(clock)) == expected


def test_decode_request(clock: SteppedClock) -> None:
    expected: dict[str, JsonValue] = {
        "model": "qwen3.5-4b",
        **RENDERED,
        "temperature": 0.2,
        "min_tokens": 50,
        "stop": ["\n"],
        "stop_token_ids": [7],
        "stream": True,
        "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        "max_tokens": 200,
        "max_completion_tokens": 200,
        "kv_transfer_params": {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_bootstrap_addr": "http://p0:8998",
            "remote_engine_id": "engine-p0",
            "transfer_id": "xfer-req-1",
        },
    }
    assert decode_request(full_body(), prompt(clock), max_tokens=200, source=SOURCE) == expected


def test_colocated_request_names_no_source(clock: SteppedClock) -> None:
    assert decode_request(chat(), replace(prompt(clock, 100), stream=False), max_tokens=200, source=None) == {
        "model": "qwen3.5-4b",
        "messages": MESSAGES,
        "max_tokens": 200,
        "max_completion_tokens": 200,
    }


@pytest.mark.parametrize(("min_tokens", "sent"), [(200, 200), (201, 200), (None, None)])
def test_min_tokens_fits_the_limit(clock: SteppedClock, min_tokens: int | None, sent: int | None) -> None:
    payload = decode_request(chat(min_tokens=min_tokens), prompt(clock), max_tokens=200, source=SOURCE)
    assert payload["min_tokens"] == sent


@pytest.mark.parametrize(
    "fields",
    [{}, {"stream_options": None}, {"stream_options": {"include_usage": False, "continuous_usage_stats": True}}],
)
def test_streams_always_report_usage(clock: SteppedClock, fields: dict[str, JsonValue]) -> None:
    payload = decode_request(chat(stream=True, **fields), prompt(clock), max_tokens=200, source=SOURCE)
    assert payload["stream_options"] == {"include_usage": True}


def test_answer_without_streaming_has_no_stream_options(clock: SteppedClock) -> None:
    ctx = replace(prompt(clock), stream=False)
    payload = decode_request(chat(stream=False, stream_options=None), ctx, max_tokens=200, source=SOURCE)
    assert payload["stream"] is False
    assert "stream_options" not in payload


def test_shortened_prompt_goes_to_every_worker(clock: SteppedClock) -> None:
    ctx = prompt(clock, 5, rag_chunk_offsets=((0, 2),))
    for payload in (
        prefill_request(chat(), ctx),
        decode_request(chat(), ctx, max_tokens=200, source=SOURCE),
        decode_request(chat(), ctx, max_tokens=200, source=None),
    ):
        params = payload["kv_transfer_params"]
        assert isinstance(params, dict)
        assert params["prompt_token_ids"] == [0, 1, 2, 3, 4]


# --------------------------------------------------------------------------- session pins and the evictor


def pin_of(*blocks: BlockHash, session: str = "s1", expires_mono_ms: float = 1_060_000.0) -> SessionPin:
    return SessionPin(("tenant-a", session), Tier.PAID, blocks, expires_mono_ms)


A, B, C, D = b"a", b"b", b"c", b"d"


def test_pins_share_blocks() -> None:
    pins = SessionPins()
    first, other, second = pin_of(A, B), pin_of(B, C, session="s2"), pin_of(B, D)
    assert pins.put(first) == ()
    assert pins.put(other) == ()
    assert pins.put(second) == (A,)  # replaces the first one
    assert pins.release(first) is None
    assert pins.get(second.session) is second
    assert [pins.covers(block) for block in (A, B, C, D)] == [False, True, True, True]
    assert pins.release(second) == (D,)  # s2 still needs B
    assert pins.release(second) is None
    assert pins.release(other) == (B, C)
    assert not any(pins.covers(block) for block in (A, B, C, D))


def test_sessions_belong_to_their_tenant() -> None:
    pins = SessionPins()
    pins.put(pin := pin_of(A))
    assert pins.get(("tenant-b", "s1")) is None
    assert pins.release(replace(pin, session=("tenant-b", "s1"))) is None
    assert pins.get(pin.session) is pin


def test_pins_expire() -> None:
    pins = SessionPins()
    early, late = pin_of(A, B, expires_mono_ms=100.0), pin_of(B, session="s2", expires_mono_ms=200.0)
    pins.put(early)
    pins.put(late)
    assert pins.live(99.9) == [early, late]
    assert pins.live(100.0) == [late]
    assert pins.claim_expired(99.9) == []
    assert pins.get(early.session) is early
    assert pins.claim_expired(100.0) == [early]
    assert pins.get(early.session) is None
    assert pins.claim_expired(100.0) == []
    assert (pins.covers(A), pins.covers(B)) == (False, True)


def test_session_ids_are_not_in_the_representation() -> None:
    assert "s1" not in repr(pin_of(A))


async def evict(evictor: AtomicKVEvictor, *blocks: BlockHash) -> tuple[int, int]:
    receipt = await evictor.evict_blocks(
        block_hashes=blocks, reason=ABORTED, tier=Tier.PAID, ghost_type=GhostType.ORPHANED_KV_BLOCK
    )
    return receipt.purged_blocks, receipt.reclaimed_bytes


async def sweep(evictor: AtomicKVEvictor) -> tuple[int, int]:
    receipt = await evictor.sweep()
    return receipt.purged_blocks, receipt.reclaimed_bytes


def evicted(blocks: int, keys: int) -> dict[str, float]:
    """The counters after evicting this many blocks from the index and keys from Mooncake."""
    counters = {
        "llm_cp_kv_evictions_total{mooncake_pool,hop_aborted,paid}": blocks,
        "llm_cp_ghost_entries_prevented_total{orphaned_kv_block,hop_aborted}": blocks,
        "llm_cp_orphaned_kv_reclaimed_bytes_total{paid}": keys * KEY_BYTES,
    }
    return {name: value for name, value in counters.items() if value}


async def test_eviction_purges_the_index_first(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    """`FakeMooncake.remove` fails the test if the index still has one of the keys."""
    pool.store(A, B, C)
    assert await evict(evictor, A, B) == (2, 4 * KEY_BYTES)
    assert pool.calls == [("remove", keys_of(A, B))]
    assert pool.index.pool == {C}
    assert pool.stored == {*keys_of(C)}
    assert touched(registry) == evicted(blocks=2, keys=4)
    assert await evict(evictor, A, B) == (0, 0)
    assert len(pool.calls) == 1


async def test_index_is_purged_even_if_the_call_hangs(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    pool.store(A)
    pool.hanging.add("remove")
    eviction = asyncio.create_task(evict(evictor, A))
    await asyncio.sleep(0)
    assert pool.index.pool == set()
    eviction.cancel()
    with pytest.raises(asyncio.CancelledError):
        await eviction
    pool.hanging.clear()
    assert await sweep(evictor) == (0, 2 * KEY_BYTES)
    assert pool.stored == set()


async def test_failed_removal_is_repeated(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    pool.store(A)
    pool.broken.add("remove")
    assert await evict(evictor, A) == (1, 0)
    assert pool.index.pool == set()
    assert [record.message for record in caplog.records] == ["pool_remove_failed"]
    pool.broken.clear()
    assert await sweep(evictor) == (0, 2 * KEY_BYTES)
    assert await sweep(evictor) == (0, 0)
    assert touched(registry) == evicted(blocks=1, keys=2)


async def test_leased_keys_are_freed_later(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    pool.store(A, B)
    leased = min(keys_of(A))
    pool.leased.add(leased)
    assert await evict(evictor, A, B) == (2, 3 * KEY_BYTES)
    assert pool.stored == {leased}
    pool.leased.clear()
    assert await sweep(evictor) == (0, KEY_BYTES)
    assert pool.calls[1:] == [("remove", frozenset({leased}))]
    assert touched(registry) == evicted(blocks=2, keys=4)


async def test_absent_keys_free_no_bytes(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    """Mooncake has evicted one of them itself, which no event reports."""
    pool.store(A)
    pool.stored.discard(min(keys_of(A)))
    assert await evict(evictor, A) == (1, KEY_BYTES)
    assert touched(registry) == evicted(blocks=1, keys=1)


async def test_late_blocks_are_freed_by_the_sweeper(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock, registry: CollectorRegistry
) -> None:
    """The pool gets a block only after the prefill has answered, and its event comes later still."""
    assert await evict(evictor, A, B) == (0, 0)
    clock.advance(5000)
    pool.store(A)
    assert await sweep(evictor) == (1, 2 * KEY_BYTES)
    clock.advance(5000)
    pool.store(B)  # 10,000 ms after the eviction: this is the last attempt
    assert await sweep(evictor) == (1, 2 * KEY_BYTES)
    assert touched(registry) == evicted(blocks=2, keys=4)


@pytest.mark.parametrize(("after_ms", "freed"), [(9999.9, True), (10_000.0, False)])
async def test_orphans_are_forgotten(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock, after_ms: float, freed: bool
) -> None:
    await evict(evictor, A)
    clock.advance(after_ms)
    await sweep(evictor)
    pool.store(A)
    assert await sweep(evictor) == ((1, 2 * KEY_BYTES) if freed else (0, 0))


@pytest.mark.parametrize(("after_ms", "returned"), [(9999.9, False), (10_000.0, True)])
async def test_keys_that_stay_leased_return_to_the_index(
    evictor: AtomicKVEvictor,
    pool: FakeMooncake,
    clock: SteppedClock,
    caplog: pytest.LogCaptureFixture,
    after_ms: float,
    returned: bool,
) -> None:
    """Mooncake has confirmed that it still has them, and no event will ever report them again."""
    pool.store(A, B)
    leased, freed = pool_keys_of(B)
    pool.leased.update({*keys_of(A), leased.key})
    assert await evict(evictor, A, B) == (2, KEY_BYTES)
    assert pool.index.pool_keys((A, B)) == {}
    clock.advance(after_ms)
    await sweep(evictor)
    back = {block: {*keys} for block, keys in pool.index.pool_keys((A, B)).items()}
    assert back == ({A: {*pool_keys_of(A)}, B: {leased}} if returned else {})
    assert pool.index.longest_prefix((A, B), POOL_NODE, CacheTier.POOL) == (576 if returned else 0)
    assert caplog.records == []
    pool.leased.clear()
    assert await sweep(evictor) == (0, 0 if returned else 3 * KEY_BYTES)
    assert freed.key not in pool.stored


async def test_keys_in_an_unknown_state_are_given_up(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock, caplog: pytest.LogCaptureFixture
) -> None:
    """They were leased, but the last call has failed, and it may have freed them nevertheless."""
    pool.store(A)
    pool.leased.update(keys_of(A))
    await evict(evictor, A)
    pool.broken.add("remove")
    clock.advance(10_000)
    await sweep(evictor)
    assert pool.index.pool == set()
    assert [(record.message, record.__dict__["keys"]) for record in caplog.records] == [
        ("pool_remove_failed", 2),
        ("pool_keys_given_up", 2),
    ]
    pool.broken.clear()
    assert await sweep(evictor) == (0, 0)


@pytest.mark.parametrize("state", ["leased", "failed", "cancelled"])
@pytest.mark.parametrize("during_the_call", [False, True])
async def test_new_request_gets_only_leased_keys_back(
    evictor: AtomicKVEvictor, pool: FakeMooncake, state: str, during_the_call: bool
) -> None:
    """Before the answer, nobody knows whether Mooncake keeps them. After it, they return at once."""
    pool.store(A)
    pool.leased.update(keys_of(A))
    if state != "leased":
        (pool.broken if state == "failed" else pool.hanging).add("remove")
    eviction = asyncio.create_task(evict(evictor, A))
    await asyncio.sleep(0)
    if during_the_call:
        evictor.hold("two", (A,))
        assert pool.index.pool == set()
    if state == "cancelled":
        eviction.cancel()
    await asyncio.wait([eviction])
    if not during_the_call:
        assert pool.index.pool == set()
        evictor.hold("two", (A,))
    assert pool.index.pool_keys((A,)).keys() == ({A} if state == "leased" else set())
    pool.broken.clear()
    pool.hanging.clear()
    assert await sweep(evictor) == (0, 0)  # the block is in use


async def test_block_that_returned_is_evicted_like_any_other(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    """Both requests were aborted, so nobody has left the block for a next turn."""
    pool.store(A)
    pool.leased.update(keys_of(A))
    await evict(evictor, A)
    evictor.hold("two", (A,))
    assert pool.index.pool == {A}
    pool.leased.clear()
    assert await evict(evictor, *evictor.drop("two", keep_blocks=False)) == (1, 2 * KEY_BYTES)


def test_blocks_that_an_abort_leaves_to_be_evicted(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    """Three requests begin with B, which the pool does not have. A was there before."""
    pool.store(A)
    for request_id, blocks in (("one", (A, B, C)), ("two", (A, B, D)), ("three", (A, B))):
        evictor.hold(request_id, blocks)
    pool.store(B, C, D)
    assert evictor.drop("one", keep_blocks=False) == [C]  # the others still need B
    assert evictor.drop("one", keep_blocks=False) == []
    evictor.hold("four", (A, B, D))  # finds all of them in the pool, which does not make them older
    assert evictor.drop("two", keep_blocks=False) == []
    assert evictor.drop("four", keep_blocks=False) == [D]
    assert evictor.drop("three", keep_blocks=False) == [B]
    evictor.hold("five", (A, B, C, D))
    assert evictor.drop("five", keep_blocks=False) == []


def test_late_event_does_not_make_a_block_fresh_again(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    """One request has left A, but the index does not show it yet when the third request comes."""
    evictor.hold("aborted", (A,))
    evictor.hold("finished", (A,))
    assert evictor.drop("finished", keep_blocks=True) == []
    evictor.hold("third", (A,))
    pool.store(A)
    assert evictor.drop("third", keep_blocks=False) == []
    assert evictor.drop("aborted", keep_blocks=False) == []


@pytest.mark.parametrize("aborted_first", [True, False])
def test_blocks_of_a_finished_request_stay(evictor: AtomicKVEvictor, aborted_first: bool) -> None:
    evictor.hold("finished", (A, B))
    evictor.hold("aborted", (A, C))
    order = ["finished", "aborted"][:: -1 if aborted_first else 1]
    left = {request_id: evictor.drop(request_id, keep_blocks=request_id == "finished") for request_id in order}
    assert left == {"finished": [], "aborted": [C]}
    evictor.hold("later", (A, B, C))  # the pool has still not got them, so they are this request's own again
    assert evictor.drop("later", keep_blocks=False) == [A, B, C]


async def test_block_that_comes_back_counts_again(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    """A second prefill worker stores the block while its removal is still open."""
    pool.store(A)
    pool.broken.add("remove")
    await evict(evictor, A)
    pool.broken.clear()
    pool.store(A)
    assert await sweep(evictor) == (1, 2 * KEY_BYTES)
    assert touched(registry) == evicted(blocks=2, keys=2)


async def test_blocks_in_use_are_spared(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    pool.store(A, B, C, D)
    evictor.hold("one", (A, B))
    evictor.hold("two", (B,))
    evictor.pins.put(pin_of(C))
    assert await evict(evictor, A, B, C, D) == (1, 2 * KEY_BYTES)
    assert pool.index.pool == {A, B, C}
    evictor.drop("one", keep_blocks=False)
    evictor.drop("one", keep_blocks=False)
    assert await sweep(evictor) == (0, 0)  # nothing that was spared is remembered
    assert await evict(evictor, A, B) == (1, 2 * KEY_BYTES)
    evictor.drop("two", keep_blocks=False)
    assert await evict(evictor, B) == (1, 2 * KEY_BYTES)


async def test_new_request_keeps_a_block_that_waits_for_its_eviction(
    evictor: AtomicKVEvictor, pool: FakeMooncake
) -> None:
    await evict(evictor, A)
    evictor.hold("two", (A,))
    pool.store(A)
    assert await sweep(evictor) == (0, 0)
    evictor.drop("two", keep_blocks=False)
    assert await sweep(evictor) == (0, 0)
    assert pool.index.pool == {A}


async def test_new_request_during_a_removal(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    """The removal cannot be stopped any more. It still counts, and forgets nothing that came after it."""
    pool.store(A)
    eviction = asyncio.create_task(evict(evictor, A))
    await asyncio.sleep(0)
    evictor.hold("two", (A,))
    evictor.drop("two", keep_blocks=False)
    again = asyncio.create_task(evict(evictor, A))  # not in the index, so it is only remembered
    assert await eviction == (1, 2 * KEY_BYTES)
    assert await again == (0, 0)
    pool.store(A)
    assert await sweep(evictor) == (1, 2 * KEY_BYTES)
    assert touched(registry) == evicted(blocks=2, keys=4)


async def test_second_eviction_remembers_the_keys_of_the_first(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    """Two clients with the same prompt leave at once. The second one finds the blocks purged, but not freed."""
    pool.store(A)
    pool.leased.update(keys_of(A))
    assert await evict(evictor, A) == (1, 0)
    assert await evict(evictor, A) == (0, 0)
    pool.leased.clear()
    assert await sweep(evictor) == (0, 2 * KEY_BYTES)


async def test_orphan_that_expires_during_a_sweep_gets_its_last_try(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock
) -> None:
    pool.store(A)
    pool.leased.update(keys_of(A))
    await evict(evictor, A)
    clock.advance(9999.0)
    sweeping = asyncio.create_task(sweep(evictor))
    await asyncio.sleep(0)
    clock.advance(1.0)
    assert await sweeping == (0, 0)
    pool.leased.clear()
    assert await sweep(evictor) == (0, 2 * KEY_BYTES)


async def test_last_sweep_forgets_nothing_that_came_after_it(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock
) -> None:
    """Another request uses the block and is aborted as well, while the last removal for the first one is open."""
    pool.store(A)
    pool.leased.update(keys_of(A))
    await evict(evictor, A)
    clock.advance(10_000.0)
    sweeping = asyncio.create_task(sweep(evictor))
    await asyncio.sleep(0)
    evictor.hold("two", (A,))
    evictor.drop("two", keep_blocks=False)
    await evict(evictor, A)
    await sweeping
    pool.leased.clear()
    pool.store(A)
    assert await sweep(evictor) == (1, 2 * KEY_BYTES)


async def test_expired_pins_are_evicted_with_their_own_labels(
    evictor: AtomicKVEvictor, pool: FakeMooncake, clock: SteppedClock, registry: CollectorRegistry
) -> None:
    """What the lifecycle sweeper does with `claim_expired`. Another session still needs B."""
    pool.store(A, B)
    evictor.pins.put(pin_of(A, B, expires_mono_ms=clock.now_ms))
    evictor.pins.put(pin_of(B, session="s2"))
    for pin in evictor.pins.claim_expired(clock.now_ms):
        await evictor.evict_blocks(block_hashes=pin.blocks, reason=EXPIRED, tier=pin.tier, ghost_type=ABANDONED)
    assert pool.index.pool == {B}
    assert touched(registry) == {
        "llm_cp_kv_evictions_total{mooncake_pool,ttl_expired,paid}": 1,
        "llm_cp_ghost_entries_prevented_total{abandoned_session_pin,ttl_expired}": 1,
        "llm_cp_orphaned_kv_reclaimed_bytes_total{paid}": 2 * KEY_BYTES,
    }


PINNED = "llm_cp_kv_blocks_protected_total{mooncake_inter_turn_pin,paid}"


async def test_pin_replaces_the_last_one(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry
) -> None:
    pool.store(A, B, C)
    await evictor.pin_session(pin_of(A, B))
    await evictor.pin_session(pin_of(B, C))
    assert pool.calls == [("pin", keys_of(A, B)), ("pin", keys_of(B, C)), ("unpin", keys_of(A))]
    assert touched(registry) == {PINNED: 4}


async def test_failed_pin_is_no_pin(
    evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    pool.store(A)
    pool.broken.add("pin")
    await evictor.pin_session(pin_of(A))
    assert not evictor.pins.covers(A)
    assert touched(registry) == {}
    assert [record.message for record in caplog.records] == ["pool_pin_failed"]


async def test_failed_pin_leaves_a_newer_one(evictor: AtomicKVEvictor, pool: FakeMooncake) -> None:
    pool.store(A, B)
    pool.broken.add("pin")
    failing = asyncio.create_task(evictor.pin_session(pin_of(A)))
    await asyncio.sleep(0)
    evictor.pins.put(newer := pin_of(B))
    await failing
    assert evictor.pins.live(0.0) == [newer]


async def test_cancelled_pin_stands(evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry) -> None:
    """The sweeper renews it, so it is as good as any other."""
    pool.store(A)
    pool.hanging.add("pin")
    pinning = asyncio.create_task(evictor.pin_session(pin_of(A)))
    await asyncio.sleep(0)
    pinning.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pinning
    assert evictor.pins.covers(A)
    assert touched(registry) == {PINNED: 1}


async def test_released_session(evictor: AtomicKVEvictor, pool: FakeMooncake, registry: CollectorRegistry) -> None:
    pool.store(A, B)
    pool.broken.add("unpin")  # is only logged
    evictor.pins.put(pin := pin_of(A, B))
    evictor.pins.put(pin_of(B, session="s2"))
    for _ in range(2):
        await evictor.release_pin(pin, EvictionReason.SESSION_COMPLETED)
    assert pool.calls == [("unpin", keys_of(A))]
    assert pool.index.pool == {A, B}
    assert touched(registry) == {"llm_cp_ghost_entries_prevented_total{abandoned_session_pin,session_completed}": 1}


# --------------------------------------------------------------------------- burst yield


@pytest.mark.parametrize(
    ("dram_active", "gap_ms", "yields"),
    [(0.8801, 50.1, True), (0.88, 50.1, False), (0.8801, 50.0, False)],
)
def test_node_yields_to_a_slow_interactive_stream(
    cfg: CPConfig, dram_active: float, gap_ms: float, yields: bool
) -> None:
    streams = InteractiveStreams(cfg)
    streams.start("r1", "d0")
    streams.token("r1", 1000.0)
    streams.token("r1", 1000.0 + gap_ms)
    snap = cluster(decode_node("d0", dram_active=dram_active), decode_node("d1", dram_active=0.99))
    assert streams.yielding(snap, 1000.0 + gap_ms) == ({"d0"} if yields else set())


def test_stream_without_a_gap_is_not_settled(cfg: CPConfig) -> None:
    streams = InteractiveStreams(cfg)
    snap = cluster(decode_node(dram_active=0.9))
    assert streams.yielding(snap, 0.0) == set()
    streams.start("r1", "d0")
    assert streams.yielding(snap, 0.0) == {"d0"}
    streams.token("r1", 0.0)
    assert streams.yielding(snap, 0.0) == {"d0"}
    streams.token("r1", 10.0)
    assert streams.yielding(snap, 10.0) == set()
    assert streams.yielding(snap, 60.1) == {"d0"}  # the stream stalls
    streams.stop("r1")
    assert streams.yielding(snap, 60.1) == set()


def test_node_tpot_is_the_mean_of_smoothed_gaps(cfg: CPConfig) -> None:
    streams = InteractiveStreams(cfg)
    for request_id in ("r1", "r2", "no gap yet"):
        streams.start(request_id, "d0")
        streams.token(request_id, 0.0)
    streams.token("r1", 20.0)
    streams.token("r1", 40.0)
    snap = cluster(decode_node(dram_active=0.9))
    streams.token("r2", 80.0)  # mean of max(20, 80 - 40) and 80 = 60
    assert streams.yielding(snap, 80.0) == {"d0"}
    streams.token("r1", 80.0)  # EWMA with alpha 0.3: 0.3 * 40 + 0.7 * 20 = 26; the mean is 53
    assert streams.yielding(snap, 80.0) == {"d0"}
    streams.token("r2", 90.0)  # 0.3 * 10 + 0.7 * 80 = 59; with 26 the mean is 42.5
    assert streams.yielding(snap, 90.0) == set()


def test_other_streams_and_vanished_nodes_are_ignored(cfg: CPConfig) -> None:
    streams = InteractiveStreams(cfg)
    streams.token("batch", 0.0)
    streams.stop("batch")
    streams.start("r1", "gone")
    assert streams.yielding(cluster(decode_node(dram_active=0.9)), 0.0) == set()


# --------------------------------------------------------------------------- scripted workers

HANG = object()
Step: TypeAlias = bytes | float | Exception | object
DONE = b"data: [DONE]\n\n"


class Reply(httpx.AsyncByteStream):
    """A worker's response. It sends bytes, lets time pass for a float, raises an exception, and stops at `HANG`.

    What is in `before` happens before the headers.
    """

    clock: SteppedClock  # set by `VLLM`

    def __init__(self, *steps: Step, status: int = 200, before: Sequence[Step] = ()) -> None:
        self.steps = steps
        self.status = status
        self.before = before
        self.opened = self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for step in self.steps:
            async for chunk in self.play(step):
                yield chunk

    async def play(self, step: Step) -> AsyncIterator[bytes]:
        await asyncio.sleep(0)
        if isinstance(step, bytes):
            yield step
        elif isinstance(step, float):
            self.clock.advance(step)
        elif isinstance(step, Exception):
            raise step
        else:
            await asyncio.Event().wait()

    async def aclose(self) -> None:
        self.closed = True
        await asyncio.sleep(0)


def sse(data: JsonValue) -> bytes:
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"


def chunk(finish_reason: str | None = None, **delta: JsonValue) -> bytes:
    return sse({"id": "x", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})


def usage(completion_tokens: int) -> bytes:
    return sse({"id": "x", "choices": [], "usage": {"prompt_tokens": 4000, "completion_tokens": completion_tokens}})


def completion(finish_reason: str, completion_tokens: int = 1) -> bytes:
    message: JsonValue = {"role": "assistant", "content": "Hi"}
    return json.dumps(
        {
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
            "usage": {"completion_tokens": completion_tokens},
        }
    ).encode()


ROLE = chunk(role="assistant", content="")
HI, THERE, STOP = chunk(content="Hi"), chunk(content=" there"), chunk("stop")
ANSWER = [ROLE, HI, THERE, STOP]
"""What the client gets of a normal answer, before `DONE`."""


class VLLM:
    """All workers in one. The prefill takes 300 ms. The answer starts 70 ms after its request, and has 3 tokens."""

    def __init__(self, clock: SteppedClock) -> None:
        self.clock = clock
        self.prefill = Reply(300.0, completion("length"))
        self.answer = Reply(70.0, ROLE, HI, 30.0, THERE, 50.0, STOP, usage(3), DONE)
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.request_ids: list[str] = []
        self.on_answer: Callable[[], None] = lambda: None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        self.calls.append((str(request.url), payload))
        self.request_ids.append(request.headers["X-Request-Id"])
        reply = self.prefill
        if not payload.get("kv_transfer_params", {}).get("do_remote_decode"):
            reply = self.answer
            self.on_answer()
        reply.clock = self.clock
        for step in reply.before:
            async for _ in reply.play(step):
                pass
        reply.opened = True
        return httpx.Response(reply.status, stream=reply)


class Workers(WorkerRegistry):
    """Registered workers by node id. Every prefill worker has an engine id, unless it is `restarting`."""

    def __init__(self) -> None:
        self.restarting = False

    def endpoint(self, node_id: str) -> WorkerEndpoint:
        role = NodeRole.PREFILL if node_id.startswith("p") else NodeRole.DECODE
        return WorkerEndpoint(
            node_id=node_id,
            role=role,
            url=f"http://{node_id}:8000",
            bootstrap_url=f"http://{node_id}:8998",
            kv_events="",
            kv_replay="",
            dcgm_url="",
        )

    def engine_id(self, node_id: str) -> str:
        if self.restarting:
            raise WorkerError(node_id, "the engine id is unknown")
        return f"engine-{node_id}"


class Client(FakeHTTPRequest):
    """A client that has gone when the test says so."""

    gone = False

    async def is_disconnected(self) -> bool:
        await asyncio.sleep(0)
        return self.gone


class RecordedLengths(OutputLengths):
    def __init__(self, cfg: PlaceConfig) -> None:
        super().__init__(cfg)
        self.observed: list[tuple[WorkloadType, int]] = []

    def observe(self, workload_type: WorkloadType, n_out: int) -> None:
        self.observed.append((workload_type, n_out))


class Stack:
    """Every stage up to hop, with scripted workers and an in-memory pool."""

    def __init__(
        self,
        cfg: CPConfig,
        clock: SteppedClock,
        metrics: CPMetrics,
        index: PoolIndex,
        pool: FakeMooncake,
        evictor: AtomicKVEvictor,
    ) -> None:
        self.clock, self.index, self.pool, self.evictor = clock, index, pool, evictor
        self.flow = Flow(cfg, clock, metrics, index)
        self.vllm, self.workers, self.client = VLLM(clock), Workers(), Client()
        self.streams, self.output_lengths = InteractiveStreams(cfg), RecordedLengths(cfg.place)
        self.forecast: dict[str, Any] = {"n_out_est": 100, "predicted_decode_ms": 2000.0}
        self.body: dict[str, Any] = {}
        self.hop = HopExecutor(
            cfg,
            client=httpx.AsyncClient(transport=httpx.MockTransport(self.vllm)),
            workers=self.workers,
            snapshot=lambda: self.flow.snap,
            index=index,
            pending=self.flow.pending,
            placer=self.flow.placer,
            dispatcher=self.flow.dispatcher,
            evictor=evictor,
            streams=self.streams,
            output_lengths=self.output_lengths,
            clock=clock,
            metrics=metrics,
        )

    async def start(
        self, ctx: RequestContext, pclass: PriorityClass = P2, *, clamped: bool = False
    ) -> AsyncGenerator[bytes, None]:
        """Dispatch the request, and return its answer before anything of it has run."""
        placement = replace(await self.flow(ctx), **self.forecast)
        decision = replace(admitted(ctx, pclass), max_tokens_clamped=clamped)
        return self.hop.execute(decision, placement, chat(stream=ctx.stream, **self.body), self.client)

    async def run(self, ctx: RequestContext, pclass: PriorityClass = P2, *, clamped: bool = False) -> list[bytes]:
        """Run the request to its end, and check that it leaves nothing behind."""
        answer = await self.start(ctx, pclass, clamped=clamped)
        try:
            async with contextlib.aclosing(answer):
                return [event async for event in answer]
        finally:
            await self.check_nothing_left(ctx)

    async def check_nothing_left(self, ctx: RequestContext) -> None:
        task = asyncio.current_task()
        assert task is not None
        assert task.cancelling() == 0
        await settle()  # the event loop closes httpx's iterators in tasks of its own
        assert "_Watch" not in str(asyncio.all_tasks())
        assert all(reply.closed for reply in (self.vllm.prefill, self.vllm.answer) if reply.opened)
        assert not self.streams.yielding(cluster(decode_node(dram_active=1.0)), 0.0)
        assert not any(self.evictor._held.values())


@pytest.fixture
def stack(
    cfg: CPConfig,
    clock: SteppedClock,
    metrics: CPMetrics,
    index: PoolIndex,
    pool: FakeMooncake,
    evictor: AtomicKVEvictor,
) -> Stack:
    return Stack(cfg, clock, metrics, index, pool, evictor)


def counters(registry: CollectorRegistry) -> dict[str, float]:
    """The counters that hop increments, without their common prefix."""
    return {name.removeprefix("llm_cp_"): value for name, value in touched(registry).items()}


def histogram(registry: CollectorRegistry, name: str, **labels: str) -> tuple[float | None, float | None]:
    """Count and sum."""
    full = f"llm_cp_{name}"
    return registry.get_sample_value(f"{full}_count", labels), registry.get_sample_value(f"{full}_sum", labels)


TTFT = {"traffic_class": "interactive", "tier": "paid", "priority_class": "P2"}
TPOT = {"traffic_class": "interactive", "tier": "paid"}
LINK = {"source_node": "p0", "target_node": "d0"}

COMPLETED = {
    "hop_decisions_total{prefill_to_decode,paid}": 1,
    "tenant_compute_tokens_total{tenant-a,paid,prefill}": 4000,
    "kv_blocks_transferred_total{prefill,decode,paid}": 7,
    "tenant_compute_tokens_total{tenant-a,paid,decode}": 3,
    "requests_outcome_total{completed,hop,paid}": 1,
}


# --------------------------------------------------------------------------- a request from start to end


async def test_stream(stack: Stack, registry: CollectorRegistry) -> None:
    ctx = prompt(stack.clock)
    stack.body = {"temperature": 0.2}
    assert await stack.run(ctx) == [*ANSWER, DONE]

    (prefill_url, prefill), (decode_url, decode) = stack.vllm.calls
    assert (prefill_url, decode_url) == ("http://p0:8000/v1/chat/completions", "http://d0:8000/v1/chat/completions")
    body = chat(stream=True, temperature=0.2)
    assert prefill == prefill_request(body, ctx)
    assert decode == decode_request(body, ctx, max_tokens=200, source=SOURCE)
    assert stack.vllm.request_ids == ["req-1", "req-1"]

    assert counters(registry) == COMPLETED
    assert histogram(registry, "ttft_ms", **TTFT) == (1, 370.0)
    assert histogram(registry, "tpot_ms", **TPOT) == (1, 15.0)  # 30 ms between 3 tokens
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (1, 50.0)  # 70 ms less one step of 20 ms
    assert stack.output_lengths.observed == [(WorkloadType.AGENT, 3)]


def record_requests(stack: Stack) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    async def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return await stack.vllm(request)

    stack.hop._client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    return seen


async def test_only_these_headers_are_sent(stack: Stack) -> None:
    seen = record_requests(stack)
    await stack.run(prompt(stack.clock))
    generic = {"host", "accept", "accept-encoding", "connection", "user-agent", "content-length", "content-type"}
    assert [request.headers.keys() - generic for request in seen] == [{"x-request-id"}] * 2


async def test_only_connecting_has_a_timeout(stack: Stack) -> None:
    """A long prefill or a slow token is no failure. The watch ends the request at its deadline."""
    seen = record_requests(stack)
    await stack.run(prompt(stack.clock))
    connect_sec = stack.flow.cfg.upstreams.connect_timeout_sec
    expected = {"connect": connect_sec, "read": None, "write": None, "pool": None}
    assert [request.extensions["timeout"] for request in seen] == [expected] * 2


async def test_resident_blocks_are_not_copied(stack: Stack, registry: CollectorRegistry) -> None:
    stack.index.tokens["d0"] = 1152
    await stack.run(prompt(stack.clock))
    assert counters(registry) == COMPLETED | {
        "kv_blocks_transferred_total{prefill,decode,paid}": 5,
        "kv_blocks_skipped_copy_total{already_resident_on_decode,paid}": 2,
    }


async def test_latency_is_never_negative(stack: Stack, registry: CollectorRegistry) -> None:
    """The first event comes sooner than one predicted decode step of 20 ms."""
    stack.vllm.answer = Reply(10.0, *ANSWER, DONE)
    await stack.run(prompt(stack.clock))
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (1, 0.0)


@pytest.mark.parametrize(
    ("traffic_class", "stream", "counts"),
    [(INTERACTIVE, True, True), (INTERACTIVE, False, False), (RAG_HEAVY, True, False), (BATCH, True, False)],
)
async def test_decode_worker_yields_to_interactive_streams_only(
    stack: Stack, traffic_class: TrafficClass, stream: bool, counts: bool
) -> None:
    """While the decode request is on its way. Without streaming, nobody sees the single tokens."""
    saturated, seen = cluster(decode_node(dram_active=0.89)), []
    stack.vllm.on_answer = lambda: seen.append(stack.streams.yielding(saturated, stack.clock.now_ms))
    if not stream:
        stack.vllm.answer = Reply(completion("stop"))
    await stack.run(replace(prompt(stack.clock), traffic_class=traffic_class, stream=stream))
    assert seen == [{"d0"} if counts else set()]


async def test_usage_goes_to_clients_that_ask(stack: Stack) -> None:
    stack.body = {"stream_options": {"include_usage": True}}
    assert await stack.run(prompt(stack.clock)) == [*ANSWER, usage(3), DONE]


async def test_answer_without_streaming(stack: Stack, registry: CollectorRegistry) -> None:
    """There is no first token to time, so only the counters move."""
    body = completion("stop", 3)
    stack.vllm.answer = Reply(70.0, body[:10], body[10:])
    assert await stack.run(replace(prompt(stack.clock), stream=False)) == [body]
    assert counters(registry) == COMPLETED
    assert histogram(registry, "ttft_ms", **TTFT) == (None, None)
    assert histogram(registry, "tpot_ms", **TPOT) == (None, None)
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (None, None)
    assert stack.output_lengths.observed == [(WorkloadType.AGENT, 3)]


@pytest.mark.parametrize("stream", [True, False])
async def test_colocated(stack: Stack, registry: CollectorRegistry, stream: bool) -> None:
    if not stream:
        stack.vllm.answer = Reply(70.0, completion("stop", 3))
    ctx = replace(prompt(stack.clock, 400), stream=stream)
    expected = [*ANSWER, DONE] if stream else [completion("stop", 3)]
    assert await stack.run(ctx) == expected
    ((url, payload),) = stack.vllm.calls
    assert url == "http://p0:8000/v1/chat/completions"
    assert payload == decode_request(chat(stream=stream), ctx, max_tokens=200, source=None)
    assert counters(registry) == {
        "hop_decisions_total{colocated_no_hop,paid}": 1,
        "kv_blocks_skipped_copy_total{colocated_local_execution,paid}": 1,
        "tenant_compute_tokens_total{tenant-a,paid,prefill}": 400,
        "tenant_compute_tokens_total{tenant-a,paid,decode}": 3,
        "requests_outcome_total{completed,hop,paid}": 1,
    }


async def test_load_follows_the_request(stack: Stack) -> None:
    """The dispatcher hands out capacity by these numbers."""
    pending, seen = stack.flow.pending, []

    def look() -> None:
        loaded = pending.added_to(stack.flow.snap, tokens_ahead=0)
        d0 = loaded.nodes["d0"].running_seqs
        seen.append((pending.queued_tokens("p0"), round(loaded.nodes["p0"].kv_cache_usage, 4), d0))

    answer = await stack.start(prompt(stack.clock))
    look()
    stack.vllm.on_answer = look
    async for event in answer:
        if event == ROLE:
            look()
    # U_KV(p0) is 0.4 and then, with the prompt and its states, 0.4 + (4,000 + 5,184) / 823,680
    assert seen == [(4000, 0.4111, 1), (0, 0.4, 1), (0, 0.4, 1)]


async def test_load_of_a_colocated_request_is_on_one_worker(stack: Stack) -> None:
    pending, seen = stack.flow.pending, []

    def look() -> None:
        seen.append((pending.queued_tokens("p0"), pending.sequences("p0"), pending.sequences("d0")))

    answer = await stack.start(prompt(stack.clock, 400))
    look()
    stack.vllm.on_answer = look
    async for event in answer:
        if event == ROLE:
            look()
    assert seen == [(400, 0, 1), (400, 1, 0), (0, 1, 0)]
    assert pending.kv_tokens(stack.flow.snap) == 0


@pytest.mark.parametrize(("pending_tokens", "hop_type"), [(0, "colocated_no_hop"), (20_000, "prefill_to_decode")])
async def test_colocation_sees_the_pending_requests(
    stack: Stack, registry: CollectorRegistry, pending_tokens: int, hop_type: str
) -> None:
    """p0 reports U_KV 0.78. 20,000 tokens that it does not show yet are another 2.4%."""
    stack.flow.snap = cluster(prefill_node(kv_cache_usage=0.78), decode_node())
    stack.flow.pending.add("other", 0, expires_mono_ms=math.inf)
    stack.flow.pending.dispatch("other", PairLoad("p0", "elsewhere", 0, pending_tokens, 0, 0, 0))
    await stack.run(prompt(stack.clock, 400))
    assert counters(registry)[f"hop_decisions_total{{{hop_type},paid}}"] == 1


@pytest.mark.parametrize(("kv", "hop_type"), [(0.7971, "colocated_no_hop"), (0.7972, "prefill_to_decode")])
async def test_own_prefill_load_counts_once(
    stack: Stack, registry: CollectorRegistry, kv: float, hop_type: str
) -> None:
    """dU_total = (511 + 100 + 1,728) / 823,680 = 0.00284, and the limit is 0.80."""
    stack.flow.snap = cluster(prefill_node(kv_cache_usage=kv), decode_node())
    await stack.run(prompt(stack.clock, 511))
    assert counters(registry)[f"hop_decisions_total{{{hop_type},paid}}"] == 1


async def test_straggler_moves_to_an_idle_worker(stack: Stack, registry: CollectorRegistry) -> None:
    """p1 was busy when the request was placed. Now p0 has more to do, and p1 finds two blocks in the pool."""
    stack.flow.snap = cluster(prefill_node("p0"), prefill_node("p1", pool_bandwidth_bps=1e12), decode_node())
    ctx, pending = prompt(stack.clock), stack.flow.pending
    stack.pool.store(*ctx.block_hashes[:2])
    busy = occupy(pending, "p1", 10_000)
    answer = await stack.start(ctx)
    assert (pending.queued_tokens("p0"), pending.queued_tokens("p1")) == (4000, 10_000)
    pending.discard(busy)
    occupy(pending, "p0", 6000)
    stack.vllm.on_answer = lambda: queued.append((pending.queued_tokens("p0"), pending.queued_tokens("p1")))
    queued: list[tuple[int, int]] = []

    assert [event async for event in answer] == [*ANSWER, DONE]
    (prefill_url, _), (decode_url, decode) = stack.vllm.calls
    assert (prefill_url, decode_url) == ("http://p1:8000/v1/chat/completions", "http://d0:8000/v1/chat/completions")
    assert decode["kv_transfer_params"]["remote_bootstrap_addr"] == "http://p1:8998"
    assert decode["kv_transfer_params"]["remote_engine_id"] == "engine-p1"
    assert queued == [(6000, 0)]
    assert counters(registry) == COMPLETED | {
        "hop_decisions_total{prefill_queue_migration,paid}": 1,
        "kv_blocks_skipped_copy_total{local_mooncake_zero_copy,paid}": 2,
        "tenant_compute_tokens_total{tenant-a,paid,prefill}": 2848,
    }


async def test_straggler_counts_on_its_new_worker_during_the_prefill(stack: Stack) -> None:
    """And nobody can take away the blocks that p1 loads from the pool."""
    stack.flow.snap = cluster(prefill_node("p0"), prefill_node("p1", pool_bandwidth_bps=1e12), decode_node())
    ctx, pending = prompt(stack.clock), stack.flow.pending
    stack.pool.store(*ctx.block_hashes[:2])
    busy = occupy(pending, "p1", 10_000)
    answer = await stack.start(ctx)
    pending.discard(busy)
    occupy(pending, "p0", 6000)
    stack.vllm.prefill = Reply(HANG)
    prefilling = asyncio.create_task(consume(answer, []))
    await settle()
    assert [url for url, _ in stack.vllm.calls] == ["http://p1:8000/v1/chat/completions"]
    assert (pending.queued_tokens("p0"), pending.queued_tokens("p1")) == (6000, 2848)
    assert await evict(stack.evictor, *ctx.block_hashes) == (0, 0)
    prefilling.cancel()
    with pytest.raises(asyncio.CancelledError):
        await prefilling


async def test_shortened_prompt_reaches_both_workers(stack: Stack) -> None:
    ctx = prompt(stack.clock, 600, rag_chunk_offsets=((0, 100),))
    await stack.run(ctx)
    assert [payload["kv_transfer_params"]["prompt_token_ids"] for _, payload in stack.vllm.calls] == [
        list(range(600)),
        list(range(600)),
    ]


async def test_degraded_by_admission(stack: Stack, registry: CollectorRegistry) -> None:
    await stack.run(prompt(stack.clock), clamped=True)
    assert counters(registry)["requests_outcome_total{degraded,admit,paid}"] == 1


async def test_labels_of_a_free_batch_request(stack: Stack, registry: CollectorRegistry) -> None:
    """`p99_spread` compares traffic classes, so a wrong label would hide that interactive requests suffer."""
    stack.index.tokens["d0"] = 1152
    ctx = replace(prompt(stack.clock, tier=Tier.FREE), traffic_class=BATCH, workload_type=WorkloadType.CHAT)
    await stack.run(ctx, P5)
    assert counters(registry) == {
        "hop_decisions_total{prefill_to_decode,free}": 1,
        "tenant_compute_tokens_total{tenant-a,free,prefill}": 4000,
        "kv_blocks_transferred_total{prefill,decode,free}": 5,
        "kv_blocks_skipped_copy_total{already_resident_on_decode,free}": 2,
        "tenant_compute_tokens_total{tenant-a,free,decode}": 3,
        "requests_outcome_total{completed,hop,free}": 1,
    }
    assert histogram(registry, "ttft_ms", traffic_class="batch", tier="free", priority_class="P5") == (1, 370.0)
    assert histogram(registry, "tpot_ms", traffic_class="batch", tier="free") == (1, 15.0)
    assert stack.output_lengths.observed == [(WorkloadType.CHAT, 3)]


async def test_labels_of_a_free_request_that_is_aborted(stack: Stack, registry: CollectorRegistry) -> None:
    ctx = prompt(stack.clock, tier=Tier.FREE)
    stack.vllm.on_answer = lambda: stack.pool.store(*ctx.block_hashes)
    answer = await stack.start(ctx, P4)
    assert await anext(answer) == ROLE
    await answer.aclose()
    assert counters(registry) == {
        "hop_decisions_total{prefill_to_decode,free}": 1,
        "tenant_compute_tokens_total{tenant-a,free,prefill}": 4000,
        "kv_blocks_transferred_total{prefill,decode,free}": 7,
        "timeout_work_prevented_total{mid_decode_stream,client_disconnected,free}": 1,
        "kv_evictions_total{mooncake_pool,hop_aborted,free}": 6,
        "ghost_entries_prevented_total{orphaned_kv_block,hop_aborted}": 6,
        "orphaned_kv_reclaimed_bytes_total{free}": 12 * KEY_BYTES,
    }
    assert stack.output_lengths.observed == []  # its length says nothing about such requests (SI-055)


async def test_tenants_beyond_the_limit_share_a_label(
    cfg: CPConfig,
    clock: SteppedClock,
    metrics: CPMetrics,
    index: PoolIndex,
    pool: FakeMooncake,
    evictor: AtomicKVEvictor,
    registry: CollectorRegistry,
) -> None:
    telemetry = cfg.telemetry.model_copy(update={"label_top_n": 1})
    stack = Stack(cfg.model_copy(update={"telemetry": telemetry}), clock, metrics, index, pool, evictor)
    for tenant_id in ("first", "second", "third"):
        ctx = prompt(clock, 400, request_id=tenant_id, tenant_id=tenant_id)
        await stack.run(ctx)
        stack.flow.dispatcher.finished(tenant_id)
    tokens = {name: value for name, value in counters(registry).items() if name.startswith("tenant_compute")}
    assert tokens == {
        "tenant_compute_tokens_total{first,paid,prefill}": 400,
        "tenant_compute_tokens_total{first,paid,decode}": 3,
        "tenant_compute_tokens_total{__other__,paid,prefill}": 800,
        "tenant_compute_tokens_total{__other__,paid,decode}": 6,
    }


# --------------------------------------------------------------------------- SSE


@pytest.mark.parametrize("size", [1, 2, 3, 7, 50, 10_000])
async def test_events_arrive_in_any_pieces(stack: Stack, size: int) -> None:
    """One `bytes` per event, whatever the network does with them. The text has characters of 2, 3 and 4 bytes."""
    events = [ROLE, chunk(content="é\u2028€"), chunk(reasoning="\U0001f600"), STOP]
    wire = b"".join([*events, usage(2), DONE])
    stack.vllm.answer = Reply(*(wire[start : start + size] for start in range(0, len(wire), size)))
    assert await stack.run(prompt(stack.clock)) == [*events, DONE]


async def test_crlf_and_comments(stack: Stack, registry: CollectorRegistry) -> None:
    """A comment is no answer, so those before the second event are dropped: they must not fix the HTTP status."""
    role, hi, stop = (event.replace(b"\n\n", b"\r\n\r\n") for event in (ROLE, HI, STOP))
    ping = b": ping\r\n\r\n"
    stack.vllm.answer = Reply(10.0, ping, 60.0, role, ping, hi, ping, stop, usage(1), b"data: [DONE]\r\n\r\n")
    assert await stack.run(prompt(stack.clock)) == [role, hi, ping, stop, DONE]
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (1, 50.0)


async def test_opening_chunk_waits_for_the_next_event(stack: Stack, registry: CollectorRegistry) -> None:
    """vLLM sends it even if the KV transfer has failed. Its own arrival, after 70 ms, ends the transfer."""
    stack.vllm.answer = Reply(70.0, ROLE, 30.0, HI, STOP, usage(1), DONE)
    answer = await stack.start(ctx := prompt(stack.clock))
    assert await anext(answer) == ROLE
    assert stack.clock.now_ms == 1_000_400.0
    assert [event async for event in answer] == [HI, STOP, DONE]
    await stack.check_nothing_left(ctx)
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (1, 50.0)
    assert histogram(registry, "ttft_ms", **TTFT) == (1, 400.0)


@pytest.mark.parametrize(
    "events",
    [
        [ROLE, ROLE, HI, STOP],  # only the first one is held back
        [ROLE, STOP],
        [STOP],
        [chunk("stop", role="assistant", content="Hi")],
        [sse({"choices": [{"delta": {"role": "assistant"}}], "usage": {"completion_tokens": 0}}), HI, STOP],
    ],
)
async def test_streams_that_begin_in_other_ways(stack: Stack, registry: CollectorRegistry, events: list[bytes]) -> None:
    stack.vllm.answer = Reply(*events, DONE)
    assert await stack.run(prompt(stack.clock)) == [*events, DONE]
    assert counters(registry)["kv_blocks_transferred_total{prefill,decode,paid}"] == 7
    assert histogram(registry, "kv_transfer_latency_ms", **LINK)[0] == 1


@pytest.mark.parametrize(
    "delta",
    [{"content": "Hi"}, {"reasoning": "Hm"}, {"tool_calls": [{"index": 0, "function": {"arguments": "{"}}]}],
)
async def test_first_token_can_be_of_any_kind(stack: Stack, registry: CollectorRegistry, delta: dict[str, Any]) -> None:
    stack.vllm.answer = Reply(ROLE, 100.0, chunk(**delta), STOP, usage(1), DONE)
    await stack.run(prompt(stack.clock))
    assert histogram(registry, "ttft_ms", **TTFT) == (1, 400.0)
    assert histogram(registry, "tpot_ms", **TPOT) == (None, None)  # one token has no gap


async def test_token_in_the_last_event_counts(stack: Stack, registry: CollectorRegistry) -> None:
    stack.vllm.answer = Reply(HI, 30.0, chunk("length", content="!"), usage(2), DONE)
    await stack.run(prompt(stack.clock))
    assert histogram(registry, "tpot_ms", **TPOT) == (1, 30.0)


@pytest.mark.parametrize("steps", [(chunk(content="forty tokens"), STOP), (HI + THERE + STOP,)], ids=["event", "chunk"])
async def test_answer_that_comes_at_once_has_no_tpot(
    stack: Stack, registry: CollectorRegistry, steps: tuple[bytes, ...]
) -> None:
    """All tokens in one event, or all events together. A TPOT of 0 ms would hide how slow the worker is.

    That the client takes 50 ms for every event says nothing about the worker either.
    """
    stack.vllm.answer = Reply(ROLE, 500.0, *steps, 20.0, usage(40), DONE)
    async for event in await stack.start(prompt(stack.clock)):
        stack.clock.advance(50.0 if event != ROLE else 0.0)
    assert histogram(registry, "ttft_ms", **TTFT) == (1, 800.0)
    assert histogram(registry, "tpot_ms", **TPOT) == (None, None)


async def test_one_token_in_two_events_has_no_tpot(stack: Stack, registry: CollectorRegistry) -> None:
    stack.vllm.answer = Reply(HI, 30.0, THERE, STOP, usage(1), DONE)
    await stack.run(prompt(stack.clock))
    assert histogram(registry, "tpot_ms", **TPOT) == (None, None)


async def test_stream_may_end_without_done(
    stack: Stack, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    """The client has its whole answer, so it gets a proper end, and the worker has not failed."""
    stack.vllm.answer = Reply(HI, STOP, httpx.ReadError("reset"))
    assert await stack.run(prompt(stack.clock)) == [HI, STOP, DONE]
    assert counters(registry)["requests_outcome_total{completed,hop,paid}"] == 1
    assert caplog.records == []


# --------------------------------------------------------------------------- gates


def wasted(reason: str, **other: float) -> dict[str, float]:
    return {
        "hop_decisions_total{prefill_to_decode,paid}": 1,
        "tenant_compute_tokens_total{tenant-a,paid,prefill}": 4000,
        f"timeout_work_prevented_total{{pre_decode_hop,{reason},paid}}": 1,
        "wasted_prefill_tokens_total{paid}": 4000,
        "kv_blocks_skipped_copy_total{aborted_pre_hop,paid}": 7,
        **other,
    }


@pytest.mark.parametrize(
    ("prefill_ms", "reason"),
    [
        (57_999.0, None),
        (58_000.0, None),  # exactly the predicted 2,000 ms are left
        (58_001.0, "insufficient_decode_slack"),
        (59_999.0, "insufficient_decode_slack"),
    ],
)
async def test_pre_decode_gate(
    stack: Stack, registry: CollectorRegistry, prefill_ms: float, reason: str | None
) -> None:
    stack.vllm.prefill = Reply(prefill_ms, completion("length"))
    if reason is None:
        assert await stack.run(prompt(stack.clock)) == [*ANSWER, DONE]
        return
    with pytest.raises(DeadlineExceeded) as caught:
        await stack.run(prompt(stack.clock))
    assert caught.value.reason == reason
    assert len(stack.vllm.calls) == 1
    assert counters(registry) == wasted(reason)


async def test_abort_before_the_hop_wastes_only_what_was_computed(stack: Stack, registry: CollectorRegistry) -> None:
    """p0 had four of the seven blocks, so it computed 1,696 tokens. d0 has two, so five would have been copied."""
    stack.forecast |= {"n_hit_hbm": 2304, "n_compute": 1696}
    stack.index.tokens["d0"] = 1152
    stack.vllm.prefill = Reply(59_000.0, completion("length"))
    with pytest.raises(DeadlineExceeded):
        await stack.run(prompt(stack.clock))
    assert counters(registry) == wasted("insufficient_decode_slack") | {
        "tenant_compute_tokens_total{tenant-a,paid,prefill}": 1696,
        "wasted_prefill_tokens_total{paid}": 1696,
        "kv_blocks_skipped_copy_total{aborted_pre_hop,paid}": 5,
    }


async def test_client_that_left_during_the_prefill(stack: Stack, registry: CollectorRegistry) -> None:
    """The prefill was already done, so the gate is the first to see it."""
    gone_after = Reply(300.0, completion("length"))
    stack.vllm.prefill = gone_after
    answer = await stack.start(prompt(stack.clock))
    prefilled = stack.flow.dispatcher.prefilled

    def leave(request_id: str) -> None:
        prefilled(request_id)
        stack.client.gone = True

    stack.flow.dispatcher.prefilled = leave  # type: ignore[method-assign]
    with pytest.raises(ClientDisconnected):
        await anext(answer)
    assert len(stack.vllm.calls) == 1
    assert counters(registry) == wasted("client_disconnected")


def saturate(stack: Stack, dram_active: float = 0.89) -> None:
    """Another interactive stream runs on d0, and has no second token yet."""
    stack.streams.start("other", "d0")
    stack.flow.snap = cluster(prefill_node(), decode_node(dram_active=dram_active))


YIELDED = "interactive_fasttrack_total{decode_burst_yield}"


@pytest.mark.parametrize(
    ("traffic_class", "max_tokens", "dram_active", "sent"),
    [
        (BATCH, 513, 0.89, 512),
        (RAG_HEAVY, 2000, 0.89, 512),
        (BATCH, 512, 0.89, 512),
        (BATCH, 513, 0.88, 513),
        (INTERACTIVE, 513, 0.89, 513),
    ],
)
async def test_burst_clamp(
    stack: Stack,
    registry: CollectorRegistry,
    traffic_class: TrafficClass,
    max_tokens: int,
    dram_active: float,
    sent: int,
) -> None:
    saturate(stack, dram_active)
    ctx = replace(prompt(stack.clock, max_tokens=max_tokens), traffic_class=traffic_class)
    async for _ in await stack.start(ctx):
        pass
    assert stack.vllm.calls[1][1]["max_tokens"] == sent
    clamped = sent < max_tokens
    assert counters(registry).get(YIELDED) == (1 if clamped else None)
    outcome = "degraded" if clamped else "completed"
    assert counters(registry)[f"requests_outcome_total{{{outcome},hop,paid}}"] == 1


async def test_hop_that_was_moved_and_clamped_counts_once(stack: Stack, registry: CollectorRegistry) -> None:
    """Placement has counted it already (SI-024)."""
    saturate(stack)
    stack.forecast["steering"] = Steering(0, False, burst_yielded=True)
    ctx = replace(prompt(stack.clock, max_tokens=513), traffic_class=BATCH)
    async for _ in await stack.start(ctx):
        pass
    assert stack.vllm.calls[1][1]["max_tokens"] == 512
    assert YIELDED not in counters(registry)


async def test_clamp_by_admission_and_by_hop(stack: Stack, registry: CollectorRegistry) -> None:
    """Stage `hop` is for requests that only hop has clamped (SI-017)."""
    saturate(stack)
    ctx = replace(prompt(stack.clock, max_tokens=513), traffic_class=BATCH)
    async for _ in await stack.start(ctx, clamped=True):
        pass
    outcomes = {name: value for name, value in counters(registry).items() if name.startswith("requests_outcome")}
    assert outcomes == {"requests_outcome_total{degraded,admit,paid}": 1}
    assert counters(registry)[YIELDED] == 1


@pytest.mark.parametrize(("prefill_ms", "runs"), [(58_976.0, True), (58_977.0, False)])
async def test_clamped_request_needs_less_time(
    stack: Stack, registry: CollectorRegistry, prefill_ms: float, runs: bool
) -> None:
    """2,000 ms for 1,000 tokens are 1,024 ms for 512. A request that stops at the gate was not helped by the clamp."""
    saturate(stack)
    stack.forecast["n_out_est"] = 1000
    stack.vllm.prefill = Reply(prefill_ms, completion("length"))
    answer = await stack.start(replace(prompt(stack.clock, max_tokens=2000), traffic_class=BATCH))
    if runs:
        assert await anext(answer) == ROLE
    else:
        with pytest.raises(DeadlineExceeded):
            await anext(answer)
    await answer.aclose()
    assert (YIELDED in counters(registry)) == runs


@pytest.mark.parametrize("phase", ["prefill headers", "prefill body", "headers", "first event", "second event"])
@pytest.mark.parametrize("gone", [True, False])
async def test_worker_that_hangs_before_the_answer(
    stack: Stack, registry: CollectorRegistry, phase: str, gone: bool
) -> None:
    hanging = Reply(before=[HANG]) if "headers" in phase else Reply(ROLE if "second" in phase else b": ping\n\n", HANG)
    if "prefill" in phase:
        stack.vllm.prefill = hanging
    else:
        stack.vllm.answer = hanging
    request = asyncio.create_task(stack.run(prompt(stack.clock)))
    await settle()
    assert not request.done()
    if gone:
        stack.client.gone = True
        stack.clock.advance(249.5)
        await settle()
        assert not request.done()
        stack.clock.advance(0.5)
        with pytest.raises(ClientDisconnected):
            await request
    else:
        stack.clock.advance(60_000.0)
        with pytest.raises(DeadlineExceeded) as caught:
            await request
        assert caught.value.reason == "deadline_expired"
    gate = "pre_decode_hop" if "prefill" in phase else "mid_decode_stream"
    reason = "client_disconnected" if gone else "deadline_expired"
    expected = {
        "hop_decisions_total{prefill_to_decode,paid}": 1,
        f"timeout_work_prevented_total{{{gate},{reason},paid}}": 1,
    }
    if "prefill" in phase:  # nobody knows how many tokens it has computed, so none are wasted
        expected["kv_blocks_skipped_copy_total{aborted_pre_hop,paid}"] = 7
    else:
        expected["tenant_compute_tokens_total{tenant-a,paid,prefill}"] = 4000
    assert counters(registry) == expected


@pytest.mark.parametrize("hangs", ["prefill", "answer"])
@pytest.mark.parametrize("gone", [True, False])
async def test_aborts_are_logged(stack: Stack, caplog: pytest.LogCaptureFixture, hangs: str, gone: bool) -> None:
    """The ingress cannot see that a client has left in mid-stream."""
    caplog.set_level(logging.INFO, "control_plane")
    setattr(stack.vllm, hangs, Reply(HI, HANG) if hangs == "answer" else Reply(HANG))
    request = asyncio.create_task(stack.run(prompt(stack.clock, session_id="secret")))
    await settle()
    stack.client.gone = gone
    stack.clock.advance(60_000.0)
    await asyncio.wait([request])
    (record,) = caplog.records
    assert (record.message, record.levelname) == ("request_aborted", "INFO")
    fields = {name: getattr(record, name, None) for name in ("request_id", "gate", "reason", "status")}
    assert fields == {
        "request_id": "req-1",
        "gate": "pre_decode_hop" if hangs == "prefill" else "mid_decode_stream",
        "reason": "client_disconnected" if gone else "deadline_expired",
        "status": 499 if gone else None,
    }
    assert "secret" not in str(record.__dict__)
    assert request.exception() is None or hangs == "prefill"


@pytest.mark.parametrize(
    ("stream", "answer"),
    [(True, Reply(b"{", HANG, status=500)), (False, Reply(b"{", HANG))],
    ids=["error", "answer without streaming"],
)
async def test_body_that_never_ends(stack: Stack, registry: CollectorRegistry, stream: bool, answer: Reply) -> None:
    stack.vllm.answer = answer
    ctx = replace(prompt(stack.clock), stream=stream)
    request = asyncio.create_task(consume(await stack.start(ctx), []))
    await settle()
    stack.client.gone = True
    stack.clock.advance(250.0)
    await settle()
    assert request.done()
    with pytest.raises(ClientDisconnected):
        await request
    await stack.check_nothing_left(ctx)
    assert counters(registry)["timeout_work_prevented_total{mid_decode_stream,client_disconnected,paid}"] == 1


async def settle() -> None:
    """Let every task run until it waits for the clock or for ever."""
    for _ in range(100):
        await asyncio.sleep(0)


async def test_deadline_is_met_exactly(stack: Stack) -> None:
    """The watch does not sleep past the deadline. Here it is 100 ms away, and the interval is 250 ms."""
    stack.vllm.prefill = Reply(HANG)
    request = asyncio.create_task(consume(await stack.start(prompt(stack.clock)), []))
    await settle()
    for ms, done in ((59_900.0, False), (99.5, False), (0.5, True)):
        stack.clock.advance(ms)
        await settle()
        assert request.done() == done
    with pytest.raises(DeadlineExceeded):
        await request


MID_DECODE = {
    name: value
    for name, value in COMPLETED.items()
    if not name.startswith("requests_outcome") and not name.endswith("decode}")
}


@pytest.mark.parametrize("hangs", [True, False])
async def test_client_that_leaves_in_mid_stream(stack: Stack, registry: CollectorRegistry, hangs: bool) -> None:
    """Seen by the watch while the worker is silent, or by the check before the next event."""
    stack.vllm.answer = Reply(ROLE, HI, HANG) if hangs else Reply(ROLE, HI, THERE, STOP)
    answer, events = await stack.start(ctx := prompt(stack.clock)), []
    async for event in answer:
        events.append(event)
        if event == HI:
            stack.client.gone = True
            if hangs:
                asyncio.get_running_loop().call_later(0, stack.clock.advance, 250.0)
    assert events == [ROLE, HI]
    await stack.check_nothing_left(ctx)
    assert counters(registry) == MID_DECODE | {
        "tenant_compute_tokens_total{tenant-a,paid,decode}": 1,
        "timeout_work_prevented_total{mid_decode_stream,client_disconnected,paid}": 1,
    }


@pytest.mark.parametrize("gone", [True, False])
async def test_events_of_one_network_chunk_are_checked_one_by_one(stack: Stack, gone: bool) -> None:
    """The client reads slowly, so much can happen between two events that arrived together."""
    stack.vllm.answer = Reply(b"".join([*ANSWER, usage(3), DONE]))
    answer, events = await stack.start(ctx := prompt(stack.clock)), []
    async for event in answer:
        events.append(event)
        if event == HI:
            stack.client.gone = gone
            stack.clock.advance(0.0 if gone else 60_000.0)
    assert events[:2] == [ROLE, HI]
    if gone:
        assert events[2:] == []
    else:
        (error, done) = events[2:]
        assert b"deadline_expired" in error
        assert done == DONE
    await stack.check_nothing_left(ctx)


@pytest.mark.parametrize(("pause_ms", "expired"), [(59_599.0, False), (59_600.0, True)])
async def test_deadline_in_mid_stream(
    stack: Stack, registry: CollectorRegistry, pause_ms: float, expired: bool
) -> None:
    """The client is still there, so it learns why its answer ends. 400 ms have passed when the pause begins."""
    stack.vllm.answer = Reply(70.0, ROLE, HI, 30.0, THERE, pause_ms, STOP, usage(3), DONE)
    *events, last, done = await stack.run(prompt(stack.clock))
    assert done == DONE
    if not expired:
        assert [*events, last] == ANSWER
        return
    assert events == [ROLE, HI, THERE]
    error = json.loads(last.removeprefix(b"data: "))["error"]
    assert error == {
        "message": "the deadline of the request has passed",
        "type": "server_error",
        "code": "deadline_expired",
    }
    assert counters(registry) == MID_DECODE | {
        "tenant_compute_tokens_total{tenant-a,paid,decode}": 2,  # no usage arrived, so the events were counted
        "timeout_work_prevented_total{mid_decode_stream,deadline_expired,paid}": 1,
    }
    assert histogram(registry, "tpot_ms", **TPOT) == (1, 30.0)  # aborted streams have one too


@pytest.mark.parametrize("gone", [True, False])
@pytest.mark.parametrize("one_chunk", [True, False])
async def test_client_that_does_not_read(
    stack: Stack, registry: CollectorRegistry, gone: bool, one_chunk: bool
) -> None:
    """Nobody waits for the worker, so the watch ends the request itself. Later events count for nothing any more."""
    ctx = agent(stack)
    stack.vllm.answer = Reply(b"".join([ROLE, HI, THERE, STOP]), DONE) if one_chunk else Reply(ROLE, HI, HANG)
    answer = await stack.start(ctx, P0)
    assert [await anext(answer), await anext(answer)] == [ROLE, HI]
    stack.client.gone = gone
    stack.clock.advance(250.0 if gone else 60_000.0)
    await stack.check_nothing_left(ctx)

    reason = "client_disconnected" if gone else "deadline_expired"
    after = counters(registry)
    assert after["tenant_compute_tokens_total{tenant-a,paid,decode}"] == 1
    assert ends(registry) == {
        f"timeout_work_prevented_total{{mid_decode_stream,{reason},paid}}": 1,
        RELEASED % "hop_aborted": 1,
    }
    assert stack.index.pool == {*ctx.block_hashes[: 2 if gone else 6]}
    events = [event async for event in answer]
    if gone:
        assert events == []
    else:
        (error, done) = events
        assert b"deadline_expired" in error
        assert done == DONE
    assert counters(registry) == after


async def test_watch_does_not_cancel_its_own_cleanup(stack: Stack) -> None:
    closed = []

    class Slow(Reply):
        async def aclose(self) -> None:
            await super().aclose()
            closed.append(self)

    stack.vllm.answer = Slow(ROLE, HI, HANG)
    answer = await stack.start(ctx := prompt(stack.clock))
    assert await anext(answer) == ROLE
    stack.clock.advance(60_000.0)
    await stack.check_nothing_left(ctx)
    assert closed == [stack.vllm.answer]
    await answer.aclose()


@pytest.mark.parametrize("closed", [True, False])
async def test_client_that_does_not_read_the_end(stack: Stack, registry: CollectorRegistry, closed: bool) -> None:
    """It has been sent its whole answer, so the request is complete, and only `DONE` is left for it."""
    answer = await stack.start(ctx := prompt(stack.clock))
    assert [await anext(answer) for _ in ANSWER] == ANSWER
    stack.clock.advance(60_000.0)
    await stack.check_nothing_left(ctx)
    assert ends(registry) == {"requests_outcome_total{completed,hop,paid}": 1}
    if closed:
        await answer.aclose()
    else:
        assert [event async for event in answer] == [DONE]
    assert ends(registry) == {"requests_outcome_total{completed,hop,paid}": 1}


@pytest.mark.parametrize("gone", [True, False])
async def test_request_ends_once_whenever_the_watch_looks(cfg: CPConfig, gone: bool) -> None:
    """Also if the request itself looks at the same moment, or is between two waits."""
    for steps in range(1000):
        clock, index, registry = SteppedClock(), PoolIndex(), CollectorRegistry()
        metrics, pool = build_metrics(registry), FakeMooncake(index)
        evictor = AtomicKVEvictor(cfg, index=index, backend=pool, clock=clock, metrics=metrics)
        stack = Stack(cfg, clock, metrics, index, pool, evictor)
        stack.vllm.prefill, stack.vllm.answer = Reply(completion("length")), Reply(*ANSWER, DONE)
        ctx, events = prompt(clock), list[bytes]()
        request = asyncio.create_task(consume(await stack.start(ctx), events))
        for _ in range(steps):
            await asyncio.sleep(0)
        if request.done():
            break
        stack.client.gone = gone
        clock.advance(250.0 if gone else 60_000.0)
        await asyncio.wait([request])
        await stack.check_nothing_left(ctx)
        assert sum(ends(registry).values()) == 1
        if not events:
            assert isinstance(request.exception(), ClientDisconnected if gone else DeadlineExceeded)
        elif STOP in events:
            assert ends(registry) == {"requests_outcome_total{completed,hop,paid}": 1}
            assert events == [*ANSWER, DONE] or (gone and events == ANSWER)
        elif gone:
            assert events == ANSWER[: len(events)]
        else:
            *relayed, error, done = events
            assert relayed == ANSWER[: len(relayed)]
            assert b"deadline_expired" in error
            assert done == DONE
    assert steps > 10


async def test_colocated_requests_have_no_gate_before_decode(stack: Stack, registry: CollectorRegistry) -> None:
    stack.vllm.answer = Reply(HANG)
    request = asyncio.create_task(stack.run(prompt(stack.clock, 400)))
    await settle()
    stack.client.gone = True
    stack.clock.advance(250.0)
    with pytest.raises(ClientDisconnected):
        await request
    assert counters(registry) == {
        "hop_decisions_total{colocated_no_hop,paid}": 1,
        "timeout_work_prevented_total{mid_decode_stream,client_disconnected,paid}": 1,
    }


# --------------------------------------------------------------------------- how a request ends (table of SI-064)

RELEASED = "ghost_entries_prevented_total{abandoned_session_pin,%s}"
SESSION = ("tenant-a", "s1")


def agent(stack: Stack, **fields: Any) -> RequestContext:
    """A turn whose first two blocks are in the pool, pinned since the last turn. Prefill stores the other four."""
    ctx = prompt(stack.clock, session_id="s1", session_turn=2, **fields)
    stack.pool.store(*ctx.block_hashes[:2])
    stack.evictor.pins.put(pin_of(*ctx.block_hashes[:2]))
    stack.vllm.on_answer = lambda: stack.pool.store(*ctx.block_hashes)
    return ctx


@pytest.mark.parametrize("pclass", [P0, P1])
async def test_tool_calls_pin_the_prompt(stack: Stack, registry: CollectorRegistry, pclass: PriorityClass) -> None:
    ctx = agent(stack)
    stack.vllm.answer = Reply(ROLE, chunk("tool_calls"), usage(1), DONE)
    await stack.run(ctx, pclass)
    (pin,) = stack.evictor.pins.live(stack.clock.now_ms)
    assert (pin.session, pin.tier, pin.blocks) == (SESSION, Tier.PAID, ctx.block_hashes)
    assert pin.expires_mono_ms == stack.clock.now_ms + 60_000.0
    assert stack.pool.calls == [("pin", keys_of(*ctx.block_hashes))]
    assert counters(registry)["kv_blocks_protected_total{mooncake_inter_turn_pin,paid}"] == 6
    assert RELEASED % "session_completed" not in counters(registry)


async def test_only_the_restorable_prefix_is_pinned(stack: Stack) -> None:
    """The fourth block is not in the pool yet, and without it the later ones are of no use."""
    ctx = agent(stack)
    stack.vllm.on_answer = lambda: stack.pool.store(*ctx.block_hashes[:3], *ctx.block_hashes[4:])
    stack.vllm.answer = Reply(chunk("tool_calls"), DONE)
    await stack.run(ctx, P0)
    (pin,) = stack.evictor.pins.live(stack.clock.now_ms)
    assert pin.blocks == ctx.block_hashes[:3]


async def test_nothing_is_pinned_if_the_pool_has_nothing(stack: Stack, registry: CollectorRegistry) -> None:
    """The old pin covers the same first block, so it is of no use either."""
    ctx = prompt(stack.clock, session_id="s1")
    stack.evictor.pins.put(pin_of(*ctx.block_hashes[:2]))
    stack.vllm.answer = Reply(chunk("tool_calls"), DONE)
    await stack.run(ctx, P0)
    assert stack.evictor.pins.live(0.0) == []
    assert stack.pool.calls == []
    assert counters(registry)[RELEASED % "session_completed"] == 1


@pytest.mark.parametrize(
    ("pclass", "finish_reason"),
    [(P0, "stop"), (P0, "length"), (P2, "tool_calls"), (P3, "tool_calls"), (P4, "tool_calls"), (P5, "tool_calls")],
)
async def test_any_other_end_releases_the_pin(
    stack: Stack, registry: CollectorRegistry, pclass: PriorityClass, finish_reason: str
) -> None:
    ctx = agent(stack)
    stack.vllm.answer = Reply(ROLE, chunk(finish_reason), DONE)
    await stack.run(ctx, pclass)
    assert stack.evictor.pins.live(0.0) == []
    assert stack.pool.calls == [("unpin", keys_of(*ctx.block_hashes[:2]))]
    assert stack.index.pool == {*ctx.block_hashes}  # the next turn reuses all of it
    assert counters(registry)[RELEASED % "session_completed"] == 1


@pytest.mark.parametrize("end", ["stop", "tool_calls", "client_disconnected", "deadline_expired"])
async def test_newer_pin_of_the_session_stays(stack: Stack, registry: CollectorRegistry, end: str) -> None:
    """A request may only release the pin that it found. Another one of its session has called a tool meanwhile."""
    first = agent(stack)
    stack.vllm.answer = Reply(ROLE, HI, chunk("tool_calls" if end == "tool_calls" else "stop"), DONE)
    answer = await stack.start(first, P0)
    assert await anext(answer) == ROLE
    stack.vllm.answer = Reply(chunk("tool_calls"), DONE)
    second = prompt(stack.clock, 4600, request_id="req-2", session_id="s1", session_turn=2)
    stack.vllm.on_answer = lambda: stack.pool.store(*second.block_hashes)
    await consume(await stack.start(second, P0), [])
    pins = stack.evictor.pins.live(stack.clock.now_ms)
    assert [pin.blocks for pin in pins] == [second.block_hashes]
    assert ("unpin", keys_of(*first.block_hashes[:2])) not in stack.pool.calls  # the new pin covers them

    stack.client.gone = end == "client_disconnected"
    stack.clock.advance(60_000.0 if end == "deadline_expired" else 0.0)
    if end == "tool_calls":  # but the pool has lost the first block, so there is nothing to pin
        stack.index.purge(POOL_NODE, first.block_hashes[:1])
    await consume(answer, [])
    aborted = end in ("client_disconnected", "deadline_expired")
    assert counters(registry).get(f"timeout_work_prevented_total{{mid_decode_stream,{end},paid}}", 0) == aborted
    assert stack.evictor.pins.live(0.0) == pins
    assert not any(name.startswith("ghost_entries_prevented_total{abandoned") for name in counters(registry))
    assert not any(call == "unpin" for call, _ in stack.pool.calls)


@pytest.mark.parametrize("finish_reason", ["stop", "tool_calls"])
async def test_expired_pin_ends_with_the_next_turn(stack: Stack, finish_reason: str) -> None:
    """The sweeper has not come by yet. Afterwards it must not free the blocks that the request has left."""
    ctx = agent(stack)
    stack.evictor.pins.put(pin_of(*ctx.block_hashes[:2], expires_mono_ms=stack.clock.now_ms - 1.0))
    stack.vllm.answer = Reply(chunk(finish_reason), DONE)
    await stack.run(ctx, P0)
    assert stack.evictor.pins.claim_expired(stack.clock.now_ms) == []
    assert len(stack.evictor.pins.live(stack.clock.now_ms)) == (finish_reason == "tool_calls")


async def test_request_without_a_session_has_no_pin(stack: Stack) -> None:
    ctx = prompt(stack.clock)
    stack.pool.store(*ctx.block_hashes)
    stack.vllm.answer = Reply(chunk("tool_calls"), DONE)
    await stack.run(ctx, P0)
    assert stack.pool.calls == []


@pytest.mark.parametrize("gone", [True, False])
async def test_abort_before_decode_frees_what_was_added(stack: Stack, registry: CollectorRegistry, gone: bool) -> None:
    ctx = agent(stack)
    stack.vllm.prefill = Reply(HANG)
    request = asyncio.create_task(stack.run(ctx, P0))
    await settle()
    stack.pool.store(*ctx.block_hashes[:3])  # the others are on their way
    stack.client.gone = gone
    stack.clock.advance(60_000.0)
    with pytest.raises(ClientDisconnected if gone else DeadlineExceeded):
        await request
    await check_freed(stack, ctx, registry)


async def check_freed(stack: Stack, ctx: RequestContext, registry: CollectorRegistry) -> None:
    """The pin is released, and only the blocks that were there before remain, also after late ones have arrived."""
    assert stack.evictor.pins.live(0.0) == []
    stack.pool.store(*ctx.block_hashes[2:])
    await stack.evictor.sweep()
    assert stack.index.pool == {*ctx.block_hashes[:2]}
    assert stack.pool.stored == {*keys_of(*ctx.block_hashes[:2])}
    assert counters(registry)[RELEASED % "hop_aborted"] == 1


async def test_client_gone_during_decode_frees_what_was_added(stack: Stack, registry: CollectorRegistry) -> None:
    ctx = agent(stack)
    answer = await stack.start(ctx, P0)
    assert await anext(answer) == ROLE
    stack.client.gone = True
    assert [event async for event in answer] == []
    assert stack.index.pool == {*ctx.block_hashes[:2]}
    assert counters(registry)["kv_evictions_total{mooncake_pool,hop_aborted,paid}"] == 4
    assert counters(registry)["ghost_entries_prevented_total{orphaned_kv_block,hop_aborted}"] == 4
    await check_freed(stack, ctx, registry)


async def test_deadline_during_decode_keeps_the_blocks(stack: Stack, registry: CollectorRegistry) -> None:
    ctx = agent(stack)
    stack.vllm.answer = Reply(HI, 60_000.0, STOP)
    await stack.run(ctx, P0)
    assert stack.evictor.pins.live(0.0) == []
    await stack.evictor.sweep()
    assert stack.index.pool == {*ctx.block_hashes}
    assert counters(registry)[RELEASED % "hop_aborted"] == 1


async def test_worker_failure_keeps_pin_and_blocks(stack: Stack) -> None:
    ctx = agent(stack)
    stack.vllm.answer = Reply(HI, httpx.ReadError("reset"))
    await stack.run(ctx, P0)
    await stack.evictor.sweep()
    assert stack.evictor.pins.get(SESSION) is not None
    assert stack.index.pool == {*ctx.block_hashes}
    assert stack.pool.calls == []


@pytest.mark.parametrize(
    ("leg", "reply", "error"),
    [
        ("prefill", Reply(httpx.ReadError("reset")), WorkerError),
        ("answer", Reply(httpx.ReadError("reset")), WorkerError),
        ("answer", Reply(60_000.0, STOP), DeadlineExceeded),
    ],
    ids=["prefill fails", "decode fails", "deadline during decode"],
)
async def test_blocks_stay_for_a_retry_before_the_first_event_too(
    stack: Stack, leg: str, reply: Reply, error: type[Exception]
) -> None:
    ctx = agent(stack)
    setattr(stack.vllm, leg, reply)
    with pytest.raises(error):
        await stack.run(ctx, P0)
    stack.pool.store(*ctx.block_hashes)
    await stack.evictor.sweep()
    assert stack.index.pool == {*ctx.block_hashes}
    pinned = stack.evictor.pins.get(SESSION) is not None
    assert pinned == (error is WorkerError)


async def test_blocks_of_a_running_request_survive_the_abort_of_another(stack: Stack) -> None:
    """Both have the same prompt, and the pool had none of it."""
    answers = []
    for request_id in ("req-1", "req-2"):
        ctx = prompt(stack.clock, request_id=request_id)
        answers.append(await stack.start(ctx))
        assert await anext(answers[-1]) == ROLE
    stack.pool.store(*ctx.block_hashes)
    await answers[0].aclose()
    assert stack.index.pool == {*ctx.block_hashes}
    await answers[1].aclose()
    assert stack.index.pool == set()


@pytest.mark.parametrize("second_left", ["by an abort", "by its end"])
async def test_abort_spares_what_a_later_request_has_found_in_the_pool(stack: Stack, second_left: str) -> None:
    """The first request added the blocks, and the second one counts on them. Nobody does after a second abort."""
    first = await stack.start(ctx := prompt(stack.clock))
    assert await anext(first) == ROLE
    stack.pool.store(*ctx.block_hashes)
    second = await stack.start(replace(ctx, request_id="req-2"))
    assert await anext(second) == ROLE
    await first.aclose()
    assert stack.index.pool == {*ctx.block_hashes}
    if second_left == "by an abort":
        await second.aclose()
        assert stack.index.pool == set()
    else:
        assert [event async for event in second][-1] == DONE
        await stack.evictor.sweep()
        assert stack.index.pool == {*ctx.block_hashes}


@pytest.mark.parametrize(
    ("leg", "reply"),
    [
        ("answer", Reply(HI, STOP, DONE)),
        ("answer", Reply(HI, chunk("tool_calls"), DONE)),
        ("answer", Reply(HI, 60_000.0, STOP)),
        ("answer", Reply(HI, DONE)),
        ("prefill", Reply(httpx.ReadError("reset"))),
    ],
    ids=["stop", "tool_calls", "deadline", "worker failure", "worker failure during the prefill"],
)
async def test_abort_spares_what_another_request_has_left(stack: Stack, leg: str, reply: Reply) -> None:
    """Both began with the same new prompt. What one leaves for a next turn or a retry is not up to the other."""
    aborted = await stack.start(ctx := prompt(stack.clock))
    assert await anext(aborted) == ROLE
    setattr(stack.vllm, leg, reply)
    with contextlib.suppress(WorkerError):
        await consume(await stack.start(prompt(stack.clock, request_id="req-2")), [])
    stack.pool.store(*ctx.block_hashes)
    await aborted.aclose()
    await stack.evictor.sweep()
    assert stack.index.pool == {*ctx.block_hashes}


@pytest.mark.parametrize(("expires_in_ms", "hits"), [(0.0, 0), (1.0, 2)])
async def test_pinned_hits(stack: Stack, registry: CollectorRegistry, expires_in_ms: float, hits: int) -> None:
    """p0 has the first block itself and loads three from the pool. The live pin covers the blocks 1 to 3."""
    stack.forecast |= {"n_hit_hbm": 576, "n_hit_pool": 1728, "n_compute": 1696}
    ctx = agent(stack)
    stack.evictor.pins.put(pin_of(*ctx.block_hashes[:3], expires_mono_ms=stack.clock.now_ms + expires_in_ms))
    await stack.run(ctx, P0)
    assert counters(registry).get("mooncake_pinned_hits_total{paid}", 0) == hits


# --------------------------------------------------------------------------- workers that fail

ERROR: JsonValue = {"error": {"message": "secret prompt", "type": "BadRequestError", "code": 400}}
LOAD_FAILED: JsonValue = {"error": {"message": "secret prompt", "type": "InternalServerError", "code": 500}}


@pytest.mark.parametrize(
    ("leg", "reply", "status", "body"),
    [
        ("prefill", Reply(before=[httpx.ConnectError("refused")]), None, None),
        ("prefill", Reply(httpx.ReadError("reset")), None, None),
        ("prefill", Reply(json.dumps(ERROR).encode(), status=400), 400, json.dumps(ERROR).encode()),
        ("prefill", Reply(b"busy", status=503), 503, b"busy"),
        ("prefill", Reply(completion("stop")), None, None),  # vLLM has dropped the KV
        ("prefill", Reply(b'{"choices": []}'), None, None),
        ("prefill", Reply(b"<html>"), None, None),
        ("answer", Reply(before=[httpx.ConnectError("refused")]), None, None),
        ("answer", Reply(json.dumps(ERROR).encode(), status=422), 422, json.dumps(ERROR).encode()),
        ("answer", Reply(b"", status=500), 500, b""),
        ("answer", Reply(ROLE, sse(LOAD_FAILED), DONE), 500, json.dumps(LOAD_FAILED).encode()),
        ("answer", Reply(sse(LOAD_FAILED), DONE), 500, json.dumps(LOAD_FAILED).encode()),
        ("answer", Reply(ROLE, httpx.ReadError("reset")), None, None),
        ("answer", Reply(ROLE), None, None),
        ("answer", Reply(ROLE, DONE), None, None),
        ("answer", Reply(ROLE, b"data: {\n\n"), None, None),
        ("answer", Reply(ROLE, chunk("abort"), DONE), None, None),
        ("answer", Reply(b": ping\n\n", httpx.ReadError("reset")), None, None),
        ("answer", Reply(), None, None),
        ("answer", Reply(b"data: <html>\n\n"), None, None),
        ("answer", Reply(chunk("abort")), None, None),
    ],
)
async def test_failure_before_the_answer(
    stack: Stack,
    registry: CollectorRegistry,
    caplog: pytest.LogCaptureFixture,
    leg: str,
    reply: Reply,
    status: int | None,
    body: bytes | None,
) -> None:
    setattr(stack.vllm, leg, reply)
    with pytest.raises(WorkerError) as caught:
        await stack.run(prompt(stack.clock))
    node_id = "p0" if leg == "prefill" else "d0"
    assert (caught.value.node_id, caught.value.status, caught.value.body) == (node_id, status, body)
    (record,) = caplog.records
    assert (record.message, record.__dict__["node_id"], record.__dict__["status"]) == ("worker_failed", node_id, status)
    assert "secret" not in str(record.__dict__) + str(caught.value)
    role = "prefill" if leg == "prefill" else "decode"
    failures = {} if status == 400 else {f"worker_failures_total{{{role},paid}}": 1}  # a 400 is the client's fault
    assert ends(registry) == failures


def test_worker_failures_start_at_zero(stack: Stack, registry: CollectorRegistry) -> None:
    """In PromQL, a sum with a missing series is empty, and `PaidAgentSLOBreach` could not fire."""
    for role in ("prefill", "decode"):
        for tier in ("paid", "free"):
            labels = {"node_role": role, "tier": tier}
            assert registry.get_sample_value("llm_cp_worker_failures_total", labels) == 0


@pytest.mark.parametrize("status", [400, 500])
async def test_failure_of_a_colocated_free_request(stack: Stack, registry: CollectorRegistry, status: int) -> None:
    """The prefill worker also decodes it, so the failure belongs to that worker's role."""
    stack.vllm.answer = Reply(json.dumps(ERROR).encode(), status=status)
    with pytest.raises(WorkerError):
        await stack.run(prompt(stack.clock, 400, tier=Tier.FREE))
    assert ends(registry) == ({} if status == 400 else {"worker_failures_total{prefill,free}": 1})


async def test_failed_transfer_is_not_counted(stack: Stack, registry: CollectorRegistry) -> None:
    stack.vllm.answer = Reply(70.0, ROLE, sse(LOAD_FAILED), DONE)
    with pytest.raises(WorkerError):
        await stack.run(prompt(stack.clock))
    assert counters(registry) == {
        "hop_decisions_total{prefill_to_decode,paid}": 1,
        "tenant_compute_tokens_total{tenant-a,paid,prefill}": 4000,
        "worker_failures_total{decode,paid}": 1,
    }
    assert histogram(registry, "kv_transfer_latency_ms", **LINK) == (None, None)


@pytest.mark.parametrize("events", [[], [ROLE], [DONE], [ROLE, DONE]])
async def test_stream_without_an_answer(stack: Stack, events: list[bytes]) -> None:
    stack.vllm.answer = Reply(*events)
    with pytest.raises(WorkerError, match="d0: the answer ended without a finish_reason"):
        await stack.run(prompt(stack.clock))


async def test_unknown_engine_id(stack: Stack, registry: CollectorRegistry) -> None:
    """The prefill worker restarts after its answer, and its KV is gone."""
    stack.workers.restarting = True
    with pytest.raises(WorkerError, match="p0: the engine id is unknown"):
        await stack.run(prompt(stack.clock))
    assert len(stack.vllm.calls) == 1
    assert ends(registry) == {"worker_failures_total{prefill,paid}": 1}


async def test_failure_without_streaming(stack: Stack) -> None:
    stack.vllm.answer = Reply(completion("abort"))
    with pytest.raises(WorkerError):
        await stack.run(replace(prompt(stack.clock), stream=False))


async def test_answer_without_streaming_needs_a_finish_reason(stack: Stack, registry: CollectorRegistry) -> None:
    stack.vllm.answer = Reply(b'{"choices": []}')
    with pytest.raises(WorkerError):
        await stack.run(replace(prompt(stack.clock), stream=False))
    assert ends(registry) == {"worker_failures_total{decode,paid}": 1}


WORKER_FAILED = sse({"error": {"message": "the worker failed", "type": "server_error", "code": "worker_failed"}})


@pytest.mark.parametrize(
    ("steps", "last"),
    [
        ((httpx.ReadError("reset"),), WORKER_FAILED),
        ((), WORKER_FAILED),  # no finish_reason
        ((DONE,), WORKER_FAILED),
        ((b"data: {", DONE), WORKER_FAILED),
        ((HI[:20],), WORKER_FAILED),
        ((chunk("abort"), DONE), WORKER_FAILED),
        ((sse(LOAD_FAILED), DONE), sse(LOAD_FAILED)),  # vLLM's own error goes to the client as it is
    ],
)
async def test_failure_in_mid_stream(
    stack: Stack,
    registry: CollectorRegistry,
    caplog: pytest.LogCaptureFixture,
    steps: tuple[Step, ...],
    last: bytes,
) -> None:
    stack.vllm.answer = Reply(ROLE, HI, *steps)
    events = await stack.run(prompt(stack.clock))
    assert events[:2] == [ROLE, HI]
    assert [json.loads(events[2].removeprefix(b"data: ")), *events[3:]] == [
        json.loads(last.removeprefix(b"data: ")),
        DONE,
    ]
    assert counters(registry) == MID_DECODE | {
        "tenant_compute_tokens_total{tenant-a,paid,decode}": 1,
        "worker_failures_total{decode,paid}": 1,
    }
    (record,) = caplog.records
    assert "secret" not in str(record.__dict__)


async def test_programming_errors_are_not_worker_failures(
    stack: Stack, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    def fail() -> None:
        raise ZeroDivisionError

    stack.vllm.on_answer = fail
    with pytest.raises(ZeroDivisionError):
        await stack.run(prompt(stack.clock))
    assert caplog.records == []
    assert ends(registry) == {}


async def consume(answer: AsyncGenerator[bytes, None], events: list[bytes]) -> None:
    async with contextlib.aclosing(answer):
        async for event in answer:
            events.append(event)


# --------------------------------------------------------------------------- cancellation (Starlette, both ways)


def ends(registry: CollectorRegistry) -> dict[str, float]:
    """How often a request ended, by kind."""
    kinds = (
        "timeout_work_prevented",
        "requests_outcome",
        "worker_failures",
        "ghost_entries_prevented_total{abandoned",
    )
    return {name: value for name, value in counters(registry).items() if name.startswith(kinds)}


@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("finish_reason", ["stop", "tool_calls"])
async def test_cancelled_at_every_await(cfg: CPConfig, repeated: bool, finish_reason: str) -> None:
    """ASGI before 2.4: anyio cancels the response, and again at every further await if `repeated`."""
    gates = set()
    for steps in range(1000):
        clock, index, registry = SteppedClock(), PoolIndex(), CollectorRegistry()
        metrics, pool = build_metrics(registry), FakeMooncake(index)
        evictor = AtomicKVEvictor(cfg, index=index, backend=pool, clock=clock, metrics=metrics)
        stack = Stack(cfg, clock, metrics, index, pool, evictor)
        stack.vllm.answer = Reply(70.0, ROLE, HI, chunk(finish_reason), usage(1), DONE)
        ctx, events = agent(stack), list[bytes]()
        request = asyncio.create_task(consume(await stack.start(ctx, P0), events))
        for _ in range(steps):
            await asyncio.sleep(0)
        if request.done():
            break
        request.cancel()
        while not request.done():
            await asyncio.sleep(0)
            if repeated:
                request.cancel()
        assert request.cancelled()
        await stack.check_nothing_left(ctx)
        if steps == 0:
            continue  # the request had not begun

        pins = evictor.pins.live(clock.now_ms)
        if chunk(finish_reason) in events:
            assert ends(registry).pop("requests_outcome_total{completed,hop,paid}") == 1
            assert [pin.blocks for pin in pins] == ([ctx.block_hashes] if finish_reason == "tool_calls" else [])
            assert index.pool == {*ctx.block_hashes}
        else:
            counted = ends(registry)
            assert counted.pop(RELEASED % "hop_aborted") == 1
            ((gate, times),) = counted.items()
            assert times == 1
            gates.add(gate)
            await check_freed(stack, ctx, registry)
    assert gates == {
        "timeout_work_prevented_total{pre_decode_hop,client_disconnected,paid}",
        "timeout_work_prevented_total{mid_decode_stream,client_disconnected,paid}",
    }
    assert events == [ROLE, HI, chunk(finish_reason), DONE]


async def test_cancelled_together_with_the_watch(
    cfg: CPConfig, clock: SteppedClock, index: PoolIndex, pool: FakeMooncake
) -> None:
    """A cancellation from outside is never mistaken for the watch's own, even if both come at once."""
    for steps in range(1000):
        metrics = build_metrics(CollectorRegistry())
        evictor = AtomicKVEvictor(cfg, index=index, backend=pool, clock=clock, metrics=metrics)
        stack = Stack(cfg, clock, metrics, index, pool, evictor)
        stack.vllm.answer = Reply(HANG)
        request = asyncio.create_task(consume(await stack.start(prompt(clock)), []))
        await settle()
        stack.client.gone = True
        clock.advance(250.0)
        for _ in range(steps):
            await asyncio.sleep(0)
        if request.done():
            break
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert steps > 3
    with pytest.raises(ClientDisconnected):
        await request


@pytest.mark.parametrize("received", [1, 2, 3, 4, 5])
async def test_closed_at_every_event(stack: Stack, registry: CollectorRegistry, received: int) -> None:
    """ASGI from 2.4 on: Starlette stops reading, and the ingress closes the generator."""
    ctx = agent(stack)
    answer = await stack.start(ctx, P0)
    for _ in range(received):
        await anext(answer)
    await answer.aclose()
    await stack.check_nothing_left(ctx)
    if received < 4:
        assert ends(registry) == {
            "timeout_work_prevented_total{mid_decode_stream,client_disconnected,paid}": 1,
            RELEASED % "hop_aborted": 1,
        }
        await check_freed(stack, ctx, registry)
    else:  # it had its finish_reason
        assert ends(registry) == {
            "requests_outcome_total{completed,hop,paid}": 1,
            RELEASED % "session_completed": 1,
        }


class Unclosable(Reply):
    """Closing its connection fails, in a way that httpx does not translate."""

    async def aclose(self) -> None:
        await super().aclose()
        raise OSError("close failed")


@pytest.mark.parametrize("how", ["cancelled", "504", "error event", "worker failure"])
async def test_failing_close_changes_nothing(
    stack: Stack, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture, how: str
) -> None:
    """Least of all the cancellation: a caller whose cancellation is lost goes on for ever."""
    ctx, events = agent(stack), list[bytes]()
    stack.vllm.answer = Unclosable(
        *[HI] * (how != "504"), *[httpx.ReadError("reset")] * (how == "worker failure"), HANG
    )
    request = asyncio.create_task(consume(await stack.start(ctx, P0), events))
    await settle()
    if how == "cancelled":
        request.cancel()
    stack.clock.advance(60_000.0)
    await asyncio.wait([request])
    assert request.cancelled() == (how == "cancelled")
    if how == "504":
        assert isinstance(request.exception(), DeadlineExceeded)
    elif how != "cancelled":
        assert request.exception() is None
        assert events[2:] == [DONE]
    await stack.check_nothing_left(ctx)
    assert stack.index.pool == {*ctx.block_hashes[: 2 if how == "cancelled" else 6]}
    assert len(stack.evictor.pins.live(0.0)) == (how == "worker failure")
    assert "close_failed" in [record.message for record in caplog.records]


async def test_every_cleanup_step_runs() -> None:
    """And the caller gets the cancellation, whatever else has gone wrong before or after it."""
    ran = []

    async def step(number: int, raises: type[BaseException] | None = None) -> None:
        ran.append(number)
        if raises is not None:
            raise raises

    with pytest.raises(asyncio.CancelledError):
        await _each(step(1, ValueError), step(2, asyncio.CancelledError), step(3, KeyError), step(4))
    with pytest.raises(ValueError):
        await _each(step(5, ValueError), step(6, KeyError))
    assert ran == [1, 2, 3, 4, 5, 6]


async def test_closed_before_it_began(stack: Stack, registry: CollectorRegistry) -> None:
    answer = await stack.start(prompt(stack.clock))
    await answer.aclose()
    assert counters(registry) == {}


async def test_every_event_may_be_read_by_another_task(stack: Stack) -> None:
    """Also the one that the watch has to interrupt."""
    stack.vllm.answer = Reply(ROLE, HI, HANG)
    answer = await stack.start(prompt(stack.clock))

    async def read() -> bytes:
        return await anext(answer)

    assert [await asyncio.create_task(read()) for _ in range(2)] == [ROLE, HI]
    waiting = asyncio.create_task(read())
    await settle()
    stack.clock.advance(60_000.0)
    assert b"deadline_expired" in await waiting
    assert await asyncio.create_task(read()) == DONE


@pytest.mark.parametrize("call", ["unpin", "remove"])
async def test_unresponsive_pool_does_not_keep_the_connection(stack: Stack, call: str) -> None:
    """Closing comes first after an abort: it is what stops the worker."""
    stack.pool.hanging.add(call)
    answer = await stack.start(agent(stack), P0)
    assert await anext(answer) == ROLE
    closing = asyncio.create_task(answer.aclose())
    await settle()
    assert stack.vllm.answer.closed
    assert not closing.done()
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert ("remove", keys_of(*prompt(stack.clock).block_hashes[2:])) in stack.pool.calls
