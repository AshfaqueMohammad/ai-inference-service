"""Compute buckets, refunds and KV reservations in memory and in Redis, and without Redis (SI-022, SI-042, SI-051)."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import re
import traceback
from unittest.mock import patch

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from control_plane.config import RedisConfig
from control_plane.models import BucketResult, ReleaseResult, ReservationResult, StateStore
from control_plane.state_store import BucketState, InMemoryStateStore, RedisStateStore, refill_and_charge
from control_plane.tests.conftest import FakeClock

# --------------------------------------------------------------------------- arithmetic


def test_unknown_bucket_starts_full() -> None:
    state, result = refill_and_charge(None, cost_units=300, capacity_units=1000, refill_units_per_s=100, now_ms=5.0)
    assert result == BucketResult(allowed=True, tokens_left=700.0, retry_after_ms=0.0)
    assert state == BucketState(tokens=700.0, updated_ms=5.0)


def test_refill_stops_at_capacity() -> None:
    state, _ = refill_and_charge(
        BucketState(tokens=0.0, updated_ms=0.0),
        cost_units=0,
        capacity_units=1000,
        refill_units_per_s=100,
        now_ms=10_001.0,
    )
    assert state.tokens == 1000.0


@pytest.mark.parametrize(
    ("refill", "retry_after_ms"),
    [
        (100.0, 5000.0),  # (600 - 100) units at 100 units/s
        (300.0, 1667.0),  # 1,666.67 ms, rounded up
        (0.0, math.inf),
    ],
)
def test_refusal_keeps_tokens_and_states_the_wait(refill: float, retry_after_ms: float) -> None:
    state, result = refill_and_charge(
        BucketState(tokens=100.0, updated_ms=0.0),
        cost_units=600,
        capacity_units=1000,
        refill_units_per_s=refill,
        now_ms=0.0,
    )
    assert result == BucketResult(allowed=False, tokens_left=100.0, retry_after_ms=retry_after_ms)
    assert state.tokens == 100.0


def test_cost_above_capacity_never_passes() -> None:
    full = BucketState(tokens=1000.0, updated_ms=0.0)
    for cost, allowed, left, wait_ms in ((1000, True, 0.0, 0.0), (1001, False, 1000.0, math.inf)):
        _, result = refill_and_charge(full, cost_units=cost, capacity_units=1000, refill_units_per_s=100, now_ms=0.0)
        assert result == BucketResult(allowed=allowed, tokens_left=left, retry_after_ms=wait_ms)


# The domain GuardConfig and cost_units allow: limits are 0 or at least 1, and a cost is a whole number of units.
limits = st.just(0.0) | st.floats(min_value=1.0, max_value=1e7)
steps = st.lists(st.tuples(st.floats(min_value=0.0, max_value=1e6), st.integers(0, 10_000_000)), max_size=20)


@settings(derandomize=True)
@given(capacity=limits, refill=limits, steps=steps)
def test_bucket_invariants(capacity: float, refill: float, steps: list[tuple[float, int]]) -> None:
    state: BucketState | None = None
    now_ms = 0.0
    for wait_ms, cost in steps:
        now_ms += wait_ms
        # A zero cost refills without charging, which shows what the bucket holds just before the charge.
        before, _ = refill_and_charge(
            state, cost_units=0.0, capacity_units=capacity, refill_units_per_s=refill, now_ms=now_ms
        )
        state, result = refill_and_charge(
            state, cost_units=cost, capacity_units=capacity, refill_units_per_s=refill, now_ms=now_ms
        )
        assert 0.0 <= state.tokens <= capacity
        assert result.tokens_left == state.tokens
        assert result.allowed == (cost <= before.tokens)
        if not result.allowed:
            assert state.tokens == before.tokens
            assert result.retry_after_ms > 0


# --------------------------------------------------------------------------- in-memory store


async def test_concurrent_charges_never_overspend() -> None:
    store = InMemoryStateStore()
    results = await asyncio.gather(*(store.try_consume("t", 300, 1000, 0.0, 0.0) for _ in range(5)))
    assert [r.allowed for r in results] == [True, True, True, False, False]


async def test_late_caller_does_not_refill_twice() -> None:
    store = InMemoryStateStore()
    await store.try_consume("t", 1000, 1000, 100.0, 0.0)  # empty at t = 0
    await store.try_consume("t", 1000, 1000, 100.0, 5000.0)  # 500 units at t = 5 s
    await store.try_consume("t", 1000, 1000, 100.0, 1000.0)  # clock read before the previous call
    assert (await store.try_consume("t", 1000, 1000, 100.0, 5000.0)).tokens_left == 500.0


# --------------------------------------------------------------------------- Redis store


NO_PAUSE = RedisConfig(retry_interval_ms=0.0)  # asks Redis on every call; the pause after a failure has its own tests


@pytest.fixture
def store(redis: FakeAsyncRedis) -> RedisStateStore:
    return RedisStateStore(redis, NO_PAUSE)


class ExactBucket:
    """SI-022 in whole thousandths of a unit, so nothing is rounded. Written apart from `refill_and_charge`."""

    def __init__(self, now_ms: int) -> None:
        self.milli: int | None = None
        self.now_ms = now_ms

    def charge(self, cost: int, capacity: int, refill: int, now_ms: int) -> tuple[bool, float, float]:
        # 1 unit/s is 1 thousandth of a unit per ms.
        held = capacity * 1000 if self.milli is None else self.milli + (now_ms - self.now_ms) * refill
        held = min(held, capacity * 1000)
        missing = cost * 1000 - held
        self.now_ms = now_ms
        self.milli = held - cost * 1000 if missing <= 0 else held
        if missing <= 0:
            return True, self.milli / 1000, 0.0
        return False, self.milli / 1000, -(-missing // refill) if refill else math.inf


@pytest.mark.parametrize("refill", [10_000, 1_000, 0])  # Paid, Free and never
async def test_both_stores_match_exact_arithmetic(store: RedisStateStore, clock: FakeClock, refill: int) -> None:
    """Random charges, with costs at and around the balance, zero costs, and a capacity that shrinks between calls."""
    rnd = random.Random(refill)
    memory = InMemoryStateStore()

    async def check(tenant: str, exact: ExactBucket, cost: int, capacity: int) -> tuple[bool, float, float]:
        now_ms = clock.monotonic_ms()
        expected = exact.charge(cost, capacity, refill, int(now_ms))
        for backend in (memory, store):
            result = await backend.try_consume(tenant, cost, capacity, refill, now_ms)
            assert (result.allowed, result.retry_after_ms) == (expected[0], expected[2])
            assert result.tokens_left == pytest.approx(expected[1], abs=1e-6)
        return expected

    refusals = 0
    for sequence in range(25):
        tenant, exact, capacity = f"t{sequence}", ExactBucket(int(clock.now_ms)), 600_000
        for _ in range(10):
            clock.advance(rnd.choice([0, 1, rnd.randrange(300_000)]))
            if rnd.random() < 0.2:
                capacity = capacity * 7 // 10
            _, balance, _ = await check(tenant, exact, 0, capacity)
            cost = min(rnd.choice([int(balance), int(balance) + 1, rnd.randrange(capacity + 1)]), capacity)
            allowed, _, wait_ms = await check(tenant, exact, cost, capacity)
            if not allowed and refill:
                refusals += 1
                clock.advance(wait_ms - 1)
                assert not (await check(tenant, exact, cost, capacity))[0]  # one millisecond early
                clock.advance(1)
                assert (await check(tenant, exact, cost, capacity))[0]
    assert refusals > 20 or not refill


@pytest.mark.parametrize("refill", [100.0, 30.0, 0.0])
async def test_lua_agrees_with_the_in_memory_store(store: RedisStateStore, clock: FakeClock, refill: float) -> None:
    memory = InMemoryStateStore()
    steps = [
        (0, 400),
        (0, 600),
        (0, 1),
        (4, 1),
        (2996, 300),
        (0, 300),
        (2500, 20),
        (60_000, 1000),
        (0, 1000),
        (9999, 1000),
    ]
    for wait_ms, cost in steps:
        clock.advance(wait_ms)
        expected = await memory.try_consume("t", cost, 1000.0, refill, clock.monotonic_ms())
        actual = await store.try_consume("t", cost, 1000.0, refill, clock.monotonic_ms())
        assert actual.allowed is expected.allowed
        assert actual.tokens_left == pytest.approx(expected.tokens_left, abs=1e-9)  # Lua's tostring keeps 14 digits
        assert actual.retry_after_ms == expected.retry_after_ms


async def test_stores_agree_that_a_cost_above_capacity_never_passes(store: RedisStateStore, clock: FakeClock) -> None:
    for backend in (InMemoryStateStore(), store):
        refused = await backend.try_consume("t", 1001, 1000, 100.0, clock.monotonic_ms())
        assert refused == BucketResult(allowed=False, tokens_left=1000.0, retry_after_ms=math.inf)
        assert (await backend.try_consume("t", 1000, 1000, 100.0, clock.monotonic_ms())).allowed


async def test_redis_keeps_tenants_apart(store: RedisStateStore, redis: FakeAsyncRedis, clock: FakeClock) -> None:
    assert (await store.try_consume("a", 1000, 1000, 0.0, 0.0)).allowed
    assert not (await store.try_consume("a", 1, 1000, 0.0, 0.0)).allowed
    assert (await store.try_consume("b", 1000, 1000, 0.0, 0.0)).allowed
    assert sorted(await redis.keys()) == [b"cp:{a}:bucket", b"cp:{b}:bucket"]


async def test_concurrent_redis_charges_never_overspend(store: RedisStateStore) -> None:
    results = await asyncio.gather(*(store.try_consume("t", 300, 1000, 0.0, 0.0) for _ in range(5)))
    assert sum(r.allowed for r in results) == 3  # 3 * 300 <= 1,000 < 4 * 300


async def test_flushed_script_is_reloaded_and_charges_once(
    store: RedisStateStore, redis: FakeAsyncRedis, caplog: pytest.LogCaptureFixture
) -> None:
    """A Redis restart or SCRIPT FLUSH answers NOSCRIPT; that is neither an outage nor a second charge."""
    await store.try_consume("t", 400, 1000, 0.0, 0.0)
    await redis.script_flush()
    assert (await store.try_consume("t", 400, 1000, 0.0, 0.0)).tokens_left == 200.0  # 1,000 - 2 * 400
    assert not [r for r in caplog.records if r.name == "control_plane.state_store"]


@pytest.mark.parametrize(
    ("capacity", "refill", "ttl_sec"),
    [
        (600_000.0, 1000.0, 3600),  # refills in 600 s, below redis.bucket_ttl_sec
        (600_000.0, 100.0, 6000),  # an earlier expiry would hand out a full bucket too soon
        (600_000.0, 0.0, -1),  # never expires, because it never refills
    ],
)
async def test_bucket_outlives_its_refill(
    store: RedisStateStore, redis: FakeAsyncRedis, capacity: float, refill: float, ttl_sec: int
) -> None:
    await store.try_consume("t", 1, capacity, refill, 0.0)
    assert await redis.ttl("cp:{t}:bucket") == ttl_sec


# --------------------------------------------------------------------------- Redis fallback


async def test_outage_limits_each_replica_to_its_share(
    redis: FakeAsyncRedis, server: FakeServer, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    store = RedisStateStore(redis, RedisConfig(control_plane_replicas=2, retry_interval_ms=0.0))
    assert (await store.try_consume("t", 1000, 1000, 100.0, clock.monotonic_ms())).allowed

    server.connected = False
    # Capacity 1000 / 2 = 500, refill 100 / 2 = 50 units/s
    assert (await store.try_consume("t", 500, 1000, 100.0, clock.monotonic_ms())).tokens_left == 0.0
    refused = await store.try_consume("t", 100, 1000, 100.0, clock.monotonic_ms())
    assert refused == BucketResult(allowed=False, tokens_left=0.0, retry_after_ms=2000.0)
    clock.advance(2000.0)
    assert (await store.try_consume("t", 100, 1000, 100.0, clock.monotonic_ms())).allowed

    server.connected = True
    # Redis is authoritative again: emptied 2 s ago, so it holds 200 units.
    assert (await store.try_consume("t", 200, 1000, 100.0, clock.monotonic_ms())).tokens_left == 0.0
    assert [record.message for record in caplog.records if record.name == "control_plane.state_store"] == [
        "redis_degraded",
        "redis_recovered",
    ]


async def test_cost_above_the_replica_share_has_no_finite_wait(
    redis: FakeAsyncRedis, server: FakeServer, clock: FakeClock
) -> None:
    server.connected = False
    store = RedisStateStore(redis, RedisConfig(control_plane_replicas=2))
    for _ in range(3):  # 600 units never fit a share of 1,000 / 2
        refused = await store.try_consume("t", 600, 1000, 100.0, clock.monotonic_ms())
        assert refused == BucketResult(allowed=False, tokens_left=500.0, retry_after_ms=math.inf)
        clock.advance(60_000.0)


async def test_second_outage_does_not_grant_a_second_burst(redis: FakeAsyncRedis, server: FakeServer) -> None:
    """The in-memory bucket is kept between outages, so a flapping Redis cannot be used to refill it (SI-042)."""
    store = RedisStateStore(redis, NO_PAUSE)
    server.connected = False
    assert (await store.try_consume("t", 1000, 1000, 100.0, 0.0)).allowed
    server.connected = True
    assert (await store.try_consume("t", 1000, 1000, 100.0, 0.0)).allowed
    server.connected = False
    assert not (await store.try_consume("t", 1, 1000, 100.0, 0.0)).allowed


async def test_command_error_still_limits_the_tenant(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    """A key of the wrong type makes the script fail; the tenant is then limited in memory, not let through."""
    await redis.set("cp:{t}:bucket", "not a hash")
    results = [(await store.try_consume("t", 400, 1000, 0.0, 0.0)).allowed for _ in range(4)]
    assert results == [True, True, False, False]  # 2 * 400 <= 1,000 < 3 * 400


@pytest.mark.parametrize(
    "url",
    [
        # An unescaped "/", "#" or "?" ends the host part early, so the password is read as a port.
        "redis://:hunter2/x@redis:6379/0",
        "redis://:hunter2#x@redis:6379/0",
        "redis://:hunter2?x@redis:6379/0",
        # With leading digits the port is valid: the rest becomes an unknown option, or the host is lost.
        "redis://:42?hunter2=x@redis:6379/0",
        "redis://cp:42?hunter2=x@redis:6379/0",
        "redis://:42/hunter2@redis:6379/0",
        "redis://:42#hunter2@redis:6379/0",
        "hunter2",
    ],
)
def test_invalid_url_error_does_not_show_the_password(url: str) -> None:
    with pytest.raises(ValueError, match="CP_REDIS__URL is not a valid Redis URL") as caught:
        RedisStateStore.from_config(RedisConfig(url=SecretStr(url)))
    assert (caught.value.__cause__, caught.value.__context__) == (None, None)
    assert "hunter2" not in "".join(traceback.format_exception(caught.value))


def test_percent_encoded_password_is_accepted() -> None:
    store = RedisStateStore.from_config(RedisConfig(url=SecretStr("redis://cp:a%2Fb%23c%3Fd@redis:6379/0")))
    assert store._client.connection_pool.connection_kwargs["password"] == "a/b#c?d"


async def test_degraded_log_has_no_url_or_credentials(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    url = "redis://cp:hunter2@redis.internal:6379/0"
    store = RedisStateStore.from_config(RedisConfig(url=SecretStr(url)))

    async def fail(**_: object) -> None:
        raise RedisConnectionError(f"Error connecting to {url}")

    store._bucket_script = fail  # type: ignore[assignment]
    assert (await store.try_consume("t", 1, 1000, 100.0, 0.0)).allowed

    (record,) = [r for r in caplog.records if r.name == "control_plane.state_store"]
    assert vars(record)["error"] == "ConnectionError"
    assert record.exc_info is None
    assert not any(part in str(vars(record)) for part in ("hunter2", "redis.internal"))
    await store.aclose()


async def test_slow_outage_costs_one_wait_per_interval(
    redis: FakeAsyncRedis, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    """Connecting hangs for redis.connect_timeout_sec. Only one call per second may wait for that (SI-042)."""
    store = RedisStateStore(redis, RedisConfig())

    async def hang(**_: object) -> None:
        clock.advance(200.0)
        raise RedisTimeoutError("Timeout connecting to server")

    store._bucket_script = store._refund_script = store._kv_script = hang  # type: ignore[assignment]

    async def request(request_id: str) -> float:
        """Every store call of a request that is rejected after admission. Returns the time they took."""
        started_ms = clock.now_ms
        assert (await store.try_consume("t", 1, 1000, 0.0, clock.now_ms)).charged_fallback
        assert await store.reserved_tokens("t", clock.now_ms) == 0
        assert (await store.reserve("t", request_id, 60, 1e6, 100, clock.now_ms)).accepted
        assert await store.renew("t", request_id, 1e6, clock.now_ms)
        assert (await store.release("t", request_id, clock.now_ms)).freed_tokens == 60
        await store.refund("t", 1, 1000, clock.now_ms, charged_fallback=False)
        return clock.now_ms - started_ms

    assert await request("r1") == 200.0
    clock.advance(799.0)  # 999 ms after the failed call started
    assert await request("r2") == 0.0
    clock.advance(1.0)
    assert await request("r3") == 200.0
    assert await request("r4") == 0.0
    assert [r.message for r in caplog.records].count("redis_degraded") == 1


@pytest.mark.parametrize("outcome", ["answers", "is cancelled"])
async def test_one_call_probes_while_the_others_skip(
    redis: FakeAsyncRedis, server: FakeServer, clock: FakeClock, outcome: str
) -> None:
    store = RedisStateStore(redis, RedisConfig())
    script, waiting, answer = store._bucket_script, asyncio.Event(), asyncio.Event()
    probes = 0

    async def slow(**arguments: object) -> object:
        nonlocal probes
        probes += 1
        if probes == 1:
            waiting.set()
            await answer.wait()
        return await script(**arguments)  # type: ignore[arg-type]

    async def charge() -> bool:
        return (await store.try_consume("t", 10, 1000, 0.0, clock.monotonic_ms())).charged_fallback

    server.connected = False
    assert await charge()
    server.connected = True
    assert await charge()  # Redis is back, but not asked yet
    clock.advance(1000.0)
    store._bucket_script = slow  # type: ignore[assignment]
    probe = asyncio.create_task(charge())
    await waiting.wait()
    assert await charge()
    assert await store.reserved_tokens("t", clock.monotonic_ms()) == 0
    assert probes == 1

    if outcome == "answers":
        answer.set()
        assert not await probe
        assert not await charge()
    else:
        probe.cancel()
        await asyncio.wait([probe])
        answer.set()
        assert await charge()  # the next probe comes one interval later
        clock.advance(1000.0)
        assert not await charge()


async def test_refund_is_dropped_while_redis_is_skipped(
    redis: FakeAsyncRedis, server: FakeServer, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    """Redis would answer again, but the refund does not ask it, and does not go to the other bucket."""
    store = RedisStateStore(redis, RedisConfig())
    await store.try_consume("t", 1000, 1000, 0.0, clock.monotonic_ms())
    server.connected = False
    await store.try_consume("t", 1000, 1000, 0.0, clock.monotonic_ms())
    server.connected = True
    clock.advance(999.0)
    await store.refund("t", 1000, 1000, clock.monotonic_ms(), charged_fallback=False)
    assert not (await store.try_consume("t", 1, 1000, 0.0, clock.monotonic_ms())).allowed
    clock.advance(1.0)
    assert not (await store.try_consume("t", 1, 1000, 0.0, clock.monotonic_ms())).allowed
    (dropped,) = [r for r in caplog.records if r.message == "refund_dropped"]
    assert (vars(dropped)["tenant_id"], vars(dropped)["units"]) == ("t", 1000)


async def test_cancellation_is_not_an_outage(store: RedisStateStore, caplog: pytest.LogCaptureFixture) -> None:
    async def cancelled(**_: object) -> None:
        raise asyncio.CancelledError

    store._bucket_script = cancelled  # type: ignore[assignment]
    with pytest.raises(asyncio.CancelledError):
        await store.try_consume("t", 1, 1000, 100.0, 0.0)
    assert not caplog.records


def test_client_is_bounded_on_the_request_path() -> None:
    store = RedisStateStore.from_config(RedisConfig())
    options = store._client.connection_pool.connection_kwargs
    assert (options["socket_timeout"], options["socket_connect_timeout"]) == (0.05, 0.2)
    assert options["retry"].get_retries() == 0


# --------------------------------------------------------------------------- refunds


async def test_refund_returns_exactly_the_charge(store: RedisStateStore, clock: FakeClock) -> None:
    """The refill is the same as if the refunded charge had never been made."""
    for backend in (InMemoryStateStore(), store):
        now_ms = clock.monotonic_ms()
        await backend.try_consume("t", 900, 1000, 100.0, now_ms)  # 100 left
        await backend.try_consume("t", 60, 1000, 100.0, now_ms)
        clock.advance(1000.0)
        await backend.refund("t", 60, 1000, clock.monotonic_ms(), charged_fallback=False)
        after = await backend.try_consume("t", 0, 1000, 100.0, clock.monotonic_ms())
        assert after.tokens_left == 200.0  # 1,000 - 900 + 1 s * 100 units/s


async def test_refund_stops_at_capacity(store: RedisStateStore, clock: FakeClock) -> None:
    for backend in (InMemoryStateStore(), store):
        await backend.try_consume("t", 300, 1000, 100.0, clock.monotonic_ms())
        clock.advance(2000.0)  # refilled to 900
        await backend.refund("t", 300, 1000, clock.monotonic_ms(), charged_fallback=False)
        assert (await backend.try_consume("t", 0, 1000, 100.0, clock.monotonic_ms())).tokens_left == 1000.0


async def test_refund_to_an_expired_bucket_creates_no_key(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    """A missing key is a full bucket; writing one without an expiry would also leak it."""
    await store.refund("t", 300, 1000, 0.0, charged_fallback=False)
    assert await redis.keys() == []
    await store.try_consume("t", 300, 1000, 100.0, 0.0)
    await store.refund("t", 300, 1000, 0.0, charged_fallback=False)
    assert await redis.ttl("cp:{t}:bucket") == 3600


async def test_refund_goes_to_the_bucket_that_was_charged(
    redis: FakeAsyncRedis, server: FakeServer, clock: FakeClock
) -> None:
    store = RedisStateStore(redis, RedisConfig(control_plane_replicas=2, retry_interval_ms=0.0))
    now_ms = clock.monotonic_ms()
    assert not (await store.try_consume("t", 700, 1000, 0.0, now_ms)).charged_fallback
    server.connected = False
    assert (await store.try_consume("t", 400, 1000, 0.0, now_ms)).charged_fallback  # a share of 500 units
    assert not (await store.try_consume("t", 400, 1000, 0.0, now_ms)).charged_fallback  # refused: nothing charged
    server.connected = True
    await store.refund("t", 400, 1000, now_ms, charged_fallback=True)
    assert (await store.try_consume("t", 0, 1000, 0.0, now_ms)).tokens_left == 300.0  # Redis is unchanged
    server.connected = False
    await store.refund("t", 400, 1000, now_ms, charged_fallback=True)
    assert (await store.try_consume("t", 0, 1000, 0.0, now_ms)).tokens_left == 500.0  # capped at the share


async def test_refund_is_dropped_while_its_bucket_is_unreachable(
    store: RedisStateStore, server: FakeServer, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    await store.try_consume("t", 1000, 1000, 0.0, clock.monotonic_ms())
    server.connected = False
    await store.try_consume("t", 1000, 1000, 0.0, clock.monotonic_ms())
    await store.refund("t", 1000, 1000, clock.monotonic_ms(), charged_fallback=False)
    assert not (await store.try_consume("t", 1, 1000, 0.0, clock.monotonic_ms())).allowed  # not given to the fallback
    server.connected = True
    assert not (await store.try_consume("t", 1, 1000, 0.0, clock.monotonic_ms())).allowed
    (dropped,) = [r for r in caplog.records if r.message == "refund_dropped"]
    assert (vars(dropped)["tenant_id"], vars(dropped)["units"]) == ("t", 1000)


# --------------------------------------------------------------------------- KV reservations


@pytest.fixture(params=["memory", "redis"])
def kv_store(request: pytest.FixtureRequest, store: RedisStateStore) -> StateStore:
    return store if request.param == "redis" else InMemoryStateStore()


async def test_reserve_up_to_the_cap(kv_store: StateStore) -> None:
    assert await kv_store.reserve("t", "r1", 60, 1000.0, 100, 0.0) == ReservationResult(True, 60)
    assert await kv_store.reserve("t", "r2", 41, 1000.0, 100, 0.0) == ReservationResult(False, 60)
    assert await kv_store.reserve("t", "r2", 40, 1000.0, 100, 0.0) == ReservationResult(True, 100)
    assert await kv_store.reserve("t", "r3", 50, 1000.0, None, 0.0) == ReservationResult(True, 150)  # no cap
    assert await kv_store.reserve("other", "r1", 100, 1000.0, 100, 0.0) == ReservationResult(True, 100)
    assert await kv_store.reserved_tokens("t", 0.0) == 150


async def test_reserve_is_idempotent(kv_store: StateStore) -> None:
    await kv_store.reserve("t", "r1", 60, 1000.0, 100, 0.0)
    assert await kv_store.reserve("t", "r1", 60, 1000.0, 100, 0.0) == ReservationResult(True, 60)
    assert await kv_store.reserve("t", "r1", 99, 1000.0, 10, 0.0) == ReservationResult(True, 60)


async def test_release_is_idempotent(kv_store: StateStore) -> None:
    await kv_store.reserve("t", "r1", 60, 1000.0, None, 0.0)
    await kv_store.reserve("t", "r2", 5, 1000.0, None, 0.0)
    assert await kv_store.release("t", "r1", 0.0) == ReleaseResult(freed_tokens=60, tenant_total_tokens=5)
    assert await kv_store.release("t", "r1", 0.0) == ReleaseResult(freed_tokens=0, tenant_total_tokens=5)
    assert await kv_store.release("t", "never reserved", 0.0) == ReleaseResult(0, 5)


async def test_lease_expiry(kv_store: StateStore, clock: FakeClock) -> None:
    """A lease of 1,000 ms ends after exactly 1,000 ms, and its tokens are free again."""
    await kv_store.reserve("t", "r1", 60, 1000.0, 100, clock.monotonic_ms())
    clock.advance(999.0)
    assert await kv_store.reserved_tokens("t", clock.monotonic_ms()) == 60
    clock.advance(1.0)
    assert await kv_store.reserve("t", "r2", 100, 1000.0, 100, clock.monotonic_ms()) == ReservationResult(True, 100)
    assert not await kv_store.renew("t", "r1", 1000.0, clock.monotonic_ms())
    assert (await kv_store.release("t", "r1", clock.monotonic_ms())).freed_tokens == 0


async def test_renew(kv_store: StateStore, clock: FakeClock) -> None:
    await kv_store.reserve("t", "r1", 60, 1000.0, None, clock.monotonic_ms())
    assert await kv_store.renew("t", "r1", 1000.0, clock.monotonic_ms())  # even when the lease end stays the same
    assert await kv_store.renew("t", "r1", 1.0, clock.monotonic_ms())  # which does not shorten the lease
    clock.advance(999.0)
    assert await kv_store.renew("t", "r1", 1000.0, clock.monotonic_ms())
    clock.advance(999.0)
    assert await kv_store.reserved_tokens("t", clock.monotonic_ms()) == 60
    clock.advance(1.0)
    assert await kv_store.reserved_tokens("t", clock.monotonic_ms()) == 0


async def test_renew_never_shortens_the_lease_in_redis(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    """This replica's mirror would hide it, but the other replicas would stop counting the reservation."""
    await store.reserve("t", "r1", 60, 1e6, None, 0.0)
    lease_end = await redis.zscore("cp:{t}:kvres", "r1")
    assert await store.renew("t", "r1", 1000.0, 0.0)
    assert await redis.zscore("cp:{t}:kvres", "r1") == lease_end


async def test_concurrent_reserves_that_fit_only_once(kv_store: StateStore) -> None:
    results = await asyncio.gather(*(kv_store.reserve("t", f"r{i}", 60, 1000.0, 100, 0.0) for i in range(2)))
    assert sorted(r.accepted for r in results) == [False, True]
    assert await kv_store.reserved_tokens("t", 0.0) == 60


async def test_replicas_share_the_cap(redis: FakeAsyncRedis) -> None:
    a, b = (RedisStateStore(redis, RedisConfig()) for _ in range(2))
    results = await asyncio.gather(a.reserve("t", "r1", 60, 1e6, 100, 0.0), b.reserve("t", "r2", 60, 1e6, 100, 0.0))
    assert sorted(r.accepted for r in results) == [False, True]
    for store in (a, b):
        assert await store.reserved_tokens("t", 0.0) == 60
    # The refused replica keeps nothing in its mirror, and either one can release the other's reservation.
    accepted = "r1" if results[0].accepted else "r2"
    assert (await (b if accepted == "r1" else a).release("t", accepted, 0.0)).freed_tokens == 60


async def test_redis_keeps_reservations_apart_from_buckets(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    await store.reserve("a", "r1", 60, 1000.0, None, 0.0)
    assert sorted(await redis.keys()) == [b"cp:{a}:kvres", b"cp:{a}:kvtok"]
    await store.release("a", "r1", 0.0)
    assert await redis.keys() == []


async def test_reservation_keys_expire_at_the_latest_lease_end(
    store: RedisStateStore, redis: FakeAsyncRedis, clock: FakeClock
) -> None:
    """Redis evicts nothing, so the keys of a tenant that never comes back have to end by themselves."""

    async def remaining_ms() -> set[int]:
        return {await redis.pttl(key) for key in ("cp:{t}:kvres", "cp:{t}:kvtok")}

    now_ms = clock.monotonic_ms()
    await store.reserve("t", "r1", 60, 5000.0, None, now_ms)
    await store.reserve("t", "r2", 60, 999.5, None, now_ms)
    assert await remaining_ms() == {5000}
    await store.renew("t", "r2", 7999.5, now_ms)
    assert await remaining_ms() == {8000}  # rounded up, so the keys never end before the lease
    clock.advance(7999.0)
    assert await store.reserved_tokens("t", clock.monotonic_ms()) == 60
    clock.advance(2.0)  # Redis keeps a key through the millisecond it expires in
    assert await redis.keys() == []


async def test_memory_forgets_tenants_without_reservations() -> None:
    store = InMemoryStateStore()
    assert await store.reserved_tokens("never seen", 0.0) == 0
    assert not (await store.reserve("refused", "r1", 2, 1000.0, 1, 0.0)).accepted
    for tenant_id in ("released", "expired"):
        await store.reserve(tenant_id, "r1", 1, 1000.0, None, 0.0)
    await store.release("released", "r1", 0.0)
    assert await store.reserved_tokens("expired", 1000.0) == 0
    assert store._reservations == {}


# --------------------------------------------------------------------------- KV reservations during an outage


async def test_outage_starts_from_the_current_total(
    store: RedisStateStore, server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    await store.reserve("t", "r1", 60, 1e6, 100, 0.0)
    server.connected = False
    assert await store.reserved_tokens("t", 0.0) == 60
    assert not (await store.reserve("t", "r2", 41, 1e6, 100, 0.0)).accepted
    assert (await store.reserve("t", "r3", 40, 1e6, 100, 0.0)).accepted
    assert await store.renew("t", "r3", 1e6, 0.0)

    server.connected = True
    # Redis never hears of r3, but this replica still counts it against the cap until it is released.
    assert await store.reserved_tokens("t", 0.0) == 100
    assert not (await store.reserve("t", "r4", 1, 1e6, 100, 0.0)).accepted
    assert await store.renew("t", "r3", 1e6, 0.0)
    assert await store.release("t", "r3", 0.0) == ReleaseResult(freed_tokens=40, tenant_total_tokens=60)
    messages = [record.message for record in caplog.records if record.name == "control_plane.state_store"]
    assert messages == ["redis_degraded", "redis_recovered"]


async def test_release_during_an_outage_reaches_redis_afterwards(
    store: RedisStateStore, redis: FakeAsyncRedis, server: FakeServer
) -> None:
    for request_id in ("r1", "r2", "r3"):
        await store.reserve("t", request_id, 30, 1e6, 100, 0.0)
    server.connected = False
    assert await store.release("t", "r1", 0.0) == ReleaseResult(freed_tokens=30, tenant_total_tokens=60)
    assert await store.release("t", "r2", 0.0) == ReleaseResult(freed_tokens=30, tenant_total_tokens=30)
    assert (await store.release("t", "r1", 0.0)).freed_tokens == 0
    server.connected = True
    assert await redis.hlen("cp:{t}:kvtok") == 3
    assert (await store.reserve("t", "r4", 70, 1e6, 100, 0.0)).accepted  # 30 + 70, with r1 and r2 gone
    assert await redis.hkeys("cp:{t}:kvtok") == [b"r3", b"r4"]
    assert (await store.release("t", "r1", 0.0)).freed_tokens == 0


async def test_only_releases_that_redis_needs_are_sent_later(redis: FakeAsyncRedis, server: FakeServer) -> None:
    store = RedisStateStore(redis, RedisConfig())
    script, sent = store._kv_script, []

    async def recording(**arguments: list[object]) -> object:
        sent.append(arguments["args"][5:])
        return await script(**arguments)  # type: ignore[arg-type]

    store._kv_script = recording  # type: ignore[assignment]
    await store.reserve("t", "r1", 30, 1e6, 100, 0.0)
    server.connected = False
    assert (await store.release("t", "never reserved", 0.0)).freed_tokens == 0  # this call fails ...
    await store.reserve("t", "r2", 30, 1e6, 100, 1.0)  # ... so Redis never hears of r2
    for request_id in ("r1", "r1", "r2"):
        await store.release("t", request_id, 1.0)
    await store.reserved_tokens("other", 1000.0)
    server.connected = True
    await store.reserved_tokens("other", 2000.0)
    await store.reserved_tokens("t", 2000.0)
    await store.reserved_tokens("t", 2000.0)
    assert sent == [[], [], [], [], ["r1"], []]


async def test_unsent_release_is_forgotten_when_its_lease_ends(
    store: RedisStateStore, server: FakeServer, clock: FakeClock
) -> None:
    """Also when its tenant never comes back: Redis has dropped the reservation by then."""
    await store.reserve("gone", "r1", 30, 1000.0, None, clock.monotonic_ms())
    await store.reserve("gone", "r2", 30, 1000.0, None, clock.monotonic_ms())
    await store.renew("gone", "r2", 2000.0, clock.monotonic_ms())
    server.connected = False
    for request_id in ("r1", "r2"):
        await store.release("gone", request_id, clock.monotonic_ms())
    server.connected = True
    for wait_ms, left in ((999.0, 2), (1.0, 1), (999.0, 1), (1.0, 0)):
        clock.advance(wait_ms)
        await store.reserved_tokens("another tenant", clock.monotonic_ms())
        assert len(store._pending_releases) == left


async def test_total_after_recovery_is_the_larger_of_both_sides(redis: FakeAsyncRedis, server: FakeServer) -> None:
    """Neither side knows every reservation: Redis misses those of the outage, the mirror those of other replicas."""
    a, b = (RedisStateStore(redis, NO_PAUSE) for _ in range(2))
    server.connected = False
    await a.reserve("t", "during the outage", 60, 1e6, 100, 0.0)
    server.connected = True
    assert await a.reserve("t", "r1", 10, 1e6, 100, 0.0) == ReservationResult(True, 70)  # Redis: 10
    assert await a.release("t", "r1", 0.0) == ReleaseResult(freed_tokens=10, tenant_total_tokens=60)  # Redis: 0
    assert await b.reserve("t", "r2", 90, 1e6, 100, 0.0) == ReservationResult(True, 90)
    assert await a.reserved_tokens("t", 0.0) == 90
    assert await a.reserve("t", "r3", 10, 1e6, 100, 0.0) == ReservationResult(True, 100)  # the mirror: 70
    assert await a.reserve("t", "r4", 1, 1e6, 100, 0.0) == ReservationResult(False, 100)  # the mirror: 70
    assert await a.release("t", "r3", 0.0) == ReleaseResult(freed_tokens=10, tenant_total_tokens=90)


async def test_outage_limits_each_replica_to_its_share_of_the_cap(redis: FakeAsyncRedis, server: FakeServer) -> None:
    store = RedisStateStore(redis, RedisConfig(control_plane_replicas=2))
    server.connected = False
    assert await store.reserve("t", "r1", 50, 1e6, 100, 0.0) == ReservationResult(True, 50)
    assert await store.reserve("t", "r2", 1, 1e6, 100, 0.0) == ReservationResult(False, 50)
    assert await store.reserve("t", "r1", 50, 1e6, 10, 0.0) == ReservationResult(True, 50)  # it has its reservation
    assert await store.reserved_tokens("t", 0.0) == 50


async def test_lost_reply_leaves_no_reservation_behind(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    """Redis reserves, but the reply times out. The release must clear Redis as well as the mirror."""
    script = store._kv_script

    async def lose_reply(**arguments: object) -> None:
        await script(**arguments)  # type: ignore[arg-type]
        raise RedisTimeoutError("Timeout reading from redis.internal:6379")

    store._kv_script = lose_reply  # type: ignore[assignment]
    assert await store.reserve("t", "r1", 60, 1e6, 100, 0.0) == ReservationResult(True, 60)
    store._kv_script = script
    assert await redis.hlen("cp:{t}:kvtok") == 1
    assert await store.release("t", "r1", 0.0) == ReleaseResult(freed_tokens=60, tenant_total_tokens=0)
    assert await redis.keys() == []


@pytest.mark.parametrize("op", ["reserve", "release"])
async def test_cancelled_call_leaves_no_reservation_behind(
    store: RedisStateStore, redis: FakeAsyncRedis, op: str
) -> None:
    script = store._kv_script

    async def cancelled(**arguments: object) -> None:
        await script(**arguments)  # type: ignore[arg-type]
        raise asyncio.CancelledError

    if op == "release":
        await store.reserve("t", "r1", 60, 1e6, 100, 0.0)
    store._kv_script = cancelled  # type: ignore[assignment]
    with pytest.raises(asyncio.CancelledError):
        await (store.reserve("t", "r1", 60, 1e6, 100, 0.0) if op == "reserve" else store.release("t", "r1", 0.0))
    store._kv_script = script
    assert await store.reserved_tokens("t", 0.0) == 0
    assert await redis.keys() == []


async def test_wrong_type_key_still_limits_the_tenant(store: RedisStateStore, redis: FakeAsyncRedis) -> None:
    """The script fails on such a key; the cap then holds in memory."""
    await redis.set("cp:{t}:kvtok", "not a hash")
    results = [(await store.reserve("t", f"r{i}", 40, 1e6, 100, 0.0)).accepted for i in range(4)]
    assert results == [True, True, False, False]


async def test_refused_command_is_not_an_outage(redis: FakeAsyncRedis, caplog: pytest.LogCaptureFixture) -> None:
    """One tenant's broken key must not send every tenant to memory for `retry_interval_ms`."""
    store = RedisStateStore(redis, RedisConfig())
    await redis.set("cp:{broken}:kvtok", "not a hash")
    assert (await store.reserve("broken", "r1", 40, 1e6, 100, 0.0)).accepted
    assert [record.message for record in caplog.records] == ["redis_command_failed"]
    assert not (await store.try_consume("healthy", 10.0, 100.0, 1.0, 0.0)).charged_fallback


# --------------------------------------------------------------------------- admitted sessions (SI-054)


async def test_session_is_known_per_tenant(kv_store: StateStore) -> None:
    assert not await kv_store.session_known("t", "s1", 0.0)
    await kv_store.record_session("t", "s1", 10, 0.0)
    assert await kv_store.session_known("t", "s1", 0.0)
    assert not await kv_store.session_known("t", "s2", 0.0)
    assert not await kv_store.session_known("other", "s1", 0.0)


async def test_session_expires_when_idle(kv_store: StateStore, clock: FakeClock) -> None:
    await kv_store.record_session("t", "s1", 10, clock.monotonic_ms())
    clock.advance(9999.0)
    assert await kv_store.session_known("t", "s1", clock.monotonic_ms())  # which does not count as a turn
    await kv_store.record_session("t", "s1", 10, clock.monotonic_ms())
    clock.advance(9999.0)
    assert await kv_store.session_known("t", "s1", clock.monotonic_ms())
    clock.advance(2.0)  # Redis keeps a key through the millisecond it expires in
    assert not await kv_store.session_known("t", "s1", clock.monotonic_ms())


async def test_session_survives_a_restart_only_in_redis(
    store: RedisStateStore, redis: FakeAsyncRedis, server: FakeServer
) -> None:
    await store.record_session("t", "s1", 10, 0.0)
    restarted = RedisStateStore(redis, NO_PAUSE)  # or another replica
    assert await restarted.session_known("t", "s1", 0.0)
    server.connected = False
    assert not await restarted.session_known("t", "s1", 0.0)
    assert await store.session_known("t", "s1", 0.0)
    server.connected = True
    assert await restarted.session_known("t", "s1", 0.0)


async def test_sessions_during_an_outage(
    redis: FakeAsyncRedis, server: FakeServer, caplog: pytest.LogCaptureFixture
) -> None:
    """This replica still knows what it admits itself. Nobody waits for Redis during the pause after a failure."""
    caplog.set_level(logging.INFO)
    store = RedisStateStore(redis, RedisConfig())
    await RedisStateStore(redis, RedisConfig()).record_session("t", "admitted elsewhere", 10, 0.0)
    await store.record_session("t", "known here", 10, 0.0)
    server.connected = False
    assert await store.session_known("t", "known here", 0.0)
    assert not [r for r in caplog.records if r.message == "redis_degraded"]  # Redis was not asked
    await store.record_session("t", "admitted now", 10, 0.0)
    server.connected = True
    assert await store.session_known("t", "admitted now", 999.0)
    assert not await store.session_known("t", "admitted elsewhere", 999.0)
    assert await store.session_known("t", "admitted elsewhere", 1000.0)
    logged = " ".join(str(vars(r)) for r in caplog.records)
    assert "redis_degraded" in logged
    assert "known here" not in logged
    assert "admitted" not in logged


async def test_session_ids_are_stored_as_digests(
    store: RedisStateStore, redis: FakeAsyncRedis, clock: FakeClock
) -> None:
    for _ in range(2):
        clock.advance(5000.0)
        await store.record_session("a", "secret" * 1000, 10, clock.monotonic_ms())
    (key,) = await redis.keys()
    assert isinstance(key, bytes)
    assert re.fullmatch(rb"cp:\{a\}:session:[0-9a-f]{32}", key)
    assert await redis.ttl(key) == 10  # the second turn restarted it
    assert "secret" not in str(store._fallback._sessions)


async def test_memory_keeps_the_most_recent_sessions(redis: FakeAsyncRedis) -> None:
    cfg = RedisConfig(sessions_in_memory_max=2)
    for store in (InMemoryStateStore(cfg), RedisStateStore(redis, cfg)._fallback):
        for session_id in ("s1", "s2", "s1", "s3"):  # s2 is the one that has been idle longest
            await store.record_session("t", session_id, 10, 0.0)
        known = [await store.session_known("t", session_id, 0.0) for session_id in ("s1", "s2", "s3")]
        assert known == [True, False, True]
        await store.record_session("t", "s4", 10, 10_000.0)
        assert len(store._sessions) == 1  # the others have expired


kv_steps = st.lists(
    st.tuples(
        st.sampled_from(["reserve", "reserve", "release", "renew", "wait", "toggle outage"]),
        st.sampled_from(["r1", "r2", "r3", "r4"]),
        st.integers(1, 60),
    ),
    max_size=40,
)


@settings(derandomize=True, deadline=None)
@given(steps=kv_steps, retry_interval_ms=st.sampled_from([0.0, 300.0]))
def test_total_always_equals_the_active_reservations(
    steps: list[tuple[str, str, int]], retry_interval_ms: float
) -> None:
    """Any order of operations, lease ends and outages, with a cap of 100 and leases of 10 ms per amount."""

    async def run() -> None:
        clock, server = FakeClock(), FakeServer()
        active: dict[str, tuple[int, float]] = {}  # request id -> tokens, lease end
        with patch("time.time", lambda: clock.now_ms / 1000.0):
            cfg = RedisConfig(retry_interval_ms=retry_interval_ms)
            stores = (InMemoryStateStore(), RedisStateStore(FakeAsyncRedis(server=server), cfg))
            for op, request_id, amount in steps:
                lease_ms = 10.0 * amount
                if op == "wait":
                    clock.advance(lease_ms)
                elif op == "toggle outage":
                    server.connected = not server.connected
                now_ms = clock.now_ms
                active = {key: held for key, held in active.items() if held[1] > now_ms}
                total = sum(tokens for tokens, _ in active.values())
                held = active.get(request_id)
                for store in stores:
                    if op == "reserve":
                        result = await store.reserve("t", request_id, amount, lease_ms, 100, now_ms)
                        assert result.accepted == (held is not None or total + amount <= 100)
                    elif op == "release":
                        assert (await store.release("t", request_id, now_ms)).freed_tokens == (held or (0,))[0]
                    elif op == "renew":
                        assert await store.renew("t", request_id, lease_ms, now_ms) == (held is not None)
                if op == "reserve" and held is None and total + amount <= 100:
                    active[request_id] = (amount, now_ms + lease_ms)
                elif op == "release":
                    active.pop(request_id, None)
                elif op == "renew" and held is not None:
                    active[request_id] = (held[0], max(held[1], now_ms + lease_ms))
                for store in stores:
                    reserved = await store.reserved_tokens("t", now_ms)
                    assert reserved == sum(tokens for tokens, _ in active.values())

    asyncio.run(run())
