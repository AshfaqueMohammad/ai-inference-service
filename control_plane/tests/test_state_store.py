"""Compute token buckets in memory and in Redis, and the Redis fallback (SI-022, SI-042)."""

from __future__ import annotations

import asyncio
import logging
import math
import random
import time
import traceback

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError

from control_plane.config import RedisConfig
from control_plane.models import BucketResult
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


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def redis(server: FakeServer, clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> FakeAsyncRedis:
    """fakeredis whose `TIME` and key expiry follow the FakeClock."""
    monkeypatch.setattr(time, "time", lambda: clock.now_ms / 1000.0)
    return FakeAsyncRedis(server=server)


@pytest.fixture
def store(redis: FakeAsyncRedis) -> RedisStateStore:
    return RedisStateStore(redis, RedisConfig())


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
    store = RedisStateStore(redis, RedisConfig(control_plane_replicas=2))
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
    store = RedisStateStore(redis, RedisConfig())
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
