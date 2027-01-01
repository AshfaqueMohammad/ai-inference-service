"""`StateStore` implementations: in memory, and Redis with an in-memory fallback.

Holds the guard's compute buckets, and admit's KV reservations and admitted sessions. Pin claims arrive with lifecycle.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Self

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError, ResponseError

from control_plane.config import RedisConfig
from control_plane.models import BucketResult, ReleaseResult, ReservationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BucketState:
    tokens: float
    updated_ms: float


def refill_and_charge(
    state: BucketState | None, *, cost_units: float, capacity_units: float, refill_units_per_s: float, now_ms: float
) -> tuple[BucketState, BucketResult]:
    """Refill a bucket up to `now_ms`, then charge it if the whole cost fits. An unknown bucket starts full.

    The wait is infinite when the bucket never refills, or when the cost is above its capacity. The refill rate
    is 0 or at least 1 unit/s per cluster, which `GuardConfig` enforces.
    `TOKEN_BUCKET_LUA` repeats this arithmetic; change both together.
    """
    if state is None:
        state = BucketState(tokens=capacity_units, updated_ms=now_ms)
    elapsed_ms = max(0.0, now_ms - state.updated_ms)
    tokens = min(capacity_units, state.tokens + elapsed_ms * refill_units_per_s / 1000.0)
    if cost_units <= tokens:
        tokens -= cost_units
        result = BucketResult(allowed=True, tokens_left=tokens, retry_after_ms=0.0)
    elif refill_units_per_s > 0 and cost_units <= capacity_units:
        retry_ms = math.ceil((cost_units - tokens) * 1000.0 / refill_units_per_s)
        result = BucketResult(allowed=False, tokens_left=tokens, retry_after_ms=retry_ms)
    else:
        result = BucketResult(allowed=False, tokens_left=tokens, retry_after_ms=math.inf)
    return BucketState(tokens=tokens, updated_ms=now_ms), result


# KEYS[1] = cp:{tenant}:bucket. ARGV: capacity_units, refill_units_per_s, cost_units, ttl_s (0 keeps the key forever).
# Returns {allowed, tokens_left as a string, retry_after_ms}, with -1 when the charge can never pass.
TOKEN_BUCKET_LUA = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local cap = tonumber(ARGV[1])
local rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local ttl = tonumber(ARGV[4])
local s = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local tokens = tonumber(s[1])
local ts = tonumber(s[2])
if tokens == nil or ts == nil then
  tokens = cap
  ts = now_ms
end
tokens = math.min(cap, tokens + math.max(0, now_ms - ts) * rate / 1000.0)
local allowed = 0
local retry_ms = 0
if cost <= tokens then
  tokens = tokens - cost
  allowed = 1
elseif rate > 0 and cost <= cap then
  retry_ms = math.ceil((cost - tokens) * 1000.0 / rate)
else
  retry_ms = -1
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now_ms))
if ttl > 0 then
  redis.call('EXPIRE', KEYS[1], ttl)
else
  redis.call('PERSIST', KEYS[1])
end
return {allowed, tostring(tokens), retry_ms}
"""

# KEYS[1] = cp:{tenant}:bucket. ARGV: capacity_units, refunded units. A bucket without a key is already full.
# The next charge still refills from `ts`. Refilling before or after the refund gives the same balance.
REFUND_LUA = """
local tokens = tonumber(redis.call('HGET', KEYS[1], 'tokens'))
if tokens ~= nil then
  redis.call('HSET', KEYS[1], 'tokens', tostring(math.min(tonumber(ARGV[1]), tokens + tonumber(ARGV[2]))))
end
return 1
"""


@dataclass(frozen=True, slots=True)
class Reservation:
    tokens: int
    expires_ms: float
    in_redis: bool = False  # Redis was asked for it too, so it may hold it


# KEYS[1] = cp:{tenant}:kvres (ZSET request_id -> lease end in ms), KEYS[2] = cp:{tenant}:kvtok (HASH request_id ->
# tokens). ARGV: op (reserve | release | renew | total), request_id, tokens, lease_ms, cap_tokens (-1 for no cap),
# then the request ids whose release Redis has not confirmed.
# Returns {ok, tenant total, tokens freed by `release`}. `InMemoryStateStore` follows the same rules.
# Both keys expire at the tenant's latest lease end, for tenants that never come back.
TENANT_KV_LUA = """
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local function drop(id)
  redis.call('ZREM', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
end
for _, id in ipairs(redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now_ms)) do drop(id) end
for i = 6, #ARGV do drop(ARGV[i]) end
local function total()
  local sum = 0
  for _, v in ipairs(redis.call('HVALS', KEYS[2])) do sum = sum + tonumber(v) end
  return sum
end
local op, id = ARGV[1], ARGV[2]
local tokens, lease_end, cap = tonumber(ARGV[3]), now_ms + tonumber(ARGV[4]), tonumber(ARGV[5])
local held = redis.call('HGET', KEYS[2], id)
local function lease()
  redis.call('ZADD', KEYS[1], 'GT', lease_end, id)  -- never shortens a lease
  local latest = redis.call('ZREVRANGE', KEYS[1], 0, 0, 'WITHSCORES')[2]
  for _, key in ipairs(KEYS) do redis.call('PEXPIREAT', key, math.ceil(tonumber(latest))) end
end
if op == 'reserve' and not held then
  if cap >= 0 and total() + tokens > cap then return {0, total(), 0} end
  redis.call('HSET', KEYS[2], id, tokens)
  lease()
elseif op == 'release' then
  drop(id)
  return {1, total(), tonumber(held or 0)}
elseif op == 'renew' then
  if not held then return {0, total(), 0} end
  lease()
end
return {1, total(), 0}
"""


def session_digest(session_id: str) -> str:
    """Session ids are client text of any length, so neither store keeps them."""
    return hashlib.blake2b(session_id.encode(), digest_size=16).hexdigest()


class InMemoryStateStore:
    """Single-process store: for tests, and for `RedisStateStore` while Redis is unreachable.

    Every method is atomic under asyncio because none of them waits for anything.
    """

    def __init__(self, cfg: RedisConfig | None = None) -> None:
        self._buckets: dict[str, BucketState] = {}
        self._reservations: dict[str, dict[str, Reservation]] = {}
        self._sessions: OrderedDict[tuple[str, str], float] = OrderedDict()  # tenant, digest -> end; oldest first
        self._sessions_max = (cfg or RedisConfig()).sessions_in_memory_max

    async def try_consume(
        self, tenant_id: str, cost_units: float, capacity_units: float, refill_units_per_s: float, now_ms: float
    ) -> BucketResult:
        """Refill, then charge."""
        state = self._buckets.get(tenant_id)
        if state is not None:
            # A caller may have read its clock before waiting on Redis. Going back in time would refill twice.
            now_ms = max(now_ms, state.updated_ms)
        self._buckets[tenant_id], result = refill_and_charge(
            state,
            cost_units=cost_units,
            capacity_units=capacity_units,
            refill_units_per_s=refill_units_per_s,
            now_ms=now_ms,
        )
        return result

    async def refund(
        self, tenant_id: str, cost_units: float, capacity_units: float, now_ms: float, *, charged_fallback: bool
    ) -> None:
        """Return units to the tenant's only bucket, whatever `charged_fallback` says."""
        state = self._buckets.get(tenant_id)
        if state is not None:
            self._buckets[tenant_id] = replace(state, tokens=min(capacity_units, state.tokens + cost_units))

    async def reserve(
        self,
        tenant_id: str,
        request_id: str,
        tokens: int,
        lease_ms: float,
        cap_tokens: int | None,
        now_ms: float,
        *,
        in_redis: bool = False,
    ) -> ReservationResult:
        held = self._active(tenant_id, now_ms)
        total = sum(r.tokens for r in held.values())
        if request_id in held:
            return ReservationResult(accepted=True, tenant_total_tokens=total)
        if cap_tokens is not None and total + tokens > cap_tokens:
            return ReservationResult(accepted=False, tenant_total_tokens=total)
        reservation = Reservation(tokens=tokens, expires_ms=now_ms + lease_ms, in_redis=in_redis)
        self._reservations.setdefault(tenant_id, held)[request_id] = reservation
        return ReservationResult(accepted=True, tenant_total_tokens=total + tokens)

    async def release(self, tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult:
        released = self._active(tenant_id, now_ms).pop(request_id, None)
        return ReleaseResult(
            freed_tokens=released.tokens if released else 0,
            tenant_total_tokens=await self.reserved_tokens(tenant_id, now_ms),
        )

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float, now_ms: float) -> bool:
        held = self._active(tenant_id, now_ms)
        if request_id not in held:
            return False
        reservation = held[request_id]
        held[request_id] = replace(reservation, expires_ms=max(reservation.expires_ms, now_ms + lease_ms))
        return True

    async def reserved_tokens(self, tenant_id: str, now_ms: float) -> int:
        return sum(r.tokens for r in self._active(tenant_id, now_ms).values())

    def find(self, tenant_id: str, request_id: str, now_ms: float) -> Reservation | None:
        return self._active(tenant_id, now_ms).get(request_id)

    def _active(self, tenant_id: str, now_ms: float) -> dict[str, Reservation]:
        """Return the tenant's reservations without the ended ones. A tenant that has none left is forgotten."""
        held = self._reservations.get(tenant_id, {})
        for request_id in [request_id for request_id, r in held.items() if r.expires_ms <= now_ms]:
            del held[request_id]
        if not held:
            self._reservations.pop(tenant_id, None)
        return held

    async def record_session(self, tenant_id: str, session_id: str, ttl_sec: int, now_ms: float) -> None:
        key = (tenant_id, session_digest(session_id))
        self._sessions[key] = now_ms + ttl_sec * 1000.0
        self._sessions.move_to_end(key)
        while len(self._sessions) > self._sessions_max or next(iter(self._sessions.values())) <= now_ms:
            self._sessions.popitem(last=False)

    async def session_known(self, tenant_id: str, session_id: str, now_ms: float) -> bool:
        return self._sessions.get((tenant_id, session_digest(session_id)), now_ms) > now_ms

    async def claim_expired_pins(self, max_items: int) -> list[str]:
        """Claim expired inter-turn pins (pending, lifecycle)."""
        raise NotImplementedError


class RedisStateStore:
    """Redis-backed store that keeps limiting tenants, in memory, while Redis is unreachable (SI-042, SI-051).

    `_fallback` holds the buckets used during an outage. It also mirrors every KV reservation this replica holds,
    at all times, so that an outage starts with the right totals and a release always finds its reservation.
    The sessions this replica admitted are mirrored as well, so Redis is asked only about the others (SI-054).
    """

    def __init__(self, client: Redis, cfg: RedisConfig) -> None:
        self._client = client
        self._cfg = cfg
        self._bucket_script = client.register_script(TOKEN_BUCKET_LUA)
        self._refund_script = client.register_script(REFUND_LUA)
        self._kv_script = client.register_script(TENANT_KV_LUA)
        self._fallback = InMemoryStateStore(cfg)
        # (tenant id, request id) -> lease end: released here, but not confirmed by Redis, which may still hold it.
        self._pending_releases: dict[tuple[str, str], float] = {}
        self._degraded = False
        self._retry_at_ms = 0.0  # while degraded: when one call may try Redis again

    @classmethod
    def from_config(cls, cfg: RedisConfig) -> Self:
        """Build a client with request-path timeouts and no retries, which would multiply them."""
        client: Redis | None = None
        try:
            client = Redis.from_url(
                cfg.url.get_secret_value(),
                socket_timeout=cfg.socket_timeout_sec,
                socket_connect_timeout=cfg.connect_timeout_sec,
                health_check_interval=cfg.health_check_interval_sec,
                retry=Retry(NoBackoff(), 0),
            )
            # Opens no socket. It refuses unknown URL options here rather than on the first request.
            client.connection_pool.make_connection()  # type: ignore[no-untyped-call]
        except (TypeError, ValueError):
            client = None
        # An unescaped password can also parse as a port with no host, which redis-py reads as localhost.
        if client is None or not {"host", "path"} & client.connection_pool.connection_kwargs.keys():
            # Raised outside the handler: redis-py's message can contain part of the password.
            raise ValueError("CP_REDIS__URL is not a valid Redis URL; percent-encode the username and password")
        return cls(client, cfg)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def try_consume(
        self, tenant_id: str, cost_units: float, capacity_units: float, refill_units_per_s: float, now_ms: float
    ) -> BucketResult:
        """Refill and charge atomically in Redis, or in memory while Redis is unreachable."""
        # An expired key is a full bucket again, so it must outlive a complete refill.
        ttl_sec = 0
        if refill_units_per_s > 0:
            ttl_sec = max(self._cfg.bucket_ttl_sec, math.ceil(capacity_units / refill_units_per_s))
        charge = partial(
            self._bucket_script,
            keys=[f"cp:{{{tenant_id}}}:bucket"],
            args=[capacity_units, refill_units_per_s, cost_units, ttl_sec],
        )
        reply = await self._call("try_consume", charge, now_ms)
        if reply is None:
            replicas = self._cfg.control_plane_replicas
            result = await self._fallback.try_consume(
                tenant_id, cost_units, capacity_units / replicas, refill_units_per_s / replicas, now_ms
            )
            return replace(result, charged_fallback=result.allowed)
        allowed, tokens_left, retry_ms = reply
        return BucketResult(
            allowed=bool(allowed),
            tokens_left=float(tokens_left),
            retry_after_ms=math.inf if retry_ms < 0 else float(retry_ms),
        )

    async def refund(
        self, tenant_id: str, cost_units: float, capacity_units: float, now_ms: float, *, charged_fallback: bool
    ) -> None:
        if charged_fallback:
            share = capacity_units / self._cfg.control_plane_replicas
            await self._fallback.refund(tenant_id, cost_units, share, now_ms, charged_fallback=True)
            return
        keys, args = [f"cp:{{{tenant_id}}}:bucket"], [capacity_units, cost_units]
        if await self._call("refund", partial(self._refund_script, keys=keys, args=args), now_ms) is None:
            # Never retried: the script may have run before the reply was lost.
            logger.warning("refund_dropped", extra={"tenant_id": tenant_id, "units": cost_units})

    async def reserve(
        self, tenant_id: str, request_id: str, tokens: int, lease_ms: float, cap_tokens: int | None, now_ms: float
    ) -> ReservationResult:
        """Reserve in the mirror, then in Redis. Both apply the cap, and either one can refuse.

        The mirror also holds what was reserved during an outage, which Redis never learns about.
        """
        before = await self._fallback.reserved_tokens(tenant_id, now_ms)
        local = await self._fallback.reserve(
            tenant_id, request_id, tokens, lease_ms, cap_tokens, now_ms, in_redis=not self._skips_redis(now_ms)
        )
        if local.tenant_total_tokens == before:  # refused, or already reserved
            return local
        try:
            reply = await self._run_kv_script("reserve", tenant_id, now_ms, request_id, tokens, lease_ms, cap_tokens)
        except asyncio.CancelledError:
            await self._withdraw(tenant_id, request_id, now_ms)
            raise
        if reply is None:
            # The other replicas are deciding alone too, so each may hand out only its share of the cap.
            if cap_tokens is None or local.tenant_total_tokens <= cap_tokens // self._cfg.control_plane_replicas:
                return local
            await self._withdraw(tenant_id, request_id, now_ms)
            return ReservationResult(accepted=False, tenant_total_tokens=before)
        accepted, total, _ = reply
        if accepted:
            return ReservationResult(accepted=True, tenant_total_tokens=max(total, local.tenant_total_tokens))
        await self._fallback.release(tenant_id, request_id, now_ms)
        return ReservationResult(accepted=False, tenant_total_tokens=total)

    async def release(self, tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult:
        local = await self._withdraw(tenant_id, request_id, now_ms)
        reply = await self._run_kv_script("release", tenant_id, now_ms, request_id)
        if reply is None:
            return local
        _, total, freed = reply  # Redis reports tokens only for a reservation that this replica did not mirror
        held = await self._fallback.reserved_tokens(tenant_id, now_ms)
        return ReleaseResult(freed_tokens=max(local.freed_tokens, freed), tenant_total_tokens=max(total, held))

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float, now_ms: float) -> bool:
        local = await self._fallback.renew(tenant_id, request_id, lease_ms, now_ms)
        reply = await self._run_kv_script("renew", tenant_id, now_ms, request_id, lease_ms=lease_ms)
        return local or (reply is not None and bool(reply[0]))

    async def reserved_tokens(self, tenant_id: str, now_ms: float) -> int:
        reply = await self._run_kv_script("total", tenant_id, now_ms)
        held = await self._fallback.reserved_tokens(tenant_id, now_ms)
        return held if reply is None else max(reply[1], held)

    async def _withdraw(self, tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult:
        """Release in the mirror. The tenant's next KV call that gets through to Redis passes it on."""
        reservation = self._fallback.find(tenant_id, request_id, now_ms)
        if reservation is not None and reservation.in_redis:
            self._pending_releases[tenant_id, request_id] = reservation.expires_ms
        return await self._fallback.release(tenant_id, request_id, now_ms)

    async def _run_kv_script(
        self,
        op: str,
        tenant_id: str,
        now_ms: float,
        request_id: str = "",
        tokens: int = 0,
        lease_ms: float = 0.0,
        cap_tokens: int | None = None,
    ) -> tuple[int, int, int] | None:
        """Return {ok, tenant total, freed tokens}, or None while Redis is unreachable."""
        self._pending_releases = {key: end for key, end in self._pending_releases.items() if end > now_ms}
        pending = [key for key in self._pending_releases if key[0] == tenant_id]
        run = partial(
            self._kv_script,
            keys=[f"cp:{{{tenant_id}}}:kvres", f"cp:{{{tenant_id}}}:kvtok"],
            args=[op, request_id, tokens, lease_ms, -1 if cap_tokens is None else cap_tokens, *(r for _, r in pending)],
        )
        reply: tuple[int, int, int] | None = await self._call(op, run, now_ms)
        if reply is not None:
            for key in pending:
                self._pending_releases.pop(key, None)
        return reply

    def _skips_redis(self, now_ms: float) -> bool:
        return self._degraded and now_ms < self._retry_at_ms

    async def _call(self, operation: str, run: Callable[[], Awaitable[Any]], now_ms: float) -> Any:
        """Run a script or command, or return None while Redis is unreachable or when it refuses the command.

        After a failed call, one call per `redis.retry_interval_ms` tries again and the others do not wait for it.
        """
        if self._skips_redis(now_ms):
            return None
        self._retry_at_ms = now_ms + self._cfg.retry_interval_ms
        reply = None
        # Errors are logged by type only: messages and tracebacks can carry the host, the URL or credentials.
        try:
            reply = await run()
        except ResponseError as exc:
            # Redis answered, so the other tenants can keep using it. A key of the wrong type does this, for example.
            logger.warning("redis_command_failed", extra={"operation": operation, "error": type(exc).__name__})
        except (RedisError, OSError) as exc:
            if not self._degraded:
                self._degraded = True
                logger.warning("redis_degraded", extra={"operation": operation, "error": type(exc).__name__})
            return None
        if self._degraded:
            self._degraded = False
            logger.info("redis_recovered")
        return reply

    async def record_session(self, tenant_id: str, session_id: str, ttl_sec: int, now_ms: float) -> None:
        await self._fallback.record_session(tenant_id, session_id, ttl_sec, now_ms)
        key = f"cp:{{{tenant_id}}}:session:{session_digest(session_id)}"
        await self._call("record_session", partial(self._client.set, key, 1, ex=ttl_sec), now_ms)

    async def session_known(self, tenant_id: str, session_id: str, now_ms: float) -> bool:
        if await self._fallback.session_known(tenant_id, session_id, now_ms):
            return True
        key = f"cp:{{{tenant_id}}}:session:{session_digest(session_id)}"
        return bool(await self._call("session_known", partial(self._client.exists, key), now_ms))

    async def claim_expired_pins(self, max_items: int) -> list[str]:
        """Claim expired inter-turn pins atomically (pending, lifecycle)."""
        raise NotImplementedError
