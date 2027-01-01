"""`StateStore` implementations: in memory, and Redis with an in-memory fallback.

Only the guard's compute buckets exist so far. KV reservations arrive with admit, pin claims with lifecycle.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Self

from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from control_plane.config import RedisConfig
from control_plane.models import BucketResult, ReservationResult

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


class InMemoryStateStore:
    """Single-process store for tests and for the Redis fallback."""

    def __init__(self) -> None:
        self._buckets: dict[str, BucketState] = {}

    async def try_consume(
        self, tenant_id: str, cost_units: float, capacity_units: float, refill_units_per_s: float, now_ms: float
    ) -> BucketResult:
        """Refill, then charge. Atomic under asyncio because nothing is awaited."""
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

    async def reserve(
        self, tenant_id: str, request_id: str, tokens: int, lease_ms: float, cap_tokens: int | None
    ) -> ReservationResult:
        """Reserve tenant KV tokens (pending, admit)."""
        raise NotImplementedError

    async def release(self, tenant_id: str, request_id: str) -> int:
        """Release a KV reservation (pending, admit)."""
        raise NotImplementedError

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float) -> bool:
        """Extend a KV reservation's lease (pending, admit)."""
        raise NotImplementedError

    async def claim_expired_pins(self, max_items: int) -> list[str]:
        """Claim expired inter-turn pins (pending, lifecycle)."""
        raise NotImplementedError


class RedisStateStore:
    """Redis-backed store. When Redis fails, buckets are enforced in memory at this replica's share (SI-042)."""

    def __init__(self, client: Redis, cfg: RedisConfig) -> None:
        self._client = client
        self._cfg = cfg
        self._bucket_script = client.register_script(TOKEN_BUCKET_LUA)
        self._fallback = InMemoryStateStore()
        self._degraded = False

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
        try:
            allowed, tokens_left, retry_ms = await self._bucket_script(
                keys=[f"cp:{{{tenant_id}}}:bucket"],
                args=[capacity_units, refill_units_per_s, cost_units, ttl_sec],
            )
        except (RedisError, OSError) as exc:
            if not self._degraded:
                self._degraded = True
                # The type only: messages and tracebacks can carry the host, the URL or credentials.
                logger.warning("redis_degraded", extra={"operation": "try_consume", "error": type(exc).__name__})
            replicas = self._cfg.control_plane_replicas
            return await self._fallback.try_consume(
                tenant_id, cost_units, capacity_units / replicas, refill_units_per_s / replicas, now_ms
            )
        if self._degraded:
            self._degraded = False
            logger.info("redis_recovered")
        return BucketResult(
            allowed=bool(allowed),
            tokens_left=float(tokens_left),
            retry_after_ms=math.inf if retry_ms < 0 else float(retry_ms),
        )

    async def reserve(
        self, tenant_id: str, request_id: str, tokens: int, lease_ms: float, cap_tokens: int | None
    ) -> ReservationResult:
        """Reserve tenant KV tokens (pending, admit)."""
        raise NotImplementedError

    async def release(self, tenant_id: str, request_id: str) -> int:
        """Release a KV reservation (pending, admit)."""
        raise NotImplementedError

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float) -> bool:
        """Extend a KV reservation's lease (pending, admit)."""
        raise NotImplementedError

    async def claim_expired_pins(self, max_items: int) -> list[str]:
        """Claim expired inter-turn pins atomically (pending, lifecycle)."""
        raise NotImplementedError
