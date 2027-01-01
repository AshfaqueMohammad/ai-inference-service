---
name: redis-control-plane-state
user-invocable: false
description: Redis usage for shared control-plane state - compute-weighted per-tenant token buckets (Lua with server TIME), tenant KV reservations with self-healing leases, the inter-turn pin registry and sweeper claims, key naming with cluster hash tags, timeouts and fail policy, deployment settings (noeviction, separate from the Envoy rate-limit Redis) and testing with fakeredis. Use when implementing guard.py buckets, admit.py tenant KV ledger, pin/TTL sweeps, or k8s/redis.yaml.
---

# Redis for control-plane state

## What lives where
| State | Store | Why |
|---|---|---|
| Compute token buckets (guard) | Redis Lua script | shared across control-plane replicas; atomic read-refill-consume |
| Tenant KV reservations (admit) | Redis ZSET + HASH per tenant | survives CP restarts; leases self-heal leaked reservations |
| Admitted sessions (admit) | Redis key per session, with expiry | a claimed later turn is checked against them (SI-054) |
| Inter-turn pin registry | Redis ZSET `score = expiry_ms` | sweeper finds expired pins in O(log n) |
| `GlobalBlockIndex` | **in-process only** | per-request hot path; rebuilt from vLLM KV events |
| Envoy global rate limits | **separate** Redis owned by Envoy Gateway | different eviction policy and blast radius |

## Keys
- `cp:{<tenant>}:bucket` (HASH tokens, ts), `cp:{<tenant>}:kvres` (ZSET request_id → lease expiry ms), `cp:{<tenant>}:kvtok` (HASH request_id → tokens), `cp:{<tenant>}:session:<digest>` (admitted session, expires after `admit.session_ttl_sec` idle, SI-054), `cp:pins` (ZSET session_id → expiry ms), `cp:pin:{<session>}` (SET of block hashes).
- The `{...}` hash tag keeps a tenant's keys in one cluster slot so multi-key Lua scripts are legal on Redis Cluster.

## Scripts and semantics
Full scripts with argument contracts: [reference/lua-scripts.md](reference/lua-scripts.md).
- Token bucket uses `redis.call('TIME')` (Redis ≥ 7 replicates script effects, so time-then-write is allowed), refills continuously, returns `{allowed, tokens_left, retry_after_ms}` with numbers as strings (Lua floats truncate to integers in replies).
- Reservations: `reserve` purges expired leases first, then sums active tokens; `release` is idempotent (returns 0 if already released); `renew` extends long-running streams. Every exit path (completion, 499, queue eviction, deadline expiry, pre-decode abort) calls `release` exactly once and increments `llm_cp_ghost_entries_prevented_total{ghost_type="leaked_tenant_quota"}` for evictions/expiries.
- Pin sweeper claims expired pins atomically (`ZRANGEBYSCORE` + `ZREM` inside one script), so two control-plane replicas never process the same pin.

## Client usage
- `redis.asyncio.Redis.from_url(cfg.redis.url, socket_timeout=0.05, socket_connect_timeout=0.2, health_check_interval=10)`; register scripts once with `register_script` (EVALSHA with automatic reload).
- Never block the request path on Redis: 50 ms timeouts. Fail policy on Redis errors: guard falls back to a per-replica in-memory bucket sized `capacity / n_replicas` and logs `redis_degraded`; the KV ledger falls back to its in-memory mirror, and reservations taken during the outage stay there (SI-051); neither silently admits unlimited traffic. After a failure the store skips Redis for `redis.retry_interval_ms`, so a hung Redis costs one wait per interval.
- Hide Redis behind a `StateStore` protocol (`try_consume`, `refund`, `reserve`, `release`, `renew`, `reserved_tokens`, `record_session`, `session_known`, `claim_expired_pins`) with an in-memory implementation for unit tests.

## Deployment (k8s/redis.yaml)
- `maxmemory-policy noeviction` (evicting a bucket or reservation would silently change admission), `appendonly yes` if reservations must survive Redis restarts, a password from a Secret, a NetworkPolicy allowing only the control plane, resources sized for (tenants × keys).
- Dangerous commands (`FLUSHALL`, `FLUSHDB`, `KEYS`, `CONFIG SET`) are blocked by the guard hook; inspect with `redis-cli --scan --pattern 'cp:*'` (asks for permission).

## Testing
`fakeredis.FakeAsyncRedis()` with the `[lua]` extra runs these scripts unchanged. `TIME` is real wall-clock time there, so keep the refill/lease math mirrored in a pure Python helper tested with `FakeClock`, and limit Redis-level tests to behavior (consume/reject, idempotent release, lease expiry with a 1 ms lease, exactly-once claims).

Per test tier (CLAUDE.md Part 4): Tier 0–1 use fakeredis or the in-memory `StateStore`; the compose stack runs a real pinned `redis:7.x` with `--maxmemory-policy noeviction`, separate from any gateway rate-limit Redis; kind uses `k8s/redis.yaml` unchanged. Exercise the fail-open/fail-closed policy by pausing the container (`docker compose -f dev/docker-compose.yaml pause redis`) during a scenario, never by flushing data.
