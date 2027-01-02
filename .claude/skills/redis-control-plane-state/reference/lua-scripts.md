# Lua scripts for control-plane state

All scripts return numbers that may be fractional as strings. Register with `redis.asyncio` `register_script` and call with explicit `keys=[...]`, `args=[...]`.

## Compute-weighted token bucket (guard.py)
KEYS[1] = `cp:{tenant}:bucket`. ARGV: capacity_units, refill_units_per_s, cost_units, ttl_s.
Returns `{allowed (0|1), tokens_left (string), retry_after_ms}`.
```lua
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
elseif rate > 0 then
  retry_ms = math.ceil((cost - tokens) * 1000.0 / rate)
else
  retry_ms = -1
end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now_ms))
redis.call('EXPIRE', KEYS[1], ttl)
return {allowed, tostring(tokens), retry_ms}
```
`cost_units = n_compute_prefill + 4 * max_tokens` (CLAUDE.md). Keep `capacity ≥ max_model_len + 4·max(max_tokens)` or a single large request can never pass; requests with cost > capacity should be rejected up front as `max_context_exceeded`.

## Tenant KV reservation ledger (admit.py)
The script is `TENANT_KV_LUA` in `control_plane/state_store.py` (SI-051); this file keeps no copy, so that the two cannot drift.
- KEYS[1] = `cp:{tenant}:kvres` (ZSET request_id → lease expiry ms), KEYS[2] = `cp:{tenant}:kvtok` (HASH request_id → tokens). Both expire at the tenant's latest lease end.
- ARGV: op (`reserve` | `release` | `renew` | `total`), request_id, tokens, lease_ms, cap_tokens (−1 = no cap), then the ids of releases that Redis has not confirmed yet.
- Every call first drops expired leases and those unconfirmed releases. `reserve` and `release` are idempotent; `renew` extends a lease, never shortens it (`ZADD GT`, Redis ≥ 6.2), and returns 0 when there is no reservation.
- Returns `{ok (0|1), total_tokens, freed_tokens}`.

Lease = request deadline + margin; streams renew every few seconds. Expired leases are the self-healing path for crashed control-plane replicas. They are not counted: `leaked_tenant_quota` counts only requests that the queue evicted or that expired in it (SI-060).

## Pin sweeper claim (lifecycle.py)
KEYS[1] = `cp:pins`. ARGV[1] = max items. Returns the claimed session ids.
```lua
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local ids = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now_ms, 'LIMIT', 0, tonumber(ARGV[1]))
for _, id in ipairs(ids) do redis.call('ZREM', KEYS[1], id) end
return ids
```
For each claimed session: read `cp:pin:{session}` (separate call; different slot), run `AtomicKVEvictor` (index first, then Mooncake free), delete the set, record `llm_cp_kv_evictions_total{layer="mooncake_pool", reason="ttl_expired"}`.
