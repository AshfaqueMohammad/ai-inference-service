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
KEYS[1] = `cp:{tenant}:kvres` (ZSET request_id → lease expiry ms), KEYS[2] = `cp:{tenant}:kvtok` (HASH request_id → tokens).
ARGV[1] = op (`reserve` | `release` | `renew` | `total`), ARGV[2] = request_id, ARGV[3] = tokens, ARGV[4] = lease_ms, ARGV[5] = cap_tokens (−1 = no cap).
Returns `{ok (0|1), total_tokens, affected_tokens}`.
```lua
local t = redis.call('TIME')
local now_ms = tonumber(t[1]) * 1000 + math.floor(tonumber(t[2]) / 1000)
local expired = redis.call('ZRANGEBYSCORE', KEYS[1], '-inf', now_ms)
for _, id in ipairs(expired) do
  redis.call('ZREM', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
end
local function total()
  local sum = 0
  for _, v in ipairs(redis.call('HVALS', KEYS[2])) do sum = sum + tonumber(v) end
  return sum
end
local op, id = ARGV[1], ARGV[2]
if op == 'reserve' then
  local tokens, cap = tonumber(ARGV[3]), tonumber(ARGV[5])
  local current = total()
  if redis.call('HEXISTS', KEYS[2], id) == 1 then return {1, current, 0} end
  if cap >= 0 and current + tokens > cap then return {0, current, 0} end
  redis.call('ZADD', KEYS[1], now_ms + tonumber(ARGV[4]), id)
  redis.call('HSET', KEYS[2], id, tokens)
  return {1, current + tokens, tokens}
elseif op == 'release' then
  local v = redis.call('HGET', KEYS[2], id)
  redis.call('ZREM', KEYS[1], id)
  redis.call('HDEL', KEYS[2], id)
  return {1, total(), tonumber(v or 0)}
elseif op == 'renew' then
  local updated = redis.call('ZADD', KEYS[1], 'XX', 'CH', now_ms + tonumber(ARGV[4]), id)
  return {updated, total(), 0}
end
return {1, total(), #expired}
```
Lease = request deadline + margin; streams renew every few seconds. Expired leases are the self-healing path for crashed control-plane replicas; count them as `leaked_tenant_quota` ghosts prevented.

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
