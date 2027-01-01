# Retry storm

Symptom: request volume rises while completions stay flat or fall; rejections dominate outcomes; the same tenants appear repeatedly.

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert RetryStorm
python .claude/skills/incident-runbooks/scripts/promql.py --recipe outcomes --range 1h
```
1. `outcomes`: rejected ≫ completed for a tier.
2. `rejections_by_stage_reason`: 503 sheds (admit/queue) should carry jittered `Retry-After`; check a sample response's headers. Clients that ignore `Retry-After` will keep hammering.
3. `tenant_compute_top` and `tenant_isolation`: one tenant retrying aggressively should be stopped at guard (`guard_compute_bucket`) before it costs admit or GPU work.
4. Envoy AI Gateway rate limits (token-cost based) should be absorbing abusive tenants upstream; check its metrics and that the Redis it uses is healthy.

## Mitigate
1. Confirm full-jitter Retry-After is present and scaled by class and Ψ; if headers are missing or fixed, that is a bug (synchronized retries).
2. Tighten the offending tenant's limits at the gateway/guard (configuration change, approval required).
3. Capacity only helps after the feedback loop is broken.
