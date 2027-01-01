---
name: envoy-ai-gateway
user-invocable: false
description: How Envoy AI Gateway (docs now branded Agent Router) fronts the control plane - AIGatewayRoute to the OpenAI-compatible control-plane Service, trusted tenant/tier header stamping and stripping, usage-based token rate limiting with llmRequestCosts and BackendTrafficPolicy (Redis-backed, charged after the response), per-tenant limits via limit.fromMetadata, SSE timeouts and no retries on 429/503. Use when writing k8s/gateway.yaml, changing tenant identity or coarse token budgets, or debugging gateway-level 429s.
---

# Envoy AI Gateway in front of the control plane

## Division of responsibility
| Concern | Gateway | Control plane |
|---|---|---|
| AuthN, tenant identity | yes (JWT/API key → `x-tenant-id`, `x-tier`) | trusts these headers only from the gateway |
| Token budget | coarse per-tenant/model budget, charged **after** the response from real usage | compute-weighted bucket charged **before** work (`n_compute_prefill + 4·max_tokens`) |
| Request count (RPM) | per-tenant limit, the only one in the stack (SI-047) | none |
| Routing to GPUs | none: one backend, the control-plane Service | sole authority for (Prefill, Decode) placement |
| Retries | **disabled** for 429/503 (the control plane sends jittered Retry-After) | never retries sheds itself |

Do not point gateway routes, InferencePools or endpoint pickers at vLLM pods directly; that bypasses admission, KV protection and metrics.

## Route to the control plane
- `AIGatewayRoute` (`aigateway.envoyproxy.io`) → `AIServiceBackend` with `schema: {name: OpenAI}` → Envoy Gateway `Backend`/Service `control-plane.llm-control:8000`. Check served API versions with `kubectl api-resources | grep -i aigateway` before writing YAML (v1alpha1 → v1beta1 migrations happen).
- The AI Gateway filter sets `x-ai-eg-model` from the request body; use it in rate-limit selectors.
- Streaming: raise route/backend request timeouts well above the longest generation (or disable the request timeout and rely on stream idle timeouts); keep idle timeouts above the slowest inter-token gap.

## Tenant identity
- Authenticate with an Envoy Gateway `SecurityPolicy` (JWT with `claimToHeaders`, or ext_authz) and derive `x-tenant-id` / `x-tier` from verified claims.
- Strip client-supplied `x-tenant-id`, `x-tier`, `x-traffic-class` before auth runs (e.g. ClientTrafficPolicy early request header removal; verify the field name for the installed Envoy Gateway version) so a client can never pick its own tier.

## Usage-based token limits
```yaml
# AIGatewayRoute.spec
llmRequestCosts:
  - {metadataKey: llm_input_token, type: InputToken}
  - {metadataKey: llm_cached_input_token, type: CachedInputToken}
  - {metadataKey: llm_output_token, type: OutputToken}
  - {metadataKey: llm_total_token, type: TotalToken}
  - metadataKey: llm_compute_cost          # mirror of the control plane's compute weighting
    type: CEL
    cel: "(input_tokens - cached_input_tokens) + output_tokens * 4"
---
apiVersion: gateway.envoyproxy.io/v1alpha1
kind: BackendTrafficPolicy
metadata: {name: tenant-token-budget, namespace: envoy-gateway-system}
spec:
  targetRefs: [{group: gateway.networking.k8s.io, kind: Gateway, name: envoy-ai-gateway}]
  rateLimit:
    type: Global
    global:
      rules:
        - clientSelectors:
            - headers:
                - {name: x-tenant-id, type: Distinct}
                - {name: x-tier, type: Exact, value: free}
          limit: {requests: 2000000, unit: Hour}        # tokens/hour for each free tenant
          cost:
            request: {from: Number, number: 0}          # charge tokens, not requests
            response: {from: Metadata, metadata: {namespace: io.envoy.ai_gateway, key: llm_total_token}}
```
- Usage is charged when the response completes; an admitted stream is never cut off, so a tenant can overshoot once and is then limited until the window frees up. The control plane's pre-charged compute bucket covers that gap.
- Requests per minute: add a second rule per tier with the same selectors, `unit: Minute` and no `cost` block, so each request counts as 1.
- One rule per tier (paid/free) or per-tenant limits from dynamic metadata with `limit.fromMetadata` (requires a recent Envoy Gateway; older releases silently ignore it and keep the static limit). A `requests_per_unit: 0` from metadata suspends the tenant; never emit 0 as a default.
- Global rate limiting needs Envoy Gateway installed with rate limiting enabled and its own Redis. Keep it separate from the control-plane Redis (different eviction policy and blast radius).
- `GatewayConfig` (`aigateway.envoyproxy.io/v1beta1`) `globalLLMRequestCosts` defines cost keys gateway-wide instead of per route.

## Checks
- Gateway 429s show up in Envoy access logs/metrics, not in `llm_cp_requests_rejected_total`; dashboards should show both to explain tenant-visible errors.
- A request reaching the control plane without `x-tenant-id` is a gateway misconfiguration: reject with 400 `invalid_payload` and alert, don't default to a tenant.

## Testing without a cluster (CLAUDE.md Part 4)
- Control-plane tests set the trusted headers directly; they never depend on the gateway.
- Docker compose (Tier 2) uses the `fakes/gateway` shim on port 1975: API key → `x-tenant-id`/`x-tier`, client-supplied copies stripped, SSE streamed unbuffered, no retries, optional post-charged token budget. `aigw run` (Linux/macOS, or the `envoyproxy/ai-gateway-cli` image on Windows; port 1975, admin 1064) validates routing and header config but not rate limiting, which needs Kubernetes.
- kind (Tier 3) runs the real Envoy Gateway + Envoy AI Gateway with this route, the `BackendTrafficPolicy` and its own rate-limit Redis. Test header strip/stamp, 401 on unknown keys, 429 only after the post-response charge exhausts the budget, no retry on 503, first SSE byte not delayed, long streams not cut by timeouts. `envoyproxy/ai-gateway-testupstream` can stand in for the control plane when testing gateway config alone. Details: fake-stack → `reference/fake-components.md`.
