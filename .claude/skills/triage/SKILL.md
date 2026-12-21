---
name: triage
description: 'Debugs a failing, slow or stuck inference request hop by hop (client or Open WebUI, Envoy AI Gateway, control-plane admission/queue/router, vLLM prefill, Mooncake KV transfer, vLLM decode) using the x-request-id, the Redis error stream, logs and Prometheus. Use whenever the user reports errors (401, 404, 429, 500, 502, 503, 504), timeouts, cut-off or empty streams, slow first token or slow generation, models missing in Open WebUI, crashing pods, or "it worked yesterday".'
argument-hint: "[x-request-id | symptom]"
---

# Triage a request

Find the failing hop before theorizing. The path is short, every hop leaves evidence keyed by `x-request-id`, and most failures show up in the status code and body.

Input: `$ARGUMENTS`, either a request id or a description of the symptom.

## 1. Reproduce through the full path

Run `python3 scripts/smoke_test.py`. Alternatively, replay the user's request with `curl -sS -D - -H "x-request-id: triage-$(date +%s)" …` against `$GATEWAY_URL`.

Which hop answered tells you where to look:

| What you see | Hop | Look at |
|---|---|---|
| 401 / 403 | gateway auth | SecurityPolicy, the `gateway-api-keys` Secret |
| 404, or model missing from `/v1/models` / Open WebUI | gateway routing | the AIGatewayRoute rule for the model id (`deploy/models.yaml`) |
| plain-text 503 `no healthy upstream` / `upstream connect error` | gateway → control plane | EG `Backend` FQDN and port, control-plane Service and pods, NetworkPolicy |
| stream cut off at about 60 s, or a 504 from Envoy | gateway timeout | AIGatewayRoute `rules[].timeouts` (default 60 s) |
| JSON 429 `rate_limit_exceeded` | admission | tenant limits; expected under load |
| JSON 503 `overloaded` | queue / router | queue deadline, no endpoint with headroom, endpoints not discovered |
| JSON 502 / 504 `upstream_*` | vLLM | the error stream's `phase` field, vLLM logs |
| 200 but slow | latency | step 4 |
| 200 and correct, but PD gives no benefit | KV transfer | step 5 |

## 2. Read the error stream

Start `kubectl port-forward -n inference svc/control-plane 8081:8081` with `run_in_background`, then:

```bash
curl -s "localhost:8081/admin/errors?request_id=<id>" | jq     # or ?limit=20 for the latest
```

If the admin API itself is down, read the stream directly: `kubectl exec -n inference statefulset/redis -- redis-cli XREVRANGE cp:errors + - COUNT 20`. In each record, `phase` names the hop and `endpoint` names the pod.

## 3. Follow the request id through the logs

```bash
kubectl logs -n envoy-gateway-system -l gateway.envoyproxy.io/owning-gateway-name=inference-gw -c envoy --tail=2000 | grep <id>
kubectl logs -n inference -l app.kubernetes.io/name=control-plane --tail=2000 | grep <id>
kubectl logs -n inference -l role=prefill --tail=2000 | grep <id>
kubectl logs -n inference -l role=decode --tail=2000 | grep <id>
```

If pods are crashing, Pending or not Ready, hand the investigation to the `cluster-debugger` agent with the namespace and symptom. It returns a diagnosis without flooding this context.

## 4. Latency: decompose before tuning

TTFT is queue wait + prefill + KV transfer + the first decode step. ITL is decode alone. Pull each term with the queries in `.claude/skills/observability/references/promql.md` (`scripts/promql.sh`).

| Signal | Meaning |
|---|---|
| queue wait p95 high while vLLM waiting ≈ 0 | capacity or admission limits; more replicas, or check that the router counts free endpoints correctly |
| vLLM waiting persistently > 0 | the control plane over-dispatches; late binding is broken |
| prefill time high, prefill GPUs busy | prefill-bound: more prefill, larger `--max-num-batched-tokens`, check prefix-cache hit rate |
| Mooncake transfer time high | transfer-bound (TCP over flannel): fewer bytes per request, co-locate prefill and decode, or RDMA |
| ITL high, KV usage ≈ 1, preemptions | decode memory-bound |
| `nvidia.com/gpucores` < 100 on the pod | HAMi throttles it by design |
| fast server-side but slow at the client | gateway, network, or the client itself (Locust CPU) |

When several signals move together, delegate to the `perf-analyst` agent.

## 5. Check PD (answers correct, but no benefit)

- `vllm:mooncake_bytes_transferred` should be growing.
- The failure and expired counters should stay flat.
- On the decode role, `vllm:request_prefill_time_seconds` should be near zero for long prompts. If it matches the prefill role, decode is recomputing; see the handshake section of `.claude/rules/control-plane.md`.

## 6. Report

State the failing hop, the evidence (quoted log lines, metric values), the root cause, and the fix in the owning layer (with file path), plus how to verify it. If the fix is a config change, offer `/deploy <component>`.
