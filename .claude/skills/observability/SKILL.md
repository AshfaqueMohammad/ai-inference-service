---
name: observability
description: 'Instruments and visualizes the inference stack: control-plane metrics, ServiceMonitors/PodMonitors, Grafana dashboards as code, PrometheusRule alerts and KEDA trigger queries, using the project''s metric names and PromQL library. Use when adding or renaming a metric, exposing a component to Prometheus, building or fixing a dashboard panel, writing alerts, choosing autoscaling signals, or when a panel or query shows no data.'
---

# Observability

Prometheus (kube-prometheus-stack release `kps` in `monitoring`) scrapes every hop, Grafana reads from it, and KEDA scales from it. Ready-made queries are in [references/promql.md](references/promql.md); run them with `scripts/promql.sh '<query>'`.

## Sources

| Component | Endpoint | Scraped by | Series |
|---|---|---|---|
| vLLM prefill/decode | `:8000/metrics` | PodMonitor (`podTargetLabels: [role, model]`) | `vllm:*`, `vllm:mooncake_*` |
| control plane | `:8081/metrics` | ServiceMonitor | `cp_*` |
| Envoy proxies | admin `/stats/prometheus`, plus the ext_proc metrics port | PodMonitor in `envoy-gateway-system` | `envoy_*`, `gen_ai_*` |
| Redis | `redis_exporter` | ServiceMonitor | `redis_*` |
| GPUs | dcgm-exporter DaemonSet | ServiceMonitor | `DCGM_FI_*` |
| cluster | kube-state-metrics, node-exporter (bundled in kps) | built in | `kube_*`, `node_*` |

Every monitor and rule needs the label `release: kps`.

## Adding a control-plane metric

- Define it only in `control_plane/metrics.py`.
  - Names follow `cp_<noun>_<unit>`, and counters end in `_total`.
  - Latency histograms are in seconds, with buckets up to at least 600 s.
- Labels come from the allowed set: `model`, `role`, `phase`, `outcome`, `reason`, plus `tenant` only while tenants are a small fixed set. A label with unbounded values (request id, user, prompt hash) can take Prometheus down.
- Add the metric to the list in `.claude/rules/control-plane.md`. If a dashboard or KEDA uses it, add it to `references/promql.md` too.

## Dashboards as code

- **Storage**: JSON in `deploy/monitoring/dashboards/<name>.json`, rendered by the monitoring chart into one ConfigMap each, labelled `grafana_dashboard: "1"`.
- **Variables**: use a `${datasource}` variable instead of a hardcoded datasource uid, and add `model` and `role` template variables.
- **Starter set**, one dashboard per question:

| Dashboard | Panels |
|---|---|
| Inference overview | RPS; TTFT, ITL and E2E p50/p95; tokens/s; outcomes; shed rate |
| Control plane | queue depth and wait, admission rejections, errors by phase, in-flight per endpoint |
| vLLM engines | running/waiting, KV usage, prefix-cache hit rate, preemptions, by pod and role |
| PD transfer | Mooncake bytes/s, transfer p95, failures, decode-side prefill time |
| GPU / HAMi | DCGM utilization, memory and power per GPU; pods per GPU |
| Gateway | Envoy 4xx/5xx, upstream latency, `gen_ai` token usage |

- **UI edits**: if a dashboard was edited in the UI, export it through the Grafana API (`/api/dashboards/uid/<uid>`, with `kubectl port-forward svc/kps-grafana` running in the background). Strip `id` and `version`, then commit it. Otherwise the next deploy or `/gpu-down` loses it.

## Alerts (PrometheusRule)

Worth having from day one:

- Mooncake transfer failures or expired requests above 0
- `vllm:num_requests_waiting` above 0 for 5 minutes (router over-dispatching)
- error rate by `phase` above target
- queue-wait p95 above target
- `redis_evicted_keys_total` increasing
- **cost**: the GPU cluster has served no requests for 2 hours ("consider /gpu-down")

## KEDA trigger queries

- Return one number even when idle by wrapping with `sum(...) or vector(0)`.
- Use rate windows of at least 1 minute.
- KEDA divides the value by `threshold` to get desired replicas, so the threshold is per replica.
- Test the query with `scripts/promql.sh` before committing it.

## "No data" checklist

1. **Is the target up?** Run `scripts/promql.sh 'up{namespace="inference"}'`. If the target is missing, the monitor isn't selected: check the `release: kps` label, the namespaceSelector, and whether the port *name* matches.
2. **Does the metric exist in this version?** Run `scripts/promql.sh 'count by (__name__) ({__name__=~"vllm:.*"})'`. vLLM renames metrics between releases.
3. **Do the labels match the panel's filters?** vLLM series carry `model_name`, while `cp_*` series carry `model`.
4. **Is the rate window long enough?** A window shorter than twice the scrape interval returns nothing.
