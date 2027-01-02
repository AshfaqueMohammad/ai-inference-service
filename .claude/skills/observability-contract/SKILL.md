---
name: observability-contract
description: The canonical llm_cp_* Prometheus metric catalog (names, types, labels, enum values, buckets), rejection reasons/headers, scrape targets, the four mandatory PrometheusRule alerts, Grafana dashboard sections, and the check_contract.py validator. Use when declaring or recording metrics, writing telemetry/metrics.py or token_tracker.py, building k8s/monitoring.yaml (ServiceMonitors, PrometheusRule, Grafana ConfigMap), writing PromQL, or reviewing observability changes.
---

# Observability contract

CLAUDE.md Part 2 §4 and Part 3 §1 define 34 `llm_cp_*` metrics, 13 rejection reasons, 4 scrape targets and 4 alerts. They are mirrored in [metrics_catalog.json](metrics_catalog.json); `scripts/check_contract.py` diffs the repo against it.

## Commands
```bash
python .claude/skills/observability-contract/scripts/check_contract.py --summary            # compact catalog
python .claude/skills/observability-contract/scripts/check_contract.py                      # full check
python .claude/skills/observability-contract/scripts/check_contract.py --allow-missing      # during incremental work
python .claude/skills/observability-contract/scripts/check_contract.py --section alerts --json
python .claude/skills/observability-contract/scripts/check_contract.py --section fakes      # fake stack (CLAUDE.md Part 4)
```
Sections: `code`, `alerts`, `k8s`, `dashboard`, `legacy`, `fakes`. `alerts` and `k8s` read base manifests only (files under `k8s/overlays/` are partial patches); `legacy` and `fakes` also scan overlays, `fakes/` and `dev/`.
Error codes that mean drift (fix immediately): `type_mismatch`, `label_mismatch`, `bucket_mismatch`, `duplicate_metric`, `alert_expr_mismatch`, `alert_for_mismatch`, `alert_severity_mismatch`, `scrape_*_mismatch`, `service_port_mismatch`, `manifest_setting_absent`, `dcgm_field_absent`, `gpu_resource_typo`, `fake_image_outside_dev_overlay`. `missing_*` codes (including `missing_fake_metric` and `missing_fake_dcgm_field`) mean "not implemented yet". `manifest_setting_conditional` is a warning: the vLLM manifests lack `rdma/rdma_shared_device_a`, which is correct only on Ethernet-only clusters where Mooncake runs with `protocol: tcp` (and the connector with `mooncake_protocol: tcp`). The PostToolUse hook runs the drift subset whenever `metrics.py`, `token_tracker.py` or `k8s/monitoring.yaml` changes.

## Declaring metrics (control_plane/telemetry/metrics.py)
```python
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

TTFT_MS_BUCKETS = (15, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000)

@dataclass(frozen=True, slots=True)
class CPMetrics:
    requests_rejected: Counter
    ttft_ms: Histogram
    ...

def build_metrics(registry: CollectorRegistry) -> CPMetrics:
    return CPMetrics(
        requests_rejected=Counter(
            "llm_cp_requests_rejected_total", "Requests rejected by control-plane stage.",
            ("stage", "reason", "tier", "priority_class", "workload_type"), registry=registry,
        ),
        ttft_ms=Histogram(
            "llm_cp_ttft_ms", "Observed time to first token (ms).",
            ("traffic_class", "tier", "priority_class"), buckets=TTFT_MS_BUCKETS, registry=registry,
        ),
        ...
    )
```
- Literal names, label tuples and bucket tuples (module-level constants are fine; the checker resolves them, including `from control_plane.x import CONST`). No wrapper factories that hide the name.
- Token attribution metrics (`llm_cp_prompt_tokens_total`, `llm_cp_prefix_reuse_ratio`, `llm_cp_cache_drift_tokens_total`) live in `token_tracker.py`; everything else in `metrics.py`.
- `llm_cp_cache_drift_tokens_total` has no labels in the spec. Recommended: `("node_id", "direction")` with `direction ∈ {over_predicted, under_predicted}`; record it as an SI entry if adopted.
- One-hot gauges (`llm_cp_gpu_concurrency_limiter_state`, `llm_cp_scaling_recommendation_state`): on every update set the active label to 1.0 **and every other enum value to 0.0**, so PromQL `== 1` and `avg_over_time` are correct.
- `llm_cp_queue_depth` is exported for every `traffic_class` from the start, also at 0: `DisaggregatedHopBottleneck` adds it to `vllm:num_requests_waiting`, and in PromQL a sum with a missing series is empty.
- Gauges for departed nodes/tenants must be removed (`.remove(...)`) when the node leaves or the tenant drops out of the top-N, or they freeze at their last value.
- Label values come from `StrEnum`s whose values equal the catalog strings; `tenant_id`/`agent_id` go through a bounded top-N allowlist with `__other__`.

## Recording semantics
- `llm_cp_requests_outcome_total` must count every request that reaches a terminal control-plane decision exactly once (`completed`, `rejected`, `degraded`), because `PaidAgentSLOBreach` divides by it; client disconnects are excluded (SI-017).
- `llm_cp_worker_failures_total` counts accepted requests that failed on a worker, which have no outcome. `PaidAgentSLOBreach` adds them above and below the line. Hop exports every label set from the start, also at 0, because a sum with a missing series is empty. A 400 from vLLM does not count (SI-066).
- Rejections: one exception handler increments `llm_cp_requests_rejected_total` and `llm_cp_requests_outcome_total{outcome="rejected"}` together, sets `X-CP-Reject-Stage`, `X-CP-Reject-Reason`, `X-CP-Priority-Class`, jittered `Retry-After`, and logs one JSON audit line.
- Histograms observe milliseconds (`_ms`), not seconds. TTFT is measured at the control plane from request arrival (deadline `created_mono_ms`) to the first streamed content token; TPOT = (t_last − t_first)/(n_tokens − 1) for n ≥ 2.
- Counters for "work prevented"/"blocks protected"/"fast-track" increment only when the mechanism changed the outcome (see SI defaults in control-plane-architecture).

## Alerts, scrape targets, dashboards
- Alert expressions, severities and `for: 2m` are verbatim; a ready-to-paste PrometheusRule with all four alerts (including the GPU-limiter clause of `DisaggregatedHopBottleneck`) is in [reference/promql-recipes.md](reference/promql-recipes.md).
- ServiceMonitors: `control-plane:8000/metrics`, `vllm-prefill:8000/metrics`, `vllm-decode:8000/metrics`, `dcgm-exporter:9400/metrics` with `interval: 1s` for DCGM.
- Grafana: one dashboard ConfigMap in `k8s/monitoring.yaml` (label `grafana_dashboard: "1"` for the kube-prometheus-stack sidecar) with rows for each CLAUDE.md section, a Jain's Fairness Index panel, and every catalog metric visualized at least once. PromQL for each panel is in the recipes file.
- Accessibility for dashboards: every panel has a title, description and unit; thresholds use both color and text/markers; use a colorblind-safe palette; don't encode state by color alone in stat panels (add value mappings with text).

## Testing observability without GPUs (CLAUDE.md Part 4)
- Alert unit tests: `promtool test rules dev/prometheus/tests/*.yaml` against rules extracted from `k8s/monitoring.yaml` (never a hand copy), with one firing and one non-firing case per OR-branch of each mandatory alert. Example and label rules: fake-stack → `reference/fake-components.md`.
- The compose and kind stacks run real Prometheus and Grafana over the fake workers, so every panel and alert can be exercised end to end; `/scenario` drives each alert.
- `vllm_exported_metrics` in the catalog lists the vLLM v0.34.0 names, types and labels the control plane and alerts read. `check_contract.py --section fakes` checks the fake worker declares all of them (and that the fake DCGM emits the DCGM fields); `fake-stack/scripts/surface_diff.py` compares a live `/metrics` with the catalog or a recording from a real image.
