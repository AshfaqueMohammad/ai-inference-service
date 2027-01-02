#!/usr/bin/env python3
"""Read-only Prometheus query helper for incident triage and tuning.

Examples:
  python .claude/skills/incident-runbooks/scripts/promql.py 'sum by (stage) (rate(llm_cp_requests_rejected_total[5m]))'
  python .claude/skills/incident-runbooks/scripts/promql.py --recipe p99_spread_ttft --range 30m --step 1m
  python .claude/skills/incident-runbooks/scripts/promql.py --alert VLLMDecodeKVThrashing
  python .claude/skills/incident-runbooks/scripts/promql.py --firing
  python .claude/skills/incident-runbooks/scripts/promql.py --list

Prometheus URL: --url, else $PROMETHEUS_URL, else http://localhost:9090.
Bearer token (optional): $PROMETHEUS_BEARER_TOKEN. Only GET requests to the query APIs are made.
Exit codes: 0 ok, 1 query error, 2 connection/usage error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass

RECIPES: dict[str, tuple[str, str]] = {
    # PaidAgentSLOBreach
    "paid_error_ratio": (
        '((sum(rate(llm_cp_requests_rejected_total{tier="paid", stage!="guard"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m]))) / clamp_min((sum(rate(llm_cp_requests_outcome_total{tier="paid"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m])), 0.001)',
        "Share of Paid requests rejected after guard or failed by a worker (alert > 0.01)",
    ),
    "worker_failures_by_role": (
        "sum by (node_role, tier) (rate(llm_cp_worker_failures_total[5m]))",
        "Accepted requests per second that failed on a worker, by role and tier",
    ),
    "paid_interactive_p99_ttft": (
        'histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class="interactive", tier="paid"}[2m])))',
        "Interactive Paid P99 TTFT ms (alert > 500)",
    ),
    "paid_rejections_by_stage_reason": (
        'sum by (stage, reason, priority_class) (rate(llm_cp_requests_rejected_total{tier="paid"}[5m]))',
        "Paid rejections per second by stage/reason/class",
    ),
    "p99_ttft_by_class": (
        "histogram_quantile(0.99, sum by (le, traffic_class, tier) (rate(llm_cp_ttft_ms_bucket[5m])))",
        "P99 TTFT ms by traffic_class and tier",
    ),
    "p99_spread_ttft": (
        'histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class!="interactive"}[5m]))) - histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class="interactive"}[5m])))',
        "TTFT p99_spread ms (non-interactive minus interactive)",
    ),
    "p99_queue_wait_by_class": (
        "histogram_quantile(0.99, sum by (le, traffic_class) (rate(llm_cp_queue_wait_ms_bucket[5m])))",
        "P99 queue wait ms by traffic_class",
    ),
    "fasttrack_by_mechanism": (
        "sum by (mechanism) (rate(llm_cp_interactive_fasttrack_total[5m]))",
        "Interactive fast-track actions per second",
    ),
    # VLLMDecodeKVThrashing
    "decode_preemptions_by_instance": (
        "sum by (instance) (rate(vllm:num_preemptions_total[1m]))",
        "vLLM preemptions per second (alert > 0.5)",
    ),
    "protected_hbm_ratio": (
        "avg by (node_role) (llm_cp_kv_protected_hbm_ratio)",
        "Protected P0/P1 KV share of HBM (alert decode > 0.88)",
    ),
    "kv_usage_by_instance": (
        "max by (instance) (vllm:kv_cache_usage_perc)",
        "vLLM KV cache usage per worker (0-1)",
    ),
    "kv_protection_by_mechanism": (
        "sum by (mechanism) (rate(llm_cp_kv_blocks_protected_total[5m]))",
        "KV blocks protected per second by mechanism",
    ),
    "kv_evictions": (
        "sum by (layer, reason) (rate(llm_cp_kv_evictions_total[5m]))",
        "KV evictions per second by layer/reason",
    ),
    "dram_active_by_gpu": (
        "topk(16, DCGM_FI_PROF_DRAM_ACTIVE)",
        "DCGM HBM bandwidth activity (top 16 GPUs)",
    ),
    # ControlPlaneGhostCacheDrift
    "ghost_drift_ratio": (
        "(sum(rate(llm_cp_ghost_index_drift_total[5m])) + sum(rate(llm_cp_wasted_prefill_tokens_total[5m]))) / clamp_min(sum(rate(vllm:prompt_tokens_total[5m])), 1)",
        "Ghost drift + wasted prefill over prompt tokens (alert > 0.05)",
    ),
    "ghost_drift_by_node": (
        "topk(10, sum by (node_id, ghost_type) (rate(llm_cp_ghost_index_drift_total[5m])))",
        "Ghost index drift per node",
    ),
    "wasted_vs_saved_prefill": (
        'label_replace(sum(rate(llm_cp_wasted_prefill_tokens_total[5m])), "kind", "wasted", "", "") or label_replace(sum(rate(llm_cp_saved_prefill_tokens_total[5m])), "kind", "saved", "", "")',
        "Wasted vs saved prefill tokens per second",
    ),
    "cache_drift_ratio": (
        'sum(rate(llm_cp_cache_drift_tokens_total[5m])) / clamp_min(sum(rate(vllm:prefix_cache_hits_total{job=~".*prefill.*"}[5m])), 1)',
        "Predicted-vs-actual shared_hbm drift ratio",
    ),
    "vllm_prefix_hit_rate": (
        "sum by (instance) (rate(vllm:prefix_cache_hits_total[5m])) / clamp_min(sum by (instance) (rate(vllm:prefix_cache_queries_total[5m])), 1)",
        "vLLM ground-truth prefix hit rate per worker",
    ),
    "ghosts_prevented": (
        "sum by (ghost_type, reason) (rate(llm_cp_ghost_entries_prevented_total[5m]))",
        "Ghost entries prevented per second",
    ),
    # DisaggregatedHopBottleneck
    "rdma_p99": (
        "histogram_quantile(0.99, sum by (le) (rate(llm_cp_kv_transfer_latency_ms_bucket[2m])))",
        "P99 KV transfer latency ms (alert > 150)",
    ),
    "rdma_p99_by_link": (
        "topk(10, histogram_quantile(0.99, sum by (le, source_node, target_node) (rate(llm_cp_kv_transfer_latency_ms_bucket[5m]))))",
        "Worst P99 KV transfer links ms",
    ),
    "kv_or_rdma_bound_fraction": (
        'count(max by (node_id) (llm_cp_gpu_concurrency_limiter_state{bottleneck=~"kv_hbm_capacity|interconnect_rdma_bw"}) == 1) / count(count by (node_id) (llm_cp_gpu_concurrency_limiter_state))',
        "Fraction of GPU nodes KV- or RDMA-bound (alert > 0.8)",
    ),
    "requests_waiting": (
        "sum(vllm:num_requests_waiting) + sum(llm_cp_queue_depth)",
        "Requests waiting in vLLM and in the control plane (alert > 20)",
    ),
    "queue_depth": (
        "sum by (traffic_class) (llm_cp_queue_depth)",
        "Requests waiting in the control plane by traffic_class",
    ),
    "limiter_state": (
        "llm_cp_gpu_concurrency_limiter_state == 1",
        "Active limiter per GPU node",
    ),
    "hop_mix": (
        "sum by (hop_type) (rate(llm_cp_hop_decisions_total[5m]))",
        "Hop decisions per second by type",
    ),
    "zero_copy_ratio": (
        'sum(rate(llm_cp_kv_blocks_skipped_copy_total{reason!="aborted_pre_hop"}[5m])) / clamp_min(sum(rate(llm_cp_kv_blocks_skipped_copy_total{reason!="aborted_pre_hop"}[5m])) + sum(rate(llm_cp_kv_blocks_transferred_total[5m])), 1)',
        "Share of hop KV blocks not copied",
    ),
    # Capacity / scaling
    "pool_pressure": ("llm_cp_pool_pressure_index", "Pool pressure index (scale threshold 0.93)"),
    "marginal_slo_gain": ("llm_cp_pool_marginal_slo_gain_ms", "Marginal SLO gain ms for +1 replica"),
    "scaling_recommendation": ("llm_cp_scaling_recommendation_state == 1", "Active scaling recommendation"),
    "sm_dram_by_role_hint": (
        'label_replace(avg(DCGM_FI_PROF_SM_ACTIVE), "signal", "sm_active", "", "") or label_replace(avg(DCGM_FI_PROF_DRAM_ACTIVE), "signal", "dram_active", "", "")',
        "Cluster-average SM and DRAM activity (target 0.90-0.95)",
    ),
    "admit_unmet_demand": (
        'sum by (reason) (rate(llm_cp_requests_rejected_total{stage="admit"}[5m]))',
        "Admit shedding per second by reason (hidden unmet demand)",
    ),
    # Placement / warm / retry storms
    "rejections_by_stage_reason": (
        "sum by (stage, reason, tier) (rate(llm_cp_requests_rejected_total[5m]))",
        "All rejections per second by stage/reason/tier",
    ),
    "no_warm_workers": (
        'sum(rate(llm_cp_requests_rejected_total{stage="place", reason="no_warm_workers"}[5m]))',
        "no_warm_workers rejections per second",
    ),
    "outcomes": (
        "sum by (outcome, tier) (rate(llm_cp_requests_outcome_total[5m]))",
        "Request outcomes per second",
    ),
    "tenant_compute_top": (
        "topk(10, sum by (tenant_id, tier) (rate(llm_cp_tenant_compute_tokens_total[5m])))",
        "Top tenants by compute tokens per second",
    ),
    "tenant_kv_share_top": (
        "topk(10, max by (tenant_id, tier) (llm_cp_tenant_kv_share_ratio))",
        "Top tenants by KV share (caps 0.15 paid / 0.05 free)",
    ),
    "tenant_isolation": (
        "sum by (gate, tier) (rate(llm_cp_tenant_isolated_total[5m]))",
        "Tenant isolation actions per second by gate",
    ),
    "timeout_work_prevented": (
        "sum by (gate, reason) (rate(llm_cp_timeout_work_prevented_total[5m]))",
        "Zombie work prevented per second by gate/reason",
    ),
    "vllm_aborts": (
        'sum by (instance) (rate(vllm:request_success_total{finished_reason="abort"}[5m]))',
        "vLLM aborted requests per second",
    ),
    "scrape_health": (
        'up{job=~".*(control-plane|vllm|dcgm|mooncake).*"}',
        "Scrape target health (1 = up)",
    ),
}

ALERT_RECIPES: dict[str, list[str]] = {
    "PaidAgentSLOBreach": [
        "paid_error_ratio",
        "worker_failures_by_role",
        "paid_interactive_p99_ttft",
        "paid_rejections_by_stage_reason",
        "p99_ttft_by_class",
        "p99_queue_wait_by_class",
        "fasttrack_by_mechanism",
        "pool_pressure",
    ],
    "VLLMDecodeKVThrashing": [
        "decode_preemptions_by_instance",
        "protected_hbm_ratio",
        "kv_usage_by_instance",
        "kv_protection_by_mechanism",
        "kv_evictions",
        "tenant_kv_share_top",
    ],
    "ControlPlaneGhostCacheDrift": [
        "ghost_drift_ratio",
        "ghost_drift_by_node",
        "wasted_vs_saved_prefill",
        "cache_drift_ratio",
        "vllm_prefix_hit_rate",
        "timeout_work_prevented",
    ],
    "DisaggregatedHopBottleneck": [
        "rdma_p99",
        "rdma_p99_by_link",
        "kv_or_rdma_bound_fraction",
        "requests_waiting",
        "queue_depth",
        "limiter_state",
        "hop_mix",
        "zero_copy_ratio",
        "scaling_recommendation",
    ],
    "NoWarmWorkers": ["no_warm_workers", "scrape_health", "rejections_by_stage_reason"],
    "RetryStorm": ["outcomes", "rejections_by_stage_reason", "tenant_compute_top", "tenant_isolation"],
    "SilentKVRecompute": ["vllm_prefix_hit_rate", "cache_drift_ratio", "kv_evictions", "ghost_drift_by_node"],
}

_DURATION = re.compile(r"^(\d+(?:\.\d+)?)(ms|s|m|h|d)$")
_UNIT_SECONDS = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}


def parse_duration(text: str) -> float:
    match = _DURATION.match(text.strip())
    if not match:
        raise argparse.ArgumentTypeError(f"invalid duration {text!r} (use e.g. 90s, 30m, 2h)")
    return float(match.group(1)) * _UNIT_SECONDS[match.group(2)]


class PromClient:
    def __init__(self, base_url: str, timeout: float, ca_file: str | None) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.context = ssl.create_default_context(cafile=ca_file) if ca_file else None
        self.token = os.environ.get("PROMETHEUS_BEARER_TOKEN")

    def get(self, path: str, params: dict[str, str]) -> Any:
        url = f"{self.base_url}{path}"
        if params:
            url += "?" + urllib.parse.urlencode(params)
        request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        if self.token:
            request.add_header("Authorization", f"Bearer {self.token}")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self.context) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            try:
                detail = json.loads(body).get("error", body)
            except json.JSONDecodeError:
                detail = body[:500]
            raise QueryError(f"HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ConnectError(
                f"cannot reach Prometheus at {self.base_url} ({exc}). Set --url or PROMETHEUS_URL, "
                "or port-forward the Prometheus service (kubectl port-forward asks for approval)."
            ) from exc
        if payload.get("status") != "success":
            raise QueryError(payload.get("error", "unknown Prometheus error"))
        return payload.get("data")


class QueryError(Exception):
    pass


class ConnectError(Exception):
    pass


def fmt_labels(metric: dict[str, str]) -> str:
    items = [f'{k}="{v}"' for k, v in sorted(metric.items()) if k != "__name__"]
    name = metric.get("__name__", "")
    return f"{name}{{{', '.join(items)}}}" if items else (name or "{}")


def fmt_value(raw: str | float) -> str:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return str(raw)
    if math.isnan(value):
        return "NaN"
    if math.isinf(value):
        return "+Inf" if value > 0 else "-Inf"
    if value == 0:
        return "0"
    if abs(value) >= 1e6 or abs(value) < 1e-3:
        return f"{value:.4g}"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def as_float(raw: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float("nan")
    return value


def sort_key(value: float) -> float:
    return -value if not math.isnan(value) else float("inf")


def render_instant(data: dict[str, Any], limit: int) -> list[str]:
    result_type = data.get("resultType")
    result = data.get("result")
    if result_type == "scalar" or result_type == "string":
        return [f"{result_type}: {fmt_value(result[1])}"]
    if result_type == "matrix":
        return render_range(data, limit)
    rows = [(fmt_labels(s.get("metric", {})), as_float(s["value"][1]), s["value"][1]) for s in result or []]
    if not rows:
        return ["(no data: empty vector; the metric may not be exported yet or the selector matches nothing)"]
    rows.sort(key=lambda r: sort_key(r[1]))
    width = min(max(len(r[0]) for r in rows), 110)
    lines = [f"{label:<{width}}  {fmt_value(raw)}" for label, _, raw in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more series (use --limit)")
    return lines


def render_range(data: dict[str, Any], limit: int) -> list[str]:
    series = data.get("result") or []
    if not series:
        return ["(no data in range)"]
    rows = []
    for s in series:
        values = [as_float(v[1]) for v in s.get("values", [])]
        finite = [v for v in values if not math.isnan(v) and not math.isinf(v)]
        if not finite:
            rows.append((fmt_labels(s.get("metric", {})), float("nan"), float("nan"), float("nan"), float("nan"), len(values)))
            continue
        rows.append(
            (
                fmt_labels(s.get("metric", {})),
                min(finite),
                sum(finite) / len(finite),
                max(finite),
                finite[-1],
                len(values),
            )
        )
    rows.sort(key=lambda r: sort_key(r[3]))
    width = min(max(len(r[0]) for r in rows), 90)
    header = f"{'series':<{width}}  {'min':>10} {'avg':>10} {'max':>10} {'last':>10} {'points':>6}"
    lines = [header, "-" * len(header)]
    for label, lo, avg, hi, last, n in rows[:limit]:
        lines.append(
            f"{label:<{width}}  {fmt_value(lo):>10} {fmt_value(avg):>10} {fmt_value(hi):>10} {fmt_value(last):>10} {n:>6}"
        )
    if len(rows) > limit:
        lines.append(f"... {len(rows) - limit} more series (use --limit)")
    return lines


def run_query(client: PromClient, expr: str, args: argparse.Namespace) -> dict[str, Any]:
    if args.range:
        end = time.time()
        start = end - args.range
        step = args.step or max(15.0, args.range / 120)
        data = client.get(
            "/api/v1/query_range",
            {"query": expr, "start": f"{start:.3f}", "end": f"{end:.3f}", "step": f"{step:g}"},
        )
    else:
        params = {"query": expr}
        if args.time:
            params["time"] = args.time
        data = client.get("/api/v1/query", params)
    return data


def show_firing(client: PromClient, as_json: bool) -> int:
    data = client.get("/api/v1/alerts", {})
    alerts = data.get("alerts", []) if isinstance(data, dict) else []
    if as_json:
        print(json.dumps(alerts, indent=2))
        return 0
    if not alerts:
        print("No active alerts.")
        return 0
    for alert in sorted(alerts, key=lambda a: (a.get("state", ""), a.get("labels", {}).get("alertname", ""))):
        labels = alert.get("labels", {})
        name = labels.get("alertname", "?")
        severity = labels.get("severity", "-")
        since = alert.get("activeAt", "")
        extra = {k: v for k, v in labels.items() if k not in {"alertname", "severity"}}
        print(f"[{alert.get('state', '?'):>8}] {name} severity={severity} since={since} {extra or ''}".rstrip())
        summary = alert.get("annotations", {}).get("summary")
        if summary:
            print(f"           {summary}")
        if name in ALERT_RECIPES:
            print(f"           triage: promql.py --alert {name}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Read-only Prometheus query helper (see module docstring).")
    parser.add_argument("expr", nargs="?", help="PromQL expression")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--recipe", choices=sorted(RECIPES), help="run a named query")
    group.add_argument("--alert", choices=sorted(ALERT_RECIPES), help="run every triage query for an alert")
    group.add_argument("--firing", action="store_true", help="list pending/firing alerts")
    group.add_argument("--list", action="store_true", help="list recipes and alert bundles")
    parser.add_argument("--url", help="Prometheus base URL (default $PROMETHEUS_URL or http://localhost:9090)")
    parser.add_argument("--range", type=parse_duration, help="range query lookback, e.g. 30m (prints min/avg/max/last)")
    parser.add_argument("--step", type=parse_duration, help="range step, e.g. 30s (default range/120, min 15s)")
    parser.add_argument("--time", help="evaluation timestamp for instant queries (RFC3339 or unix)")
    parser.add_argument("--limit", type=int, default=25, help="max series to print (default 25)")
    parser.add_argument("--timeout", type=float, default=15.0, help="HTTP timeout seconds (default 15)")
    parser.add_argument("--ca-file", help="CA bundle for TLS Prometheus endpoints")
    parser.add_argument("--json", action="store_true", help="print raw API data as JSON")
    args = parser.parse_args(argv)

    if args.list:
        width = max(len(k) for k in RECIPES)
        for name in sorted(RECIPES):
            print(f"{name:<{width}}  {RECIPES[name][1]}")
        print()
        for alert, names in ALERT_RECIPES.items():
            print(f"--alert {alert}: {', '.join(names)}")
        return 0

    if not (args.expr or args.recipe or args.alert or args.firing):
        parser.error("give a PromQL expression or one of --recipe/--alert/--firing/--list")
    if args.expr and (args.recipe or args.alert or args.firing):
        parser.error("give either a PromQL expression or a --recipe/--alert/--firing option, not both")

    base_url = args.url or os.environ.get("PROMETHEUS_URL") or "http://localhost:9090"
    client = PromClient(base_url, args.timeout, args.ca_file)

    try:
        if args.firing:
            return show_firing(client, args.json)
        if args.expr:
            jobs = [("query", args.expr, "")]
        elif args.recipe:
            expr, desc = RECIPES[args.recipe]
            jobs = [(args.recipe, expr, desc)]
        else:
            jobs = [(name, RECIPES[name][0], RECIPES[name][1]) for name in ALERT_RECIPES[args.alert]]

        status = 0
        collected: dict[str, Any] = {}
        for name, expr, desc in jobs:
            try:
                data = run_query(client, expr, args)
            except QueryError as exc:
                status = 1
                if args.json:
                    collected[name] = {"expr": expr, "error": str(exc)}
                else:
                    print(f"## {name}: {desc}\n{expr}\nERROR {exc}\n", file=sys.stderr)
                continue
            if args.json:
                collected[name] = {"expr": expr, "data": data}
                continue
            if len(jobs) > 1 or desc:
                print(f"## {name}: {desc}")
                print(f"   {expr}")
            for line in render_instant(data, args.limit) if not args.range else render_range(data, args.limit):
                print(line)
            if len(jobs) > 1:
                print()
        if args.json:
            print(json.dumps(collected if len(jobs) > 1 or args.alert else next(iter(collected.values()), {}), indent=2))
        return status
    except ConnectError as exc:
        print(f"promql.py: {exc}", file=sys.stderr)
        return 2
    except QueryError as exc:
        print(f"promql.py: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
