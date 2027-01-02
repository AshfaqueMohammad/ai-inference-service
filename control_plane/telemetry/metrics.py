"""Canonical Prometheus metrics (CLAUDE.md Part 3 §1.3).

Names, labels and buckets mirror `metrics_catalog.json` and are checked by `check_contract.py`.
`build_metrics(registry)` declares the whole contract, including the token attribution metrics
that CLAUDE.md places in `token_tracker.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from control_plane.config import (
    KV_TRANSFER_LATENCY_MS_BUCKETS,
    QUEUE_WAIT_MS_BUCKETS,
    TPOT_MS_BUCKETS,
    TTFT_MS_BUCKETS,
)
from control_plane.telemetry.token_tracker import TokenMetrics, build_token_metrics

OTHER_TENANTS = "__other__"
"""`tenant_id` label of the tenants beyond `telemetry.label_top_n`."""


class TenantLabels:
    """Bounded `tenant_id` label values for counters: the first tenants get their own, all others share one (SI-067).

    Unlike a gauge, a counter cannot follow the largest tenants, because what it has counted cannot move to another
    label.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._named: set[str] = set()

    def label(self, tenant_id: str) -> str:
        if len(self._named) < self._limit:
            self._named.add(tenant_id)
        return tenant_id if tenant_id in self._named else OTHER_TENANTS


@dataclass(frozen=True, slots=True)
class CPMetrics:
    tokens: TokenMetrics

    # Stage-level rejections
    requests_rejected: Counter
    requests_outcome: Counter
    worker_failures: Counter

    # Timeout and zombie-work prevention
    timeout_work_prevented: Counter
    saved_prefill_tokens: Counter
    wasted_prefill_tokens: Counter

    # KV-cache protection
    kv_blocks_protected: Counter
    kv_protected_hbm_ratio: Gauge
    mooncake_pinned_hits: Counter

    # Interactive prioritization and p99_spread
    ttft_ms: Histogram
    tpot_ms: Histogram
    queue_wait_ms: Histogram
    queue_depth: Gauge
    interactive_fasttrack: Counter

    # Multi-tenant fairness
    tenant_isolated: Counter
    tenant_kv_share_ratio: Gauge
    tenant_compute_tokens: Counter

    # Disaggregated hop and zero-copy
    hop_decisions: Counter
    kv_blocks_transferred: Counter
    kv_blocks_skipped_copy: Counter
    kv_transfer_latency_ms: Histogram

    # KV eviction and ghost prevention
    kv_evictions: Counter
    ghost_entries_prevented: Counter
    ghost_index_drift: Counter
    orphaned_kv_reclaimed_bytes: Counter

    # GPU concurrency roofline and limiter
    gpu_concurrency_limiter_state: Gauge
    gpu_active_concurrency: Gauge
    gpu_theoretical_max_concurrency: Gauge

    # Disaggregated pool scaling advisor
    pool_pressure_index: Gauge
    pool_marginal_slo_gain_ms: Gauge
    scaling_recommendation_state: Gauge


def build_metrics(registry: CollectorRegistry) -> CPMetrics:
    """Declare every `llm_cp_*` metric on `registry`. Call once per registry."""
    return CPMetrics(
        tokens=build_token_metrics(registry),
        requests_rejected=Counter(
            "llm_cp_requests_rejected_total",
            "Requests rejected, by control-plane stage and reason.",
            ("stage", "reason", "tier", "priority_class", "workload_type"),
            registry=registry,
        ),
        requests_outcome=Counter(
            "llm_cp_requests_outcome_total",
            "Requests that reached a terminal control-plane decision, counted once each.",
            ("outcome", "stage", "tier"),
            registry=registry,
        ),
        worker_failures=Counter(
            "llm_cp_worker_failures_total",
            "Accepted requests that failed on a vLLM worker. They have no outcome.",
            ("node_role", "tier"),
            registry=registry,
        ),
        timeout_work_prevented=Counter(
            "llm_cp_timeout_work_prevented_total",
            "Requests aborted at a deadline or disconnect gate before doing useless work.",
            ("gate", "reason", "tier"),
            registry=registry,
        ),
        saved_prefill_tokens=Counter(
            "llm_cp_saved_prefill_tokens_total",
            "Uncached prefill tokens not computed because a gate aborted the request first.",
            ("gate", "tier"),
            registry=registry,
        ),
        wasted_prefill_tokens=Counter(
            "llm_cp_wasted_prefill_tokens_total",
            "Prefill tokens computed for requests that were then aborted.",
            ("tier",),
            registry=registry,
        ),
        kv_blocks_protected=Counter(
            "llm_cp_kv_blocks_protected_total",
            "KV blocks protected, by mechanism.",
            ("mechanism", "tier"),
            registry=registry,
        ),
        kv_protected_hbm_ratio=Gauge(
            "llm_cp_kv_protected_hbm_ratio",
            "Fraction of HBM KV blocks held by P0/P1 agent sessions.",
            ("node_role",),
            registry=registry,
        ),
        mooncake_pinned_hits=Counter(
            "llm_cp_mooncake_pinned_hits_total",
            "Pinned inter-turn KV blocks restored on the next turn.",
            ("tier",),
            registry=registry,
        ),
        ttft_ms=Histogram(
            "llm_cp_ttft_ms",
            "Time from request arrival to the first streamed content token (ms).",
            ("traffic_class", "tier", "priority_class"),
            buckets=TTFT_MS_BUCKETS,
            registry=registry,
        ),
        tpot_ms=Histogram(
            "llm_cp_tpot_ms",
            "Mean time per output token after the first, once per request (ms).",
            ("traffic_class", "tier"),
            buckets=TPOT_MS_BUCKETS,
            registry=registry,
        ),
        queue_wait_ms=Histogram(
            "llm_cp_queue_wait_ms",
            "Time between enqueue and dispatch (ms).",
            ("traffic_class", "tier"),
            buckets=QUEUE_WAIT_MS_BUCKETS,
            registry=registry,
        ),
        queue_depth=Gauge(
            "llm_cp_queue_depth",
            "Requests waiting in the control plane's queue.",
            ("traffic_class",),
            registry=registry,
        ),
        interactive_fasttrack=Counter(
            "llm_cp_interactive_fasttrack_total",
            "Times a mechanism changed an outcome in favor of interactive traffic.",
            ("mechanism",),
            registry=registry,
        ),
        tenant_isolated=Counter(
            "llm_cp_tenant_isolated_total",
            "Times a tenant was held back to protect other tenants, by gate.",
            ("gate", "tier"),
            registry=registry,
        ),
        tenant_kv_share_ratio=Gauge(
            "llm_cp_tenant_kv_share_ratio",
            "Fraction of cluster KV-cache HBM occupied by a tenant.",
            ("tenant_id", "tier"),
            registry=registry,
        ),
        tenant_compute_tokens=Counter(
            "llm_cp_tenant_compute_tokens_total",
            "Effective GPU compute tokens consumed by a tenant, by phase.",
            ("tenant_id", "tier", "phase"),
            registry=registry,
        ),
        hop_decisions=Counter(
            "llm_cp_hop_decisions_total",
            "Hop plans, by type.",
            ("hop_type", "tier"),
            registry=registry,
        ),
        kv_blocks_transferred=Counter(
            "llm_cp_kv_blocks_transferred_total",
            "Delta KV blocks copied between nodes during hops.",
            ("source_role", "target_role", "tier"),
            registry=registry,
        ),
        kv_blocks_skipped_copy=Counter(
            "llm_cp_kv_blocks_skipped_copy_total",
            "KV blocks a hop did not need to copy, by reason.",
            ("reason", "tier"),
            registry=registry,
        ),
        kv_transfer_latency_ms=Histogram(
            "llm_cp_kv_transfer_latency_ms",
            "Transfer latency of copied delta KV blocks (ms).",
            ("source_node", "target_node"),
            buckets=KV_TRANSFER_LATENCY_MS_BUCKETS,
            registry=registry,
        ),
        kv_evictions=Counter(
            "llm_cp_kv_evictions_total",
            "KV blocks evicted, by cache layer and reason.",
            ("layer", "reason", "tier"),
            registry=registry,
        ),
        ghost_entries_prevented=Counter(
            "llm_cp_ghost_entries_prevented_total",
            "Stale routing, quota or pin entries cleaned up before they could mislead the control plane.",
            ("ghost_type", "reason"),
            registry=registry,
        ),
        ghost_index_drift=Counter(
            "llm_cp_ghost_index_drift_total",
            "Ghost cache entries found while reconciling with vLLM or Mooncake.",
            ("node_id", "ghost_type"),
            registry=registry,
        ),
        orphaned_kv_reclaimed_bytes=Counter(
            "llm_cp_orphaned_kv_reclaimed_bytes_total",
            "KV bytes freed by sweeping aborted hops and abandoned sessions.",
            ("tier",),
            registry=registry,
        ),
        gpu_concurrency_limiter_state=Gauge(
            "llm_cp_gpu_concurrency_limiter_state",
            "One-hot indicator of the concurrency limiter binding on a node.",
            ("node_id", "role", "bottleneck"),
            registry=registry,
        ),
        gpu_active_concurrency=Gauge(
            "llm_cp_gpu_active_concurrency",
            "Sequences currently running on a node.",
            ("node_id", "role"),
            registry=registry,
        ),
        gpu_theoretical_max_concurrency=Gauge(
            "llm_cp_gpu_theoretical_max_concurrency",
            "Sequences that fit in a node's KV capacity at the current average context length.",
            ("node_id", "role"),
            registry=registry,
        ),
        pool_pressure_index=Gauge(
            "llm_cp_pool_pressure_index",
            "Composite saturation of a pool: hardware utilization, backlog and shedding.",
            ("pool",),
            registry=registry,
        ),
        pool_marginal_slo_gain_ms=Gauge(
            "llm_cp_pool_marginal_slo_gain_ms",
            "Estimated end-to-end latency reduction from one more replica in a pool (ms).",
            ("pool",),
            registry=registry,
        ),
        scaling_recommendation_state=Gauge(
            "llm_cp_scaling_recommendation_state",
            "One-hot scaling recommendation for the autoscaler.",
            ("target",),
            registry=registry,
        ),
    )
