"""Metrics contract, segment attribution, stage rejections and p99_spread (CLAUDE.md Part 3 §1)."""

from __future__ import annotations

from prometheus_client import REGISTRY, CollectorRegistry

from control_plane.models import AdmitRejectReason, PriorityClass, RejectStage, Tier, TrafficClass, WorkloadType
from control_plane.telemetry.metrics import CPMetrics


def test_metrics_record_into_isolated_registry(registry: CollectorRegistry, metrics: CPMetrics) -> None:
    metrics.requests_rejected.labels(
        stage=RejectStage.ADMIT,
        reason=AdmitRejectReason.KV_CEILING_EXCEEDED,
        tier=Tier.FREE,
        priority_class=PriorityClass.P4,
        workload_type=WorkloadType.AGENT,
    ).inc()
    metrics.ttft_ms.labels(
        traffic_class=TrafficClass.INTERACTIVE, tier=Tier.PAID, priority_class=PriorityClass.P0
    ).observe(420.0)

    # StrEnum members must export as the plain spec strings.
    rejected = {
        "stage": "admit",
        "reason": "kv_ceiling_exceeded",
        "tier": "free",
        "priority_class": "P4",
        "workload_type": "agent",
    }
    assert registry.get_sample_value("llm_cp_requests_rejected_total", rejected) == 1.0

    # 420 ms falls in the (300, 500] bucket.
    ttft = {"traffic_class": "interactive", "tier": "paid", "priority_class": "P0"}
    assert registry.get_sample_value("llm_cp_ttft_ms_bucket", {**ttft, "le": "300.0"}) == 0.0
    assert registry.get_sample_value("llm_cp_ttft_ms_bucket", {**ttft, "le": "500.0"}) == 1.0

    # CLAUDE.md defines 32 metrics, and none of them may leak into the process-wide registry.
    assert sum(family.name.startswith("llm_cp_") for family in registry.collect()) == 32
    assert not any(family.name.startswith("llm_cp_") for family in REGISTRY.collect())
