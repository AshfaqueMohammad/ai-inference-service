"""Metrics contract, smoothing and pending requests (CLAUDE.md Part 3 §1)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import pytest
from prometheus_client import REGISTRY, CollectorRegistry

from control_plane.config import CPConfig
from control_plane.models import (
    AdmitRejectReason,
    PriorityClass,
    RejectStage,
    Tier,
    TrafficClass,
    WorkerState,
    WorkloadType,
)
from control_plane.telemetry.collector import PairLoad, PendingRequests
from control_plane.telemetry.ewma import Ewma
from control_plane.telemetry.metrics import CPMetrics, TenantLabels
from control_plane.tests.conftest import cluster, decode_node, prefill_node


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

    # CLAUDE.md defines 34 metrics, and none of them may leak into the process-wide registry.
    assert sum(family.name.startswith("llm_cp_") for family in registry.collect()) == 34
    assert not any(family.name.startswith("llm_cp_") for family in REGISTRY.collect())


def test_ewma() -> None:
    """x_t = alpha * x_raw + (1 - alpha) * x_{t-1} (CLAUDE.md Part 3 §1.1)."""
    smoothed = Ewma(0.25)
    assert smoothed.value is None
    assert smoothed.update(8.0) == 8.0  # the first sample
    assert smoothed.update(16.0) == 10.0  # 0.25 * 16 + 0.75 * 8
    assert smoothed.value == 10.0


@pytest.mark.parametrize(("initial", "expected"), [(8.0, 10.0), (0.0, 4.0)])
def test_ewma_with_an_initial_value(initial: float, expected: float) -> None:
    """0.25 * 16 + 0.75 * initial: the first sample is averaged as well, also after a start at 0."""
    smoothed = Ewma(0.25, initial=initial)
    assert smoothed.value == initial
    assert smoothed.update(16.0) == expected


@pytest.mark.parametrize(("limit", "labels"), [(0, "____"), (1, "a_a_"), (2, "abab"), (3, "abab")])
def test_first_tenants_keep_their_label(limit: int, labels: str) -> None:
    """A counter cannot move a tenant to another label later, so the first choice is final (SI-067)."""
    tenants = TenantLabels(limit)
    expected = [label.replace("_", "__other__") for label in labels]
    assert [tenants.label(tenant_id) for tenant_id in "abab"] == expected


# --------------------------------------------------------------------------- pending requests (SI-050, SI-057)

# 4,000 prompt tokens of which 1,000 are cached, 200 expected and 1,000 allowed output tokens
LOAD = PairLoad(
    prefill="p0",
    decode="d0",
    n_compute=3000,
    prefill_kv_tokens=9184,  # 4,000 + 5,184
    prefill_blocks=15,  # ceil(3,000 / 576) + 9
    decode_kv_tokens=5928,  # 4,000 + 200 + 1,728
    decode_blocks=11,  # ceil(4,200 / 576) + 3
)
RESERVED = 6728  # 4,000 + 1,000 + 1,728
EXPIRES = 65_000.0
IDLE = cluster(
    prefill_node("p0", queued_prefill_tokens=777),  # replaced: the collector takes it from the same list
    prefill_node("p1"),
    decode_node("d0", running_seqs=5),
    decode_node("d1"),
)


def added(pending: PendingRequests, node_id: str) -> tuple[float, int, int, int]:
    """What placement sees on top of `IDLE`: KV tokens and used blocks, then Q_tokens and the running sequences."""
    before, after = IDLE.nodes[node_id], pending.added_to(IDLE, tokens_ahead=0).nodes[node_id]
    kv_tokens = (after.kv_cache_usage - before.kv_cache_usage) * 823_680
    return (
        round(kv_tokens, 1),
        before.free_blocks - after.free_blocks,
        after.queued_prefill_tokens,
        after.running_seqs,
    )


def test_pending_request_from_admission_to_its_end(pending: PendingRequests) -> None:
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    assert pending.kv_tokens(IDLE) == RESERVED
    assert pending.queued_tokens("p0") == 0
    assert (added(pending, "p0"), added(pending, "d0")) == ((0.0, 0, 0, 0), (0.0, 0, 0, 5))  # it has no node yet

    pending.dispatch("r1", LOAD)
    assert pending.kv_tokens(IDLE) == RESERVED
    assert (pending.queued_tokens("p0"), pending.sequences("d0")) == (3000, 1)
    assert (added(pending, "p0"), added(pending, "d0")) == ((9184, 15, 3000, 0), (5928, 11, 0, 6))
    assert (added(pending, "p1"), added(pending, "d1")) == ((0.0, 0, 0, 0), (0.0, 0, 0, 0))

    pending.prefilled("r1")  # its KV is still there, until decode has pulled it
    assert pending.queued_tokens("p0") == 0
    assert (added(pending, "p0"), added(pending, "d0")) == ((9184, 15, 0, 0), (5928, 11, 0, 6))

    pending.decoding("r1")  # no poll has shown it on d0 yet
    assert pending.kv_tokens(IDLE) == RESERVED
    assert (added(pending, "p0"), added(pending, "d0")) == ((0.0, 0, 0, 0), (5928, 11, 0, 6))

    pending.discard("r1")
    assert pending.kv_tokens(IDLE) == 0
    assert (added(pending, "p0"), added(pending, "d0")) == ((0.0, 0, 0, 0), (0.0, 0, 0, 5))


def test_pending_request_fades_as_the_telemetry_shows_it(pending: PendingRequests) -> None:
    """By 1 - 0.3 per poll of the node: on the prefill node from its dispatch, on the decode node once it decodes."""
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    for node_id in ("p0", "d0"):
        pending.polled(node_id)  # while it waits in the queue, no node can show it
    pending.dispatch("r1", LOAD)
    pending.polled("p0")
    pending.polled("d0")  # the transfer has not begun
    pending.polled("p1")
    assert added(pending, "p0") == (6428.8, 10, 3000, 0)  # 0.7 * 9,184 and round(0.7 * 15 = 10.5)
    assert added(pending, "d0") == (5928, 11, 0, 6)
    pending.polled("p0")
    assert added(pending, "p0") == (4500.2, 7, 3000, 0)  # 0.49 * 9,184 and round(7.35)
    assert pending.kv_tokens(IDLE) == RESERVED

    pending.decoding("r1")
    pending.polled("p0")
    pending.polled("d0")
    assert pending.kv_tokens(IDLE) == pytest.approx(4709.6)  # 0.7 * 6,728
    assert added(pending, "d0") == (4149.6, 8, 0, 6)  # 0.7 * 5,928, round(7.7), and round(0.7) request
    pending.polled("d0")
    assert pending.kv_tokens(IDLE) == pytest.approx(3296.72)  # 0.49 * 6,728
    assert added(pending, "d0") == (2904.7, 5, 0, 5)  # round(0.49) = 0 requests


def test_share_follows_the_ewma_weight(cfg: CPConfig) -> None:
    pending = PendingRequests(cfg.telemetry.model_copy(update={"ewma_alpha": 1.0}))
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    pending.decoding("r1")
    pending.polled("d0")  # without smoothing, one poll shows all of it
    assert pending.kv_tokens(IDLE) == 0


def test_measured_and_pending_usage_add_up_to_the_request(pending: PendingRequests) -> None:
    """A node whose usage steps from 0.5 by the request's 5,928 tokens: the sum is right at every poll."""
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    pending.decoding("r1")
    smoothed = Ewma(0.3, initial=0.5)
    for _ in range(20):
        smoothed.update(0.5 + 5928 / 823_680)
        pending.polled("d0")
        snap = cluster(decode_node("d0", kv_cache_usage=smoothed.value))
        seen = pending.added_to(snap, tokens_ahead=0).nodes["d0"].kv_cache_usage
        assert seen == pytest.approx(0.5 + 5928 / 823_680)


@pytest.mark.parametrize("state", [WorkerState.COLD, WorkerState.LOADING, WorkerState.DRAINING])
def test_usage_bound_for_a_node_that_is_not_warm_does_not_count(pending: PendingRequests, state: WorkerState) -> None:
    """U_KV and the capacity leave that node out as well."""
    for request_id, decode in (("r1", "d0"), ("r2", "d1")):
        pending.add(request_id, RESERVED, expires_mono_ms=EXPIRES)
        pending.dispatch(request_id, replace(LOAD, decode=decode))
    pending.add("waiting", 1000, expires_mono_ms=EXPIRES)
    assert pending.kv_tokens(IDLE) == 14_456  # 2 * 6,728 + 1,000
    assert pending.kv_tokens(cluster(decode_node("d0", state=state), decode_node("d1"))) == 7728
    assert pending.kv_tokens(cluster(decode_node("d1"))) == 7728  # d0 is gone


def test_usage_on_a_prefill_node_is_not_in_the_decode_pool(pending: PendingRequests) -> None:
    """A colocated request decodes on p0, which U_KV leaves out (SI-026)."""
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", replace(LOAD, decode="p0", prefill_kv_tokens=0, prefill_blocks=0))
    assert pending.kv_tokens(IDLE) == 0
    assert (added(pending, "p0"), added(pending, "d0")) == ((5928, 11, 3000, 1), (0.0, 0, 0, 5))


@pytest.mark.parametrize("dispatched", [False, True])
def test_request_whose_end_was_never_reported_expires(pending: PendingRequests, dispatched: bool) -> None:
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.add("r2", 1000, expires_mono_ms=EXPIRES + 1.0)
    if dispatched:
        pending.dispatch("r1", LOAD)
    assert pending.expire(EXPIRES - 1.0) == 0
    assert pending.kv_tokens(IDLE) == 7728
    assert pending.expire(EXPIRES) == 1
    assert pending.kv_tokens(IDLE) == 1000
    assert pending.queued_tokens("p0") == 0


def test_dispatch_to_another_pair_replaces_the_first(pending: PendingRequests) -> None:
    """As for hop's `prefill_queue_migration`. Nothing has faded there yet."""
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    pending.polled("p0")
    pending.dispatch("r1", LOAD)  # the same pair again
    assert added(pending, "p0") == (6428.8, 10, 3000, 0)
    pending.dispatch("r1", replace(LOAD, prefill="p1", n_compute=4000))
    assert added(pending, "p0") == (0.0, 0, 0, 0)
    assert added(pending, "p1") == (9184, 15, 4000, 0)
    assert added(pending, "d0") == (5928, 11, 0, 6)


@pytest.mark.parametrize(
    "report",
    [
        lambda pending, request_id: pending.dispatch(request_id, LOAD),
        PendingRequests.prefilled,
        PendingRequests.decoding,
        PendingRequests.discard,
    ],
    ids=["dispatch", "prefilled", "decoding", "discard"],
)
def test_repeated_and_unknown_reports_change_nothing(
    pending: PendingRequests, report: Callable[[PendingRequests, str], None]
) -> None:
    def state() -> tuple[object, ...]:
        return pending.kv_tokens(IDLE), pending.added_to(IDLE, tokens_ahead=0)

    report(pending, "unknown")
    assert pending.kv_tokens(IDLE) == 0
    assert (added(pending, "p0"), added(pending, "d0")) == ((0.0, 0, 0, 0), (0.0, 0, 0, 5))
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    report(pending, "r1")
    pending.polled("p0")
    once = state()
    report(pending, "r1")
    report(pending, "unknown")
    assert state() == once


def test_several_requests_add_up(pending: PendingRequests) -> None:
    for request_id in ("r1", "r2", "r3"):
        pending.add(request_id, RESERVED, expires_mono_ms=EXPIRES)
        pending.dispatch(request_id, LOAD)
    pending.prefilled("r1")
    pending.decoding("r1")
    assert pending.kv_tokens(IDLE) == 20_184
    assert added(pending, "p0") == (18_368, 30, 6000, 0)
    assert added(pending, "d0") == (17_784, 33, 0, 8)


def test_pending_requests_never_make_free_blocks_negative(pending: PendingRequests) -> None:
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    for free, left in ((16, 1), (15, 0), (14, 0)):
        snap = cluster(prefill_node(free_blocks=free), decode_node(kv_token_capacity=0))
        loaded = pending.added_to(snap, tokens_ahead=0)
        assert loaded.nodes["p0"].free_blocks == left
        assert loaded.nodes["d0"].kv_cache_usage == 0.5  # a node without a known capacity takes no requests anyway


@pytest.mark.parametrize(("ahead", "each"), [(0, 0), (1, 1), (3000, 1500), (3001, 1501)])
def test_tokens_ahead_are_shared_by_the_warm_prefill_nodes(pending: PendingRequests, ahead: int, each: int) -> None:
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    snap = cluster(*IDLE.nodes.values(), prefill_node("p2", state=WorkerState.DRAINING))
    nodes = pending.added_to(snap, tokens_ahead=ahead).nodes
    assert [nodes[p].queued_prefill_tokens for p in ("p0", "p1")] == [3000 + each, each]
    assert nodes["d0"].queued_prefill_tokens == 0


def test_tokens_ahead_without_a_warm_prefill_node(pending: PendingRequests) -> None:
    snap = cluster(prefill_node(state=WorkerState.COLD), decode_node())
    assert pending.added_to(snap, tokens_ahead=5000).nodes["p0"].queued_prefill_tokens == 0


def test_added_to_leaves_the_measured_snapshot_alone(pending: PendingRequests) -> None:
    pending.add("r1", RESERVED, expires_mono_ms=EXPIRES)
    pending.dispatch("r1", LOAD)
    before = replace(IDLE, nodes=dict(IDLE.nodes))
    loaded = pending.added_to(IDLE, tokens_ahead=1000)
    assert before == IDLE
    assert (loaded.links, loaded.taken_mono_ms) == (IDLE.links, IDLE.taken_mono_ms)
