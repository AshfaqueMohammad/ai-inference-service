"""RAG WRED, chunk truncation, phase shedding, KV ceilings, tenant caps and slack (CLAUDE.md Part 3 §3)."""

from __future__ import annotations

import asyncio
import math
from dataclasses import replace

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from hypothesis import given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from control_plane.capabilities.admit import (
    AdmissionController,
    AdmitDecision,
    RejectionHistory,
    TenantKVLedger,
    TenantState,
    admit,
    check_slack,
    classify,
    cluster_load,
    cluster_pressure,
    retention_score,
    retry_after_s,
    truncate_chunks,
    wred_shed_probability,
)
from control_plane.config import AdmitConfig, CPConfig
from control_plane.models import (
    ClusterSnapshot,
    NodeRole,
    PriorityClass,
    Rejection,
    ReleaseResult,
    RequestContext,
    ReservationResult,
    StateStore,
    TenantIdentity,
    Tier,
    WorkerState,
)
from control_plane.state_store import InMemoryStateStore, RedisStateStore
from control_plane.telemetry.collector import PendingRequests, hash_blocks
from control_plane.telemetry.metrics import CPMetrics
from control_plane.tests.conftest import FakeClock, FixedRandom, make_context, make_node, make_snapshot, touched

NO_WRED = math.nextafter(1.0, 0.0)  # the largest draw: sheds only when P_shed is 1
PAID = TenantIdentity(tenant_id="tenant-a", tier=Tier.PAID)

# Which check raised `shed_pressure`
PREFILL_SHORT = "the cluster is short of prefill capacity for long prompts"
DECODE_SHORT = "the cluster is short of decode capacity for long outputs"
OVERLOADED = "the cluster is overloaded"  # WRED

P0, P1, P2, P3, P4, P5 = PriorityClass
CLASS_FIELDS: dict[PriorityClass, tuple[Tier, int, bool]] = {  # tier, session_turn, is_rag
    P0: (Tier.PAID, 2, False),
    P1: (Tier.PAID, 1, True),
    P2: (Tier.PAID, 1, False),
    P3: (Tier.FREE, 2, False),
    P4: (Tier.FREE, 1, False),
    P5: (Tier.FREE, 1, True),
}


def request(clock: FakeClock, pclass: PriorityClass, **fields: object) -> RequestContext:
    """A request of the given class: 1,000 prompt + 100 output + 1,728 state = 2,828 KV tokens unless changed.

    It belongs to the session `s-1`, which the `controller` fixture already knows.
    """
    tier, session_turn, is_rag = CLASS_FIELDS[pclass]
    defaults = {"tier": tier, "session_id": "s-1", "session_turn": session_turn, "is_rag": is_rag}
    return make_context(clock, **{**defaults, **fields})  # type: ignore[arg-type]


def cluster(
    *, kv_prefill: float = 0.5, sm: float = 0.5, kv_decode: float = 0.5, hbm: float = 0.5, capacity: int = 823_680
) -> ClusterSnapshot:
    """One WARM worker per role."""
    return make_snapshot(
        make_node("p0", NodeRole.PREFILL, kv=kv_prefill, sm=sm),
        make_node("d0", NodeRole.DECODE, kv=kv_decode, hbm=hbm, capacity=capacity),
    )


def decide(
    ctx: RequestContext,
    snap: ClusterSnapshot,
    cfg: CPConfig,
    *,
    kv_tokens: int = 0,
    u: float = NO_WRED,
    pending: float = 0.0,
) -> AdmitDecision:
    state = TenantState(kv_tokens=kv_tokens, recent_rejections=0)
    return admit(ctx, snap, state, FixedRandom(u), cfg, pending_kv_tokens=pending)


def refused(
    ctx: RequestContext,
    snap: ClusterSnapshot,
    cfg: CPConfig,
    *,
    kv_tokens: int = 0,
    u: float = NO_WRED,
    pending: float = 0.0,
) -> Rejection:
    with pytest.raises(Rejection) as caught:
        decide(ctx, snap, cfg, kv_tokens=kv_tokens, u=u, pending=pending)
    assert caught.value.stage == "admit"
    return caught.value


def test_admission_constants_match_spec(cfg: CPConfig) -> None:
    admit = cfg.admit

    # §3.1 U_ceil per class
    assert admit.kv_ceiling == {"P0": 0.96, "P1": 0.93, "P2": 0.94, "P3": 0.88, "P4": 0.86, "P5": 0.82}
    # §3.2 (psi_min, psi_max, gamma) per class, N_ref = 2048
    assert {c: (w.psi_min, w.psi_max, w.gamma) for c, w in admit.wred.items()} == {
        "P0": (0.96, 0.99, 0.00),
        "P1": (0.92, 0.97, 0.35),
        "P2": (0.94, 0.98, 0.25),
        "P3": (0.87, 0.93, 0.50),
        "P4": (0.84, 0.91, 0.50),
        "P5": (0.78, 0.87, 0.85),
    }
    assert admit.n_ref_tokens == 2048
    # §3.3 psi_trunc per class; Free-tier clamp to 512 tokens at psi >= 0.86
    assert admit.truncation_psi == {"P1": 0.93, "P3": 0.85, "P5": 0.80}
    assert (admit.free_clamp_psi, admit.free_clamp_max_tokens) == (0.86, 512)
    # §3.4 theta_tier and the phase-split thresholds
    assert admit.theta == {"free": 1.3, "paid": 0.5}
    assert (admit.phase_bound_high, admit.phase_bound_low) == (0.93, 0.75)
    assert (admit.phase_split_compute_tokens, admit.warm_cache_hit_ratio) == (4096, 0.7)
    # §3.5 tenant caps at psi >= 0.85
    assert admit.tenant_cap_psi == 0.85
    assert admit.tenant_kv_cap == {"paid": 0.15, "free": 0.05}
    # §3.6 P0 grace window
    assert admit.p0_slack_grace_ms == -2500.0


@pytest.mark.parametrize(
    ("tier", "session_turn", "is_rag", "rag_tokens", "expected"),
    [
        # §3.1: an active session outranks its RAG context
        (Tier.PAID, 2, False, 0, PriorityClass.P0),
        (Tier.PAID, 7, True, 5000, PriorityClass.P0),
        (Tier.PAID, 1, True, 0, PriorityClass.P1),
        (Tier.PAID, 1, False, 1, PriorityClass.P1),
        (Tier.PAID, 1, False, 0, PriorityClass.P2),
        (Tier.FREE, 2, False, 0, PriorityClass.P3),
        (Tier.FREE, 2, True, 5000, PriorityClass.P3),
        (Tier.FREE, 1, False, 0, PriorityClass.P4),
        (Tier.FREE, 1, True, 0, PriorityClass.P5),
        (Tier.FREE, 1, False, 1, PriorityClass.P5),
    ],
)
def test_classify(
    clock: FakeClock, tier: Tier, session_turn: int, is_rag: bool, rag_tokens: int, expected: PriorityClass
) -> None:
    ctx = make_context(clock, tier=tier, session_turn=session_turn, is_rag=is_rag, rag_tokens=rag_tokens)
    assert classify(ctx) is expected


# --------------------------------------------------------------------------- cluster state


@pytest.mark.parametrize("signal", ["kv_prefill", "sm", "kv_decode", "hbm"])
def test_pressure_is_the_largest_signal(signal: str) -> None:
    """Psi = max(U_KV, rho_SM(prefill), rho_HBM(decode)), with U_KV the larger of both pools (SI-001)."""
    assert cluster_pressure(cluster()) == 0.5
    assert cluster_pressure(cluster(**{signal: 0.9})) == 0.9  # type: ignore[arg-type]


def test_cluster_load_uses_warm_nodes_only() -> None:
    load = cluster_load(
        make_snapshot(
            make_node("p0", NodeRole.PREFILL, sm=0.25, hbm=0.99),  # rho_HBM counts on decode nodes only ...
            make_node("p1", NodeRole.PREFILL, sm=0.75),
            make_node("p2", NodeRole.PREFILL, sm=1.0, state=WorkerState.DRAINING),
            make_node("d0", NodeRole.DECODE, kv=0.25, hbm=0.5, sm=0.99, capacity=1000),  # ... and rho_SM on prefill
            make_node("d1", NodeRole.DECODE, kv=1.25, hbm=1.0, capacity=3000),
            make_node("d2", NodeRole.DECODE, kv=0.0, hbm=0.0, capacity=5000, state=WorkerState.LOADING),
            make_node("d3", NodeRole.DECODE, kv=0.0, hbm=0.0, capacity=7000, state=WorkerState.DRAINING),
        )
    )
    assert (load.prefill_sm_active, load.decode_dram_active) == (0.5, 0.75)  # (0.25 + 0.75) / 2, (0.5 + 1.0) / 2
    assert load.decode_kv_usage == 0.75  # the mean of 0.25 and 1.25, not weighted by capacity
    assert load.kv_capacity_tokens == 4000
    assert load.available_kv_tokens == 750.0  # (1 - 0.25) * 1,000; the overfull node adds 0
    assert load.tenant_kv_capacity_tokens == 11_000  # with the DRAINING node, which still holds reservations


@pytest.mark.parametrize("state", [WorkerState.COLD, WorkerState.DRAINING])
def test_empty_pools_add_no_pressure(state: WorkerState) -> None:
    prefill = make_node("p0", NodeRole.PREFILL, kv=0.1, sm=0.3)
    assert cluster_pressure(make_snapshot()) == 0.0
    assert cluster_pressure(make_snapshot(prefill, make_node("d0", NodeRole.DECODE, kv=1.0, state=state))) == 0.3


def test_without_a_warm_decode_node_capacity_is_not_checked(cfg: CPConfig, clock: FakeClock) -> None:
    """Placement then reports the precise `no_warm_workers` (SI-050)."""
    snap = make_snapshot(
        make_node("p0", NodeRole.PREFILL, sm=0.90),
        make_node("d0", NodeRole.DECODE, kv=0.99, state=WorkerState.DRAINING),
    )
    decision = decide(request(clock, P2), snap, cfg, kv_tokens=10_000_000)
    assert decision.tenant_cap_tokens is None
    assert decide(request(clock, P2), make_snapshot(), cfg, kv_tokens=10_000_000).psi == 0.0


# --------------------------------------------------------------------------- WRED


@pytest.mark.parametrize(
    ("pclass", "psi", "n_compute", "expected"),
    [
        # P_base * (N_compute / 2048)^gamma at psi_min, the midpoint and psi_max
        (P3, 0.8699, 8192, 0.0),
        (P3, 0.87, 8192, 0.0),
        (P3, 0.90, 512, 0.25),  # 0.5 * 0.25^0.50
        (P3, 0.90, 2048, 0.5),
        (P3, 0.90, 8192, 1.0),  # 0.5 * 4^0.50
        (P3, 0.93, 512, 0.5),  # 1 * 0.25^0.50
        (P3, 0.93, 2048, 1.0),
        (P3, 0.99, 8192, 1.0),
        (P5, 0.825, 512, 0.153893),  # 0.5 * 0.25^0.85
        (P5, 0.825, 2048, 0.5),
        (P5, 0.825, 8192, 1.0),
        (P4, 0.875, 512, 0.25),
        (P4, 0.875, 8192, 1.0),
        (P1, 0.945, 512, 0.307786),  # 0.5 * 0.25^0.35
        (P1, 0.945, 8192, 0.812252),  # 0.5 * 4^0.35
        (P2, 0.96, 512, 0.353553),  # 0.5 * 0.25^0.25
        (P2, 0.96, 8192, 0.707107),  # 0.5 * 4^0.25
        # gamma = 0: N_compute does not matter for P0
        (P0, 0.96, 8192, 0.0),
        (P0, 0.975, 512, 0.5),
        (P0, 0.975, 8192, 0.5),
        (P0, 0.99, 1, 1.0),
    ],
)
def test_wred_probability(cfg: CPConfig, pclass: PriorityClass, psi: float, n_compute: int, expected: float) -> None:
    assert wred_shed_probability(pclass, psi, n_compute, cfg.admit) == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("pclass", "psi", "n_compute", "expected"),
    [
        (P5, 0.94, 256, 0.170755),  # 1 * 0.125^0.85: as without the relaxation, where gamma = 0 would give 1.0
        (P1, 0.945, 512, 0.307786),
        (P1, 0.945, 8192, 0.5),  # 0.812252 without the relaxation
    ],
)
def test_relaxed_wred_probability(
    cfg: CPConfig, pclass: PriorityClass, psi: float, n_compute: int, expected: float
) -> None:
    """The compute factor is capped at 1 (SI-049)."""
    probability = wred_shed_probability(pclass, psi, n_compute, cfg.admit, relax_prefill=True)
    assert probability == pytest.approx(expected, abs=1e-6)


@settings(derandomize=True)
@given(
    pclass=st.sampled_from(PriorityClass),
    psi=st.tuples(st.floats(0.0, 1.0), st.floats(0.0, 1.0)),
    n_compute=st.tuples(st.integers(0, 131_072), st.integers(0, 131_072)),
)
def test_wred_is_monotone_and_relaxing_never_sheds_more(
    pclass: PriorityClass, psi: tuple[float, float], n_compute: tuple[int, int]
) -> None:
    limits = AdmitConfig()
    for relax in (False, True):
        low = wred_shed_probability(pclass, min(psi), min(n_compute), limits, relax_prefill=relax)
        for more in ((max(psi), min(n_compute)), (min(psi), max(n_compute))):
            assert 0.0 <= low <= wred_shed_probability(pclass, *more, limits, relax_prefill=relax) <= 1.0
    relaxed = wred_shed_probability(pclass, psi[0], n_compute[0], limits, relax_prefill=True)
    assert relaxed <= wred_shed_probability(pclass, psi[0], n_compute[0], limits)


def test_wred_sheds_below_the_probability(cfg: CPConfig, clock: FakeClock) -> None:
    ctx, snap = request(clock, P3, n_total=2048), cluster(sm=0.90)  # P_shed = 0.5
    rejection = refused(ctx, snap, cfg, u=0.4999)
    assert (rejection.reason, rejection.http_status) == ("shed_pressure", 503)
    assert decide(ctx, snap, cfg, u=0.5).psi == 0.90


# --------------------------------------------------------------------------- KV ceilings


@pytest.mark.parametrize(
    ("pclass", "ceiling"), [(P0, 0.96), (P1, 0.93), (P2, 0.94), (P3, 0.88), (P4, 0.86), (P5, 0.82)]
)
def test_kv_ceiling(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, ceiling: float) -> None:
    """One percent of 823,680 tokens is 8,236.8: 6,408 + 100 + 1,728 (N_state) = 8,236 still fit under the ceiling."""
    snap = cluster(kv_decode=ceiling - 0.01)
    assert decide(request(clock, pclass, n_total=6408), snap, cfg).priority_class is pclass
    rejection = refused(request(clock, pclass, n_total=6409), snap, cfg)
    assert (rejection.reason, rejection.http_status) == ("kv_ceiling_exceeded", 503)
    assert rejection.kv_blocks == 15  # 8,237 / 576 = 14.3


def test_kv_ceiling_reads_the_decode_pool(cfg: CPConfig, clock: FakeClock) -> None:
    """Sessions live in decode HBM (SI-008), so a full prefill pool raises only the pressure."""
    assert decide(request(clock, P4), cluster(kv_prefill=0.99), cfg).psi == 0.99


def test_kv_ceiling_judges_the_degraded_request(cfg: CPConfig, clock: FakeClock) -> None:
    """0.85 + (1,000 + 512 + 1,728) / 823,680 = 0.854 after the clamp, and 0.863 without it."""
    ctx = request(clock, P4, max_tokens=8000)
    assert decide(ctx, cluster(kv_decode=0.85, sm=0.86), cfg).ctx.max_tokens == 512
    assert refused(ctx, cluster(kv_decode=0.85), cfg).reason == "kv_ceiling_exceeded"


@pytest.mark.parametrize(("pending", "ok"), [(8236.0, True), (8237.0, False)])
def test_kv_ceiling_counts_pending_requests(cfg: CPConfig, clock: FakeClock, pending: float, ok: bool) -> None:
    """U_KV + U_pending + dU: 0.84 + 0.01 + 0.01 for P4, whose ceiling is 0.86. 0.02 * 823,680 = 16,473.6 tokens."""
    ctx, snap = request(clock, P4, n_total=6409), cluster(kv_decode=0.84)  # 6,409 + 100 + 1,728 = 8,237
    if ok:
        assert decide(ctx, snap, cfg, pending=pending).kv_tokens == 8237
    else:
        assert refused(ctx, snap, cfg, pending=pending).reason == "kv_ceiling_exceeded"


def test_kv_ceiling_itself_may_be_reached(cfg: CPConfig, clock: FakeClock) -> None:
    """U_KV + U_pending + dU <= U_ceil: 0.46 + 360,360 / 823,680 + 51,480 / 823,680 is exactly the 0.96 of P0."""
    ctx, snap = request(clock, P0, n_total=49_652), cluster(kv_decode=0.46)  # 49,652 + 100 + 1,728 = 51,480
    assert decide(ctx, snap, cfg, pending=360_360.0).kv_tokens == 51_480
    assert refused(ctx, snap, cfg, pending=360_361.0).reason == "kv_ceiling_exceeded"


def test_only_the_ceiling_counts_pending_requests(cfg: CPConfig, clock: FakeClock) -> None:
    """300,000 tokens raise neither psi, which would clamp the output from 0.86 on, nor the need of the turn-1 gate."""
    decision = decide(request(clock, P4, max_tokens=1000), cluster(kv_decode=0.49), cfg, pending=300_000.0)
    assert (decision.psi, decision.ctx.max_tokens) == (0.5, 1000)
    # 46,800 free tokens, which a new Free session needs, although 46,000 of them are spoken for
    nearly_full = cluster(kv_decode=0.0, capacity=46_800)
    with pytest.raises(Rejection, match="kv_ceiling_exceeded"):
        decide(request(clock, P4), nearly_full, cfg, pending=46_000.0)
    assert decide(request(clock, P4), nearly_full, cfg, pending=30_000.0).psi == 0.5


def test_pending_requests_do_not_matter_without_a_warm_decode_node(cfg: CPConfig, clock: FakeClock) -> None:
    snap = make_snapshot(make_node("p0", NodeRole.PREFILL))
    assert decide(request(clock, P4), snap, cfg, pending=1e9).psi == 0.5


# --------------------------------------------------------------------------- RAG chunk truncation


@pytest.mark.parametrize(
    ("pclass", "psi", "fits"),
    [
        # B_prefill_cap = 16384 * (1 - (psi - psi_trunc) / 0.10)
        (P5, 0.80, 16384),
        (P5, 0.825, 12288),
        (P3, 0.85, 16384),
        (P3, 0.875, 12288),
        (P1, 0.93, 16384),
        (P1, 0.955, 12288),
    ],
)
def test_prefill_cap(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, psi: float, fits: int) -> None:
    for n_compute, dropped in ((fits - 1, ()), (fits + 1, ((100, 200),))):
        ctx = request(clock, pclass, n_total=n_compute, rag_chunk_offsets=((100, 200),))
        assert truncate_chunks(ctx, pclass, psi, cfg)[1] == dropped


@pytest.mark.parametrize(
    ("pclass", "psi"), [(P5, 0.7999), (P3, 0.8499), (P1, 0.9299), (P0, 0.99), (P2, 0.99), (P4, 0.99)]
)
def test_no_truncation(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, psi: float) -> None:
    """Below psi_trunc, and for the classes without one."""
    ctx = request(clock, pclass, n_total=50_000, rag_chunk_offsets=((0, 40_000),))
    assert truncate_chunks(ctx, pclass, psi, cfg) == (ctx, ())


def test_least_relevant_chunks_go_first(cfg: CPConfig, clock: FakeClock) -> None:
    """P5 at 0.85 has a cap of 8,192: 20,000 -> 16,000 -> 12,000 -> 8,000 uncached tokens."""
    chunks = ((9000, 13_000), (1000, 5000), (13_000, 17_000), (5000, 9000))
    ctx = request(clock, P5, n_total=20_000, rag_tokens=16_000, rag_chunk_offsets=chunks)
    shorter, dropped = truncate_chunks(ctx, P5, 0.85, cfg)
    assert dropped == ((5000, 9000), (13_000, 17_000), (1000, 5000))
    assert (shorter.n_total, shorter.n_hit, shorter.rag_tokens) == (8000, 0, 4000)
    assert shorter.rag_chunk_offsets == ((1000, 5000),)
    assert shorter.token_ids is not None
    assert list(shorter.token_ids) == [*range(1000), *range(9000, 13_000), *range(17_000, 20_000)]


def test_kept_chunks_move_and_stay_in_relevance_order(cfg: CPConfig, clock: FakeClock) -> None:
    chunks = ((9000, 9100), (100, 200), (30_000, 30_100), (1000, 9000))
    ctx = request(clock, P5, n_total=31_000, rag_chunk_offsets=chunks)
    shorter, dropped = truncate_chunks(ctx, P5, 0.80, replace_n_max(cfg, 23_000))
    assert dropped == ((1000, 9000),)
    assert shorter.rag_chunk_offsets == ((1000, 1100), (100, 200), (22_000, 22_100))
    assert shorter.token_ids is not None
    for (start, end), (old_start, old_end) in zip(shorter.rag_chunk_offsets, chunks[:3], strict=True):
        assert list(shorter.token_ids[start:end]) == list(range(old_start, old_end))


def replace_n_max(cfg: CPConfig, n_max_prefill: int) -> CPConfig:
    return cfg.model_copy(update={"admit": cfg.admit.model_copy(update={"n_max_prefill": n_max_prefill})})


def test_cached_chunk_is_kept(cfg: CPConfig, clock: FakeClock) -> None:
    """Dropping [1000, 4000) would cut the hit from 17,280 to 576 tokens and raise N_compute (SI-048)."""
    ctx = request(
        clock, P3, n_total=30_000, n_hit=17_280, rag_chunk_offsets=((24_000, 29_000), (1000, 4000))
    )  # cap at psi 0.90: 8,192; N_compute 12,720 -> 7,720
    shorter, dropped = truncate_chunks(ctx, P3, 0.90, cfg)
    assert dropped == ((24_000, 29_000),)
    assert (shorter.n_total, shorter.n_hit) == (25_000, 17_280)
    assert shorter.rag_chunk_offsets == ((1000, 4000),)


def test_partly_cached_chunk_cuts_the_hit_at_a_block_boundary(cfg: CPConfig, clock: FakeClock) -> None:
    """17,000 rounds down to 29 * 576 = 16,704; the rest of N_compute is 18,000 - 16,704 = 1,296."""
    ctx = request(clock, P3, n_total=30_000, n_hit=17_280, rag_chunk_offsets=((17_000, 29_000),))
    shorter, _ = truncate_chunks(ctx, P3, 0.90, cfg)
    assert (shorter.n_total, shorter.n_hit, shorter.n_compute) == (18_000, 16_704, 1296)


def test_hit_still_ends_before_the_last_token(cfg: CPConfig, clock: FakeClock) -> None:
    """A cut right after the cached prefix leaves exactly 1,152 tokens, of which the last block is recomputed."""
    ctx = request(clock, P5, n_total=5000, n_hit=1152, rag_chunk_offsets=((1152, 5000),))
    shorter, _ = truncate_chunks(ctx, P5, 0.90, cfg)
    assert (shorter.n_total, shorter.n_hit) == (1152, 576)


@pytest.mark.parametrize(
    "dropped",
    [
        (0, 1),
        (575, 576),
        (576, 1152),  # exactly the second block
        (577, 1000),
        (1152, 4000),
        (3999, 4000),  # inside the trailing partial block
    ],
)
def test_rehash_equals_hashing_the_shorter_prompt(cfg: CPConfig, clock: FakeClock, dropped: tuple[int, int]) -> None:
    ctx = request(clock, P5, n_total=4000, rag_chunk_offsets=(dropped,))
    shorter, _ = truncate_chunks(ctx, P5, 0.90, cfg)
    start, end = dropped
    assert shorter.block_hashes == hash_blocks([*range(start), *range(end, 4000)], 576)


def test_rehash_starts_at_the_first_of_several_cuts(cfg: CPConfig, clock: FakeClock) -> None:
    """A later start would keep hashes of blocks that the prompt no longer has, and predict hits that cannot happen."""
    ctx = request(clock, P5, n_total=6000, n_hit=1152, rag_chunk_offsets=((600, 1800), (3000, 5000)))
    shorter, dropped = truncate_chunks(ctx, P5, 0.90, cfg)  # B_prefill_cap = 0
    assert dropped == ((3000, 5000), (600, 1800))
    # N_compute: 6,000 - 1,152 = 4,848, then 2,848, then 2,800 - 576 (600 cut back to a block boundary)
    assert (shorter.n_total, shorter.n_hit, shorter.n_compute) == (2800, 576, 2224)
    assert shorter.block_hashes == hash_blocks([*range(600), *range(1800, 3000), *range(5000, 6000)], 576)


def test_prompt_is_never_emptied(cfg: CPConfig, clock: FakeClock) -> None:
    """At psi 0.90 the cap of P5 is 0, so every chunk is dropped that can be."""
    whole = request(clock, P5, n_total=1000, rag_chunk_offsets=((0, 1000),))
    assert truncate_chunks(whole, P5, 0.90, cfg) == (whole, ())
    halves = request(clock, P5, n_total=1000, rag_chunk_offsets=((500, 1000), (0, 500)))
    shorter, dropped = truncate_chunks(halves, P5, 0.90, cfg)
    assert (shorter.n_total, dropped) == (500, ((0, 500),))
    assert shorter.rag_chunk_offsets == ((0, 500),)


def test_class_does_not_change_when_every_rag_token_is_dropped(cfg: CPConfig, clock: FakeClock) -> None:
    ctx = make_context(clock, tier=Tier.FREE, n_total=5000, rag_tokens=1000, rag_chunk_offsets=((0, 3000),))
    decision = decide(ctx, cluster(sm=0.90), cfg)
    assert decision.ctx.rag_tokens == 0  # 1,000 - 3,000, floored
    assert decision.priority_class is P5
    assert classify(decision.ctx) is P5


def test_token_ids_are_kept_only_for_a_shortened_prompt(cfg: CPConfig, clock: FakeClock) -> None:
    """Hop sends them to the workers exactly when they are there (SI-048)."""
    ctx = request(clock, P5, n_total=5000, rag_chunk_offsets=((1000, 4000),))
    untouched = decide(ctx, cluster(), cfg)
    assert (untouched.ctx.token_ids, untouched.degraded) == (None, False)
    shortened = decide(ctx, cluster(sm=0.90), cfg)
    assert (shortened.dropped_chunks, shortened.degraded) == (((1000, 4000),), True)
    assert shortened.ctx.token_ids is not None
    assert len(shortened.ctx.token_ids) == shortened.ctx.n_total == 2000
    assert shortened.kv_tokens == 2000 + 100 + 1728
    assert "token_ids" not in repr(shortened)


# --------------------------------------------------------------------------- output clamping


@pytest.mark.parametrize(
    ("pclass", "psi", "requested", "granted"),
    [
        (P3, 0.8599, 1024, 1024),
        (P3, 0.86, 1024, 512),
        (P4, 0.86, 513, 512),
        (P5, 0.86, 512, 512),
        (P5, 0.86, 100, 100),
        (P0, 0.95, 1024, 1024),
        (P1, 0.95, 1024, 1024),
        (P2, 0.95, 1024, 1024),
    ],
)
def test_output_clamp(
    cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, psi: float, requested: int, granted: int
) -> None:
    decision = decide(request(clock, pclass, max_tokens=requested), cluster(sm=psi), cfg)
    assert decision.ctx.max_tokens == granted
    assert decision.max_tokens_clamped == decision.degraded == (granted < requested)
    assert decision.kv_tokens == 1000 + granted + 1728


# --------------------------------------------------------------------------- tenant KV share cap


@pytest.mark.parametrize(
    ("pclass", "cap_tokens"),
    [(P2, 123_552), (P4, 41_184)],  # 0.15 and 0.05 of 823,680
)
def test_tenant_cap(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, cap_tokens: int) -> None:
    ctx, room = request(clock, pclass), cap_tokens - 2828
    assert decide(ctx, cluster(sm=0.85), cfg, kv_tokens=room).tenant_cap_tokens == cap_tokens
    rejection = refused(ctx, cluster(sm=0.85), cfg, kv_tokens=room + 1)
    assert (rejection.reason, rejection.http_status) == ("tenant_kv_share_exceeded", 429)
    assert decide(ctx, cluster(sm=0.8499), cfg, kv_tokens=room + 1).tenant_cap_tokens is None


def test_draining_node_counts_for_the_tenant_cap_only(cfg: CPConfig, clock: FakeClock) -> None:
    """KV_tenant includes the reservations on it, so KV_cluster,total is 2 * 823,680 and the Paid cap 247,104."""
    draining = make_node("d1", NodeRole.DECODE, state=WorkerState.DRAINING)
    snap = make_snapshot(*cluster(sm=0.85).nodes.values(), draining)
    ctx, room = request(clock, P2), 247_104 - 2828
    assert decide(ctx, snap, cfg, kv_tokens=room).tenant_cap_tokens == 247_104
    assert refused(ctx, snap, cfg, kv_tokens=room + 1).reason == "tenant_kv_share_exceeded"
    # The ceiling stays the one of test_kv_ceiling: new requests cannot use the draining node.
    full = make_snapshot(*cluster(kv_decode=0.85).nodes.values(), draining)
    assert decide(request(clock, P4, n_total=6408), full, cfg).priority_class is P4
    assert refused(request(clock, P4, n_total=6409), full, cfg).reason == "kv_ceiling_exceeded"


# --------------------------------------------------------------------------- trajectory gate


@pytest.mark.parametrize(
    ("pclass", "needed"),
    [
        # theta * k_avg * (N_std + p_rag * N_rag) = theta * 6 * (3,000 + 0.5 * 6,000) = theta * 36,000
        (P4, 46_800),
        (P5, 46_800),
        (P1, 18_000),
        (P2, 18_000),
    ],
)
def test_turn1_trajectory_gate(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, needed: int) -> None:
    ctx = request(clock, pclass)
    assert decide(ctx, cluster(capacity=2 * needed), cfg).priority_class is pclass  # half of it is free
    rejection = refused(ctx, cluster(capacity=2 * needed - 2), cfg)
    assert (rejection.reason, rejection.http_status) == ("shed_turn1_gate", 503)
    decide(replace(ctx, session_turn=2), cluster(capacity=2 * needed - 2), cfg)  # an active session is not gated


# --------------------------------------------------------------------------- phase-split shedding


def prefill_bound(sm: float = 0.94, hbm: float = 0.5) -> ClusterSnapshot:
    return cluster(sm=sm, hbm=hbm)


def decode_bound(hbm: float = 0.94, sm: float = 0.5) -> ClusterSnapshot:
    return cluster(sm=sm, hbm=hbm)


def test_prefill_bound_sheds_uncached_free_rag(cfg: CPConfig, clock: FakeClock) -> None:
    ctx = request(clock, P5, n_total=4097)
    rejection = refused(ctx, prefill_bound(), cfg)
    assert (rejection.reason, rejection.http_status, rejection.message) == ("shed_pressure", 503, PREFILL_SHORT)
    decide(request(clock, P1, n_total=4097), prefill_bound(), cfg)  # not Free
    for other, snap in (
        (request(clock, P5, n_total=4096), prefill_bound()),
        (request(clock, P4, n_total=4097), prefill_bound()),  # not RAG
        (ctx, prefill_bound(sm=0.93)),
        (ctx, prefill_bound(hbm=0.75)),
    ):  # not this check, but WRED: P_base is 1 there, and N_compute above N_ref (SI-009)
        assert refused(other, snap, cfg).message == OVERLOADED


@pytest.mark.parametrize(("pclass", "is_rag"), [(P3, True), (P5, True), (P3, False), (P4, False)])
@pytest.mark.parametrize(
    ("n_total", "n_hit", "max_tokens", "shed_by"),
    [
        # cache-warm: H_cache > 0.7
        (20_000, 14_400, 100, None),  # 0.72, N_compute 5,600
        (17_279, 12_096, 100, None),  # 0.70004, N_compute 5,183
        (17_280, 12_096, 100, PREFILL_SHORT),  # exactly 0.7
        (20_000, 13_824, 100, PREFILL_SHORT),  # 0.6912
        (11_519, 8064, 100, None),  # 0.70006, N_compute 3,455
        (11_520, 8064, 100, OVERLOADED),  # exactly 0.7, N_compute 3,456
        # decode-heavy: max_tokens >= N_compute
        (100, 0, 100, None),
        (101, 0, 100, OVERLOADED),
        (512, 0, 4000, None),  # clamped to 512 output tokens
        (513, 0, 4000, OVERLOADED),
    ],
)
def test_prefill_bound_exempts_cache_warm_and_decode_heavy_turns(
    cfg: CPConfig,
    clock: FakeClock,
    pclass: PriorityClass,
    is_rag: bool,
    n_total: int,
    n_hit: int,
    max_tokens: int,
    shed_by: str | None,
) -> None:
    """Every such Free turn skips WRED too, at any N_compute (§3.4). The draw sheds whenever P_shed is above 0."""
    ctx = request(clock, pclass, is_rag=is_rag, n_total=n_total, n_hit=n_hit, max_tokens=max_tokens)
    if shed_by == PREFILL_SHORT and not is_rag:
        shed_by = OVERLOADED  # the phase-split shed is for RAG requests only
    if shed_by is None:
        assert decide(ctx, prefill_bound(), cfg, u=0.0).priority_class is pclass
    else:
        assert refused(ctx, prefill_bound(), cfg, u=0.0).message == shed_by


def test_only_free_turns_are_exempt_and_only_while_prefill_bound(cfg: CPConfig, clock: FakeClock) -> None:
    def warm(pclass: PriorityClass, **fields: object) -> RequestContext:
        return request(clock, pclass, n_total=20_000, n_hit=14_400, **fields)

    decide(warm(P5), prefill_bound(), cfg, u=0.0)
    for pclass in (P0, P1, P2):  # at psi 0.98, where P_base is above 0 for every Paid class
        assert refused(warm(pclass), prefill_bound(sm=0.98), cfg, u=0.0).message == OVERLOADED
        decode_heavy = request(clock, pclass, n_total=100)
        assert refused(decode_heavy, prefill_bound(sm=0.98), cfg, u=0.0).message == OVERLOADED
    for snap in (prefill_bound(sm=0.93), prefill_bound(hbm=0.75), decode_bound()):
        assert refused(warm(P5), snap, cfg, u=0.0).message == OVERLOADED


def test_other_checks_still_apply_to_an_exempt_turn(cfg: CPConfig, clock: FakeClock) -> None:
    ctx = request(clock, P5, n_total=100, jct_budget_ms=1000.0)  # decode-heavy; 100 + 100 + 1,728 KV tokens
    decision = decide(ctx, prefill_bound(), cfg, kv_tokens=39_256, u=0.0)  # the Free cap: 41,184
    with pytest.raises(Rejection, match="shed_slo_slack"):
        check_slack(
            decision, 1001.0, now_mono_ms=clock.now_ms, recent_rejections=0, rng=FixedRandom(0.0), cfg=cfg.admit
        )
    assert refused(ctx, prefill_bound(), cfg, kv_tokens=39_257, u=0.0).reason == "tenant_kv_share_exceeded"
    assert refused(ctx, cluster(sm=0.94, kv_decode=0.82), cfg, u=0.0).reason == "kv_ceiling_exceeded"
    almost_full = cluster(sm=0.94, kv_decode=0.78, capacity=200_000)  # 44,000 free tokens < 46,800
    assert refused(ctx, almost_full, cfg, u=0.0).reason == "shed_turn1_gate"
    with_chunk = request(clock, P5, n_total=5000, rag_chunk_offsets=((100, 5000),))  # exempt once it is shortened
    assert decide(with_chunk, prefill_bound(), cfg, u=0.0).dropped_chunks == ((100, 5000),)


def test_prefill_bound_judges_decode_heaviness_after_the_clamp(cfg: CPConfig, clock: FakeClock) -> None:
    """Prefill-bound implies psi > 0.93, where Free output is clamped to 512, so N_compute > 4,096 always wins."""
    ctx = request(clock, P5, n_total=5000, max_tokens=6000)
    assert refused(ctx, prefill_bound(), cfg).message == PREFILL_SHORT


def test_decode_bound_sheds_high_output_free_requests(cfg: CPConfig, clock: FakeClock) -> None:
    rejection = refused(request(clock, P3, max_tokens=2049), decode_bound(), cfg)
    assert (rejection.reason, rejection.http_status, rejection.message) == ("shed_pressure", 503, DECODE_SHORT)
    assert decide(request(clock, P3, max_tokens=2048), decode_bound(), cfg).ctx.max_tokens == 512
    assert decide(request(clock, P0, max_tokens=8000), decode_bound(), cfg).ctx.max_tokens == 8000
    for snap in (decode_bound(hbm=0.93), decode_bound(sm=0.75)):  # not decode-bound: only clamped
        assert decide(request(clock, P3, max_tokens=2049), snap, cfg).ctx.max_tokens == 512


def test_decode_bound_relaxes_wred_for_rag(cfg: CPConfig, clock: FakeClock) -> None:
    """P1 at psi 0.945 with 8,192 uncached tokens: P_shed 0.5 instead of 0.812 (SI-049)."""
    rag = request(clock, P1, n_total=8192)
    decide(rag, decode_bound(hbm=0.945), cfg, u=0.6)
    refused(rag, decode_bound(hbm=0.945), cfg, u=0.49)
    refused(rag, prefill_bound(sm=0.945), cfg, u=0.6)
    short = request(clock, P1, n_total=512)  # 0.308 in both cases
    refused(short, decode_bound(hbm=0.945), cfg, u=0.30)
    decide(short, decode_bound(hbm=0.945), cfg, u=0.31)
    refused(request(clock, P2, n_total=8192), decode_bound(hbm=0.96), cfg, u=0.6)  # not RAG: still 0.707


# --------------------------------------------------------------------------- check order


def test_first_failing_check_names_the_reason(cfg: CPConfig, clock: FakeClock) -> None:
    """SI-014: degradation, tenant cap, ceiling, trajectory, phase-split, then WRED. Each step repairs one check."""
    ctx = request(clock, P4, max_tokens=4000)  # high output
    full = cluster(kv_decode=0.95, hbm=0.95, sm=0.5, capacity=200_000)  # caps Free tenants at 10,000 tokens
    assert refused(ctx, full, cfg, kv_tokens=10_000, u=0.0).reason == "tenant_kv_share_exceeded"
    assert refused(ctx, full, cfg, u=0.0).reason == "kv_ceiling_exceeded"
    fuller_than_a_session = cluster(kv_decode=0.80, hbm=0.95, capacity=200_000)  # 40,000 free tokens < 46,800
    assert refused(ctx, fuller_than_a_session, cfg, u=0.0).reason == "shed_turn1_gate"
    decode_bound_only = cluster(kv_decode=0.80, hbm=0.95)
    assert refused(ctx, decode_bound_only, cfg, u=0.0).message == DECODE_SHORT
    assert refused(replace(ctx, max_tokens=100), decode_bound_only, cfg, u=0.0).message == OVERLOADED


# --------------------------------------------------------------------------- slack


@pytest.mark.parametrize(
    ("pclass", "predicted_ms", "ok"),
    [
        # sigma = (10,000 - 1,000) - predicted
        (P2, 9000.0, True),
        (P2, 9001.0, False),
        (P3, 9001.0, False),
        (P0, 9001.0, True),
        (P0, 11_500.0, True),  # sigma = -2,500, the edge of the grace window
        (P0, 11_501.0, False),
    ],
)
def test_slack(cfg: CPConfig, clock: FakeClock, pclass: PriorityClass, predicted_ms: float, ok: bool) -> None:
    decision = decide(request(clock, pclass, jct_budget_ms=10_000.0), cluster(), cfg)
    clock.advance(1000.0)  # since arrival

    def check() -> None:
        check_slack(
            decision,
            predicted_ms,
            now_mono_ms=clock.monotonic_ms(),
            recent_rejections=0,
            rng=FixedRandom(0.0),
            cfg=cfg.admit,
        )

    if ok:
        check()
        return
    with pytest.raises(Rejection) as caught:
        check()
    assert (caught.value.stage, caught.value.reason, caught.value.http_status) == ("admit", "shed_slo_slack", 503)


def test_no_jct_budget_means_no_slack_check(cfg: CPConfig, clock: FakeClock) -> None:
    decision = decide(request(clock, P5), cluster(), cfg)
    check_slack(
        decision, float("inf"), now_mono_ms=clock.now_ms, recent_rejections=0, rng=FixedRandom(0.0), cfg=cfg.admit
    )


# --------------------------------------------------------------------------- backoff and retention


@pytest.mark.parametrize(
    ("pclass", "psi", "attempt", "upper"),
    [
        # min(60, 1 * 2^(rank + min(attempt, 4)) * (1 + 4 * clip((psi - 0.80) / 0.20, 0, 1)))
        (P0, 0.50, 0, 1),
        (P0, 1.00, 0, 5),
        (P1, 0.80, 0, 2),
        (P3, 0.90, 1, 48),  # 2^4 * 3
        (P2, 0.50, 3, 32),
        (P0, 0.50, 4, 16),
        (P0, 0.50, 100, 16),
        (P5, 0.50, 0, 32),
        (P5, 1.00, 4, 60),  # 2,560 capped
    ],
)
def test_retry_after(cfg: CPConfig, pclass: PriorityClass, psi: float, attempt: int, upper: int) -> None:
    """max(1, ceil(u * upper)) with u = 1 - random(), which is never 0 (SI-012)."""
    for draw, expected in ((0.0, upper), (0.5, max(1, -(-upper // 2))), (0.999999, 1)):
        assert retry_after_s(pclass, psi, attempt, cfg.admit, FixedRandom(draw)) == expected


@pytest.mark.parametrize(
    ("pclass", "n_sunk", "h_cache", "n_compute", "expected"),
    [
        # w_tier + 1.0 * ln(1 + N_sunk) + 2.0 * H_cache - 0.5 * N_compute / 1024
        (P0, 0, 0.0, 0, 6.0),
        (P5, 0, 0.5, 2048, 1.0),  # 1 + 1 - 1
        (P3, 1023, 0.0, 1024, 9.431472),  # 3 + ln(1024) - 0.5
    ],
)
def test_retention_score(
    cfg: CPConfig, pclass: PriorityClass, n_sunk: int, h_cache: float, n_compute: int, expected: float
) -> None:
    score = retention_score(pclass, n_sunk=n_sunk, h_cache=h_cache, n_compute=n_compute, cfg=cfg.admit)
    assert score == pytest.approx(expected, abs=1e-6)


def test_rejection_history() -> None:
    history = RejectionHistory(AdmitConfig(rejection_window_ms=1000.0, rejection_tenants_max=2))
    assert history.count("a", 0.0) == 0
    history.add("a", 0.0)
    history.add("a", 900.0)
    assert history.count("a", 1899.0) == 2  # counted from the last rejection
    assert history.count("a", 1900.0) == 0
    history.add("a", 1900.0)
    assert history.count("a", 1900.0) == 1
    history.reset("a")
    history.reset("never seen")
    assert history.count("a", 1900.0) == 0

    for tenant in ("a", "b", "a", "c"):  # "b" is the one that was rejected longest ago
        history.add(tenant, 2000.0)
    assert [history.count(tenant, 2000.0) for tenant in ("a", "b", "c")] == [2, 0, 1]


# --------------------------------------------------------------------------- controller


class StaleStore(InMemoryStateStore):
    """Lets other tasks run between reading a tenant's total and acting on it, as a network round trip does."""

    def __init__(self) -> None:
        super().__init__()
        self.reads = 0

    async def reserved_tokens(self, tenant_id: str, now_ms: float) -> int:
        self.reads += 1
        total = await super().reserved_tokens(tenant_id, now_ms)
        await asyncio.sleep(0)
        return total


@pytest.fixture
def kv_store() -> StaleStore:
    return StaleStore()


@pytest.fixture
def ledger(kv_store: StaleStore, clock: FakeClock, metrics: CPMetrics) -> TenantKVLedger:
    return TenantKVLedger(kv_store, clock=clock, metrics=metrics, label_top_n=2)


class Admission(AdmissionController):
    """With the snapshot that the collector would hold."""

    snap = cluster()

    async def admit_at(self, ctx: RequestContext, snap: ClusterSnapshot) -> AdmitDecision:
        self.snap = snap
        return await self.admit(ctx)


@pytest.fixture
async def controller(
    cfg: CPConfig,
    clock: FakeClock,
    metrics: CPMetrics,
    kv_store: StaleStore,
    ledger: TenantKVLedger,
    pending: PendingRequests,
) -> Admission:
    """It has already admitted a turn of the session `s-1` of `tenant-a`."""
    await kv_store.record_session("tenant-a", "s-1", 3600, clock.monotonic_ms())
    admission: Admission = Admission(
        cfg,
        store=kv_store,
        ledger=ledger,
        pending=pending,
        snapshot=lambda: admission.snap,
        clock=clock,
        rng=FixedRandom(0.0),
        metrics=metrics,
    )
    return admission


async def test_admission_reserves_the_degraded_size(
    controller: Admission,
    ledger: TenantKVLedger,
    pending: PendingRequests,
    clock: FakeClock,
    registry: CollectorRegistry,
) -> None:
    ctx = request(clock, P3, max_tokens=1024)
    decision = await controller.admit_at(ctx, cluster(sm=0.86))
    assert decision.kv_tokens == 3240  # 1,000 + 512 + 1,728
    assert await ledger.reserved_tokens("tenant-a") == 3240
    assert touched(registry) == {}
    clock.advance(64_999.0)  # the lease: 60 s to the deadline + 5 s (redis.lease_margin_ms)
    assert (await ledger.reserved_tokens("tenant-a"), pending.expire(clock.now_ms)) == (3240, 0)
    clock.advance(1.0)
    assert (await ledger.reserved_tokens("tenant-a"), pending.expire(clock.now_ms)) == (0, 1)


async def test_lease_counts_what_is_left_of_the_deadline(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock
) -> None:
    ctx = request(clock, P2)
    clock.advance(20_000.0)
    await controller.admit_at(ctx, cluster())
    clock.advance(44_999.0)
    assert await ledger.reserved_tokens("tenant-a") == 2828
    clock.advance(1.0)
    assert await ledger.reserved_tokens("tenant-a") == 0


async def test_ceiling_rejection_counts_protected_blocks(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock, registry: CollectorRegistry
) -> None:
    with pytest.raises(Rejection, match="kv_ceiling_exceeded"):
        await controller.admit_at(request(clock, P4, n_total=6409), cluster(kv_decode=0.85))
    # 15 blocks, as in test_kv_ceiling. Rejections and outcomes are counted by main's handler only.
    assert touched(registry) == {"llm_cp_kv_blocks_protected_total{tiered_ceiling_block,free}": 15.0}
    assert await ledger.reserved_tokens("tenant-a") == 0


async def test_pressure_shed_touches_no_counter(
    controller: Admission, clock: FakeClock, registry: CollectorRegistry
) -> None:
    with pytest.raises(Rejection, match="shed_pressure"):
        await controller.admit_at(request(clock, P4), cluster(sm=0.99))
    assert touched(registry) == {}


async def test_two_concurrent_requests_cannot_both_take_the_last_room(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock, registry: CollectorRegistry
) -> None:
    """Both see 37,000 reserved tokens, and another 2,828 fit under the Free cap of 41,184 only once."""
    identity = TenantIdentity(tenant_id="tenant-a", tier=Tier.FREE)
    await ledger.reserve(identity, "old", 37_000, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=823_680)
    snap = cluster(hbm=0.85)
    first, second = await asyncio.gather(
        *(controller.admit_at(request(clock, P3, request_id=f"r{i}"), snap) for i in range(2)), return_exceptions=True
    )
    assert isinstance(first, AdmitDecision)
    assert isinstance(second, Rejection)
    assert (second.reason, second.http_status, second.priority_class) == ("tenant_kv_share_exceeded", 429, "P3")
    assert touched(registry) == {"llm_cp_tenant_isolated_total{admit_kv_share_cap,free}": 1.0}
    assert await ledger.reserved_tokens("tenant-a") == 39_828


async def test_pure_cap_check_counts_isolation_once(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock, registry: CollectorRegistry
) -> None:
    await ledger.reserve(PAID, "old", 120_725, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=823_680)
    with pytest.raises(Rejection, match="tenant_kv_share_exceeded"):  # one token over 123,552
        await controller.admit_at(request(clock, P0), cluster(sm=0.85))
    assert touched(registry) == {"llm_cp_tenant_isolated_total{admit_kv_share_cap,paid}": 1.0}


async def test_total_is_read_only_while_a_cap_applies(
    controller: Admission, kv_store: StaleStore, clock: FakeClock
) -> None:
    """It costs a Redis round trip."""
    no_warm_decode = make_snapshot(
        make_node("p0", NodeRole.PREFILL, sm=0.85), make_node("d0", NodeRole.DECODE, state=WorkerState.DRAINING)
    )
    for snap, reads in ((cluster(sm=0.8499), 0), (no_warm_decode, 0), (cluster(sm=0.85), 1)):
        kv_store.reads = 0
        await controller.admit_at(request(clock, P2), snap)
        assert kv_store.reads == reads


async def test_admission_uses_the_snapshot_after_its_last_wait(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A poll changes the snapshot and the list of pending requests together, so both have to be of the same poll."""

    async def poll_meanwhile(_: str) -> int:
        controller.snap = cluster(hbm=0.85, kv_decode=0.94)
        return 0

    monkeypatch.setattr(ledger, "reserved_tokens", poll_meanwhile)
    with pytest.raises(Rejection, match="kv_ceiling_exceeded"):  # 0.94 is P2's ceiling
        await controller.admit_at(request(clock, P2), cluster(hbm=0.85))


async def test_slack_shed_credits_the_saved_prefill(
    controller: Admission, ledger: TenantKVLedger, clock: FakeClock, registry: CollectorRegistry
) -> None:
    ctx = request(clock, P2, n_total=1000, n_hit=576, jct_budget_ms=5000.0)
    decision = await controller.admit_at(ctx, cluster())
    clock.advance(1000.0)
    with pytest.raises(Rejection, match="shed_slo_slack"):
        await controller.check_slack(decision, 4001.0)
    assert touched(registry) == {
        "llm_cp_timeout_work_prevented_total{admit,insufficient_e2e_slack,paid}": 1.0,
        "llm_cp_saved_prefill_tokens_total{admit,paid}": 424.0,  # 1,000 - 576
    }
    await controller.check_slack(decision, 4000.0)
    assert await ledger.reserved_tokens("tenant-a") == 2828  # main's rejection handler releases it


async def test_repeated_rejections_back_off_until_a_dispatch(controller: Admission, clock: FakeClock) -> None:
    """P0 at psi 0.5 sheds only for slack: upper = 2^attempt seconds, and the draw gives all of it.

    Passing the slack check is not enough to start over, because the queue can still reject the request (SI-053).
    """
    ctx = request(clock, P0, jct_budget_ms=1000.0)

    async def attempt(predicted_ms: float) -> int:
        decision = await controller.admit_at(ctx, cluster())
        try:
            await controller.check_slack(decision, predicted_ms)
        except Rejection as rejection:
            return rejection.retry_after_s
        return 0

    assert [await attempt(9000.0) for _ in range(6)] == [1, 2, 4, 8, 16, 16]
    assert await attempt(100.0) == 0
    assert await attempt(9000.0) == 16
    await controller.dispatched(ctx)
    assert await attempt(9000.0) == 1
    assert await attempt(9000.0) == 2
    clock.advance(120_000.0)  # admit.rejection_window_ms
    assert await attempt(-200_000.0) == 0
    assert controller.rejections.count("tenant-a", clock.now_ms) == 0


async def test_rejections_before_placement_count_as_attempts(controller: Admission, clock: FakeClock) -> None:
    for expected in (20, 40, 60):  # P2 at psi 0.99: 4 * (1 + 4 * 0.95) = 19.2, doubled each time, capped at 60
        with pytest.raises(Rejection) as caught:
            await controller.admit_at(request(clock, P2), cluster(sm=0.99))
        assert caught.value.retry_after_s == pytest.approx(expected, abs=1)


async def test_client_messages_hold_no_request_content(controller: Admission, clock: FakeClock) -> None:
    ctx = request(clock, P5, n_total=5000, rag_chunk_offsets=((1000, 2000),))
    with pytest.raises(Rejection) as caught:
        await controller.admit_at(ctx, cluster(sm=0.90))
    shown = f"{caught.value!r} {vars(caught.value)}"
    assert "array" not in shown
    assert "tenant-a" not in shown


# --------------------------------------------------------------------------- pending requests (SI-050)


async def test_burst_sees_itself(
    controller: Admission, pending: PendingRequests, kv_store: StaleStore, clock: FakeClock
) -> None:
    """30 Free RAG requests against one snapshot, started at once by 30 tenants. All of them used to be admitted.

    Each takes 30,000 + 100 + 1,728 = 31,828 tokens, and 0.32 * 823,680 = 263,577 are left under P5's ceiling: 8 fit.
    """
    burst = [
        request(clock, P5, request_id=f"r{i}", tenant_id=f"t{i}", n_total=30_000, rag_tokens=20_000) for i in range(30)
    ]
    results = await asyncio.gather(*(controller.admit_at(ctx, cluster()) for ctx in burst), return_exceptions=True)
    assert [isinstance(result, AdmitDecision) for result in results] == [True] * 8 + [False] * 22
    assert {result.reason for result in results if isinstance(result, Rejection)} == {"kv_ceiling_exceeded"}
    assert pending.kv_tokens(cluster()) == 254_624  # 8 * 31,828

    pending.discard("r0")
    assert (await controller.admit_at(burst[8], cluster())).kv_tokens == 31_828


async def test_request_without_a_reservation_is_not_pending(
    controller: Admission,
    ledger: TenantKVLedger,
    pending: PendingRequests,
    kv_store: StaleStore,
    clock: FakeClock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refused by the pure check, refused by the store, or cancelled while it reserves."""
    with pytest.raises(Rejection, match="kv_ceiling_exceeded"):
        await controller.admit_at(request(clock, P4), cluster(kv_decode=0.86))
    assert pending.kv_tokens(cluster()) == 0

    async def refuse(*_: object) -> ReservationResult:
        assert pending.kv_tokens(cluster()) == 2828  # added before the store is asked
        return ReservationResult(accepted=False, tenant_total_tokens=0)

    monkeypatch.setattr(kv_store, "reserve", refuse)
    with pytest.raises(Rejection, match="tenant_kv_share_exceeded"):
        await controller.admit_at(request(clock, P2), cluster())
    assert pending.kv_tokens(cluster()) == 0

    async def hang(*_: object) -> ReservationResult:
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(kv_store, "reserve", hang)
    admission = asyncio.create_task(controller.admit_at(request(clock, P2), cluster()))
    await asyncio.sleep(0)
    assert pending.kv_tokens(cluster()) == 2828
    admission.cancel()
    with pytest.raises(asyncio.CancelledError):
        await admission
    assert pending.kv_tokens(cluster()) == 0


# --------------------------------------------------------------------------- verified session turns (SI-054)


class Replica:
    """A control-plane process with its own memory. Requests are Paid, about one 1,000-token prompt each."""

    def __init__(self, cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, store: StateStore) -> None:
        self.clock = clock
        ledger = TenantKVLedger(store, clock=clock, metrics=metrics, label_top_n=2)
        self.controller: Admission = Admission(
            cfg,
            store=store,
            ledger=ledger,
            pending=PendingRequests(cfg.telemetry),
            snapshot=lambda: self.controller.snap,
            clock=clock,
            rng=FixedRandom(0.0),
            metrics=metrics,
        )
        self.requests = 0

    async def turn(
        self,
        session_turn: int,
        session_id: str | None = "s",
        *,
        finish: bool = True,
        snap: ClusterSnapshot | None = None,
        **fields: object,
    ) -> AdmitDecision:
        """Admit a request, and with `finish` take it through the slack check to its dispatch."""
        self.requests += 1
        ctx = make_context(
            self.clock,
            request_id=f"req-{self.requests}",
            session_id=session_id,
            session_turn=session_turn,
            jct_budget_ms=10_000.0,
            **fields,  # type: ignore[arg-type]
        )
        decision = await self.controller.admit_at(ctx, snap or cluster())
        if finish:
            await self.controller.check_slack(decision, 1000.0)
            await self.controller.dispatched(decision.ctx)
        return decision


@pytest.fixture(params=["memory", "redis"])
def replica(
    request: pytest.FixtureRequest, cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, redis: FakeAsyncRedis
) -> Replica:
    store = RedisStateStore(redis, cfg.redis) if request.param == "redis" else InMemoryStateStore(cfg.redis)
    return Replica(cfg, clock, metrics, store)


async def test_later_turn_counts_only_after_an_admitted_one(replica: Replica) -> None:
    claimed = await replica.turn(2)
    assert (claimed.priority_class, claimed.ctx.session_turn) == (P2, 1)
    active = await replica.turn(2)
    assert (active.priority_class, active.ctx.session_turn) == (P0, 2)
    assert (await replica.turn(9)).ctx.session_turn == 9
    assert (await replica.turn(1)).priority_class is P2
    assert (await replica.turn(2, "another session")).priority_class is P2
    assert (await replica.turn(2, tenant_id="tenant-b")).priority_class is P2


@pytest.mark.parametrize("session_id", [None, ""])
async def test_turn_without_a_session_id_is_the_first(replica: Replica, session_id: str | None) -> None:
    for _ in range(2):
        assert (await replica.turn(2, session_id)).ctx.session_turn == 1


async def test_shed_turn_does_not_register_its_session(replica: Replica) -> None:
    waiting = await replica.turn(1, finish=False)
    await replica.controller.check_slack(waiting, 1000.0)  # the queue can still shed it
    with pytest.raises(Rejection, match="shed_slo_slack"):
        await replica.controller.check_slack(await replica.turn(1, finish=False), 10_001.0)
    with pytest.raises(Rejection, match="kv_ceiling_exceeded"):
        await replica.turn(1, snap=cluster(kv_decode=0.94))
    assert (await replica.turn(2, finish=False)).priority_class is P2
    await replica.turn(1)
    assert (await replica.turn(2)).priority_class is P0


async def test_every_admitted_turn_keeps_the_session_active(replica: Replica) -> None:
    await replica.turn(1)
    for _ in range(2):
        replica.clock.advance(3_599_000.0)  # admit.session_ttl_sec is 3,600
        assert (await replica.turn(2)).priority_class is P0
    replica.clock.advance(3_600_001.0)
    assert (await replica.turn(2)).priority_class is P2


async def test_false_claim_gets_every_rule_of_a_first_turn(replica: Replica) -> None:
    """Free, with 46,799 free KV tokens: too few to start a session, which needs 1.3 * 36,000 = 46,800."""
    nearly_full = cluster(capacity=93_598)
    with pytest.raises(Rejection) as caught:
        await replica.turn(2, tier=Tier.FREE, snap=nearly_full)
    assert (caught.value.reason, caught.value.priority_class) == ("shed_turn1_gate", "P4")
    assert caught.value.retry_after_s == 16  # 2^4 for P4; P3 would get 8
    await replica.turn(1, tier=Tier.FREE)
    active = await replica.turn(2, tier=Tier.FREE, snap=nearly_full)
    assert (active.priority_class, active.ctx.session_turn) == (P3, 2)


async def test_restart_keeps_sessions_only_with_redis(
    cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, redis: FakeAsyncRedis, server: FakeServer
) -> None:
    def start() -> Replica:
        return Replica(cfg, clock, metrics, RedisStateStore(redis, cfg.redis))

    before = start()
    await before.turn(1)
    assert (await start().turn(2)).priority_class is P0
    server.connected = False
    assert (await start().turn(2)).priority_class is P2
    assert (await before.turn(2)).priority_class is P0  # it admitted the session itself


# --------------------------------------------------------------------------- exported tenant shares


def shares(registry: CollectorRegistry) -> dict[tuple[str, str], float]:
    return {
        (s.labels["tenant_id"], s.labels["tier"]): s.value
        for family in registry.collect()
        for s in family.samples
        if s.name == "llm_cp_tenant_kv_share_ratio"
    }


async def test_share_gauge_names_the_largest_tenants(ledger: TenantKVLedger, registry: CollectorRegistry) -> None:
    """`label_top_n` is 2 here. The rest add up under `__other__`, per tier."""

    async def reserve(tenant_id: str, tier: Tier, tokens: int) -> None:
        identity = TenantIdentity(tenant_id=tenant_id, tier=tier)
        await ledger.reserve(
            identity, f"{tenant_id}-{tokens}", tokens, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000
        )

    await reserve("a", Tier.PAID, 100)
    await reserve("b", Tier.FREE, 50)
    assert shares(registry) == {("a", "paid"): 0.1, ("b", "free"): 0.05}
    await reserve("c", Tier.FREE, 20)
    await reserve("d", Tier.FREE, 30)
    await reserve("e", Tier.PAID, 10)
    assert shares(registry) == {
        ("a", "paid"): 0.1,
        ("b", "free"): 0.05,
        ("__other__", "free"): 0.05,  # c + d
        ("__other__", "paid"): 0.01,  # e
    }
    await reserve("c", Tier.FREE, 60)  # now 80 in total, which pushes b out
    assert shares(registry) == {
        ("a", "paid"): 0.1,
        ("c", "free"): 0.08,
        ("__other__", "free"): 0.08,  # b + d
        ("__other__", "paid"): 0.01,
    }
    assert await ledger.release("a", "a-100") == 100
    assert shares(registry) == {("c", "free"): 0.08, ("b", "free"): 0.05, ("__other__", "free"): 0.03, **OTHER_PAID}
    for tenant_id, request_id in (("b", "b-50"), ("c", "c-20"), ("c", "c-60"), ("d", "d-30"), ("e", "e-10")):
        await ledger.release(tenant_id, request_id)
    assert shares(registry) == {}


OTHER_PAID = {("__other__", "paid"): 0.01}


async def test_share_uses_the_last_known_cluster_size(ledger: TenantKVLedger, registry: CollectorRegistry) -> None:
    """Without a WARM decode node the size is 0, which would make every share meaningless."""
    await ledger.reserve(PAID, "r1", 100, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=0)
    assert shares(registry) == {}
    await ledger.reserve(PAID, "r2", 100, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000)
    await ledger.reserve(PAID, "r3", 100, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=0)
    assert shares(registry) == {("tenant-a", "paid"): 0.3}


async def test_ledger_release_is_idempotent(ledger: TenantKVLedger, registry: CollectorRegistry) -> None:
    await ledger.reserve(PAID, "r1", 100, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000)
    assert await ledger.renew("tenant-a", "r1", 1e6)
    assert [await ledger.release("tenant-a", "r1") for _ in range(2)] == [100, 0]
    assert await ledger.release("tenant-b", "never reserved") == 0
    assert not await ledger.renew("tenant-a", "r1", 1e6)
    assert shares(registry) == {}


async def test_share_counts_draining_nodes(
    controller: Admission, clock: FakeClock, registry: CollectorRegistry
) -> None:
    """As in the tenant cap. Without them the share would double when one of two nodes starts to drain."""
    draining = make_node("d1", NodeRole.DECODE, state=WorkerState.DRAINING)
    await controller.admit_at(request(clock, P2), make_snapshot(*cluster().nodes.values(), draining))
    assert shares(registry) == {("tenant-a", "paid"): pytest.approx(0.00171669, abs=1e-8)}  # 2,828 / (2 * 823,680)


async def test_cancelled_release_updates_the_share(
    ledger: TenantKVLedger, kv_store: StaleStore, registry: CollectorRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def cancelled(*_: object) -> None:
        raise asyncio.CancelledError

    for request_id, tokens in (("r1", 100), ("r2", 50)):
        await ledger.reserve(PAID, request_id, tokens, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000)
    monkeypatch.setattr(kv_store, "release", cancelled)
    for request_id, left in (("r1", {("tenant-a", "paid"): 0.05}), ("r1", {("tenant-a", "paid"): 0.05}), ("r2", {})):
        with pytest.raises(asyncio.CancelledError):
            await ledger.release("tenant-a", request_id)
        assert shares(registry) == left


async def test_late_release_reply_does_not_bring_a_tenant_back(
    ledger: TenantKVLedger, kv_store: StaleStore, registry: CollectorRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reply to r1 was computed while r2 still held tokens, and arrives after r2 is gone."""
    release, answer_r1 = kv_store.release, asyncio.Event()

    async def delayed(tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult:
        result = await release(tenant_id, request_id, now_ms)
        if request_id == "r1":
            await answer_r1.wait()
        return result

    for request_id, tokens in (("r1", 100), ("r2", 50)):
        await ledger.reserve(PAID, request_id, tokens, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000)
    monkeypatch.setattr(kv_store, "release", delayed)
    late = asyncio.create_task(ledger.release("tenant-a", "r1"))
    await asyncio.sleep(0)
    await ledger.release("tenant-a", "r2")
    answer_r1.set()
    await late
    assert shares(registry) == {}


async def test_share_ends_with_the_last_known_lease(
    ledger: TenantKVLedger, clock: FakeClock, registry: CollectorRegistry
) -> None:
    """A tenant whose requests were never released would otherwise be exported forever."""

    async def another_tenant(request_id: str) -> None:
        other = TenantIdentity(tenant_id="other", tier=Tier.PAID)
        await ledger.reserve(other, request_id, 10, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=1000)

    await ledger.reserve(PAID, "r1", 100, lease_ms=1000.0, cap_tokens=None, cluster_kv_tokens=1000)
    await ledger.reserve(PAID, "r2", 100, lease_ms=500.0, cap_tokens=None, cluster_kv_tokens=1000)
    clock.advance(999.0)  # r2 has ended, r1 has not
    await another_tenant("r3")
    assert ("tenant-a", "paid") in shares(registry)
    await ledger.renew("tenant-a", "r1", 1000.0)
    clock.advance(999.0)
    await another_tenant("r4")
    assert ("tenant-a", "paid") in shares(registry)
    clock.advance(1.0)
    await another_tenant("r5")
    assert shares(registry) == {("other", "paid"): 0.03}
