"""Placement math, eviction risk, fast lane, steering and the `Placer` (CLAUDE.md Part 3 §2).

Golden numbers are for one A100 40GB per worker: 823,680 KV tokens, which are 26,990,346,240 bytes.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry

from control_plane.capabilities.admit import RejectionHistory, truncate_chunks
from control_plane.capabilities.place import (
    OutputLengths,
    PairScores,
    Placement,
    Placer,
    RequestFeatures,
    Steering,
    migrate,
    place,
    score_pairs,
)
from control_plane.config import CPConfig
from control_plane.models import (
    CacheTier,
    ClusterSnapshot,
    LinkTelemetry,
    NodeTelemetry,
    PriorityClass,
    Rejection,
    Tier,
    TrafficClass,
    WorkerState,
    WorkloadType,
)
from control_plane.telemetry.collector import POOL_NODE, PairLoad, PendingRequests, hash_blocks
from control_plane.telemetry.metrics import CPMetrics
from control_plane.tests.conftest import (
    LINK,
    FakeClock,
    FixedRandom,
    Flow,
    PrefixIndex,
    admitted,
    cluster,
    decode_node,
    make_context,
    occupy,
    prefill_node,
    prompt,
    touched,
)

P0, P1, P2, P3, P4, P5 = PriorityClass
INTERACTIVE, RAG_HEAVY, BATCH = TrafficClass


def request(**changes: Any) -> RequestFeatures:
    """4,000 prompt and 200 output tokens at low pressure, with nothing cached."""
    features = RequestFeatures(
        n_total=4000,
        n_out_est=200,
        priority_class=P2,
        traffic_class=INTERACTIVE,
        psi=0.5,
        hbm_prefix_tokens={},
        pool_prefix_tokens=0,
        decode_prefix_tokens={},
    )
    return replace(features, **changes)


def chosen(features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> Placement:
    placement = place(features, snap, cfg)
    assert isinstance(placement, Placement)
    return placement


def pair(features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> tuple[str, str]:
    placement = chosen(features, snap, cfg)
    return placement.prefill, placement.decode


def with_place(cfg: CPConfig, **fields: float) -> CPConfig:
    return cfg.model_copy(update={"place": cfg.place.model_copy(update=fields)})


def without_state(cfg: CPConfig) -> CPConfig:
    """An attention-only model with the same weights."""
    no_state = {"s_state_bytes": 0.0, "state_copies_prefill": 0, "state_copies_decode": 0}
    model = cfg.model.model_copy(update=no_state)
    return cfg.model_copy(update={"model": model})


def test_placement_constants_match_spec(cfg: CPConfig) -> None:
    place = cfg.place

    # Phi_OOM = inf above 0.92 projected KV utilization, 0.96 for P0
    assert (place.oom_limit, place.oom_limit_p0) == (0.92, 0.96)
    # Psi_evict = max(0, dB_new - B_free) * (1 + 10 * R_prot)
    assert place.evict_protected_weight == 10.0
    # Psi_fastlane, interactive: 0.25 * Q_tokens + 8.0 * |B_decode|
    assert (place.fastlane_queue_weight, place.fastlane_batch_weight) == (0.25, 8.0)
    # Psi_fastlane, non-interactive: +500.0 when psi >= 0.90 and Q_tokens < 1024
    assert place.fastlane_reserve_psi == 0.90
    assert place.fastlane_reserve_queue_tokens == 1024
    assert place.fastlane_reserve_penalty == 500.0


# --------------------------------------------------------------------------- T_TTFT


@pytest.mark.parametrize(
    ("node", "cached", "exec_ms"),
    [
        # (Q_tokens + N_compute) / (10,000 tokens/s * (1 - 0.5 * rho_SM))
        ({"sm_active": 0.0}, 0, 400.0),  # 4,000 / 10,000
        ({"sm_active": 0.5}, 0, 533.333333),  # 4,000 / 7,500
        ({"sm_active": 1.0}, 0, 800.0),  # 4,000 / 5,000
        ({"queued_prefill_tokens": 1000}, 0, 666.666667),  # 5,000 / 7,500
        ({"queued_prefill_tokens": 1000}, 1152, 513.066667),  # (1,000 + 4,000 - 1,152) / 7,500
    ],
)
def test_prefill_execution_time(cfg: CPConfig, node: dict[str, Any], cached: int, exec_ms: float) -> None:
    scores = score_pairs(request(hbm_prefix_tokens={"p0": cached}), cluster(prefill_node(**node), decode_node()), cfg)
    assert scores.prefill[0].exec_ms == pytest.approx(exec_ms)
    assert scores.prefill[0].n_compute == 4000 - cached
    assert scores.ttft_ms[0, 0] == pytest.approx(exec_ms + 187.695104)  # and the transfer to d0


@pytest.mark.parametrize(
    ("pool_bps", "n_hit_pool", "n_compute", "exec_ms", "fetch_ms"),
    [
        (0.0, 0, 2848, 379.733333, 0.0),  # a worker with `enable_lookup: false`
        (1e8, 1152, 1696, 226.133333, 943.7184),  # (1,152 * 32,768 + 56,623,104) / B_pool, slower than computing them
        (1.25e9, 1152, 1696, 226.133333, 75.497472),
    ],
)
def test_every_pool_hit_is_fetched_on_a_worker_that_looks_up_the_pool(
    cfg: CPConfig, pool_bps: float, n_hit_pool: int, n_compute: int, exec_ms: float, fetch_ms: float
) -> None:
    """1,152 tokens are in HBM and 2,304 in the pool, so the pool adds 1,152 (SI-002)."""
    features = request(hbm_prefix_tokens={"p0": 1152}, pool_prefix_tokens=2304)
    scores = score_pairs(features, cluster(prefill_node(pool_bandwidth_bps=pool_bps), decode_node()), cfg)
    terms = scores.prefill[0]
    assert (terms.n_hit_hbm, terms.n_hit_pool, terms.n_compute) == (1152, n_hit_pool, n_compute)
    assert (terms.exec_ms, terms.fetch_ms) == pytest.approx((exec_ms, fetch_ms))
    assert scores.ttft_ms[0, 0] == pytest.approx(exec_ms + fetch_ms + 187.695104)


@pytest.mark.parametrize("pool_prefix", [576, 1152])
def test_pool_prefix_within_the_hbm_hit_fetches_nothing(cfg: CPConfig, pool_prefix: int) -> None:
    """Not even the recurrent state."""
    features = request(hbm_prefix_tokens={"p0": 1152}, pool_prefix_tokens=pool_prefix)
    scores = score_pairs(features, cluster(prefill_node(pool_bandwidth_bps=1.25e9), decode_node()), cfg)
    terms = scores.prefill[0]
    assert (terms.n_hit_pool, terms.n_compute, terms.fetch_ms) == (0, 2848, 0.0)


@pytest.mark.parametrize(
    ("congestion", "link_ms"),
    [
        # (4,000 * 32,768 + 56,623,104) / (1.25e9 * (1 - rho_net))
        (0.0, 150.156083),
        (0.2, 187.695104),
        (0.99, 15_015.60832),
        (1.0, 15_015.60832),  # a saturated link counts as 0.99 (SI-056)
    ],
)
def test_transfer_time(cfg: CPConfig, congestion: float, link_ms: float) -> None:
    snap = cluster(prefill_node(), decode_node(), links={("p0", "d0"): LinkTelemetry(1.25e9, congestion)})
    assert score_pairs(request(), snap, cfg).ttft_ms[0, 0] == pytest.approx(533.333333 + link_ms)


@pytest.mark.parametrize(
    ("resident", "link_ms"),
    [
        # ((4,000 - N_hit,HBM(D_j)) * 32,768 + 56,623,104) / 1e9
        (0, 187.695104),
        (1152, 149.946368),
        (3456, 74.448896),  # all 6 full blocks: 544 tokens are left
        (5760, 56.623104),  # never less than the state
    ],
)
def test_only_what_decode_lacks_is_sent(cfg: CPConfig, resident: int, link_ms: float) -> None:
    """The prefill node computes the same tokens either way (SI-058)."""
    scores = score_pairs(
        request(decode_prefix_tokens={"d0": resident}), cluster(prefill_node(), decode_node(), decode_node("d1")), cfg
    )
    assert scores.ttft_ms[0].tolist() == pytest.approx([533.333333 + link_ms, 533.333333 + 187.695104])


def test_a_session_returns_to_the_decode_node_that_holds_it(cfg: CPConfig) -> None:
    """113 ms less to send outweigh 14 running requests at 8 ms each, but not 15."""
    features = request(decode_prefix_tokens={"d1": 3456})
    for running, decode in ((14, "d1"), (15, "d0")):
        snap = cluster(prefill_node(), decode_node("d0"), decode_node("d1", running_seqs=running))
        assert pair(features, snap, cfg) == ("p0", decode)


# --------------------------------------------------------------------------- decode time and T_TPOT_penalty


@pytest.mark.parametrize(
    ("kv", "running", "decode_ms"),
    [
        # 200 * (8.41e9 + KV_active + 4,000 * 32,768 + 56,623,104) / 1.555e12, and KV_active = U_KV * 26,990,346,240
        (0.0, 0, 1105.812875),
        (0.01, 5, 1140.527147),
        (0.5, 0, 2841.526460),
        (0.5, 60, 2841.526460),  # U_KV already contains the one state that each running request holds (SI-035)
    ],
)
def test_predicted_decode_time(cfg: CPConfig, kv: float, running: int, decode_ms: float) -> None:
    snap = cluster(prefill_node(), decode_node(kv_cache_usage=kv, running_seqs=running))
    scores = score_pairs(request(), snap, cfg)
    assert scores.decode_ms[0, 0] == pytest.approx(decode_ms)
    assert scores.tpot_penalty_ms[0, 0] == pytest.approx(decode_ms / 0.6)


@pytest.mark.parametrize(
    ("rho_hbm", "penalty_ms"),
    [
        (0.0, 2841.526460),
        (0.9, 28_415.264597),
        (0.99, 284_152.645968),
        (1.0, 284_152.645968),  # a saturated node counts as 0.99 (SI-056)
    ],
)
def test_penalty_grows_with_hbm_saturation_but_the_prediction_does_not(
    cfg: CPConfig, rho_hbm: float, penalty_ms: float
) -> None:
    scores = score_pairs(request(), cluster(prefill_node(), decode_node(dram_active=rho_hbm)), cfg)
    assert scores.tpot_penalty_ms[0, 0] == pytest.approx(penalty_ms)
    assert scores.decode_ms[0, 0] == pytest.approx(2841.526460)


# --------------------------------------------------------------------------- Phi_OOM


def test_phi_oom(cfg: CPConfig) -> None:
    """Prefill takes 4,000 + 5,184 of its 823,680 tokens, and decode 4,000 + 200 + 1,728."""
    scores = score_pairs(request(), cluster(prefill_node(), decode_node()), cfg)
    # 1 / (1 - (0.4 + 9,184 / 823,680)) + 1 / (1 - (0.5 + 5,928 / 823,680))
    assert scores.phi_oom[0, 0] == pytest.approx(1.698225 + 2.029208)


@pytest.mark.parametrize("full", ["prefill", "decode"])
@pytest.mark.parametrize(
    ("pclass", "kv", "phi"),
    [
        (P2, 0.67, 12.5),  # exactly at the limit: 1 / (1 - 0.92)
        (P2, 0.6701, None),
        (P0, 0.71, 25.0),  # 1 / (1 - 0.96)
        (P0, 0.7101, None),
        (P1, 0.71, None),  # 0.96 is for P0 only
    ],
)
def test_oom_limit(cfg: CPConfig, full: str, pclass: PriorityClass, kv: float, phi: float | None) -> None:
    """The request takes a quarter of either node: 4,032 + 5,184 of 36,864 and 4,032 + 576 + 1,728 of 25,344 tokens."""
    usage = {"prefill": 0.0, "decode": 0.0, full: kv}
    snap = cluster(
        prefill_node(kv_cache_usage=usage["prefill"], kv_token_capacity=36_864),
        decode_node(kv_cache_usage=usage["decode"], kv_token_capacity=25_344),
    )
    features = request(n_total=4032, n_out_est=576, priority_class=pclass)
    scores, placement = score_pairs(features, snap, cfg), place(features, snap, cfg)
    if phi is None:
        assert placement == "oom_watermark_exceeded"
        assert scores.usable.all()
        assert np.isinf(scores.phi_oom).all()
        assert np.isinf(scores.cost).all()
    else:
        assert isinstance(placement, Placement)
        assert placement.terms.phi_oom == pytest.approx(phi + 1.333333)  # the other node: 1 / (1 - 0.25)


@pytest.mark.parametrize("weight", [0.0, 50.0])
def test_oom_limit_does_not_depend_on_its_weight(cfg: CPConfig, weight: float) -> None:
    snap = cluster(prefill_node(), decode_node("d0", kv_cache_usage=0.95), decode_node("d1", kv_cache_usage=0.90))
    scores = score_pairs(request(), snap, with_place(cfg, lambda_oom_ms=weight))
    assert np.isfinite(scores.cost).tolist() == [[False, True]]
    assert not np.isnan(scores.cost).any()


def test_full_node_is_refused_at_any_limit(cfg: CPConfig) -> None:
    """A projected usage of 1 would divide by zero (SI-004)."""
    snap = cluster(prefill_node(kv_cache_usage=0.75, kv_token_capacity=36_864), decode_node())
    assert place(request(n_total=4032), snap, with_place(cfg, oom_limit=1.0)) == "oom_watermark_exceeded"


# --------------------------------------------------------------------------- Psi_evict


@pytest.mark.parametrize(
    ("prefill", "decode", "resident", "psi_evict"),
    [
        # dB_new: ceil(2,848 / 576) + 9 = 14 on prefill and ceil(4,200 / 576) - 2 resident + 3 = 9 on decode
        ((14, 0.9), (9, 0.9), 1152, 0.0),
        ((13, 0.0), (9, 0.0), 1152, 1.0),
        ((14, 0.0), (8, 0.0), 1152, 1.0),
        ((10, 0.1), (9, 0.0), 1152, 8.0),  # 4 * (1 + 10 * 0.1)
        ((10, 0.1), (6, 0.25), 1152, 18.5),  # and 3 * (1 + 10 * 0.25)
        ((14, 0.0), (9, 0.0), 0, 2.0),  # nothing resident: 11 new blocks
        ((14, 0.0), (4, 0.0), 3456, 1.0),  # every full block resident: 8 - 6 + 3
        ((14, 0.0), (3, 0.0), 5760, 1.0),  # a prefix counts as at most the prompt: 8 - 7 + 3
    ],
)
def test_psi_evict(
    cfg: CPConfig, prefill: tuple[int, float], decode: tuple[int, float], resident: int, psi_evict: float
) -> None:
    """1,152 tokens are in the prefill node's HBM. Another 1,152 come from the pool, and need blocks as well."""
    snap = cluster(
        prefill_node(free_blocks=prefill[0], protected_ratio=prefill[1], pool_bandwidth_bps=1.25e9),
        decode_node(free_blocks=decode[0], protected_ratio=decode[1]),
    )
    features = request(hbm_prefix_tokens={"p0": 1152}, pool_prefix_tokens=2304, decode_prefix_tokens={"d0": resident})
    assert score_pairs(features, snap, cfg).psi_evict[0, 0] == pytest.approx(psi_evict)


def test_prefill_holds_more_state_copies_than_decode(cfg: CPConfig) -> None:
    """Three against one (SI-035): 5,184 and 1,728 KV tokens, or 9 and 3 blocks. Both nodes are half full here."""
    snap = cluster(prefill_node(kv_cache_usage=0.5, free_blocks=0), decode_node(free_blocks=0))
    scores = score_pairs(request(), snap, cfg)
    on_prefill, on_decode = scores.prefill[0], scores.decode[0]
    # 1 / (0.5 - (4,000 + 5,184) / 823,680) and 1 / (0.5 - (4,000 + 200 + 1,728) / 823,680)
    assert (on_prefill.phi_oom, on_decode.phi_oom) == pytest.approx((2.045617, 2.029208))
    # ceil(4,000 / 576) + 9 and ceil(4,200 / 576) + 3
    assert (on_prefill.psi_evict, on_decode.psi_evict) == (16.0, 11.0)


# --------------------------------------------------------------------------- Psi_fastlane


@pytest.mark.parametrize(
    ("traffic_class", "psi", "queued", "psi_fastlane"),
    [
        (INTERACTIVE, 0.5, 1000, 290.0),  # 0.25 * 1,000 + 8.0 * 5
        (INTERACTIVE, 0.95, 0, 40.0),
        (BATCH, 0.90, 1023, 500.0),
        (RAG_HEAVY, 0.90, 0, 500.0),
        (BATCH, 0.8999, 1023, 0.0),
        (BATCH, 0.90, 1024, 0.0),
    ],
)
def test_psi_fastlane(cfg: CPConfig, traffic_class: TrafficClass, psi: float, queued: int, psi_fastlane: float) -> None:
    """The decode node has 5 requests running."""
    snap = cluster(prefill_node(queued_prefill_tokens=queued), decode_node(running_seqs=5))
    scores = score_pairs(request(traffic_class=traffic_class, psi=psi), snap, cfg)
    assert scores.psi_fastlane[0, 0] == psi_fastlane


# --------------------------------------------------------------------------- cost


def every_term() -> tuple[RequestFeatures, ClusterSnapshot]:
    """Every term is above zero for the best pair, p1 and d1. The other two nodes are overloaded."""
    features = request(hbm_prefix_tokens={"p1": 1152}, pool_prefix_tokens=2304, decode_prefix_tokens={"d1": 1152})
    snap = cluster(
        prefill_node("p0", queued_prefill_tokens=50_000),
        prefill_node("p1", queued_prefill_tokens=1000, pool_bandwidth_bps=1.25e9, free_blocks=10, protected_ratio=0.1),
        decode_node("d0", dram_active=1.0, kv_cache_usage=0.8),
        decode_node("d1", running_seqs=5, free_blocks=6, protected_ratio=0.25),
    )
    return features, snap


def test_placement_carries_what_later_stages_need(cfg: CPConfig) -> None:
    placement = chosen(*every_term(), cfg)
    assert (placement.prefill, placement.decode) == ("p1", "d1")
    assert (placement.n_hit_hbm, placement.n_hit_pool) == (1152, 1152)
    assert (placement.n_compute, placement.n_out_est) == (1696, 200)
    # dB_new: ceil(2,848 / 576) + 9 and ceil(4,200 / 576) - 2 resident + 3, whether they fit or not
    assert (placement.prefill_blocks, placement.decode_blocks) == (14, 9)
    terms = placement.terms
    assert terms.ttft_ms == pytest.approx(584.910507)  # 2,696 / 7,500 s + 75.497472 + 149.946368
    assert terms.tpot_penalty_ms == pytest.approx(4735.877433)  # 2,841.526460 / 0.6
    assert terms.phi_oom == pytest.approx(3.727434)
    assert terms.psi_evict == pytest.approx(18.5)
    assert terms.psi_fastlane == 290.0
    assert terms.cost == pytest.approx(5889.659617)  # 584.911 + 4,735.877 + 50 * 3.727434 + 5 * 18.5 + 290
    assert placement.predicted_prefill_ms == pytest.approx(584.910507)
    assert placement.predicted_decode_ms == pytest.approx(2841.526460)
    assert placement.predicted_e2e_ms == pytest.approx(3426.436966)
    assert placement.steering == Steering(eviction_avoided_blocks=0, fast_lane_reserved=False)


def test_each_weight_applies_to_its_own_term(cfg: CPConfig) -> None:
    placement = chosen(*every_term(), with_place(cfg, lambda_tpot=2.0, lambda_oom_ms=10.0, lambda_evict_ms=1.0))
    # 584.911 + 2 * 4,735.877 + 10 * 3.727434 + 18.5 + 290
    assert placement.terms.cost == pytest.approx(10_402.439708)


def test_attention_only_model(cfg: CPConfig) -> None:
    """Without a recurrent state, every term falls back to token counts."""
    features = request(hbm_prefix_tokens={"p0": 1152}, pool_prefix_tokens=2304)
    snap = cluster(prefill_node(pool_bandwidth_bps=1.25e9, free_blocks=4), decode_node(running_seqs=5, free_blocks=7))
    scores = score_pairs(features, snap, without_state(cfg))
    # 1,696 / 7,500 s + 1,152 * 32,768 / 1.25e9 + 4,000 * 32,768 / 1e9
    assert scores.ttft_ms[0, 0] == pytest.approx(226.133333 + 30.198989 + 131.072)
    # 200 * (8.41e9 + 0.5 * 26,990,346,240 + 4,000 * 32,768) / 1.555e12
    assert scores.decode_ms[0, 0] == pytest.approx(2834.243745)
    # 1 / (1 - (0.4 + 4,000 / 823,680)) + 1 / (1 - (0.5 + 4,200 / 823,680))
    assert scores.phi_oom[0, 0] == pytest.approx(3.700873)
    assert scores.psi_evict[0, 0] == 2.0  # (5 - 4) + (8 - 7) blocks


def test_matrices_hold_the_warm_nodes_in_id_order(cfg: CPConfig) -> None:
    snap = cluster(
        decode_node("d1", dram_active=0.0),
        prefill_node("p2", state=WorkerState.DRAINING),
        prefill_node("p1", sm_active=0.0),
        decode_node("d0"),
        prefill_node("p0"),
        decode_node("d2", state=WorkerState.COLD),
        prefill_node("p3", state=WorkerState.LOADING),
        links={("p1", "d0"): LinkTelemetry(2.5e9, 0.2)},
    )
    scores = score_pairs(request(), snap, cfg)
    assert (scores.prefill_ids, scores.decode_ids) == (("p0", "p1"), ("d0", "d1"))
    # T_exec is 533.333 ms on p0 and 400 ms on p1. The link from p1 to d0 is twice as fast as the others.
    ttft_ms = [[533.333333 + 187.695104, 533.333333 + 187.695104], [400.0 + 93.847552, 400.0 + 187.695104]]
    assert scores.ttft_ms == pytest.approx(np.array(ttft_ms))
    assert scores.tpot_penalty_ms == pytest.approx(np.array([[4735.877433, 2841.526460]] * 2))
    assert pair(request(), snap, cfg) == ("p1", "d1")


unit = st.floats(0.0, 1.0)
bandwidth = st.sampled_from([0.0, 1e8, 3.2e8, 3.3e8, 1.25e9, 1e10])
prefix_tokens = st.integers(0, 227).map(lambda blocks: 576 * blocks)
any_request = st.builds(
    RequestFeatures,
    n_total=st.integers(1, 131_072),
    n_out_est=st.integers(1, 4096),
    priority_class=st.sampled_from(PriorityClass),
    traffic_class=st.sampled_from(TrafficClass),
    psi=unit,
    hbm_prefix_tokens=st.fixed_dictionaries({"p0": prefix_tokens}),
    pool_prefix_tokens=prefix_tokens,
    decode_prefix_tokens=st.fixed_dictionaries({"d0": prefix_tokens}),
)
any_node = st.fixed_dictionaries(
    {
        "kv_token_capacity": st.sampled_from([0, 288_000, 576_000, 823_680, 1_152_000, 1_647_360]),
        "kv_cache_usage": unit,
        "free_blocks": st.integers(0, 300),
        "protected_ratio": unit,
        "queued_prefill_tokens": st.integers(0, 50_000),
        "running_seqs": st.integers(0, 128),
        "sm_active": unit,
        "dram_active": unit,
        "pool_bandwidth_bps": bandwidth,
    }
)


@settings(derandomize=True, max_examples=400, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    features=any_request,
    prefill=any_node,
    decode=any_node,
    link=st.builds(LinkTelemetry, bandwidth_bps=bandwidth, congestion=unit),
    weights=st.tuples(*[st.floats(0.0, 1000.0)] * 3),
    level=unit,
)
def test_terms_are_sound_and_load_never_makes_a_pair_cheaper(
    cfg: CPConfig,
    features: RequestFeatures,
    prefill: dict[str, Any],
    decode: dict[str, Any],
    link: LinkTelemetry,
    weights: tuple[float, float, float],
    level: float,
) -> None:
    """No term is ever NaN or negative, and raising any one reading never lowers the cost.

    One exception is part of the spec: the fast-lane reservation ends when the queue reaches 1,024 tokens.
    """
    cfg = with_place(cfg, lambda_tpot=weights[0], lambda_oom_ms=weights[1], lambda_evict_ms=weights[2])
    readings = {
        "queued_prefill_tokens": round(50_000 * level),
        "running_seqs": round(128 * level),
        "sm_active": level,
        "dram_active": level,
        "kv_cache_usage": level,
        "congestion": level,
    }

    def score(rising: str | None = None) -> PairScores:
        nodes, pair_link = [prefill_node(**prefill), decode_node(**decode)], link
        if rising == "congestion":
            pair_link = replace(link, congestion=max(link.congestion, level))
        elif rising is not None:
            nodes = [replace(node, **{rising: max(getattr(node, rising), readings[rising])}) for node in nodes]
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            scores = score_pairs(features, cluster(*nodes, links={("p0", "d0"): pair_link}), cfg)
        terms = (scores.ttft_ms, scores.decode_ms, scores.tpot_penalty_ms, scores.phi_oom, scores.psi_evict)
        costs = (scores.cost, scores.cost_without_evict, scores.cost_without_reserve)
        for value in (*terms, scores.psi_fastlane, *costs):
            assert value[0, 0] >= 0.0  # False for NaN as well
        return scores

    before = score()
    for rising in readings:
        after = score(rising)
        assert after.cost_without_reserve[0, 0] >= before.cost_without_reserve[0, 0], rising
        if rising != "queued_prefill_tokens":
            assert after.cost[0, 0] >= before.cost[0, 0], rising


# --------------------------------------------------------------------------- usable pairs and refusals (SI-056)


def unusable_pairs() -> dict[str, ClusterSnapshot]:
    return {
        "missing link": replace(cluster(prefill_node(), decode_node()), links={}),
        "link without bandwidth": cluster(prefill_node(), decode_node(), links={("p0", "d0"): LinkTelemetry(0.0, 0.0)}),
        "prefill node without capacity": cluster(prefill_node(kv_token_capacity=0), decode_node()),
        "decode node without capacity": cluster(prefill_node(), decode_node(kv_token_capacity=0)),
    }


@pytest.mark.parametrize("problem", list(unusable_pairs()))
def test_unusable_pair(cfg: CPConfig, problem: str) -> None:
    """Refused as `no_warm_workers`, because memory is not the problem, and passed over when there is another pair."""
    snap = unusable_pairs()[problem]
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        scores = score_pairs(request(), snap, cfg)
    assert not scores.usable.any()
    assert np.isinf(scores.cost).all()
    assert place(request(), snap, cfg) == "no_warm_workers"

    slow = [prefill_node("p9", sm_active=1.0), decode_node("d9", dram_active=1.0)]
    both = replace(snap, nodes={**snap.nodes, "p9": slow[0], "d9": slow[1]}, links={**snap.links, ("p9", "d9"): LINK})
    assert pair(request(), both, cfg) == ("p9", "d9")


@pytest.mark.parametrize(
    "nodes",
    [
        [],
        [prefill_node()],
        [decode_node()],
        [prefill_node(), decode_node(state=WorkerState.DRAINING)],
        [prefill_node(state=WorkerState.COLD), decode_node(kv_cache_usage=0.99)],
    ],
    ids=["no node", "no decode node", "no prefill node", "decode draining", "prefill cold, decode full"],
)
def test_no_warm_workers(cfg: CPConfig, nodes: list[NodeTelemetry]) -> None:
    assert place(request(), cluster(*nodes), cfg) == "no_warm_workers"


def test_one_usable_pair_beyond_the_limit_makes_it_a_memory_refusal(cfg: CPConfig) -> None:
    """d1 has room, but no link."""
    snap = cluster(
        prefill_node(),
        decode_node("d0", kv_cache_usage=0.95),
        decode_node("d1"),
        links={("p0", "d1"): LinkTelemetry(0.0, 0.0)},
    )
    assert place(request(), snap, cfg) == "oom_watermark_exceeded"


def test_saturated_pair_is_used_when_there_is_no_other(cfg: CPConfig) -> None:
    snap = cluster(
        prefill_node(sm_active=1.0),
        decode_node(dram_active=1.0),
        links={("p0", "d0"): LinkTelemetry(1.25e9, 1.0)},
    )
    assert pair(request(), snap, cfg) == ("p0", "d0")


# --------------------------------------------------------------------------- choice


def test_pair_is_chosen_jointly(cfg: CPConfig) -> None:
    """p0 and d0 are the best nodes, but the link between them is ten times slower than the others."""
    snap = cluster(
        prefill_node("p0"),
        prefill_node("p1", sm_active=0.6),
        decode_node("d0"),
        decode_node("d1", dram_active=0.41),
        links={("p0", "d0"): LinkTelemetry(1.25e8, 0.2)},
    )
    placement = chosen(request(), snap, cfg)
    assert (placement.prefill, placement.decode) == ("p1", "d0")
    assert placement.terms.cost == pytest.approx(5681.372785)  # p0, d1: 5,723.547 and p0, d0: 7,332.533
    assert pair(request(), replace(snap, links=dict.fromkeys(snap.links, LINK)), cfg) == ("p0", "d0")


def test_interactive_traffic_goes_to_the_node_with_fewer_streams(cfg: CPConfig) -> None:
    """Both decode nodes read equally much KV per step, so only 8.0 * |B_decode| tells them apart."""
    snap = cluster(prefill_node(), decode_node("d0", running_seqs=60), decode_node("d1", running_seqs=10))
    scores = score_pairs(request(), snap, cfg)
    assert scores.decode_ms[0, 0] == scores.decode_ms[0, 1]
    assert scores.cost[0, 0] - scores.cost[0, 1] == pytest.approx(400.0)  # 8.0 * (60 - 10)
    assert pair(request(), snap, cfg) == ("p0", "d1")


def test_cached_prefix_attracts_the_request(cfg: CPConfig) -> None:
    snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node())
    assert pair(request(), snap, cfg) == ("p0", "d0")
    placement = chosen(request(hbm_prefix_tokens={"p1": 1152}), snap, cfg)
    assert (placement.prefill, placement.n_hit_hbm, placement.n_compute) == ("p1", 1152, 2848)


def test_ties_go_to_the_lowest_ids(cfg: CPConfig) -> None:
    """First the prefill id, then the decode id, whatever the order of the snapshot."""
    nodes = [*(prefill_node(f"p{i}") for i in range(3)), *(decode_node(f"d{i}") for i in range(3))]
    for seed in range(5):
        random.Random(seed).shuffle(nodes)
        snap = cluster(*nodes)
        assert chosen(request(), snap, cfg) == chosen(request(), snap, cfg)
        assert pair(request(), snap, cfg) == ("p0", "d0")
        crossed = replace(snap, links={("p1", "d0"): LINK, ("p0", "d1"): LINK, ("p0", "d2"): LINK})
        assert pair(request(), crossed, cfg) == ("p0", "d1")


# --------------------------------------------------------------------------- decode slots (SI-060)


@pytest.mark.parametrize(
    ("running", "yielding", "decode"),
    [
        ((127, 0), set(), "d0"),
        ((128, 0), set(), "d1"),  # vLLM would let the request wait on d0
        ((128, 127), set(), "d1"),
        ((128, 128), set(), "d0"),  # all are full, so the queue keeps the request
        ((0, 128), {"d0"}, "d0"),  # disturbing interactive streams is better than waiting
    ],
)
def test_full_decode_node_is_left_out(cfg: CPConfig, running: tuple[int, int], yielding: set[str], decode: str) -> None:
    d0, d1 = decode_node("d0", running_seqs=running[0]), decode_node("d1", dram_active=0.8, running_seqs=running[1])
    placement = chosen(
        request(traffic_class=BATCH, yielding_decode=frozenset(yielding)), cluster(prefill_node(), d0, d1), cfg
    )
    assert placement.decode == decode
    assert placement.steering == Steering(0, False)


def test_full_decode_node_is_better_than_one_without_memory(cfg: CPConfig) -> None:
    full, out_of_memory = decode_node("d0", running_seqs=128), decode_node("d1", kv_cache_usage=0.95)
    assert pair(request(), cluster(prefill_node(), full, out_of_memory), cfg) == ("p0", "d0")


# --------------------------------------------------------------------------- decode burst yield (SI-025)


@pytest.mark.parametrize(
    ("traffic_class", "yielding", "decode", "moved"),
    [
        (BATCH, set(), "d0", False),
        (BATCH, {"d0"}, "d1", True),
        (RAG_HEAVY, {"d0"}, "d1", True),
        (INTERACTIVE, {"d0"}, "d0", False),
        (BATCH, {"d0", "d1"}, "d0", False),  # no other node is left
        (BATCH, {"d1", "gone"}, "d0", False),
    ],
)
def test_other_traffic_avoids_yielding_nodes(
    cfg: CPConfig, traffic_class: TrafficClass, yielding: set[str], decode: str, moved: bool
) -> None:
    features = request(traffic_class=traffic_class, yielding_decode=frozenset(yielding))
    placement = chosen(features, cluster(prefill_node(), decode_node("d0"), decode_node("d1", dram_active=0.8)), cfg)
    assert (placement.prefill, placement.decode) == ("p0", decode)
    assert placement.steering == Steering(0, False, burst_yielded=moved)


@pytest.mark.parametrize("d1", [{"kv_cache_usage": 0.95}, {"kv_token_capacity": 0}, {"state": WorkerState.DRAINING}])
def test_yielding_node_is_the_last_resort(cfg: CPConfig, d1: dict[str, Any]) -> None:
    features = request(traffic_class=BATCH, yielding_decode=frozenset({"d0"}))
    assert pair(features, cluster(prefill_node(), decode_node("d0"), decode_node("d1", **d1)), cfg) == ("p0", "d0")


# --------------------------------------------------------------------------- steering (SI-006, SI-007)

# Without Psi_evict, d0 wins by 39.80 ms: 2,841.526 / 0.600 against 2,841.526 / 0.595. The request needs 16 new blocks
# on a prefill node and 11 on a decode node.
IDLE_D1 = decode_node("d1", dram_active=0.405)


@pytest.mark.parametrize(
    ("nodes", "expected", "avoided"),
    [
        pytest.param(
            [prefill_node(), decode_node(free_blocks=1, protected_ratio=0.5), IDLE_D1],
            ("p0", "d1"),
            10,
            id="protected node avoided",
        ),
        pytest.param(
            [
                prefill_node(free_blocks=12, protected_ratio=0.5),
                decode_node(free_blocks=1, protected_ratio=0.5),
                IDLE_D1,
            ],
            ("p0", "d1"),
            10,  # not the 4 on p0, which is in both pairs
            id="prefill node in both pairs",
        ),
        pytest.param(
            [
                prefill_node(free_blocks=12, protected_ratio=0.5),
                prefill_node("p1", sm_active=0.6),
                decode_node(free_blocks=1, protected_ratio=0.5),
            ],
            ("p1", "d0"),
            4,  # not the 10 on d0
            id="decode node in both pairs",
        ),
        pytest.param(
            [
                prefill_node(free_blocks=12, protected_ratio=0.5),
                prefill_node("p1", sm_active=0.6),
                decode_node(free_blocks=1, protected_ratio=0.5),
                IDLE_D1,
            ],
            ("p1", "d1"),
            14,
            id="two protected nodes avoided",
        ),
        pytest.param(
            [prefill_node(), decode_node(free_blocks=0), IDLE_D1], ("p0", "d1"), 0, id="nothing protected there"
        ),
        pytest.param(
            [prefill_node(), decode_node(free_blocks=10, protected_ratio=0.5), IDLE_D1],
            ("p0", "d0"),  # 1 * 6 * 5 ms is less than 39.80 ms
            0,
            id="choice unchanged",
        ),
    ],
)
def test_avoided_evictions(cfg: CPConfig, nodes: list[NodeTelemetry], expected: tuple[str, str], avoided: int) -> None:
    placement = chosen(request(), cluster(*nodes), cfg)
    assert (placement.prefill, placement.decode) == expected
    assert placement.steering == Steering(eviction_avoided_blocks=avoided, fast_lane_reserved=False)


@pytest.mark.parametrize(
    ("traffic_class", "psi", "queues", "prefill", "reserved"),
    [
        (BATCH, 0.95, (0, 1500), "p1", True),  # 1,500 / 7,500 s = 200 ms more, but 500 ms less
        (RAG_HEAVY, 0.90, (0, 1500), "p1", True),
        (BATCH, 0.8999, (0, 1500), "p0", False),
        (INTERACTIVE, 0.95, (0, 1500), "p0", False),
        (BATCH, 0.95, (0, 1000), "p0", False),  # both reserved
        (BATCH, 0.95, (1024, 1500), "p0", False),  # neither reserved
        (BATCH, 0.95, (0, 4000), "p0", False),  # 533 ms more: the reservation is not enough
    ],
)
def test_fast_lane_reservation(
    cfg: CPConfig, traffic_class: TrafficClass, psi: float, queues: tuple[int, int], prefill: str, reserved: bool
) -> None:
    snap = cluster(*(prefill_node(f"p{i}", queued_prefill_tokens=q) for i, q in enumerate(queues)), decode_node())
    placement = chosen(request(traffic_class=traffic_class, psi=psi), snap, cfg)
    assert placement.prefill == prefill
    assert placement.steering == Steering(eviction_avoided_blocks=0, fast_lane_reserved=reserved)


def test_each_steering_term_is_left_out_on_its_own(cfg: CPConfig) -> None:
    """p1 costs 200 ms more than p0. Either the 300 ms for p0's 10 protected blocks or its +500 would suffice."""
    snap = cluster(
        prefill_node("p0", free_blocks=6, protected_ratio=0.5),
        prefill_node("p1", queued_prefill_tokens=1500),
        decode_node(),
    )
    batch = request(traffic_class=BATCH)
    assert chosen(batch, snap, cfg).steering == Steering(eviction_avoided_blocks=10, fast_lane_reserved=False)
    placement = chosen(replace(batch, psi=0.95), snap, cfg)
    assert placement.prefill == "p1"
    assert placement.steering == Steering(eviction_avoided_blocks=0, fast_lane_reserved=False)


def test_steering_compares_only_pairs_that_could_be_chosen(cfg: CPConfig) -> None:
    """Without Psi_evict, d0 would be the cheapest, but it yields. And d0 yields, but Psi_evict alone avoids it."""
    features = request(traffic_class=BATCH, yielding_decode=frozenset({"d0"}))
    snap = cluster(prefill_node(), decode_node(free_blocks=1, protected_ratio=0.5), IDLE_D1)
    placement = chosen(features, snap, cfg)
    assert placement.decode == "d1"
    assert placement.steering == Steering(eviction_avoided_blocks=0, fast_lane_reserved=False, burst_yielded=False)


def test_eviction_risk_that_is_the_same_everywhere_is_not_steering(cfg: CPConfig) -> None:
    """Both decode nodes lack the same protected blocks. Adding that much rounds their tiny difference away."""
    full = {"free_blocks": 0, "protected_ratio": 1.0}
    snap = cluster(prefill_node(), decode_node("d0", dram_active=0.4 + 1e-12, **full), decode_node("d1", **full))
    assert pair(request(), snap, with_place(cfg, lambda_evict_ms=0.0)) == ("p0", "d1")
    placement = chosen(request(), snap, with_place(cfg, lambda_evict_ms=1e7))
    assert placement.decode == "d0"  # a tie now
    assert placement.steering.eviction_avoided_blocks == 0


def test_reservation_that_is_the_same_everywhere_is_not_steering(cfg: CPConfig) -> None:
    """The same with +500 on two fast lanes, whose T_TTFT of 57 ms differs by 2e-14 ms."""
    snap = cluster(prefill_node("p0", sm_active=0.5 + 2.5e-13), prefill_node("p1"), decode_node())
    ttft_only = with_place(cfg, lambda_tpot=0.0, lambda_oom_ms=0.0)
    batch = request(n_total=1, n_out_est=1, traffic_class=BATCH)
    assert pair(batch, snap, ttft_only) == ("p1", "d0")
    placement = chosen(replace(batch, psi=0.95), snap, ttft_only)
    assert placement.prefill == "p0"  # a tie now
    assert not placement.steering.fast_lane_reserved


# --------------------------------------------------------------------------- estimated output length (SI-055)


def test_output_estimate_starts_at_the_prior(cfg: CPConfig) -> None:
    lengths = OutputLengths(cfg.place)
    for workload_type in WorkloadType:
        assert lengths.estimate(workload_type, 4096) == 256
        assert lengths.estimate(workload_type, 100) == 100


def test_output_estimate_follows_each_workload_type(cfg: CPConfig) -> None:
    lengths = OutputLengths(cfg.place)
    lengths.observe(WorkloadType.CHAT, 456)
    assert lengths.estimate(WorkloadType.CHAT, 4096) == 266  # 0.05 * 456 + 0.95 * 256
    lengths.observe(WorkloadType.CHAT, 666)
    assert lengths.estimate(WorkloadType.CHAT, 4096) == 286  # 0.05 * 666 + 0.95 * 266
    assert lengths.estimate(WorkloadType.AGENT, 4096) == 256


def test_output_estimate_is_at_least_one_token(cfg: CPConfig) -> None:
    lengths = OutputLengths(cfg.place.model_copy(update={"output_tokens_alpha": 1.0}))
    lengths.observe(WorkloadType.CHAT, 0)
    assert lengths.estimate(WorkloadType.CHAT, 4096) == 1


# --------------------------------------------------------------------------- Placer


@pytest.fixture
def rejections(cfg: CPConfig) -> RejectionHistory:
    return RejectionHistory(cfg.admit)


@pytest.fixture
def output_lengths(cfg: CPConfig) -> OutputLengths:
    return OutputLengths(cfg.place)


@pytest.fixture
def placer(
    cfg: CPConfig,
    index: PrefixIndex,
    pending: PendingRequests,
    output_lengths: OutputLengths,
    rejections: RejectionHistory,
    clock: FakeClock,
    metrics: CPMetrics,
) -> Placer:
    """Its jitter draws the upper bound of every Retry-After."""
    return Placer(
        cfg,
        index=index,
        pending=pending,
        output_lengths=output_lengths,
        rejections=rejections,
        clock=clock,
        rng=FixedRandom(0.0),
        metrics=metrics,
    )


def test_prefixes_are_looked_up_on_warm_nodes_and_in_the_pool(
    placer: Placer, index: PrefixIndex, clock: FakeClock
) -> None:
    snap = cluster(
        prefill_node("p0"),
        prefill_node("p1"),
        prefill_node("p2", state=WorkerState.DRAINING),
        decode_node("d0"),
        decode_node("d1", state=WorkerState.LOADING),
    )
    ctx = prompt(clock, 1500)
    placer.place(admitted(ctx), snap)
    assert sorted(index.lookups) == [
        (POOL_NODE, CacheTier.POOL, ctx.block_hashes),
        ("d0", CacheTier.HBM, ctx.block_hashes),
        ("p0", CacheTier.HBM, ctx.block_hashes),
        ("p1", CacheTier.HBM, ctx.block_hashes),
    ]


@pytest.mark.parametrize(("n_total", "blocks"), [(575, 0), (576, 0), (577, 1), (1152, 1), (1153, 2)])
def test_only_reusable_blocks_are_looked_up(
    placer: Placer, index: PrefixIndex, clock: FakeClock, n_total: int, blocks: int
) -> None:
    """vLLM recomputes the last token, so a hit cannot include the block that holds it (SI-022)."""
    ctx = prompt(clock, n_total)
    placer.place(admitted(ctx), cluster(prefill_node(), decode_node()))
    assert [hashes for _, _, hashes in index.lookups] == [ctx.block_hashes[:blocks]] * 3


def test_shortened_prompt_is_looked_up_as_it_will_run(
    cfg: CPConfig, placer: Placer, index: PrefixIndex, clock: FakeClock
) -> None:
    """Admission drops the chunk [1,000, 4,000), and the blocks after it get new hashes."""
    ctx = make_context(clock, tier=Tier.FREE, n_total=5000, rag_tokens=3000, rag_chunk_offsets=((1000, 4000),))
    shorter, _ = truncate_chunks(ctx, P5, 0.90, cfg)
    placement = placer.place(admitted(shorter, P5), cluster(prefill_node(), decode_node()))
    hashes = hash_blocks([*range(1000), *range(4000, 5000)], 576)
    assert [looked_up for _, _, looked_up in index.lookups] == [hashes] * 3
    assert placement.n_compute == 2000


def test_lookups_and_request_reach_the_cost_model(
    placer: Placer, index: PrefixIndex, pending: PendingRequests, clock: FakeClock
) -> None:
    index.tokens = {"p1": 1152, POOL_NODE: 2304, "d1": 1152}
    snap = every_term()[1]
    occupy(pending, "p0", 50_000)
    occupy(pending, "p1", 1000)
    placement = placer.place(admitted(prompt(clock)), snap)
    assert (placement.n_hit_hbm, placement.n_hit_pool, placement.n_compute) == (1152, 1152, 1696)
    assert placement.n_out_est == 200  # max_tokens
    assert placement.terms.cost == pytest.approx(5889.659617)  # as in test_placement_carries_what_later_stages_need


def test_long_output_limit_is_replaced_by_the_mean_of_the_workload(
    placer: Placer, output_lengths: OutputLengths, clock: FakeClock
) -> None:
    output_lengths.observe(WorkloadType.AGENT, 456)
    agent = prompt(clock, max_tokens=4096)
    snap = cluster(prefill_node(), decode_node())
    assert placer.place(admitted(agent), snap).n_out_est == 266  # 0.05 * 456 + 0.95 * 256
    assert placer.place(admitted(replace(agent, workload_type=WorkloadType.CHAT)), snap).n_out_est == 256


def test_priority_class_sets_the_limit(placer: Placer, clock: FakeClock) -> None:
    """0.93 + 5,928 / 823,680 = 0.9372 is beyond 0.92, but within the 0.96 of P0."""
    snap = cluster(prefill_node(), decode_node(kv_cache_usage=0.93))
    assert placer.place(admitted(prompt(clock), P0), snap).decode == "d0"
    with pytest.raises(Rejection, match="oom_watermark_exceeded"):
        placer.place(admitted(prompt(clock), P1), snap)


@pytest.mark.parametrize(
    ("admission_psi", "psi", "prefill", "retry_after_s"),
    [
        (0.5, 0.95, "p1", 16),  # +500 on p0, which has no queue; 4 * (1 + 4 * 0.75) s for P2 (SI-012)
        (0.95, 0.5, "p0", 4),
    ],
)
def test_pressure_comes_from_the_snapshot(
    placer: Placer,
    pending: PendingRequests,
    clock: FakeClock,
    admission_psi: float,
    psi: float,
    prefill: str,
    retry_after_s: int,
) -> None:
    """`decision.psi` is as old as the time that the request has waited in the queue."""
    batch = admitted(replace(prompt(clock), traffic_class=BATCH), psi=admission_psi)
    workers = [prefill_node("p0", sm_active=psi), prefill_node("p1", sm_active=psi)]
    occupy(pending, "p1", 1500)
    assert placer.place(batch, cluster(*workers, decode_node())).prefill == prefill
    with pytest.raises(Rejection, match="no_warm_workers") as caught:
        placer.place(batch, cluster(*workers))
    assert caught.value.retry_after_s == retry_after_s


def test_steering_is_counted_at_dispatch_only(
    placer: Placer, pending: PendingRequests, clock: FakeClock, registry: CollectorRegistry
) -> None:
    """p1 and d2 win only because p0 is a fast lane, d0 yields, and d1 would evict 10 protected blocks."""
    occupy(pending, "p1", 1500)
    snap = cluster(
        prefill_node("p0", sm_active=0.95),
        prefill_node("p1", sm_active=0.95),
        decode_node("d0"),
        decode_node("d1", dram_active=0.405, free_blocks=1, protected_ratio=0.5),
        decode_node("d2", dram_active=0.41),
    )
    batch = admitted(replace(prompt(clock, tier=Tier.FREE), traffic_class=BATCH), P4)
    placement = placer.place(batch, snap, yielding_decode=frozenset({"d0"}))
    assert (placement.prefill, placement.decode) == ("p1", "d2")
    assert placement.steering == Steering(eviction_avoided_blocks=10, fast_lane_reserved=True, burst_yielded=True)
    assert touched(registry) == {}  # the request can still be shed, or placed again
    for calls in (1, 2):
        placer.count_steering(placement, Tier.FREE)
        assert touched(registry) == {
            "llm_cp_kv_blocks_protected_total{eviction_avoided_routing,free}": 10.0 * calls,
            "llm_cp_interactive_fasttrack_total{placement_fast_lane_reserve}": 1.0 * calls,
            "llm_cp_interactive_fasttrack_total{decode_burst_yield}": 1.0 * calls,
        }


@pytest.mark.parametrize(
    ("steering", "counted"),
    [
        (Steering(0, False), {}),
        (Steering(10, False), {"llm_cp_kv_blocks_protected_total{eviction_avoided_routing,paid}": 10.0}),
        (Steering(0, True), {"llm_cp_interactive_fasttrack_total{placement_fast_lane_reserve}": 1.0}),
        (Steering(0, False, burst_yielded=True), {"llm_cp_interactive_fasttrack_total{decode_burst_yield}": 1.0}),
    ],
)
def test_each_mechanism_has_its_own_counter(
    cfg: CPConfig, placer: Placer, registry: CollectorRegistry, steering: Steering, counted: dict[str, float]
) -> None:
    placement = replace(chosen(request(), cluster(prefill_node(), decode_node()), cfg), steering=steering)
    placer.count_steering(placement, Tier.PAID)
    assert touched(registry) == counted


@pytest.mark.parametrize(
    ("decode", "reason", "message"),
    [
        ({"state": WorkerState.DRAINING}, "no_warm_workers", "no worker is ready to take the request"),
        ({"kv_cache_usage": 0.95}, "oom_watermark_exceeded", "the cluster's KV cache is too full for this request"),
    ],
)
def test_refusal(
    placer: Placer,
    clock: FakeClock,
    registry: CollectorRegistry,
    decode: dict[str, Any],
    reason: str,
    message: str,
) -> None:
    with pytest.raises(Rejection) as caught:
        placer.place(admitted(prompt(clock, tier=Tier.FREE), P4), cluster(prefill_node(), decode_node(**decode)))
    refusal = caught.value
    assert (refusal.stage, refusal.reason, refusal.http_status) == ("place", reason, 503)
    assert (refusal.priority_class, refusal.tier, refusal.workload_type) == ("P4", "free", "agent")
    assert refusal.message == message
    assert touched(registry) == {}  # main's handler counts it


def test_refusals_extend_the_streak_of_the_tenant(
    placer: Placer, rejections: RejectionHistory, clock: FakeClock
) -> None:
    """P2 at psi 0.9 waits 4 * (1 + 4 * 0.5) = 12 s, doubled by every recent rejection, at most 60 s (SI-012)."""
    no_decode_node = cluster(prefill_node(sm_active=0.9))

    def retry_after_s(tenant_id: str) -> int:
        with pytest.raises(Rejection) as caught:
            placer.place(admitted(prompt(clock, tenant_id=tenant_id)), no_decode_node)
        return caught.value.retry_after_s

    assert retry_after_s("tenant-a") == 12
    rejections.add("tenant-a", clock.now_ms)  # by admission
    assert [retry_after_s("tenant-a") for _ in range(2)] == [48, 60]
    assert retry_after_s("tenant-b") == 12
    clock.advance(120_000.0)  # admit.rejection_window_ms
    assert retry_after_s("tenant-a") == 12


# --------------------------------------------------------------------------- pending requests (SI-057)


def dispatch(pending: PendingRequests, request_id: str, placement: Placement, n_total: int) -> None:
    """What the queue does when it dispatches a prompt with 200 output tokens."""
    pending.add(request_id, n_total + 200 + 1728, expires_mono_ms=math.inf)
    pending.dispatch(
        request_id,
        PairLoad(
            prefill=placement.prefill,
            decode=placement.decode,
            n_compute=placement.n_compute,
            prefill_kv_tokens=n_total + 5184,
            prefill_blocks=placement.prefill_blocks,
            decode_kv_tokens=n_total + 200 + 1728,
            decode_blocks=placement.decode_blocks,
        ),
    )


def test_burst_stops_at_the_oom_limit(placer: Placer, pending: PendingRequests, clock: FakeClock) -> None:
    """Each request takes (30,000 + 5,184) / 823,680 = 4.27% of the prefill node: 0.5 + 9 * 0.0427 = 0.884, and one
    more would be 0.927. Without the pending requests, all 30 were placed, for a projected 1.78.
    """
    snap = cluster(prefill_node(kv_cache_usage=0.5), decode_node())
    for i in range(9):
        dispatch(pending, f"r{i}", placer.place(admitted(prompt(clock, 30_000)), snap), 30_000)
    with pytest.raises(Rejection, match="oom_watermark_exceeded"):
        placer.place(admitted(prompt(clock, 30_000)), snap)
    pending.discard("r0")
    assert placer.place(admitted(prompt(clock, 30_000)), snap).prefill == "p0"


def test_burst_is_spread_over_the_pairs(placer: Placer, pending: PendingRequests, clock: FakeClock) -> None:
    """All 30 used to go to p0 and d0."""
    snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node("d0"), decode_node("d1"))
    pairs = []
    for i in range(30):
        placement = placer.place(admitted(prompt(clock, 8000)), snap)
        dispatch(pending, f"r{i}", placement, 8000)
        pairs.append((placement.prefill, placement.decode))
    assert pairs == [("p0", "d0"), ("p1", "d1")] * 15


def test_pressure_does_not_count_pending_requests(placer: Placer, pending: PendingRequests, clock: FakeClock) -> None:
    """With them, d0 is at 0.91, where the fast-lane reservation would send batch traffic from p0 to p1."""
    pending.add("r1", 0, expires_mono_ms=math.inf)
    pending.dispatch("r1", PairLoad("elsewhere", "d0", 0, 0, 0, decode_kv_tokens=337_709, decode_blocks=0))
    occupy(pending, "p1", 1500)
    batch = replace(prompt(clock, 1000), traffic_class=BATCH)
    snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node())
    assert placer.place(admitted(batch), snap).prefill == "p0"
    measured = cluster(prefill_node("p0"), prefill_node("p1"), decode_node(dram_active=0.91))
    assert placer.place(admitted(batch), measured).prefill == "p1"


def test_tokens_ahead_delay_the_prefill(placer: Placer, pending: PendingRequests, clock: FakeClock) -> None:
    """Every WARM prefill node gets half of the 3,001 tokens that run first, rounded up."""
    nodes = [prefill_node("p0"), prefill_node("p1"), prefill_node("p2", state=WorkerState.DRAINING), decode_node()]
    occupy(pending, "p0", 500)
    occupy(pending, "p1", 600)
    placement = placer.place(admitted(prompt(clock)), cluster(*nodes), tokens_ahead=3001)
    assert placement.prefill == "p0"
    # (500 + 1,501 + 4,000) / 7,500 tokens/s, and the transfer
    assert placement.predicted_prefill_ms == pytest.approx(800.133333 + 187.695104)


def test_try_place_returns_the_reason_and_changes_nothing(
    placer: Placer, rejections: RejectionHistory, clock: FakeClock, registry: CollectorRegistry
) -> None:
    """The queue asks for every waiting request again and again."""
    full = cluster(prefill_node(), decode_node(kv_cache_usage=0.95))
    assert placer.try_place(admitted(prompt(clock)), cluster(prefill_node())) == "no_warm_workers"
    assert placer.try_place(admitted(prompt(clock)), full) == "oom_watermark_exceeded"
    assert rejections.count("tenant-a", clock.now_ms) == 0
    assert touched(registry) == {}
    fits = cluster(prefill_node(), decode_node())
    assert placer.try_place(admitted(prompt(clock)), fits) == placer.place(admitted(prompt(clock)), fits)


# --------------------------------------------------------------------------- straggler migration (SI-027)

STRAGGLER = replace(request(), pool_prefix_tokens=1152)


def busy_source(cfg: CPConfig, queued: int, *peers: NodeTelemetry) -> tuple[Placement, ClusterSnapshot]:
    """A request with 4,000 tokens on p0, which has this many others to compute first. The peers are as given."""
    placement = chosen(request(), cluster(prefill_node("p0"), decode_node()), cfg)
    return placement, cluster(prefill_node("p0", queued_prefill_tokens=queued + 4000), *peers, decode_node())


@pytest.mark.parametrize(("queued", "migrates"), [(3130, False), (3131, True)])
def test_request_migrates_if_the_wait_is_longer_than_the_whole_prefill_elsewhere(
    cfg: CPConfig, queued: int, migrates: bool
) -> None:
    """p1 loads (1,152 * 32,768 + 56,623,104) bytes at 1e10 bytes/s in 9.437 ms, and computes 2,848 tokens at 7,500
    tokens/s in 379.733 ms. With the margin that is 417.36 ms. The others on p0 take 417.333 or 417.467 ms.
    """
    cfg = cfg.model_copy(update={"hop": cfg.hop.model_copy(update={"migration_margin_ms": 28.19})})
    placement, snap = busy_source(cfg, queued, prefill_node("p1", pool_bandwidth_bps=1e10))
    moved = migrate(placement, STRAGGLER, snap, cfg)
    if not migrates:
        assert moved is None
        return
    assert moved is not None
    assert (moved.prefill, moved.decode) == ("p1", "d0")
    assert (moved.n_hit_hbm, moved.n_hit_pool, moved.n_compute) == (0, 1152, 2848)
    assert moved.prefill_blocks == 16  # ceil(4,000 / 576) + 9; loaded blocks take room as well
    kept = ("decode_blocks", "n_out_est", "predicted_decode_ms", "steering")
    assert [getattr(moved, name) for name in kept] == [getattr(placement, name) for name in kept]


def test_own_tokens_are_no_wait(cfg: CPConfig) -> None:
    placement, snap = busy_source(cfg, 0, prefill_node("p1"))
    assert migrate(placement, request(hbm_prefix_tokens={"p1": 3456}), snap, cfg) is None


@pytest.mark.parametrize(
    "p1",
    [
        prefill_node("p1", queued_prefill_tokens=1),
        prefill_node("p1", state=WorkerState.DRAINING),
        prefill_node("p1", kv_cache_usage=0.91),  # 0.91 + 9,184 / 823,680 is over 0.92
        prefill_node("p1", kv_token_capacity=0),
    ],
    ids=["busy", "draining", "full", "unknown capacity"],
)
def test_peer_must_be_able_to_start_at_once(cfg: CPConfig, p1: NodeTelemetry) -> None:
    placement, snap = busy_source(cfg, 50_000, p1)
    assert migrate(placement, request(), snap, cfg) is None


def test_peer_needs_a_link_to_the_decode_node(cfg: CPConfig) -> None:
    placement, snap = busy_source(cfg, 50_000, prefill_node("p1"))
    unlinked = replace(snap, links={("p0", "d0"): LINK})
    assert migrate(placement, request(), snap, cfg) is not None
    assert migrate(placement, request(), unlinked, cfg) is None


def test_cheapest_peer_wins(cfg: CPConfig) -> None:
    placement, snap = busy_source(cfg, 50_000, *(prefill_node(node_id) for node_id in ("p3", "p2", "p1")))

    def target(**cached: int) -> str:
        moved = migrate(placement, request(hbm_prefix_tokens=cached), snap, cfg)
        assert moved is not None
        return moved.prefill

    assert target(p3=1152) == "p3"
    assert target() == "p1"  # all cost the same


def test_full_decode_node_does_not_stop_a_migration(cfg: CPConfig) -> None:
    """The snapshot already has the request there, and it stays there either way."""
    placement, snap = busy_source(cfg, 50_000, prefill_node("p1"))
    full = replace(snap, nodes={**snap.nodes, "d0": decode_node(kv_cache_usage=0.95)})
    assert migrate(placement, request(), full, cfg) is not None


@pytest.mark.parametrize("gone", ["p0", "d0"])
def test_vanished_node_stops_the_migration(cfg: CPConfig, gone: str) -> None:
    placement, snap = busy_source(cfg, 50_000, prefill_node("p1"))
    left = replace(snap, nodes={node_id: node for node_id, node in snap.nodes.items() if node_id != gone})
    assert migrate(placement, request(), left, cfg) is None


def test_placer_looks_for_a_peer_only_if_others_wait(
    placer: Placer, index: PrefixIndex, pending: PendingRequests, clock: FakeClock
) -> None:
    snap = cluster(prefill_node("p0"), prefill_node("p1"), decode_node())
    decision = admitted(prompt(clock))
    placement = placer.place(decision, snap)
    dispatch(pending, "r1", placement, 4000)
    index.lookups.clear()
    assert placer.migrate(decision, placement, snap) is None
    assert index.lookups == []
    occupy(pending, "p0", 10_000)
    moved = placer.migrate(decision, placement, snap)
    assert moved is not None
    assert (moved.prefill, moved.n_compute) == ("p1", 4000)


# --------------------------------------------------------------------------- request flow


async def test_placement_within_the_request_flow(
    cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, index: PrefixIndex
) -> None:
    flow = Flow(cfg, clock, metrics, index)
    capacity = cfg.guard.bucket_capacity_units[Tier.PAID]
    busy = cluster(prefill_node(), decode_node(dram_active=0.90))

    # 721.028 ms until decoding starts and 2,841.526 ms of decoding. The penalty of 28,415 ms is no prediction.
    placement = await flow(prompt(clock, request_id="r1", jct_budget_ms=3563.0), busy)
    assert placement.predicted_e2e_ms == pytest.approx(3562.554897)
    held = (5928, capacity - 4800)  # 4,000 + 200 + 1,728 KV tokens and 4,000 + 4 * 200 units
    assert await flow.held() == held

    with pytest.raises(Rejection, match="shed_slo_slack"):
        await flow(prompt(clock, request_id="r2", jct_budget_ms=3562.0), busy)
    assert await flow.held() == held

    # 0.915 + 5,928 / 823,680 = 0.9222 is within the KV ceiling of P2 (0.94), but beyond the placement limit (0.92).
    full = cluster(prefill_node(), decode_node(kv_cache_usage=0.915))
    with pytest.raises(Rejection, match="oom_watermark_exceeded") as caught:
        await flow(prompt(clock, request_id="r3"), full)
    assert caught.value.retry_after_s == 27  # 4 * 2 * (1 + 4 * 0.575) = 26.4, doubled by the slack shed before it
    assert await flow.held() == held
