"""Joint (prefill, decode) placement: argmin of Cost(P_i, D_j) in milliseconds.

CLAUDE.md Part 3 §2; defaults SI-002 to SI-007, SI-020, SI-022, SI-025, SI-035 and SI-055 to SI-058. `score_pairs`
and `place` are pure. `Placer` adds the block index, the metrics and the tenant's rejection streak. The ingress calls
it between the two steps of `AdmissionController`, and the queue again when it dispatches a request that has waited.

A `Placement` also predicts how long the request will take, for the slack check and the deadline gates: T_TTFT until
the decode worker has the prompt, then N_out decode steps at peak bandwidth. T_TPOT_penalty only steers, and is not a
prediction (SI-020).

Refusals are raised as `Rejection`, which the ingress handler counts.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from control_plane.capabilities.admit import (
    AdmitDecision,
    RejectionHistory,
    cluster_pressure,
    retry_after_s,
    reusable_blocks,
)
from control_plane.config import CPConfig, PlaceConfig
from control_plane.models import (
    CacheTier,
    Clock,
    ClusterSnapshot,
    FastTrackMechanism,
    KVProtectionMechanism,
    LinkTelemetry,
    NodeRole,
    NodeTelemetry,
    PlaceRejectReason,
    PriorityClass,
    Rejection,
    RejectStage,
    Tier,
    TrafficClass,
    WorkerState,
    WorkloadType,
)
from control_plane.telemetry.collector import POOL_NODE, GlobalBlockIndex, PendingRequests
from control_plane.telemetry.ewma import Ewma
from control_plane.telemetry.metrics import CPMetrics

PairMatrix: TypeAlias = npt.NDArray[np.float64]
"""Shape (number of WARM prefill nodes, number of WARM decode nodes), both in the order of their ids."""

PairMask: TypeAlias = npt.NDArray[np.bool_]

_NO_LINK = LinkTelemetry(bandwidth_bps=0.0, congestion=0.0)

_CLIENT_MESSAGES: Mapping[PlaceRejectReason, str] = {
    PlaceRejectReason.NO_WARM_WORKERS: "no worker is ready to take the request",
    PlaceRejectReason.OOM_WATERMARK_EXCEEDED: "the cluster's KV cache is too full for this request",
}


@dataclass(frozen=True, slots=True)
class RequestFeatures:
    """Everything the cost model needs to know about one request."""

    n_total: int
    n_out_est: int
    priority_class: PriorityClass
    traffic_class: TrafficClass
    psi: float
    hbm_prefix_tokens: Mapping[str, int]  # N_hit,HBM per prefill node
    pool_prefix_tokens: int  # contiguous prefix resident in the Mooncake pool
    decode_prefix_tokens: Mapping[str, int]  # N_hit,HBM per decode node: attention blocks only (SI-058)
    yielding_decode: frozenset[str] = frozenset()  # decode nodes to keep free for interactive streams (SI-025)


@dataclass(frozen=True, slots=True)
class PrefillTerms:
    """What a prefill node adds to the cost of every pair it is in."""

    node_id: str
    n_hit_hbm: int
    n_hit_pool: int  # 0 on a worker that does not look up the pool
    n_compute: int
    exec_ms: float  # T_exec
    fetch_ms: float  # the part of T_transfer that loads the pool hit
    phi_oom: float  # inf beyond the OOM limit, or without a known KV capacity
    new_blocks: int  # dB_new, with the recurrent state (SI-005)
    psi_evict: float
    protected_overflow: int  # blocks that do not fit on the node, if it holds protected sessions
    interactive_ms: float  # Psi_fastlane of interactive traffic
    reserve_ms: float  # Psi_fastlane of all other traffic


@dataclass(frozen=True, slots=True)
class DecodeTerms:
    """What a decode node adds to the cost of every pair it is in."""

    node_id: str
    missing_bytes: float  # what the prefill node has to send: the KV that is not resident, and the state
    decode_ms: float  # the predicted decode time (SI-020)
    tpot_penalty_ms: float
    phi_oom: float
    new_blocks: int
    psi_evict: float
    protected_overflow: int
    interactive_ms: float
    has_free_slot: bool  # it runs fewer requests than --max-num-seqs allows (SI-060)


@dataclass(frozen=True, slots=True)
class PairScores:
    """Every cost term for every pair of WARM nodes. A pair that cannot take the request costs `inf`."""

    prefill_ids: tuple[str, ...]
    decode_ids: tuple[str, ...]
    prefill: tuple[PrefillTerms, ...]
    decode: tuple[DecodeTerms, ...]
    usable: PairMask  # both KV capacities are known, and the link has bandwidth (SI-056)
    ttft_ms: PairMatrix
    decode_ms: PairMatrix
    tpot_penalty_ms: PairMatrix
    phi_oom: PairMatrix
    psi_evict: PairMatrix
    psi_fastlane: PairMatrix
    cost: PairMatrix
    cost_without_evict: PairMatrix  # leaves out lambda_3 * Psi_evict (SI-006)
    cost_without_reserve: PairMatrix  # leaves out the fast-lane reservation (SI-007)


@dataclass(frozen=True, slots=True)
class PlacementTerms:
    """Cost terms of the chosen pair.

    T_TTFT is also the predicted prefill time. T_TPOT_penalty is not the predicted decode time: it is that time
    divided by (1 - rho_HBM), which is 10 times as much at 0.90 (SI-020).
    """

    ttft_ms: float
    tpot_penalty_ms: float
    phi_oom: float
    psi_evict: float
    psi_fastlane: float
    cost: float


@dataclass(frozen=True, slots=True)
class Steering:
    """What changed the decision (SI-006, SI-007, SI-024). Counters increment only in that case."""

    eviction_avoided_blocks: int
    fast_lane_reserved: bool
    burst_yielded: bool = False  # the cheapest decode node was left to its interactive streams


@dataclass(frozen=True, slots=True)
class Placement:
    """The chosen pair, and what the later stages need to know about it."""

    prefill: str
    decode: str
    n_hit_hbm: int  # on the prefill node
    n_hit_pool: int  # 0 on a worker that does not look up the pool
    n_compute: int
    n_out_est: int
    prefill_blocks: int  # new blocks on each node, dB_new of SI-005
    decode_blocks: int
    terms: PlacementTerms
    predicted_decode_ms: float
    steering: Steering

    @property
    def predicted_prefill_ms(self) -> float:
        return self.terms.ttft_ms

    @property
    def predicted_e2e_ms(self) -> float:
        """T_E2E of the slack check, and the time that the queue-exit gate must find left."""
        return self.predicted_prefill_ms + self.predicted_decode_ms


# --------------------------------------------------------------------------- scoring


def score_pairs(features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> PairScores:
    """Compute every cost term for every pair of WARM nodes."""
    prefill_nodes, decode_nodes = _warm_nodes(snap, NodeRole.PREFILL), _warm_nodes(snap, NodeRole.DECODE)
    prefill = tuple(_prefill_terms(node, features, cfg) for node in prefill_nodes)
    decode = tuple(_decode_terms(node, features, cfg) for node in decode_nodes)
    shape = (len(prefill), len(decode))

    links = [_link(snap, p, d) for p in prefill_nodes for d in decode_nodes]
    bandwidth = np.array([link.bandwidth_bps for link in links], dtype=np.float64).reshape(shape)
    congestion = np.array([link.congestion for link in links], dtype=np.float64).reshape(shape)
    usable = bandwidth > 0
    link_ms = np.divide(
        np.broadcast_to(_per_decode([d.missing_bytes for d in decode]), shape) * 1000.0,
        bandwidth * (1.0 - np.minimum(congestion, cfg.place.saturation_cap)),
        out=np.full(shape, np.inf),
        where=usable,
    )

    ttft_ms = _per_prefill([p.exec_ms + p.fetch_ms for p in prefill]) + link_ms
    decode_ms = np.broadcast_to(_per_decode([d.decode_ms for d in decode]), shape)
    tpot_penalty_ms = np.broadcast_to(_per_decode([d.tpot_penalty_ms for d in decode]), shape)
    phi_oom = _per_prefill([p.phi_oom for p in prefill]) + _per_decode([d.phi_oom for d in decode])
    psi_evict = _per_prefill([p.psi_evict for p in prefill]) + _per_decode([d.psi_evict for d in decode])
    interactive_ms = _per_prefill([p.interactive_ms for p in prefill]) + _per_decode([d.interactive_ms for d in decode])
    reserve_ms = _per_prefill([p.reserve_ms for p in prefill])

    fits = np.isfinite(phi_oom)
    oom_ms = cfg.place.lambda_oom_ms * np.where(fits, phi_oom, 0.0)  # 0 * inf would be NaN
    evict_ms = cfg.place.lambda_evict_ms * psi_evict
    other_ms = ttft_ms + cfg.place.lambda_tpot * tpot_penalty_ms + oom_ms + interactive_ms  # inf if not usable
    return PairScores(
        prefill_ids=tuple(p.node_id for p in prefill),
        decode_ids=tuple(d.node_id for d in decode),
        prefill=prefill,
        decode=decode,
        usable=usable,
        ttft_ms=ttft_ms,
        decode_ms=decode_ms,
        tpot_penalty_ms=tpot_penalty_ms,
        phi_oom=phi_oom,
        psi_evict=psi_evict,
        psi_fastlane=interactive_ms + reserve_ms,
        cost=np.where(fits, other_ms + evict_ms + reserve_ms, np.inf),
        cost_without_evict=np.where(fits, other_ms + reserve_ms, np.inf),
        cost_without_reserve=np.where(fits, other_ms + evict_ms, np.inf),
    )


def _warm_nodes(snap: ClusterSnapshot, role: NodeRole) -> list[NodeTelemetry]:
    nodes = [node for node in snap.nodes.values() if node.role is role and node.state is WorkerState.WARM]
    return sorted(nodes, key=lambda node: node.node_id)


def _link(snap: ClusterSnapshot, prefill: NodeTelemetry, decode: NodeTelemetry) -> LinkTelemetry:
    """Return the link between two nodes, or `_NO_LINK` when the pair is not usable (SI-056)."""
    if prefill.kv_token_capacity <= 0 or decode.kv_token_capacity <= 0:
        return _NO_LINK
    return snap.links.get((prefill.node_id, decode.node_id), _NO_LINK)


def _per_prefill(values: list[float]) -> PairMatrix:
    """A column with one value per prefill node. It broadcasts over the decode nodes."""
    return np.array(values, dtype=np.float64).reshape(-1, 1)


def _per_decode(values: list[float]) -> PairMatrix:
    """A row with one value per decode node. It broadcasts over the prefill nodes."""
    return np.array(values, dtype=np.float64).reshape(1, -1)


def _prefill_tps(node: NodeTelemetry, cfg: CPConfig) -> float:
    """R_base * (1 - eta * rho_SM): the tokens that a node prefills per second."""
    return cfg.model.r_base_tps * (1.0 - cfg.place.eta * node.sm_active)


def _prefill_terms(node: NodeTelemetry, features: RequestFeatures, cfg: CPConfig) -> PrefillTerms:
    model, weights = cfg.model, cfg.place
    n_total, queued = features.n_total, node.queued_prefill_tokens

    n_hit_hbm = min(features.hbm_prefix_tokens.get(node.node_id, 0), n_total)
    # Without bandwidth, the worker does not look up the pool. Otherwise vLLM loads every longer hit (SI-002).
    n_hit_pool = max(0, min(features.pool_prefix_tokens, n_total) - n_hit_hbm) if node.pool_bandwidth_bps > 0 else 0
    n_compute = n_total - n_hit_hbm - n_hit_pool
    exec_s = (queued + n_compute) / _prefill_tps(node, cfg)
    fetch_s = (n_hit_pool * model.s_token_bytes + model.s_state_bytes) / node.pool_bandwidth_bps if n_hit_pool else 0.0

    # Fetched blocks need HBM too.
    new_blocks = math.ceil((n_total - n_hit_hbm) / model.block_size_tokens) + model.state_blocks(node.role)
    psi_evict, protected_overflow = _evict(node, new_blocks, weights)
    interactive = features.traffic_class is TrafficClass.INTERACTIVE
    fast_lane = features.psi >= weights.fastlane_reserve_psi and queued < weights.fastlane_reserve_queue_tokens
    return PrefillTerms(
        node_id=node.node_id,
        n_hit_hbm=n_hit_hbm,
        n_hit_pool=n_hit_pool,
        n_compute=n_compute,
        exec_ms=exec_s * 1000.0,
        fetch_ms=fetch_s * 1000.0,
        phi_oom=_phi_oom(node, n_total, features.priority_class, cfg),
        new_blocks=new_blocks,
        psi_evict=psi_evict,
        protected_overflow=protected_overflow,
        interactive_ms=weights.fastlane_queue_weight * queued if interactive else 0.0,
        reserve_ms=weights.fastlane_reserve_penalty if fast_lane and not interactive else 0.0,
    )


def _decode_terms(node: NodeTelemetry, features: RequestFeatures, cfg: CPConfig) -> DecodeTerms:
    model, weights = cfg.model, cfg.place
    n_final = features.n_total + features.n_out_est

    # KV_active: U_KV counts the blocks that requests hold, and no idle cached ones (SI-035)
    kv_active = node.kv_cache_usage * node.kv_token_capacity * model.s_token_bytes
    step_bytes = model.weights_bytes + kv_active + features.n_total * model.s_token_bytes + model.s_state_bytes
    decode_ms = features.n_out_est * step_bytes / model.hbm_peak_bps * 1000.0

    n_resident = min(features.decode_prefix_tokens.get(node.node_id, 0), features.n_total)
    resident_blocks = math.ceil(n_resident / model.block_size_tokens)
    new_blocks = math.ceil(n_final / model.block_size_tokens) - resident_blocks + model.state_blocks(node.role)
    psi_evict, protected_overflow = _evict(node, new_blocks, weights)
    interactive = features.traffic_class is TrafficClass.INTERACTIVE
    return DecodeTerms(
        node_id=node.node_id,
        missing_bytes=(features.n_total - n_resident) * model.s_token_bytes + model.s_state_bytes,
        decode_ms=decode_ms,
        tpot_penalty_ms=decode_ms / (1.0 - min(node.dram_active, weights.saturation_cap)),
        phi_oom=_phi_oom(node, n_final, features.priority_class, cfg),
        new_blocks=new_blocks,
        psi_evict=psi_evict,
        protected_overflow=protected_overflow,
        interactive_ms=weights.fastlane_batch_weight * node.running_seqs if interactive else 0.0,
        has_free_slot=node.running_seqs < model.max_num_seqs,
    )


def oom_limit(priority_class: PriorityClass, cfg: PlaceConfig) -> float:
    """Return the projected KV usage beyond which a node cannot take a request of this class."""
    return cfg.oom_limit_p0 if priority_class is PriorityClass.P0 else cfg.oom_limit


def _phi_oom(node: NodeTelemetry, kv_tokens: int, priority_class: PriorityClass, cfg: CPConfig) -> float:
    """Return one node's half of Phi_OOM, 1 / (1 - projected KV usage), or `inf` beyond the limit (SI-004)."""
    if node.kv_token_capacity <= 0:
        return math.inf
    model = cfg.model
    request_bytes = kv_tokens * model.s_token_bytes + model.state_bytes(node.role)
    projected = node.kv_cache_usage + request_bytes / (node.kv_token_capacity * model.s_token_bytes)
    fits = projected <= oom_limit(priority_class, cfg.place) and projected < 1.0
    return 1.0 / (1.0 - projected) if fits else math.inf


def _evict(node: NodeTelemetry, new_blocks: int, cfg: PlaceConfig) -> tuple[float, int]:
    """Return one node's half of Psi_evict (SI-005), and its overflow blocks if it holds protected sessions."""
    overflow = max(0, new_blocks - node.free_blocks)
    penalty = overflow * (1.0 + cfg.evict_protected_weight * node.protected_ratio)
    return penalty, overflow if node.protected_ratio > 0 else 0


# --------------------------------------------------------------------------- decision


def place(features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> Placement | PlaceRejectReason:
    """Return the cheapest pair, or why there is none (SI-056). Ties go to the lowest (prefill id, decode id)."""
    scores = score_pairs(features, snap, cfg)
    if not scores.usable.any():
        return PlaceRejectReason.NO_WARM_WORKERS
    candidates = scores.usable & np.isfinite(scores.phi_oom)
    if not candidates.any():
        return PlaceRejectReason.OOM_WATERMARK_EXCEEDED
    with_slot = candidates & np.array([decode.has_free_slot for decode in scores.decode])
    if with_slot.any():  # otherwise the request waits for one in the queue (SI-060)
        candidates = with_slot
    burst_yielded = False
    if features.yielding_decode and features.traffic_class is not TrafficClass.INTERACTIVE:
        undisturbed = candidates & np.array([d not in features.yielding_decode for d in scores.decode_ids])
        if undisturbed.any():  # otherwise use a yielding node, and hop clamps the output (SI-025)
            burst_yielded = not undisturbed[_cheapest(scores.cost, candidates)]
            candidates = undisturbed

    p, d = _cheapest(scores.cost, candidates)
    prefill, decode = scores.prefill[p], scores.decode[d]
    return Placement(
        prefill=prefill.node_id,
        decode=decode.node_id,
        n_hit_hbm=prefill.n_hit_hbm,
        n_hit_pool=prefill.n_hit_pool,
        n_compute=prefill.n_compute,
        n_out_est=features.n_out_est,
        prefill_blocks=prefill.new_blocks,
        decode_blocks=decode.new_blocks,
        terms=_cost_terms(scores, p, d),
        predicted_decode_ms=float(scores.decode_ms[p, d]),
        steering=replace(_steering(scores, candidates, p, d), burst_yielded=burst_yielded),
    )


def migrate(placement: Placement, features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> Placement | None:
    """Move a dispatched request to an idle prefill worker that is done before P_i would even begin (SI-027).

    `snap` already has the request on both of its nodes, so P_i's queue contains its own tokens. D_j stays, with its
    predictions, and is not judged again: it would count the request twice.
    """
    scores = score_pairs(features, snap, cfg)
    source = snap.nodes.get(placement.prefill)
    if source is None or placement.decode not in scores.decode_ids:
        return None
    d = scores.decode_ids.index(placement.decode)
    idle = [
        p
        for p, peer in enumerate(scores.prefill)
        if snap.nodes[peer.node_id].queued_prefill_tokens == 0 and scores.usable[p, d] and math.isfinite(peer.phi_oom)
    ]
    if not idle:
        return None
    p = min(idle, key=lambda p: scores.prefill[p].fetch_ms + scores.prefill[p].exec_ms)
    peer = scores.prefill[p]
    wait_ms = (source.queued_prefill_tokens - placement.n_compute) / _prefill_tps(source, cfg) * 1000.0
    if wait_ms <= peer.fetch_ms + peer.exec_ms + cfg.hop.migration_margin_ms:
        return None
    return replace(
        placement,
        prefill=peer.node_id,
        n_hit_hbm=peer.n_hit_hbm,
        n_hit_pool=peer.n_hit_pool,
        n_compute=peer.n_compute,
        prefill_blocks=peer.new_blocks,
        terms=_cost_terms(scores, p, d),
    )


def _cost_terms(scores: PairScores, p: int, d: int) -> PlacementTerms:
    return PlacementTerms(
        ttft_ms=float(scores.ttft_ms[p, d]),
        tpot_penalty_ms=float(scores.tpot_penalty_ms[p, d]),
        phi_oom=float(scores.phi_oom[p, d]),
        psi_evict=float(scores.psi_evict[p, d]),
        psi_fastlane=float(scores.psi_fastlane[p, d]),
        cost=float(scores.cost[p, d]),
    )


def _cheapest(cost: PairMatrix, candidates: PairMask) -> tuple[int, int]:
    """Return the cheapest candidate. The matrix is in id order, and argmin returns the first of equals."""
    indices = np.flatnonzero(candidates)
    p, d = divmod(int(indices[np.argmin(cost.ravel()[indices])]), cost.shape[1])
    return p, d


def _steering(scores: PairScores, candidates: PairMask, p: int, d: int) -> Steering:
    """Choose again without each steering term, and compare with the chosen pair (p, d).

    A term changed the choice only if the chosen pair has less of it. If both pairs have the same amount, adding it
    can only have rounded away a tiny difference between them.
    """
    other_p, other_d = _cheapest(scores.cost_without_evict, candidates)
    avoided_blocks = 0
    if scores.psi_evict[p, d] < scores.psi_evict[other_p, other_d]:
        if other_p != p:
            avoided_blocks += scores.prefill[other_p].protected_overflow
        if other_d != d:
            avoided_blocks += scores.decode[other_d].protected_overflow
    other_p, _ = _cheapest(scores.cost_without_reserve, candidates)
    return Steering(
        eviction_avoided_blocks=avoided_blocks,
        fast_lane_reserved=scores.prefill[p].reserve_ms < scores.prefill[other_p].reserve_ms,
    )


# --------------------------------------------------------------------------- state and side effects


class OutputLengths:
    """Mean output length per workload type, for estimating N_out (SI-055). Kept in process."""

    def __init__(self, cfg: PlaceConfig) -> None:
        self._means = {
            workload_type: Ewma(cfg.output_tokens_alpha, initial=cfg.output_tokens_prior)
            for workload_type in WorkloadType
        }

    def observe(self, workload_type: WorkloadType, output_tokens: int) -> None:
        """Add a stream that ended normally. The length of an aborted one says nothing about the request."""
        self._means[workload_type].update(output_tokens)

    def estimate(self, workload_type: WorkloadType, max_tokens: int) -> int:
        """Return N_out = min(max_tokens, mean) in whole tokens, at least 1."""
        mean = self._means[workload_type].value
        assert mean is not None  # it starts at the prior
        return max(1, min(max_tokens, round(mean)))


class Placer:
    """Looks up the request's cached prefixes, chooses a pair, and counts the steering of requests that run."""

    def __init__(
        self,
        cfg: CPConfig,
        *,
        index: GlobalBlockIndex,
        pending: PendingRequests,
        output_lengths: OutputLengths,
        rejections: RejectionHistory,
        clock: Clock,
        rng: random.Random,
        metrics: CPMetrics,
    ) -> None:
        """`rejections` is `AdmissionController.rejections`: one streak per tenant for all stages (SI-053)."""
        self._cfg = cfg
        self._index = index
        self._pending = pending
        self._output_lengths = output_lengths
        self._rejections = rejections
        self._clock = clock
        self._rng = rng
        self._metrics = metrics

    def place(
        self,
        decision: AdmitDecision,
        snap: ClusterSnapshot,
        *,
        yielding_decode: frozenset[str] = frozenset(),
        tokens_ahead: int = 0,
    ) -> Placement:
        """Like `try_place`, but raises `Rejection` (HTTP 503) when no pair can take the request.

        When this raises, the caller calls `release_and_refund` and `Dispatcher.finished`.
        """
        placement = self.try_place(decision, snap, yielding_decode=yielding_decode, tokens_ahead=tokens_ahead)
        if isinstance(placement, PlaceRejectReason):
            raise self._rejection(decision, placement, cluster_pressure(snap))
        return placement

    def try_place(
        self,
        decision: AdmitDecision,
        snap: ClusterSnapshot,
        *,
        yielding_decode: frozenset[str] = frozenset(),
        tokens_ahead: int = 0,
    ) -> Placement | PlaceRejectReason:
        """Choose a pair for an admitted request, or say why there is none. Changes and counts nothing.

        `snap` is the measured snapshot. Psi describes it, and the pair is chosen with the pending requests added, or a
        burst would all go to one pair (SI-057). `tokens_ahead` is the queue that the request still has to wait for.

        Synchronous on purpose: the index must not change between reading it and choosing.
        """
        psi = cluster_pressure(snap)  # decision.psi is as old as the request's wait in the queue
        features = self._features(decision, snap, psi, yielding_decode)
        return place(features, self._pending.added_to(snap, tokens_ahead=tokens_ahead), self._cfg)

    def migrate(self, decision: AdmitDecision, placement: Placement, snap: ClusterSnapshot) -> Placement | None:
        """Return a better prefill worker for a request that was just dispatched, or None. `snap` is the measured one.

        The queue gives a busy worker no further request (SI-060), so there is hardly ever anything to look up.
        """
        if self._pending.queued_tokens(placement.prefill) <= placement.n_compute:
            return None
        features = self._features(decision, snap, cluster_pressure(snap), frozenset())
        return migrate(placement, features, self._pending.added_to(snap, tokens_ahead=0), self._cfg)

    def count_steering(self, placement: Placement, tier: Tier) -> None:
        """Count what steering changed. The queue calls this once per request, at dispatch.

        `place` must not count: `check_slack` can still shed the request, and one that has waited is placed again.
        """
        steering = placement.steering
        if steering.eviction_avoided_blocks:
            self._metrics.kv_blocks_protected.labels(
                mechanism=KVProtectionMechanism.EVICTION_AVOIDED_ROUTING, tier=tier
            ).inc(steering.eviction_avoided_blocks)
        if steering.fast_lane_reserved:
            self._metrics.interactive_fasttrack.labels(mechanism=FastTrackMechanism.PLACEMENT_FAST_LANE_RESERVE).inc()
        if steering.burst_yielded:
            self._metrics.interactive_fasttrack.labels(mechanism=FastTrackMechanism.DECODE_BURST_YIELD).inc()

    def _features(
        self, decision: AdmitDecision, snap: ClusterSnapshot, psi: float, yielding_decode: frozenset[str]
    ) -> RequestFeatures:
        ctx = decision.ctx
        block_hashes = reusable_blocks(ctx.block_hashes, ctx.n_total, self._cfg.model.block_size_tokens)

        def cached(role: NodeRole) -> dict[str, int]:
            return {
                node.node_id: self._index.longest_prefix(block_hashes, node.node_id, CacheTier.HBM)
                for node in _warm_nodes(snap, role)
            }

        return RequestFeatures(
            n_total=ctx.n_total,
            n_out_est=self._output_lengths.estimate(ctx.workload_type, ctx.max_tokens),
            priority_class=decision.priority_class,
            traffic_class=ctx.traffic_class,
            psi=psi,
            hbm_prefix_tokens=cached(NodeRole.PREFILL),
            pool_prefix_tokens=self._index.longest_prefix(block_hashes, POOL_NODE, CacheTier.POOL),
            decode_prefix_tokens=cached(NodeRole.DECODE),
            yielding_decode=yielding_decode,
        )

    def _rejection(self, decision: AdmitDecision, reason: PlaceRejectReason, psi: float) -> Rejection:
        """Build the HTTP 503, and add it to the tenant's streak."""
        ctx, pclass, now_ms = decision.ctx, decision.priority_class, self._clock.monotonic_ms()
        tenant_id = ctx.identity.tenant_id
        attempt = self._rejections.count(tenant_id, now_ms)
        self._rejections.add(tenant_id, now_ms)
        return Rejection(
            stage=RejectStage.PLACE,
            reason=reason,
            http_status=503,
            priority_class=pclass,
            retry_after_s=retry_after_s(pclass, psi, attempt, self._cfg.admit, self._rng),
            tier=ctx.identity.tier,
            workload_type=ctx.workload_type,
            message=_CLIENT_MESSAGES[reason],
        )
