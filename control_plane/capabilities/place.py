"""Joint (prefill, decode) placement: argmin of Cost(P_i, D_j) in milliseconds (CLAUDE.md Part 3 §2)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TypeAlias

import numpy as np
import numpy.typing as npt

from control_plane.config import CPConfig
from control_plane.models import ClusterSnapshot, PriorityClass, RequestContext, TrafficClass

PairMatrix: TypeAlias = npt.NDArray[np.float64]
"""Shape (number of prefill nodes, number of decode nodes)."""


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
    decode_prefix_tokens: Mapping[str, int]  # prefix already resident per decode node


@dataclass(frozen=True, slots=True)
class PairScores:
    """Every cost term for every candidate pair. Invalid pairs cost `inf`."""

    prefill_ids: tuple[str, ...]
    decode_ids: tuple[str, ...]
    ttft_ms: PairMatrix
    tpot_penalty_ms: PairMatrix
    phi_oom: PairMatrix
    psi_evict: PairMatrix
    psi_fastlane: PairMatrix
    cost: PairMatrix


@dataclass(frozen=True, slots=True)
class PlacementTerms:
    """Terms of the chosen pair. Later gates use the first two as predicted prefill and decode time (SI-020)."""

    ttft_ms: float
    tpot_penalty_ms: float
    phi_oom: float
    psi_evict: float
    psi_fastlane: float
    cost: float


@dataclass(frozen=True, slots=True)
class Steering:
    """Which terms changed the decision (SI-006, SI-007). Counters increment only in that case."""

    eviction_avoided_blocks: int
    fast_lane_reserved: bool


@dataclass(frozen=True, slots=True)
class Placement:
    prefill: str
    decode: str
    terms: PlacementTerms
    steering: Steering


def score_pairs(features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> PairScores:
    """Score all pairs of WARM nodes. Pure: the same inputs always give the same scores.

    Transfer, decode and KV-use terms include the fixed recurrent state S_state (SI-035).
    """
    raise NotImplementedError


def place(ctx: RequestContext, features: RequestFeatures, snap: ClusterSnapshot, cfg: CPConfig) -> Placement:
    """Return the cheapest pair, breaking ties by (cost, prefill id, decode id).

    Raises `Rejection` with `no_warm_workers` or `oom_watermark_exceeded` (HTTP 503).
    """
    raise NotImplementedError
