"""Admission: priority classes, tiered KV ceilings, degradation, WRED, tenant caps and slack.

CLAUDE.md Part 3 §3. Checks run in the SI-014 order and in two phases: `admit` before placement,
then `check_slack` once placement has predicted the end-to-end latency.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from control_plane.config import AdmitConfig
from control_plane.models import (
    ClusterSnapshot,
    PriorityClass,
    RequestContext,
    ReservationResult,
    StateStore,
    Tier,
)


@dataclass(frozen=True, slots=True)
class TenantState:
    """What admission needs to know about the tenant at decision time."""

    kv_tokens: int  # active KV reservations
    recent_rejections: int  # consecutive, for the backoff exponent (SI-012)


@dataclass(frozen=True, slots=True)
class AdmitDecision:
    """An admitted request after degradation. Refusals are raised as `Rejection`."""

    priority_class: PriorityClass
    psi: float
    n_total: int
    n_hit: int
    max_tokens: int
    dropped_chunks: tuple[tuple[int, int], ...]
    max_tokens_clamped: bool

    @property
    def n_compute(self) -> int:
        return self.n_total - self.n_hit

    @property
    def degraded(self) -> bool:
        return bool(self.dropped_chunks) or self.max_tokens_clamped


def priority_class(tier: Tier, *, session_turn: int, is_rag: bool, rag_tokens: int) -> PriorityClass:
    """Map tier, session turn and RAG context to P0-P5 (CLAUDE.md Part 3 §3.1).

    Takes plain fields because guard needs the class for its rejections before a `RequestContext` exists.
    """
    paid = tier is Tier.PAID
    if session_turn >= 2:
        return PriorityClass.P0 if paid else PriorityClass.P3
    if is_rag or rag_tokens > 0:
        return PriorityClass.P1 if paid else PriorityClass.P5
    return PriorityClass.P2 if paid else PriorityClass.P4


def classify(ctx: RequestContext) -> PriorityClass:
    """Return the priority class of a validated request."""
    return priority_class(
        ctx.identity.tier, session_turn=ctx.session_turn, is_rag=ctx.is_rag, rag_tokens=ctx.rag_tokens
    )


def cluster_pressure(snap: ClusterSnapshot) -> float:
    """Psi = max(U_KV, rho_SM(prefill), rho_HBM(decode)), using means over WARM nodes (SI-001)."""
    raise NotImplementedError


def admit(
    ctx: RequestContext, snap: ClusterSnapshot, tenant_state: TenantState, rng: random.Random, cfg: AdmitConfig
) -> AdmitDecision:
    """Run every pre-placement check. Raises `Rejection` with HTTP 429 (tenant cap) or 503."""
    raise NotImplementedError


def check_slack(ctx: RequestContext, decision: AdmitDecision, predicted_e2e_ms: float, cfg: AdmitConfig) -> None:
    """Raise `Rejection(shed_slo_slack)` when the remaining JCT slack is below the class's floor."""
    raise NotImplementedError


def wred_shed_probability(
    priority_class: PriorityClass, psi: float, n_compute: int, cfg: AdmitConfig, *, gamma: float | None = None
) -> float:
    """P_shed of Effective-Compute WRED. `gamma` overrides the class value while decode-bound (SI-009)."""
    raise NotImplementedError


def retention_score(
    priority_class: PriorityClass, *, n_sunk: int, h_cache: float, n_compute: int, cfg: AdmitConfig
) -> float:
    """Return w_tier(c) + alpha * ln(1 + N_sunk) + beta * H_cache - delta * (N_compute / 1024)."""
    raise NotImplementedError


def retry_after_s(priority_class: PriorityClass, psi: float, attempt: int, cfg: AdmitConfig, rng: random.Random) -> int:
    """Return the exponential, fully jittered `Retry-After` value in whole seconds (SI-012)."""
    raise NotImplementedError


class TenantKVLedger:
    """Per-tenant KV reservations. Every exit path of a request releases exactly once."""

    def __init__(self, store: StateStore) -> None:
        self._store = store

    async def reserve(
        self, tenant_id: str, request_id: str, tokens: int, lease_ms: float, cap_tokens: int | None
    ) -> ReservationResult:
        raise NotImplementedError

    async def release(self, tenant_id: str, request_id: str) -> int:
        """Return the released token count; 0 when already released."""
        raise NotImplementedError
