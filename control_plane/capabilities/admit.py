"""Admission: priority classes, tiered KV ceilings, degradation, WRED, tenant caps and slack.

CLAUDE.md Part 3 §3; defaults SI-008 to SI-014 and SI-048 to SI-054. `admit` and `check_slack` are pure apart from
their RNG draws. `AdmissionController` adds the tenant ledger, the metrics and the clock. Its steps for one request:

1. `AdmissionController.admit`, before placement, which verifies the session turn and reserves the tenant's KV tokens.
2. `AdmissionController.check_slack`, once placement has predicted the end-to-end latency.
3. `AdmissionController.dispatched`, which the queue calls when the request leaves it. Only now does its turn count.

Refusals are raised as `Rejection`, which the ingress handler counts.
"""

from __future__ import annotations

import heapq
import math
import random
from array import array
from collections.abc import Callable, Collection
from dataclasses import dataclass, field, replace

from control_plane.config import AdmitConfig, CPConfig
from control_plane.models import (
    AdmitRejectReason,
    BlockHash,
    Clock,
    ClusterSnapshot,
    KVProtectionMechanism,
    NodeRole,
    NodeTelemetry,
    PriorityClass,
    Rejection,
    RejectStage,
    RequestContext,
    ReservationResult,
    StateStore,
    TenantIdentity,
    TenantIsolationGate,
    Tier,
    TimeoutGate,
    TimeoutReason,
    WorkerState,
)
from control_plane.telemetry.collector import CHAIN_ROOT, PendingRequests, hash_blocks
from control_plane.telemetry.metrics import CPMetrics

OTHER_TENANTS = "__other__"
"""`tenant_id` label of the tenants beyond `telemetry.label_top_n`."""

_TENANT_CAP_MESSAGE = "the tenant's share of the KV cache is exhausted"


@dataclass(frozen=True, slots=True)
class TenantState:
    """What admission needs to know about the tenant at decision time."""

    kv_tokens: int  # active KV reservations; only read while the tenant cap applies
    recent_rejections: int  # consecutive, for the backoff exponent (SI-012)


@dataclass(frozen=True, slots=True)
class ClusterLoad:
    """Means and sums over the WARM nodes of each role, 0 for a role that has none (SI-001, SI-050)."""

    prefill_kv_usage: float
    prefill_sm_active: float
    decode_kv_usage: float  # U_KV of the tiered ceilings
    decode_dram_active: float
    kv_capacity_tokens: int  # of the decode pool, which the ceiling and the trajectory gate judge
    available_kv_tokens: float  # AvailableKVTokens_cluster
    tenant_kv_capacity_tokens: int  # KV_cluster,total: with DRAINING decode nodes, where tenants still hold KV

    @property
    def psi(self) -> float:
        return max(self.prefill_kv_usage, self.decode_kv_usage, self.prefill_sm_active, self.decode_dram_active)


@dataclass(frozen=True, slots=True)
class AdmitDecision:
    """An admitted request. Refusals are raised as `Rejection`."""

    ctx: RequestContext  # with the verified turn, after degradation; every later stage must use this one
    priority_class: PriorityClass
    psi: float
    dropped_chunks: tuple[tuple[int, int], ...]  # offsets in the original prompt, least relevant first
    max_tokens_clamped: bool
    kv_tokens: int  # what the request reserves: N_total + max_tokens + N_state of a decode worker
    tenant_cap_tokens: int | None  # None while the tenant cap does not apply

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


def longest_hit(n_total: int, block_size: int) -> int:
    """Return the longest possible cached prefix. vLLM always recomputes the last token, and caches whole blocks."""
    return (n_total - 1) // block_size * block_size


def reusable_blocks(block_hashes: tuple[BlockHash, ...], n_total: int, block_size: int) -> tuple[BlockHash, ...]:
    """Return the blocks to look up in the index: those before the last block boundary below N_total (SI-022).

    Looking up a later block and then cutting its hit back could end where no state is saved (SI-037).
    """
    return block_hashes[: longest_hit(n_total, block_size) // block_size]


# --------------------------------------------------------------------------- cluster state


def cluster_load(snap: ClusterSnapshot) -> ClusterLoad:
    """Aggregate the snapshot into the quantities that admission compares with its thresholds."""
    nodes = snap.nodes.values()
    warm = [node for node in nodes if node.state is WorkerState.WARM]
    prefill = [node for node in warm if node.role is NodeRole.PREFILL]
    decode = [node for node in warm if node.role is NodeRole.DECODE]

    def mean(nodes: list[NodeTelemetry], total: float) -> float:
        return total / len(nodes) if nodes else 0.0

    return ClusterLoad(
        prefill_kv_usage=mean(prefill, sum(node.kv_cache_usage for node in prefill)),
        prefill_sm_active=mean(prefill, sum(node.sm_active for node in prefill)),
        decode_kv_usage=mean(decode, sum(node.kv_cache_usage for node in decode)),
        decode_dram_active=mean(decode, sum(node.dram_active for node in decode)),
        kv_capacity_tokens=sum(node.kv_token_capacity for node in decode),
        available_kv_tokens=sum(max(0.0, 1.0 - node.kv_cache_usage) * node.kv_token_capacity for node in decode),
        tenant_kv_capacity_tokens=sum(
            node.kv_token_capacity
            for node in nodes
            if node.role is NodeRole.DECODE and node.state in (WorkerState.WARM, WorkerState.DRAINING)
        ),
    )


def cluster_pressure(snap: ClusterSnapshot) -> float:
    """Psi = max(U_KV, rho_SM(prefill), rho_HBM(decode)), using means over WARM nodes (SI-001)."""
    return cluster_load(snap).psi


def tenant_cap_tokens(load: ClusterLoad, tier: Tier, cfg: AdmitConfig) -> int | None:
    """Return a tenant's KV cap, or None while none applies: at low pressure, or without a WARM decode node."""
    if load.psi < cfg.tenant_cap_psi or load.kv_capacity_tokens == 0:
        return None
    return math.floor(cfg.tenant_kv_cap[tier] * load.tenant_kv_capacity_tokens)


# --------------------------------------------------------------------------- decisions


def admit(
    ctx: RequestContext,
    snap: ClusterSnapshot,
    tenant_state: TenantState,
    rng: random.Random,
    cfg: CPConfig,
    *,
    pending_kv_tokens: float,
) -> AdmitDecision:
    """Degrade the request, then run every pre-placement check in the order of SI-014.

    `ctx.session_turn` must be verified (SI-054). `pending_kv_tokens` are those of admitted requests that U_KV does not
    show yet. Only the ceiling counts them: Psi and the trajectory gate describe measured load (SI-050).
    Raises `Rejection` with HTTP 429 (tenant cap) or 503.
    """
    limits = cfg.admit
    load = cluster_load(snap)
    psi, rho_sm, rho_hbm = load.psi, load.prefill_sm_active, load.decode_dram_active
    pclass = classify(ctx)
    is_free = ctx.identity.tier is Tier.FREE
    is_rag = ctx.is_rag or ctx.rag_tokens > 0
    prefill_bound = rho_sm > limits.phase_bound_high and rho_hbm < limits.phase_bound_low
    decode_bound = rho_hbm > limits.phase_bound_high and rho_sm < limits.phase_bound_low

    def reject(reason: AdmitRejectReason, message: str, *, kv_blocks: int = 0) -> Rejection:
        attempt = tenant_state.recent_rejections
        return _rejection(ctx, pclass, reason, message, retry_after_s(pclass, psi, attempt, limits, rng), kv_blocks)

    # Degradation: chunk truncation, then output clamping
    requested_max_tokens = ctx.max_tokens
    ctx, dropped_chunks = truncate_chunks(ctx, pclass, psi, cfg)
    if is_free and (decode_bound or psi >= limits.free_clamp_psi):
        ctx = replace(ctx, max_tokens=min(requested_max_tokens, limits.free_clamp_max_tokens))

    # Capacity. Without a WARM decode node there is none to check, and placement reports `no_warm_workers`.
    kv_tokens = ctx.n_total + ctx.max_tokens + cfg.model.state_kv_tokens(NodeRole.DECODE)
    cap_tokens = tenant_cap_tokens(load, ctx.identity.tier, limits)
    if cap_tokens is not None and tenant_state.kv_tokens + kv_tokens > cap_tokens:
        raise reject(AdmitRejectReason.TENANT_KV_SHARE_EXCEEDED, _TENANT_CAP_MESSAGE)
    if load.kv_capacity_tokens > 0:
        u_pending, delta_u = pending_kv_tokens / load.kv_capacity_tokens, kv_tokens / load.kv_capacity_tokens
        if load.decode_kv_usage + u_pending + delta_u > limits.kv_ceiling[pclass]:
            raise reject(
                AdmitRejectReason.KV_CEILING_EXCEEDED,
                "the cluster's KV cache is too full for this request",
                kv_blocks=math.ceil(kv_tokens / cfg.model.block_size_tokens),
            )
        if ctx.session_turn == 1:
            trajectory_tokens = limits.k_avg * (limits.n_std_tokens + limits.p_rag * limits.n_rag_chunk_tokens)
            if load.available_kv_tokens < limits.theta[ctx.identity.tier] * trajectory_tokens:
                raise reject(AdmitRejectReason.SHED_TURN1_GATE, "the cluster is too full to start new sessions")

    # Phase-split shedding, then WRED. While prefill-bound, a cache-warm or decode-heavy Free turn skips both.
    exempt = (prefill_bound and is_free) and (
        ctx.n_hit / ctx.n_total > limits.warm_cache_hit_ratio or ctx.max_tokens >= ctx.n_compute
    )
    if prefill_bound and is_free and is_rag and not exempt and ctx.n_compute > limits.phase_split_compute_tokens:
        raise reject(AdmitRejectReason.SHED_PRESSURE, "the cluster is short of prefill capacity for long prompts")
    if decode_bound and is_free and requested_max_tokens > limits.high_output_tokens:
        raise reject(AdmitRejectReason.SHED_PRESSURE, "the cluster is short of decode capacity for long outputs")
    p_shed = wred_shed_probability(pclass, psi, ctx.n_compute, limits, relax_prefill=decode_bound and is_rag)
    if not exempt and rng.random() < p_shed:
        raise reject(AdmitRejectReason.SHED_PRESSURE, "the cluster is overloaded")

    return AdmitDecision(
        ctx=ctx if dropped_chunks else replace(ctx, token_ids=None),
        priority_class=pclass,
        psi=psi,
        dropped_chunks=dropped_chunks,
        max_tokens_clamped=ctx.max_tokens < requested_max_tokens,
        kv_tokens=kv_tokens,
        tenant_cap_tokens=cap_tokens,
    )


def check_slack(
    decision: AdmitDecision,
    predicted_e2e_ms: float,
    *,
    now_mono_ms: float,
    recent_rejections: int,
    rng: random.Random,
    cfg: AdmitConfig,
) -> None:
    """Raise `Rejection(shed_slo_slack)` when the remaining JCT slack is below the class's floor (SI-052)."""
    ctx, pclass = decision.ctx, decision.priority_class
    if ctx.jct_budget_ms is None:
        return
    slack_ms = ctx.jct_budget_ms - (now_mono_ms - ctx.deadline.created_mono_ms) - predicted_e2e_ms
    if slack_ms < (cfg.p0_slack_grace_ms if pclass is PriorityClass.P0 else cfg.slack_floor_ms):
        raise _rejection(
            ctx,
            pclass,
            AdmitRejectReason.SHED_SLO_SLACK,
            "the request cannot finish within cp.jct_budget_ms",
            retry_after_s(pclass, decision.psi, recent_rejections, cfg, rng),
        )


def truncate_chunks(
    ctx: RequestContext, priority_class: PriorityClass, psi: float, cfg: CPConfig
) -> tuple[RequestContext, tuple[tuple[int, int], ...]]:
    """Drop the least relevant RAG chunks until N_compute fits the prefill cap (SI-011, SI-048).

    Returns the request with its shortened prompt, and the dropped chunks.
    """
    psi_trunc = cfg.admit.truncation_psi.get(priority_class)
    if ctx.token_ids is None or psi_trunc is None or psi < psi_trunc:
        return ctx, ()
    cap = max(0.0, cfg.admit.n_max_prefill * (1.0 - (psi - psi_trunc) / cfg.admit.truncation_psi_span))
    block_size = cfg.model.block_size_tokens
    n_total, n_hit = ctx.n_total, ctx.n_hit
    dropped: list[tuple[int, int]] = []
    for start, end in reversed(ctx.rag_chunk_offsets):
        if n_total - n_hit <= cap:
            break
        shorter = n_total - (end - start)
        if shorter < 1:
            continue
        hit = min(n_hit, start // block_size * block_size, longest_hit(shorter, block_size))
        if shorter - hit < n_total - n_hit:  # false for a chunk inside the cached prefix
            n_total, n_hit = shorter, hit
            dropped.append((start, end))
    if not dropped:
        return ctx, ()
    return replace(_without_chunks(ctx, ctx.token_ids, frozenset(dropped), block_size), n_hit=n_hit), tuple(dropped)


def _without_chunks(
    ctx: RequestContext, token_ids: array[int], dropped: Collection[tuple[int, int]], block_size: int
) -> RequestContext:
    """Cut `dropped` out of the prompt, and renumber and rehash what follows the first cut."""
    kept_ids = array("I")
    moved: dict[tuple[int, int], tuple[int, int]] = {}
    removed = position = 0
    for start, end in sorted(ctx.rag_chunk_offsets):
        if (start, end) in dropped:
            kept_ids += token_ids[position:start]
            position = end
            removed += end - start
        else:
            moved[start, end] = (start - removed, end - removed)
    kept_ids += token_ids[position:]

    intact = min(dropped)[0] // block_size
    parent = ctx.block_hashes[intact - 1] if intact else CHAIN_ROOT
    return replace(
        ctx,
        n_total=len(kept_ids),
        # Otherwise a request that is RAG only by its rag_tokens could fall to another priority class.
        is_rag=ctx.is_rag or ctx.rag_tokens > 0,
        rag_tokens=max(0, ctx.rag_tokens - removed),
        rag_chunk_offsets=tuple(moved[chunk] for chunk in ctx.rag_chunk_offsets if chunk in moved),
        block_hashes=ctx.block_hashes[:intact] + hash_blocks(kept_ids[intact * block_size :], block_size, parent),
        token_ids=kept_ids,
    )


def wred_shed_probability(
    priority_class: PriorityClass, psi: float, n_compute: int, cfg: AdmitConfig, *, relax_prefill: bool = False
) -> float:
    """P_shed of Effective-Compute WRED, on the linear base curve of SI-010.

    With `relax_prefill`, a long uncached prompt no longer raises the probability, and a short one still lowers it
    (RAG requests while decode-bound, SI-049).
    """
    curve = cfg.wred[priority_class]
    if psi < curve.psi_min:
        return 0.0
    base = 1.0 if psi >= curve.psi_max else (psi - curve.psi_min) / (curve.psi_max - curve.psi_min)
    compute_factor = (max(1, n_compute) / cfg.n_ref_tokens) ** curve.gamma
    if relax_prefill:
        compute_factor = min(1.0, compute_factor)
    return min(1.0, base * compute_factor)


def retention_score(
    priority_class: PriorityClass, *, n_sunk: int, h_cache: float, n_compute: int, cfg: AdmitConfig
) -> float:
    """Return w_tier(c) + alpha * ln(1 + N_sunk) + beta * H_cache - delta * (N_compute / 1024)."""
    return (
        cfg.retention_tier_weight[priority_class]
        + cfg.retention_alpha * math.log1p(n_sunk)
        + cfg.retention_beta * h_cache
        - cfg.retention_delta * (n_compute / cfg.retention_compute_unit_tokens)
    )


def retry_after_s(priority_class: PriorityClass, psi: float, attempt: int, cfg: AdmitConfig, rng: random.Random) -> int:
    """Return the exponential, fully jittered `Retry-After` value in whole seconds (SI-012)."""
    exponent = tuple(PriorityClass).index(priority_class) + min(attempt, cfg.retry_max_attempt)
    pressure = min(1.0, max(0.0, (psi - cfg.retry_psi_floor) / cfg.retry_psi_span))
    upper_s = min(cfg.retry_max_s, cfg.retry_base_s * 2**exponent * (1.0 + cfg.retry_pressure_gain * pressure))
    return max(1, math.ceil((1.0 - rng.random()) * upper_s))  # random() is in [0, 1)


def _rejection(
    ctx: RequestContext,
    priority_class: PriorityClass,
    reason: AdmitRejectReason,
    message: str,
    retry_after_s: int,
    kv_blocks: int = 0,
) -> Rejection:
    return Rejection(
        stage=RejectStage.ADMIT,
        reason=reason,
        http_status=429 if reason is AdmitRejectReason.TENANT_KV_SHARE_EXCEEDED else 503,
        priority_class=priority_class,
        retry_after_s=retry_after_s,
        tier=ctx.identity.tier,
        workload_type=ctx.workload_type,
        message=message,
        kv_blocks=kv_blocks,
    )


# --------------------------------------------------------------------------- state and side effects


@dataclass(slots=True)
class _TenantShare:
    """What this replica knows about a tenant that holds reservations."""

    tier: Tier
    tokens: int = 0  # the tenant's total in the whole cluster
    lease_end_ms: float = 0.0  # the latest one
    requests: dict[str, int] = field(default_factory=dict)  # tokens per request reserved here


class TenantKVLedger:
    """Per-tenant KV reservations, and the tenants' exported KV shares. Every exit path of a request releases."""

    def __init__(self, store: StateStore, *, clock: Clock, metrics: CPMetrics, label_top_n: int) -> None:
        self._store = store
        self._clock = clock
        self._share_ratio = metrics.tenant_kv_share_ratio
        self._label_top_n = label_top_n
        self._tenants: dict[str, _TenantShare] = {}
        self._exported: set[tuple[str, str]] = set()
        self._cluster_kv_tokens = 0

    async def reserved_tokens(self, tenant_id: str) -> int:
        """Return the tenant's active total."""
        return await self._store.reserved_tokens(tenant_id, self._clock.monotonic_ms())

    async def reserve(
        self,
        identity: TenantIdentity,
        request_id: str,
        tokens: int,
        *,
        lease_ms: float,
        cap_tokens: int | None,
        cluster_kv_tokens: int,
    ) -> ReservationResult:
        """Reserve atomically, unless the tenant's total would exceed `cap_tokens`. Idempotent per request."""
        now_ms = self._clock.monotonic_ms()
        result = await self._store.reserve(identity.tenant_id, request_id, tokens, lease_ms, cap_tokens, now_ms)
        if result.accepted:
            if cluster_kv_tokens > 0:  # 0 without a decode node; the last known size then stays in use
                self._cluster_kv_tokens = cluster_kv_tokens
            share = self._tenants.setdefault(identity.tenant_id, _TenantShare(identity.tier))
            share.tokens = result.tenant_total_tokens
            share.lease_end_ms = max(share.lease_end_ms, now_ms + lease_ms)
            share.requests.setdefault(request_id, tokens)
            self._export_shares()
        return result

    async def release(self, tenant_id: str, request_id: str) -> int:
        """Return the released token count; 0 when already released."""
        share = self._tenants.get(tenant_id)
        if share is not None:
            share.tokens -= share.requests.pop(request_id, 0)  # stands if the store call is cancelled
        try:
            result = await self._store.release(tenant_id, request_id, self._clock.monotonic_ms())
            if share is not None:
                share.tokens = result.tenant_total_tokens  # without effect if the tenant was dropped meanwhile
            return result.freed_tokens
        finally:
            self._export_shares()

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float) -> bool:
        """Extend the lease of a long-running request. Returns False when it has no reservation any more."""
        now_ms = self._clock.monotonic_ms()
        renewed = await self._store.renew(tenant_id, request_id, lease_ms, now_ms)
        share = self._tenants.get(tenant_id)
        if renewed and share is not None:
            share.lease_end_ms = max(share.lease_end_ms, now_ms + lease_ms)
        return renewed

    def _export_shares(self) -> None:
        """Export the largest tenants by name and the rest as one sum per tier."""
        now_ms = self._clock.monotonic_ms()
        self._tenants = {
            t: share for t, share in self._tenants.items() if share.tokens > 0 and share.lease_end_ms > now_ms
        }
        if self._cluster_kv_tokens == 0:
            return
        named = frozenset(heapq.nlargest(self._label_top_n, self._tenants, key=lambda t: self._tenants[t].tokens))
        tokens: dict[tuple[str, str], int] = {}
        for tenant_id, share in self._tenants.items():
            series = (tenant_id if tenant_id in named else OTHER_TENANTS, str(share.tier))
            tokens[series] = tokens.get(series, 0) + share.tokens
        for gone in self._exported - tokens.keys():
            self._share_ratio.remove(*gone)
        for series, total in tokens.items():
            self._share_ratio.labels(*series).set(total / self._cluster_kv_tokens)
        self._exported = set(tokens)


class RejectionHistory:
    """Consecutive rejections per tenant, the `attempt` of SI-012. Only a hint, so it stays in process (SI-053)."""

    def __init__(self, cfg: AdmitConfig) -> None:
        self._cfg = cfg
        self._streaks: dict[str, tuple[int, float]] = {}  # count and time of the last one, oldest first

    def count(self, tenant_id: str, now_ms: float) -> int:
        count, last_ms = self._streaks.get(tenant_id, (0, now_ms))
        return count if now_ms - last_ms < self._cfg.rejection_window_ms else 0

    def add(self, tenant_id: str, now_ms: float) -> None:
        count = self.count(tenant_id, now_ms) + 1
        self._streaks.pop(tenant_id, None)
        self._streaks[tenant_id] = (count, now_ms)
        if len(self._streaks) > self._cfg.rejection_tenants_max:
            del self._streaks[next(iter(self._streaks))]

    def reset(self, tenant_id: str) -> None:
        self._streaks.pop(tenant_id, None)


class AdmissionController:
    """Runs the pure checks against live state, reserves KV tokens, and counts what the checks prevented."""

    def __init__(
        self,
        cfg: CPConfig,
        *,
        store: StateStore,
        ledger: TenantKVLedger,
        pending: PendingRequests,
        snapshot: Callable[[], ClusterSnapshot],
        clock: Clock,
        rng: random.Random,
        metrics: CPMetrics,
    ) -> None:
        self._cfg = cfg
        self._store = store
        self._ledger = ledger
        self._pending = pending
        self._snapshot = snapshot
        self._clock = clock
        self._rng = rng
        self._metrics = metrics
        self.rejections = RejectionHistory(cfg.admit)

    async def admit(self, ctx: RequestContext) -> AdmitDecision:
        """Admit the request, count it as pending and reserve its KV tokens. When this raises, nothing of that remains.

        Once it has returned, every end of the request must be reported to `Dispatcher.finished`.
        """
        tenant_id = ctx.identity.tenant_id
        if ctx.session_turn >= 2 and not await self._is_active_session(ctx):
            ctx = replace(ctx, session_turn=1)
        capped = tenant_cap_tokens(cluster_load(self._snapshot()), ctx.identity.tier, self._cfg.admit) is not None
        kv_tokens = await self._ledger.reserved_tokens(tenant_id) if capped else 0
        snap = self._snapshot()  # not before the last await above, or it could be older than the pending list (SI-050)
        recent = self.rejections.count(tenant_id, self._clock.monotonic_ms())
        try:
            decision = admit(
                ctx,
                snap,
                TenantState(kv_tokens, recent),
                self._rng,
                self._cfg,
                pending_kv_tokens=self._pending.kv_tokens(snap),
            )
            lease_margin_ms = self._cfg.redis.lease_margin_ms
            # Before any await, so that a burst sees itself.
            self._pending.add(
                ctx.request_id, decision.kv_tokens, expires_mono_ms=ctx.deadline.deadline_mono_ms + lease_margin_ms
            )
            reserved = await self._ledger.reserve(
                ctx.identity,
                ctx.request_id,
                decision.kv_tokens,
                lease_ms=ctx.deadline.remaining_ms() + lease_margin_ms,
                cap_tokens=decision.tenant_cap_tokens,
                cluster_kv_tokens=cluster_load(snap).tenant_kv_capacity_tokens,
            )
            if not reserved.accepted:  # another request of the tenant was faster
                raise _rejection(
                    ctx,
                    decision.priority_class,
                    AdmitRejectReason.TENANT_KV_SHARE_EXCEEDED,
                    _TENANT_CAP_MESSAGE,
                    retry_after_s(decision.priority_class, decision.psi, recent, self._cfg.admit, self._rng),
                )
        except BaseException as failure:  # also when the reservation is cancelled
            self._pending.discard(ctx.request_id)
            if isinstance(failure, Rejection):
                self._count(failure, tenant_id)
            raise
        return decision

    def _count(self, rejection: Rejection, tenant_id: str) -> None:
        """Extend the tenant's streak, and count what the rejection protected."""
        self.rejections.add(tenant_id, self._clock.monotonic_ms())
        if rejection.reason is AdmitRejectReason.TENANT_KV_SHARE_EXCEEDED:
            self._metrics.tenant_isolated.labels(gate=TenantIsolationGate.ADMIT_KV_SHARE_CAP, tier=rejection.tier).inc()
        elif rejection.reason is AdmitRejectReason.KV_CEILING_EXCEEDED:
            self._metrics.kv_blocks_protected.labels(
                mechanism=KVProtectionMechanism.TIERED_CEILING_BLOCK, tier=rejection.tier
            ).inc(rejection.kv_blocks)

    async def _is_active_session(self, ctx: RequestContext) -> bool:
        """Return whether an earlier turn of the session was admitted, whatever turn the client claims (SI-054)."""
        if not ctx.session_id:
            return False
        return await self._store.session_known(ctx.identity.tenant_id, ctx.session_id, self._clock.monotonic_ms())

    async def check_slack(self, decision: AdmitDecision, predicted_e2e_ms: float) -> None:
        """Shed the request if its remaining JCT slack is below the class's floor (SI-052).

        When this raises, the caller calls `release_and_refund` and `Dispatcher.finished`.
        """
        ctx = decision.ctx
        tenant_id, now_ms = ctx.identity.tenant_id, self._clock.monotonic_ms()
        try:
            check_slack(
                decision,
                predicted_e2e_ms,
                now_mono_ms=now_ms,
                recent_rejections=self.rejections.count(tenant_id, now_ms),
                rng=self._rng,
                cfg=self._cfg.admit,
            )
        except Rejection:
            self.rejections.add(tenant_id, now_ms)
            tier = ctx.identity.tier
            self._metrics.timeout_work_prevented.labels(
                gate=TimeoutGate.ADMIT, reason=TimeoutReason.INSUFFICIENT_E2E_SLACK, tier=tier
            ).inc()
            self._metrics.saved_prefill_tokens.labels(gate=TimeoutGate.ADMIT, tier=tier).inc(ctx.n_compute)
            raise

    async def dispatched(self, ctx: RequestContext) -> None:
        """End the tenant's rejection streak (SI-053) and make the session active (SI-054).

        The queue calls this at dispatch. Until then it can still shed the request, and a shed request must do neither.
        """
        tenant_id = ctx.identity.tenant_id
        self.rejections.reset(tenant_id)
        if ctx.session_id:
            ttl_sec = self._cfg.admit.session_ttl_sec
            await self._store.record_session(tenant_id, ctx.session_id, ttl_sec, self._clock.monotonic_ms())
