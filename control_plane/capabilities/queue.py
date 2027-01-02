"""Queue: interactive priority, per-tenant DRR, retention eviction and the queue-exit deadline gate.

CLAUDE.md Part 3 §4 `queue.py`; defaults SI-006, SI-021, SI-023, SI-024, SI-060 and SI-061. Requests wait here and not
inside vLLM, whose own queue is first come, first served and knows no priorities, tenants or deadlines.

- `FairQueue` holds the waiting requests and decides their order. It knows nothing about the cluster.
- `exit_gate` is the last check of a request whose turn has come.
- `Dispatcher` decides when a request may leave. Each request's handler awaits `Dispatcher.wait_turn`, and hop and the
  ingress report the progress of the requests that run. Every decision is synchronous, so nothing changes between
  checking the capacity and taking it.

A waiting request's placement is only a forecast. The binding one is made when its turn comes.
"""

from __future__ import annotations

import asyncio
import logging
import math
import random
from bisect import insort
from collections import deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TypeAlias

from control_plane.capabilities.admit import (
    AdmissionController,
    AdmitDecision,
    TenantKVLedger,
    cluster_load,
    cluster_pressure,
    retention_score,
    retry_after_s,
)
from control_plane.capabilities.guard import ChargeReceipt, TokenBucket, release_and_refund
from control_plane.capabilities.place import Placement, Placer
from control_plane.config import CPConfig, QueueConfig
from control_plane.models import (
    ClientDisconnected,
    Clock,
    ClusterSnapshot,
    DisconnectProbe,
    FastTrackMechanism,
    GhostType,
    NodeRole,
    PlaceRejectReason,
    QueueRejectReason,
    Rejection,
    RejectStage,
    RequestContext,
    TenantIsolationGate,
    TimeoutGate,
    TimeoutReason,
    TrafficClass,
    WorkerState,
)
from control_plane.telemetry.collector import PairLoad, PendingRequests
from control_plane.telemetry.metrics import CPMetrics

logger = logging.getLogger(__name__)

LANES = (TrafficClass.INTERACTIVE, TrafficClass.RAG_HEAVY, TrafficClass.BATCH)
"""Highest priority first. Aging lifts a request by one lane, but never into the first, so only batch moves (SI-023)."""

_CLIENT_MESSAGES = {
    QueueRejectReason.QUEUE_FULL_LOW_RETENTION: "the queue is full",
    QueueRejectReason.EVICTED_BY_HIGHER_RETENTION: "the request had to make room for others in the queue",
    QueueRejectReason.QUEUE_TTFT_DEADLINE_EXPIRED: "the request cannot finish within its deadline",
}


@dataclass(frozen=True, slots=True, eq=False)
class QueueItem:
    decision: AdmitDecision
    placement: Placement
    retention_score: float
    enqueued_mono_ms: float

    @property
    def ctx(self) -> RequestContext:
        return self.decision.ctx


@dataclass(frozen=True, slots=True)
class GateResult:
    """Outcome of a deadline gate; `reason` is set exactly when `passed` is False."""

    passed: bool
    reason: TimeoutReason | None = None


Judge: TypeAlias = Callable[[QueueItem, int], Placement | None]
"""Returns the pair that can run an item of the given lane now, or None."""


@dataclass(slots=True)
class _Backlog:
    """One tenant's items in one lane, in the order they will run."""

    items: list[QueueItem] = field(default_factory=list)
    deficit: int = 0
    visited: bool = False  # its turn in the rotation has begun, so it has got its quantum

    @property
    def n_compute(self) -> int:
        return sum(item.ctx.n_compute for item in self.items)


# --------------------------------------------------------------------------- order


class FairQueue:
    """Lanes interactive > rag_heavy > batch, with Deficit Round-Robin across tenants inside each lane."""

    def __init__(self, cfg: QueueConfig, *, clock: Clock, metrics: CPMetrics) -> None:
        self._cfg = cfg
        self._clock = clock
        self._metrics = metrics
        self._items: dict[str, QueueItem] = {}  # by request id, in the order of arrival
        self._lanes: tuple[dict[str, _Backlog], ...] = tuple({} for _ in LANES)  # by tenant, next in rotation first
        for traffic_class in LANES:  # without a series for each, `DisaggregatedHopBottleneck` could not fire
            metrics.queue_depth.labels(traffic_class=traffic_class).set(0)

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[QueueItem]:
        return iter(tuple(self._items.values()))

    def push(self, item: QueueItem) -> QueueItem | None:
        """Enqueue the item. Return the one that lost its place for it, which is the new one if it scores too low."""
        lost = None
        if len(self._items) >= self._cfg.max_depth:
            lost = self._lowest_retention()
            if item.retention_score <= lost.retention_score:
                return item
            self.remove(lost.ctx.request_id)
        self._items[item.ctx.request_id] = item
        self._metrics.queue_depth.labels(traffic_class=item.ctx.traffic_class).inc()
        self._insert(LANES.index(item.ctx.traffic_class), item)
        return lost

    def pop_ready(self, judge: Judge) -> QueueItem | None:
        """Remove and return the next item that can run, with its new placement. None when there is none.

        A tenant whose first item cannot run is passed over: it keeps its deficit and its place in the rotation.
        """
        self._promote()
        for lane in range(len(LANES)):
            item = self._serve(lane, judge)
            if item is not None:
                return item
        return None

    def remove(self, request_id: str) -> None:
        """Take an item out, if it is still waiting."""
        item = self._items.pop(request_id, None)
        if item is None:
            return
        self._metrics.queue_depth.labels(traffic_class=item.ctx.traffic_class).dec()
        tenant_id = item.ctx.identity.tenant_id
        for lane in self._lanes:
            if tenant_id in lane and item in lane[tenant_id].items:
                lane[tenant_id].items.remove(item)
                self._forget_if_empty(lane, tenant_id)

    def evict_lowest_retention(self) -> QueueItem | None:
        """Remove and return the item with the lowest RetentionScore, of equals the one that came last.

        None when no item scores higher, because there is nothing to make room for (SI-061).
        """
        if not self._items:
            return None
        lowest = self._lowest_retention()
        if lowest.retention_score == max(item.retention_score for item in self._items.values()):
            return None
        self.remove(lowest.ctx.request_id)
        return lowest

    def tokens_ahead(self, ctx: RequestContext) -> int:
        """Estimate the uncached tokens that run before a new request (SI-057).

        The lanes above count in full. In its own lane, the request needs a number of DRR rounds that depends only on
        its tenant's backlog, and every other tenant gets at most a quantum per round.
        """
        self._promote()
        lane = LANES.index(ctx.traffic_class)
        backlogs = {tenant_id: backlog.n_compute for tenant_id, backlog in self._lanes[lane].items()}
        own = backlogs.pop(ctx.identity.tenant_id, 0)
        quantum = self._cfg.quantum_tokens
        rounds = math.ceil((own + ctx.n_compute) / quantum)
        above = sum(backlog.n_compute for tenants in self._lanes[:lane] for backlog in tenants.values())
        return above + own + sum(min(tokens, rounds * quantum) for tokens in backlogs.values())

    def overtakes(self, item: QueueItem) -> bool:
        """Return whether an interactive item goes before an older one of another class (SI-024)."""
        return item.ctx.traffic_class is TrafficClass.INTERACTIVE and any(
            backlog.items[0].enqueued_mono_ms < item.enqueued_mono_ms
            for lane in self._lanes[1:]
            for backlog in lane.values()
        )

    def _serve(self, lane: int, judge: Judge) -> QueueItem | None:
        """Run the lane's rotation until a tenant's deficit covers its first item. Judges each tenant at most once."""
        tenants = self._lanes[lane]
        placements: dict[str, Placement] = {}
        rotation = deque(tenants)
        yielded: str | None = None  # rotated last, and not counted yet
        while rotation:
            tenant_id = rotation.popleft()
            backlog = tenants[tenant_id]
            head = backlog.items[0]
            if tenant_id not in placements:
                placement = judge(head, lane)
                if placement is None:
                    continue
                placements[tenant_id] = placement
            if yielded is not None and yielded != tenant_id:  # a tenant that is alone yields to nobody
                tier = tenants[yielded].items[0].ctx.identity.tier
                self._metrics.tenant_isolated.labels(gate=TenantIsolationGate.QUEUE_DRR_YIELD, tier=tier).inc()
            if not backlog.visited:
                backlog.deficit += self._cfg.quantum_tokens
                backlog.visited = True
            if backlog.deficit >= head.ctx.n_compute:
                backlog.deficit -= head.ctx.n_compute
                self.remove(head.ctx.request_id)
                return replace(head, placement=placements[tenant_id])
            backlog.visited = False
            tenants[tenant_id] = tenants.pop(tenant_id)  # to the back
            rotation.append(tenant_id)
            yielded = tenant_id
        return None

    def _promote(self) -> None:
        """Move batch items that have waited for `aging_promotion_ms` up one lane, among their tenant's other items."""
        aged_since_ms = self._clock.monotonic_ms() - self._cfg.aging_promotion_ms
        batch = self._lanes[2]
        for tenant_id, backlog in tuple(batch.items()):
            while backlog.items and backlog.items[0].enqueued_mono_ms <= aged_since_ms:
                self._insert(1, backlog.items.pop(0))
            self._forget_if_empty(batch, tenant_id)

    def _insert(self, lane: int, item: QueueItem) -> None:
        backlog = self._lanes[lane].setdefault(item.ctx.identity.tenant_id, _Backlog())
        insort(backlog.items, item, key=lambda queued: (queued.enqueued_mono_ms, queued.ctx.n_compute))

    def _forget_if_empty(self, lane: dict[str, _Backlog], tenant_id: str) -> None:
        """A tenant that has nothing waiting loses its deficit, or it could save it up for a burst."""
        if not lane[tenant_id].items:
            del lane[tenant_id]

    def _lowest_retention(self) -> QueueItem:
        return min(reversed(self._items.values()), key=lambda item: item.retention_score)


# --------------------------------------------------------------------------- deadline gate


async def exit_gate(item: QueueItem, http_req: DisconnectProbe) -> GateResult:
    """Pass only if the client is connected and the deadline covers predicted prefill plus decode time."""
    if await http_req.is_disconnected():
        return GateResult(passed=False, reason=TimeoutReason.CLIENT_DISCONNECTED)
    remaining_ms = item.ctx.deadline.remaining_ms()
    if remaining_ms <= 0:
        return GateResult(passed=False, reason=TimeoutReason.DEADLINE_EXPIRED)
    if remaining_ms < item.placement.predicted_e2e_ms:
        return GateResult(passed=False, reason=TimeoutReason.INSUFFICIENT_E2E_SLACK)
    return GateResult(passed=True)


# --------------------------------------------------------------------------- dispatch


@dataclass(frozen=True, slots=True)
class _Turn:
    """What ends a wait, unless the request is rejected: its turn, or a deadline that the exit gate will find passed."""

    item: QueueItem
    overtook: bool = False  # an older request of another class


class Dispatcher:
    """Decides which waiting request runs next, and where (SI-060)."""

    def __init__(
        self,
        cfg: CPConfig,
        *,
        admission: AdmissionController,
        placer: Placer,
        pending: PendingRequests,
        ledger: TenantKVLedger,
        bucket: TokenBucket,
        snapshot: Callable[[], ClusterSnapshot],
        yielding_decode: Callable[[], frozenset[str]],
        clock: Clock,
        rng: random.Random,
        metrics: CPMetrics,
    ) -> None:
        self._cfg = cfg
        self._admission = admission
        self._placer = placer
        self._pending = pending
        self._ledger = ledger
        self._bucket = bucket
        self._snapshot = snapshot
        self._yielding_decode = yielding_decode
        self._clock = clock
        self._rng = rng
        self._metrics = metrics
        self._queue = FairQueue(cfg.queue, clock=clock, metrics=metrics)
        self._waits: dict[str, asyncio.Future[_Turn | QueueRejectReason]] = {}
        # Items without capacity in the snapshot taken at `_judged_mono_ms`, with their lane.
        self._no_capacity: dict[str, int] = {}
        # Items that prefer a busy prefill worker, with the free workers that they turned down for it.
        self._declined: dict[str, frozenset[str]] = {}
        self._judged_mono_ms: float | None = None

    def tokens_ahead(self, ctx: RequestContext) -> int:
        """Estimate the uncached tokens that run before a new request. For its first placement."""
        return self._queue.tokens_ahead(ctx)

    @property
    def waiting_tokens(self) -> int:
        """Uncached tokens of all waiting requests. The scaling advisor adds them to Q_tokens(P) (SI-016)."""
        return sum(item.ctx.n_compute for item in self._queue)

    async def wait_turn(
        self, decision: AdmitDecision, placement: Placement, receipt: ChargeReceipt, http_req: DisconnectProbe
    ) -> Placement:
        """Wait until the request may run, and return the pair that it was dispatched to.

        Raises `Rejection` (HTTP 503) or `ClientDisconnected`. Whenever this raises, also when it is cancelled, the
        request holds no place, no capacity and no KV reservation any more. Only a rejection refunds its charge.
        """
        ctx = decision.ctx
        tier = ctx.identity.tier
        if ctx.request_id in self._waits:
            raise ValueError("another request with this id is waiting")
        item = QueueItem(decision, placement, self._retention_score(decision), self._clock.monotonic_ms())
        try:
            turn = await self._turn(item, http_req)
            await self._admission.dispatched(ctx)
        except Rejection as rejection:
            self._withdraw(ctx.request_id)
            freed = await release_and_refund(ctx, receipt, ledger=self._ledger, bucket=self._bucket, clock=self._clock)
            if freed and rejection.reason is not QueueRejectReason.QUEUE_FULL_LOW_RETENTION:
                self._metrics.ghost_entries_prevented.labels(
                    ghost_type=GhostType.LEAKED_TENANT_QUOTA, reason=rejection.reason
                ).inc()
            raise
        except BaseException:  # the client is gone, or the handler was cancelled
            self._withdraw(ctx.request_id)
            await self._ledger.release(ctx.identity.tenant_id, ctx.request_id)
            raise
        del self._waits[ctx.request_id]
        self._placer.count_steering(turn.item.placement, tier)
        self._metrics.queue_wait_ms.labels(traffic_class=ctx.traffic_class, tier=tier).observe(
            self._clock.monotonic_ms() - item.enqueued_mono_ms
        )
        if turn.overtook:
            self._metrics.interactive_fasttrack.labels(mechanism=FastTrackMechanism.QUEUE_HEAD_OF_LINE_BYPASS).inc()
        return turn.item.placement

    def migrated(self, ctx: RequestContext, placement: Placement) -> None:
        """Hop reports that it sends the request to another prefill worker than `wait_turn` returned (SI-027)."""
        self._pending.dispatch(ctx.request_id, self._load(ctx, placement))
        self.pump()

    def colocated(self, ctx: RequestContext, placement: Placement) -> None:
        """Hop reports that the prefill worker also decodes the request, so nothing of it counts on D* (SI-026)."""
        load = self._load(ctx, placement)
        self._pending.dispatch(
            ctx.request_id, replace(load, decode=placement.prefill, prefill_kv_tokens=0, prefill_blocks=0)
        )
        self.pump()

    def prefilled(self, request_id: str) -> None:
        """Hop reports that the prefill is done, which opens the worker's window for the next request."""
        self._pending.prefilled(request_id)
        self.pump()

    def decoding(self, request_id: str) -> None:
        """Hop reports that the KV transfer has begun, or that a colocated request has its first token."""
        self._pending.decoding(request_id)
        self.pump()

    def finished(self, request_id: str) -> None:
        """Report the end of an admitted request, whatever ended it. Calling it again changes nothing."""
        self._pending.discard(request_id)
        self.pump()

    async def run(self) -> None:
        """Until cancelled, end what has passed its deadline and try the others against the latest snapshot."""
        while True:
            await self._clock.sleep_ms(self._cfg.telemetry.poll_interval_ms)
            for item in self._queue:
                if item.ctx.deadline.remaining_ms() <= 0:
                    self._queue.remove(item.ctx.request_id)
                    self._end_wait(item, _Turn(item))  # the gate finds out whether the client is still there
            if expired := self._pending.expire(self._clock.monotonic_ms()):
                logger.warning("the end of %d requests was not reported; their capacity is free again", expired)
            self.pump()

    def pump(self) -> None:
        """Hand out turns until no waiting request can run."""
        if not len(self._queue):
            return
        snap = self._snapshot()
        if snap.taken_mono_ms != self._judged_mono_ms:
            self._judged_mono_ms = snap.taken_mono_ms
            self._no_capacity.clear()
            self._declined.clear()
        self._relieve_memory(snap)
        yielding = self._yielding_decode()
        while free := self._free_workers(snap):
            item = self._queue.pop_ready(partial(self._judge, snap=snap, free=free, yielding_decode=yielding))
            if item is None:
                return
            self._pending.dispatch(item.ctx.request_id, self._load(item.ctx, item.placement))
            self._resolve(item, _Turn(item, overtook=self._queue.overtakes(item)))

    # ----------------------------------------------------------------------- capacity

    def _free_workers(self, snap: ClusterSnapshot) -> frozenset[str]:
        """Return the prefill workers that may get another request. Without any, there is nobody to judge."""
        return frozenset(
            node.node_id
            for node in snap.nodes.values()
            if node.role is NodeRole.PREFILL
            and node.state is WorkerState.WARM
            and self._pending.queued_tokens(node.node_id) < self._cfg.queue.prefill_window_tokens
        )

    def _judge(
        self,
        item: QueueItem,
        lane: int,
        *,
        snap: ClusterSnapshot,
        free: frozenset[str],
        yielding_decode: frozenset[str],
    ) -> Placement | None:
        """Place the item, and return the pair if it can start there now.

        An item without capacity is not judged again before the next snapshot. Until then it holds back the lanes
        below, or small requests would keep taking the memory it waits for. This includes P0, whose OOM limit is
        higher: what P0 takes has to drain again before the item fits.

        An item that prefers a busy prefill worker holds nobody back. It is judged again when a worker is free that it
        has not declined yet, or with the next snapshot.
        """
        request_id = item.ctx.request_id
        if request_id in self._no_capacity:
            self._no_capacity[request_id] = lane  # it may have aged into another one
            return None
        if any(lane > above for above in self._no_capacity.values()):
            return None
        declined = self._declined.get(request_id, frozenset())
        if free <= declined:
            return None
        placement = self._placer.try_place(item.decision, snap, yielding_decode=yielding_decode)
        if isinstance(placement, PlaceRejectReason) or not self._has_free_slot(snap, placement.decode):
            self._no_capacity[request_id] = lane
            return None
        if placement.prefill not in free:
            self._declined[request_id] = declined | free
            return None
        return placement

    def _has_free_slot(self, snap: ClusterSnapshot, decode: str) -> bool:
        running = snap.nodes[decode].running_seqs + self._pending.sequences(decode)
        return running < self._cfg.model.max_num_seqs

    def _relieve_memory(self, snap: ClusterSnapshot) -> None:
        """Evict while the admitted requests need more KV than any class may use (SI-061)."""
        load = cluster_load(snap)
        if load.kv_capacity_tokens == 0:
            return
        limit = self._cfg.place.oom_limit_p0
        while load.decode_kv_usage + self._pending.kv_tokens(snap) / load.kv_capacity_tokens > limit:
            item = self._queue.evict_lowest_retention()
            if item is None:
                return
            self._end_wait(item, QueueRejectReason.EVICTED_BY_HIGHER_RETENTION)

    def _load(self, ctx: RequestContext, placement: Placement) -> PairLoad:
        model, n_total = self._cfg.model, ctx.n_total
        return PairLoad(
            prefill=placement.prefill,
            decode=placement.decode,
            n_compute=placement.n_compute,
            prefill_kv_tokens=n_total + model.state_kv_tokens(NodeRole.PREFILL),
            prefill_blocks=placement.prefill_blocks,
            decode_kv_tokens=n_total + placement.n_out_est + model.state_kv_tokens(NodeRole.DECODE),
            decode_blocks=placement.decode_blocks,
        )

    # ----------------------------------------------------------------------- one request's wait

    async def _turn(self, item: QueueItem, http_req: DisconnectProbe) -> _Turn:
        """Enqueue the item, wait for its turn and run the exit gate."""
        ctx = item.ctx
        wait: asyncio.Future[_Turn | QueueRejectReason] = asyncio.get_running_loop().create_future()
        self._waits[ctx.request_id] = wait
        lost = self._queue.push(item)
        if lost is item:
            self._end_wait(item, QueueRejectReason.QUEUE_FULL_LOW_RETENTION)
        elif lost is not None:
            self._end_wait(lost, QueueRejectReason.EVICTED_BY_HIGHER_RETENTION)
        self.pump()
        turn = await wait
        if isinstance(turn, QueueRejectReason):
            raise self._rejection(item.decision, turn)

        gate = await exit_gate(turn.item, http_req)
        if gate.reason is None:
            return turn
        tier = ctx.identity.tier
        self._metrics.timeout_work_prevented.labels(gate=TimeoutGate.QUEUE_EXIT, reason=gate.reason, tier=tier).inc()
        self._metrics.saved_prefill_tokens.labels(gate=TimeoutGate.QUEUE_EXIT, tier=tier).inc(ctx.n_compute)
        if gate.reason is TimeoutReason.CLIENT_DISCONNECTED:
            raise ClientDisconnected
        raise self._rejection(item.decision, QueueRejectReason.QUEUE_TTFT_DEADLINE_EXPIRED)

    def _end_wait(self, item: QueueItem, outcome: _Turn | QueueRejectReason) -> None:
        """End the wait of an item that left the queue without getting a turn. Its handler releases the rest."""
        self._pending.discard(item.ctx.request_id)
        self._resolve(item, outcome)

    def _resolve(self, item: QueueItem, outcome: _Turn | QueueRejectReason) -> None:
        wait = self._waits[item.ctx.request_id]
        if not wait.done():  # cancelled a moment ago, and its handler has not run yet
            wait.set_result(outcome)

    def _withdraw(self, request_id: str) -> None:
        """Take back everything a request holds here, and give its capacity to the next one at once."""
        del self._waits[request_id]
        self._queue.remove(request_id)
        self._no_capacity.pop(request_id, None)
        self.finished(request_id)

    def _retention_score(self, decision: AdmitDecision) -> float:
        """N_sunk is the cached work of the session's earlier turns. A first turn has none (SI-061)."""
        ctx = decision.ctx
        return retention_score(
            decision.priority_class,
            n_sunk=ctx.n_hit if ctx.session_turn >= 2 else 0,
            h_cache=ctx.n_hit / ctx.n_total,
            n_compute=ctx.n_compute,
            cfg=self._cfg.admit,
        )

    def _rejection(self, decision: AdmitDecision, reason: QueueRejectReason) -> Rejection:
        """Build the HTTP 503, and add it to the tenant's streak."""
        ctx, pclass, now_ms = decision.ctx, decision.priority_class, self._clock.monotonic_ms()
        tenant_id, psi = ctx.identity.tenant_id, cluster_pressure(self._snapshot())
        attempt = self._admission.rejections.count(tenant_id, now_ms)
        self._admission.rejections.add(tenant_id, now_ms)
        return Rejection(
            stage=RejectStage.QUEUE,
            reason=reason,
            http_status=503,
            priority_class=pclass,
            retry_after_s=retry_after_s(pclass, psi, attempt, self._cfg.admit, self._rng),
            tier=ctx.identity.tier,
            workload_type=ctx.workload_type,
            message=_CLIENT_MESSAGES[reason],
        )
