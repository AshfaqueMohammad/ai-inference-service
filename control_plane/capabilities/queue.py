"""Queue: interactive priority, per-tenant DRR, retention eviction and the queue-exit deadline gate.

CLAUDE.md Part 3 §4 `queue.py`; lane and aging rules follow SI-023. An item's placement is as old as its wait, so it is
placed again at dispatch, where `Placer.count_steering` is called once for it (SI-006, SI-057).
"""

from __future__ import annotations

from dataclasses import dataclass

from control_plane.capabilities.admit import AdmitDecision
from control_plane.capabilities.place import Placement
from control_plane.config import QueueConfig
from control_plane.models import Clock, DisconnectProbe, RequestContext, TimeoutReason
from control_plane.telemetry.metrics import CPMetrics


@dataclass(frozen=True, slots=True)
class QueueItem:
    ctx: RequestContext
    decision: AdmitDecision
    placement: Placement
    retention_score: float
    enqueued_mono_ms: float


@dataclass(frozen=True, slots=True)
class GateResult:
    """Outcome of a deadline gate; `reason` is set exactly when `passed` is False."""

    passed: bool
    reason: TimeoutReason | None = None


class FairQueue:
    """Lanes interactive > rag_heavy > batch, with Deficit Round-Robin across tenants inside each lane."""

    def __init__(self, cfg: QueueConfig, *, clock: Clock, metrics: CPMetrics) -> None:
        self._cfg = cfg
        self._clock = clock
        self._metrics = metrics

    def __len__(self) -> int:
        raise NotImplementedError

    def push(self, item: QueueItem) -> QueueItem | None:
        """Enqueue and return the item evicted to make room, if any.

        Raises `Rejection(queue_full_low_retention)` when the new item scores below every queued one.
        """
        raise NotImplementedError

    def pop_ready(self) -> QueueItem | None:
        """Return the next item to dispatch, or None when the queue is empty."""
        raise NotImplementedError

    def evict_lowest_retention(self) -> QueueItem | None:
        """Remove and return the item with the lowest RetentionScore. The caller releases its KV reservation."""
        raise NotImplementedError


async def exit_gate(item: QueueItem, http_req: DisconnectProbe, clock: Clock) -> GateResult:
    """Pass only if the client is connected and the deadline covers predicted prefill plus decode time."""
    raise NotImplementedError
