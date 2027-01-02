"""Hop: P->D execution, delta-copy accounting, deadline gates and atomic KV cleanup.

CLAUDE.md Part 3 §4 `hop.py`. vLLM's MooncakeConnector moves the bytes; a `HopPlan` is the control
plane's prediction of what will and will not be copied.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Collection, Mapping
from dataclasses import dataclass

import httpx

from control_plane.capabilities.place import Placement
from control_plane.capabilities.queue import Dispatcher
from control_plane.config import CPConfig, HopConfig
from control_plane.models import (
    BlockHash,
    ChatCompletionRequest,
    Clock,
    ClusterSnapshot,
    DisconnectProbe,
    EvictionLayer,
    EvictionReason,
    GhostType,
    HopType,
    MooncakeBackend,
    RequestContext,
    SkippedCopyReason,
    Tier,
)
from control_plane.telemetry.collector import GlobalBlockIndex
from control_plane.telemetry.metrics import CPMetrics


@dataclass(frozen=True, slots=True)
class HopPlan:
    hop_type: HopType
    source_node: str
    target_node: str
    blocks_to_copy: tuple[BlockHash, ...]
    blocks_not_copied: Mapping[BlockHash, SkippedCopyReason]


@dataclass(frozen=True, slots=True)
class EvictionReceipt:
    purged_blocks: int
    reclaimed_bytes: int


def plan_hop(
    placement: Placement, index: GlobalBlockIndex, snap: ClusterSnapshot, *, ctx: RequestContext, cfg: HopConfig
) -> HopPlan:
    """Choose the hop type and split the prompt's blocks into copied and skipped. Deterministic.

    The recurrent state moves with every P->D hop and is listed in neither set (SI-035).
    """
    raise NotImplementedError


class AtomicKVEvictor:
    """Frees blocks in Mooncake: out of the index first and physically second, so no request routes to a ghost.

    Blocks in vLLM's HBM are not its business. They leave the index when vLLM reports them as removed (SI-059).
    The ingress releases the tenant's reservation (SI-060).
    """

    def __init__(self, *, index: GlobalBlockIndex, backend: MooncakeBackend, metrics: CPMetrics) -> None:
        self._index = index
        self._backend = backend
        self._metrics = metrics

    async def evict_blocks(
        self,
        *,
        node_id: str,
        block_hashes: Collection[BlockHash],
        layer: EvictionLayer,
        reason: EvictionReason,
        tier: Tier,
        ghost_type: GhostType,
    ) -> EvictionReceipt:
        """Evict blocks. Idempotent; a failed physical free is retried later and never restores the index entry."""
        raise NotImplementedError


class HopExecutor:
    """Runs a `HopPlan` against the workers and streams the decode response to the client.

    Reports `prefilled` and `decoding` to the dispatcher, which hands the freed capacity to the next request. The
    ingress reports the end with `finished` and releases the reservation.
    """

    def __init__(
        self,
        cfg: CPConfig,
        *,
        clock: Clock,
        client: httpx.AsyncClient,
        metrics: CPMetrics,
        evictor: AtomicKVEvictor,
        dispatcher: Dispatcher,
        mooncake: MooncakeBackend,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._client = client
        self._metrics = metrics
        self._evictor = evictor
        self._dispatcher = dispatcher
        self._mooncake = mooncake

    def execute(
        self,
        plan: HopPlan,
        ctx: RequestContext,
        placement: Placement,
        body: ChatCompletionRequest,
        http_req: DisconnectProbe,
    ) -> AsyncIterator[bytes]:
        """Prefill, apply the pre-decode gate, then yield SSE chunks with per-chunk disconnect and deadline checks."""
        raise NotImplementedError

    async def pin_session(self, ctx: RequestContext) -> int:
        """Pin a P0/P1 session's blocks in the pool for `pin_ttl_sec` and return the pinned block count."""
        raise NotImplementedError
