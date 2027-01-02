"""Cluster telemetry, vLLM reverse-sync and the GPU concurrency limiter (CLAUDE.md Part 3 §1.1).

Owns the state every routing decision reads: the latest `ClusterSnapshot`, the `GlobalBlockIndex`, and in
`PendingRequests` the admitted requests that the telemetry does not show yet.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

import httpx
import numpy as np

from control_plane.config import CPConfig, TelemetryConfig
from control_plane.models import (
    BlockHash,
    CacheTier,
    Clock,
    ClusterSnapshot,
    ConcurrencyBottleneck,
    KVEventSource,
    MooncakeBackend,
    NodeConcurrencySnapshot,
    NodeRole,
    WorkerState,
)
from control_plane.telemetry.metrics import CPMetrics

VLLM_SAMPLES: Mapping[str, str] = {
    "kv_cache_usage": "vllm:kv_cache_usage_perc",
    "requests_waiting": "vllm:num_requests_waiting",
    "requests_running": "vllm:num_requests_running",
    "preemptions": "vllm:num_preemptions_total",
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",
    "external_prefix_cache_hits": "vllm:external_prefix_cache_hits_total",
    "prompt_tokens": "vllm:prompt_tokens_total",
    "prefill_computed_tokens_sum": "vllm:request_prefill_kv_computed_tokens_sum",
    "prefill_computed_tokens_count": "vllm:request_prefill_kv_computed_tokens_count",
    "mooncake_bytes_sum": "vllm:mooncake_bytes_transferred_sum",
    "mooncake_failed_transfers": "vllm:mooncake_num_failed_transfers_total",
}
"""Signal name to the sample vLLM v0.34.0 exports. A missing sample marks the node stale, never zero."""

CHAIN_ROOT: BlockHash = bytes(hashlib.sha256().digest_size)
"""Parent of a prompt's first block."""

POOL_NODE = "__pool__"
"""Node id of the shared Mooncake pool in `GlobalBlockIndex`. Not a valid pod name, so no worker has it."""


def hash_blocks(token_ids: Sequence[int], block_size: int, parent: BlockHash = CHAIN_ROOT) -> tuple[BlockHash, ...]:
    """Hash every full block of `token_ids`, each chained to the one before it (SI-029).

    A trailing partial block is ignored because vLLM caches only full blocks. Pass `parent` to continue a chain,
    as `BlockStored` events do. The hash is SHA-256 over the parent and the token ids as little-endian uint32,
    so it is the same in every process.
    """
    data = np.asarray(token_ids, dtype="<u4").tobytes()
    block_bytes = block_size * 4
    hashes: list[BlockHash] = []
    for end in range(block_bytes, len(data) + 1, block_bytes):
        parent = hashlib.sha256(parent + data[end - block_bytes : end]).digest()
        hashes.append(parent)
    return tuple(hashes)


@dataclass(frozen=True, slots=True)
class PoolKey:
    """A Mooncake key of a block, and the cache group that it holds. `GlobalBlockIndex.add` needs all of it."""

    key: str
    group_idx: int
    is_state: bool


class GlobalBlockIndex:
    """Which blocks the control plane believes each node and the Mooncake pool hold.

    Every method is synchronous, which makes it atomic under asyncio: never await between reading
    the index and acting on the answer.

    Hybrid models keep attention KV and recurrent state in separate vLLM cache groups under the same
    block hashes, so entries are tracked per group (SI-037).

    A worker's blocks are tracked under its node id with `CacheTier.HBM`. The pool is shared by all workers,
    so its blocks are tracked once, under `POOL_NODE` with `CacheTier.POOL`.
    """

    def register_node(self, node_id: str, role: NodeRole) -> None:
        """Record the role of a worker, which both prefix lookups need. Call this before its first `add`.

        `purge_node` forgets a worker's blocks, but not its role. The pool has no role and is not registered.
        """
        raise NotImplementedError

    def add(
        self,
        node_id: str,
        block_hashes: Sequence[BlockHash],
        tier: CacheTier,
        *,
        group_idx: int = 0,
        is_state: bool = False,
        keys: Sequence[str] = (),
    ) -> None:
        """Record blocks of one cache group; `is_state` marks recurrent state (`kv_cache_spec_kind` is `mamba`).

        For the pool, `keys` are the blocks' Mooncake keys, in the same order. They contain vLLM's hash and the group,
        so only the event that reports the block can tell them.
        """
        raise NotImplementedError

    def purge(
        self, node_id: str, block_hashes: Collection[BlockHash], *, group_idx: int | None = None
    ) -> frozenset[BlockHash]:
        """Forget blocks on a node and return the ones that were actually tracked.

        `BlockRemoved` names one group; without `group_idx` the blocks are forgotten in every group.
        """
        raise NotImplementedError

    def purge_node(self, node_id: str) -> frozenset[BlockHash]:
        """Forget everything on a node, for example after a restart or `AllBlocksCleared`."""
        raise NotImplementedError

    def longest_prefix(self, block_hashes: Sequence[BlockHash], node_id: str, tier: CacheTier) -> int:
        """Return the longest reusable prefix in tokens.

        Attention blocks must be contiguous from the start. If the node has state groups, the prefix is
        cut back to the last boundary where every one of them holds a saved state (SI-037). Decode nodes
        are the exception: only their attention blocks count, because every transfer brings a state (SI-058).
        """
        raise NotImplementedError

    def longest_prefix_any_node(self, block_hashes: Sequence[BlockHash]) -> int:
        """Return the longest prefix that some prefill node could reuse, in tokens, under the rules of `longest_prefix`.

        It looks at every node registered as prefill and at the pool, but not at decode nodes, which prefill cannot
        read. Guard prices requests with it before a node is chosen (SI-022).
        """
        raise NotImplementedError

    def tracked(self, node_id: str) -> frozenset[BlockHash]:
        raise NotImplementedError

    def pool_keys(self, block_hashes: Collection[BlockHash]) -> Mapping[BlockHash, tuple[PoolKey, ...]]:
        """Return the Mooncake keys of those blocks that are tracked in the pool, one key per cache group."""
        raise NotImplementedError


@dataclass(frozen=True, slots=True)
class PairLoad:
    """What one request adds to the two workers it runs on, with its recurrent state (SI-035)."""

    prefill: str
    decode: str
    n_compute: int
    prefill_kv_tokens: int  # N_total + N_state
    prefill_blocks: int  # dB_new (SI-005)
    decode_kv_tokens: int  # N_total + N_out + N_state
    decode_blocks: int


@dataclass(slots=True)
class _PendingRequest:
    """A share is the part of the request's KV that the node's telemetry does not show yet, from 1 down to 0."""

    kv_tokens: int
    expires_mono_ms: float
    load: PairLoad | None = None  # None while it waits in the queue
    prefill_share: float = 0.0
    decode_share: float = 1.0
    prefilled: bool = False
    decoding: bool = False


@dataclass(slots=True)
class _NodeSums:
    """What the pending requests add to one node."""

    queued_tokens: int = 0
    kv_tokens: float = 0.0
    blocks: float = 0.0
    sequences: float = 0.0


class PendingRequests:
    """Admitted requests whose load the workers' telemetry does not show yet (SI-050, SI-057).

    The one list behind U_pending, Q_tokens, and the load that placement adds to each node. A request is admitted,
    dispatched to a pair, prefilled, decoding, and then gone. U_KV is an EWMA, so a request fades out of this list as
    it fades into the telemetry; otherwise it would count twice, or not at all.

    Synchronous, so that a check and the change that follows it are atomic under asyncio. Except for `add`, every
    method ignores unknown requests, and calling it again changes nothing.
    """

    def __init__(self, cfg: TelemetryConfig) -> None:
        self._fade = 1.0 - cfg.ewma_alpha
        self._requests: dict[str, _PendingRequest] = {}
        self._sums: dict[str, _NodeSums] | None = None  # per node; None after a change

    def add(self, request_id: str, kv_tokens: int, *, expires_mono_ms: float) -> None:
        """Count an admitted request in U_pending, with the KV tokens that it reserves."""
        self._requests[request_id] = _PendingRequest(kv_tokens, expires_mono_ms)
        self._sums = None

    def dispatch(self, request_id: str, load: PairLoad) -> None:
        """Assign the request to a pair. Another load replaces the first one, and the request starts over there."""
        request = self._requests.get(request_id)
        if request is not None and request.load != load:
            self._requests[request_id] = _PendingRequest(
                request.kv_tokens, request.expires_mono_ms, load, prefill_share=1.0
            )
            self._sums = None

    def prefilled(self, request_id: str) -> None:
        """The prompt is computed, so its tokens leave Q_tokens. Its KV stays on the prefill node until it is sent."""
        request = self._requests.get(request_id)
        if request is not None:
            request.prefilled = True
            self._sums = None

    def decoding(self, request_id: str) -> None:
        """The decode node has the prompt: from now on its telemetry shows the request, and the prefill node is free."""
        request = self._requests.get(request_id)
        if request is not None:
            request.prefilled = request.decoding = True
            request.prefill_share = 0.0
            self._sums = None

    def discard(self, request_id: str) -> None:
        """Forget a request that has ended, in whatever way."""
        if self._requests.pop(request_id, None) is not None:
            self._sums = None

    def expire(self, now_ms: float) -> int:
        """Forget the requests whose end nobody has reported, and return how many there were.

        Every request ends at its deadline, so this finds something only after a mistake elsewhere. Without it, the
        mistake would cost the cluster that capacity until the next restart.
        """
        expired = [request_id for request_id, request in self._requests.items() if request.expires_mono_ms <= now_ms]
        for request_id in expired:
            self.discard(request_id)
        return len(expired)

    def polled(self, node_id: str) -> None:
        """Fade the requests that the node's telemetry has started to show, by the weight of one EWMA sample.

        The collector calls this after every successful poll of the node, together with the swap of the snapshot.
        """
        for request in self._requests.values():
            if request.load is None:
                continue
            if request.load.prefill == node_id:
                request.prefill_share *= self._fade
            if request.decoding and request.load.decode == node_id:
                request.decode_share *= self._fade
        self._sums = None

    def kv_tokens(self, snap: ClusterSnapshot) -> float:
        """Numerator of U_pending: what the decode pool's U_KV does not show of the admitted requests.

        U_KV and the capacity cover the WARM decode nodes, so a request bound for another one does not count either. Nor
        does one that a prefill node decodes itself (SI-026).
        """
        warm = {
            node.node_id
            for node in snap.nodes.values()
            if node.role is NodeRole.DECODE and node.state is WorkerState.WARM
        }
        return sum(
            request.decode_share * request.kv_tokens
            for request in self._requests.values()
            if request.load is None or request.load.decode in warm
        )

    def queued_tokens(self, node_id: str) -> int:
        """Q_tokens(P_i): uncached tokens dispatched to a prefill node and not yet prefilled."""
        return self._on(node_id).queued_tokens

    def sequences(self, node_id: str) -> int:
        """Return the requests dispatched to a decode node that its |B_decode| does not show yet."""
        return round(self._on(node_id).sequences)

    def added_to(self, snap: ClusterSnapshot, *, tokens_ahead: int) -> ClusterSnapshot:
        """Return the snapshot with every pending request on its nodes, as placement has to see it (SI-057).

        `tokens_ahead` are uncached tokens that are still queued here. They have no node yet, so every WARM prefill
        node gets an equal part. Q_tokens is replaced, not added to: the collector fills it from this same list.
        """
        warm = sum(node.role is NodeRole.PREFILL and node.state is WorkerState.WARM for node in snap.nodes.values())
        ahead = math.ceil(tokens_ahead / warm) if warm else 0
        nodes = {}
        for node_id, node in snap.nodes.items():
            added = self._on(node_id)
            usage = added.kv_tokens / node.kv_token_capacity if node.kv_token_capacity > 0 else 0.0
            is_prefill = node.role is NodeRole.PREFILL
            nodes[node_id] = replace(
                node,
                kv_cache_usage=node.kv_cache_usage + usage,
                free_blocks=max(0, node.free_blocks - round(added.blocks)),
                queued_prefill_tokens=added.queued_tokens + ahead if is_prefill else node.queued_prefill_tokens,
                running_seqs=node.running_seqs + self.sequences(node_id),
            )
        return replace(snap, nodes=nodes)

    def _on(self, node_id: str) -> _NodeSums:
        """Return the sums of a node. They are kept until the next change, because the queue reads them per item."""
        if self._sums is None:
            self._sums = defaultdict(_NodeSums)
            for request in self._requests.values():
                load = request.load
                if load is None:
                    continue
                prefill, decode = self._sums[load.prefill], self._sums[load.decode]
                if not request.prefilled:
                    prefill.queued_tokens += load.n_compute
                prefill.kv_tokens += request.prefill_share * load.prefill_kv_tokens
                prefill.blocks += request.prefill_share * load.prefill_blocks
                decode.kv_tokens += request.decode_share * load.decode_kv_tokens
                decode.blocks += request.decode_share * load.decode_blocks
                decode.sequences += request.decode_share
        return self._sums[node_id]


class Collector:
    """Polls vLLM, Mooncake and DCGM, and applies vLLM KV events to the index."""

    def __init__(
        self,
        cfg: CPConfig,
        *,
        clock: Clock,
        client: httpx.AsyncClient,
        metrics: CPMetrics,
        index: GlobalBlockIndex,
        pending: PendingRequests,
        kv_events: KVEventSource,
        mooncake: MooncakeBackend,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._client = client
        self._metrics = metrics
        self._index = index
        self._pending = pending
        self._kv_events = kv_events
        self._mooncake = mooncake

    async def run(self) -> None:
        """Poll every `telemetry.poll_interval_ms` until cancelled."""
        raise NotImplementedError

    def snapshot(self) -> ClusterSnapshot:
        """Return the latest smoothed snapshot."""
        raise NotImplementedError

    def reconcile(self, node_id: str, live_hashes: Collection[BlockHash]) -> frozenset[BlockHash]:
        """Purge and return ghost hashes: tracked by the control plane but no longer live in vLLM."""
        raise NotImplementedError


def classify_gpu_concurrency_limiter(
    snap: NodeConcurrencySnapshot, cfg: TelemetryConfig | None = None
) -> tuple[ConcurrencyBottleneck, int]:
    """Return the binding limiter (first match in CLAUDE.md order, SI-015) and the theoretical max concurrency."""
    raise NotImplementedError
