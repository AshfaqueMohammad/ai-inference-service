"""Cluster telemetry, vLLM reverse-sync and the GPU concurrency limiter (CLAUDE.md Part 3 §1.1).

Owns the state every routing decision reads: the latest `ClusterSnapshot`, the `GlobalBlockIndex`
and the in-flight prefill ledger that stands in for the queued-token gauge vLLM does not export.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Mapping, Sequence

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
    ) -> None:
        """Record blocks of one cache group; `is_state` marks recurrent state (`kv_cache_spec_kind` is `mamba`)."""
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


class PrefillLedger:
    """Uncached tokens placed on each prefill node and not yet prefilled: Q_tokens(P_i) (SI-057)."""

    def add(self, node_id: str, request_id: str, n_tokens: int) -> None:
        raise NotImplementedError

    def remove(self, request_id: str) -> None:
        """Drop a request at first token or abort. Idempotent."""
        raise NotImplementedError

    def queued_tokens(self, node_id: str) -> int:
        raise NotImplementedError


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
        ledger: PrefillLedger,
        kv_events: KVEventSource,
        mooncake: MooncakeBackend,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._client = client
        self._metrics = metrics
        self._index = index
        self._ledger = ledger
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
