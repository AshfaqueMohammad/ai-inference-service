"""Hop: P->D execution, delta-copy accounting, deadline gates and atomic KV cleanup.

CLAUDE.md Part 3 §4 `hop.py`; defaults SI-020, SI-021, SI-024 to SI-028, SI-048, SI-058, SI-059 and SI-063 to SI-067.

- `plan_hop` and `plan_migration` say what will and will not be copied. vLLM's MooncakeConnector moves the bytes, so a
  `HopPlan` is a prediction.
- `prefill_request` and `decode_request` build what the workers receive.
- `AtomicKVEvictor` decides how long blocks stay in the Mooncake pool.
- `InteractiveStreams` knows which decode nodes have to yield to their interactive streams.
- `HopExecutor` runs one dispatched request and streams its answer. The ingress turns what it raises into a status.
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections import Counter, defaultdict
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from types import TracebackType
from typing import Any, TypeAlias

import httpx
import msgspec
from pydantic import JsonValue

from control_plane.capabilities.admit import AdmitDecision, reusable_blocks
from control_plane.capabilities.place import OutputLengths, Placement, Placer
from control_plane.capabilities.queue import Dispatcher
from control_plane.capabilities.warm import WorkerRegistry
from control_plane.config import REFUSED_REQUEST_FIELDS, CPConfig
from control_plane.models import (
    BlockHash,
    CacheTier,
    ChatCompletionRequest,
    ClientDisconnected,
    Clock,
    ClusterSnapshot,
    DeadlineExceeded,
    DisconnectProbe,
    EvictionLayer,
    EvictionReason,
    FastTrackMechanism,
    GhostType,
    HopType,
    KVProtectionMechanism,
    MooncakeBackend,
    NodeRole,
    OutcomeStage,
    PriorityClass,
    RemoveResult,
    RequestContext,
    RequestDeadline,
    RequestOutcome,
    SkippedCopyReason,
    Tier,
    TimeoutGate,
    TimeoutReason,
    TrafficClass,
    WorkerError,
)
from control_plane.telemetry.collector import POOL_NODE, GlobalBlockIndex, PendingRequests, PoolKey
from control_plane.telemetry.ewma import Ewma
from control_plane.telemetry.metrics import CPMetrics, TenantLabels

logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- plans


@dataclass(frozen=True, slots=True)
class HopPlan:
    """Which blocks of the prompt are copied, and why the others are not.

    The recurrent state moves with every P->D hop and is listed nowhere (SI-035).
    """

    hop_type: HopType
    source_node: str
    target_node: str
    blocks_to_copy: tuple[BlockHash, ...]
    blocks_not_copied: Mapping[BlockHash, SkippedCopyReason]
    tail_blocks: int  # 1 if the prompt ends with a partial block. It has no hash, but it is copied or not like others

    @property
    def copied(self) -> int:
        """Blocks to copy, with the partial one."""
        return len(self.blocks_to_copy) + (self.tail_blocks if self.hop_type is HopType.PREFILL_TO_DECODE else 0)

    @property
    def skipped(self) -> Counter[SkippedCopyReason]:
        """Blocks not copied by reason, with the partial one."""
        counts = Counter(self.blocks_not_copied.values())
        if self.hop_type is HopType.COLOCATED_NO_HOP:
            counts[SkippedCopyReason.COLOCATED_LOCAL_EXECUTION] += self.tail_blocks
        return counts


def plan_hop(
    placement: Placement, index: GlobalBlockIndex, snap: ClusterSnapshot, *, ctx: RequestContext, cfg: CPConfig
) -> HopPlan:
    """Choose between P->D and colocated execution, and split the prompt's blocks. `snap` has the pending requests."""
    tail_blocks = int(ctx.n_total % cfg.model.block_size_tokens > 0)
    if ctx.n_total < cfg.hop.colocate_max_prompt_tokens and _can_decode(placement, snap, cfg):
        return HopPlan(
            hop_type=HopType.COLOCATED_NO_HOP,
            source_node=placement.prefill,
            target_node=placement.prefill,
            blocks_to_copy=(),
            blocks_not_copied=dict.fromkeys(ctx.block_hashes, SkippedCopyReason.COLOCATED_LOCAL_EXECUTION),
            tail_blocks=tail_blocks,
        )
    candidates = reusable_blocks(ctx.block_hashes, ctx.n_total, cfg.model.block_size_tokens)
    resident = index.longest_prefix(candidates, placement.decode, CacheTier.HBM) // cfg.model.block_size_tokens
    return HopPlan(
        hop_type=HopType.PREFILL_TO_DECODE,
        source_node=placement.prefill,
        target_node=placement.decode,
        blocks_to_copy=ctx.block_hashes[resident:],
        blocks_not_copied=dict.fromkeys(ctx.block_hashes[:resident], SkippedCopyReason.ALREADY_RESIDENT_ON_DECODE),
        tail_blocks=tail_blocks,
    )


def _can_decode(placement: Placement, snap: ClusterSnapshot, cfg: CPConfig) -> bool:
    """U_KV(P*) + dU_total <= `hop.colocate_max_kv_usage` (SI-026).

    `snap` already has the request's prefill load on P*, N_total and the states of a prefill worker. What is missing are
    its output and the difference between the states.
    """
    node = snap.nodes.get(placement.prefill)
    if node is None or node.kv_token_capacity <= 0:
        return False
    n_state = cfg.model.state_kv_tokens
    missing_tokens = placement.n_out_est + n_state(NodeRole.DECODE) - n_state(NodeRole.PREFILL)
    return node.kv_cache_usage + missing_tokens / node.kv_token_capacity <= cfg.hop.colocate_max_kv_usage


def plan_migration(source_node: str, placement: Placement, ctx: RequestContext, cfg: CPConfig) -> HopPlan:
    """Describe the move to the prefill worker of `placement`, which comes before the normal plan (SI-027).

    Prefill workers cannot send KV to each other. The new one loads blocks from the pool, and computes the rest.
    """
    loaded = _pool_hit(placement, ctx, cfg)
    return HopPlan(
        hop_type=HopType.PREFILL_QUEUE_MIGRATION,
        source_node=source_node,
        target_node=placement.prefill,
        blocks_to_copy=(),
        blocks_not_copied=dict.fromkeys(loaded, SkippedCopyReason.LOCAL_MOONCAKE_ZERO_COPY),
        tail_blocks=0,
    )


def _pool_hit(placement: Placement, ctx: RequestContext, cfg: CPConfig) -> tuple[BlockHash, ...]:
    """Return the blocks that the prefill worker loads from the pool: those after its own hit."""
    block_size = cfg.model.block_size_tokens
    first, end = placement.n_hit_hbm, placement.n_hit_hbm + placement.n_hit_pool
    return ctx.block_hashes[first // block_size : end // block_size]


# --------------------------------------------------------------------------- what the workers receive (SI-065)


@dataclass(frozen=True, slots=True)
class KVSource:
    """Where the decode worker pulls the prompt's KV from."""

    bootstrap_url: str
    engine_id: str


def prefill_request(body: ChatCompletionRequest, ctx: RequestContext) -> dict[str, JsonValue]:
    """Build the body of the prefill call.

    The worker keeps the KV for decode only if the request ends at its length limit. vLLM looks for EOS and stop tokens
    first, so none of them may end it.
    """
    payload = _common_fields(body)
    for name in ("min_tokens", "stop", "stop_token_ids", "stream_options"):
        payload.pop(name, None)
    return payload | {
        "stream": False,
        "max_tokens": 1,
        "max_completion_tokens": 1,
        "ignore_eos": True,
        "kv_transfer_params": {
            "do_remote_decode": True,
            "do_remote_prefill": False,
            "transfer_id": _transfer_id(ctx),
            **_shortened_prompt(ctx),
        },
    }


def decode_request(
    body: ChatCompletionRequest, ctx: RequestContext, *, max_tokens: int, source: KVSource | None
) -> dict[str, JsonValue]:
    """Build the body of the call whose answer goes to the client. `source` is None for a colocated request."""
    payload = _common_fields(body) | {"max_tokens": max_tokens, "max_completion_tokens": max_tokens}
    min_tokens = payload.get("min_tokens")
    if isinstance(min_tokens, int | float) and min_tokens > max_tokens:  # vLLM refuses that
        payload["min_tokens"] = max_tokens
    options = payload.pop("stream_options", None)
    if ctx.stream:
        kept = options if isinstance(options, dict) and _wants_usage(body) else {}
        payload["stream_options"] = kept | {"include_usage": True}
    kv_transfer_params = _shortened_prompt(ctx)
    if source is not None:
        kv_transfer_params |= {
            "do_remote_decode": False,
            "do_remote_prefill": True,
            "remote_bootstrap_addr": source.bootstrap_url,
            "remote_engine_id": source.engine_id,
            "transfer_id": _transfer_id(ctx),
        }
    if kv_transfer_params:
        payload["kv_transfer_params"] = kv_transfer_params
    return payload


def _common_fields(body: ChatCompletionRequest) -> dict[str, JsonValue]:
    """Return the client's body without the fields that the control plane sets or keeps to itself.

    Guard lets only neutral values of the refused fields pass, and vLLM does not take null for all of them.
    """
    payload: dict[str, JsonValue] = body.model_dump(exclude_unset=True)
    for name in ("cp", "max_tokens", "max_completion_tokens", *REFUSED_REQUEST_FIELDS):
        payload.pop(name, None)
    return payload


def _shortened_prompt(ctx: RequestContext) -> dict[str, JsonValue]:
    """If admission dropped chunks, the workers must run these token ids and not the messages (SI-048)."""
    return {} if ctx.token_ids is None else {"prompt_token_ids": [*ctx.token_ids]}


def _transfer_id(ctx: RequestContext) -> str:
    return f"xfer-{ctx.request_id}"


def _wants_usage(body: ChatCompletionRequest) -> bool:
    options = (body.model_extra or {}).get("stream_options")
    return isinstance(options, dict) and bool(options.get("include_usage"))


# --------------------------------------------------------------------------- what the workers answer


class _Delta(msgspec.Struct, frozen=True):
    content: str | None = None
    reasoning: str | None = None
    tool_calls: tuple[msgspec.Raw, ...] | None = None


class _Choice(msgspec.Struct, frozen=True):
    delta: _Delta = _Delta()
    finish_reason: str | None = None

    @property
    def has_token(self) -> bool:
        return bool(self.delta.content or self.delta.reasoning or self.delta.tool_calls)


class _Usage(msgspec.Struct, frozen=True):
    completion_tokens: int


class _Error(msgspec.Struct, frozen=True):
    code: int | None = None


class _Answer(msgspec.Struct, frozen=True):
    """What hop reads of a chat completion, or of one chunk of it. Guard allows one choice only."""

    choices: tuple[_Choice, ...] = ()
    usage: _Usage | None = None
    error: _Error | None = None

    @property
    def is_empty(self) -> bool:
        """True for the chunk that opens every stream. It only names the role."""
        return not any(choice.has_token or choice.finish_reason for choice in self.choices)


_ANSWER = msgspec.json.Decoder(_Answer)
_EVENT_END = re.compile(rb"\r?\n\r?\n")
_DONE_DATA = b"[DONE]"
_DONE_EVENT = b"data: [DONE]\n\n"


def _split_events(buffer: bytes) -> tuple[list[bytes], bytes]:
    """Return the complete SSE events, each with its blank line, and the rest."""
    events = []
    start = 0
    for blank_line in _EVENT_END.finditer(buffer):
        events.append(buffer[start : blank_line.end()])
        start = blank_line.end()
    return events, buffer[start:]


def _event_data(event: bytes) -> bytes:
    """Return the event's data, empty for a comment."""
    return b"\n".join(line[len(b"data:") :].strip() for line in event.splitlines() if line.startswith(b"data:"))


def _error_event(code: str, message: str) -> bytes:
    error = {"error": {"message": message, "type": "server_error", "code": code}}
    return b"data: " + msgspec.json.encode(error) + b"\n\n"


# --------------------------------------------------------------------------- the lifetime of pool blocks

SessionKey: TypeAlias = tuple[str, str]
"""Tenant id and session id. The second one is client text, so never log it."""


@dataclass(frozen=True, slots=True, eq=False)
class SessionPin:
    """Blocks that an agent needs again when its tool calls have returned (KV Protection #2)."""

    session: SessionKey = field(repr=False)
    tier: Tier
    blocks: tuple[BlockHash, ...]
    expires_mono_ms: float


class SessionPins:
    """One pin per session, kept in process (SI-063). Synchronous, so a check and the change after it are atomic."""

    def __init__(self) -> None:
        self._pins: dict[SessionKey, SessionPin] = {}
        self._covered: Counter[BlockHash] = Counter()

    def covers(self, block: BlockHash) -> bool:
        return block in self._covered

    def put(self, pin: SessionPin) -> tuple[BlockHash, ...]:
        """Pin the blocks instead of those of the session's last pin. Return the ones that no pin covers any more."""
        self._covered.update(pin.blocks)
        last = self._pins.get(pin.session)
        uncovered = None if last is None else self.release(last)
        self._pins[pin.session] = pin
        return uncovered or ()

    def get(self, session: SessionKey) -> SessionPin | None:
        """Return the session's pin. It may have expired, if the sweeper has not claimed it yet."""
        return self._pins.get(session)

    def release(self, pin: SessionPin) -> tuple[BlockHash, ...] | None:
        """Forget the pin. Return the blocks that no other one covers, or None if its session has no or another pin."""
        if self._pins.get(pin.session) is not pin:
            return None
        del self._pins[pin.session]
        self._covered.subtract(pin.blocks)
        uncovered = tuple(block for block in pin.blocks if not self._covered[block])
        for block in uncovered:
            del self._covered[block]
        return uncovered

    def claim_expired(self, now_ms: float) -> list[SessionPin]:
        """Forget and return the expired pins, for the sweeper. The evictor spares blocks that other pins cover."""
        expired = [pin for pin in self._pins.values() if pin.expires_mono_ms <= now_ms]
        for pin in expired:
            self.release(pin)
        return expired

    def live(self, now_ms: float) -> list[SessionPin]:
        """Return the pins that the sweeper has to renew in the pool."""
        return [pin for pin in self._pins.values() if pin.expires_mono_ms > now_ms]


@dataclass(frozen=True, slots=True)
class EvictionReceipt:
    purged_blocks: int
    reclaimed_bytes: int


@dataclass(slots=True, eq=False)
class _Orphan:
    """A block that is to be freed. Its keys may still be in the pool, or only arrive there."""

    reason: EvictionReason
    tier: Tier
    ghost_type: GhostType
    expires_mono_ms: float
    keys: dict[PoolKey, bool] = field(default_factory=dict)
    """Keys that are out of the index and not freed. True if Mooncake has said that it keeps the key for now, and False
    if nobody knows whether it still has it."""


class AtomicKVEvictor:
    """Frees blocks in Mooncake: out of the index first and physically second, so no request routes to a ghost.

    It spares the blocks that a running request or a session pin needs. Blocks in vLLM's HBM are not its business: they
    leave the index when vLLM reports them as removed (SI-059). The ingress releases the tenant's reservation (SI-060).

    Mooncake does not remove a leased key. If the evictor stops trying, such a key returns to the index, because vLLM
    reports only blocks that it really writes, and nobody would ever find this one again. This does not break the rule
    above: only keys return of which Mooncake's last answer was that it has kept them.

    Every coroutine here does its bookkeeping before its first await, or when its call ends in whatever way. After a
    disconnect, the call may be cancelled. Failed and cancelled calls are only logged, or repeated by `sweep`.
    """

    def __init__(
        self, cfg: CPConfig, *, index: GlobalBlockIndex, backend: MooncakeBackend, clock: Clock, metrics: CPMetrics
    ) -> None:
        self._cfg = cfg
        self._index = index
        self._backend = backend
        self._clock = clock
        self._metrics = metrics
        self._holds: dict[str, tuple[BlockHash, ...]] = {}
        self._held: Counter[BlockHash] = Counter()
        self._fresh: set[BlockHash] = set()  # held blocks that no earlier request has left in the pool
        self._orphans: dict[BlockHash, _Orphan] = {}
        self.pins = SessionPins()

    def hold(self, request_id: str, blocks: tuple[BlockHash, ...]) -> None:
        """Keep the blocks of a running request, also those that were about to be freed for another one."""
        # If another request holds a block already, it is known where it came from. The index may not show it yet.
        unheld = [block for block in blocks if block not in self._held]
        in_pool = self._index.pool_keys(unheld)
        self._fresh.update(block for block in unheld if block not in in_pool)
        self._holds[request_id] = blocks
        self._held.update(blocks)
        for block in unheld:
            self._forget(block)

    def drop(self, request_id: str, *, keep_blocks: bool) -> list[BlockHash]:
        """The request has ended. Return the blocks to evict: those that only aborted requests have brought to the pool.

        With `keep_blocks` there are none: a next turn or a retry may need the blocks of this request. They then also
        stay if another request with the same blocks is aborted later (SI-064). Calling it again changes nothing.
        """
        blocks = self._holds.pop(request_id, ())
        self._held.subtract(blocks)
        if keep_blocks:
            self._fresh.difference_update(blocks)
        unused = [block for block in blocks if not self._held[block]]
        for block in unused:
            del self._held[block]
        orphaned = [block for block in unused if block in self._fresh]
        self._fresh.difference_update(orphaned)
        return orphaned

    async def evict_blocks(
        self, *, block_hashes: Collection[BlockHash], reason: EvictionReason, tier: Tier, ghost_type: GhostType
    ) -> EvictionReceipt:
        """Free the blocks that nobody needs.

        The pool gets a block only after the prefill has answered, and the index later still, one cache group after the
        other. All blocks are therefore remembered for `hop.orphan_grace_ms`, and `sweep` frees the rest (SI-064).
        """
        expires_mono_ms = self._clock.monotonic_ms() + self._cfg.hop.orphan_grace_ms
        unused = [block for block in block_hashes if block not in self._held and not self.pins.covers(block)]
        for block in unused:
            self._orphans.setdefault(block, _Orphan(reason, tier, ghost_type, expires_mono_ms))
        return await self._free(unused)

    async def sweep(self) -> EvictionReceipt:
        """Try the remembered blocks again, one last time those whose grace is over."""
        now_ms = self._clock.monotonic_ms()
        receipt = await self._free(tuple(self._orphans))
        over = [block for block, orphan in self._orphans.items() if orphan.expires_mono_ms <= now_ms]
        given_up = sum(self._forget(block) for block in over)
        if given_up:
            logger.warning("pool_keys_given_up", extra={"keys": given_up})
        return receipt

    async def pin_session(self, pin: SessionPin) -> None:
        """Pin blocks between two turns, in place of the session's last pin.

        A cancelled call leaves the pin standing, because the sweeper renews it anyway.
        """
        uncovered = self._keys(self.pins.put(pin))
        pinned = True
        try:
            await self._backend.pin(self._keys(pin.blocks), self._cfg.hop.pin_ttl_sec)
        except Exception as exc:
            pinned = False
            self.pins.release(pin)
            logger.warning("pool_pin_failed", extra={"blocks": len(pin.blocks), "error": type(exc).__name__})
        finally:
            if pinned:
                self._metrics.kv_blocks_protected.labels(
                    mechanism=KVProtectionMechanism.MOONCAKE_INTER_TURN_PIN, tier=pin.tier
                ).inc(len(pin.blocks))
        await self._unpin(uncovered)

    async def release_pin(self, pin: SessionPin, reason: EvictionReason) -> None:
        """End the pin, unless its session has another one by now. Its blocks become ordinary cache."""
        uncovered = self.pins.release(pin)
        if uncovered is None:
            return
        self._metrics.ghost_entries_prevented.labels(ghost_type=GhostType.ABANDONED_SESSION_PIN, reason=reason).inc()
        await self._unpin(self._keys(uncovered))

    async def _unpin(self, keys: Sequence[str]) -> None:
        if not keys:
            return
        try:
            await self._backend.unpin(keys)
        except Exception as exc:  # the store's own protection runs out soon
            logger.warning("pool_unpin_failed", extra={"keys": len(keys), "error": type(exc).__name__})

    def _keys(self, blocks: Collection[BlockHash]) -> list[str]:
        return [pool_key.key for pool_keys in self._index.pool_keys(blocks).values() for pool_key in pool_keys]

    def _forget(self, block: BlockHash) -> int:
        """Stop freeing the block. Return how many of its keys may be in the pool without the index knowing it."""
        orphan = self._orphans.pop(block, None)
        if orphan is None:
            return 0
        for pool_key, kept in orphan.keys.items():
            if kept:
                self._restore(block, pool_key)
        return sum(not kept for kept in orphan.keys.values())

    def _restore(self, block: BlockHash, pool_key: PoolKey) -> None:
        self._index.add(
            POOL_NODE,
            [block],
            CacheTier.POOL,
            group_idx=pool_key.group_idx,
            is_state=pool_key.is_state,
            keys=[pool_key.key],
        )

    async def _free(self, blocks: Collection[BlockHash]) -> EvictionReceipt:
        """Take remembered blocks out of the index, then free their keys.

        During the call, the keys belong to no orphan. So nobody else frees them, or returns them to the index.
        """
        pool_keys = self._index.pool_keys(blocks)
        purged = self._index.purge(POOL_NODE, blocks)
        for block in purged:
            orphan = self._orphans[block]
            orphan.keys.update(dict.fromkeys(pool_keys[block], False))
            self._metrics.kv_evictions.labels(
                layer=EvictionLayer.MOONCAKE_POOL, reason=orphan.reason, tier=orphan.tier
            ).inc()
            self._metrics.ghost_entries_prevented.labels(ghost_type=orphan.ghost_type, reason=orphan.reason).inc()

        removing: list[tuple[BlockHash, PoolKey, Tier]] = []
        for block in blocks:
            orphan = self._orphans[block]
            removing += ((block, pool_key, orphan.tier) for pool_key in orphan.keys)
            orphan.keys = {}
        if not removing:
            return EvictionReceipt(len(purged), 0)
        results: Sequence[RemoveResult | None] = [None] * len(removing)  # nobody knows yet
        try:
            results = await self._backend.remove([pool_key.key for _, pool_key, _ in removing])
        except Exception as exc:
            logger.warning("pool_remove_failed", extra={"keys": len(removing), "error": type(exc).__name__})
        finally:
            reclaimed_bytes = self._removed(removing, results)
        return EvictionReceipt(len(purged), reclaimed_bytes)

    def _removed(
        self, removing: Sequence[tuple[BlockHash, PoolKey, Tier]], results: Sequence[RemoveResult | None]
    ) -> int:
        """Account for a call that has ended, and return the freed bytes. A result is None after a failure."""
        block_bytes = int(self._cfg.model.block_size_tokens * self._cfg.model.s_token_bytes)
        reclaimed_bytes = 0
        for (block, pool_key, tier), result in zip(removing, results, strict=True):
            if result is RemoveResult.REMOVED:
                reclaimed_bytes += block_bytes
                self._metrics.orphaned_kv_reclaimed_bytes.labels(tier=tier).inc(block_bytes)
            elif result is not RemoveResult.ABSENT:
                kept = result is RemoveResult.LEASED
                orphan = self._orphans.get(block)
                if orphan is not None:
                    orphan.keys[pool_key] = kept
                elif kept:  # a request holds the block by now, or its grace is over
                    self._restore(block, pool_key)
        return reclaimed_bytes


# --------------------------------------------------------------------------- burst yield (SI-025)


@dataclass(slots=True)
class _Stream:
    node_id: str
    gap_ms: Ewma
    last_token_mono_ms: float | None = None

    def tpot_ms(self, now_ms: float) -> float | None:
        """None before the second token. At least the time since the last one, or a stalled stream would look fast."""
        if self.gap_ms.value is None or self.last_token_mono_ms is None:
            return None
        return max(self.gap_ms.value, now_ms - self.last_token_mono_ms)


class InteractiveStreams:
    """The interactive streams on each decode node. `Dispatcher` and the burst clamp ask it which nodes must yield."""

    def __init__(self, cfg: CPConfig) -> None:
        self._cfg = cfg
        self._streams: dict[str, _Stream] = {}

    def start(self, request_id: str, node_id: str) -> None:
        self._streams[request_id] = _Stream(node_id, Ewma(self._cfg.telemetry.ewma_alpha))

    def token(self, request_id: str, now_ms: float) -> None:
        """Ignores streams that are not interactive, because `start` was never called for them."""
        stream = self._streams.get(request_id)
        if stream is None:
            return
        if stream.last_token_mono_ms is not None:
            stream.gap_ms.update(now_ms - stream.last_token_mono_ms)
        stream.last_token_mono_ms = now_ms

    def stop(self, request_id: str) -> None:
        self._streams.pop(request_id, None)

    def yielding(self, snap: ClusterSnapshot, now_ms: float) -> frozenset[str]:
        """Return the nodes with saturated HBM whose interactive TPOT is not within its SLO, or not known yet."""
        tpots_ms: defaultdict[str, list[float]] = defaultdict(list)
        for stream in self._streams.values():
            known = tpots_ms[stream.node_id]
            tpot_ms = stream.tpot_ms(now_ms)
            if tpot_ms is not None:
                known.append(tpot_ms)
        return frozenset(
            node_id
            for node_id, known in tpots_ms.items()
            if (node := snap.nodes.get(node_id)) is not None
            and node.dram_active > self._cfg.hop.burst_yield_dram_active
            and not (known and fmean(known) <= self._cfg.slo.tpot_slo_ms)
        )


# --------------------------------------------------------------------------- watching a request


class _Interrupted(Exception):
    """The request has to be aborted."""

    def __init__(self, reason: TimeoutReason) -> None:
        super().__init__(reason)
        self.reason = reason


class _Watch:
    """Ends a request when its client leaves or its deadline passes (SI-067).

    One task per request looks at both while the worker sends nothing. Waits for the worker are written `with watch:`.
    The watch cancels the task that waits there, and that task takes the cancellation back, as `asyncio.timeout` does. A
    cancellation from outside still gets through.

    If nobody waits, the client does not read, and that may go on for ever. The watch then calls `abort` itself.
    """

    def __init__(
        self,
        deadline: RequestDeadline,
        http_req: DisconnectProbe,
        *,
        clock: Clock,
        interval_ms: float,
        abort: Callable[[TimeoutReason], Awaitable[None]],
    ) -> None:
        self._deadline = deadline
        self._http_req = http_req
        self._clock = clock
        self._interval_ms = interval_ms
        self._abort = abort
        self._reason: TimeoutReason | None = None
        self._waiting: asyncio.Task[Any] | None = None
        self._cancelling = 0  # how often that task had been cancelled before its wait
        self._cancelled = False
        self._task = asyncio.create_task(self._look())

    async def check(self) -> None:
        """Raise `_Interrupted` if the client is gone or no time is left, or if the watch has found that before."""
        if await self._http_req.is_disconnected():
            self._reason = TimeoutReason.CLIENT_DISCONNECTED
        elif self._deadline.remaining_ms() <= 0:
            self._reason = TimeoutReason.DEADLINE_EXPIRED
        self._raise()

    def stop(self) -> None:
        if asyncio.current_task() is not self._task:  # it may be the watch that ends the request
            self._task.cancel()

    def _raise(self) -> None:
        if self._reason is not None:
            raise _Interrupted(self._reason)

    async def _look(self) -> None:
        try:
            while True:
                await self._clock.sleep_ms(max(0.0, min(self._interval_ms, self._deadline.remaining_ms())))
                await self.check()
        except _Interrupted as interrupted:
            reason = interrupted.reason
        if self._waiting is None:
            await self._abort(reason)
        else:
            self._cancelled = True
            self._waiting.cancel()

    def __enter__(self) -> None:
        self._raise()
        self._waiting = asyncio.current_task()
        assert self._waiting is not None
        self._cancelling = self._waiting.cancelling()

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        waiting, self._waiting = self._waiting, None
        assert waiting is not None
        if (
            self._cancelled
            and waiting.uncancel() <= self._cancelling
            and isinstance(exc, asyncio.CancelledError)
            and self._reason is not None
        ):
            raise _Interrupted(self._reason) from None


# --------------------------------------------------------------------------- one request


@dataclass(slots=True)
class _Run:
    """How far one request has come."""

    decision: AdmitDecision
    placement: Placement  # after a migration
    plans: tuple[HopPlan, ...]  # a migration comes first
    pin: SessionPin | None  # from the session's last turn
    pinned_hits: int  # blocks that this pin has kept for the request
    watch: _Watch
    wants_usage: bool
    max_tokens: int
    node_id: str  # the worker that was called last
    gate: TimeoutGate = TimeoutGate.PRE_DECODE_HOP
    prefilled: bool = False
    response: httpx.Response | None = None
    sent_mono_ms: float = 0.0
    opening: tuple[bytes, float] | None = None  # the chunk that names the role, and when it came
    began: bool = False  # more than that has come, and it was no error
    relayed: bool = False  # the client has got a part of the answer, so there can be no other HTTP status any more
    finish_reason: str | None = None  # once it is set, the answer is complete
    output_tokens: int = 0
    first_token_mono_ms: float | None = None
    last_token_mono_ms: float = 0.0
    ended: bool = False

    @property
    def ctx(self) -> RequestContext:
        return self.decision.ctx

    @property
    def plan(self) -> HopPlan:
        return self.plans[-1]

    @property
    def session(self) -> SessionKey | None:
        ctx = self.decision.ctx
        return (ctx.identity.tenant_id, ctx.session_id) if ctx.session_id else None


_WORKER_FAILURES = (httpx.HTTPError, msgspec.MsgspecError, WorkerError)


async def _each(*steps: Coroutine[Any, Any, object]) -> None:
    """Await every step, also when an earlier one was cancelled or failed. Then raise that, above all a cancellation."""
    raised: BaseException | None = None
    for step in steps:
        try:
            await step
        except asyncio.CancelledError as exc:
            raised = exc
        except Exception as exc:
            raised = raised or exc
    if raised is not None:
        raise raised


class HopExecutor:
    """Runs dispatched requests on their workers and streams the answers.

    Reports `migrated`, `colocated`, `prefilled` and `decoding` to the dispatcher, which hands the freed capacity to the
    next request. The ingress reports the end with `finished` and releases the reservation, whatever happens here.

    `client` needs a pool without a connection limit. By default httpx allows 100, and further requests would wait.
    """

    def __init__(
        self,
        cfg: CPConfig,
        *,
        client: httpx.AsyncClient,
        workers: WorkerRegistry,
        snapshot: Callable[[], ClusterSnapshot],
        index: GlobalBlockIndex,
        pending: PendingRequests,
        placer: Placer,
        dispatcher: Dispatcher,
        evictor: AtomicKVEvictor,
        streams: InteractiveStreams,
        output_lengths: OutputLengths,
        clock: Clock,
        metrics: CPMetrics,
    ) -> None:
        self._cfg = cfg
        self._client = client
        self._workers = workers
        self._snapshot = snapshot
        self._index = index
        self._pending = pending
        self._placer = placer
        self._dispatcher = dispatcher
        self._evictor = evictor
        self._streams = streams
        self._output_lengths = output_lengths
        self._clock = clock
        self._metrics = metrics
        self._tenants = TenantLabels(cfg.telemetry.label_top_n)
        # The watch bounds every wait, so a read timeout would only end slow requests.
        self._timeout = httpx.Timeout(None, connect=cfg.upstreams.connect_timeout_sec)
        for node_role in NodeRole:
            for tier in Tier:
                # In PromQL, a sum with a missing series is empty, and `PaidAgentSLOBreach` could not fire (SI-066).
                metrics.worker_failures.labels(node_role=node_role, tier=tier)

    async def execute(
        self, decision: AdmitDecision, placement: Placement, body: ChatCompletionRequest, http_req: DisconnectProbe
    ) -> AsyncGenerator[bytes, None]:
        """Run the request and yield the answer: whole SSE events, or one JSON body if the client does not stream.

        `placement` is what `Dispatcher.wait_turn` returned. Until the first yield this raises `ClientDisconnected`,
        `DeadlineExceeded` or `WorkerError`. Afterwards, a deadline or a failure ends the stream with an error event.
        If the client does not read, the watch ends the request meanwhile, and the next read gets that event.

        The caller has to close the generator, for example with `aclosing`. Starlette does not do it when the client
        leaves, and the worker would go on until the garbage collector comes by.
        """
        run = self._start(decision, placement, body, http_req)
        try:
            if run.plan.hop_type is HopType.PREFILL_TO_DECODE:
                await self._prefill(run, body)
                await self._pre_decode_gate(run)
            response = await self._call_answering_worker(run, body)
            if not run.ctx.stream:
                with run.watch:
                    content = await response.aread()
                now_ms = self._clock.monotonic_ms()
                answer = self._read(run, content)
                self._count_hop(run, now_ms)
                self._observe(run, answer, now_ms)
                self._require_finish_reason(run)
                await self._end(run)
                yield content
                return
            chunks, rest = response.aiter_bytes(), b""
            while True:
                with run.watch:
                    chunk = await anext(chunks, b"")
                if not chunk:
                    break
                now_ms = self._clock.monotonic_ms()
                events, rest = _split_events(rest + chunk)
                for event in events:
                    await run.watch.check()
                    if not run.began:
                        opening = self._begin(run, event, now_ms)
                        if opening is not None:
                            run.relayed = True
                            yield opening
                            await run.watch.check()
                    if run.began and self._take(run, event, now_ms):
                        run.relayed = True
                        yield event
            self._require_finish_reason(run)
            await self._end(run)
        except (asyncio.CancelledError, GeneratorExit):
            await self._end(run, TimeoutReason.CLIENT_DISCONNECTED)
            raise
        except _Interrupted as interrupted:
            await self._end(run, interrupted.reason)
            gone = interrupted.reason is TimeoutReason.CLIENT_DISCONNECTED
            if not run.relayed:
                raise (ClientDisconnected() if gone else DeadlineExceeded(interrupted.reason)) from None
            if gone:
                return
            last_event = _error_event(interrupted.reason, "the deadline of the request has passed")
        except _WORKER_FAILURES as exc:
            failure = exc if isinstance(exc, WorkerError) else WorkerError(run.node_id, type(exc).__name__)
            await self._end(run, failure)
            if run.finish_reason is None:
                if not run.relayed:
                    if failure is exc:
                        raise
                    raise failure from exc
                last_event = _error_event("worker_failed", "the worker failed")
                if failure.body is not None:
                    last_event = b"data: " + failure.body + b"\n\n"
        except Exception as exc:
            await self._end(run, exc)
            raise
        if run.finish_reason is None:
            yield last_event
        yield _DONE_EVENT

    # ----------------------------------------------------------------------- the steps of a request

    def _start(
        self, decision: AdmitDecision, placement: Placement, body: ChatCompletionRequest, http_req: DisconnectProbe
    ) -> _Run:
        """Plan the hops and report them. Synchronous, so the next dispatch already sees where the request runs."""
        ctx, snap, plans = decision.ctx, self._snapshot(), []
        better = self._placer.migrate(decision, placement, snap)
        if better is not None:
            plans.append(plan_migration(placement.prefill, better, ctx, self._cfg))
            placement = better
            self._dispatcher.migrated(ctx, placement)
        loaded = self._pending.added_to(snap, tokens_ahead=0)
        plans.append(plan_hop(placement, self._index, loaded, ctx=ctx, cfg=self._cfg))
        if plans[-1].hop_type is HopType.COLOCATED_NO_HOP:
            self._dispatcher.colocated(ctx, placement)
        for plan in plans:
            self._metrics.hop_decisions.labels(hop_type=plan.hop_type, tier=ctx.identity.tier).inc()

        run = _Run(
            decision=decision,
            placement=placement,
            plans=tuple(plans),
            pin=None,
            pinned_hits=0,
            watch=_Watch(
                ctx.deadline,
                http_req,
                clock=self._clock,
                interval_ms=self._cfg.hop.watch_interval_ms,
                abort=lambda reason: self._end(run, reason),
            ),
            wants_usage=_wants_usage(body),
            max_tokens=ctx.max_tokens,
            node_id=placement.prefill,
        )
        if run.session is not None:
            run.pin = self._evictor.pins.get(run.session)
        if run.pin is not None and run.pin.expires_mono_ms > self._clock.monotonic_ms():
            run.pinned_hits = len({*run.pin.blocks}.intersection(_pool_hit(placement, ctx, self._cfg)))
        self._evictor.hold(ctx.request_id, ctx.block_hashes)
        return run

    async def _prefill(self, run: _Run, body: ChatCompletionRequest) -> None:
        """Compute the prompt on P*, which then keeps its KV for D*."""
        ctx = run.ctx
        response = await self._call(run, run.plan.source_node, prefill_request(body, ctx))
        with run.watch:
            content = await response.aread()
        if [choice.finish_reason for choice in _ANSWER.decode(content).choices] != ["length"]:
            raise WorkerError(run.node_id, "the prefill did not end at its length limit")
        run.prefilled = True
        self._dispatcher.prefilled(ctx.request_id)
        self._count_prefill(run)
        self._metrics.mooncake_pinned_hits.labels(tier=ctx.identity.tier).inc(run.pinned_hits)

    async def _pre_decode_gate(self, run: _Run) -> None:
        """Send the KV only to a client that still waits and gets its answer in time.

        If D* has to yield to its interactive streams, the output of other requests is clamped (SI-025).
        """
        ctx = run.ctx
        if ctx.traffic_class is not TrafficClass.INTERACTIVE and run.plan.target_node in self._streams.yielding(
            self._snapshot(), self._clock.monotonic_ms()
        ):
            run.max_tokens = min(ctx.max_tokens, self._cfg.hop.burst_yield_max_tokens)
        await run.watch.check()
        n_out = run.placement.n_out_est
        if ctx.deadline.remaining_ms() < run.placement.predicted_decode_ms * min(n_out, run.max_tokens) / n_out:
            raise _Interrupted(TimeoutReason.INSUFFICIENT_DECODE_SLACK)
        if run.max_tokens < ctx.max_tokens and not run.placement.steering.burst_yielded:  # placement has counted that
            self._metrics.interactive_fasttrack.labels(mechanism=FastTrackMechanism.DECODE_BURST_YIELD).inc()

    async def _call_answering_worker(self, run: _Run, body: ChatCompletionRequest) -> httpx.Response:
        """Call D*, or P* for a colocated request."""
        ctx, plan, source = run.ctx, run.plan, None
        run.gate = TimeoutGate.MID_DECODE_STREAM
        if plan.hop_type is HopType.PREFILL_TO_DECODE:
            bootstrap_url = self._workers.endpoint(plan.source_node).bootstrap_url
            source = KVSource(bootstrap_url, self._workers.engine_id(plan.source_node))
            self._dispatcher.decoding(ctx.request_id)
            if ctx.stream and ctx.traffic_class is TrafficClass.INTERACTIVE:
                self._streams.start(ctx.request_id, plan.target_node)
        run.sent_mono_ms = self._clock.monotonic_ms()
        payload = decode_request(body, ctx, max_tokens=run.max_tokens, source=source)
        return await self._call(run, plan.target_node, payload)

    async def _call(self, run: _Run, node_id: str, payload: dict[str, JsonValue]) -> httpx.Response:
        """Post the payload, and return the response when a successful one begins."""
        run.node_id = node_id
        request = self._client.build_request(
            "POST",
            f"{self._workers.endpoint(node_id).url}/v1/chat/completions",
            json=payload,
            headers={"X-Request-Id": run.ctx.request_id},
            timeout=self._timeout,
        )
        with run.watch:
            response = run.response = await self._client.send(request, stream=True)
            if response.is_success:
                return response
            error = await response.aread()
        raise WorkerError(node_id, "the worker refused the request", status=response.status_code, body=error)

    def _begin(self, run: _Run, event: bytes, now_ms: float) -> bytes | None:
        """Find out whether the answer begins with this event, and return the opening chunk if it can be relayed now.

        vLLM opens every stream with a chunk that only names the role. If the KV transfer has failed, the error comes
        after that, so the opening chunk has to wait for the next event (SI-066).
        """
        data = _event_data(event)
        if not data or data == _DONE_DATA:
            return None
        answer = self._read(run, data)
        if run.opening is None and answer.is_empty:
            run.opening = event, now_ms
            return None
        opening, began_mono_ms = run.opening or (None, now_ms)
        run.began = True
        self._count_hop(run, began_mono_ms)
        return opening

    def _take(self, run: _Run, event: bytes, now_ms: float) -> bool:
        """Account for one SSE event of the answer, and return whether the client gets it."""
        data = _event_data(event)
        if not data:
            return True  # a comment
        if data == _DONE_DATA:
            return False  # the client gets its own, after the cleanup
        answer = self._read(run, data)
        self._observe(run, answer, now_ms)
        return bool(answer.choices) or run.wants_usage

    def _read(self, run: _Run, data: bytes) -> _Answer:
        """Decode a part of the answer, or all of it. Raises `WorkerError` if it says that the request has failed."""
        answer = _ANSWER.decode(data)
        if answer.error is not None:
            raise WorkerError(run.node_id, "the worker sent an error event", status=answer.error.code, body=data)
        if any(choice.finish_reason == "abort" for choice in answer.choices):
            raise WorkerError(run.node_id, "the worker aborted the request")
        return answer

    def _observe(self, run: _Run, answer: _Answer, now_ms: float) -> None:
        for choice in answer.choices:
            run.finish_reason = choice.finish_reason
            if choice.has_token:
                self._count_token(run, now_ms)
        if answer.usage is not None:
            run.output_tokens = answer.usage.completion_tokens

    def _require_finish_reason(self, run: _Run) -> None:
        if run.finish_reason is None:
            raise WorkerError(run.node_id, "the answer ended without a finish_reason")

    # ----------------------------------------------------------------------- the end of a request

    async def _end(self, run: _Run, cause: TimeoutReason | Exception | None = None) -> None:
        """Clean up after the request, once. What stays and what goes is in the table of SI-064.

        `cause` is why it was aborted or what failed. It does not matter any more if the answer is complete.
        All bookkeeping is done before the first await, or before the first one of its step (see `_each`).
        """
        if run.ended:
            return
        run.ended = True
        if run.finish_reason is not None:
            cause = None
        ctx = run.ctx
        run.watch.stop()
        self._streams.stop(ctx.request_id)
        # After a deadline in mid-stream, the client is still there and may try again.
        may_retry = run.gate is TimeoutGate.MID_DECODE_STREAM and cause is not TimeoutReason.CLIENT_DISCONNECTED
        orphaned = self._evictor.drop(ctx.request_id, keep_blocks=may_retry or not isinstance(cause, TimeoutReason))
        self._count_output(run)
        if cause is None:
            self._count_outcome(run)
            await _each(self._keep_session(run), self._close(run))
            return
        steps: list[Coroutine[Any, Any, object]] = [self._close(run)]
        if isinstance(cause, TimeoutReason):
            self._count_abort(run, cause)
            if run.pin is not None:
                steps.append(self._evictor.release_pin(run.pin, EvictionReason.HOP_ABORTED))
            steps.append(
                self._evictor.evict_blocks(
                    block_hashes=orphaned,
                    reason=EvictionReason.HOP_ABORTED,
                    tier=ctx.identity.tier,
                    ghost_type=GhostType.ORPHANED_KV_BLOCK,
                )
            )
        elif isinstance(cause, WorkerError):
            self._count_failure(run, cause)
        await _each(*steps)

    async def _close(self, run: _Run) -> None:
        """Closing the connection is what makes vLLM abort a request that still runs."""
        if run.response is None:
            return
        try:
            await run.response.aclose()
        except Exception as exc:  # httpx does not translate what goes wrong here. The connection is gone in any case
            logger.warning("close_failed", extra={"node_id": run.node_id, "error": type(exc).__name__})

    async def _keep_session(self, run: _Run) -> None:
        """Pin the prompt of a P0 or P1 agent that calls a tool. After any other answer, the session's pin ends."""
        ctx, session = run.ctx, run.session
        if session is None:
            return
        blocks: tuple[BlockHash, ...] = ()
        if run.finish_reason == "tool_calls" and run.decision.priority_class in (PriorityClass.P0, PriorityClass.P1):
            restorable_tokens = self._index.longest_prefix(ctx.block_hashes, POOL_NODE, CacheTier.POOL)
            blocks = ctx.block_hashes[: restorable_tokens // self._cfg.model.block_size_tokens]
        if not blocks:
            if run.pin is not None:
                await self._evictor.release_pin(run.pin, EvictionReason.SESSION_COMPLETED)
            return
        expires_mono_ms = self._clock.monotonic_ms() + self._cfg.hop.pin_ttl_sec * 1000.0
        await self._evictor.pin_session(SessionPin(session, ctx.identity.tier, blocks, expires_mono_ms))

    # ----------------------------------------------------------------------- accounting

    def _count_prefill(self, run: _Run) -> None:
        identity = run.ctx.identity
        self._metrics.tenant_compute_tokens.labels(
            tenant_id=self._tenants.label(identity.tenant_id), tier=identity.tier, phase=NodeRole.PREFILL
        ).inc(run.placement.n_compute)

    def _count_hop(self, run: _Run, now_ms: float) -> None:
        """Count what the plans predicted. `now_ms` is when the answer began, which shows that the KV had arrived."""
        ctx, plan, tier = run.ctx, run.plan, run.ctx.identity.tier
        for reason, blocks in sum((p.skipped for p in run.plans), Counter[SkippedCopyReason]()).items():
            self._metrics.kv_blocks_skipped_copy.labels(reason=reason, tier=tier).inc(blocks)
        if plan.hop_type is HopType.COLOCATED_NO_HOP:
            self._dispatcher.decoding(ctx.request_id)
            self._count_prefill(run)
            return
        self._metrics.kv_blocks_transferred.labels(
            source_role=NodeRole.PREFILL, target_role=NodeRole.DECODE, tier=tier
        ).inc(plan.copied)
        if ctx.stream:
            step_ms = run.placement.predicted_decode_ms / run.placement.n_out_est
            self._metrics.kv_transfer_latency_ms.labels(
                source_node=plan.source_node, target_node=plan.target_node
            ).observe(max(0.0, now_ms - run.sent_mono_ms - step_ms))

    def _count_token(self, run: _Run, now_ms: float) -> None:
        ctx = run.ctx
        if run.first_token_mono_ms is None:
            run.first_token_mono_ms = now_ms
            self._metrics.ttft_ms.labels(
                traffic_class=ctx.traffic_class, tier=ctx.identity.tier, priority_class=run.decision.priority_class
            ).observe(now_ms - ctx.deadline.created_mono_ms)
        run.last_token_mono_ms = now_ms
        run.output_tokens += 1  # until vLLM reports the real number
        self._streams.token(ctx.request_id, now_ms)

    def _count_output(self, run: _Run) -> None:
        identity, n_out = run.ctx.identity, run.output_tokens
        if n_out:
            self._metrics.tenant_compute_tokens.labels(
                tenant_id=self._tenants.label(identity.tenant_id), tier=identity.tier, phase=NodeRole.DECODE
            ).inc(n_out)
        # An answer that came all at once says nothing about the time between two tokens.
        if run.first_token_mono_ms is not None and run.last_token_mono_ms > run.first_token_mono_ms and n_out >= 2:
            self._metrics.tpot_ms.labels(traffic_class=run.ctx.traffic_class, tier=identity.tier).observe(
                (run.last_token_mono_ms - run.first_token_mono_ms) / (n_out - 1)
            )

    def _count_outcome(self, run: _Run) -> None:
        ctx = run.ctx
        outcome, stage = RequestOutcome.COMPLETED, OutcomeStage.HOP
        if run.decision.degraded:
            outcome, stage = RequestOutcome.DEGRADED, OutcomeStage.ADMIT
        elif run.max_tokens < ctx.max_tokens:
            outcome = RequestOutcome.DEGRADED
        self._metrics.requests_outcome.labels(outcome=outcome, stage=stage, tier=ctx.identity.tier).inc()
        self._output_lengths.observe(ctx.workload_type, run.output_tokens)

    def _count_failure(self, run: _Run, failure: WorkerError) -> None:
        logger.warning(
            "worker_failed", extra={"node_id": failure.node_id, "status": failure.status, "error": failure.problem}
        )
        if failure.status == httpx.codes.BAD_REQUEST:  # the worker works, but the client's request is invalid
            return
        node_role = NodeRole.PREFILL if failure.node_id == run.plan.source_node else NodeRole.DECODE
        self._metrics.worker_failures.labels(node_role=node_role, tier=run.ctx.identity.tier).inc()

    def _count_abort(self, run: _Run, reason: TimeoutReason) -> None:
        tier = run.ctx.identity.tier
        status = {"status": 499} if reason is TimeoutReason.CLIENT_DISCONNECTED else {}
        logger.info(
            "request_aborted", extra={"request_id": run.ctx.request_id, "gate": run.gate, "reason": reason, **status}
        )
        self._metrics.timeout_work_prevented.labels(gate=run.gate, reason=reason, tier=tier).inc()
        if run.gate is TimeoutGate.PRE_DECODE_HOP:
            if run.prefilled:  # otherwise nobody knows how much was computed
                self._metrics.wasted_prefill_tokens.labels(tier=tier).inc(run.placement.n_compute)
            self._metrics.kv_blocks_skipped_copy.labels(reason=SkippedCopyReason.ABORTED_PRE_HOP, tier=tier).inc(
                run.plan.copied
            )
