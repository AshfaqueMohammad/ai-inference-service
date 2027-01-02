"""Shared deterministic fixtures: no wall clock, no network, no global randomness or metrics registry."""

from __future__ import annotations

import asyncio
import itertools
import math
import os
import random
import time
from array import array
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from prometheus_client import CollectorRegistry
from pydantic import JsonValue

from control_plane.capabilities.admit import AdmissionController, AdmitDecision, TenantKVLedger
from control_plane.capabilities.guard import TokenBucket, charge_compute, release_and_refund
from control_plane.capabilities.place import OutputLengths, Placement, Placer
from control_plane.capabilities.queue import Dispatcher
from control_plane.config import CPConfig
from control_plane.models import (
    BlockHash,
    CacheTier,
    ChatMessage,
    ClusterSnapshot,
    LinkTelemetry,
    NodeRole,
    NodeTelemetry,
    PoolStats,
    PriorityClass,
    Rejection,
    RemoveResult,
    RequestContext,
    RequestDeadline,
    TenantIdentity,
    Tier,
    TrafficClass,
    WorkerState,
    WorkloadType,
)
from control_plane.state_store import InMemoryStateStore
from control_plane.telemetry.collector import (
    POOL_NODE,
    GlobalBlockIndex,
    PairLoad,
    PendingRequests,
    PoolKey,
    hash_blocks,
)
from control_plane.telemetry.metrics import CPMetrics, build_metrics

LINK = LinkTelemetry(bandwidth_bps=1.25e9, congestion=0.2)  # 1e9 bytes/s are left


@dataclass
class FakeClock:
    """Manually advanced clock for single-task unit tests. Tier 1 tests use the fakes' SimClock instead."""

    now_ms: float = 1_000_000.0

    def monotonic_ms(self) -> float:
        return self.now_ms

    def advance(self, ms: float) -> None:
        self.now_ms += ms

    async def sleep_ms(self, ms: float) -> None:
        self.now_ms += ms
        await asyncio.sleep(0)


class SteppedClock(FakeClock):
    """A clock for several tasks: `sleep_ms` waits until `advance` has reached its time."""

    def __init__(self) -> None:
        super().__init__()
        self._sleepers: list[tuple[float, asyncio.Future[None]]] = []

    def advance(self, ms: float) -> None:
        super().advance(ms)
        for wakes_ms, sleeper in self._sleepers:
            if wakes_ms <= self.now_ms and not sleeper.done():
                sleeper.set_result(None)
        self._sleepers = [(wakes_ms, sleeper) for wakes_ms, sleeper in self._sleepers if not sleeper.done()]

    async def sleep_ms(self, ms: float) -> None:
        if ms <= 0:
            await asyncio.sleep(0)
            return
        sleeper = asyncio.get_running_loop().create_future()
        self._sleepers.append((self.now_ms + ms, sleeper))
        await sleeper


class FixedRandom(random.Random):
    """RNG whose `random()` always returns `value`, for pinning WRED draws and Retry-After jitter."""

    def __init__(self, value: float) -> None:
        super().__init__(0)
        self.value = value

    def random(self) -> float:
        return self.value


class FakeHTTPRequest:
    """Stands in for a Starlette request; reports a disconnect after `disconnect_after_calls` checks."""

    def __init__(self, disconnect_after_calls: int | None = None) -> None:
        self.calls = 0
        self.limit = disconnect_after_calls

    async def is_disconnected(self) -> bool:
        self.calls += 1
        return self.limit is not None and self.calls > self.limit


@dataclass
class FakeTokenizer:
    """Returns `n_tokens` distinct ids whatever the messages say, optionally taking `takes_ms` of fake time."""

    n_tokens: int
    clock: FakeClock | None = None
    takes_ms: float = 0.0
    template_kwargs: list[Mapping[str, JsonValue]] = field(default_factory=list)

    def encode_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[Mapping[str, JsonValue]],
        template_kwargs: Mapping[str, JsonValue],
    ) -> list[int]:
        self.template_kwargs.append(template_kwargs)
        if self.clock is not None:
            self.clock.advance(self.takes_ms)
        return list(range(self.n_tokens))


class FakeBlockIndex(GlobalBlockIndex):
    """Index whose best prefix on any prefill node or in the pool is `hit_tokens`."""

    def __init__(self, hit_tokens: int) -> None:
        self.hit_tokens = hit_tokens
        self.lookups: list[tuple[BlockHash, ...]] = []

    def longest_prefix_any_node(self, block_hashes: Sequence[BlockHash]) -> int:
        self.lookups.append(tuple(block_hashes))
        return self.hit_tokens


def make_context(
    clock: FakeClock,
    *,
    request_id: str = "req-1",
    tenant_id: str = "tenant-a",
    tier: Tier = Tier.PAID,
    session_id: str | None = None,
    session_turn: int = 1,
    is_rag: bool = False,
    rag_tokens: int = 0,
    rag_chunk_offsets: tuple[tuple[int, int], ...] = (),
    n_total: int = 1000,
    n_hit: int = 0,
    max_tokens: int = 100,
    jct_budget_ms: float | None = None,
) -> RequestContext:
    """A validated interactive request. With RAG chunks it also holds its prompt, the token ids 0, 1, 2, ..."""
    token_ids = array("I", range(n_total)) if rag_chunk_offsets else None
    return RequestContext(
        request_id=request_id,
        identity=TenantIdentity(tenant_id=tenant_id, tier=tier),
        traffic_class=TrafficClass.INTERACTIVE,
        workload_type=WorkloadType.AGENT,
        agent_id=None,
        session_id=session_id,
        session_turn=session_turn,
        is_rag=is_rag,
        rag_tokens=rag_tokens,
        rag_chunk_offsets=rag_chunk_offsets,
        n_total=n_total,
        n_hit=n_hit,
        max_tokens=max_tokens,
        block_hashes=hash_blocks(token_ids or (), 576),
        deadline=RequestDeadline.starting_now(clock, 60_000.0),
        jct_budget_ms=jct_budget_ms,
        stream=True,
        token_ids=token_ids,
    )


def make_node(
    node_id: str,
    role: NodeRole,
    *,
    state: WorkerState = WorkerState.WARM,
    kv: float = 0.5,
    sm: float = 0.5,
    hbm: float = 0.5,
    capacity: int = 823_680,
) -> NodeTelemetry:
    """An idle worker with the KV capacity of one A100 40GB: 1,430 blocks of 576 tokens."""
    return NodeTelemetry(
        node_id=node_id,
        role=role,
        state=state,
        kv_cache_usage=kv,
        running_seqs=0,
        waiting_seqs=0,
        preemptions_per_s=0.0,
        queued_prefill_tokens=0,
        sm_active=sm,
        dram_active=hbm,
        nic_congestion=0.0,
        kv_token_capacity=capacity,
        free_blocks=0,
        protected_ratio=0.0,
        pool_bandwidth_bps=1e9,
    )


def make_snapshot(*nodes: NodeTelemetry) -> ClusterSnapshot:
    return ClusterSnapshot(taken_mono_ms=0.0, nodes={node.node_id: node for node in nodes}, links={})


def prefill_node(node_id: str = "p0", **fields: Any) -> NodeTelemetry:
    """No queue, rho_SM 0.5, U_KV 0.4, room for any request here, and no bandwidth to the pool."""
    node = make_node(node_id, NodeRole.PREFILL, kv=0.4)
    return replace(node, **{"free_blocks": 100, "pool_bandwidth_bps": 0.0, **fields})


def decode_node(node_id: str = "d0", **fields: Any) -> NodeTelemetry:
    """Nothing running, rho_HBM 0.4, U_KV 0.5, and room for any request here."""
    return replace(make_node(node_id, NodeRole.DECODE, kv=0.5, hbm=0.4), **{"free_blocks": 100, **fields})


def cluster(*nodes: NodeTelemetry, links: Mapping[tuple[str, str], LinkTelemetry] | None = None) -> ClusterSnapshot:
    """Every prefill node reaches every decode node over `LINK`, unless `links` has another link for the pair."""
    prefill = [node.node_id for node in nodes if node.role is NodeRole.PREFILL]
    decode = [node.node_id for node in nodes if node.role is NodeRole.DECODE]
    return replace(make_snapshot(*nodes), links={(p, d): LINK for p in prefill for d in decode} | dict(links or {}))


class PrefixIndex(GlobalBlockIndex):
    """Index in which every node holds the first `tokens[node_id]` tokens of any prompt."""

    def __init__(self) -> None:
        self.tokens: dict[str, int] = {}
        self.lookups: list[tuple[str, CacheTier, tuple[BlockHash, ...]]] = []

    def longest_prefix(self, block_hashes: Sequence[BlockHash], node_id: str, tier: CacheTier) -> int:
        self.lookups.append((node_id, tier, tuple(block_hashes)))
        return min(self.tokens.get(node_id, 0), 576 * len(block_hashes))


class PoolIndex(PrefixIndex):
    """A `PrefixIndex` that really tracks the pool's blocks. Each has two keys: attention KV and recurrent state."""

    def __init__(self) -> None:
        super().__init__()
        self._pool: dict[BlockHash, set[PoolKey]] = {}

    @property
    def pool(self) -> set[BlockHash]:
        """The blocks of which the pool has at least one key."""
        return {*self._pool}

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
        assert (node_id, tier) == (POOL_NODE, CacheTier.POOL)
        for block, key in zip(block_hashes, keys, strict=True):
            self._pool.setdefault(block, set()).add(PoolKey(key, group_idx, is_state))

    def longest_prefix(self, block_hashes: Sequence[BlockHash], node_id: str, tier: CacheTier) -> int:
        if node_id != POOL_NODE:
            return super().longest_prefix(block_hashes, node_id, tier)
        complete = itertools.takewhile(lambda block: self._pool.get(block) == {*pool_keys_of(block)}, block_hashes)
        return 576 * len(list(complete))

    def pool_keys(self, block_hashes: Collection[BlockHash]) -> Mapping[BlockHash, tuple[PoolKey, ...]]:
        return {block: tuple(self._pool[block]) for block in block_hashes if block in self._pool}

    def purge(
        self, node_id: str, block_hashes: Collection[BlockHash], *, group_idx: int | None = None
    ) -> frozenset[BlockHash]:
        assert node_id == POOL_NODE
        return frozenset(block for block in {*block_hashes} if self._pool.pop(block, None))


def pool_keys_of(block: BlockHash) -> tuple[PoolKey, PoolKey]:
    """What `PoolIndex` tracks for a complete block."""
    return PoolKey(f"group:0@{block.hex()}", 0, False), PoolKey(f"group:1@{block.hex()}", 1, True)


def keys_of(*blocks: BlockHash) -> frozenset[str]:
    """The Mooncake keys of these blocks in `PoolIndex`."""
    return frozenset(pool_key.key for block in blocks for pool_key in pool_keys_of(block))


class FakeMooncake:
    """A pool that holds `stored`. Every call is recorded, and fails or hangs if it is in `broken` or `hanging`."""

    def __init__(self, index: PoolIndex) -> None:
        self.index = index
        self.stored: set[str] = set()
        self.leased: set[str] = set()
        self.broken: set[str] = set()
        self.hanging: set[str] = set()
        self.calls: list[tuple[str, frozenset[str]]] = []

    def store(self, *blocks: BlockHash) -> None:
        """Put blocks into the pool and into the index, as a prefill worker and its events do."""
        self.stored.update(keys_of(*blocks))
        for block in blocks:
            for key in pool_keys_of(block):
                self.index.add(
                    POOL_NODE, [block], CacheTier.POOL, group_idx=key.group_idx, is_state=key.is_state, keys=[key.key]
                )

    async def batch_exists(self, keys: Sequence[str]) -> list[bool]:
        await self._call("batch_exists", keys)
        return [key in self.stored for key in keys]

    async def pin(self, keys: Sequence[str], ttl_sec: float) -> None:
        assert ttl_sec == 60.0
        await self._call("pin", keys)

    async def unpin(self, keys: Sequence[str]) -> None:
        await self._call("unpin", keys)

    async def remove(self, keys: Sequence[str]) -> list[RemoveResult]:
        tracked = {pool_key.key for pool_keys in self.index._pool.values() for pool_key in pool_keys}
        assert not tracked.intersection(keys), "freed blocks that the index still shows"
        await self._call("remove", keys)
        results = []
        for key in keys:
            if key in self.leased:
                results.append(RemoveResult.LEASED)
            else:
                results.append(RemoveResult.REMOVED if key in self.stored else RemoveResult.ABSENT)
                self.stored.discard(key)
        return results

    async def stats(self) -> PoolStats:
        raise NotImplementedError

    async def _call(self, name: str, keys: Sequence[str]) -> None:
        self.calls.append((name, frozenset(keys)))
        await asyncio.sleep(0)
        if name in self.hanging:
            await asyncio.Event().wait()
        if name in self.broken:
            raise ConnectionError("the master is gone")


def admitted(ctx: RequestContext, pclass: PriorityClass = PriorityClass.P2, *, psi: float = 0.5) -> AdmitDecision:
    return AdmitDecision(
        ctx=ctx,
        priority_class=pclass,
        psi=psi,
        dropped_chunks=(),
        max_tokens_clamped=False,
        kv_tokens=ctx.n_total + ctx.max_tokens + 1728,
        tenant_cap_tokens=None,
    )


def prompt(clock: FakeClock, n_total: int = 4000, **fields: Any) -> RequestContext:
    """An interactive agent's prompt with the token ids 0, 1, 2, ... and at most 200 output tokens."""
    ctx = make_context(clock, **{"n_total": n_total, "max_tokens": 200, **fields})
    return replace(ctx, block_hashes=hash_blocks(range(n_total), 576))


def occupy(pending: PendingRequests, prefill: str, n_compute: int) -> str:
    """Dispatch a request with this many uncached tokens to a prefill node, and with no KV. Returns its id."""
    request_id = f"busy-{prefill}"
    pending.add(request_id, 0, expires_mono_ms=math.inf)
    pending.dispatch(request_id, PairLoad(prefill, "elsewhere", n_compute, 0, 0, 0, 0))
    return request_id


class Flow:
    """Every stage before hop over one in-memory store, in the order in which the ingress calls them."""

    def __init__(self, cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, index: GlobalBlockIndex) -> None:
        store, rng = InMemoryStateStore(), FixedRandom(0.0)
        self.cfg, self.clock, self.metrics, self.rng = cfg, clock, metrics, rng
        self.snap = cluster(prefill_node(), decode_node())
        self.yielding: frozenset[str] = frozenset()
        self.pending = PendingRequests(cfg.telemetry)
        self.bucket = TokenBucket(store, cfg.guard)
        self.ledger = TenantKVLedger(store, clock=clock, metrics=metrics, label_top_n=50)
        self.admission = AdmissionController(
            cfg,
            store=store,
            ledger=self.ledger,
            pending=self.pending,
            snapshot=lambda: self.snap,
            clock=clock,
            rng=rng,
            metrics=metrics,
        )
        self.placer = Placer(
            cfg,
            index=index,
            pending=self.pending,
            output_lengths=OutputLengths(cfg.place),
            rejections=self.admission.rejections,
            clock=clock,
            rng=rng,
            metrics=metrics,
        )
        self.dispatcher = Dispatcher(
            cfg,
            admission=self.admission,
            placer=self.placer,
            pending=self.pending,
            ledger=self.ledger,
            bucket=self.bucket,
            snapshot=lambda: self.snap,
            yielding_decode=lambda: self.yielding,
            clock=clock,
            rng=rng,
            metrics=metrics,
        )

    async def __call__(
        self, ctx: RequestContext, snap: ClusterSnapshot | None = None, http_req: FakeHTTPRequest | None = None
    ) -> Placement:
        """Run a request up to its dispatch, against `snap` from now on."""
        self.snap = snap or self.snap
        receipt = await charge_compute(
            ctx, self.cfg, bucket=self.bucket, clock=self.clock, rng=self.rng, metrics=self.metrics
        )
        try:
            decision = await self.admission.admit(ctx)
            placement = self.placer.place(decision, self.snap, tokens_ahead=self.dispatcher.tokens_ahead(decision.ctx))
            await self.admission.check_slack(decision, placement.predicted_e2e_ms)
            return await self.dispatcher.wait_turn(decision, placement, receipt, http_req or FakeHTTPRequest())
        except BaseException as failure:
            self.dispatcher.finished(ctx.request_id)
            if isinstance(failure, Rejection):
                await release_and_refund(ctx, receipt, ledger=self.ledger, bucket=self.bucket, clock=self.clock)
            else:
                await self.ledger.release(ctx.identity.tenant_id, ctx.request_id)
            raise

    def poll(self, **nodes: Mapping[str, Any]) -> None:
        """Take the next snapshot, with these fields of these nodes changed. The queue sees it at its next pump."""
        changed = {node_id: replace(self.snap.nodes[node_id], **fields) for node_id, fields in nodes.items()}
        self.snap = replace(
            self.snap, taken_mono_ms=self.snap.taken_mono_ms + 500.0, nodes={**self.snap.nodes, **changed}
        )

    async def held(self, tenant_id: str = "tenant-a", tier: Tier = Tier.PAID) -> tuple[int, float]:
        """The tenant's reserved KV tokens, and the units left in its bucket."""
        left = await self.bucket.try_consume(tenant_id, 0, self.clock.monotonic_ms(), tier=tier)
        return await self.ledger.reserved_tokens(tenant_id), left.tokens_left


def touched(registry: CollectorRegistry) -> dict[str, float]:
    """Every counter sample above zero, as `name{labels}`."""
    return {
        f"{s.name}{{{','.join(s.labels.values())}}}": s.value
        for family in registry.collect()
        for s in family.samples
        if family.type == "counter" and s.name.endswith("_total") and s.value
    }


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def rng() -> random.Random:
    return random.Random(0)


@pytest.fixture
def http_req() -> FakeHTTPRequest:
    return FakeHTTPRequest()


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


@pytest.fixture
def metrics(registry: CollectorRegistry) -> CPMetrics:
    return build_metrics(registry)


@pytest.fixture
def index() -> PrefixIndex:
    return PrefixIndex()


@pytest.fixture
def pending(cfg: CPConfig) -> PendingRequests:
    return PendingRequests(cfg.telemetry)


@pytest.fixture
def flow(cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, index: PrefixIndex) -> Flow:
    return Flow(cfg, clock, metrics, index)


@pytest.fixture
def server() -> FakeServer:
    return FakeServer()


@pytest.fixture
def redis(server: FakeServer, clock: FakeClock, monkeypatch: pytest.MonkeyPatch) -> FakeAsyncRedis:
    """fakeredis whose `TIME` and key expiry follow the FakeClock."""
    monkeypatch.setattr(time, "time", lambda: clock.now_ms / 1000.0)
    return FakeAsyncRedis(server=server)


@pytest.fixture
def cfg(monkeypatch: pytest.MonkeyPatch) -> CPConfig:
    """Production defaults, unaffected by `CP_*` variables in the developer's shell."""
    for name in list(os.environ):
        if name.startswith("CP_"):
            monkeypatch.delenv(name)
    return CPConfig(_env_file=None)
