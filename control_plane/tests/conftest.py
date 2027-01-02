"""Shared deterministic fixtures: no wall clock, no network, no global randomness or metrics registry."""

from __future__ import annotations

import asyncio
import os
import random
import time
from array import array
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from prometheus_client import CollectorRegistry
from pydantic import JsonValue

from control_plane.config import CPConfig
from control_plane.models import (
    BlockHash,
    ChatMessage,
    ClusterSnapshot,
    NodeRole,
    NodeTelemetry,
    RequestContext,
    RequestDeadline,
    TenantIdentity,
    Tier,
    TrafficClass,
    WorkerState,
    WorkloadType,
)
from control_plane.telemetry.collector import GlobalBlockIndex, hash_blocks
from control_plane.telemetry.metrics import CPMetrics, build_metrics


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
