"""Shared deterministic fixtures: no wall clock, no network, no global randomness or metrics registry."""

from __future__ import annotations

import asyncio
import os
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import pytest
from prometheus_client import CollectorRegistry
from pydantic import JsonValue

from control_plane.config import CPConfig
from control_plane.models import (
    BlockHash,
    ChatMessage,
    RequestContext,
    RequestDeadline,
    TenantIdentity,
    Tier,
    TrafficClass,
    WorkloadType,
)
from control_plane.telemetry.collector import GlobalBlockIndex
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
    """Index whose best prefix on any node is `hit_tokens`."""

    def __init__(self, hit_tokens: int) -> None:
        self.hit_tokens = hit_tokens
        self.lookups: list[tuple[BlockHash, ...]] = []

    def longest_prefix_any_node(self, block_hashes: Sequence[BlockHash]) -> int:
        self.lookups.append(tuple(block_hashes))
        return self.hit_tokens


def make_context(
    clock: FakeClock,
    *,
    tenant_id: str = "tenant-a",
    tier: Tier = Tier.PAID,
    session_turn: int = 1,
    is_rag: bool = False,
    rag_tokens: int = 0,
    n_total: int = 1000,
    n_hit: int = 0,
    max_tokens: int = 100,
) -> RequestContext:
    """A validated interactive request."""
    return RequestContext(
        request_id="req-1",
        identity=TenantIdentity(tenant_id=tenant_id, tier=tier),
        traffic_class=TrafficClass.INTERACTIVE,
        workload_type=WorkloadType.AGENT,
        agent_id=None,
        session_id=None,
        session_turn=session_turn,
        is_rag=is_rag,
        rag_tokens=rag_tokens,
        rag_chunk_offsets=(),
        n_total=n_total,
        n_hit=n_hit,
        max_tokens=max_tokens,
        block_hashes=(),
        deadline=RequestDeadline.starting_now(clock, 60_000.0),
        jct_budget_ms=None,
        stream=True,
    )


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
def cfg(monkeypatch: pytest.MonkeyPatch) -> CPConfig:
    """Production defaults, unaffected by `CP_*` variables in the developer's shell."""
    for name in list(os.environ):
        if name.startswith("CP_"):
            monkeypatch.delenv(name)
    return CPConfig(_env_file=None)
