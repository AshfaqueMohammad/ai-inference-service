"""Shared deterministic fixtures: no wall clock, no network, no global randomness or metrics registry."""

from __future__ import annotations

import asyncio
import os
import random
from dataclasses import dataclass

import pytest
from prometheus_client import CollectorRegistry

from control_plane.config import CPConfig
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
