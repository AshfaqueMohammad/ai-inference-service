"""FastAPI ingress and lifecycle wiring (CLAUDE.md Part 3).

Every collaborator is injectable, so environments differ only in configuration and in what is passed
to `build_app`. Serve with `uvicorn --factory control_plane.main:create_app`.
"""

from __future__ import annotations

import asyncio
import random
import time

import httpx
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from control_plane.config import CPConfig
from control_plane.models import Clock, KVEventSource, MooncakeBackend, StateStore

# Headers set on every rejection by the single `Rejection` handler (CLAUDE.md Part 3 §1.3).
REJECT_STAGE_HEADER = "X-CP-Reject-Stage"
REJECT_REASON_HEADER = "X-CP-Reject-Reason"
PRIORITY_CLASS_HEADER = "X-CP-Priority-Class"
RETRY_AFTER_HEADER = "Retry-After"


class SystemClock:
    """Process clock used in production."""

    def monotonic_ms(self) -> float:
        return time.monotonic() * 1000.0

    async def sleep_ms(self, ms: float) -> None:
        await asyncio.sleep(ms / 1000.0)


def build_app(
    cfg: CPConfig,
    *,
    clock: Clock,
    registry: CollectorRegistry,
    rng: random.Random | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    kv_event_source: KVEventSource | None = None,
    mooncake: MooncakeBackend | None = None,
    state_store: StateStore | None = None,
) -> FastAPI:
    """Wire the capabilities into an app whose lifespan runs the background loops.

    Collaborators left as None are built from `cfg`.
    """
    raise NotImplementedError


def create_app() -> FastAPI:
    """Build the production app from `CP_*` environment variables."""
    return build_app(CPConfig(), clock=SystemClock(), registry=CollectorRegistry())
