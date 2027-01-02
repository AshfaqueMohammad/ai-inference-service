"""Declare Warm: worker states COLD -> LOADING -> WARM -> DRAINING and warm-up (CLAUDE.md Part 3 §4)."""

from __future__ import annotations

import httpx

from control_plane.config import CPConfig
from control_plane.models import Clock, NodeRole, WorkerEndpoint, WorkerState


class WorkerRegistry:
    """Single owner of worker state. Only WARM workers are candidates for placement."""

    def __init__(self, cfg: CPConfig, *, clock: Clock, client: httpx.AsyncClient) -> None:
        self._cfg = cfg
        self._clock = clock
        self._client = client

    def register(self, worker: WorkerEndpoint) -> None:
        """Add a discovered worker as COLD. Re-registering a known worker changes nothing."""
        raise NotImplementedError

    def deregister(self, node_id: str) -> None:
        raise NotImplementedError

    def state(self, node_id: str) -> WorkerState:
        raise NotImplementedError

    def endpoint(self, node_id: str) -> WorkerEndpoint:
        """Return where to reach a worker. Raises `WorkerError` if it is not registered any more."""
        raise NotImplementedError

    def engine_id(self, node_id: str) -> str:
        """Return the engine id of a prefill worker, which the decode request has to name.

        It comes from the worker's bootstrap `/query` and changes with every restart. Raises `WorkerError` while it is
        unknown.
        """
        raise NotImplementedError

    def mark_draining(self, node_id: str) -> None:
        """Stop new hops to a node (preStop, scale-in or preemption guard)."""
        raise NotImplementedError

    def candidates(self, role: NodeRole) -> tuple[WorkerEndpoint, ...]:
        """Return the WARM workers of a role, ordered by node id."""
        raise NotImplementedError

    def is_ready(self) -> bool:
        """True with at least one WARM prefill and one WARM decode worker. Backs `/readyz`."""
        raise NotImplementedError

    async def warm_up(self, node_id: str) -> None:
        """Send the warm-up prompts so CUDA graphs are captured before the worker takes traffic."""
        raise NotImplementedError

    async def probe_transfer(self, prefill_id: str, decode_id: str) -> bool:
        """Run one P->D request and return whether KV bytes moved.

        Only some mistakes in the connector contract make the request fail. Without `do_remote_prefill`, the decode
        worker silently computes the prompt itself, so look at the transferred bytes. If one of the other transfer
        fields is missing, the request hangs, so the probe needs a timeout (SI-066).
        """
        raise NotImplementedError

    async def run(self) -> None:
        """Discover workers and drive their state machines until cancelled."""
        raise NotImplementedError
