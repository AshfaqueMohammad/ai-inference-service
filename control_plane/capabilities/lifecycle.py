"""Stay vs. Leave: preemption guard, TTL and orphan sweeper, scaling advisor and scale-in.

CLAUDE.md Part 3 §4 `lifecycle.py`; inputs and gains follow SI-013 and SI-016.
"""

from __future__ import annotations

from dataclasses import dataclass

from control_plane.capabilities.hop import AtomicKVEvictor
from control_plane.capabilities.warm import WorkerRegistry
from control_plane.config import CPConfig
from control_plane.models import Clock, ClusterSnapshot, DisaggregatedPoolMetrics, MooncakeBackend, ScaleTarget
from control_plane.telemetry.collector import Collector
from control_plane.telemetry.metrics import CPMetrics


@dataclass(frozen=True, slots=True)
class ScalingDecision:
    prefill_pressure: float
    decode_pressure: float
    prefill_gain_ms: float
    decode_gain_ms: float
    target: ScaleTarget


def evaluate_disaggregated_scaling(
    pool_metrics: DisaggregatedPoolMetrics, cfg: CPConfig | None = None
) -> ScalingDecision:
    """Compute phase pressures, marginal SLO gains and the scaling target. Pure."""
    raise NotImplementedError


class LifecycleManager:
    """Background loops that decide whether workers, streams and cached blocks stay or leave."""

    def __init__(
        self,
        cfg: CPConfig,
        *,
        clock: Clock,
        metrics: CPMetrics,
        collector: Collector,
        registry: WorkerRegistry,
        evictor: AtomicKVEvictor,
        mooncake: MooncakeBackend,
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._metrics = metrics
        self._collector = collector
        self._registry = registry
        self._evictor = evictor
        self._mooncake = mooncake

    def guard_preemptions(self, snap: ClusterSnapshot) -> tuple[str, ...]:
        """Drain decode nodes that are preempting or above the KV limit, and return their node ids."""
        raise NotImplementedError

    async def sweep_expired(self) -> int:
        """Evict the blocks of expired pins, and return the number of purged blocks.

        Each run also renews the live pins with `MooncakeBackend.pin` and calls `AtomicKVEvictor.sweep` (SI-063).
        """
        raise NotImplementedError

    async def advise_scaling(self) -> ScalingDecision:
        """Evaluate both pools and export the pressure, gain and one-hot recommendation gauges."""
        raise NotImplementedError

    async def run(self) -> None:
        """Supervise every lifecycle loop until cancelled."""
        raise NotImplementedError
