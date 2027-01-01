"""Guard: payload validation, compute-weighted rate limits, deadline and traffic-class stamping.

CLAUDE.md Part 3 §4 `guard.py`; defaults SI-018, SI-020 and SI-022.
"""

from __future__ import annotations

from control_plane.config import CPConfig, GuardConfig
from control_plane.models import (
    BucketResult,
    ChatCompletionRequest,
    Clock,
    RequestContext,
    StateStore,
    TenantIdentity,
    Tier,
    Tokenizer,
    TrafficClass,
)
from control_plane.telemetry.collector import GlobalBlockIndex


def validate(
    req: ChatCompletionRequest,
    cfg: CPConfig,
    *,
    request_id: str,
    identity: TenantIdentity,
    tokenizer: Tokenizer,
    index: GlobalBlockIndex,
    clock: Clock,
) -> RequestContext:
    """Check the payload against `max_model_len` and stamp the deadline and traffic class.

    Raises `Rejection` with `invalid_payload` or `max_context_exceeded` (HTTP 400).
    """
    raise NotImplementedError


def tag_traffic_class(
    req: ChatCompletionRequest, identity: TenantIdentity, n_total: int, cfg: GuardConfig
) -> TrafficClass:
    """Apply the SI-018 precedence: trusted header or hint, then batch, rag_heavy, interactive."""
    raise NotImplementedError


def cost_units(n_compute_prefill: int, max_tokens: int, cfg: GuardConfig) -> int:
    """Return n_compute_prefill + 4 * max_tokens."""
    raise NotImplementedError


class TokenBucket:
    """Per-tenant bucket charged in effective GPU compute units, shared through the `StateStore`."""

    def __init__(self, store: StateStore, cfg: GuardConfig) -> None:
        self._store = store
        self._cfg = cfg

    async def try_consume(self, tenant_id: str, cost_units: int, now_ms: float, *, tier: Tier) -> BucketResult:
        """Charge the tenant. The caller rejects with `tenant_compute_bucket_exhausted` (HTTP 429) when refused."""
        raise NotImplementedError
