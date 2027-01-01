"""Shared vs. unique token attribution at block granularity (CLAUDE.md Part 3 §1.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Histogram

from control_plane.config import PREFIX_REUSE_RATIO_BUCKETS
from control_plane.models import CacheStatus, CPExtension, RequestContext, TokenSegment


@dataclass(frozen=True, slots=True)
class TokenMetrics:
    prompt_tokens: Counter
    prefix_reuse_ratio: Histogram
    cache_drift_tokens: Counter


def build_token_metrics(registry: CollectorRegistry) -> TokenMetrics:
    """Declare the token attribution metrics. Called once per registry, by `build_metrics`."""
    return TokenMetrics(
        prompt_tokens=Counter(
            "llm_cp_prompt_tokens_total",
            "Prompt tokens by cache status and prompt segment.",
            ("agent_id", "tier", "status", "segment"),
            registry=registry,
        ),
        prefix_reuse_ratio=Histogram(
            "llm_cp_prefix_reuse_ratio",
            "Fraction of a request's prompt tokens served from a cache.",
            ("agent_id", "turn_type"),
            buckets=PREFIX_REUSE_RATIO_BUCKETS,
            registry=registry,
        ),
        # CLAUDE.md names no labels for this metric; these are SI-033.
        cache_drift_tokens=Counter(
            "llm_cp_cache_drift_tokens_total",
            "Absolute difference between predicted shared_hbm tokens and vllm:prefix_cache_hits_total.",
            ("node_id", "direction"),
            registry=registry,
        ),
    )


@dataclass(frozen=True, slots=True)
class MessageSpan:
    """Token range `[start, end)` of one chat message after the chat template is rendered."""

    role: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Segment:
    """One KV block and the prompt segment it is attributed to."""

    block_index: int
    kind: TokenSegment
    n_tokens: int


@dataclass(frozen=True, slots=True)
class Attribution:
    tokens: Mapping[tuple[CacheStatus, TokenSegment], int]
    reuse_ratio: float


def segment_blocks(messages: Sequence[MessageSpan], cp_meta: CPExtension, block_size: int) -> list[Segment]:
    """Map every KV block to a prompt segment using message roles, `rag_chunk_offsets` and `tool_schema_offset`."""
    raise NotImplementedError


def attribute(segments: Sequence[Segment], n_hbm: int, n_pool: int) -> Attribution:
    """Split segment tokens into shared_hbm, then shared_pool, then unique, in prefix order."""
    raise NotImplementedError


def record(metrics: TokenMetrics, ctx: RequestContext, attribution: Attribution) -> None:
    """Export one request's attribution with a bounded `agent_id` label."""
    raise NotImplementedError


def record_drift(metrics: TokenMetrics, node_id: str, predicted_hbm_tokens: int, observed_hit_tokens: int) -> None:
    """Export the gap between predicted HBM hits and the worker's own prefix-cache hit counter."""
    raise NotImplementedError
