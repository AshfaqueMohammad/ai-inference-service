"""Guard: payload validation, compute-weighted rate limits, deadline and traffic-class stamping.

CLAUDE.md Part 3 §4 `guard.py`; defaults SI-018, SI-020, SI-022 and SI-039 to SI-047. The ingress calls, in order:

1. `parse_request` and `validate`, in a worker thread: CPU-heavy, no shared state.
2. `stamp`, on the event loop: reads the block index and never refuses.
3. `charge_compute`, on the event loop: the tenant's compute bucket.

`release_and_refund` undoes the charge, and admission's KV reservation, when a later stage rejects the request.

Refusals are raised as `Rejection`, which the ingress handler counts; only the tenant-isolation counter is
incremented here. Their priority class is a label based on the turn the client claims: admission verifies it (SI-054).
"""

from __future__ import annotations

import math
import random
from array import array
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise

import msgspec
from pydantic import JsonValue, ValidationError

from control_plane.capabilities.admit import (
    TenantKVLedger,
    classify,
    longest_hit,
    priority_class,
    reusable_blocks,
)
from control_plane.config import (
    ALLOWED_TEMPLATE_KWARGS,
    MEDIA_CONTENT_PART_KEYS,
    REFUSED_REQUEST_FIELDS,
    TEXT_CONTENT_PART_TYPES,
    CPConfig,
    GuardConfig,
)
from control_plane.models import (
    BlockHash,
    BucketResult,
    ChatCompletionRequest,
    ChatMessage,
    Clock,
    CPExtension,
    GuardRejectReason,
    Rejection,
    RejectStage,
    RequestContext,
    RequestDeadline,
    StateStore,
    TenantIdentity,
    TenantIsolationGate,
    Tier,
    Tokenizer,
    TrafficClass,
)
from control_plane.telemetry.collector import GlobalBlockIndex, hash_blocks
from control_plane.telemetry.metrics import CPMetrics

_SCHEMA_FIELDS = frozenset(
    {*ChatCompletionRequest.model_fields, *ChatMessage.model_fields, *CPExtension.model_fields},
)

_HIGHEST_PRIORITY_FIRST = (TrafficClass.INTERACTIVE, TrafficClass.RAG_HEAVY, TrafficClass.BATCH)


@dataclass(frozen=True, slots=True)
class ValidatedPrompt:
    """What `validate` derived from the prompt: counts and hashes, never text."""

    n_total: int
    max_tokens: int
    block_hashes: tuple[BlockHash, ...]
    # Prompt content, so never log it. Kept only for requests with RAG chunks, which admission may drop (SI-048).
    token_ids: array[int] | None = field(default=None, repr=False, compare=False)


@dataclass(slots=True)
class ChargeReceipt:
    """One charge to a tenant's compute bucket, which can be refunded once (SI-046)."""

    tenant_id: str
    tier: Tier
    units: int
    charged_fallback: bool  # by the in-memory bucket that stands in for Redis (SI-042)
    refunded: bool = False


def parse_request(raw: bytes, cfg: CPConfig, *, identity: TenantIdentity, rng: random.Random) -> ChatCompletionRequest:
    """Parse the request body. Raises `Rejection(invalid_payload)` when it is too large or malformed.

    Pydantic accepts NaN and infinity in fields that the schema does not know, but httpx cannot send them to a worker.
    msgspec is as strict as the JSON standard.
    """
    if len(raw) > cfg.guard.max_body_bytes:
        problem = f"the request body is larger than {cfg.guard.max_body_bytes} bytes"
    else:
        try:
            msgspec.json.decode(raw)
            return ChatCompletionRequest.model_validate_json(raw)
        except (msgspec.MsgspecError, RecursionError):
            problem = "invalid request body (json_invalid)"
        except ValidationError as exc:
            problem = _describe(exc)
    # Raised outside the handler so that the pydantic error, which holds the prompt, is not its __context__.
    raise _invalid_request(
        GuardRejectReason.INVALID_PAYLOAD, problem, cp=CPExtension(), tier=identity.tier, cfg=cfg.guard, rng=rng
    )


def validate(
    req: ChatCompletionRequest, cfg: CPConfig, *, identity: TenantIdentity, tokenizer: Tokenizer, rng: random.Random
) -> ValidatedPrompt:
    """Check the fields, count the prompt against `max_model_len` and hash its blocks.

    Raises `Rejection` with `invalid_payload` or `max_context_exceeded` (HTTP 400).
    """

    def reject(reason: GuardRejectReason, message: str) -> Rejection:
        return _invalid_request(reason, message, cp=req.cp, tier=identity.tier, cfg=cfg.guard, rng=rng)

    problem = _unsupported_field(req, cfg.model.served_model_name)
    if problem is not None:
        raise reject(GuardRejectReason.INVALID_PAYLOAD, problem)

    token_ids: list[int] | None
    try:
        token_ids = tokenizer.encode_chat(req.messages, req.tools or (), template_overrides(req))
    except ValueError:
        token_ids = None
    if token_ids is None:  # outside the handler: the template error may quote the prompt
        raise reject(GuardRejectReason.INVALID_PAYLOAD, "the chat template refused the messages")

    n_total = len(token_ids)
    max_tokens = output_budget(req, n_total, cfg.guard)
    if max_tokens < 1 or n_total + max_tokens > cfg.guard.max_model_len:
        raise reject(
            GuardRejectReason.MAX_CONTEXT_EXCEEDED,
            f"the prompt has {n_total} tokens, which with the requested output exceeds the context limit of "
            f"{cfg.guard.max_model_len}",
        )
    problem = _metadata_problem(req.cp, n_total, cfg.guard)
    if problem is not None:
        raise reject(GuardRejectReason.INVALID_PAYLOAD, problem)

    return ValidatedPrompt(
        n_total=n_total,
        max_tokens=max_tokens,
        block_hashes=hash_blocks(token_ids, cfg.model.block_size_tokens),
        token_ids=array("I", token_ids) if req.cp.rag_chunk_offsets else None,
    )


def stamp(
    req: ChatCompletionRequest,
    prompt: ValidatedPrompt,
    cfg: CPConfig,
    *,
    request_id: str,
    identity: TenantIdentity,
    index: GlobalBlockIndex | None,
    clock: Clock,
    arrived_mono_ms: float,
) -> RequestContext:
    """Look up the cached prefix, and stamp the deadline and traffic class.

    `index` is None while the block index is unavailable; the request is then priced as fully uncached (SI-022).
    `arrived_mono_ms` is when the ingress received the request, before it read the body (SI-039).
    """
    cp, n_total = req.cp, prompt.n_total
    n_hit = 0
    if index is not None:
        block_size = cfg.model.block_size_tokens
        cached = index.longest_prefix_any_node(reusable_blocks(prompt.block_hashes, n_total, block_size))
        n_hit = max(0, min(cached, longest_hit(n_total, block_size)))

    traffic_class = tag_traffic_class(req, identity, n_total, cfg.guard)
    budget_ms = cfg.slo.default_deadline_ms[traffic_class]
    if cp.deadline_ms is not None:
        budget_ms = min(cp.deadline_ms, budget_ms)

    return RequestContext(
        request_id=request_id,
        identity=identity,
        traffic_class=traffic_class,
        workload_type=cp.workload_type,
        agent_id=cp.agent_id,
        session_id=cp.session_id,
        session_turn=cp.session_turn,
        is_rag=cp.is_rag,
        rag_tokens=cp.rag_tokens,
        rag_chunk_offsets=cp.rag_chunk_offsets,
        n_total=n_total,
        n_hit=n_hit,
        max_tokens=prompt.max_tokens,
        block_hashes=prompt.block_hashes,
        deadline=RequestDeadline(
            created_mono_ms=arrived_mono_ms, deadline_mono_ms=arrived_mono_ms + budget_ms, clock=clock
        ),
        jct_budget_ms=cp.jct_budget_ms,
        stream=bool(req.stream),
        token_ids=prompt.token_ids,
    )


async def charge_compute(
    ctx: RequestContext, cfg: CPConfig, *, bucket: TokenBucket, clock: Clock, rng: random.Random, metrics: CPMetrics
) -> ChargeReceipt:
    """Charge the tenant's compute bucket. Raises `Rejection(tenant_compute_bucket_exhausted)` (HTTP 429)."""
    tenant_id, tier = ctx.identity.tenant_id, ctx.identity.tier
    cost = cost_units(ctx.n_compute, ctx.max_tokens, cfg.guard)
    result = await bucket.try_consume(tenant_id, cost, clock.monotonic_ms(), tier=tier)
    if result.allowed:
        return ChargeReceipt(tenant_id, tier, units=cost, charged_fallback=result.charged_fallback)
    metrics.tenant_isolated.labels(gate=TenantIsolationGate.GUARD_COMPUTE_BUCKET, tier=tier).inc()
    raise Rejection(
        stage=RejectStage.GUARD,
        reason=GuardRejectReason.TENANT_COMPUTE_BUCKET_EXHAUSTED,
        http_status=429,
        priority_class=classify(ctx),
        retry_after_s=retry_after_s(result.retry_after_ms / 1000.0, cfg.guard, rng),
        tier=tier,
        workload_type=ctx.workload_type,
        message="the tenant's compute budget is exhausted",
    )


async def release_and_refund(
    ctx: RequestContext, receipt: ChargeReceipt, *, ledger: TenantKVLedger, bucket: TokenBucket, clock: Clock
) -> int:
    """Undo what a rejected request took: its KV reservation, if it has one, and its compute charge.

    For a rejection by any stage after the guard. A disconnect or deadline abort only calls `ledger.release`,
    because it keeps its charge (SI-046). Returns the KV tokens freed. Calling it again changes nothing.
    """
    try:
        return await ledger.release(ctx.identity.tenant_id, ctx.request_id)
    finally:  # also when the release is cancelled
        await bucket.refund(receipt, clock.monotonic_ms())


def tag_traffic_class(
    req: ChatCompletionRequest, identity: TenantIdentity, n_total: int, cfg: GuardConfig
) -> TrafficClass:
    """Return the gateway's class if it sent one, else the first SI-018 rule that matches.

    The client's hint can lower the class that the rules give, never raise it.
    """
    if identity.traffic_class is not None:
        return identity.traffic_class
    rag_heavy = req.cp.is_rag and req.cp.rag_tokens >= cfg.rag_heavy_min_rag_tokens
    if not req.stream or output_budget(req, n_total, cfg) >= cfg.batch_min_max_tokens:
        by_rule = TrafficClass.BATCH
    elif rag_heavy or n_total >= cfg.rag_heavy_min_prompt_tokens:
        by_rule = TrafficClass.RAG_HEAVY
    else:
        by_rule = TrafficClass.INTERACTIVE
    return max(by_rule, req.cp.traffic_class_hint or by_rule, key=_HIGHEST_PRIORITY_FIRST.index)


def output_budget(req: ChatCompletionRequest, n_total: int, cfg: GuardConfig) -> int:
    """Return the output tokens to charge and to send to the workers (SI-039).

    `max_completion_tokens` wins over `max_tokens`, as in vLLM. When both are omitted, this is the default,
    limited to the room left in the context; that is below 1 when the prompt fills the context.
    """
    if req.max_completion_tokens is not None:
        return req.max_completion_tokens
    if req.max_tokens is not None:
        return req.max_tokens
    return min(cfg.default_max_tokens, cfg.max_model_len - n_total)


def template_overrides(req: ChatCompletionRequest) -> dict[str, JsonValue]:
    """Return the chat-template variables this request sets, as vLLM's `build_chat_params` derives them (SI-030).

    vLLM ignores a value of null or "auto". It does so last, so such an `enable_thinking` still keeps
    `reasoning_effort` from turning thinking on.
    """
    overrides = dict(req.chat_template_kwargs or {})
    if req.reasoning_effort is not None:
        overrides.setdefault("enable_thinking", req.reasoning_effort != "none")
        overrides["reasoning_effort"] = req.reasoning_effort
    return {name: value for name, value in overrides.items() if value not in (None, "auto")}


def cost_units(n_compute_prefill: int, max_tokens: int, cfg: GuardConfig) -> int:
    """Return n_compute_prefill + 4 * max_tokens."""
    return n_compute_prefill + cfg.decode_cost_weight * max_tokens


def retry_after_s(wait_s: float, cfg: GuardConfig, rng: random.Random) -> int:
    """Return `wait_s` plus jitter in whole seconds, never less than `wait_s` (SI-043).

    An infinite wait means the same request can never pass; the header then carries a fixed delay.
    """
    if math.isinf(wait_s):
        wait_s = cfg.retry_after_unresolvable_s
    jitter_s = max(cfg.retry_jitter_min_s, cfg.retry_jitter_ratio * wait_s)
    return math.ceil(wait_s + rng.random() * jitter_s)


class TokenBucket:
    """Per-tenant bucket charged in effective GPU compute units, shared through the `StateStore`."""

    def __init__(self, store: StateStore, cfg: GuardConfig) -> None:
        self._store = store
        self._cfg = cfg

    async def try_consume(self, tenant_id: str, cost_units: int, now_ms: float, *, tier: Tier) -> BucketResult:
        """Charge the tenant. The caller rejects with `tenant_compute_bucket_exhausted` (HTTP 429) when refused."""
        return await self._store.try_consume(
            tenant_id,
            cost_units,
            self._cfg.bucket_capacity_units[tier],
            self._cfg.bucket_refill_units_per_s[tier],
            now_ms,
        )

    async def refund(self, receipt: ChargeReceipt, now_ms: float) -> None:
        """Give the charged units back to the bucket they came from, at most once."""
        if receipt.refunded:
            return
        receipt.refunded = True  # before the call: a lost reply must not lead to a second refund
        await self._store.refund(
            receipt.tenant_id,
            receipt.units,
            self._cfg.bucket_capacity_units[receipt.tier],
            now_ms,
            charged_fallback=receipt.charged_fallback,
        )


def _invalid_request(
    reason: GuardRejectReason, message: str, *, cp: CPExtension, tier: Tier, cfg: GuardConfig, rng: random.Random
) -> Rejection:
    """Build an HTTP 400. Waiting cannot fix the request, hence the infinite wait."""
    return Rejection(
        stage=RejectStage.GUARD,
        reason=reason,
        http_status=400,
        priority_class=priority_class(tier, session_turn=cp.session_turn, is_rag=cp.is_rag, rag_tokens=cp.rag_tokens),
        retry_after_s=retry_after_s(math.inf, cfg, rng),
        tier=tier,
        workload_type=cp.workload_type,
        message=message,
    )


def _describe(exc: ValidationError) -> str:
    """Name the first invalid field and the error type. Input values and client-chosen keys are left out."""
    error = exc.errors(include_url=False, include_context=False, include_input=False)[0]
    path: list[str] = []
    for part in error["loc"]:
        if isinstance(part, str) and part not in _SCHEMA_FIELDS:
            break
        path.append(str(part))
    return f"invalid {'.'.join(path) or 'request body'} ({error['type']})"


def _unsupported_field(req: ChatCompletionRequest, served_model_name: str) -> str | None:
    """Describe the first field that vLLM would refuse, or that would make it do uncounted work (SI-040)."""
    if req.model != served_model_name:
        return f"model must be {served_model_name}"
    extra = req.model_extra or {}
    for name, neutral in REFUSED_REQUEST_FIELDS.items():
        value = extra.get(name)
        if value is not None and value != neutral:
            return f"{name} is not supported"
    if not ALLOWED_TEMPLATE_KWARGS.issuperset(req.chat_template_kwargs or ()):
        return f"chat_template_kwargs may only set {', '.join(sorted(ALLOWED_TEMPLATE_KWARGS))}"
    for message in req.messages:
        if isinstance(message.content, list) and not all(_is_text(part) for part in message.content):
            return "message content must be text"
        extra = message.model_extra or {}
        if not all(isinstance(extra.get(name), str | None) for name in ("reasoning", "reasoning_content")):
            return "message reasoning must be text"
    return None


def _is_text(part: Mapping[str, JsonValue]) -> bool:
    part_type = part.get("type")
    return (
        isinstance(part_type, str) and part_type in TEXT_CONTENT_PART_TYPES and MEDIA_CONTENT_PART_KEYS.isdisjoint(part)
    )


def _metadata_problem(cp: CPExtension, n_total: int, cfg: GuardConfig) -> str | None:
    """Describe the first `cp` field that is too long or does not fit the prompt (SI-041)."""
    for name, value in (("session_id", cp.session_id), ("agent_id", cp.agent_id)):
        if value is not None and len(value) > cfg.max_id_chars:
            return f"cp.{name} is longer than {cfg.max_id_chars} characters"
    if len(cp.rag_chunk_offsets) > cfg.max_rag_chunks:
        return f"cp.rag_chunk_offsets has more than {cfg.max_rag_chunks} chunks"
    chunks = sorted(cp.rag_chunk_offsets)
    if any(end > next_start for (_, end), (next_start, _) in pairwise(chunks)):
        return "cp.rag_chunk_offsets overlap"
    if chunks and chunks[-1][1] > n_total:
        return f"cp.rag_chunk_offsets reach past the prompt of {n_total} tokens"
    if cp.rag_tokens > n_total:
        return f"cp.rag_tokens is larger than the prompt of {n_total} tokens"
    if cp.tool_schema_offset is not None and cp.tool_schema_offset >= n_total:
        return f"cp.tool_schema_offset is past the prompt of {n_total} tokens"
    return None
