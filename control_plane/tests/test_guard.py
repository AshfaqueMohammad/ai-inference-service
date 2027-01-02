"""Guard: payload validation, compute bucket, deadline and traffic class (CLAUDE.md Part 3 §4 `guard.py`)."""

from __future__ import annotations

import asyncio
import json
import logging
import traceback
from array import array
from collections.abc import Mapping, Sequence

import pytest
from fakeredis import FakeAsyncRedis, FakeServer
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from prometheus_client import CollectorRegistry
from pydantic import JsonValue

from control_plane.capabilities import guard
from control_plane.capabilities.admit import TenantKVLedger
from control_plane.capabilities.guard import (
    ChargeReceipt,
    TokenBucket,
    charge_compute,
    cost_units,
    parse_request,
    release_and_refund,
    retry_after_s,
    stamp,
    validate,
)
from control_plane.config import CPConfig, GuardConfig, RedisConfig
from control_plane.models import (
    BlockHash,
    ChatMessage,
    Rejection,
    ReleaseResult,
    RequestContext,
    TenantIdentity,
    Tier,
    Tokenizer,
    TrafficClass,
    WorkloadType,
)
from control_plane.state_store import BucketState, InMemoryStateStore, RedisStateStore, refill_and_charge
from control_plane.telemetry.collector import hash_blocks
from control_plane.telemetry.metrics import CPMetrics
from control_plane.tests.conftest import FakeBlockIndex, FakeClock, FakeTokenizer, FixedRandom, make_context

SECRET = "the launch code is 4711"
PAID = TenantIdentity(tenant_id="tenant-a", tier=Tier.PAID)
FREE = TenantIdentity(tenant_id="tenant-f", tier=Tier.FREE)


def body(**fields: object) -> bytes:
    return json.dumps(
        {"model": "qwen3.5-4b", "messages": [{"role": "user", "content": SECRET}], "stream": True, **fields}
    ).encode()


def raw_body(fields: str) -> bytes:
    """A valid body plus literal JSON members, for what `json.dumps` cannot write, such as duplicate keys."""
    return body()[:-1] + f", {fields}}}".encode()


def run(
    cfg: CPConfig,
    clock: FakeClock,
    raw: bytes,
    *,
    n_total: int = 1000,
    identity: TenantIdentity = PAID,
    index: FakeBlockIndex | None = None,
    tokenizer: Tokenizer | None = None,
    arrived_mono_ms: float | None = None,
) -> RequestContext:
    """Parse, validate and stamp a body the way the ingress does. It arrives now unless stated otherwise."""
    if arrived_mono_ms is None:
        arrived_mono_ms = clock.monotonic_ms()
    rng = FixedRandom(0.0)
    req = parse_request(raw, cfg, identity=identity, rng=rng)
    prompt = validate(req, cfg, identity=identity, tokenizer=tokenizer or FakeTokenizer(n_total), rng=rng)
    return stamp(
        req,
        prompt,
        cfg,
        request_id="req-1",
        identity=identity,
        index=index,
        clock=clock,
        arrived_mono_ms=arrived_mono_ms,
    )


def rejected(cfg: CPConfig, clock: FakeClock, raw: bytes, *, n_total: int = 1000) -> Rejection:
    with pytest.raises(Rejection) as caught:
        run(cfg, clock, raw, n_total=n_total)
    assert caught.value.stage == "guard"
    assert caught.value.http_status == 400
    return caught.value


def with_guard(cfg: CPConfig, **fields: object) -> CPConfig:
    """`cfg` with other guard settings, which must be valid ones."""
    return cfg.model_copy(update={"guard": GuardConfig.model_validate({**cfg.guard.model_dump(), **fields})})


# --------------------------------------------------------------------------- parsing


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"messages": "' + SECRET.encode(), "invalid request body (json_invalid)"),
        (b"\xff\xfe", "invalid request body (json_invalid)"),
        (b"[]", "invalid request body (model_type)"),
        (body(messages=[]), "invalid messages (too_short)"),
        (body(messages=[{"role": "user", "content": 5}]), "invalid messages.0.content (string_type)"),
        (body(max_tokens=0), "invalid max_tokens (greater_than_equal)"),
        (body(max_tokens=SECRET), "invalid max_tokens (int_parsing)"),
        (body(cp={"session_turn": 0}), "invalid cp.session_turn (greater_than_equal)"),
        (body(cp={"rag_chunk_offsets": [[5, 5]]}), "invalid cp.rag_chunk_offsets (value_error)"),
        (body(cp={"rag_chunk_offsets": [[-1, 5]]}), "invalid cp.rag_chunk_offsets (value_error)"),
        # The misspelled key is the client's text, so only its parent is named.
        (body(cp={SECRET: 1}), "invalid cp (extra_forbidden)"),
        (b"null", "invalid request body (model_type)"),
        (raw_body('"x": ' + "[" * 100_000), "invalid request body (json_invalid)"),
        (raw_body(r'"x": "\ud800"'), "invalid request body (json_invalid)"),  # half a surrogate pair
        (raw_body('"max_tokens": ' + "9" * 5000), "invalid request body (json_invalid)"),
        (raw_body('"max_tokens": 5.5'), "invalid max_tokens (int_from_float)"),
        (body(cp=None), "invalid cp (model_type)"),
        (body(cp={"session_turn": None}), "invalid cp.session_turn (int_type)"),
        # A NaN deadline would compare false against every gate and never expire.
        (raw_body('"cp": {"deadline_ms": NaN}'), "invalid request body (json_invalid)"),
        (body(cp={"deadline_ms": "nan"}), "invalid cp.deadline_ms (greater_than)"),
        (body(cp={"jct_budget_ms": "nan"}), "invalid cp.jct_budget_ms (greater_than)"),
        (raw_body('"x": ' + "[" * 100_000 + "]" * 100_000), "invalid request body (json_invalid)"),
        (body(reasoning_effort=SECRET), "invalid reasoning_effort (literal_error)"),
    ],
)
def test_unparsable_body_is_invalid_payload(cfg: CPConfig, clock: FakeClock, raw: bytes, message: str) -> None:
    rejection = rejected(cfg, clock, raw)
    assert rejection.reason == "invalid_payload"
    assert rejection.priority_class == "P2"  # Paid with the `cp` defaults: turn 1, no RAG (SI-044)
    assert rejection.workload_type == "chat"
    assert rejection.message == message


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1" + "0" * 400 + ".0"])
@pytest.mark.parametrize(
    "member",
    [
        '"temperature": %s',
        '"max_tokens": %s',
        '"stop": ["a", %s]',
        '"tools": [{"type": "function", "function": {"name": "f", "parameters": {"maximum": %s}}}]',
        '"cp": {"deadline_ms": %s}',
    ],
)
def test_numbers_that_json_does_not_have(cfg: CPConfig, clock: FakeClock, member: str, number: str) -> None:
    """Pydantic would let them pass in fields that it does not know, and no worker could be sent such a body."""
    rejection = rejected(cfg, clock, raw_body(member % number))
    assert (rejection.reason, rejection.message) == ("invalid_payload", "invalid request body (json_invalid)")


def test_largest_numbers_are_json(cfg: CPConfig, clock: FakeClock) -> None:
    raw = raw_body('"temperature": 1.7976931348623157e308, "seed": -9223372036854775808, "x": 1e-999')
    assert run(cfg, clock, raw).n_total == 1000


def test_unparsable_free_body_gets_the_free_default_class(cfg: CPConfig, clock: FakeClock) -> None:
    with pytest.raises(Rejection) as caught:
        run(cfg, clock, b"{", identity=FREE)
    assert (caught.value.priority_class, caught.value.tier) == ("P4", "free")


def test_body_size_limit(cfg: CPConfig, clock: FakeClock) -> None:
    """4 MiB = 4,194,304 bytes pass; one more byte is refused before the JSON is parsed (SI-045)."""
    largest = body().ljust(4_194_304)
    assert run(cfg, clock, largest).n_total == 1000
    for raw in (largest + b" ", b"{" * 4_194_305):  # the second is not JSON either, but size is checked first
        rejection = rejected(cfg, clock, raw)
        assert rejection.reason == "invalid_payload"
        assert rejection.message == "the request body is larger than 4194304 bytes"


class RefusingTokenizer:
    def encode_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[Mapping[str, JsonValue]],
        template_kwargs: Mapping[str, JsonValue],
    ) -> list[int]:
        raise ValueError(f"cannot render: {messages[0].content}")


@pytest.mark.parametrize(
    ("raw", "tokenizer"),
    [
        (b'{"messages": "' + SECRET.encode(), None),
        (body(max_tokens=SECRET), None),
        (body(cp={SECRET: SECRET}), None),
        (body(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": SECRET}]}]), None),
        (body(kv_transfer_params={"remote_bootstrap_addr": SECRET}), None),
        (body(chat_template_kwargs={SECRET: SECRET}), None),
        (body(max_tokens=131_072), None),
        (body(model=SECRET), None),
        (body(reasoning_effort=SECRET), None),
        (body(messages=[{"role": "assistant", "content": "x", "reasoning": {"type": SECRET}}]), None),
        (body(), RefusingTokenizer()),
    ],
)
def test_rejection_never_carries_prompt_text(
    cfg: CPConfig,
    clock: FakeClock,
    caplog: pytest.LogCaptureFixture,
    raw: bytes,
    tokenizer: Tokenizer | None,
) -> None:
    caplog.set_level(logging.DEBUG)
    with pytest.raises(Rejection) as caught:
        run(cfg, clock, raw, tokenizer=tokenizer)

    rejection = caught.value
    # Log processors may walk __context__ even when `from None` hides it, so nothing may be attached at all.
    assert rejection.__cause__ is None
    assert rejection.__context__ is None
    shown = [str(rejection), repr(rejection), str(vars(rejection)), *traceback.format_exception(rejection), caplog.text]
    assert not any(SECRET in text for text in shown)


def test_template_refusal_is_invalid_payload(cfg: CPConfig, clock: FakeClock) -> None:
    with pytest.raises(Rejection) as caught:
        run(cfg, clock, body(), tokenizer=RefusingTokenizer())
    assert caught.value.reason == "invalid_payload"
    assert caught.value.priority_class == "P2"


def test_rejection_after_parsing_is_classified(cfg: CPConfig, clock: FakeClock) -> None:
    raw = body(n=2, cp={"workload_type": "rag_agent", "rag_tokens": 10})
    with pytest.raises(Rejection) as caught:
        run(cfg, clock, raw, identity=FREE)
    assert caught.value.priority_class == "P5"  # Free, turn 1, rag_tokens > 0
    assert caught.value.tier == "free"
    assert caught.value.workload_type == "rag_agent"


odd_scalars = (
    st.none()
    | st.booleans()
    | st.integers(-2, 9000)
    | st.integers()
    | st.floats()
    | st.sampled_from(["5", "1e3", "nan"])
)
odd_values = (
    odd_scalars | st.lists(odd_scalars, max_size=3) | st.dictionaries(st.text(max_size=3), odd_scalars, max_size=2)
)


def mostly(valid: st.SearchStrategy[object]) -> st.SearchStrategy[object]:
    """Three valid values to one odd one, so that bodies with several fields still get past the parser."""
    return st.integers(0, 3).flatmap(lambda pick: valid if pick else odd_values)


odd_cp = st.fixed_dictionaries(
    {},
    optional={
        "session_turn": mostly(st.integers(1, 9)),
        "is_rag": mostly(st.booleans()),
        "rag_tokens": mostly(st.integers(0, 1001)),
        "rag_chunk_offsets": mostly(st.lists(st.tuples(st.integers(0, 500), st.integers(501, 1001)), max_size=1)),
        "tool_schema_offset": mostly(st.integers(0, 1000)),
        "deadline_ms": mostly(st.floats(1.0, 1e6)),
        "jct_budget_ms": mostly(st.floats(1.0, 1e6)),
        "traffic_class_hint": mostly(st.sampled_from([*TrafficClass, None])),
    },
)
odd_fields = st.fixed_dictionaries(
    {},
    optional={
        "max_tokens": mostly(st.integers(1, 9000)),
        "max_completion_tokens": mostly(st.integers(1, 9000)),
        "stream": mostly(st.booleans()),
        "n": mostly(st.sampled_from([1, None])),
        "tools": mostly(st.just([{"type": "function"}])),
        "chat_template_kwargs": mostly(st.just({"enable_thinking": True})),
        "reasoning_effort": mostly(st.sampled_from(["none", "high"])),
        "cp": odd_cp,
    },
)


@settings(derandomize=True, max_examples=150, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(fields=odd_fields)
def test_any_json_is_rejected_or_becomes_a_sound_context(
    cfg: CPConfig, clock: FakeClock, fields: dict[str, object]
) -> None:
    """Only `Rejection` may escape, and a context always satisfies SI-020, SI-039 and SI-041."""
    try:
        ctx = run(cfg, clock, body(**fields), n_total=1000)
    except Rejection as rejection:
        assert (rejection.stage, rejection.http_status) == ("guard", 400)
        return
    assert type(ctx.max_tokens) is int
    assert 1 <= ctx.max_tokens <= 130_072  # 131,072 - 1,000
    assert type(ctx.session_turn) is int
    assert ctx.session_turn >= 1
    assert 0 <= ctx.rag_tokens <= 1000
    assert all(0 <= start < end <= 1000 for start, end in ctx.rag_chunk_offsets)
    default_ms = {"interactive": 60_000.0, "rag_heavy": 120_000.0, "batch": 600_000.0}[ctx.traffic_class]
    assert 0.0 <= ctx.deadline.remaining_ms() <= default_ms
    assert ctx.jct_budget_ms is None or ctx.jct_budget_ms > 0


@pytest.mark.parametrize(
    "field",
    ["max_tokens", "max_completion_tokens", "tools", "chat_template_kwargs", "reasoning_effort", "cache_salt"],
)
def test_null_means_omitted(cfg: CPConfig, clock: FakeClock, field: str) -> None:
    assert run(cfg, clock, body(**{field: None})) == run(cfg, clock, body())


@pytest.mark.parametrize(
    "field", ["session_id", "agent_id", "tool_schema_offset", "deadline_ms", "jct_budget_ms", "traffic_class_hint"]
)
def test_null_metadata_means_omitted(cfg: CPConfig, clock: FakeClock, field: str) -> None:
    assert run(cfg, clock, body(cp={field: None})) == run(cfg, clock, body())


# --------------------------------------------------------------------------- refused fields


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 2},
        {"n": 0},
        {"n": "1"},
        {"use_beam_search": True},
        {"kv_transfer_params": {"do_remote_prefill": True, "remote_bootstrap_addr": "http://attacker:8998"}},
        {"kv_transfer_params": {}},
        {"ec_transfer_params": {"a": 1}},
        {"vllm_xargs": {"kv_transfer_params": "x"}},
        {"truncate_prompt_tokens": -1},
        {"chat_template": "{{ messages }}"},
        {"chat_template_kwargs": {"enable_thinking": True, "documents": []}},
        {"documents": [{"text": "x"}]},
        {"add_generation_prompt": False},
        {"continue_final_message": True},
        {"add_special_tokens": True},
        {"prompt_logprobs": 0},
        {"echo": True},
        {"cache_salt": "s"},
        {"priority": -1},
        {"stream_interval": 2},
        {"stream_interval": 1_000_000},
        {"model": "qwen3.5-4B"},
        {"reasoning_effort": "extreme"},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x"}}]}]},
        {"messages": [{"role": "user", "content": [{"type": ["text"], "text": "x"}]}]},
        {"messages": [{"role": "assistant", "content": "x", "reasoning": {"type": "prompt_embeds", "data": "x"}}]},
        {"messages": [{"role": "assistant", "content": "x", "reasoning_content": ["x"]}]},
    ],
)
def test_fields_that_defeat_the_guard_are_refused(cfg: CPConfig, clock: FakeClock, fields: dict[str, object]) -> None:
    assert rejected(cfg, clock, body(**fields)).reason == "invalid_payload"


@pytest.mark.parametrize(
    "fields",
    [
        {"n": 1, "use_beam_search": False, "echo": False, "priority": 0, "add_generation_prompt": True},
        {"n": None, "kv_transfer_params": None, "cache_salt": None, "chat_template_kwargs": None, "stream": None},
        {"temperature": 0.2, "stop": ["x"], "ignore_eos": True, "stream_options": {"include_usage": True}},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "x"}]}]},
        {"stream_interval": 1},
        {"messages": [{"role": "system", "content": [{"type": "text", "text": "x", "cache_control": {"a": "b"}}]}]},
        {"messages": [{"role": "assistant", "content": "x", "reasoning": "y", "reasoning_content": None}]},
    ],
)
def test_harmless_fields_pass(cfg: CPConfig, clock: FakeClock, fields: dict[str, object]) -> None:
    assert run(cfg, clock, body(**fields)).n_total == 1000


@pytest.mark.parametrize(
    "key",
    [
        # vLLM v0.34.0: MM_PARSER_MAP without its text types and tool_reference
        *("input_image", "image_url", "image_embeds", "image_pil", "input_audio", "audio_url"),
        *("audio_embeds", "video_url", "video_embeds", "prompt_embeds"),
        # tested by the model's chat template
        *("image", "video", "tool_reference"),
    ],
)
def test_text_part_with_a_media_key_is_refused(cfg: CPConfig, clock: FakeClock, key: str) -> None:
    """Such a part can be counted as a few image tokens and run as a long text, or the other way round."""
    for value in ("x", None):  # templates test for the key, not its value
        part = {"type": "text", "text": "long " * 1000, key: value}
        assert rejected(cfg, clock, body(messages=[{"role": "user", "content": [part]}])).reason == "invalid_payload"


@pytest.mark.parametrize("effort", ["none", "minimal", "low", "medium", "high", "xhigh", "max"])
def test_reasoning_efforts_vllm_accepts(cfg: CPConfig, clock: FakeClock, effort: str) -> None:
    assert run(cfg, clock, body(reasoning_effort=effort)).n_total == 1000


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({}, {}),
        ({"chat_template_kwargs": {"enable_thinking": True}}, {"enable_thinking": True}),
        # vLLM's build_chat_params: an effort turns thinking on unless it is "none" or the request says otherwise.
        ({"reasoning_effort": "high"}, {"enable_thinking": True, "reasoning_effort": "high"}),
        ({"reasoning_effort": "none"}, {"enable_thinking": False, "reasoning_effort": "none"}),
        (
            {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": False}},
            {"enable_thinking": False, "reasoning_effort": "high"},
        ),
        # merge_kwargs drops null and "auto", so the workers' default applies ...
        ({"chat_template_kwargs": {"enable_thinking": None}}, {}),
        ({"chat_template_kwargs": {"enable_thinking": "auto"}}, {}),
        # ... but the key was present, so the effort does not turn thinking on.
        ({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": None}}, {"reasoning_effort": "high"}),
    ],
)
def test_prompt_is_rendered_with_the_requests_template_kwargs(
    cfg: CPConfig, clock: FakeClock, fields: dict[str, object], expected: dict[str, object]
) -> None:
    tokenizer = FakeTokenizer(1000)
    run(cfg, clock, body(**fields), tokenizer=tokenizer)
    assert tokenizer.template_kwargs == [expected]


# --------------------------------------------------------------------------- context limit and output budget


@pytest.mark.parametrize(
    ("n_total", "fields", "max_tokens"),
    [
        (1000, {}, 1024),  # guard.default_max_tokens
        (130_048, {}, 1024),  # 131,072 - 1,024: the default just fits
        (130_049, {}, 1023),  # limited to the room left
        (131_071, {}, 1),
        (131_071, {"max_tokens": 1}, 1),
        (100_000, {"max_tokens": 31_072}, 31_072),
        (1000, {"max_tokens": 10, "max_completion_tokens": 20}, 20),
        (1000, {"max_tokens": 131_072, "max_completion_tokens": 20}, 20),
        (1000, {"max_tokens": 10, "max_completion_tokens": None}, 10),
    ],
)
def test_output_budget_within_context(
    cfg: CPConfig, clock: FakeClock, n_total: int, fields: dict[str, object], max_tokens: int
) -> None:
    assert run(cfg, clock, body(**fields), n_total=n_total).max_tokens == max_tokens


@pytest.mark.parametrize(
    ("fields", "max_tokens"),
    [
        # vLLM reads the same body with the same lenient pydantic rules, so the charge must follow them (SI-039).
        ('"max_tokens": 1e3', 1000),
        ('"max_tokens": "5"', 5),
        ('"max_tokens": true', 1),
        # The last of several duplicate keys counts, for the workers too.
        ('"max_tokens": 1, "max_tokens": 4000', 4000),
        ('"max_tokens": 4000, "max_tokens": 1', 1),
    ],
)
def test_output_budget_follows_json_coercion(cfg: CPConfig, clock: FakeClock, fields: str, max_tokens: int) -> None:
    assert run(cfg, clock, raw_body(fields)).max_tokens == max_tokens


def test_duplicate_key_cannot_hide_a_refused_field(cfg: CPConfig, clock: FakeClock) -> None:
    assert rejected(cfg, clock, raw_body('"n": 1, "n": 2')).reason == "invalid_payload"


@pytest.mark.parametrize(
    ("n_total", "fields"),
    [
        (131_072, {}),  # no room for one output token
        (131_072, {"max_tokens": 1}),
        (100_000, {"max_tokens": 31_073}),
        (1000, {"max_tokens": 20, "max_completion_tokens": 131_072}),
    ],
)
def test_context_limit_exceeded(cfg: CPConfig, clock: FakeClock, n_total: int, fields: dict[str, object]) -> None:
    rejection = rejected(cfg, clock, body(**fields), n_total=n_total)
    assert rejection.reason == "max_context_exceeded"
    assert rejection.priority_class == "P2"


def test_message_does_not_repeat_a_huge_client_number(cfg: CPConfig, clock: FakeClock) -> None:
    rejection = rejected(cfg, clock, raw_body('"max_tokens": ' + "9" * 4300))
    assert rejection.reason == "max_context_exceeded"
    assert rejection.message is not None
    assert len(rejection.message) < 200
    assert "999" not in rejection.message


def test_overlong_prompt_is_refused_before_hashing(
    cfg: CPConfig, clock: FakeClock, monkeypatch: pytest.MonkeyPatch
) -> None:
    hashed: list[int] = []

    def record(token_ids: Sequence[int], block_size: int) -> tuple[BlockHash, ...]:
        hashed.append(len(token_ids))
        return ()

    monkeypatch.setattr(guard, "hash_blocks", record)
    assert rejected(cfg, clock, body(), n_total=131_072).reason == "max_context_exceeded"
    assert hashed == []
    run(cfg, clock, body(), n_total=131_071)
    assert hashed == [131_071]


async def test_parsing_and_validation_can_run_in_a_thread(cfg: CPConfig) -> None:
    """Neither needs the event loop, and refusals come back as the same `Rejection`."""
    rng = FixedRandom(0.0)
    req = await asyncio.to_thread(parse_request, body(), cfg, identity=PAID, rng=rng)
    prompt = await asyncio.to_thread(validate, req, cfg, identity=PAID, tokenizer=FakeTokenizer(1152), rng=rng)
    assert (prompt.n_total, prompt.max_tokens, len(prompt.block_hashes)) == (1152, 1024, 2)
    with pytest.raises(Rejection):
        await asyncio.to_thread(validate, req, cfg, identity=PAID, tokenizer=RefusingTokenizer(), rng=rng)


# --------------------------------------------------------------------------- cp metadata


@pytest.mark.parametrize(
    "cp",
    [
        {"rag_chunk_offsets": [[0, 1000]]},
        {"rag_chunk_offsets": [[500, 1000], [0, 500]]},  # adjacent, and in relevance order
        {"rag_tokens": 1000},
        {"tool_schema_offset": 999},
    ],
)
def test_metadata_that_fits_the_prompt(cfg: CPConfig, clock: FakeClock, cp: dict[str, object]) -> None:
    ctx = run(cfg, clock, body(cp=cp), n_total=1000)
    assert [list(chunk) for chunk in ctx.rag_chunk_offsets] == cp.get("rag_chunk_offsets", [])


@pytest.mark.parametrize(
    "cp",
    [
        {"rag_chunk_offsets": [[0, 1001]]},
        {"rag_chunk_offsets": [[500, 900], [0, 501]]},
        {"rag_chunk_offsets": [[0, 900], [100, 200]]},
        {"rag_tokens": 1001},
        {"tool_schema_offset": 1000},
    ],
)
def test_metadata_that_does_not_fit_the_prompt(cfg: CPConfig, clock: FakeClock, cp: dict[str, object]) -> None:
    assert rejected(cfg, clock, body(cp=cp), n_total=1000).reason == "invalid_payload"


def test_number_of_chunks_is_limited(cfg: CPConfig, clock: FakeClock) -> None:
    """Truncating 131,070 one-token chunks would block the event loop for tens of milliseconds (SI-041)."""
    chunks = [[i, i + 1] for i in range(1025)]
    assert len(run(cfg, clock, body(cp={"rag_chunk_offsets": chunks[:1024]}), n_total=2000).rag_chunk_offsets) == 1024
    overlapping = [[0, 2000], *chunks[:1024]]  # the count is checked first, before the chunks are sorted
    for too_many in (chunks, overlapping):
        rejection = rejected(cfg, clock, body(cp={"rag_chunk_offsets": too_many}), n_total=2000)
        assert (rejection.reason, rejection.message) == (
            "invalid_payload",
            "cp.rag_chunk_offsets has more than 1024 chunks",
        )


@pytest.mark.parametrize("name", ["session_id", "agent_id"])
def test_ids_are_limited_in_length(cfg: CPConfig, clock: FakeClock, name: str) -> None:
    assert getattr(run(cfg, clock, body(cp={name: "x" * 256}), n_total=100), name) == "x" * 256
    rejection = rejected(cfg, clock, body(cp={name: "x" * 257}), n_total=100)
    assert (rejection.reason, rejection.message) == ("invalid_payload", f"cp.{name} is longer than 256 characters")


def test_session_id_is_not_shown(cfg: CPConfig, clock: FakeClock) -> None:
    assert "my-session" not in repr(run(cfg, clock, body(cp={"session_id": "my-session"}), n_total=100))


# --------------------------------------------------------------------------- traffic class and deadline


@pytest.mark.parametrize(
    ("n_total", "fields", "expected"),
    [
        (1000, {}, TrafficClass.INTERACTIVE),
        (1000, {"stream": False}, TrafficClass.BATCH),
        (1000, {"max_tokens": 4095}, TrafficClass.INTERACTIVE),
        (1000, {"max_tokens": 4096}, TrafficClass.BATCH),
        (1000, {"max_tokens": 1, "max_completion_tokens": 4096}, TrafficClass.BATCH),
        (5000, {"cp": {"is_rag": True, "rag_tokens": 4095}}, TrafficClass.INTERACTIVE),
        (5000, {"cp": {"is_rag": True, "rag_tokens": 4096}}, TrafficClass.RAG_HEAVY),
        (5000, {"cp": {"is_rag": False, "rag_tokens": 4096}}, TrafficClass.INTERACTIVE),
        (8191, {}, TrafficClass.INTERACTIVE),
        (8192, {}, TrafficClass.RAG_HEAVY),
        # SI-018 precedence: batch over rag_heavy
        (8192, {"max_tokens": 4096}, TrafficClass.BATCH),
        # SI-018: the client's hint can lower the class
        (1000, {"cp": {"traffic_class_hint": "rag_heavy"}}, TrafficClass.RAG_HEAVY),
        (1000, {"cp": {"traffic_class_hint": "batch"}}, TrafficClass.BATCH),
        (8192, {"cp": {"traffic_class_hint": "batch"}}, TrafficClass.BATCH),
        # ... and never raise it
        (8192, {"cp": {"traffic_class_hint": "interactive"}}, TrafficClass.RAG_HEAVY),
        (1000, {"stream": False, "cp": {"traffic_class_hint": "interactive"}}, TrafficClass.BATCH),
        (1000, {"stream": False, "cp": {"traffic_class_hint": "rag_heavy"}}, TrafficClass.BATCH),
    ],
)
def test_traffic_class(
    cfg: CPConfig, clock: FakeClock, n_total: int, fields: dict[str, object], expected: TrafficClass
) -> None:
    assert run(cfg, clock, body(**fields), n_total=n_total).traffic_class is expected


@pytest.mark.parametrize(
    ("header", "fields"),
    [
        (TrafficClass.BATCH, {"cp": {"traffic_class_hint": "interactive"}}),
        (TrafficClass.INTERACTIVE, {"cp": {"traffic_class_hint": "batch"}}),
        (TrafficClass.INTERACTIVE, {"stream": False}),  # only the gateway can raise a request above its rule
    ],
)
def test_gateway_header_is_final(
    cfg: CPConfig, clock: FakeClock, header: TrafficClass, fields: dict[str, object]
) -> None:
    identity = TenantIdentity(tenant_id="tenant-a", tier=Tier.PAID, traffic_class=header)
    assert run(cfg, clock, body(**fields), identity=identity).traffic_class is header


@pytest.mark.parametrize(
    ("fields", "budget_ms"),
    [
        ({}, 60_000.0),
        ({"cp": {"deadline_ms": 5000}}, 5000.0),
        ({"cp": {"deadline_ms": 60_001}}, 60_000.0),  # a request can only shorten the deadline
        ({"cp": {"traffic_class_hint": "rag_heavy"}}, 120_000.0),
        ({"cp": {"traffic_class_hint": "rag_heavy", "deadline_ms": 90_000}}, 90_000.0),
        ({"stream": False}, 600_000.0),
    ],
)
def test_deadline(cfg: CPConfig, clock: FakeClock, fields: dict[str, object], budget_ms: float) -> None:
    deadline = run(cfg, clock, body(**fields)).deadline
    assert deadline.created_mono_ms == 1_000_000.0
    assert deadline.deadline_mono_ms == 1_000_000.0 + budget_ms


def test_deadline_counts_from_arrival_not_from_the_end_of_tokenizing(cfg: CPConfig, clock: FakeClock) -> None:
    deadline = run(cfg, clock, body(), tokenizer=FakeTokenizer(1000, clock, takes_ms=250.0)).deadline
    assert deadline.created_mono_ms == 1_000_000.0
    assert deadline.remaining_ms() == 59_750.0


def test_ingress_can_state_an_earlier_arrival(cfg: CPConfig, clock: FakeClock) -> None:
    deadline = run(cfg, clock, body(), arrived_mono_ms=999_900.0).deadline
    assert (deadline.created_mono_ms, deadline.deadline_mono_ms) == (999_900.0, 1_059_900.0)


# --------------------------------------------------------------------------- block hashes and cached prefix


def test_hash_blocks_golden_values() -> None:
    """SHA-256(parent + little-endian uint32 ids), computed with `shasum`; equal in every process and on any host."""
    first = bytes.fromhex("e7ca17d6581d126af7e0c8574cdd8987ed93319969b54a5e2a272d585a38f3ea")
    second = bytes.fromhex("6543c58ce19bc5e7804aeff7135df59c31b788be1507c4d76185d1e7a383ac4b")
    assert hash_blocks([1, 2, 3, 70_000], 2) == (first, second)
    assert hash_blocks([3, 70_000], 2, parent=first) == (second,)


def test_hash_blocks_covers_full_blocks_only() -> None:
    assert [len(hash_blocks(range(n), 576)) for n in (0, 575, 576, 1151, 1152)] == [0, 0, 1, 1, 2]


def test_hash_blocks_gives_the_same_chain_in_one_call_or_two() -> None:
    """Prompts are hashed whole and `BlockStored` events in parts, so both must agree (SI-029)."""
    whole = hash_blocks(range(1729), 576)  # three blocks and one token
    first = hash_blocks(range(577), 576)
    assert len(first) == 1
    assert first + hash_blocks(range(576, 1729), 576, parent=first[-1]) == whole
    assert hash_blocks(range(576, 1152), 576) != whole[1:2]  # without `parent` it is a different chain


def test_hash_blocks_chains_from_the_start() -> None:
    a = hash_blocks([1, 2, 3, 4, 5, 6], 2)
    b = hash_blocks([1, 2, 9, 4, 5, 6], 2)
    assert a[0] == b[0]
    assert a[1] != b[1]
    assert a[2] != b[2]  # same tokens, different prefix


@pytest.mark.parametrize(("hit", "n_hit"), [(0, 0), (576, 576), (1152, 1152), (1728, 1152), (-1, 0)])
def test_cached_prefix_stays_within_the_prompt(cfg: CPConfig, clock: FakeClock, hit: int, n_hit: int) -> None:
    index = FakeBlockIndex(hit)
    ctx = run(cfg, clock, body(), n_total=1500, index=index)
    assert ctx.n_hit == n_hit
    assert len(ctx.block_hashes) == 2  # 1,500 tokens hold two full 576-token blocks
    assert index.lookups == [ctx.block_hashes]


@pytest.mark.parametrize(
    ("n_total", "n_hit"),
    [
        (575, 0),
        (576, 0),  # fully cached, but the last token is recomputed and hits end at a block boundary
        (577, 576),
        (1152, 576),
        (1153, 1152),
    ],
)
def test_last_token_is_never_a_hit(cfg: CPConfig, clock: FakeClock, n_total: int, n_hit: int) -> None:
    assert run(cfg, clock, body(), n_total=n_total, index=FakeBlockIndex(n_total)).n_hit == n_hit


@pytest.mark.parametrize(("n_total", "blocks"), [(575, 0), (576, 0), (577, 1), (1152, 1), (1153, 2)])
def test_only_reusable_blocks_are_looked_up(cfg: CPConfig, clock: FakeClock, n_total: int, blocks: int) -> None:
    """A hit on a later block, once cut back, could end where no state is saved (SI-022, SI-037)."""
    index = FakeBlockIndex(0)
    ctx = run(cfg, clock, body(), n_total=n_total, index=index)
    assert index.lookups == [ctx.block_hashes[:blocks]]


def test_unavailable_index_means_no_cached_prefix(cfg: CPConfig, clock: FakeClock) -> None:
    assert run(cfg, clock, body(), index=None).n_hit == 0


def test_token_ids_are_kept_only_with_rag_chunks(cfg: CPConfig, clock: FakeClock) -> None:
    """Admission needs them to rehash a shortened prompt (SI-048). They are prompt content, so they stay out of logs."""
    assert run(cfg, clock, body(cp={"is_rag": True, "rag_tokens": 500})).token_ids is None
    ctx = run(cfg, clock, body(cp={"rag_chunk_offsets": [[0, 500]]}))
    assert ctx.token_ids == array("I", range(1000))
    assert "token_ids" not in repr(ctx)
    assert "array" not in repr(ctx)


# --------------------------------------------------------------------------- compute bucket


@pytest.fixture
def small(cfg: CPConfig) -> CPConfig:
    """1,000 units of burst and 100 units/s for both tiers; 1,000 = 4 * 250 is the least a 250-token context allows."""
    return with_guard(
        cfg,
        max_model_len=250,
        bucket_capacity_units={Tier.PAID: 1000.0, Tier.FREE: 1000.0},
        bucket_refill_units_per_s={Tier.PAID: 100.0, Tier.FREE: 100.0},
    )


class Charger:
    """Charges requests against one bucket store."""

    def __init__(self, cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, u: float = 0.0) -> None:
        self.cfg = cfg
        self.clock = clock
        self.metrics = metrics
        self.rng = FixedRandom(u)
        self.bucket = TokenBucket(InMemoryStateStore(), cfg.guard)

    async def __call__(self, ctx: RequestContext) -> ChargeReceipt:
        return await charge_compute(
            ctx, self.cfg, bucket=self.bucket, clock=self.clock, rng=self.rng, metrics=self.metrics
        )

    async def refused(self, ctx: RequestContext) -> Rejection:
        with pytest.raises(Rejection) as caught:
            await self(ctx)
        return caught.value


def isolated(registry: CollectorRegistry, tier: str) -> float | None:
    return registry.get_sample_value("llm_cp_tenant_isolated_total", {"gate": "guard_compute_bucket", "tier": tier})


def test_cost_units(cfg: CPConfig) -> None:
    assert cost_units(424, 100, cfg.guard) == 824  # 424 + 4 * 100
    assert cost_units(0, 1, cfg.guard) == 4


async def test_bucket_exactly_emptied_then_refused(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics, registry: CollectorRegistry
) -> None:
    charge = Charger(small, clock, metrics)
    await charge(make_context(clock, n_total=600, max_tokens=100))  # 600 + 4 * 100 = 1,000: the whole bucket
    assert isolated(registry, "paid") in (None, 0.0)

    rejection = await charge.refused(make_context(clock, n_total=1, max_tokens=1))  # 5 units
    assert rejection.stage == "guard"
    assert rejection.reason == "tenant_compute_bucket_exhausted"
    assert rejection.http_status == 429
    assert rejection.priority_class == "P2"
    assert rejection.workload_type is WorkloadType.AGENT
    assert isolated(registry, "paid") == 1.0
    # main's handler counts the rejection itself; counting it here as well would double it.
    counted_by_main = {"llm_cp_requests_rejected_total", "llm_cp_requests_outcome_total"}
    assert not [s for family in registry.collect() for s in family.samples if s.name in counted_by_main]


async def test_cached_prefix_is_not_charged(small: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    charge = Charger(small, clock, metrics)
    await charge(make_context(clock, n_total=1176, n_hit=576, max_tokens=100))  # (1,176 - 576) + 400 = 1,000
    await charge.refused(make_context(clock, n_total=1, max_tokens=1))


async def test_refill_is_exact_and_refusals_are_free(small: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    charge = Charger(small, clock, metrics)
    full = make_context(clock, n_total=600, max_tokens=100)  # 1,000 units
    await charge(full)
    clock.advance(9999.0)  # 999.9 units
    await charge.refused(full)
    await charge.refused(full)
    clock.advance(1.0)  # 1,000 units after 10 s at 100 units/s
    await charge(full)


async def test_one_tenant_does_not_drain_another(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics, registry: CollectorRegistry
) -> None:
    charge = Charger(small, clock, metrics)
    noisy = make_context(clock, tenant_id="noisy", tier=Tier.FREE, n_total=600, max_tokens=100)
    quiet = make_context(clock, tenant_id="quiet", tier=Tier.FREE, n_total=600, max_tokens=100)
    await charge(noisy)
    await charge.refused(noisy)
    await charge(quiet)
    assert isolated(registry, "free") == 1.0


async def test_tiers_use_their_own_limits(cfg: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    """Free starts with 600,000 units and Paid with 2,000,000 (SI-034)."""
    charge = Charger(cfg, clock, metrics)
    for tier, requests in ((Tier.FREE, 3), (Tier.PAID, 10)):
        # 100,000 + 4 * 25,000 = 200,000 units
        ctx = make_context(clock, tenant_id=f"tenant-{tier}", tier=tier, n_total=100_000, max_tokens=25_000)
        for _ in range(requests):
            await charge(ctx)
        await charge.refused(ctx)


@pytest.mark.parametrize(("tier", "wait_s"), [(Tier.PAID, 1), (Tier.FREE, 10)])
async def test_tiers_refill_at_their_own_rate(
    cfg: CPConfig, clock: FakeClock, metrics: CPMetrics, tier: Tier, wait_s: int
) -> None:
    """10,000 units take 1 s at the Paid 10,000 units/s and 10 s at the Free 1,000 (SI-038)."""
    charge = Charger(cfg, clock, metrics)
    for _ in range(10 if tier is Tier.PAID else 3):  # 200,000 units each: empties the bucket
        await charge(make_context(clock, tier=tier, n_total=100_000, max_tokens=25_000))
    ten_thousand = make_context(clock, tier=tier, n_total=6_000, max_tokens=1_000)
    assert (await charge.refused(ten_thousand)).retry_after_s == wait_s
    clock.advance(wait_s * 1000.0 - 1.0)
    await charge.refused(ten_thousand)
    clock.advance(1.0)
    await charge(ten_thousand)


async def test_costliest_valid_request_fits_the_smallest_valid_bucket(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics
) -> None:
    """One prompt token and 249 output tokens fill a 250-token context: 1 + 4 * 249 = 997 of 1,000 units."""
    ctx = run(small, clock, body(max_tokens=249), n_total=1)
    charge = Charger(small, clock, metrics)
    await charge(ctx)
    assert (await charge.refused(ctx)).reason == "tenant_compute_bucket_exhausted"


async def test_cost_above_the_outage_share_is_told_to_wait_for_redis(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics, registry: CollectorRegistry
) -> None:
    """Two replicas enforce 500 units each, so 600 never pass and no refill time would be true (SI-042, SI-043)."""
    server = FakeServer()
    server.connected = False
    charge = Charger(small, clock, metrics)
    redis = FakeAsyncRedis(server=server)
    charge.bucket = TokenBucket(RedisStateStore(redis, RedisConfig(control_plane_replicas=2)), small.guard)
    rejection = await charge.refused(make_context(clock, n_total=200, max_tokens=100))
    assert (rejection.http_status, rejection.reason) == (429, "tenant_compute_bucket_exhausted")
    assert rejection.retry_after_s == 60
    assert isolated(registry, "paid") == 1.0
    await charge(make_context(clock, n_total=100, max_tokens=100))  # 500 units: the refusal was not charged


# --------------------------------------------------------------------------- refund (SI-046)


async def test_rejected_request_gets_its_whole_charge_back_once(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics
) -> None:
    charge = Charger(small, clock, metrics)
    ledger = TenantKVLedger(InMemoryStateStore(), clock=clock, metrics=metrics, label_top_n=50)
    ctx = make_context(clock, n_total=600, max_tokens=50)  # 600 + 4 * 50 = 800 of 1,000 units
    receipt = await charge(ctx)
    assert (receipt.tenant_id, receipt.tier, receipt.units) == ("tenant-a", "paid", 800)
    await ledger.reserve(ctx.identity, "req-1", 2378, lease_ms=1e6, cap_tokens=None, cluster_kv_tokens=823_680)
    await charge(make_context(clock, n_total=100, max_tokens=25))  # another request takes the other 200

    assert await release_and_refund(ctx, receipt, ledger=ledger, bucket=charge.bucket, clock=clock) == 2378
    assert await release_and_refund(ctx, receipt, ledger=ledger, bucket=charge.bucket, clock=clock) == 0
    assert await ledger.reserved_tokens("tenant-a") == 0
    await charge.refused(make_context(clock, n_total=601, max_tokens=50))  # 801 units: refunded once, not twice
    await charge(ctx)


async def test_request_that_reserved_nothing_is_refunded(small: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    """Admission refused it, so only the charge is undone."""
    charge = Charger(small, clock, metrics)
    ledger = TenantKVLedger(InMemoryStateStore(), clock=clock, metrics=metrics, label_top_n=50)
    full = make_context(clock, n_total=600, max_tokens=100)
    receipt = await charge(full)
    assert await release_and_refund(full, receipt, ledger=ledger, bucket=charge.bucket, clock=clock) == 0
    await charge(full)


async def test_refund_ignores_later_changes_to_the_request(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics
) -> None:
    """The units that were charged come back, not the cost of the degraded request."""
    charge = Charger(small, clock, metrics)
    receipt = await charge(make_context(clock, n_total=600, max_tokens=100))
    ledger = TenantKVLedger(InMemoryStateStore(), clock=clock, metrics=metrics, label_top_n=50)
    degraded = make_context(clock, n_total=10, max_tokens=1)
    await release_and_refund(degraded, receipt, ledger=ledger, bucket=charge.bucket, clock=clock)
    await charge(make_context(clock, n_total=600, max_tokens=100))


@pytest.mark.parametrize("error", [asyncio.CancelledError, RuntimeError])
async def test_refund_survives_a_failed_release(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics, error: type[BaseException]
) -> None:
    class FailingStore(InMemoryStateStore):
        async def release(self, tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult:
            raise error

    charge = Charger(small, clock, metrics)
    ledger = TenantKVLedger(FailingStore(), clock=clock, metrics=metrics, label_top_n=50)
    full = make_context(clock, n_total=600, max_tokens=100)
    receipt = await charge(full)
    with pytest.raises(error):
        await release_and_refund(full, receipt, ledger=ledger, bucket=charge.bucket, clock=clock)
    await charge(full)


async def test_concurrent_refunds_count_once(small: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    charge = Charger(small, clock, metrics)
    ledger = TenantKVLedger(InMemoryStateStore(), clock=clock, metrics=metrics, label_top_n=50)
    half = make_context(clock, n_total=100, max_tokens=100)  # 100 + 4 * 100 = 500 of 1,000 units
    receipt = await charge(half)
    await charge(half)
    undo = [release_and_refund(half, receipt, ledger=ledger, bucket=charge.bucket, clock=clock) for _ in range(5)]
    await asyncio.gather(*undo)
    await charge(half)
    await charge.refused(half)


async def test_refund_after_an_outage_goes_to_the_fallback_bucket(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics
) -> None:
    server = FakeServer()
    charge = Charger(small, clock, metrics)
    charge.bucket = TokenBucket(
        RedisStateStore(FakeAsyncRedis(server=server), RedisConfig(retry_interval_ms=0.0)), small.guard
    )
    full = make_context(clock, n_total=600, max_tokens=100)
    assert not (await charge(full)).charged_fallback  # Redis is empty now
    server.connected = False
    receipt = await charge(full)
    assert receipt.charged_fallback
    server.connected = True
    await charge.bucket.refund(receipt, clock.monotonic_ms())
    await charge.refused(full)
    server.connected = False
    await charge(full)


# --------------------------------------------------------------------------- Retry-After


@pytest.mark.parametrize(
    ("u", "expected"),
    [
        (0.0, 10),  # 1,000 units at 100 units/s
        (0.5, 13),  # 10 + 0.5 * (0.5 * 10) = 12.5
        (0.999, 15),
    ],
)
async def test_retry_after_is_jittered_above_the_refill_time(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics, u: float, expected: int
) -> None:
    charge = Charger(small, clock, metrics, u)
    full = make_context(clock, n_total=600, max_tokens=100)
    await charge(full)
    assert (await charge.refused(full)).retry_after_s == expected


async def test_waiting_for_retry_after_is_enough(small: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    charge = Charger(small, clock, metrics)
    await charge(make_context(clock, n_total=600, max_tokens=100))
    next_request = make_context(clock, n_total=333, max_tokens=10)  # 373 units: 3.73 s, advised as 4 s
    assert (await charge.refused(next_request)).retry_after_s == 4
    clock.advance(4000.0)
    await charge(next_request)


@settings(derandomize=True)
@given(
    limits=st.sampled_from([(2_000_000, 10_000), (600_000, 1_000)]),  # Paid and Free capacity and units/s (SI-034)
    left=st.integers(0, 600_000),
    short=st.integers(1, 600_000),
    u=st.floats(0.0, 1.0, exclude_max=True),
)
def test_retry_after_always_covers_the_refill(limits: tuple[int, int], left: int, short: int, u: float) -> None:
    """⌈wait + u·max(2, 0.5·wait)⌉ with wait = missing units / refill (SI-043), checked on whole numbers."""
    capacity, refill = limits
    cost = min(left + short, capacity)
    left = min(left, cost - 1)
    _, refusal = refill_and_charge(
        BucketState(tokens=left, updated_ms=0.0),
        cost_units=cost,
        capacity_units=capacity,
        refill_units_per_s=refill,
        now_ms=0.0,
    )
    header = retry_after_s(refusal.retry_after_ms / 1000.0, GuardConfig(), FixedRandom(u))
    assert type(header) is int
    assert header >= 1
    assert left + header * refill >= cost
    wait_s = (cost - left) / refill
    assert header <= wait_s + max(2.0, 0.5 * wait_s) + 1.01  # rounding up, to whole ms and then to whole seconds


async def test_bucket_that_never_refills(cfg: CPConfig, clock: FakeClock, metrics: CPMetrics) -> None:
    frozen = with_guard(
        cfg,
        max_model_len=250,
        bucket_capacity_units={Tier.PAID: 1000.0, Tier.FREE: 1000.0},
        bucket_refill_units_per_s={Tier.PAID: 0.0, Tier.FREE: 0.0},
    )
    charge = Charger(frozen, clock, metrics)
    full = make_context(clock, n_total=600, max_tokens=100)
    await charge(full)
    clock.advance(86_400_000.0)
    rejection = await charge.refused(full)
    assert (rejection.http_status, rejection.retry_after_s) == (429, 60)


@pytest.mark.parametrize(
    ("wait_s", "u", "expected"),
    [
        (0.001, 0.0, 1),
        (1.0, 0.0, 1),
        (1.0, 0.5, 2),  # the jitter range is at least 2 s
        (524.288, 0.0, 525),  # the costliest request against an empty Free bucket; not capped
        (float("inf"), 0.0, 60),
        (float("inf"), 0.5, 75),  # 60 + 0.5 * (0.5 * 60)
    ],
)
def test_retry_after_values(cfg: CPConfig, wait_s: float, u: float, expected: int) -> None:
    assert retry_after_s(wait_s, cfg.guard, FixedRandom(u)) == expected


def test_invalid_payload_carries_retry_after(cfg: CPConfig, clock: FakeClock) -> None:
    assert rejected(cfg, clock, b"{}").retry_after_s == 60
    assert rejected(cfg, clock, body(n=2)).retry_after_s == 60


async def test_refusal_during_an_outage_does_not_carry_the_redis_error(
    small: CPConfig, clock: FakeClock, metrics: CPMetrics
) -> None:
    """Each charge first fails in Redis. That error, with the host in it, must not become the context."""
    server = FakeServer()
    server.connected = False
    charge = Charger(small, clock, metrics)
    charge.bucket = TokenBucket(
        RedisStateStore(FakeAsyncRedis(server=server), RedisConfig(retry_interval_ms=0.0)), small.guard
    )
    full = make_context(clock, n_total=600, max_tokens=100)
    await charge(full)
    rejection = await charge.refused(full)
    assert rejection.http_status == 429
    assert (rejection.__cause__, rejection.__context__) == (None, None)
