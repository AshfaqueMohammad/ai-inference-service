"""Shared types: spec enumerations, I/O schemas, hot-path values and collaborator protocols.

Enum values equal the strings in CLAUDE.md, so members can be passed directly as Prometheus
label values. Pydantic is used only where data crosses a process boundary; everything on the
hot path is a frozen, slotted dataclass.
"""

from __future__ import annotations

from array import array
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal, Protocol, Self, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator

BlockHash: TypeAlias = bytes
"""Control-plane chained block hash over token ids (SI-029), independent of vLLM's own hash."""


# --------------------------------------------------------------------------- request enums


class Tier(StrEnum):
    PAID = "paid"
    FREE = "free"


class TrafficClass(StrEnum):
    INTERACTIVE = "interactive"
    RAG_HEAVY = "rag_heavy"
    BATCH = "batch"


class WorkloadType(StrEnum):
    CHAT = "chat"
    AGENT = "agent"
    RAG_AGENT = "rag_agent"


class PriorityClass(StrEnum):
    """Six-class taxonomy (CLAUDE.md Part 3 §3.1)."""

    P0 = "P0"  # Paid, active agent (turn >= 2)
    P1 = "P1"  # Paid, new RAG agent (turn == 1)
    P2 = "P2"  # Paid, new standard agent (turn == 1)
    P3 = "P3"  # Free, active agent (turn >= 2)
    P4 = "P4"  # Free, new standard agent (turn == 1)
    P5 = "P5"  # Free, new RAG agent (turn == 1)


# --------------------------------------------------------------------------- node and routing enums


class NodeRole(StrEnum):
    """Disaggregated role; also the value of the `role`, `node_role`, `pool` and `phase` labels."""

    PREFILL = "prefill"
    DECODE = "decode"


class WorkerState(StrEnum):
    COLD = "COLD"
    LOADING = "LOADING"
    WARM = "WARM"
    DRAINING = "DRAINING"


class CacheTier(StrEnum):
    """Where `GlobalBlockIndex` believes a block lives."""

    HBM = "hbm"
    POOL = "pool"


class HopType(StrEnum):
    PREFILL_TO_DECODE = "prefill_to_decode"
    PREFILL_QUEUE_MIGRATION = "prefill_queue_migration"
    COLOCATED_NO_HOP = "colocated_no_hop"


class ConcurrencyBottleneck(StrEnum):
    UNCONSTRAINED = "unconstrained"
    KV_HBM_CAPACITY = "kv_hbm_capacity"
    DECODE_HBM_BANDWIDTH = "decode_hbm_bandwidth"
    PREFILL_SM_COMPUTE = "prefill_sm_compute"
    INTERCONNECT_RDMA_BW = "interconnect_rdma_bw"
    POLICY_SLO_OR_FAIRNESS = "policy_slo_or_fairness"


class ScaleTarget(StrEnum):
    SCALE_PREFILL = "scale_prefill"
    SCALE_DECODE = "scale_decode"
    SCALE_BOTH = "scale_both"
    HOLD_OR_SCALE_IN = "hold_or_scale_in"


# --------------------------------------------------------------------------- rejection and outcome enums


class RejectStage(StrEnum):
    GUARD = "guard"
    ADMIT = "admit"
    PLACE = "place"
    QUEUE = "queue"


class GuardRejectReason(StrEnum):
    MAX_CONTEXT_EXCEEDED = "max_context_exceeded"
    TENANT_COMPUTE_BUCKET_EXHAUSTED = "tenant_compute_bucket_exhausted"
    INVALID_PAYLOAD = "invalid_payload"


class AdmitRejectReason(StrEnum):
    SHED_PRESSURE = "shed_pressure"
    SHED_TURN1_GATE = "shed_turn1_gate"
    SHED_SLO_SLACK = "shed_slo_slack"
    KV_CEILING_EXCEEDED = "kv_ceiling_exceeded"
    TENANT_KV_SHARE_EXCEEDED = "tenant_kv_share_exceeded"


class PlaceRejectReason(StrEnum):
    NO_WARM_WORKERS = "no_warm_workers"
    OOM_WATERMARK_EXCEEDED = "oom_watermark_exceeded"


class QueueRejectReason(StrEnum):
    QUEUE_FULL_LOW_RETENTION = "queue_full_low_retention"
    EVICTED_BY_HIGHER_RETENTION = "evicted_by_higher_retention"
    QUEUE_TTFT_DEADLINE_EXPIRED = "queue_ttft_deadline_expired"


RejectReason: TypeAlias = GuardRejectReason | AdmitRejectReason | PlaceRejectReason | QueueRejectReason


class RequestOutcome(StrEnum):
    COMPLETED = "completed"
    REJECTED = "rejected"
    DEGRADED = "degraded"


class OutcomeStage(StrEnum):
    """`stage` label of `llm_cp_requests_outcome_total`: a rejecting stage, or `hop` when served (SI-017)."""

    GUARD = "guard"
    ADMIT = "admit"
    PLACE = "place"
    QUEUE = "queue"
    HOP = "hop"


class TimeoutGate(StrEnum):
    ADMIT = "admit"
    QUEUE_EXIT = "queue_exit"
    PRE_DECODE_HOP = "pre_decode_hop"
    MID_DECODE_STREAM = "mid_decode_stream"


class TimeoutReason(StrEnum):
    CLIENT_DISCONNECTED = "client_disconnected"
    INSUFFICIENT_E2E_SLACK = "insufficient_e2e_slack"
    INSUFFICIENT_DECODE_SLACK = "insufficient_decode_slack"
    DEADLINE_EXPIRED = "deadline_expired"


# --------------------------------------------------------------------------- metric label enums


class TokenSegment(StrEnum):
    SYSTEM = "system"
    TOOLS = "tools"
    RAG = "rag"
    HISTORY = "history"
    NEW_TURN = "new_turn"


class CacheStatus(StrEnum):
    SHARED_HBM = "shared_hbm"
    SHARED_POOL = "shared_pool"
    UNIQUE = "unique"


class TurnType(StrEnum):
    TURN_1 = "turn_1"
    MULTI_TURN = "multi_turn"


class DriftDirection(StrEnum):
    """`direction` label of `llm_cp_cache_drift_tokens_total` (SI-033)."""

    OVER_PREDICTED = "over_predicted"
    UNDER_PREDICTED = "under_predicted"


class KVProtectionMechanism(StrEnum):
    TIERED_CEILING_BLOCK = "tiered_ceiling_block"
    MOONCAKE_INTER_TURN_PIN = "mooncake_inter_turn_pin"
    EVICTION_AVOIDED_ROUTING = "eviction_avoided_routing"
    PREEMPTION_GUARD_DRAIN = "preemption_guard_drain"


class FastTrackMechanism(StrEnum):
    QUEUE_HEAD_OF_LINE_BYPASS = "queue_head_of_line_bypass"
    PLACEMENT_FAST_LANE_RESERVE = "placement_fast_lane_reserve"
    DECODE_BURST_YIELD = "decode_burst_yield"


class TenantIsolationGate(StrEnum):
    GUARD_COMPUTE_BUCKET = "guard_compute_bucket"
    ADMIT_KV_SHARE_CAP = "admit_kv_share_cap"
    QUEUE_DRR_YIELD = "queue_drr_yield"


class SkippedCopyReason(StrEnum):
    ALREADY_RESIDENT_ON_DECODE = "already_resident_on_decode"
    LOCAL_MOONCAKE_ZERO_COPY = "local_mooncake_zero_copy"
    COLOCATED_LOCAL_EXECUTION = "colocated_local_execution"
    ABORTED_PRE_HOP = "aborted_pre_hop"


class EvictionLayer(StrEnum):
    VLLM_HBM_LRU = "vllm_hbm_lru"
    MOONCAKE_POOL = "mooncake_pool"
    PREEMPTION_ABORT = "preemption_abort"


class EvictionReason(StrEnum):
    CAPACITY_LRU = "capacity_lru"
    SESSION_COMPLETED = "session_completed"
    HOP_ABORTED = "hop_aborted"
    TTL_EXPIRED = "ttl_expired"
    HBM_PRESSURE_EVICTION = "hbm_pressure_eviction"


class GhostType(StrEnum):
    STALE_CACHE_ROUTE = "stale_cache_route"
    ORPHANED_KV_BLOCK = "orphaned_kv_block"
    LEAKED_TENANT_QUOTA = "leaked_tenant_quota"
    ABANDONED_SESSION_PIN = "abandoned_session_pin"


# --------------------------------------------------------------------------- I/O schemas


class WorkerEndpoint(BaseModel):
    """One vLLM worker as produced by either discovery mode (SI-031)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    node_id: str = Field(min_length=1)
    role: NodeRole
    url: str
    bootstrap_url: str
    kv_events: str
    kv_replay: str
    dcgm_url: str


class CPExtension(BaseModel):
    """The `cp` request-body extension (SI-019); always removed before forwarding to vLLM.

    Unknown keys are refused so that a misspelled field fails loudly instead of silently
    disabling truncation, pinning or deadlines.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str | None = None
    session_turn: int = Field(default=1, ge=1)
    agent_id: str | None = None
    workload_type: WorkloadType = WorkloadType.CHAT
    is_rag: bool = False
    rag_tokens: int = Field(default=0, ge=0)
    rag_chunk_offsets: tuple[tuple[int, int], ...] = Field(
        default=(), description="[start, end) token offsets in descending relevance (SI-011)."
    )
    tool_schema_offset: int | None = Field(default=None, ge=0)
    deadline_ms: float | None = Field(default=None, gt=0)
    jct_budget_ms: float | None = Field(default=None, gt=0)
    traffic_class_hint: TrafficClass | None = None

    @field_validator("rag_chunk_offsets")
    @classmethod
    def _offsets_are_half_open_ranges(cls, value: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        for start, end in value:
            if not 0 <= start < end:
                raise ValueError(f"rag_chunk_offsets entries must satisfy 0 <= start < end, got [{start}, {end})")
        return value


class ChatMessage(BaseModel):
    """OpenAI chat message. Unknown fields pass through to vLLM unchanged."""

    model_config = ConfigDict(extra="allow")

    role: str
    content: str | list[dict[str, JsonValue]] | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI chat-completions body plus the `cp` extension. Unknown fields pass through to vLLM unchanged."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool | None = False
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    tools: list[dict[str, JsonValue]] | None = None
    chat_template_kwargs: dict[str, JsonValue] | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"] | None = None
    cp: CPExtension = Field(default_factory=CPExtension)


# --------------------------------------------------------------------------- telemetry values


@dataclass(frozen=True, slots=True)
class NodeTelemetry:
    """Smoothed state of one worker. Utilizations are in [0, 1]; units follow SI-003."""

    node_id: str
    role: NodeRole
    state: WorkerState
    kv_cache_usage: float  # U_KV, vllm:kv_cache_usage_perc
    running_seqs: int  # |B_decode| on decode nodes, vllm:num_requests_running
    waiting_seqs: int  # vllm:num_requests_waiting
    preemptions_per_s: float  # rate of vllm:num_preemptions_total
    queued_prefill_tokens: int  # Q_tokens, from `PendingRequests`
    sm_active: float  # rho_SM, DCGM_FI_PROF_SM_ACTIVE
    dram_active: float  # rho_HBM, DCGM_FI_PROF_DRAM_ACTIVE
    nic_congestion: float
    kv_token_capacity: int  # re-read whenever the worker becomes WARM
    free_blocks: int  # B_free: blocks that hold no KV at all. vLLM's own free count includes cached ones (SI-005)
    protected_ratio: float  # R_prot: protected P0/P1 blocks over occupied blocks, in use or cached (SI-005)
    pool_bandwidth_bps: float  # B_pool->P_i, bytes/s. 0 on a worker that does not look up the pool (SI-002)


@dataclass(frozen=True, slots=True)
class LinkTelemetry:
    """One (prefill, decode) link."""

    bandwidth_bps: float  # B_RDMA(P_i -> D_j), bytes/s
    congestion: float  # rho_net(P_i, D_j)


@dataclass(frozen=True, slots=True)
class ClusterSnapshot:
    """Immutable view swapped in atomically by the collector on every poll."""

    taken_mono_ms: float
    nodes: Mapping[str, NodeTelemetry]
    links: Mapping[tuple[str, str], LinkTelemetry]  # keyed by (prefill node_id, decode node_id)


@dataclass(frozen=True, slots=True)
class NodeConcurrencySnapshot:
    """Input of `classify_gpu_concurrency_limiter` (CLAUDE.md Part 3 §1.1)."""

    node_id: str
    role: NodeRole
    running_seqs: int
    waiting_seqs: int
    kv_cache_usage: float
    sm_active: float
    dram_active: float
    nic_congestion: float
    avg_tokens_per_seq: float
    total_kv_token_capacity: int
    policy_throttled_recently: bool


@dataclass(frozen=True, slots=True)
class DisaggregatedPoolMetrics:
    """Input of `evaluate_disaggregated_scaling` (CLAUDE.md Part 3 §4); aggregation follows SI-016."""

    prefill_warm_replicas: int
    prefill_sm_active: float
    prefill_kv_usage: float
    prefill_queued_tokens: int
    prefill_shed_per_s: float
    p99_ttft_ms: float
    decode_warm_replicas: int
    decode_dram_active: float
    decode_kv_usage: float
    decode_preemptions_per_s: float
    decode_shed_per_s: float
    p99_tpot_ms: float


# --------------------------------------------------------------------------- collaborator protocols


class Clock(Protocol):
    """The only source of time in decision code."""

    def monotonic_ms(self) -> float: ...

    async def sleep_ms(self, ms: float) -> None: ...


class DisconnectProbe(Protocol):
    """The part of `starlette.requests.Request` that the deadline gates need."""

    async def is_disconnected(self) -> bool: ...


class Tokenizer(Protocol):
    """Renders the chat template and tokenizes; must match the workers' tokenizer (SI-030)."""

    def encode_chat(
        self,
        messages: Sequence[ChatMessage],
        tools: Sequence[Mapping[str, JsonValue]],
        template_kwargs: Mapping[str, JsonValue],
    ) -> list[int]:
        """Return the prompt's token ids. `template_kwargs` are the request's overrides of the workers' defaults.

        Called from a worker thread. vLLM rewrites messages and tools before it renders them, and an
        implementation has to do the same or its counts and block hashes will differ. SI-030 lists the steps.

        Every failure to render must surface as `ValueError`, including Jinja's `TemplateError`. Guard catches
        nothing else, and any other exception would carry the prompt into logs.
        """
        ...


@dataclass(frozen=True, slots=True)
class BucketResult:
    allowed: bool
    tokens_left: float
    retry_after_ms: float  # until the same charge would pass; 0 when allowed, inf when it never will
    charged_fallback: bool = False  # the units came from the in-memory bucket that stands in for Redis (SI-042)


@dataclass(frozen=True, slots=True)
class ReservationResult:
    accepted: bool
    tenant_total_tokens: int


@dataclass(frozen=True, slots=True)
class ReleaseResult:
    freed_tokens: int  # 0 when the reservation was already released or its lease had ended
    tenant_total_tokens: int


class StateStore(Protocol):
    """Control-plane state shared between replicas (Redis in production).

    Redis reads time from its own server clock. `now_ms` is for the in-memory side, and for when to try an
    unreachable Redis again (SI-042, SI-051).
    """

    async def try_consume(
        self, tenant_id: str, cost_units: float, capacity_units: float, refill_units_per_s: float, now_ms: float
    ) -> BucketResult:
        """Refill, then charge. A refused request is not charged."""
        ...

    async def refund(
        self, tenant_id: str, cost_units: float, capacity_units: float, now_ms: float, *, charged_fallback: bool
    ) -> None:
        """Return units to the bucket that `try_consume` charged, never above its capacity (SI-046).

        Not idempotent. Units are lost, and logged, when that bucket is in Redis and Redis is unreachable.
        """
        ...

    async def reserve(
        self, tenant_id: str, request_id: str, tokens: int, lease_ms: float, cap_tokens: int | None, now_ms: float
    ) -> ReservationResult:
        """Reserve KV tokens until the lease ends, unless the tenant's total would exceed `cap_tokens`.

        A request that already holds a reservation keeps it unchanged and is accepted. Request ids must therefore
        be generated by the control plane, never taken from a client.
        """
        ...

    async def release(self, tenant_id: str, request_id: str, now_ms: float) -> ReleaseResult: ...

    async def renew(self, tenant_id: str, request_id: str, lease_ms: float, now_ms: float) -> bool:
        """Extend a reservation's lease, never shorten it. Returns False when there is no reservation any more."""
        ...

    async def reserved_tokens(self, tenant_id: str, now_ms: float) -> int:
        """Return the sum of the tenant's active reservations."""
        ...

    async def record_session(self, tenant_id: str, session_id: str, ttl_sec: int, now_ms: float) -> None:
        """Remember for `ttl_sec` that a turn of the tenant's session was admitted (SI-054)."""
        ...

    async def session_known(self, tenant_id: str, session_id: str, now_ms: float) -> bool:
        """Return whether a turn of the tenant's session is recorded. False when that cannot be found out."""
        ...


@dataclass(frozen=True, slots=True)
class PoolStats:
    keys: int
    bytes: int
    pinned_keys: int
    capacity_bytes: int


class RemoveResult(StrEnum):
    """What `MooncakeBackend.remove` did with a key."""

    REMOVED = "removed"
    ABSENT = "absent"
    LEASED = "leased"  # still there: somebody may be reading it


class MooncakeBackend(Protocol):
    """The only operations the control plane performs on the Mooncake pool (SI-032).

    A call that fails raises, and one that gets no reply has to fail after a short time: hop waits for `pin` and
    `unpin` before it ends a response.
    """

    async def batch_exists(self, keys: Sequence[str]) -> list[bool]:
        """Look the keys up without extending their leases, or blocks nobody wants could never be removed (SI-028)."""
        ...

    async def pin(self, keys: Sequence[str], ttl_sec: float) -> None:
        """Keep the keys from being evicted.

        The store may protect them for less than `ttl_sec`: Mooncake v0.3.14 only has a read lease of 10 s. The sweeper
        therefore repeats the call until the session's pin expires (SI-028).
        """
        ...

    async def unpin(self, keys: Sequence[str]) -> None: ...

    async def remove(self, keys: Sequence[str]) -> list[RemoveResult]:
        """Free the keys, except leased ones, and return what happened to each, in order."""
        ...

    async def stats(self) -> PoolStats: ...


@dataclass(frozen=True, slots=True)
class KVEventFrame:
    """One undecoded vLLM KV-event message: topic, 8-byte big-endian sequence, msgpack `KVEventBatch`."""

    topic: bytes
    seq: bytes
    payload: bytes


class KVEventSource(Protocol):
    """Transport for vLLM KV events. Frames stay undecoded so every transport exercises the same decoder."""

    def subscribe(self, worker: WorkerEndpoint) -> AsyncIterator[KVEventFrame]: ...

    def replay(self, worker: WorkerEndpoint, start_seq: int) -> AsyncIterator[KVEventFrame]: ...


# --------------------------------------------------------------------------- request values


@dataclass(frozen=True, slots=True)
class TenantIdentity:
    """Trusted identity stamped by the gateway (`x-tenant-id`, `x-tier`, optional `x-traffic-class`)."""

    tenant_id: str
    tier: Tier
    traffic_class: TrafficClass | None = None


@dataclass(frozen=True, slots=True)
class RequestDeadline:
    """Monotonic end-to-end deadline stamped by guard and checked by every later gate."""

    created_mono_ms: float
    deadline_mono_ms: float
    clock: Clock = field(repr=False, compare=False)

    @classmethod
    def starting_now(cls, clock: Clock, budget_ms: float) -> Self:
        now = clock.monotonic_ms()
        return cls(created_mono_ms=now, deadline_mono_ms=now + budget_ms, clock=clock)

    def remaining_ms(self) -> float:
        return self.deadline_mono_ms - self.clock.monotonic_ms()


@dataclass(frozen=True, slots=True)
class RequestContext:
    """A validated request: token counts and hashes. Only `token_ids` is prompt content."""

    request_id: str
    identity: TenantIdentity
    traffic_class: TrafficClass
    workload_type: WorkloadType
    agent_id: str | None
    session_id: str | None = field(repr=False)  # client text, never logged (SI-054)
    session_turn: int
    is_rag: bool
    rag_tokens: int
    rag_chunk_offsets: tuple[tuple[int, int], ...]
    n_total: int
    n_hit: int  # longest cached prefix on any prefill node or in the pool, at guard time (SI-022)
    max_tokens: int
    block_hashes: tuple[BlockHash, ...]
    deadline: RequestDeadline
    jct_budget_ms: float | None  # what was left of the agent's JCT budget on arrival (SI-052)
    stream: bool
    # Until admission: the prompt, if it has RAG chunks that could be dropped. Afterwards: the prompt the workers
    # must run instead of the messages, if chunks were dropped (SI-048). Never log it.
    token_ids: array[int] | None = field(default=None, repr=False, compare=False)

    @property
    def n_compute(self) -> int:
        """N_compute: prompt tokens that no cache holds."""
        return self.n_total - self.n_hit


class ClientDisconnected(Exception):
    """The client left before its answer began. Not a rejection: nobody is left to answer (SI-017)."""


class DeadlineExceeded(Exception):
    """A dispatched request cannot end in time any more, and its answer has not begun. The ingress answers 504.

    Not a rejection, because every stage has accepted the request (SI-017).
    """

    def __init__(self, reason: TimeoutReason) -> None:
        super().__init__(reason)
        self.reason = reason


class WorkerError(Exception):
    """A vLLM worker failed, or refused the request (SI-066).

    `status` is the worker's HTTP status, if it sent one. `body` is its JSON error. With a 4xx status, the ingress
    passes it to the client. Never log it: it can quote the prompt.
    """

    def __init__(self, node_id: str, problem: str, *, status: int | None = None, body: bytes | None = None) -> None:
        super().__init__(f"{node_id}: {problem}")
        self.node_id = node_id
        self.problem = problem
        self.status = status
        self.body = body


class Rejection(Exception):
    """The single way any capability refuses a request; `main.py` turns it into the HTTP response.

    A body that guard could not parse is classified by the `cp` defaults (SI-044).
    `message` is returned to the client, so it may name fields and counts but never request content.
    `kv_blocks` is the size of a request refused by its KV ceiling, which admission counts as protected (SI-008).
    """

    def __init__(
        self,
        *,
        stage: RejectStage,
        reason: RejectReason,
        http_status: int,
        priority_class: PriorityClass,
        retry_after_s: int,
        tier: Tier,
        workload_type: WorkloadType,
        message: str | None = None,
        kv_blocks: int = 0,
    ) -> None:
        super().__init__(f"{stage}:{reason}")
        self.stage = stage
        self.reason = reason
        self.http_status = http_status
        self.priority_class = priority_class
        self.retry_after_s = retry_after_s
        self.tier = tier
        self.workload_type = workload_type
        self.message = message
        self.kv_blocks = kv_blocks
