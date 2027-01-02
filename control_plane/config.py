"""Every control-plane constant, in one place.

Field descriptions start with one of:
  "Spec"        fixed by CLAUDE.md; changing it needs a CLAUDE.md edit in the same change.
  "Tunable"     CLAUDE.md leaves it open; the default is an SI default (docs/spec-interpretations.md)
                and changes are logged in docs/tuning-log.md.
  "Calibrated"  must be replaced by a Tier 4 measurement; the default is only a starting point.
  "Deployment"  differs per environment and does not change behavior.

Settings are read from `CP_*` environment variables with `__` between levels, for example
`CP_UPSTREAMS__DISCOVERY=static`. Histogram buckets and the guard's vLLM field policy are module
constants rather than settings: they belong to the metrics contract and to the pinned vLLM version, and
must not vary between deployments.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, JsonValue, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from control_plane.models import NodeRole, PriorityClass, Tier, TrafficClass, WorkerEndpoint

# Spec: histogram buckets, CLAUDE.md Part 3 §1.2 and §1.3.
PREFIX_REUSE_RATIO_BUCKETS = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0)
TTFT_MS_BUCKETS = (15, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000)
TPOT_MS_BUCKETS = (5, 10, 15, 20, 30, 50, 75, 100, 150, 250, 500)
QUEUE_WAIT_MS_BUCKETS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)
KV_TRANSFER_LATENCY_MS_BUCKETS = (1, 2, 5, 10, 20, 40, 75, 150, 300, 600)

# Guard policy for vLLM v0.34.0 request fields (SI-040).
REFUSED_REQUEST_FIELDS: Mapping[str, JsonValue] = MappingProxyType(
    {
        # Several generations for one charge.
        "n": 1,
        "use_beam_search": False,
        # Only the control plane may say where KV comes from; vllm_xargs reaches the same engine arguments.
        "kv_transfer_params": None,
        "ec_transfer_params": None,
        "vllm_xargs": None,
        # A prompt other than the one the control plane counted and hashed.
        "truncate_prompt_tokens": None,
        "chat_template": None,
        "documents": None,
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        # Cached blocks that the index predicts but vLLM will not reuse.
        "prompt_logprobs": None,
        "echo": False,
        "cache_salt": None,
        # Worker-side scheduling order.
        "priority": 0,
        # Chunks held back, and with them the per-chunk deadline and disconnect checks.
        "stream_interval": 1,
    }
)
"""Field name to the only value, besides null, that a client may send."""

TEXT_CONTENT_PART_TYPES = frozenset({"text", "input_text", "output_text", "refusal", "thinking"})
"""Message content parts vLLM renders as text; the workers run with --language-model-only."""

MEDIA_CONTENT_PART_KEYS = frozenset(
    {
        # vLLM's _MEDIA_CONTENT_PART_KEYS
        "input_image",
        "image_url",
        "image_embeds",
        "image_pil",
        "input_audio",
        "audio_url",
        "audio_embeds",
        "video_url",
        "video_embeds",
        "prompt_embeds",
        # Keys the model's chat template tests
        "image",
        "video",
        "tool_reference",
    }
)
"""Keys that can make vLLM or the chat template read a content part as media, even one typed as text."""

ALLOWED_TEMPLATE_KWARGS = frozenset({"enable_thinking"})
"""Keys a client may set in `chat_template_kwargs` (SI-040)."""

_V = TypeVar("_V")


class _Group(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WredCurve(_Group):
    """One row of the Effective-Compute WRED table (CLAUDE.md Part 3 §3.2)."""

    psi_min: float
    psi_max: float
    gamma: float


class SloConfig(_Group):
    ttft_slo_ms: float = Field(
        default=500.0, description="Spec Part 2 §4 (PaidAgentSLOBreach): interactive Paid P99 TTFT limit."
    )
    tpot_slo_ms: float = Field(
        default=50.0, description="Tunable (SI-034): P99 TPOT target used by the scaling advisor and burst yield."
    )
    default_deadline_ms: dict[TrafficClass, float] = Field(
        default={TrafficClass.INTERACTIVE: 60_000.0, TrafficClass.RAG_HEAVY: 120_000.0, TrafficClass.BATCH: 600_000.0},
        description="Tunable (SI-020, SI-034): end-to-end deadline per traffic class; a request can only shorten it.",
    )

    @field_validator("default_deadline_ms")
    @classmethod
    def _covers_every_traffic_class(cls, value: dict[TrafficClass, float]) -> dict[TrafficClass, float]:
        missing = [c.value for c in TrafficClass if c not in value]
        if missing:
            raise ValueError(f"missing traffic classes: {', '.join(missing)}")
        return value


class GuardConfig(_Group):
    decode_cost_weight: int = Field(
        default=4, description="Spec Part 3 §4 guard.py: cost_units = n_compute_prefill + 4 * max_tokens."
    )
    max_model_len: int = Field(
        default=131_072, description="Spec Part 2 §3: must equal the workers' --max-model-len (Part 3 §4 guard.py)."
    )
    default_max_tokens: int = Field(
        default=1024, description="Tunable (SI-034): output budget assumed when the client omits max_tokens."
    )
    bucket_capacity_units: dict[Tier, float] = Field(
        default={Tier.PAID: 2_000_000.0, Tier.FREE: 600_000.0},
        description=(
            "Tunable (SI-022, SI-034): burst capacity per tenant. Startup fails below "
            "decode_cost_weight * max_model_len, because the largest valid request could never pass."
        ),
    )
    bucket_refill_units_per_s: dict[Tier, float] = Field(
        default={Tier.PAID: 10_000.0, Tier.FREE: 1_000.0},
        description=(
            "Tunable (SI-022, SI-038): continuous refill per tenant. Sized for one prefill replica: "
            "Paid equals its placeholder r_base_tps, Free is a tenth. Raise both with the replica count."
        ),
    )
    batch_min_max_tokens: int = Field(default=4096, description="Tunable (SI-018): max_tokens that tags `batch`.")
    rag_heavy_min_rag_tokens: int = Field(
        default=4096, description="Tunable (SI-018): rag_tokens that tags an is_rag request `rag_heavy`."
    )
    rag_heavy_min_prompt_tokens: int = Field(
        default=8192, description="Tunable (SI-018): N_total that tags `rag_heavy`."
    )
    max_body_bytes: int = Field(
        default=4 * 1024 * 1024, ge=1, description="Tunable (SI-045): larger request bodies are refused unparsed."
    )
    max_rag_chunks: int = Field(
        default=1024,
        ge=1,
        description="Tunable (SI-041): more rag_chunk_offsets are refused, because truncation runs on the event loop.",
    )
    max_id_chars: int = Field(
        default=256,
        ge=1,
        description="Tunable (SI-041): longer session and agent ids are refused; they stay in memory with the request.",
    )
    retry_jitter_ratio: float = Field(
        default=0.5, ge=0.0, description="Tunable (SI-043): Retry-After jitter, as a fraction of the wait."
    )
    retry_jitter_min_s: float = Field(
        default=2.0, ge=0.0, description="Tunable (SI-043): smallest Retry-After jitter range."
    )
    retry_after_unresolvable_s: float = Field(
        default=60.0,
        gt=0.0,
        description="Tunable (SI-043): Retry-After before jitter when waiting cannot make the same request pass.",
    )

    @field_validator("bucket_capacity_units", "bucket_refill_units_per_s")
    @classmethod
    def _covers_every_tier(cls, value: dict[Tier, float]) -> dict[Tier, float]:
        missing = [t.value for t in Tier if t not in value]
        if missing:
            raise ValueError(f"missing tiers: {', '.join(missing)}")
        return value

    @field_validator("bucket_refill_units_per_s")
    @classmethod
    def _refill_is_zero_or_at_least_one(cls, value: dict[Tier, float]) -> dict[Tier, float]:
        # A tiny positive refill would overflow the wait time and the Redis key expiry.
        if any(units != 0 and units < 1 for units in value.values()):
            raise ValueError("refill units must be 0 or at least 1")
        return value

    @model_validator(mode="after")
    def _capacity_covers_the_costliest_request(self) -> Self:
        needed = self.decode_cost_weight * self.max_model_len
        short = [tier.value for tier, units in self.bucket_capacity_units.items() if units < needed]
        if short:
            raise ValueError(
                f"bucket_capacity_units must be at least decode_cost_weight * max_model_len = {needed} "
                f"for every tier; too small for: {', '.join(short)}"
            )
        return self


class AdmitConfig(_Group):
    # §3.1 tiered KV ceilings
    kv_ceiling: dict[PriorityClass, float] = Field(
        default={
            PriorityClass.P0: 0.96,
            PriorityClass.P1: 0.93,
            PriorityClass.P2: 0.94,
            PriorityClass.P3: 0.88,
            PriorityClass.P4: 0.86,
            PriorityClass.P5: 0.82,
        },
        description="Spec Part 3 §3.1: U_ceil per class.",
    )

    # §3.2 Effective-Compute WRED
    wred: dict[PriorityClass, WredCurve] = Field(
        default={
            PriorityClass.P0: WredCurve(psi_min=0.96, psi_max=0.99, gamma=0.00),
            PriorityClass.P1: WredCurve(psi_min=0.92, psi_max=0.97, gamma=0.35),
            PriorityClass.P2: WredCurve(psi_min=0.94, psi_max=0.98, gamma=0.25),
            PriorityClass.P3: WredCurve(psi_min=0.87, psi_max=0.93, gamma=0.50),
            PriorityClass.P4: WredCurve(psi_min=0.84, psi_max=0.91, gamma=0.50),
            PriorityClass.P5: WredCurve(psi_min=0.78, psi_max=0.87, gamma=0.85),
        },
        description="Spec Part 3 §3.2: psi_min, psi_max and gamma per class.",
    )
    n_ref_tokens: int = Field(default=2048, description="Spec Part 3 §3.2: N_ref.")

    # §3.3 RAG context-budget degradation
    truncation_psi: dict[PriorityClass, float] = Field(
        default={PriorityClass.P3: 0.85, PriorityClass.P5: 0.80, PriorityClass.P1: 0.93},
        description="Spec Part 3 §3.3: psi_trunc per class; classes that are absent are never truncated.",
    )
    truncation_psi_span: float = Field(
        default=0.10, description="Spec Part 3 §3.3: denominator of the prefill cap, 1 - (psi - psi_trunc) / 0.10."
    )
    n_max_prefill: int = Field(default=16_384, description="Tunable (SI-011): N_max of the prefill cap.")
    free_clamp_psi: float = Field(default=0.86, description="Spec Part 3 §3.3: psi that clamps Free-tier max_tokens.")
    free_clamp_max_tokens: int = Field(default=512, description="Spec Part 3 §3.3: clamped Free-tier max_tokens.")

    # §3.4 trajectory gate and phase-split shedding
    theta: dict[Tier, float] = Field(
        default={Tier.FREE: 1.3, Tier.PAID: 0.5}, description="Spec Part 3 §3.4: theta_tier of the turn-1 gate."
    )
    k_avg: float = Field(default=6.0, description="Tunable (spec-oracle default): expected turns per session.")
    n_std_tokens: float = Field(default=3000.0, description="Tunable (spec-oracle default): N_std per turn.")
    p_rag: float = Field(default=0.5, description="Tunable (spec-oracle default): probability of a RAG retrieval.")
    n_rag_chunk_tokens: float = Field(
        default=6000.0, description="Tunable (spec-oracle default): N_rag_chunks per retrieval."
    )
    phase_bound_high: float = Field(
        default=0.93, description="Spec Part 3 §3.4: a pool above this saturation is the bound phase."
    )
    phase_bound_low: float = Field(
        default=0.75, description="Spec Part 3 §3.4: the other pool must be below this saturation."
    )
    phase_split_compute_tokens: int = Field(
        default=4096, description="Spec Part 3 §3.4: uncached Free RAG above 4K is shed while prefill-bound."
    )
    warm_cache_hit_ratio: float = Field(
        default=0.7, description="Spec Part 3 §3.4: H_cache above this keeps being admitted while prefill-bound."
    )
    high_output_tokens: int = Field(
        default=2048, description="Tunable (SI-009): requested max_tokens that is high-output while decode-bound."
    )

    # §3.5 per-tenant KV share cap
    tenant_cap_psi: float = Field(default=0.85, description="Spec Part 3 §3.5: psi at which tenant caps apply.")
    tenant_kv_cap: dict[Tier, float] = Field(
        default={Tier.PAID: 0.15, Tier.FREE: 0.05}, description="Spec Part 3 §3.5: max share of cluster KV per tenant."
    )

    # §3.6 slack, retention score and backoff
    slack_floor_ms: float = Field(default=0.0, description="Spec Part 3 §3.6: shed when slack is below this.")
    p0_slack_grace_ms: float = Field(default=-2500.0, description="Spec Part 3 §3.6: slack floor for P0.")
    retention_tier_weight: dict[PriorityClass, float] = Field(
        default={
            PriorityClass.P0: 6.0,
            PriorityClass.P1: 5.0,
            PriorityClass.P2: 4.0,
            PriorityClass.P3: 3.0,
            PriorityClass.P4: 2.0,
            PriorityClass.P5: 1.0,
        },
        description="Tunable (spec-oracle default): w_tier(c) of RetentionScore.",
    )
    retention_alpha: float = Field(default=1.0, description="Tunable (spec-oracle default): weight of ln(1 + N_sunk).")
    retention_beta: float = Field(default=2.0, description="Tunable (spec-oracle default): weight of H_cache.")
    retention_delta: float = Field(
        default=0.5, description="Tunable (spec-oracle default): weight of N_compute / 1024."
    )
    retention_compute_unit_tokens: int = Field(
        default=1024, description="Spec Part 3 §3.6: divisor of N_compute in RetentionScore."
    )
    retry_base_s: float = Field(default=1.0, description="Tunable (SI-012): backoff base.")
    retry_max_s: float = Field(default=60.0, description="Tunable (SI-012): backoff upper bound.")
    retry_max_attempt: int = Field(default=4, description="Tunable (SI-012): cap on the attempt exponent.")
    retry_psi_floor: float = Field(default=0.80, description="Tunable (SI-012): psi where pressure scaling starts.")
    retry_psi_span: float = Field(default=0.20, description="Tunable (SI-012): psi range over which it ramps to 1.")
    retry_pressure_gain: float = Field(default=4.0, description="Tunable (SI-012): extra backoff at full pressure.")
    rejection_window_ms: float = Field(
        default=120_000.0,
        description=(
            "Tunable (SI-053): a tenant's rejection streak is forgotten this long after its last rejection. "
            "Longer than retry_max_s, or clients that wait as told would never back off further."
        ),
    )
    rejection_tenants_max: int = Field(
        default=10_000, ge=1, description="Tunable (SI-053): tenants whose streak is kept; the oldest goes first."
    )

    # §3.1 verified session turns
    session_ttl_sec: int = Field(
        default=3600,
        ge=1,
        description="Tunable (SI-054): a session counts as active for this long after its last admitted turn.",
    )

    @field_validator("kv_ceiling", "wred", "retention_tier_weight")
    @classmethod
    def _covers_every_class(cls, value: Mapping[PriorityClass, _V]) -> Mapping[PriorityClass, _V]:
        missing = [c.value for c in PriorityClass if c not in value]
        if missing:
            raise ValueError(f"missing priority classes: {', '.join(missing)}")
        return value


class PlaceConfig(_Group):
    model_config = ConfigDict(allow_inf_nan=False)  # an infinite weight would make NaN out of a term that is 0

    lambda_tpot: float = Field(default=1.0, ge=0.0, description="Tunable (SI-003): lambda_1, weight of T_TPOT_penalty.")
    lambda_oom_ms: float = Field(
        default=50.0,
        ge=0.0,
        description="Tunable (SI-003): lambda_2, weight of Phi_OOM in ms. The OOM limits hold at any weight.",
    )
    lambda_evict_ms: float = Field(
        default=5.0, ge=0.0, description="Tunable (SI-003): lambda_3, weight of Psi_evict in ms per block."
    )
    eta: float = Field(
        default=0.5, ge=0.0, lt=1.0, description="Tunable (SI-003): prefill slowdown per unit of SM saturation."
    )
    saturation_cap: float = Field(
        default=0.99,
        ge=0.0,
        lt=1.0,
        description="Tunable (SI-056): rho_HBM and rho_net count as at most this in 1 / (1 - rho).",
    )
    output_tokens_prior: int = Field(
        default=256, ge=1, description="Tunable (SI-055): mean output length assumed until streams have ended."
    )
    output_tokens_alpha: float = Field(
        default=0.05,
        gt=0.0,
        le=1.0,
        description="Tunable (SI-055): EWMA weight of the latest output length in the mean.",
    )
    oom_limit: float = Field(
        default=0.92, description="Spec Part 3 §2 OOM Barrier: infinite cost above this projected KV utilization."
    )
    oom_limit_p0: float = Field(default=0.96, description="Spec Part 3 §2 OOM Barrier: the limit for P0.")
    evict_protected_weight: float = Field(
        default=10.0, description="Spec Part 3 §2 Psi_evict: multiplier of R_prot in (1 + 10 * R_prot)."
    )
    fastlane_queue_weight: float = Field(
        default=0.25, description="Spec Part 3 §2 Psi_fastlane: interactive penalty per queued prefill token."
    )
    fastlane_batch_weight: float = Field(
        default=8.0, description="Spec Part 3 §2 Psi_fastlane: interactive penalty per active decode sequence."
    )
    fastlane_reserve_psi: float = Field(
        default=0.90, description="Spec Part 3 §2 Psi_fastlane: psi at which the non-interactive reservation applies."
    )
    fastlane_reserve_queue_tokens: int = Field(
        default=1024, description="Spec Part 3 §2 Psi_fastlane: a prefill node below this queue is a fast-lane node."
    )
    fastlane_reserve_penalty: float = Field(
        default=500.0, description="Spec Part 3 §2 Psi_fastlane: non-interactive penalty on fast-lane nodes."
    )


class QueueConfig(_Group):
    aging_promotion_ms: float = Field(default=2000.0, description="Spec Part 3 §4 queue.py: anti-starvation aging.")
    quantum_tokens: int = Field(
        default=4096, ge=1, description="Spec Part 3 §4 queue.py: DRR compute quantum per tenant."
    )
    max_depth: int = Field(
        default=1024, ge=1, description="Tunable (SI-034): queued requests before retention eviction."
    )
    prefill_window_tokens: int = Field(
        default=2304,
        ge=1,
        description=(
            "Tunable (SI-060): a prefill worker gets its next request once fewer uncached tokens than this are "
            "dispatched to it and not yet prefilled. One step of --max-num-batched-tokens, which keeps it busy while "
            "the other requests wait here, in priority order."
        ),
    )


class HopConfig(_Group):
    colocate_max_prompt_tokens: int = Field(
        default=512, description="Spec Part 3 §4 hop.py: colocated_no_hop applies below this N_total."
    )
    colocate_max_kv_usage: float = Field(
        default=0.80, description="Tunable (SI-026): projected KV usage of P* that still counts as spare capacity."
    )
    migration_margin_ms: float = Field(
        default=0.0, description="Tunable (SI-027): extra gain required before prefill_queue_migration."
    )
    burst_yield_dram_active: float = Field(
        default=0.88, description="Spec Part 3 §4 hop.py: decode HBM saturation that triggers burst yielding."
    )
    burst_yield_max_tokens: int = Field(
        default=512, description="Tunable (SI-025): clamp when no other decode node can take the hop."
    )
    pin_ttl_sec: float = Field(default=60.0, description="Spec Part 3 §4 hop.py: inter-turn pin TTL (ttl_sec=60).")
    orphan_grace_ms: float = Field(
        default=10_000.0,
        ge=0.0,
        description=(
            "Tunable (SI-064): how long the evictor keeps trying to free a block that the index does not show yet, or "
            "that is leased. As long as Mooncake's read lease."
        ),
    )
    watch_interval_ms: float = Field(
        default=250.0,
        gt=0.0,
        description="Tunable (SI-067): how often hop looks for a disconnect while a worker sends nothing.",
    )


class LifecycleConfig(_Group):
    # Preemption guard
    preemption_guard_kv_usage: float = Field(
        default=0.94, description="Spec Part 3 §4 lifecycle.py: decode KV usage that drains a node for new hops."
    )
    preemption_guard_resume_kv_usage: float = Field(
        default=0.90, description="Tunable (SI-034): usage below which a guarded node may return to WARM."
    )
    preemption_guard_resume_polls: int = Field(
        default=3, description="Tunable (SI-034): consecutive polls below the resume usage before returning."
    )

    # Sweeper, scale-in and warm-up
    sweep_interval_sec: float = Field(default=5.0, description="Tunable (SI-034): orphan and TTL sweep period.")
    idle_timeout_sec: float = Field(
        default=600.0, description="Tunable (SI-034): idle time before scale-in (Part 3 §4 names it, without a value)."
    )
    burstiness_cv_threshold: float = Field(
        default=1.0, description="Tunable (SI-034): arrival CV below which scale-in is allowed (1.0 is Poisson)."
    )
    warmup_prompt_tokens: tuple[int, ...] = Field(
        default=(64, 2048, 8192), description="Tunable (SI-034): dummy prompt lengths sent before WARM (warm.py)."
    )

    # Scaling advisor
    scaling_interval_sec: float = Field(default=10.0, description="Spec Part 3 §4 lifecycle.py: advisor period.")
    scaling_pressure_threshold: float = Field(
        default=0.93, description="Spec Part 3 §4 lifecycle.py: phase pressure that recommends scaling."
    )
    backlog_tokens_per_replica: int = Field(
        default=16_384, description="Spec Part 3 §4 lifecycle.py: prefill backlog normalizer per replica."
    )
    backlog_cap: float = Field(default=1.2, description="Spec Part 3 §4 lifecycle.py: cap on the backlog term.")
    shed_rate_threshold: float = Field(
        default=0.5, description="Spec Part 3 §4 lifecycle.py: sheds/s that add the pressure bonus."
    )
    prefill_shed_bonus: float = Field(default=0.15, description="Spec Part 3 §4 lifecycle.py: prefill bonus.")
    decode_distress_bonus: float = Field(default=0.20, description="Spec Part 3 §4 lifecycle.py: decode bonus.")
    preemptions_per_s_threshold: float = Field(
        default=0.1, description="Spec Part 3 §4 lifecycle.py: decode preemptions/s that signal distress."
    )
    marginal_gain_output_tokens: int = Field(
        default=256, description="Spec Part 3 §4 lifecycle.py: output tokens weighting the decode gain."
    )


class TelemetryConfig(_Group):
    poll_interval_ms: float = Field(
        default=500.0, ge=250.0, le=1000.0, description="Tunable within the Spec range Part 3 §1.1 (250-1000 ms)."
    )
    ewma_alpha: float = Field(default=0.3, gt=0.0, le=1.0, description="Tunable (SI-034): alpha_ewma of Part 3 §1.1.")
    label_top_n: int = Field(
        default=50, description="Tunable (SI-034): tenant_id/agent_id label values kept before `__other__`."
    )
    limiter_kv_usage: float = Field(default=0.91, description="Spec Part 3 §1.1: kv_hbm_capacity at or above this.")
    limiter_decode_dram_active: float = Field(
        default=0.88, description="Spec Part 3 §1.1: decode_hbm_bandwidth at or above this."
    )
    limiter_prefill_sm_active: float = Field(
        default=0.90, description="Spec Part 3 §1.1: prefill_sm_compute at or above this."
    )
    limiter_nic_congestion: float = Field(
        default=0.85, description="Spec Part 3 §1.1: interconnect_rdma_bw at or above this."
    )
    limiter_min_tokens_per_seq: float = Field(
        default=256.0, description="Spec Part 3 §1.1: floor of avg_tokens_per_seq in theoretical_max_concurrency."
    )


class ModelConfig(_Group):
    """Model and GPU constants of the cost model (Part 3 §2). Defaults: Qwen3.5-4B, BF16, one A100 40GB."""

    model_config = ConfigDict(allow_inf_nan=False)  # infinite bytes over infinite bytes would be NaN

    served_model_name: str = Field(
        default="qwen3.5-4b", description="Spec Part 2 §3: the workers' --served-model-name, the only valid `model`."
    )
    block_size_tokens: int = Field(
        default=576,
        ge=1,
        description="Spec Part 2 §3 (SI-036): must equal --block-size on every prefill and decode worker.",
    )
    max_num_seqs: int = Field(
        default=128,
        ge=1,
        description="Spec Part 2 §3: the workers' --max-num-seqs. vLLM itself would queue a request beyond it.",
    )
    s_token_bytes: float = Field(
        default=32_768.0,
        gt=0.0,
        description="Calibrated: S_token = 2 * 8 full-attention layers * 4 KV heads * 256 dim * 2 bytes.",
    )
    s_state_bytes: float = Field(
        default=56_623_104.0,
        ge=0.0,
        description=(
            "Calibrated (SI-035): S_state, one saved copy of the recurrent state. Three KV blocks, which is how "
            "vLLM stores and transfers it; 0 for attention-only models."
        ),
    )
    state_copies_prefill: int = Field(
        default=3,
        ge=0,
        description=(
            "Calibrated (SI-035): c_state on a prefill worker. A cautious value: 1 to 4 state copies while a request "
            "prefills, then 1 until decode has pulled its KV."
        ),
    )
    state_copies_decode: int = Field(
        default=1, ge=0, description="Calibrated (SI-035): c_state on a decode worker, only the running state."
    )
    weights_bytes: float = Field(
        default=8.41e9, ge=0.0, description="Calibrated: Bytes_weights, text weights only (--language-model-only)."
    )
    hbm_peak_bps: float = Field(
        default=1.555e12, gt=0.0, description="Calibrated: B_HBM_peak per replica, one A100 40GB (datasheet)."
    )
    r_base_tps: float = Field(
        default=10_000.0,
        gt=0.0,
        description="Calibrated: R_base. Placeholder with no measurement behind it (SI-034).",
    )

    def state_bytes(self, role: NodeRole) -> float:
        """c_state * S_state: the recurrent state that one request holds on a worker of this role (SI-035)."""
        copies = self.state_copies_prefill if role is NodeRole.PREFILL else self.state_copies_decode
        return copies * self.s_state_bytes

    def state_kv_tokens(self, role: NodeRole) -> int:
        """N_state: `state_bytes` as KV token equivalents (SI-035)."""
        return math.ceil(self.state_bytes(role) / self.s_token_bytes)

    def state_blocks(self, role: NodeRole) -> int:
        """B_state: `state_bytes` in KV blocks (SI-005)."""
        return math.ceil(self.state_bytes(role) / (self.block_size_tokens * self.s_token_bytes))


class RedisConfig(_Group):
    url: SecretStr = Field(
        default=SecretStr("redis://redis:6379/0"),
        description="Deployment: may embed a password, so it is never logged.",
    )
    socket_timeout_sec: float = Field(default=0.05, description="Tunable: request-path bound on Redis calls.")
    connect_timeout_sec: float = Field(default=0.2, description="Tunable: bound on connecting to Redis.")
    retry_interval_ms: float = Field(
        default=1000.0,
        ge=0.0,
        description=(
            "Tunable (SI-042): after a failed call, every call works in memory for this long. Then one call tries "
            "Redis again, and the others still do not wait for it."
        ),
    )
    health_check_interval_sec: float = Field(default=10.0, description="Tunable: idle connection check period.")
    bucket_ttl_sec: int = Field(default=3600, description="Tunable (SI-034): expiry of an idle tenant's bucket.")
    lease_margin_ms: float = Field(
        default=5000.0,
        description="Tunable (SI-034): a request's reservation and pending entry expire this long after its deadline.",
    )
    sessions_in_memory_max: int = Field(
        default=100_000,
        ge=1,
        description="Tunable (SI-054): admitted sessions each replica remembers; the longest idle ones go first.",
    )
    control_plane_replicas: int = Field(
        default=1,
        ge=1,
        description=(
            "Tunable (SI-042, SI-051): active control-plane replicas. While Redis is unreachable, each one enforces "
            "this fraction of every tenant's bucket and KV cap in memory."
        ),
    )


class UpstreamsConfig(_Group):
    """Worker discovery (SI-031)."""

    discovery: Literal["kubernetes", "static"] = Field(
        default="kubernetes", description="Deployment (SI-031): watch EndpointSlices, or read static_workers."
    )
    static_workers: tuple[WorkerEndpoint, ...] = Field(
        default=(), description="Deployment (SI-031): workers used when discovery is `static`."
    )
    namespace: str = Field(default="llm-serving", description="Deployment: namespace of the worker Services.")
    prefill_service: str = Field(default="vllm-prefill", description="Spec Part 2 §4: prefill Service name.")
    decode_service: str = Field(default="vllm-decode", description="Spec Part 2 §4: decode Service name.")
    api_port: int = Field(default=8000, description="Spec Part 2 §4: worker API and /metrics port.")
    bootstrap_port: int = Field(default=8998, description="Spec Part 2 §3: MooncakeConnector bootstrap port.")
    kv_events_port: int = Field(default=5557, description="Spec Part 4 §3: KV-event ZMQ PUB port.")
    kv_replay_port: int = Field(default=5558, description="Spec Part 4 §3: KV-event replay ROUTER port.")
    dcgm_port: int = Field(default=9400, description="Spec Part 2 §4: dcgm-exporter port.")
    connect_timeout_sec: float = Field(
        default=2.0, description="Tunable (SI-034): connect timeout to workers; reads are bounded by the deadline."
    )


class MooncakeConfig(_Group):
    """Mooncake pool adapter (SI-032)."""

    backend: Literal["store", "fake-http", "memory"] = Field(
        default="store", description="Deployment (SI-032): which MooncakeBackend implementation to build."
    )
    master_address: str = Field(default="mooncake-store:50051", description="Spec Part 2 §2: mooncake_master address.")
    url: str = Field(
        default="http://mooncake-store:50051", description="Deployment (SI-032): base URL for the HTTP backend."
    )
    metadata_server: str = Field(
        default="P2PHANDSHAKE", description="Deployment: same value as the workers' store JSON."
    )
    protocol: Literal["rdma", "tcp"] = Field(
        default="tcp", description="Spec Part 1 §2: `rdma` only on clusters with RDMA, together with mooncake_protocol."
    )


class TokenizerConfig(_Group):
    mode: Literal["hf", "bytes"] = Field(
        default="hf", description="Deployment (SI-030): the model's tokenizer, or UTF-8 bytes for tests and fakes."
    )
    path: Path | None = Field(
        default=None, description="Deployment (SI-030): directory with tokenizer.json; required when mode is `hf`."
    )


class CPConfig(BaseSettings):
    """Root settings object. `CPConfig()` with no environment yields the production defaults."""

    model_config = SettingsConfigDict(env_prefix="CP_", env_nested_delimiter="__", frozen=True, extra="forbid")

    slo: SloConfig = Field(default_factory=SloConfig)
    guard: GuardConfig = Field(default_factory=GuardConfig)
    admit: AdmitConfig = Field(default_factory=AdmitConfig)
    place: PlaceConfig = Field(default_factory=PlaceConfig)
    queue: QueueConfig = Field(default_factory=QueueConfig)
    hop: HopConfig = Field(default_factory=HopConfig)
    lifecycle: LifecycleConfig = Field(default_factory=LifecycleConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    upstreams: UpstreamsConfig = Field(default_factory=UpstreamsConfig)
    mooncake: MooncakeConfig = Field(default_factory=MooncakeConfig)
    tokenizer: TokenizerConfig = Field(default_factory=TokenizerConfig)
