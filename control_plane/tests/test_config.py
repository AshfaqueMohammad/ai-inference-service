"""Constants of the serving target: Qwen3.5-4B in BF16 on one A100 40GB (CLAUDE.md Part 2 §3)."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from control_plane.config import (
    CPConfig,
    GuardConfig,
    HopConfig,
    ModelConfig,
    PlaceConfig,
    QueueConfig,
    RedisConfig,
    SloConfig,
)
from control_plane.models import NodeRole, Tier, TrafficClass


def test_model_constants(cfg: CPConfig) -> None:
    assert cfg.model.block_size_tokens == 576
    assert cfg.model.s_token_bytes == 32_768  # 2 * 8 layers * 4 KV heads * 256 dim * 2 bytes
    assert cfg.model.s_state_bytes == 56_623_104
    assert (cfg.model.state_copies_prefill, cfg.model.state_copies_decode) == (3, 1)
    assert cfg.model.weights_bytes == 8.41e9
    assert cfg.model.hbm_peak_bps == 1.555e12


def test_state_copy_is_three_kv_blocks(cfg: CPConfig) -> None:
    """vLLM stores one copy as one block in each of three state groups (SI-035)."""
    block_bytes = cfg.model.block_size_tokens * cfg.model.s_token_bytes
    assert block_bytes == 18_874_368
    assert cfg.model.s_state_bytes == 3 * block_bytes


@pytest.mark.parametrize(
    ("s_state_bytes", "prefill", "decode"),
    [
        # N_state = ceil(c_state * S_state / 32,768) tokens and B_state = ceil(c_state * S_state / 18,874,368) blocks
        (56_623_104.0, (5184, 9), (1728, 3)),
        (56_623_105.0, (5185, 10), (1729, 4)),
        (0.0, (0, 0), (0, 0)),  # an attention-only model
    ],
)
def test_state_of_a_request(s_state_bytes: float, prefill: tuple[int, int], decode: tuple[int, int]) -> None:
    """A prefill worker holds three copies of the state per request, and a decode worker one (SI-005, SI-035)."""
    model = ModelConfig(s_state_bytes=s_state_bytes)
    assert (model.state_kv_tokens(NodeRole.PREFILL), model.state_blocks(NodeRole.PREFILL)) == prefill
    assert (model.state_kv_tokens(NodeRole.DECODE), model.state_blocks(NodeRole.DECODE)) == decode


def test_a100_defaults_to_tcp(cfg: CPConfig) -> None:
    assert cfg.mooncake.protocol == "tcp"


def test_hop_constants(cfg: CPConfig) -> None:
    """CLAUDE.md Part 3 §4 `hop.py`; the last four are tunables (SI-025, SI-026, SI-064, SI-067)."""
    assert cfg.hop.colocate_max_prompt_tokens == 512
    assert cfg.hop.burst_yield_dram_active == 0.88
    assert cfg.hop.pin_ttl_sec == 60.0
    assert cfg.hop.burst_yield_max_tokens == 512
    assert cfg.hop.colocate_max_kv_usage == 0.80
    assert cfg.hop.orphan_grace_ms == 10_000.0
    assert cfg.hop.watch_interval_ms == 250.0


def test_orphans_and_pins_outlast_the_sweeper(cfg: CPConfig) -> None:
    """Mooncake's read lease lasts 10 s. A pin is renewed, and a leased orphan tried again, at every sweep (SI-063)."""
    assert cfg.lifecycle.sweep_interval_sec * 1000.0 < cfg.hop.orphan_grace_ms
    assert cfg.lifecycle.sweep_interval_sec < 10.0


@pytest.mark.parametrize("fields", [{"watch_interval_ms": 0.0}, {"orphan_grace_ms": -1.0}])
def test_hop_intervals_are_checked(fields: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        HopConfig(**fields)


@pytest.mark.parametrize("tier", list(Tier))
def test_bucket_covers_the_costliest_valid_request(cfg: CPConfig, tier: Tier) -> None:
    """cost_units = n_compute_prefill + 4 * max_tokens peaks when the whole context is output."""
    assert cfg.guard.max_model_len == 131_072
    assert cfg.guard.bucket_capacity_units[tier] >= 4 * 131_072


def test_bucket_refill(cfg: CPConfig) -> None:
    """Sized for the first deployment's single prefill replica (SI-038)."""
    assert cfg.guard.bucket_refill_units_per_s == {Tier.PAID: 10_000.0, Tier.FREE: 1_000.0}


def test_per_tier_and_per_class_limits_must_be_complete() -> None:
    """A missing entry fails at startup rather than on the first request of that tier or class."""
    with pytest.raises(ValidationError, match="missing tiers: free"):
        GuardConfig(bucket_capacity_units={Tier.PAID: 1.0})
    for units in (-1.0, 0.5):
        with pytest.raises(ValidationError, match="must be 0 or at least 1"):
            GuardConfig(bucket_refill_units_per_s={Tier.PAID: 1.0, Tier.FREE: units})
    with pytest.raises(ValidationError, match="missing traffic classes: rag_heavy, batch"):
        SloConfig(default_deadline_ms={TrafficClass.INTERACTIVE: 1.0})


def test_refill_of_zero_or_one_is_valid() -> None:
    """The accepted side of "0 or at least 1": zero stops the refill."""
    refill = {Tier.PAID: 1.0, Tier.FREE: 0.0}
    assert GuardConfig(bucket_refill_units_per_s=refill).bucket_refill_units_per_s == refill


@pytest.mark.parametrize("tier", list(Tier))
def test_bucket_must_cover_the_costliest_request(tier: Tier) -> None:
    """Below 4 * max_model_len the largest valid request could never pass (4 * 131,072 = 524,288)."""
    for max_model_len, least in ((131_072, 524_288.0), (250, 1000.0)):
        enough = {Tier.PAID: 2e6, Tier.FREE: 2e6, tier: least}
        assert GuardConfig(max_model_len=max_model_len, bucket_capacity_units=enough).bucket_capacity_units == enough
        with pytest.raises(ValidationError, match=f"too small for: {tier}"):
            GuardConfig(max_model_len=max_model_len, bucket_capacity_units={**enough, tier: least - 1})


def test_served_model(cfg: CPConfig) -> None:
    assert cfg.model.served_model_name == "qwen3.5-4b"  # Part 2 §3


def test_at_least_one_replica_shares_the_bucket() -> None:
    """The Redis fallback divides by this number (SI-042)."""
    assert RedisConfig(control_plane_replicas=1).control_plane_replicas == 1
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        RedisConfig(control_plane_replicas=0)


@pytest.mark.parametrize(
    ("field", "valid", "invalid"),
    [
        ("lambda_tpot", (0.0,), (-0.1, math.inf, math.nan)),
        ("lambda_oom_ms", (0.0,), (-0.1, math.inf, math.nan)),
        ("lambda_evict_ms", (0.0,), (-0.1, math.inf, math.nan)),
        ("eta", (0.0, 0.999), (-0.1, 1.0)),  # T_exec divides by 1 - eta * rho_SM
        ("saturation_cap", (0.0, 0.999), (-0.1, 1.0)),  # the cost divides by 1 - rho
        ("output_tokens_prior", (1,), (0,)),
        ("output_tokens_alpha", (0.01, 1.0), (0.0, 1.1)),
    ],
)
def test_placement_tunables(field: str, valid: tuple[float, ...], invalid: tuple[float, ...]) -> None:
    """Values that would make a cost negative, infinite or NaN fail at startup."""
    for value in valid:
        assert getattr(PlaceConfig.model_validate({field: value}), field) == value
    for value in invalid:
        with pytest.raises(ValidationError, match=field):
            PlaceConfig.model_validate({field: value})


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        # placement divides by the first four
        ("block_size_tokens", (0,)),
        ("s_token_bytes", (0.0, math.inf, math.nan)),
        ("hbm_peak_bps", (0.0, math.inf, math.nan)),
        ("r_base_tps", (0.0, math.inf, math.nan)),
        ("weights_bytes", (-1.0, math.inf, math.nan)),
        ("s_state_bytes", (-1.0, math.inf, math.nan)),
        ("state_copies_prefill", (-1,)),
        ("state_copies_decode", (-1,)),
        ("max_num_seqs", (0,)),  # no request could ever run
    ],
)
def test_invalid_model_constants(field: str, invalid: tuple[float, ...]) -> None:
    """Values that would make a cost negative, infinite or NaN fail at startup."""
    for value in invalid:
        with pytest.raises(ValidationError, match=field):
            ModelConfig.model_validate({field: value})


@pytest.mark.parametrize("field", ["quantum_tokens", "max_depth", "prefill_window_tokens"])
def test_queue_limits_are_at_least_one(field: str) -> None:
    """With 0, the DRR rotation would never end, the queue would hold nobody, or no worker would get a request."""
    assert getattr(QueueConfig.model_validate({field: 1}), field) == 1
    with pytest.raises(ValidationError, match=field):
        QueueConfig.model_validate({field: 0})
