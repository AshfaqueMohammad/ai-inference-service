"""Constants of the serving target: Qwen3.5-4B in BF16 on one A100 40GB (CLAUDE.md Part 2 §3)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from control_plane.config import CPConfig, GuardConfig, RedisConfig, SloConfig
from control_plane.models import Tier, TrafficClass


def test_model_constants(cfg: CPConfig) -> None:
    assert cfg.model.block_size_tokens == 576
    assert cfg.model.s_token_bytes == 32_768  # 2 * 8 layers * 4 KV heads * 256 dim * 2 bytes
    assert cfg.model.s_state_bytes == 56_623_104
    assert cfg.model.state_copies_per_request == 3
    assert cfg.model.weights_bytes == 8.41e9
    assert cfg.model.hbm_peak_bps == 1.555e12


def test_state_copy_is_three_kv_blocks(cfg: CPConfig) -> None:
    """vLLM stores one copy as one block in each of three state groups (SI-035)."""
    block_bytes = cfg.model.block_size_tokens * cfg.model.s_token_bytes
    assert block_bytes == 18_874_368
    assert cfg.model.s_state_bytes == 3 * block_bytes


def test_a100_defaults_to_tcp(cfg: CPConfig) -> None:
    assert cfg.mooncake.protocol == "tcp"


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
