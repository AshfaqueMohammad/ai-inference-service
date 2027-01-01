"""Constants of the serving target: Qwen3.5-4B in BF16 on one A100 40GB (CLAUDE.md Part 2 §3)."""

from __future__ import annotations

import pytest

from control_plane.config import CPConfig
from control_plane.models import Tier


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
    assert cfg.guard.bucket_refill_units_per_s == {Tier.PAID: 40_000.0, Tier.FREE: 4_000.0}
