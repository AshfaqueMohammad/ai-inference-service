"""Placement math, eviction risk and fast-lane bias (CLAUDE.md Part 3 §2)."""

from __future__ import annotations

from control_plane.config import CPConfig


def test_placement_constants_match_spec(cfg: CPConfig) -> None:
    place = cfg.place

    # Phi_OOM = inf above 0.92 projected KV utilization, 0.96 for P0
    assert (place.oom_limit, place.oom_limit_p0) == (0.92, 0.96)
    # Psi_evict = max(0, dB_new - B_free) * (1 + 10 * R_prot)
    assert place.evict_protected_weight == 10.0
    # Psi_fastlane, interactive: 0.25 * Q_tokens + 8.0 * |B_decode|
    assert (place.fastlane_queue_weight, place.fastlane_batch_weight) == (0.25, 8.0)
    # Psi_fastlane, non-interactive: +500.0 when psi >= 0.90 and Q_tokens < 1024
    assert place.fastlane_reserve_psi == 0.90
    assert place.fastlane_reserve_queue_tokens == 1024
    assert place.fastlane_reserve_penalty == 500.0
