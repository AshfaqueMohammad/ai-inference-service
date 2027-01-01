"""RAG WRED, chunk truncation, phase shedding, KV ceilings and tenant caps (CLAUDE.md Part 3 §3)."""

from __future__ import annotations

import pytest

from control_plane.capabilities.admit import classify
from control_plane.config import CPConfig
from control_plane.models import PriorityClass, Tier
from control_plane.tests.conftest import FakeClock, make_context


def test_admission_constants_match_spec(cfg: CPConfig) -> None:
    admit = cfg.admit

    # §3.1 U_ceil per class
    assert admit.kv_ceiling == {"P0": 0.96, "P1": 0.93, "P2": 0.94, "P3": 0.88, "P4": 0.86, "P5": 0.82}
    # §3.2 (psi_min, psi_max, gamma) per class, N_ref = 2048
    assert {c: (w.psi_min, w.psi_max, w.gamma) for c, w in admit.wred.items()} == {
        "P0": (0.96, 0.99, 0.00),
        "P1": (0.92, 0.97, 0.35),
        "P2": (0.94, 0.98, 0.25),
        "P3": (0.87, 0.93, 0.50),
        "P4": (0.84, 0.91, 0.50),
        "P5": (0.78, 0.87, 0.85),
    }
    assert admit.n_ref_tokens == 2048
    # §3.3 psi_trunc per class; Free-tier clamp to 512 tokens at psi >= 0.86
    assert admit.truncation_psi == {"P1": 0.93, "P3": 0.85, "P5": 0.80}
    assert (admit.free_clamp_psi, admit.free_clamp_max_tokens) == (0.86, 512)
    # §3.4 theta_tier and the phase-split thresholds
    assert admit.theta == {"free": 1.3, "paid": 0.5}
    assert (admit.phase_bound_high, admit.phase_bound_low) == (0.93, 0.75)
    # §3.5 tenant caps at psi >= 0.85
    assert admit.tenant_cap_psi == 0.85
    assert admit.tenant_kv_cap == {"paid": 0.15, "free": 0.05}
    # §3.6 P0 grace window
    assert admit.p0_slack_grace_ms == -2500.0


@pytest.mark.parametrize(
    ("tier", "session_turn", "is_rag", "rag_tokens", "expected"),
    [
        # §3.1: an active session outranks its RAG context
        (Tier.PAID, 2, False, 0, PriorityClass.P0),
        (Tier.PAID, 7, True, 5000, PriorityClass.P0),
        (Tier.PAID, 1, True, 0, PriorityClass.P1),
        (Tier.PAID, 1, False, 1, PriorityClass.P1),
        (Tier.PAID, 1, False, 0, PriorityClass.P2),
        (Tier.FREE, 2, False, 0, PriorityClass.P3),
        (Tier.FREE, 2, True, 5000, PriorityClass.P3),
        (Tier.FREE, 1, False, 0, PriorityClass.P4),
        (Tier.FREE, 1, True, 0, PriorityClass.P5),
        (Tier.FREE, 1, False, 1, PriorityClass.P5),
    ],
)
def test_classify(
    clock: FakeClock, tier: Tier, session_turn: int, is_rag: bool, rag_tokens: int, expected: PriorityClass
) -> None:
    ctx = make_context(clock, tier=tier, session_turn=session_turn, is_rag=is_rag, rag_tokens=rag_tokens)
    assert classify(ctx) is expected
