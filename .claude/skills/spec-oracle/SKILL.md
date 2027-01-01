---
name: spec-oracle
description: Independent reference calculator for the CLAUDE.md control-plane math (placement Cost terms, recompute gate, OOM barrier, eviction and fast-lane penalties, 6-class admission with WRED/ceilings/truncation/trajectory/phase-split/slack, GPU limiter classification, scaling advisor, RetentionScore). Use to generate golden test vectors, to explain why a placement or admission decision happened, or to check an implementation's numbers.
---

# Spec oracle

`scripts/spec_oracle.py` is a stdlib-only re-implementation of the formulas in CLAUDE.md Part 3, written independently of `control_plane/` so the two can catch each other's mistakes. Ambiguities follow the `SI-xxx` defaults in the control-plane-architecture skill's [spec-interpretations](../control-plane-architecture/reference/spec-interpretations.md); if the team records a different decision in `docs/spec-interpretations.md`, update the oracle in the same change.

```bash
O=.claude/skills/spec-oracle/scripts/spec_oracle.py
python $O selftest                                  # hand-computed checks of every formula
python $O example placement > /tmp/p.json           # editable scenario (also: placement_hybrid, admission, classify, scaling, retention)
python $O placement --input /tmp/p.json             # every term per (P_i, D_j), argmin, steering flags
python $O admission --input scenario.json           # decision, reason, HTTP status, degradations, each check
python $O wred --class P3 --psi 0.90 --n-compute 4096
python $O example admission | python $O admission   # stdin works too
```

## Output you can rely on
- Placement rows: `fetch_from_pool`, `n_hit_hbm`, `n_hit_pool`, `n_compute`, `t_exec_ms`, `t_transfer_ms`, `t_ttft_ms`, `t_tpot_penalty_ms`, `phi_oom`, projected utilizations, `psi_evict`, ΔB per side, `psi_fastlane`, `cost`; then `chosen` (or `reason: no_warm_workers | oom_watermark_exceeded`) and `steering` (`eviction_avoided_routing`, `placement_fast_lane_reserve`).
- Admission: `admit`, `reason` (CLAUDE.md admit reasons), `http_status` (429 tenant cap, 503 sheds/ceiling), `priority_class`, `psi`, `phase` (`prefill_bound | decode_bound | balanced`), `degradations` (dropped chunks, clamped `max_tokens`, post-truncation `n_total`/`n_hit`), ordered `checks`, `retry_after_upper_s`.
- `inf` is printed as the string `"inf"`.

## Writing golden tests from it
1. Build a scenario that isolates one term (e.g. change only `b_free_blocks` and `r_prot` to exercise Ψ_evict).
2. Run the oracle, copy the numbers into the test as **literals**, and name the term in a comment. Do not import the oracle from tests (it lives outside the package and must stay independent).
3. Cover both sides of every threshold (0.92/0.96 OOM, ceilings, Ψmin/Ψmax, 0.85 tenant cap, 1024-token fast-lane queue, θ_tier).
4. If implementation and oracle disagree, find which one deviates from CLAUDE.md before changing either; report the discrepancy to the user if the spec itself is unclear.

## Recurrent state (hybrid models, SI-035)
Placement reads `s_state_bytes` and `state_copies_per_request` from `"model"`; admission reads `state_kv_tokens` from `"params"`. All default to no state, so for the serving target set 56623104, 3 and 5184 (see `example placement_hybrid`).

## Defaults that are tunables, not spec values
`eta`, `lambda1..3`, `n_max_prefill`, `k_avg`, `n_std`, `p_rag`, `n_rag_chunks`, `high_output_tokens`, `w_tier`, `alpha`, `beta`, `delta`, `retry_base_s`, `retry_max_s` are configuration defaults (see `DEFAULT_PARAMS`). Override them per scenario under `"params"`. Their production values belong in `control_plane/config.py` and the tuning log, not in CLAUDE.md.
