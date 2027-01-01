---
name: placement-cost-model
user-invocable: false
description: Joint (Prefill, Decode) cache-aware placement for place.py - the exact CLAUDE.md Cost equation and sub-terms (recompute-vs-fetch gate, T_exec, T_transfer, T_TPOT_penalty, Phi_OOM barrier, Psi_evict eviction-risk, Psi_fastlane interactive bias and +500 reserve), telemetry inputs, vectorized implementation pattern, edge cases, steering counters and required tests. Use when implementing or modifying place.py, debugging a routing decision, or tuning lambda/eta.
---

# Placement cost model (CLAUDE.md Part 3 §2)

Choose argmin over valid (P_i, D_j) of
`Cost = T_TTFT + λ1·T_TPOT_penalty + λ2·Φ_OOM + λ3·Ψ_evict + Ψ_fastlane` (ms, SI-003).

## Terms (implement exactly; units per SI-003)
`S` is S_token. `S_state` is one saved copy of the recurrent state and `c_state` the copies a running request holds (SI-035); both are 0 for attention-only models.

| Term | Definition |
|---|---|
| Recompute gate | fetch pool hits only if `S_token / B_pool→P_i < 1 / R_base(P_i)`, else `N_hit,pool = 0` |
| N_hit,pool | `max(0, pool_prefix_tokens − N_hit,HBM(P_i))` (SI-002) |
| N_compute | `N_total − (N_hit,HBM(P_i) + N_hit,pool)` |
| T_exec | `(Q_tokens(P_i) + N_compute) / (R_base(P_i)·(1 − η·ρ_SM(P_i)))` |
| T_transfer | `(N_hit,pool·S + S_state if N_hit,pool > 0)/B_pool→P_i + (N_total·S + S_state) / (B_RDMA(P_i→D_j)·(1 − ρ_net(P_i,D_j)))` |
| T_TTFT | `T_exec + T_transfer` |
| T_TPOT_penalty | `N̂_out · (Bytes_weights + KV_active(D_j) + N_total·S + S_state) / (B_HBM_peak(D_j)·(1 − ρ_HBM(D_j)))` |
| Φ_OOM | `1/(1 − (U_KV(P_i)+ΔU_in)) + 1/(1 − (U_KV(D_j)+ΔU_total))`; **inf** if either projection > 0.92 (0.96 for P0). Both ΔU terms add `c_state·S_state` (SI-004) |
| Ψ_evict(n) | `max(0, ΔB_new − B_free(n))·(1 + 10·R_prot(n))`, summed over P_i and D_j; ΔB_new includes the state blocks (SI-005) |
| Ψ_fastlane | interactive: `0.25·Q_tokens(P_i) + 8.0·N_batch(D_j)` where N_batch = size of the active decode batch B_decode(D_j); non-interactive with Ψ ≥ 0.90 and `Q_tokens(P_i) < 1024`: `+500.0` |

## Inputs and where they come from
| Symbol | Source |
|---|---|
| Q_tokens | control plane in-flight prefill ledger (V1 has no queued-token gauge), cross-checked against `vllm:num_requests_waiting` × mean `vllm:request_prefill_kv_computed_tokens` |
| U_KV, N_batch, preemptions | vLLM V1 `/metrics` (`vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_preemptions_total`) via collector EWMA |
| N_hit,HBM(P_i) | `GlobalBlockIndex.longest_prefix(prompt_hashes, node=P_i, tier="hbm")` |
| pool_prefix_tokens, B_pool→P_i | `GlobalBlockIndex` tier `pool` + Mooncake transfer stats |
| B_RDMA, ρ_net | Mooncake transfer-engine goodput per link, NIC counters (EWMA) |
| ρ_SM, ρ_HBM | DCGM `DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_DRAM_ACTIVE` averaged over the replica's GPUs |
| R_base, B_HBM_peak, Bytes_weights, S_token, S_state, c_state, KV capacity | static per model/instance type in `config.py` (R_base calibrated by load test) |
| B_free, R_prot | vLLM block counts + control-plane session registry (P0/P1 blocks) |
| N̂_out | `min(max_tokens, per-workload EWMA of observed output length)` |

## Implementation pattern
- Build per-node feature vectors from the immutable `ClusterSnapshot`, compute P-only terms once per prefill node (gate, N_compute, T_exec, ΔB_P), D-only terms once per decode node, then broadcast to a `(|P|, |D|)` numpy matrix for T_transfer, Φ_OOM and Ψ_fastlane. Keep it a pure function: `score_pairs(features, snapshot, cfg) -> PairScores` (terms + cost).
- Use `np.inf` for invalid pairs; mask nodes that are not `WARM`, are `DRAINING`, or are in decode burst-yield for this request's traffic class (SI-025).
- Tie-break deterministically: lexicographic `(cost, prefill_id, decode_id)`.
- No valid nodes → `Rejection(stage="place", reason="no_warm_workers")`; all costs inf → `reason="oom_watermark_exceeded"`.
- Steering counters are computed by re-running argmin with the term removed (SI-006/SI-007): `llm_cp_kv_blocks_protected_total{mechanism="eviction_avoided_routing"}` and `llm_cp_interactive_fasttrack_total{mechanism="placement_fast_lane_reserve"}` increment only when the term changed the decision.
- Guard every denominator: zero bandwidth, ρ ≥ 1 or η·ρ_SM ≥ 1 ⇒ inf, never ZeroDivisionError or negative cost.
- Return the chosen pair **and** its terms; queue/hop gates use T_TTFT as predicted prefill time and T_TPOT_penalty as predicted decode time (SI-020).

## Tests to have (test_placement.py)
- Each term in isolation against oracle literals (use `spec_oracle.py example placement`, vary one input; `example placement_hybrid` covers the recurrent state).
- Recompute gate on both sides of `S/B_pool = 1/R_base`.
- OOM barrier at 0.9199/0.9201 projected; P0 allowed to 0.96.
- Ψ_evict: zero when B_free ≥ ΔB_new; scales with (1 + 10·R_prot); placement moves to a node without protected overflow and increments `eviction_avoided_routing`.
- Interactive bias steers away from long queues/large decode batches; +500 reserve applies only at Ψ ≥ 0.90 for non-interactive on Q < 1024 and increments the counter only when it changes the choice.
- Determinism: same snapshot ⇒ same choice; ties broken by ids.
- Property (hypothesis): cost is non-decreasing in Q_tokens, ρ_SM, ρ_HBM, ρ_net, U_KV; never NaN.
