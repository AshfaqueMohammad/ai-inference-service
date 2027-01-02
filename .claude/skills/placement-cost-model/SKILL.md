---
name: placement-cost-model
user-invocable: false
description: Joint (Prefill, Decode) cache-aware placement for place.py - the exact CLAUDE.md Cost equation and sub-terms (pool lookup gate, T_exec, T_transfer, T_TPOT_penalty, Phi_OOM barrier, Psi_evict eviction-risk, Psi_fastlane interactive bias and +500 reserve), telemetry inputs, vectorized implementation pattern, edge cases, steering counters and required tests. Use when implementing or modifying place.py, debugging a routing decision, or tuning lambda/eta.
---

# Placement cost model (CLAUDE.md Part 3 §2)

Choose argmin over valid (P_i, D_j) of
`Cost = T_TTFT + λ1·T_TPOT_penalty + λ2·Φ_OOM + λ3·Ψ_evict + Ψ_fastlane` (ms, SI-003).

## Terms (implement exactly; units per SI-003)
`S` is S_token. `S_state` is one saved copy of the recurrent state, and `c_state` is how many copies a request counts for: 3 on a prefill worker, 1 on a decode worker (SI-035). Both are 0 for attention-only models.

| Term | Definition |
|---|---|
| Pool gate | applies per worker, at deployment: a worker with `S_token / B_pool→P_i ≥ 1 / R_base(P_i)` runs with `enable_lookup: false`, has `pool_bandwidth_bps` = 0, and its `N_hit,pool` is 0. On all others, always count the pool hit as fetched (SI-002) |
| N_hit,pool | `max(0, pool_prefix_tokens − N_hit,HBM(P_i))` (SI-002) |
| N_compute | `N_total − (N_hit,HBM(P_i) + N_hit,pool)` |
| T_exec | `(Q_tokens(P_i) + N_compute) / (R_base(P_i)·(1 − η·ρ_SM(P_i)))` |
| T_transfer | `(N_hit,pool·S + S_state if N_hit,pool > 0)/B_pool→P_i + ((N_total − N_hit,HBM(D_j))·S + S_state) / (B_RDMA(P_i→D_j)·(1 − ρ_net(P_i,D_j)))` |
| T_TTFT | `T_exec + T_transfer` |
| T_TPOT_penalty | `N̂_out · (Bytes_weights + KV_active(D_j) + N_total·S + S_state) / (B_HBM_peak(D_j)·(1 − ρ_HBM(D_j)))` |
| Φ_OOM | `1/(1 − (U_KV(P_i)+ΔU_in)) + 1/(1 − (U_KV(D_j)+ΔU_total))`; **inf** if either projection > 0.92 (0.96 for P0). Both ΔU terms add `c_state·S_state` (SI-004) |
| Ψ_evict(n) | `max(0, ΔB_new − B_free(n))·(1 + 10·R_prot(n))`, summed over P_i and D_j; ΔB_new includes the state blocks (SI-005) |
| Ψ_fastlane | interactive: `0.25·Q_tokens(P_i) + 8.0·N_batch(D_j)` where N_batch = size of the active decode batch B_decode(D_j); non-interactive with Ψ ≥ 0.90 and `Q_tokens(P_i) < 1024`: `+500.0` |

## Inputs and where they come from
| Symbol | Source |
|---|---|
| Q_tokens | `PendingRequests`, the control plane's in-flight prefill ledger (V1 has no queued-token gauge; SI-057), cross-checked against `vllm:num_requests_waiting` × mean `vllm:request_prefill_kv_computed_tokens` |
| U_KV, N_batch, preemptions | vLLM V1 `/metrics` (`vllm:kv_cache_usage_perc`, `vllm:num_requests_running`, `vllm:num_preemptions_total`) via collector EWMA |
| N_hit,HBM(P_i), N_hit,HBM(D_j) | `GlobalBlockIndex.longest_prefix(prompt_hashes, node, tier="hbm")`; on a decode node only attention blocks count, without the saved-state rule (SI-058) |
| requests placed since the last poll | added to Q_tokens, U_KV, KV_active, B_free and N_batch by `Placer` from `PendingRequests` (SI-057). Callers pass the measured snapshot, which Ψ describes |
| pool_prefix_tokens, B_pool→P_i | `GlobalBlockIndex` tier `pool` + Mooncake transfer stats |
| B_RDMA, ρ_net | Mooncake transfer-engine goodput per link, NIC counters (EWMA) |
| ρ_SM, ρ_HBM | DCGM `DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_DRAM_ACTIVE` averaged over the replica's GPUs |
| R_base, B_HBM_peak, Bytes_weights, S_token, S_state, c_state | static per model/instance type in `config.py` (R_base calibrated by load test) |
| KV capacity | `NodeTelemetry.kv_token_capacity`: the worker's `num_gpu_blocks` × block size |
| B_free, R_prot | blocks that hold no KV at all, **not** vLLM's free count, which includes cached blocks and would keep Ψ_evict at 0; protected P0/P1 blocks over occupied blocks (SI-005) |
| N̂_out | `min(max_tokens, per-workload EWMA of observed output length)`, starting at 256 tokens (SI-055) |
| KV_active(D_j) | `U_KV(D_j)·KV_capacity_bytes(D_j)`, whatever the number of running requests (SI-035) |

## Implementation pattern
- Build per-node feature vectors from the immutable `ClusterSnapshot`, compute P-only terms once per prefill node (N_compute, T_exec, pool fetch, ΔB_P), D-only terms once per decode node (including the bytes it lacks), then broadcast to a `(|P|, |D|)` numpy matrix for T_transfer, Φ_OOM and Ψ_fastlane. Keep it a pure function: `score_pairs(features, snapshot, cfg) -> PairScores` (terms + cost).
- Use `np.inf` for invalid pairs; mask nodes that are not `WARM`, are `DRAINING`, or are in decode burst-yield for this request's traffic class (SI-025). If only yielding decode nodes can take the request, use them; hop then clamps its output. Leave out decode nodes that run `--max-num-seqs` requests, unless all of them do; the queue then keeps the request (SI-060).
- Tie-break deterministically: lexicographic `(cost, prefill_id, decode_id)`.
- No usable pair (both WARM, capacity known, link bandwidth above 0) → `Rejection(stage="place", reason="no_warm_workers")`; every usable pair beyond the OOM limit → `reason="oom_watermark_exceeded"` (SI-056).
- Steering counters are computed by re-running argmin with the term removed (SI-006/SI-007): `llm_cp_kv_blocks_protected_total{mechanism="eviction_avoided_routing"}` and `llm_cp_interactive_fasttrack_total{mechanism="placement_fast_lane_reserve"}` increment only when the term changed the decision. The same holds for `{mechanism="decode_burst_yield"}` when a yielding node would have been chosen (SI-024). `Placer.place` only returns the result; the queue counts it once per request at dispatch with `Placer.count_steering` (SI-006).
- Guard every denominator: ρ_HBM and ρ_net count as at most `place.saturation_cap` (SI-056), η is below 1, and a pair without bandwidth or capacity is not usable. For finite readings there is never a ZeroDivisionError, NaN or negative cost; the collector drops the others (SI-056).
- Return the chosen pair **and** its terms. The slack check and the queue/hop gates use T_TTFT as the predicted prefill time, and N̂_out decode steps without the (1 − ρ_HBM) factor as the predicted decode time (SI-020).

## Tests to have (test_placement.py)
- Each term in isolation against oracle literals (use `spec_oracle.py example placement`, vary one input; `example placement_hybrid` covers the recurrent state).
- Pool hits are fetched at any bandwidth above 0, and never at 0.
- Only what the decode node lacks is sent, and never less than one state copy.
- OOM barrier at 0.9199/0.9201 projected; P0 allowed to 0.96.
- Ψ_evict: zero when B_free ≥ ΔB_new; scales with (1 + 10·R_prot); placement moves to a node without protected overflow and increments `eviction_avoided_routing`.
- Interactive bias steers away from long queues/large decode batches; +500 reserve applies only at Ψ ≥ 0.90 for non-interactive on Q < 1024 and increments the counter only when it changes the choice.
- Determinism: same snapshot ⇒ same choice; ties broken by ids.
- Two decode nodes with the same U_KV and ρ_HBM but different batch sizes: an interactive request goes to the smaller batch.
- Property (hypothesis): cost is non-decreasing in Q_tokens, ρ_SM, ρ_HBM, ρ_net, U_KV, N_batch; never NaN.
