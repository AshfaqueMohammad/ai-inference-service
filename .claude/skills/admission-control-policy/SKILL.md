---
name: admission-control-policy
user-invocable: false
description: Guardrails, overflow gate and admission control for guard.py, admit.py and queue.py - 6-class P0-P5 taxonomy, tiered KV ceilings, effective-compute WRED, RAG chunk truncation and output clamping, turn-1 trajectory gate, prefill/decode phase-split shedding, per-tenant KV share caps, compute-weighted token buckets, goodput slack, RetentionScore queue eviction, DRR fair queuing, deadline gates and the Retry-After backoff contract. Use when implementing or changing request admission, rate limiting, shedding or queuing.
---

# Admission control policy (CLAUDE.md Part 3 §3, §4 guard/queue)

## Priority classes and per-class constants
| Class | Who | KV ceiling U_ceil | WRED Ψmin | Ψmax | γ |
|---|---|---|---|---|---|
| P0 | Paid, turn ≥ 2 (RAG or std agent) | 0.96 | 0.96 | 0.99 | 0.00 |
| P1 | Paid, turn 1, RAG | 0.93 | 0.92 | 0.97 | 0.35 |
| P2 | Paid, turn 1, std | 0.94 | 0.94 | 0.98 | 0.25 |
| P3 | Free, turn ≥ 2 | 0.88 | 0.87 | 0.93 | 0.50 |
| P4 | Free, turn 1, std | 0.86 | 0.84 | 0.91 | 0.50 |
| P5 | Free, turn 1, RAG | 0.82 | 0.78 | 0.87 | 0.85 |
RAG = `is_rag` or `rag_tokens > 0`. All values live in `config.py`, keyed by `PriorityClass`.

## Pipeline order (SI-014)
1. **Guard** (`guard.py`): validate payload (`invalid_payload`, 400) and `max_model_len` (`max_context_exceeded`, 400); compute-weighted token bucket per tenant with `cost_units = n_compute_prefill + 4·max_tokens` (`tenant_compute_bucket_exhausted`, 429, `llm_cp_tenant_isolated_total{gate="guard_compute_bucket"}`); stamp `RequestDeadline` and `traffic_class` (SI-018, SI-020, SI-022).
2. **Classify** P0–P5; compute Ψ = max(U_KV, ρ_SM(Prefill), ρ_HBM(Decode)) (SI-001).
3. **Degrade**:
   - Chunk truncation for P3 (Ψ ≥ 0.85), P5 (Ψ ≥ 0.80), P1 (Ψ ≥ 0.93) when `rag_chunk_offsets` exist: pop lowest-relevance chunks until `N_compute ≤ N_max·(1 − (Ψ − Ψ_trunc)/0.10)` (SI-011).
   - Clamp `max_tokens` to 512 for P3–P5 when Ψ ≥ 0.86 (and for all Free while decode-bound).
4. **Tenant KV share cap** when Ψ ≥ 0.85: `(KV_tenant + KV_incoming)/KV_cluster_total` ≤ 0.15 paid / 0.05 free, else 429 `tenant_kv_share_exceeded` + `llm_cp_tenant_isolated_total{gate="admit_kv_share_cap"}`.
5. **Tiered KV ceiling**: `U_KV + U_pending + ΔU ≤ U_ceil,c`, else 503 `kv_ceiling_exceeded` + `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}` (SI-008). U_pending is the ΔU of admitted requests that do not show in U_KV yet, from `PendingRequests`, without those bound for a decode worker that is not WARM (SI-050).
6. **Turn-1 trajectory gate** (turn == 1): `R_traj = k_avg·(N̄_std + p_rag·N̄_rag_chunks)`; shed `shed_turn1_gate` if `AvailableKVTokens < θ·R_traj` (θ_free 1.3, θ_paid 0.5).
7. **Phase-split**: prefill-bound (ρ_SM(P) > 0.93 and ρ_HBM(D) < 0.75) sheds uncached Free RAG with N_compute > 4096 unless H_cache > 0.7 or decode-heavy; every Free turn that is cache-warm or decode-heavy, RAG or not, also skips WRED; decode-bound (ρ_HBM(D) > 0.93 and ρ_SM(P) < 0.75) clamps/sheds high-output Free requests and relaxes RAG weighting (SI-009). Reason `shed_pressure`.
8. **Effective-compute WRED**: `P_shed = min(1, P_base(c,Ψ)·(max(1, N_compute)/2048)^γ_c)`, linear P_base (SI-010), injected RNG. Reason `shed_pressure`; `gate="admit"` timeout counter does not apply here.
9. **Slack**: `σ = (τ_JCT − T_elapsed) − T̂_E2E(r)` on the chosen placement; shed `shed_slo_slack` if σ < 0 (σ < −2500 ms for P0). Count `llm_cp_timeout_work_prevented_total{gate="admit", reason="insufficient_e2e_slack"}` and credit `llm_cp_saved_prefill_tokens_total{gate="admit"}` with N_compute.
10. **Reserve** tenant KV tokens (N_total + max_tokens + N_state, SI-051) in the `TenantKVLedger`; every exit path (completion, abort, eviction, expiry) releases exactly once.

Slack needs T̂_E2E from placement, so in code admission runs in two phases: steps 1–8 before placement, step 9 after `place()` returns, still under stage `admit`.

## Queue (queue.py)
- Lanes interactive > rag_heavy > batch with bounded aging (`aging_promotion_ms = 2000.0`, never into the interactive lane); DRR across tenants inside each lane with `quantum_tokens = 4096` (SI-023). Sort key inside a tenant: `(effective_priority, enqueued_mono_ms, n_compute_tokens)`.
- Overflow (queue full, or memory pressure: U_KV + U_pending > 0.96, SI-061): evict the lowest `RetentionScore = w_tier(c) + α·ln(1 + N_sunk) + β·H_cache − δ·(N_compute/1024)`. The evicted request gets 503 `evicted_by_higher_retention`; a new arrival that does not outscore the lowest queued item gets 503 `queue_full_low_retention`.
- Dispatch (SI-060): the next request leaves when a pair fits, its prefill worker has less than `queue.prefill_window_tokens` (2,304) of unfinished work, and its decode worker runs fewer than 128 sequences. Without room on decode it keeps its place until the next snapshot; lower lanes wait behind it, P0 included.
- Queue-exit gate before dispatch: `not await http_req.is_disconnected()` and `deadline.remaining_ms() ≥ predicted_prefill_ms + predicted_decode_ms`; failure aborts with `llm_cp_timeout_work_prevented_total{gate="queue_exit"}` and `llm_cp_saved_prefill_tokens_total{gate="queue_exit"}`; unless the client has gone, the failure is a 503 `queue_ttft_deadline_expired` rejection.
- On eviction or expiry, release the tenant KV reservation atomically and increment `llm_cp_ghost_entries_prevented_total{ghost_type="leaked_tenant_quota"}`.

## Backoff contract
All sheds return 503 (tenant caps 429) with `Retry-After` = exponential + full jitter scaled by priority class and Ψ (SI-012), plus `X-CP-Reject-Stage`, `X-CP-Reject-Reason`, `X-CP-Priority-Class`. Never return 200 with an error body. Envoy must not retry 503/429 from the control plane (retry storms); clients own retries.

## Tests to have (test_admit.py, test_queue.py)
- Classification for all six classes (turn 1 vs ≥ 2, RAG via flag or `rag_tokens`); a declared turn ≥ 2 of a session without an earlier admitted turn is turn 1 (SI-054).
- WRED: P_shed at Ψmin, midpoint, Ψmax; compute weighting (N_compute = 512/2048/8192) per γ; P0 γ = 0 independence.
- Ceiling boundary per class (e.g. P4 at U + ΔU = 0.8600 admits, 0.8601 rejects) with counter increments.
- Truncation drops tail chunks until under cap, cuts cached prefix at the earliest dropped chunk, outcome `degraded`.
- Clamp to 512 at Ψ = 0.86 for Free only; tenant cap 0.05/0.15 at Ψ ≥ 0.85 only; trajectory θ_free vs θ_paid; phase-split both modes.
- Slack with and without the P0 −2500 ms grace; Retry-After bounds with a seeded RNG.
- Queue: interactive bypass counter, DRR yield counter with two tenants, retention eviction order, exit gate on disconnect and on deadline, quota release exactly once.
Use `spec_oracle.py admission` for expected values.
