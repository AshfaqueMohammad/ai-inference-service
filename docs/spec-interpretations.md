# Spec interpretations

How this project resolves points that CLAUDE.md leaves open. SI-001 to SI-032 were copied from `.claude/skills/control-plane-architecture/reference/spec-interpretations.md`; this copy is the one the team owns. To change a decision, edit its entry here and update `spec_oracle.py` and the affected tests in the same change.

### SI-001 Cluster pressure Ψ aggregation
**Status:** adopted (default)

Ψ = max(U_KV, ρ_SM(Prefill), ρ_HBM(Decode)) uses EWMA-smoothed **means over WARM nodes** per pool; U_KV = max(mean U_KV(prefill pool), mean U_KV(decode pool)). Means reflect capacity the placer can still route into; a single hot node is handled by placement (Φ_OOM, Ψ_evict), not by global shedding.

### SI-002 Meaning of N_hit,pool
**Status:** adopted (default)

Pool hits are the Mooncake-resident contiguous prefix **beyond** P_i's HBM prefix: N_hit,pool(P_i) = max(0, pool_prefix_tokens − N_hit,HBM(P_i)), and become 0 when the recompute gate says recompute. Prevents double counting in N_compute = N_total − (N_hit,HBM + N_hit,pool).

### SI-003 Units and weights
**Status:** adopted (default)

Cost is in milliseconds. R_base in tokens/s, bandwidths in bytes/s, S_token in bytes/token (2·layers·kv_heads·head_dim·dtype_bytes, divided by TP if per-GPU), utilizations in [0, 1]. Ψ_fastlane constants (0.25, 8.0, 500.0) are taken as milliseconds. η, λ1, λ2, λ3 are tunables in `config.py` (defaults η=0.5, λ1=1.0, λ2=50.0 ms, λ3=5.0 ms/block) and are calibrated by load tests, not by CLAUDE.md.

### SI-004 ΔU terms and the OOM limit
**Status:** adopted (default)

ΔU_in = N_total·S_token / KV_capacity_bytes(P_i); ΔU_total = (N_total + N̂_out)·S_token / KV_capacity_bytes(D_j). Φ_OOM = inf when either projected utilization is **strictly greater** than 0.92 (0.96 for P0) or ≥ 1.

### SI-005 Ψ_evict scope
**Status:** adopted (default)

Ψ_evict(P_i, D_j) = Ψ_evict(P_i) + Ψ_evict(D_j) with ΔB_new(P_i) = ⌈(N_total − N_hit,HBM(P_i)) / block_size⌉ (computed and pool-fetched blocks both need HBM) and ΔB_new(D_j) = max(0, ⌈(N_total + N̂_out) / block_size⌉ − resident_blocks(D_j)). R_prot(n) = protected P0/P1 blocks / used blocks on n.

### SI-006 When `eviction_avoided_routing` increments
**Status:** adopted (default)

Only when the argmin **without** the λ3·Ψ_evict term would have chosen a different pair whose overflow hit a node with R_prot > 0. Increment by that pair's overflow blocks on protected nodes.

### SI-007 When `placement_fast_lane_reserve` increments
**Status:** adopted (default)

Only when the +500 reservation penalty changed the chosen prefill node. If every prefill node has Q < 1024 the penalty is uniform and nothing increments.

### SI-008 KV ceiling inputs
**Status:** adopted (default)

U_KV for the tiered ceiling is the decode-pool aggregate (decode HBM is where sessions live). ΔU = (N_total + max_tokens) / decode_pool_kv_capacity_tokens, evaluated **after** degradation. A ceiling rejection increments `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}` by ⌈(N_total + max_tokens)/block_size⌉.

### SI-009 Phase-split details
**Status:** adopted (default)

Prefill-bound: shed (`shed_pressure`) Free RAG requests with N_compute > 4096 unless H_cache > 0.7 or the turn is decode-heavy (max_tokens ≥ N_compute). Decode-bound: clamp every Free request's max_tokens to 512; shed Free requests whose *requested* max_tokens exceeds `high_output_tokens` (default 2048); relax RAG prefill shedding by using γ = 0 in WRED for RAG requests.

### SI-010 WRED base curve
**Status:** adopted (default)

P_base(c, Ψ) is the linear RED ramp: 0 for Ψ < Ψmin, (Ψ − Ψmin)/(Ψmax − Ψmin) in between, 1 for Ψ ≥ Ψmax. The drop decision uses an injected uniform draw u: shed if u < P_shed.

### SI-011 RAG chunk truncation
**Status:** adopted (default)

`rag_chunk_offsets` are `[start, end)` token offsets listed in **descending relevance**; truncation pops from the end of the list. Dropped chunks are assumed uncached; the cached prefix is cut at the earliest dropped chunk start (prefix caching is contiguous). N_max = `admit.n_max_prefill` (default 16384). B_prefill_cap is floored at 0. Truncated requests finish with outcome `degraded`.

### SI-012 Retry-After
**Status:** adopted (default)

upper = min(retry_max_s, retry_base_s · 2^(rank(c) + min(attempt, 4)) · (1 + 4·clip((Ψ − 0.80)/0.20, 0, 1))), rank P0=0…P5=5, attempt = recent consecutive rejections for the tenant (0 if unknown). Header value = max(1, ⌈u·upper⌉) with u ~ U(0, 1] from the injected RNG.

### SI-013 Marginal SLO gain
**Status:** adopted (default)

Latency excess is assumed to shrink with replica count as n/(n+1): gain_prefill = max(0, P99_TTFT − TTFT_SLO)/(n_P + 1); gain_decode = 256·max(0, P99_TPOT − TPOT_SLO)/(n_D + 1).

### SI-014 Admission check order
**Status:** adopted (default)

classify → Ψ → degrade (truncate, clamp) → tenant KV share cap → tiered KV ceiling → turn-1 trajectory → phase-split → WRED → slack. Cheap deterministic gates first; degradation before capacity checks so degraded requests are judged at their reduced size; randomized WRED late so deterministic reasons are reported precisely.

### SI-015 Limiter classifier precedence
**Status:** adopted (default)

When several ceilings are active, report the first in CLAUDE.md's order: kv_hbm_capacity, decode_hbm_bandwidth, prefill_sm_compute, interconnect_rdma_bw, policy_slo_or_fairness, else unconstrained. Exactly one label is 1.0.

### SI-016 Scaling inputs
**Status:** adopted (default)

R_P = number of WARM prefill replicas; Q_tokens(P) = sum over the pool. shed_rate values are per second over the last advisor window: prefill = admit sheds while prefill-bound or for N_compute > 4096; decode = decode-bound high-output sheds plus preemption-guard stream sheds.

### SI-017 Outcome counter semantics
**Status:** adopted (default)

Every request that reaches a terminal control-plane decision increments `llm_cp_requests_outcome_total` once: `rejected` with the rejecting stage; `degraded` (stage `admit`) when admitted with truncation or clamping and then completed; `completed` (stage `hop`) otherwise. Client disconnects and deadline aborts after admission are counted by `llm_cp_timeout_work_prevented_total` and excluded from outcomes (they are neither SLO successes nor control-plane rejections), except `queue_ttft_deadline_expired`, which is a queue rejection.

### SI-018 traffic_class tagging
**Status:** adopted (default)

Precedence: trusted `x-traffic-class` header or `cp.traffic_class_hint` → `batch` (non-streaming, batch API, or max_tokens ≥ 4096) → `rag_heavy` (is_rag with rag_tokens ≥ 4096, or N_total ≥ 8192) → `interactive` (streaming chat and agent turns).

### SI-019 Metadata contract
**Status:** adopted (default)

See the architecture skill: tenant/tier from trusted gateway headers; agent/RAG metadata in the `cp` body extension stripped before forwarding.

### SI-020 Deadlines and predictions
**Status:** adopted (default)

deadline_mono_ms = created_mono_ms + min(cp.deadline_ms, tier/class default from `config.slo`). predicted_prefill_ms = T_TTFT(P*, D*) and predicted_decode_ms = λ-free T_TPOT_penalty(D*) from the chosen placement; the queue-exit gate requires remaining ≥ both, the pre-decode gate requires remaining ≥ predicted_decode_ms.

### SI-021 Latency definitions
**Status:** adopted (default)

TTFT (ms) = first streamed content token time − created_mono_ms (includes queue and hop). TPOT (ms) = (t_last − t_first)/(n_output − 1) for n_output ≥ 2, observed once per request. Queue wait = dispatch time − enqueue time.

### SI-022 Guard cost units
**Status:** adopted (default)

n_compute_prefill at guard time = N_total − longest cached prefix found in `GlobalBlockIndex` on any node (cheap lookup; N_total if the index is unavailable). Buckets refill continuously at the tier's units/s with a burst capacity, both in `config.py`.

### SI-023 Queue ordering
**Status:** adopted (default)

Lanes: interactive = 0, rag_heavy = 1, batch = 2. Aging promotes a waiting item by one lane per 2000 ms but never into lane 0, so interactive always dispatches first. Within a lane, Deficit Round-Robin across tenants with quantum 4096 compute tokens; within a tenant, FIFO by (enqueued_mono_ms, n_compute_tokens). `queue_drr_yield` increments when a tenant is rotated because its deficit cannot cover its head request.

### SI-024 Fast-track counters
**Status:** adopted (default)

`queue_head_of_line_bypass` increments when an interactive item dispatches while an older non-interactive item is waiting. `decode_burst_yield` increments per deferred or clamped batch/rag_heavy hop.

### SI-025 Decode burst yield
**Status:** adopted (default)

While an interactive stream is active on D_j and ρ_HBM(D_j) > 0.88, new batch/rag_heavy hops avoid D_j (placement treats it as unavailable for them) or, if no other decode node is valid, have max_tokens clamped to 512. Yield ends when ρ_HBM(D_j) ≤ 0.88 or interactive TPOT on D_j is back within SLO.

### SI-026 Colocated execution
**Status:** adopted (default)

`colocated_no_hop` applies when N_total < 512 and U_KV(P*) + ΔU_total ≤ `hop.colocate_max_kv_usage` (default 0.80): send a normal streaming request (no `kv_transfer_params`) to the prefill instance; all blocks are tagged `colocated_local_execution`.

### SI-027 Straggler migration
**Status:** adopted (default)

`prefill_queue_migration` re-targets P_i* → P_k* before execution when Q(P_i*)/R_eff(P_i*) > T_migrate + T_exec(P_k*), where T_migrate is the time to move P_i*'s cached prefix blocks to P_k* over RDMA (0 if P_k* already holds them). Evaluated once at dispatch; no mid-prefill migration.

### SI-028 Inter-turn pinning backend
**Status:** adopted (default)

Prefer Mooncake Store leases/soft-pin for P0/P1 blocks on `finish_reason == "tool_calls"` with ttl 60 s; if the deployed Mooncake build has no pin API, keep a control-plane pin registry (Redis ZSET) and re-put blocks before TTL lapses. Restores on turn k+1 count `llm_cp_mooncake_pinned_hits_total`.

### SI-029 Block hashing
**Status:** adopted (default)

The control plane computes its own chained block hash over token ids (block size from the vLLM config) for both incoming prompts and `BlockStored.token_ids`, and keeps a vLLM-hash → CP-hash map to apply `BlockRemoved`. This is independent of vLLM's internal hash algorithm and seed.

### SI-030 Tokenizer
**Status:** adopted (default)

Token counts and block hashes need the model's tokenizer and chat template. `config.tokenizer.mode = "hf"` loads a local `tokenizer.json` + `tokenizer_config.json` (`CP_TOKENIZER__PATH`, the same files mounted into vLLM) and renders the chat template, so CP token ids equal vLLM's. `mode = "bytes"` (tests and fakes only) renders `"<|{role}|>\n{content}\n"` per message plus `"<|assistant|>\n"` and uses UTF-8 bytes as token ids. The fake vLLM worker implements both modes independently; a mode mismatch shows up as `llm_cp_cache_drift_tokens_total`.

### SI-031 Upstream discovery
**Status:** adopted (default)

`config.upstreams.discovery = "kubernetes"` (production) watches the EndpointSlices of the `vllm-prefill` and `vllm-decode` Services and derives each worker's API (`:8000`), bootstrap (`:8998`), KV-event (`:5557`/`:5558`) and DCGM endpoints. `"static"` (compose and Tier 1) reads `config.upstreams.static_workers`, a list of `{node_id, role, url, bootstrap_url, kv_events, kv_replay, dcgm_url}`. Both feed the same `WorkerRegistry`; new workers start COLD.

### SI-032 Mooncake backend adapter
**Status:** adopted (default)

The control plane reaches the pool only through `MooncakeBackend` (`batch_exists`, `pin`, `unpin`, `remove`, `stats`), selected by `config.mooncake.backend`: `store` (`MooncakeDistributedStore` client against `mooncake_master` at `mooncake-store:50051`), `fake-http` (the dev-only `fakes/mooncake` service) or `memory` (tests). Pin semantics follow SI-028 in every backend.

### SI-033 Labels of `llm_cp_cache_drift_tokens_total`
**Status:** adopted (at scaffold)

CLAUDE.md Part 3 §1.2 defines the metric without labels. It carries `node_id` and `direction` (`over_predicted` | `under_predicted`), as the observability-contract skill recommends: a counter cannot decrease, so the sign of the drift has to be a label, and the node shows which worker disagrees with the index.

### SI-034 Starting values that no spec or SI entry gives
**Status:** adopted (at scaffold), to be tuned or calibrated

`CPConfig` follows the group layout in the architecture skill plus two groups: `guard` (rate limits, `max_model_len`, traffic-class thresholds) and `model` (the cost model's model and GPU constants). These defaults were chosen at scaffold time and have no measurement behind them:

| Setting | Default | Basis |
|---|---|---|
| `slo.tpot_slo_ms` | 50 | the spec-oracle scaling example |
| `slo.default_deadline_ms` | 60 s interactive, 120 s rag_heavy, 600 s batch | long enough for about 1,000 output tokens at the TPOT target |
| `guard.max_model_len` | 131,072 | must be set to the workers' `--max-model-len` |
| `guard.default_max_tokens` | 1,024 | assumed when the client omits `max_tokens` |
| `guard.bucket_capacity_units` | 2,000,000 paid, 600,000 free | above the costliest valid request, 4 x 131,072 units |
| `guard.bucket_refill_units_per_s` | 200,000 paid, 20,000 free | placeholder |
| `queue.max_depth` | 1,024 | placeholder |
| `lifecycle.preemption_guard_resume_kv_usage`, `lifecycle.preemption_guard_resume_polls` | 0.90, 3 | the kv-cache-lifecycle skill's example |
| `lifecycle.sweep_interval_sec` | 5 | small next to the 60 s pin TTL |
| `lifecycle.idle_timeout_sec` | 600 | placeholder |
| `lifecycle.burstiness_cv_threshold` | 1.0 | the CV of Poisson arrivals |
| `lifecycle.warmup_prompt_tokens` | 64, 2,048, 8,192 | the vllm-mooncake-serving skill's "short, ~2K, ~8K" |
| `telemetry.ewma_alpha` | 0.3 | placeholder |
| `telemetry.label_top_n` | 50 | keeps label cardinality bounded above the dashboard's `topk(10)` |
| `redis.bucket_ttl_sec`, `redis.lease_margin_ms` | 3,600, 5,000 | placeholder |
| `upstreams.connect_timeout_sec` | 2 | placeholder |
| `model.s_token_bytes`, `model.weights_bytes`, `model.hbm_peak_bps` | 327,680; 1.41e11; 2.68e13 | derived for Llama-3-70B in BF16 on 8x H100 SXM |
| `model.r_base_tps` | 10,000 | placeholder; placement quality depends on calibrating it (Tier 4) |
