# Spec interpretations (defaults for ambiguous CLAUDE.md points)

These are the defaults Claude should apply when CLAUDE.md leaves something open. `/scaffold` copies this file into `docs/spec-interpretations.md`; the team owns that copy and may change decisions there (then update `spec_oracle.py` and tests in the same change). SI-033 and later exist only in that copy. SI-035 to SI-037 cover the recurrent state, block size and prefix-hit rule of the Qwen3.5-4B serving target; SI-055 to SI-058 cover placement; SI-059 covers what stays cached after a finished turn; SI-060 and SI-061 cover dispatch and eviction in the queue; SI-062 covers the scale-out alert. Each entry: the question, the default, and why.

### SI-001 Cluster pressure Ψ aggregation
Ψ = max(U_KV, ρ_SM(Prefill), ρ_HBM(Decode)) uses EWMA-smoothed **means over WARM nodes** per pool; U_KV = max(mean U_KV(prefill pool), mean U_KV(decode pool)). Means reflect capacity the placer can still route into; a single hot node is handled by placement (Φ_OOM, Ψ_evict), not by global shedding.

### SI-002 Meaning of N_hit,pool
Pool hits are the Mooncake-resident contiguous prefix **beyond** P_i's HBM prefix: N_hit,pool(P_i) = max(0, pool_prefix_tokens − N_hit,HBM(P_i)). Prevents double counting in N_compute = N_total − (N_hit,HBM + N_hit,pool). Always count the hit as fetched, because vLLM v0.34.0 always loads a longer one. The gate applies per worker, at deployment: a worker that fails it runs with `enable_lookup: false`, and its N_hit,pool is 0 (`pool_bandwidth_bps` = 0).

### SI-003 Units and weights
Cost is in milliseconds. R_base in tokens/s, bandwidths in bytes/s, S_token in bytes/token (2·full_attention_layers·kv_heads·head_dim·dtype_bytes), S_state in bytes per saved state copy (SI-035), utilizations in [0, 1]. Ψ_fastlane constants (0.25, 8.0, 500.0) are taken as milliseconds. η, λ1, λ2, λ3 are tunables in `config.py` (defaults η=0.5, λ1=1.0, λ2=50.0 ms, λ3=5.0 ms/block) and are calibrated by load tests, not by CLAUDE.md.

### SI-004 ΔU terms and the OOM limit
ΔU_in = (N_total·S_token + c_state·S_state) / KV_capacity_bytes(P_i); ΔU_total = ((N_total + N̂_out)·S_token + c_state·S_state) / KV_capacity_bytes(D_j), with KV_capacity_bytes = `num_gpu_blocks` · block_size · S_token and the c_state of the worker's role (SI-035). Φ_OOM = inf when either projected utilization is **strictly greater** than 0.92 (0.96 for P0) or ≥ 1.

### SI-005 Ψ_evict scope
Ψ_evict(P_i, D_j) = Ψ_evict(P_i) + Ψ_evict(D_j) with ΔB_new(P_i) = ⌈(N_total − N_hit,HBM(P_i)) / block_size⌉ + B_state (computed and pool-fetched blocks both need HBM) and ΔB_new(D_j) = max(0, ⌈(N_total + N̂_out) / block_size⌉ − resident_blocks(D_j)) + B_state, where resident_blocks(D_j) counts the contiguous attention blocks on D_j (SI-058). B_state = ⌈c_state·S_state / block_bytes⌉ is the recurrent-state blocks of one request: 9 on a prefill and 3 on a decode worker of the serving target (SI-035). B_free(n) counts blocks that hold no KV at all. vLLM's free count also includes cached blocks that no running request uses; with that count Ψ_evict would always be 0 on a node that passes the OOM limit. R_prot(n) = protected P0/P1 blocks / occupied blocks on n (in use or cached).

### SI-006 When `eviction_avoided_routing` increments
Only when the argmin **without** the λ3·Ψ_evict term would have chosen a different pair that overflows a node with R_prot > 0 which the chosen pair does not use. Increment by its overflow blocks on those nodes. Steering counters (this one, SI-007 and the moves in SI-024) are counted once per request, at dispatch.

### SI-007 When `placement_fast_lane_reserve` increments
Only when the +500 reservation penalty changed the chosen prefill node. If every prefill node has Q < 1024 the penalty is uniform and nothing increments.

### SI-008 KV ceiling inputs
U_KV for the tiered ceiling is the decode-pool aggregate (decode HBM is where sessions live). ΔU = (N_total + max_tokens + N_state) / decode_pool_kv_capacity_tokens, evaluated **after** degradation; U_pending is the same quantity summed over admitted requests that do not show in U_KV yet (SI-050). N_state = c_state·S_state / S_token is the recurrent state on a decode worker as token equivalents (SI-035). A ceiling rejection increments `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}` by ⌈(N_total + max_tokens + N_state)/block_size⌉.

### SI-009 Phase-split details
Prefill-bound: shed (`shed_pressure`) Free RAG requests with N_compute > 4096 unless H_cache > 0.7 or the turn is decode-heavy (max_tokens ≥ N_compute); every Free turn that is cache-warm or decode-heavy, RAG or not, also skips WRED. Decode-bound: clamp every Free request's max_tokens to 512; shed Free requests whose *requested* max_tokens exceeds `high_output_tokens` (default 2048); relax RAG prefill shedding by capping the WRED compute factor (N_compute/N_ref)^γ at 1 for RAG requests (γ = 0 would shed short requests more; SI-049).

### SI-010 WRED base curve
P_base(c, Ψ) is the linear RED ramp: 0 for Ψ < Ψmin, (Ψ − Ψmin)/(Ψmax − Ψmin) in between, 1 for Ψ ≥ Ψmax. The drop decision uses an injected uniform draw u: shed if u < P_shed.

### SI-011 RAG chunk truncation
`rag_chunk_offsets` are `[start, end)` token offsets listed in **descending relevance**; truncation pops from the end of the list. The cached prefix is cut at the earliest dropped chunk start, rounded down to a block boundary (prefix caching is contiguous); a chunk is kept when dropping it would not lower N_compute, as for one inside the cached prefix (SI-048). N_max = `admit.n_max_prefill` (default 16384). B_prefill_cap is floored at 0. Truncated requests finish with outcome `degraded`.

### SI-012 Retry-After
upper = min(retry_max_s, retry_base_s · 2^(rank(c) + min(attempt, 4)) · (1 + 4·clip((Ψ − 0.80)/0.20, 0, 1))), rank P0=0…P5=5, attempt = recent consecutive rejections for the tenant (0 if unknown). Header value = max(1, ⌈u·upper⌉) with u ~ U(0, 1] from the injected RNG.

### SI-013 Marginal SLO gain
Latency excess is assumed to shrink with replica count as n/(n+1): gain_prefill = max(0, P99_TTFT − TTFT_SLO)/(n_P + 1); gain_decode = 256·max(0, P99_TPOT − TPOT_SLO)/(n_D + 1).

### SI-014 Admission check order
verify the session turn (SI-054) → classify → Ψ → degrade (truncate, clamp) → tenant KV share cap → tiered KV ceiling → turn-1 trajectory → phase-split → WRED → slack. Cheap deterministic gates first; degradation before capacity checks so degraded requests are judged at their reduced size; randomized WRED late so deterministic reasons are reported precisely.

### SI-015 Limiter classifier precedence
When several ceilings are active, report the first in CLAUDE.md's order: kv_hbm_capacity, decode_hbm_bandwidth, prefill_sm_compute, interconnect_rdma_bw, policy_slo_or_fairness, else unconstrained. Exactly one label is 1.0.

### SI-016 Scaling inputs
R_P = number of WARM prefill replicas; Q_tokens(P) = sum over the pool plus the tokens waiting in the queue. shed_rate values are per second over the last advisor window: prefill = admit sheds while prefill-bound or for N_compute > 4096; decode = decode-bound high-output sheds plus preemption-guard stream sheds.

### SI-017 Outcome counter semantics
Every request that reaches a terminal control-plane decision increments `llm_cp_requests_outcome_total` once: `rejected` with the rejecting stage; `degraded` (stage `admit`) when admitted with truncation or clamping and then completed; `degraded` (stage `hop`) when only hop clamped it; `completed` (stage `hop`) otherwise. Worker failures have no outcome. Client disconnects and deadline aborts after admission are counted by `llm_cp_timeout_work_prevented_total` and excluded from outcomes (they are neither SLO successes nor control-plane rejections), except `queue_ttft_deadline_expired`, which is a queue rejection.

### SI-018 traffic_class tagging
Precedence: trusted `x-traffic-class` header → `batch` (non-streaming, batch API, or max_tokens ≥ 4096) → `rag_heavy` (is_rag with rag_tokens ≥ 4096, or N_total ≥ 8192) → `interactive` (streaming chat and agent turns). `cp.traffic_class_hint` comes from the client, so without the header it can lower the class these rules give (`interactive` > `rag_heavy` > `batch`) but never raise it: only the gateway raises priority.

### SI-019 Metadata contract
See the architecture skill: tenant/tier from trusted gateway headers; agent/RAG metadata in the `cp` body extension stripped before forwarding.

### SI-020 Deadlines and predictions
deadline_mono_ms = created_mono_ms + min(cp.deadline_ms, tier/class default from `config.slo`). From the chosen placement: predicted_prefill_ms = T_TTFT(P*, D*) and predicted_decode_ms = N̂_out · (Bytes_weights + KV_active(D*) + N_total·S_token + S_state) / B_HBM_peak. The queue-exit gate requires remaining ≥ their sum, the pre-decode gate requires remaining ≥ predicted_decode_ms. T_TPOT_penalty is not a prediction: its extra 1/(1 − ρ_HBM) makes it 10 times too high at ρ_HBM = 0.90.

### SI-021 Latency definitions
TTFT (ms) = first streamed content token time − created_mono_ms (includes queue and hop). TPOT (ms) = (t_last − t_first)/(n_output − 1) for n_output ≥ 2, observed once per request. Queue wait = dispatch time − enqueue time.

### SI-022 Guard cost units
n_compute_prefill at guard time = N_total − longest cached prefix found in `GlobalBlockIndex` on any prefill node or in the pool, but not on decode nodes, which prefill cannot read (cheap lookup; N_total if the index is unavailable). Look up only the blocks before the last block boundary below N_total, because vLLM always recomputes at least the last token. Buckets refill continuously at the tier's units/s with a burst capacity, both in `config.py`.

### SI-023 Queue ordering
Lanes: interactive = 0, rag_heavy = 1, batch = 2. Aging promotes a waiting item by one lane per 2000 ms but never into lane 0, so interactive always dispatches first. Within a lane, Deficit Round-Robin across tenants with quantum 4096 compute tokens; within a tenant, FIFO by (enqueued_mono_ms, n_compute_tokens). `queue_drr_yield` increments when a tenant is rotated because its deficit cannot cover its head request while another tenant could run.

### SI-024 Fast-track counters
`queue_head_of_line_bypass` increments when an interactive item dispatches while an older non-interactive item is waiting. `decode_burst_yield` increments per batch/rag_heavy hop that is deferred, clamped or moved to another decode node because of the yield (SI-025); placement counts a move only when the yielding node would have been chosen.

### SI-025 Decode burst yield
While an interactive stream is active on D_j and ρ_HBM(D_j) > 0.88, new batch/rag_heavy hops avoid D_j (placement treats it as unavailable for them) or, if no other decode node is valid, have max_tokens clamped to 512. Yield ends when ρ_HBM(D_j) ≤ 0.88 or interactive TPOT on D_j is back within SLO.

### SI-026 Colocated execution
`colocated_no_hop` applies when N_total < 512 and U_KV(P*) + ΔU_total ≤ `hop.colocate_max_kv_usage` (default 0.80): send a normal streaming request (no `kv_transfer_params`) to the prefill instance; all blocks are tagged `colocated_local_execution`.

### SI-027 Straggler migration
`prefill_queue_migration` re-targets P_i* → P_k* before execution when Q(P_i*)/R_eff(P_i*) > T_migrate + T_exec(P_k*). Prefill workers cannot copy KV from each other in v0.34.0, so T_migrate is the time in which P_k* loads from the pool what it does not have. Evaluated once at dispatch; no mid-prefill migration.

### SI-028 Inter-turn pinning backend
Pin the pool blocks of P0/P1 sessions on `finish_reason == "tool_calls"` with ttl 60 s. Mooncake v0.3.14 cannot pin an existing object, so the `store` adapter takes a read lease of 10 s and the sweeper renews it. The registry of pins is in process (SI-063). Restores on turn k+1 count `llm_cp_mooncake_pinned_hits_total`.

### SI-029 Block hashing
The control plane computes its own chained block hash over token ids (block size from the vLLM config) for both incoming prompts and `BlockStored.token_ids`, and keeps a vLLM-hash → CP-hash map to apply `BlockRemoved`. This is independent of vLLM's internal hash algorithm and seed. The block size is 576 (SI-036), and state blocks are tracked per cache group (SI-037).

### SI-030 Tokenizer
Token counts and block hashes need the model's tokenizer and chat template. `config.tokenizer.mode = "hf"` loads a local `tokenizer.json` + `tokenizer_config.json` (`CP_TOKENIZER__PATH`, the same files mounted into vLLM) and renders the chat template with `enable_thinking=false`, the workers' `--default-chat-template-kwargs`, so CP token ids equal vLLM's. A request that overrides `chat_template_kwargs` must be rendered with its own values. `mode = "bytes"` (tests and fakes only) renders `"<|{role}|>\n{content}\n"` per message plus `"<|assistant|>\n"` and uses UTF-8 bytes as token ids. The fake vLLM worker implements both modes independently; a mode mismatch shows up as `llm_cp_cache_drift_tokens_total`.

### SI-031 Upstream discovery
`config.upstreams.discovery = "kubernetes"` (production) watches the EndpointSlices of the `vllm-prefill` and `vllm-decode` Services and derives each worker's API (`:8000`), bootstrap (`:8998`), KV-event (`:5557`/`:5558`) and DCGM endpoints. `"static"` (compose and Tier 1) reads `config.upstreams.static_workers`, a list of `{node_id, role, url, bootstrap_url, kv_events, kv_replay, dcgm_url}`. Both feed the same `WorkerRegistry`; new workers start COLD.

### SI-032 Mooncake backend adapter
The control plane reaches the pool only through `MooncakeBackend` (`batch_exists`, `pin`, `unpin`, `remove`, `stats`), selected by `config.mooncake.backend`: `store` (`MooncakeDistributedStore` client against `mooncake_master` at `mooncake-store:50051`), `fake-http` (the dev-only `fakes/mooncake` service) or `memory` (tests). Pin semantics follow SI-028 in every backend.
