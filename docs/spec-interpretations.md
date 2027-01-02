# Spec interpretations

How this project resolves points that CLAUDE.md leaves open. SI-001 to SI-032 were copied from `.claude/skills/control-plane-architecture/reference/spec-interpretations.md`; this copy is the one the team owns. To change a decision, edit its entry here and update `spec_oracle.py` and the affected tests in the same change.

### SI-001 Cluster pressure Ψ aggregation
**Status:** adopted (default)

Ψ = max(U_KV, ρ_SM(Prefill), ρ_HBM(Decode)) uses EWMA-smoothed **means over WARM nodes** per pool; U_KV = max(mean U_KV(prefill pool), mean U_KV(decode pool)). Means reflect capacity the placer can still route into; a single hot node is handled by placement (Φ_OOM, Ψ_evict), not by global shedding.

### SI-002 Meaning of N_hit,pool
**Status:** adopted; the gate applies per worker since January 2027 (CLAUDE.md changed with the user's approval)

Pool hits are the Mooncake-resident contiguous prefix **beyond** P_i's HBM prefix: N_hit,pool(P_i) = max(0, pool_prefix_tokens − N_hit,HBM(P_i)). Prevents double counting in N_compute = N_total − (N_hit,HBM + N_hit,pool).

**Per worker, not per request.** vLLM v0.34.0 always loads a pool hit that is longer than its local one (`get_num_new_matched_tokens` in `mooncake/store/scheduler.py`), so placement always counts it as fetched. The only request field that skips the pool, `prompt_logprobs`, also skips the worker's own cache. What can be switched off is the lookup of a whole worker: `enable_lookup: false` in its `MooncakeStoreConnector` entry.

**When to switch it off:** when S_token / B_pool→P_i ≥ 1 / R_base(P_i). For the serving target, that is a pool link below 328 MB/s at the placeholder R_base of 10,000 tokens/s. At an assumed 10 Gbit/s (1.25 GB/s), lookup stays on up to an R_base of 38,000 tokens/s. The gate leaves out the state copy that comes with every hit, so well below that limit short hits are already slower than computing: up to 600 tokens at an R_base of 10,000, 1,900 at 20,000 and 6,400 at 30,000. Placement counts that time correctly. Check both the gate and the typical hit length once R_base and the pool link are measured. A worker without lookup still saves to the pool, but cannot restore pinned sessions from it (KV Protection #2).

**For the collector:** `pool_bandwidth_bps` is 0 exactly on workers without lookup, which it has to learn from their configuration. For the others it starts at the nominal bandwidth until a transfer has been measured.

### SI-003 Units and weights
**Status:** adopted (default)

Cost is in milliseconds. R_base in tokens/s, bandwidths in bytes/s, S_token in bytes/token (2·full_attention_layers·kv_heads·head_dim·dtype_bytes), S_state in bytes per saved state copy (SI-035), utilizations in [0, 1]. Ψ_fastlane constants (0.25, 8.0, 500.0) are taken as milliseconds. η, λ1, λ2, λ3 are tunables in `config.py` (defaults η=0.5, λ1=1.0, λ2=50.0 ms, λ3=5.0 ms/block) and are calibrated by load tests, not by CLAUDE.md.

### SI-004 ΔU terms and the OOM limit
**Status:** adopted (default)

ΔU_in = (N_total·S_token + c_state·S_state) / KV_capacity_bytes(P_i); ΔU_total = ((N_total + N̂_out)·S_token + c_state·S_state) / KV_capacity_bytes(D_j), with KV_capacity_bytes = `num_gpu_blocks` · block_size · S_token. c_state is the one of the worker's role: 3 for ΔU_in and 1 for ΔU_total (SI-035). Φ_OOM = inf when either projected utilization is **strictly greater** than 0.92 (0.96 for P0) or ≥ 1.

### SI-005 Ψ_evict scope
**Status:** adopted; B_free and R_prot defined in January 2027

Ψ_evict(P_i, D_j) = Ψ_evict(P_i) + Ψ_evict(D_j) with ΔB_new(P_i) = ⌈(N_total − N_hit,HBM(P_i)) / block_size⌉ + B_state (computed and pool-fetched blocks both need HBM) and ΔB_new(D_j) = max(0, ⌈(N_total + N̂_out) / block_size⌉ − resident_blocks(D_j)) + B_state, where resident_blocks(D_j) = N_hit,HBM(D_j) / block_size (SI-058). B_state = ⌈c_state·S_state / block_bytes⌉ is the recurrent-state blocks of one request: 9 on a prefill and 3 on a decode worker of the serving target (SI-035). The term applies at any R_prot, as in the formula; without protected blocks the factor is 1.

- **B_free(n)** counts the blocks that hold no KV at all. vLLM's own free count also includes cached blocks that no running request uses, and `vllm:kv_cache_usage_perc` is 1 minus that count. With it, no node that passes the OOM limit could overflow, and Ψ_evict would always be 0 (0 of 713,645 random cases).
- **R_prot(n)** = protected P0/P1 blocks / occupied blocks on n. Occupied means in use by a running request or cached, so the ratio stays in [0, 1] when idle agents hold most of the cache. The gauge `llm_cp_kv_protected_hbm_ratio` is a different ratio: protected blocks over all KV blocks.
- **For the collector:** occupied blocks are the cached ones, known from KV events, plus the blocks of requests that are not cached: KV that is still being loaded, the partly filled last block and the running state. U_KV cannot simply be added to the cached blocks, because most blocks of a running request are also cached.

### SI-006 When `eviction_avoided_routing` increments
**Status:** adopted; the count was corrected in January 2027

Only when the argmin **without** the λ3·Ψ_evict term would have chosen a different pair, and that pair overflows a node with R_prot > 0 that the chosen pair does not use. Increment by its overflow blocks on those nodes. This is an upper bound, because some of the evicted blocks would not have been protected ones. A node in both pairs does not count, because its blocks are evicted either way.

Like the other steering counters (SI-007 and the moves in SI-024), it is counted once per request, at dispatch. Until then the slack check can still shed the request, its deadline can expire, or it can be placed again (SI-057). `Placer.place` therefore only returns what changed, and the queue calls `Placer.count_steering`.

### SI-007 When `placement_fast_lane_reserve` increments
**Status:** adopted (default)

Only when the +500 reservation penalty changed the chosen prefill node. If every prefill node has Q < 1024 the penalty is uniform and nothing increments.

### SI-008 KV ceiling inputs
**Status:** adopted; U_pending built in January 2027 (SI-050)

The ceiling is U_KV + U_pending + ΔU ≤ U_ceil (CLAUDE.md Part 3 §3.1). U_pending is the ΔU of the admitted requests that U_KV does not show yet (SI-050). U_KV is the decode-pool aggregate (decode HBM is where sessions live). ΔU = (N_total + max_tokens + N_state) / decode_pool_kv_capacity_tokens, evaluated **after** degradation, where N_state = c_state·S_state / S_token is the recurrent state on a decode worker as token equivalents, 1,728 for the serving target (SI-035). A ceiling rejection increments `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}` by ⌈(N_total + max_tokens + N_state)/block_size⌉.

### SI-009 Phase-split details
**Status:** adopted; WRED relaxation changed by SI-049; WRED exemption approved by the user in January 2027 and now in CLAUDE.md Part 3 §3.4

Prefill-bound: a Free turn that is cache-warm (H_cache > 0.7) or decode-heavy (max_tokens ≥ N_compute, after degradation) is exempt, with or without RAG. It skips the phase-split shed and WRED, at any N_compute; every other check still applies to it. Of the other Free turns, RAG requests with N_compute > 4096 are shed (`shed_pressure`), and the rest go through WRED.

Decode-bound: clamp every Free request's max_tokens to 512; shed Free requests whose *requested* max_tokens exceeds `high_output_tokens` (default 2048); relax RAG prefill shedding by capping the WRED compute factor at 1 for RAG requests (SI-049).

Prefill-bound means Ψ > 0.93, where P_base is 1 for every Free class, so WRED sheds every Free request with at least 2,048 uncached tokens that is not exempt. The phase-split shed therefore still changes no outcome by itself; the exemption does. Ψ > 0.93 also clamps Free output to 512 tokens, so a decode-heavy turn has at most 512 uncached tokens.

The exemption does not depend on `is_rag`, because that is a client's claim and would otherwise be worth faking. On turn ≥ 2 a false claim gains nothing. On turn 1 a small gain remains for prompts under 2,048 uncached tokens, and it comes from the WRED table: at Ψ = 0.94 and 256 uncached tokens, P5 (γ = 0.85) is shed with probability 0.17 and P4 (γ = 0.50) with 0.35. In return, P5 is shed from a lower Ψ and has a lower KV ceiling.

### SI-010 WRED base curve
**Status:** adopted (default)

P_base(c, Ψ) is the linear RED ramp: 0 for Ψ < Ψmin, (Ψ − Ψmin)/(Ψmax − Ψmin) in between, 1 for Ψ ≥ Ψmax. The drop decision uses an injected uniform draw u: shed if u < P_shed.

### SI-011 RAG chunk truncation
**Status:** adopted; cached chunks and block boundaries changed by SI-048

`rag_chunk_offsets` are `[start, end)` token offsets listed in **descending relevance**; truncation pops from the end of the list. The cached prefix is cut at the earliest dropped chunk start, rounded down to a block boundary (prefix caching is contiguous). N_max = `admit.n_max_prefill` (default 16384). B_prefill_cap is floored at 0. Truncated requests finish with outcome `degraded`.

### SI-012 Retry-After
**Status:** adopted (default)

upper = min(retry_max_s, retry_base_s · 2^(rank(c) + min(attempt, 4)) · (1 + 4·clip((Ψ − 0.80)/0.20, 0, 1))), rank P0=0…P5=5, attempt = recent consecutive rejections for the tenant (0 if unknown). Header value = max(1, ⌈u·upper⌉) with u ~ U(0, 1] from the injected RNG.

### SI-013 Marginal SLO gain
**Status:** adopted (default)

Latency excess is assumed to shrink with replica count as n/(n+1): gain_prefill = max(0, P99_TTFT − TTFT_SLO)/(n_P + 1); gain_decode = 256·max(0, P99_TPOT − TPOT_SLO)/(n_D + 1).

### SI-014 Admission check order
**Status:** adopted (default)

verify the session turn (SI-054) → classify → Ψ → degrade (truncate, clamp) → tenant KV share cap → tiered KV ceiling → turn-1 trajectory → phase-split → WRED → slack. Cheap deterministic gates first; degradation before capacity checks so degraded requests are judged at their reduced size; randomized WRED late so deterministic reasons are reported precisely.

### SI-015 Limiter classifier precedence
**Status:** adopted (default)

When several ceilings are active, report the first in CLAUDE.md's order: kv_hbm_capacity, decode_hbm_bandwidth, prefill_sm_compute, interconnect_rdma_bw, policy_slo_or_fairness, else unconstrained. Exactly one label is 1.0.

### SI-016 Scaling inputs
**Status:** adopted (default)

R_P = number of WARM prefill replicas; Q_tokens(P) = sum over the pool, plus the uncached tokens that still wait in the queue (`Dispatcher.waiting_tokens`). Workers get little work in advance (SI-060), so without the waiting tokens the advisor would see no backlog. shed_rate values are per second over the last advisor window: prefill = admit sheds while prefill-bound or for N_compute > 4096; decode = decode-bound high-output sheds plus preemption-guard stream sheds.

### SI-017 Outcome counter semantics
**Status:** adopted (default)

Every request that reaches a terminal control-plane decision increments `llm_cp_requests_outcome_total` once: `rejected` with the rejecting stage; `degraded` (stage `admit`) when admitted with truncation or clamping and then completed; `degraded` (stage `hop`) when only hop clamped its output (SI-025); `completed` (stage `hop`) otherwise. Client disconnects and deadline aborts after admission are counted by `llm_cp_timeout_work_prevented_total` and excluded from outcomes (they are neither SLO successes nor control-plane rejections), and so are worker failures (SI-066), except `queue_ttft_deadline_expired`, which is a queue rejection.

### SI-018 traffic_class tagging
**Status:** adopted; hint limited to lowering the class in January 2027

Precedence: trusted `x-traffic-class` header → `batch` (non-streaming, batch API, or max_tokens ≥ 4096) → `rag_heavy` (is_rag with rag_tokens ≥ 4096, or N_total ≥ 8192) → `interactive` (streaming chat and agent turns). `cp.traffic_class_hint` comes from the client, so without the header it can lower the class these rules give (`interactive` > `rag_heavy` > `batch`) but never raise it: only the gateway raises priority.

### SI-019 Metadata contract
**Status:** adopted (default)

See the architecture skill: tenant/tier from trusted gateway headers; agent/RAG metadata in the `cp` body extension stripped before forwarding.

### SI-020 Deadlines and predictions
**Status:** adopted; the predicted decode time was corrected in January 2027

deadline_mono_ms = created_mono_ms + min(cp.deadline_ms, tier/class default from `config.slo`). The queue-exit gate requires remaining ≥ predicted_prefill_ms + predicted_decode_ms, the pre-decode gate requires remaining ≥ predicted_decode_ms. Both come from the chosen placement:

- predicted_prefill_ms = T_TTFT(P*, D*)
- predicted_decode_ms = N̂_out · (Bytes_weights + KV_active(D*) + N_total·S_token + S_state) / B_HBM_peak, which is the decode step time that CLAUDE.md Part 4 §3 gives the engine

T̂_E2E of the slack check is the sum of the two.

The decode time is not T_TPOT_penalty, as this entry first said. The penalty also divides by (1 − ρ_HBM), which is right for steering away from busy nodes but not for predicting a time. At ρ_HBM = 0.90 it is 10 times too high: 188 s instead of 19 s for 1,024 output tokens, with 20 GB of active KV. At the 90–95% utilization target, the gates would have aborted interactive requests (60 s deadline) above 160 to 330 output tokens.

### SI-021 Latency definitions
**Status:** adopted (default)

TTFT (ms) = first streamed content token time − created_mono_ms (includes queue and hop). TPOT (ms) = (t_last − t_first)/(n_output − 1) for n_output ≥ 2, observed once per request. Queue wait = dispatch time − enqueue time. Requests without streaming get neither TTFT nor TPOT, because they have no first token to time (SI-067). TPOT also needs two tokens that arrived at different times: an answer that comes in a single event would count as 0 ms.

### SI-022 Guard cost units
**Status:** adopted; decode nodes and the last block are left out since January 2027

n_compute_prefill at guard time = N_total − longest cached prefix found in `GlobalBlockIndex` on any prefill node or in the pool (cheap lookup; N_total if the index is unavailable). A prefix that only a decode node holds does not count, because no prefill worker can read it. The hit ends at or before the last block boundary below N_total, because vLLM always recomputes at least the last token. Guard and placement therefore look up only the blocks before that boundary. Cutting back a longer hit could end where no state is saved (SI-037). One case is ignored: for a prompt of k · 576 + 1 tokens, a prefill worker reuses one block less than predicted, because it leaves the last token of a hybrid model's prompt to the decode worker. Buckets refill continuously at the tier's units/s with a burst capacity, both in `config.py`.

### SI-023 Queue ordering
**Status:** adopted; DRR details added in January 2027

Lanes: interactive = 0, rag_heavy = 1, batch = 2. Aging promotes a waiting item by one lane per 2000 ms but never into lane 0, so interactive always dispatches first. Within a lane, Deficit Round-Robin across tenants with quantum 4096 compute tokens; within a tenant, FIFO by (enqueued_mono_ms, n_compute_tokens). A request costs its N_compute at admission.

`queue_drr_yield` increments when a tenant is rotated because its deficit cannot cover its head request while another tenant could run. A tenant on its own gets quanta until its request can run, and nothing is counted, because nobody was protected. A tenant whose head cannot run at all (SI-060) is passed over and keeps its deficit. Its own later requests in that lane wait as well, whatever their class: a P0 chat does not pass an older P2 chat of the same tenant that waits for memory. CLAUDE.md orders by time here, and ranks P0 only through admission, ceilings and RetentionScore.

### SI-024 Fast-track counters
**Status:** adopted; moved hops are counted since January 2027

`queue_head_of_line_bypass` increments when an interactive item dispatches while an older non-interactive item is waiting. `decode_burst_yield` increments per batch/rag_heavy hop that is deferred, clamped or moved to another decode node because of the yield (SI-025). Placement counts a move only when the yielding node would have been chosen. A hop that was moved and then clamped as well counts once.

### SI-025 Decode burst yield
**Status:** adopted (default)

While an interactive stream is active on D_j and ρ_HBM(D_j) > 0.88, new batch/rag_heavy hops avoid D_j (placement treats it as unavailable for them) or, if no other decode node is valid, have max_tokens clamped to 512. Placement predicts the decode time without that clamp, so hop, which clamps, uses min(N̂_out, 512) for its pre-decode gate. The slack check and the queue-exit gate run earlier and use the unclamped time, so they can refuse a request that would have fit after the clamp. That takes a workload whose mean output is above 512 tokens, and little time left. Hop supplies the set of yielding nodes, because it knows the active interactive streams and their TPOT. Yield ends when ρ_HBM(D_j) ≤ 0.88 or interactive TPOT on D_j is back within SLO.

The interactive TPOT of a node is the mean over its interactive streams. Each stream contributes the EWMA of its token gaps, and at least the time since its last token, so that a stalled stream shows. While no stream has a gap yet, the TPOT counts as not within SLO.

### SI-026 Colocated execution
**Status:** adopted (default); how blocks are counted was added in January 2027

`colocated_no_hop` applies when N_total < 512 and U_KV(P*) + ΔU_total ≤ `hop.colocate_max_kv_usage` (default 0.80): send a normal request without transfer parameters to the prefill instance; all blocks are tagged `colocated_local_execution`.

- ΔU_total uses the capacity of P* and the state copy of a running request (c_state of a decode worker), because P* decodes here. The request's own prefill load, which P* already has since dispatch, does not count a second time.
- The request occupies nothing on D*, so it counts only on P*, and not in U_pending, which is about the decode pool.
- A prompt of fewer than 512 tokens has no full block of 576, so its set of block hashes is empty. The block metrics therefore also count the partial block at the end of a prompt, which has no hash but is copied like the others. Without it, colocated requests would never show in `llm_cp_kv_blocks_skipped_copy_total`.

### SI-027 Straggler migration
**Status:** adopted; changed in January 2027, because v0.34.0 cannot move KV between prefill workers

`prefill_queue_migration` re-targets P_i* → P_k* before execution when Q(P_i*)/R_eff(P_i*) > T_migrate + T_exec(P_k*). Evaluated once at dispatch; no mid-prefill migration.

- **Q(P_i*)** leaves out the request's own tokens, which are already counted there at dispatch.
- **P_k*** must be WARM and idle, have a link to D*, and stay within the OOM limit. The cheapest peer wins. D* does not change.
- **No copy between prefill workers:** a `kv_producer` never pulls KV. P_k* uses what it has cached and what the pool holds, and computes the rest. T_migrate is the time of that pool load. So the migration plan has no `blocks_to_copy`; the blocks from the pool are `local_mooncake_zero_copy`.
- **Counting:** a migrated request has two plans, the migration and then the normal hop P_k* → D*. Each counts once in `llm_cp_hop_decisions_total`.

The queue places every request again at dispatch and gives a busy worker no further one (SI-060), so this should rarely happen.

### SI-028 Inter-turn pinning backend
**Status:** adopted; changed in January 2027 after reading the source of Mooncake v0.3.14, the version in the vLLM image

On `finish_reason == "tool_calls"`, the prompt blocks of a P0/P1 session that are in the pool are pinned for 60 s.

**Mooncake cannot pin an object that already exists.** Soft and hard pins can only be set by whoever writes the object, and vLLM writes without one. Only the control plane knows when a turn ends, and it does not hold the data, so it cannot write the blocks again either. This entry used to assume both.

What does work is the read lease:
- An existence check (`batch_is_exist`) protects an object from eviction for 10 s (`default_kv_lease_ttl` of the master). The `store` adapter pins by making that check, and the sweeper repeats it until the 60 s are over (SI-063).
- The adapter's `batch_exists` has to use `batch_probe_key`, which grants no lease. Otherwise every lookup would protect blocks nobody asked to keep.
- A lease cannot be given back. Unpinning only ends the renewal, and for up to 10 s more `remove` refuses the object (error -706). `force=True` would ignore the lease, but could take the block away from a worker that is reading it, so the evictor tries again later instead (SI-064).

Pinned blocks that a later turn loads from the pool count in `llm_cp_mooncake_pinned_hits_total`.

### SI-029 Block hashing
**Status:** adopted (default)

The control plane computes its own chained block hash over token ids (block size from the vLLM config) for both incoming prompts and `BlockStored.token_ids`, and keeps a vLLM-hash → CP-hash map to apply `BlockRemoved`. This is independent of vLLM's internal hash algorithm and seed. The block size is 576 (SI-036), and state blocks are tracked per cache group (SI-037).

### SI-030 Tokenizer
**Status:** adopted (default)

Token counts and block hashes need the model's tokenizer and chat template. `config.tokenizer.mode = "hf"` loads a local `tokenizer.json` + `tokenizer_config.json` (`CP_TOKENIZER__PATH`, the same files mounted into vLLM) and renders the chat template with `enable_thinking=false`, the workers' `--default-chat-template-kwargs`, so CP token ids equal vLLM's. A request that overrides `chat_template_kwargs` must be rendered with its own values. `mode = "bytes"` (tests and fakes only) renders `"<|{role}|>\n{content}\n"` per message plus `"<|assistant|>\n"` and uses UTF-8 bytes as token ids. The fake vLLM worker implements both modes independently; a mode mismatch shows up as `llm_cp_cache_drift_tokens_total`.

vLLM v0.34.0 rewrites messages and tools before it renders them (`renderers/chat_utils/chat_message.py`, `renderers/hf.py` and the chat `protocol.py`). The `hf` adapter has to repeat these steps, or its counts and block hashes will not match:

1. **Reasoning:** `reasoning_content` is used when `reasoning` is null. Assistant messages then carry the text under both names; other roles lose it.
2. **Message keys:** only `role`, `content`, `name`, `task`, `tool_calls` (assistant), `tool_call_id` (tool) and `tools` (developer) are kept besides the reasoning.
3. **Content parts:** `input_text`, `output_text`, `thinking` and `refusal` parts become `text` parts. If the template takes plain strings, the parts are joined with newlines.
4. **System messages:** a text part that starts with `x-anthropic-billing-header` loses its first line, and is dropped if nothing is left.
5. **Tool messages:** content made only of text parts becomes one string, joined with newlines.
6. **Tool calls:** `function.arguments` is parsed from a JSON string to an object. Null, empty, invalid or non-object arguments become `{}`, and an empty `tool_calls` list is removed.
7. **Developer messages:** if there is one and the template never mentions `developer`, they become `system` messages without `tools`. All system messages are then merged into one at the start, joined with a blank line. Without a developer message, nothing is merged.
8. **Tools:** each tool is re-serialized from vLLM's schema. Unknown keys are dropped, a missing `description` or `parameters` becomes null, and `strict` and `defer_loading` are left out when null. An empty list counts as no tools. Tools are rendered even with `tool_choice: "none"`, unless the workers run with `--exclude-tools-when-tool-choice-none`.

The adapter must raise `ValueError` for every failure to render, including Jinja's `TemplateError`. Guard catches nothing else, and any other exception would escape with the prompt in its traceback.

### SI-031 Upstream discovery
**Status:** adopted (default)

`config.upstreams.discovery = "kubernetes"` (production) watches the EndpointSlices of the `vllm-prefill` and `vllm-decode` Services and derives each worker's API (`:8000`), bootstrap (`:8998`), KV-event (`:5557`/`:5558`) and DCGM endpoints. `"static"` (compose and Tier 1) reads `config.upstreams.static_workers`, a list of `{node_id, role, url, bootstrap_url, kv_events, kv_replay, dcgm_url}`. Both feed the same `WorkerRegistry`; new workers start COLD.

### SI-032 Mooncake backend adapter
**Status:** adopted (default)

The control plane reaches the pool only through `MooncakeBackend` (`batch_exists`, `pin`, `unpin`, `remove`, `stats`), selected by `config.mooncake.backend`: `store` (`MooncakeDistributedStore` client against `mooncake_master` at `mooncake-store:50051`), `fake-http` (the dev-only `fakes/mooncake` service) or `memory` (tests). Pin semantics follow SI-028 in every backend. `remove` reports for each key whether it was removed, was not there, or is still leased.

### SI-033 Labels of `llm_cp_cache_drift_tokens_total`
**Status:** adopted (at scaffold)

CLAUDE.md Part 3 §1.2 defines the metric without labels. It carries `node_id` and `direction` (`over_predicted` | `under_predicted`), as the observability-contract skill recommends: a counter cannot decrease, so the sign of the drift has to be a label, and the node shows which worker disagrees with the index.

Only prefill nodes are compared, because `shared_hbm` is the hit on the prefill node. Decode workers also count hits in `vllm:prefix_cache_hits_total` (SI-058), which would otherwise all look like drift. Wrong index entries on decode nodes show in `llm_cp_ghost_index_drift_total`.

### SI-034 Starting values that no spec or SI entry gives
**Status:** adopted (at scaffold), to be tuned or calibrated

`CPConfig` follows the group layout in the architecture skill plus two groups: `guard` (rate limits, `max_model_len`, traffic-class thresholds) and `model` (the cost model's model and GPU constants). These defaults were chosen at scaffold time and have no measurement behind them:

| Setting | Default | Basis |
|---|---|---|
| `slo.tpot_slo_ms` | 50 | the spec-oracle scaling example |
| `slo.default_deadline_ms` | 60 s interactive, 120 s rag_heavy, 600 s batch | long enough for about 1,000 output tokens at the TPOT target |
| `guard.default_max_tokens` | 1,024 | assumed when the client omits `max_tokens` |
| `guard.bucket_capacity_units` | 2,000,000 paid, 600,000 free | above the costliest valid request, 4 x 131,072 units; startup fails below that, because such a request could never pass |
| `guard.bucket_refill_units_per_s` | 10,000 paid, 1,000 free | one prefill replica (SI-038): Paid equals its placeholder prefill speed, Free is a tenth |
| `guard.max_rag_chunks` | 1,024 | far above a real retrieval; truncating that many takes about 0.5 ms (SI-041) |
| `guard.max_id_chars` | 256 | far above a UUID (SI-041) |
| `place.output_tokens_prior`, `place.output_tokens_alpha` | 256, 0.05 | the output length CLAUDE.md Part 3 §4 uses to weigh the decode gain; averages about 20 requests (SI-055) |
| `place.saturation_cap` | 0.99 | limits 1/(1 − ρ) to 100 (SI-056) |
| `queue.max_depth` | 1,024 | placeholder |
| `queue.prefill_window_tokens` | 2,304 | one vLLM prefill step (SI-060) |
| `lifecycle.preemption_guard_resume_kv_usage`, `lifecycle.preemption_guard_resume_polls` | 0.90, 3 | the kv-cache-lifecycle skill's example |
| `lifecycle.sweep_interval_sec` | 5 | small next to the 60 s pin TTL |
| `lifecycle.idle_timeout_sec` | 600 | placeholder |
| `lifecycle.burstiness_cv_threshold` | 1.0 | the CV of Poisson arrivals |
| `lifecycle.warmup_prompt_tokens` | 64, 2,048, 8,192 | the vllm-mooncake-serving skill's "short, ~2K, ~8K" |
| `telemetry.ewma_alpha` | 0.3 | placeholder |
| `telemetry.label_top_n` | 50 | keeps label cardinality bounded above the dashboard's `topk(10)` |
| `redis.bucket_ttl_sec`, `redis.lease_margin_ms` | 3,600, 5,000 | placeholder |
| `admit.session_ttl_sec` | 3,600 | placeholder; an agent's pause between turns (SI-054) |
| `redis.sessions_in_memory_max` | 100,000 | about 31 MB per replica (SI-054) |
| `redis.retry_interval_ms` | 1,000 | at most one slow call per second during an outage (SI-042) |
| `admit.rejection_window_ms`, `admit.rejection_tenants_max` | 120,000, 10,000 | twice the longest `Retry-After`; bounds memory (SI-053) |
| `upstreams.connect_timeout_sec` | 2 | placeholder |
| `model.s_token_bytes`, `model.s_state_bytes`, `model.state_copies_prefill`, `model.state_copies_decode` | 32,768; 56,623,104; 3; 1 | derived for Qwen3.5-4B in BF16 from its `config.json` and the vLLM v0.34.0 source (SI-035) |
| `model.weights_bytes`, `model.hbm_peak_bps` | 8.41e9; 1.555e12 | text weights from the safetensors headers; A100 40GB datasheet |
| `model.r_base_tps` | 10,000 | placeholder; placement quality depends on calibrating it (Tier 4) |

### SI-035 Recurrent state of the hybrid serving target
**Status:** adopted (December 2026, with the move to Qwen3.5-4B on A100 40GB); c_state on decode workers corrected in January 2027; constants to be confirmed on Tier 4

8 of Qwen3.5-4B's 32 layers keep per-token KV. The other 24 (Gated DeltaNet) keep a state whose size does not depend on prompt length, so CLAUDE.md Part 3 §2 adds `S_state` and `c_state`:

- **S_state = 56,623,104 bytes** per saved copy. The raw state is 2,146,304 bytes per layer; vLLM pads it to the attention page size (2,359,296 bytes) and stores the 24 layers as three groups of 8, so a copy is exactly three KV blocks. Mooncake transfers the padded pages.
- **c_state** is the number of copies that one request counts for on a worker. It depends on the role:

| Worker | c_state | B_state | N_state | What the request holds |
|---|---|---|---|---|
| prefill | 3 | 9 blocks | 5,184 tokens | 1 to 4 copies while it prefills, then only the final state until decode has pulled its KV |
| decode | 1 | 3 blocks | 1,728 tokens | the latest state; a second one only during the step that enters a new block |

**Prefill:** 3 is a cautious value between those two phases. The peak is 4 because asynchronous scheduling, which is on by default, keeps the state of the chunk still in flight. When the prefill finishes, the scheduler frees every state but the last one before it hands the blocks to the connector. Replacing 3 by 1 or 4 moved the choice of prefill node in 3.6% and 1.7% of 15,000 random clusters.

**Correction:** this entry first used 3 on both. That number comes from `MambaSpec.max_memory_usage_bytes`, with which vLLM sizes its cache at startup. At runtime, `MambaManager.remove_skipped_blocks` frees a state as soon as the next one exists. With 3, a request looked 3,456 tokens larger on a decode worker than it is, and tenants would have reached their share cap too early.

Where each applies:
- Transfer and decode terms use one copy: only the latest state is sent and read.
- KV_active(D_j), the bytes that a decode step reads, is U_KV(D_j) · KV_capacity_bytes(D_j). U_KV counts the blocks that requests hold, and no idle cached ones.
- KV-occupancy quantities use the c_state of the worker they describe. That is prefill for ΔU_in and ΔB_new(P_i), and decode for ΔU_total, ΔB_new(D_j), the KV ceilings, tenant reservations and the tenant share cap.
- `avg_tokens_per_seq` for `theoretical_max_concurrency` includes the N_state of the node's role. The formula itself is unchanged.
- The trajectory gate's R_traj stays in prompt tokens, as CLAUDE.md defines it.
- The pool gate also leaves the state out (SI-002). At 10 Gbit/s and the placeholder R_base, that only matters for a pool hit of a single block; with a faster GPU it matters for longer ones.
- State blocks are not counted by `llm_cp_kv_blocks_transferred_total` or `llm_cp_kv_blocks_skipped_copy_total`, which count prompt blocks. Add S_state when comparing with `vllm:mooncake_bytes_transferred_sum`.

**To check on a real worker:** while one request with a 4,000-token prompt decodes its first 32 tokens, the worker should use 10 blocks (7 for attention, 3 for the state), not 16. After that it is 11.

### SI-036 Block size of 576 tokens
**Status:** adopted (December 2026)

vLLM v0.34.0 raises `--block-size` for hybrid models until an attention page can hold a state page: 2,146,304 bytes / 4,096 bytes per token and layer = 524 tokens, rounded up to a multiple of 64 = 576 (`_align_hybrid_block_size` in `vllm/platforms/interface.py`). Passing 64 would leave the workers on 576 and the control plane on 64, and no predicted hit would match. Both sides therefore set 576 explicitly.

Consequences: prefixes shorter than 576 tokens are never cached, and reuse is counted in steps of 576 tokens. `--prefix-match-unit 64` offers finer matching inside a block and is left for later tuning.

### SI-037 A prefix hit needs a saved state
**Status:** adopted (December 2026); decode workers became an exception in January 2027 (SI-058)

vLLM can resume from a cached prefix only where it holds the attention blocks and a saved state for all three state groups. It saves states at a few boundaries (the end of the prompt and where prompts branch), not at every block. `GlobalBlockIndex.longest_prefix` therefore takes the contiguous attention prefix and cuts it back to the last boundary with a saved state in every state group. N_hit,HBM, N_hit,pool and H_cache all use the result.

Decode workers are an exception. Every transfer brings them a state, so their attention blocks are enough, and N_hit,HBM(D_j) is the contiguous attention prefix (SI-058).

The groups come from vLLM's KV events: `BlockStored` carries `group_idx` and `kv_cache_spec_kind` (`"mamba"` for state), while `BlockRemoved` carries only `group_idx`, so the index remembers each group's kind per node.

### SI-038 First deployment: one prefill and one decode replica
**Status:** adopted (December 2026)

The cluster starts with one prefill and one decode replica, each on its own A100 40GB: two GPU nodes. Two replicas per GPU were rejected because the weights load twice, which leaves an estimated 9 GB of KV per replica instead of 27 GB. The next step is two of each on four GPUs: raise `prefill_count` and `decode_count` in Terraform, `replicas` in both vLLM Deployments, and the refill rates below.

What one replica per role changes:
- **Refill rates:** 10,000 units/s per Paid tenant and 1,000 per Free tenant. Paid equals one replica's placeholder `r_base_tps`, so recalculate both once that is measured.
- **Scale-in:** never drain the last WARM worker of a role. CLAUDE.md Part 3 §4 gives no minimum, and without one an idle cluster would stop serving after `idle_timeout_sec`.
- **Preemption guard:** unchanged. At 0.94 KV usage, or on a preemption, it drains the only decode worker. New requests then get 503 `no_warm_workers`, and `/readyz` fails, until usage stays below 0.90 for three polls. Running streams continue.
- **Restarts:** restarting or updating either worker stops new requests until it is WARM again. Use `maxUnavailable: 1` in the PodDisruptionBudgets; `minAvailable: 1` would block every node drain.
- **Routing:** there is only one (P, D) pair, so cache-aware choice, queue migration and the fast-lane reserve never change a decision. Test them on the compose and kind stacks, which keep two fake workers per role.

### SI-039 Arrival time, output budget and context limit
**Status:** adopted (December 2026)

- **Arrival:** `created_mono_ms` is when the ingress received the request, read before the body is parsed or tokenized, so TTFT and the deadline (SI-020, SI-021) include both.
- **Output budget:** `max_completion_tokens` wins over `max_tokens`, as in vLLM v0.34.0 (`build_tok_params`). When both are omitted, it is `guard.default_max_tokens`, limited to the room left in the context. The traffic class uses the same number.
- **The worker must receive it.** When a request has no output limit, vLLM generates up to the end of the context. `hop.py` therefore always sends the budget that was charged (or admit's clamp) in both fields.
- **Context limit:** `max_context_exceeded` when the prompt leaves no room for one token, or when prompt + budget exceeds `max_model_len`. In the second case alone, vLLM would silently shorten the output. It returns an error when the prompt or `max_tokens` by itself is over the limit, and when the prompt fills the context exactly.

### SI-040 Request fields the guard refuses
**Status:** adopted (December 2026), checked against the vLLM v0.34.0 chat protocol

Unknown body fields pass through to vLLM, except those that make it do other work than the guard counted. They are refused as `invalid_payload` unless null or the harmless value shown. The list is `REFUSED_REQUEST_FIELDS` in `config.py`; review it with every vLLM upgrade.

| Fields | Reason |
|---|---|
| `n` (1), `use_beam_search` (false) | several generations for one charge |
| `kv_transfer_params`, `ec_transfer_params`, `vllm_xargs` | name the engine and address that KV or encoder output is fetched from; `vllm_xargs` is merged into the same engine arguments |
| `truncate_prompt_tokens`, `chat_template`, `documents`, `add_generation_prompt` (true), `continue_final_message` (false), `add_special_tokens` (false) | vLLM would run a different prompt from the one counted and hashed |
| `prompt_logprobs`, `echo` (false) | vLLM skips the prefix cache, so the cached-prefix discount would be wrong |
| `cache_salt` | vLLM salts its block hashes and the control plane's index does not (SI-029), so predicted hits would not happen |
| `priority` (0) | scheduling order belongs to the control plane |
| `stream_interval` (1) | a large value holds chunks back, and hop checks the deadline and disconnects per chunk |
| `model` other than `model.served_model_name`, `reasoning_effort` outside vLLM's list | the worker would refuse the request after the tenant was charged |
| message content parts that are not text, or that hold a media key such as `image_url` or `image` | the workers run with `--language-model-only`; a part typed as text that also holds a media key can be counted one way and rendered another |
| `reasoning` or `reasoning_content` that is not a string | vLLM also accepts prompt embeddings there, which cannot be counted |

Other keys in a text part, such as `cache_control`, pass. `hop.py` must drop null fields before forwarding: guard reads null as "not set", but vLLM refuses it for `use_beam_search`, `echo`, `add_generation_prompt`, `continue_final_message`, `add_special_tokens` and `priority`.

`chat_template_kwargs` may set only `enable_thinking`. `reasoning_effort` is accepted; it also sets `enable_thinking`, as in vLLM's `build_chat_params`. Both are passed to the tokenizer, so the prompt is counted as the worker will render it (SI-030). A null or `"auto"` `enable_thinking` is not passed on, because vLLM drops both and uses its default; it still keeps `reasoning_effort` from turning thinking on.

### SI-041 `cp` metadata must fit the prompt
**Status:** adopted (December 2026); the limits on chunks and ids were added in January 2027 and are tunable

Refused as `invalid_payload`: a `session_id` or `agent_id` above `guard.max_id_chars` (256), more than `guard.max_rag_chunks` (1,024) chunks, `rag_chunk_offsets` that overlap or end after N_total, `rag_tokens` above N_total, and a `tool_schema_offset` at or after N_total. Adjacent chunks are fine. Otherwise truncation (SI-011) and segment attribution would miscount.

The number of chunks is limited because truncation runs on the event loop: 131,070 one-token chunks blocked it for tens of milliseconds, and the refund (SI-046) makes a rejected request free to repeat. Ids are limited because they stay in memory with the request: an id could otherwise be as large as the body, 4 MiB.

### SI-042 Compute buckets while Redis is unreachable
**Status:** adopted (December 2026)

On a Redis error or timeout, each control-plane replica enforces `capacity / n` and `refill / n` per tenant in memory, with n = `redis.control_plane_replicas` (default 1). Dividing both keeps the cluster-wide limit unchanged. `redis_degraded` and `redis_recovered` are logged once per transition, with the error type only.

After a failed call, every store call, KV reservations and sessions included, works in memory for `redis.retry_interval_ms` (1 s, counted from the start of that call). Then one call tries Redis again while the others still skip it, and the first answer ends the outage. Without this pause, a Redis whose connections hang would cost each request three connect timeouts, about 600 ms.

A command that Redis refuses, for example because a key has the wrong type, is not an outage: that call alone uses memory, `redis_command_failed` is logged, and there is no pause.

- **Extra units:** the in-memory bucket starts full, so a clean outage gives a tenant at most one extra burst. If Redis fails intermittently, both buckets refill and both are charged in turn, so the bound is about twice the limit.
- **Large requests:** with n > 1, a request that costs more than `capacity / n` cannot pass until Redis is back. Its 429 carries the fixed delay of SI-043.
- **Clock steps:** the Lua script uses the Redis server's clock and deliberately does not clamp a step backward. Clamping would stop a tenant's refill after a forward jump is corrected, until the clock catches up. Without it, a tenant gains at most step x refill.

A bucket's Redis key lives at least as long as a full refill, and forever when the refill rate is 0. An expired key is a full bucket, so a shorter life would hand out free units.

### SI-043 Retry-After on guard rejections
**Status:** adopted (December 2026); the jitter settings are tunable

SI-012 covers load shedding. Guard rejections have no Ψ, so they use ⌈wait + u · max(`guard.retry_jitter_min_s`, `guard.retry_jitter_ratio` · wait)⌉ seconds, with u ~ U[0, 1) from the injected RNG and defaults of 2 s and 0.5:
- **429:** wait is the time until the bucket can cover this request. It is not capped, and the jitter only adds to it.
- **400, a bucket with no refill, or a cost above the bucket (SI-042):** waiting for a refill cannot help, so wait = `guard.retry_after_unresolvable_s` (60 s, the SI-012 maximum). That slows blind retries without stalling a client that fixes its request.

### SI-044 Rejections before classification
**Status:** adopted (December 2026)

A body that is too large or cannot be parsed is classified by the `cp` defaults: turn 1, no RAG, `workload_type=chat`. That makes it P2 for Paid and P4 for Free, so the header and the metric label always hold a real class. The tier comes from the gateway headers. The error message names the field and the kind of error, never the value or a key chosen by the client.

### SI-045 Body size limit and CPU-heavy guard work
**Status:** adopted (December 2026); the limit is tunable

A body over `guard.max_body_bytes` (4 MiB) is refused as `invalid_payload` before it is parsed, since a refused request costs the tenant nothing. So are `NaN`, `Infinity` and numbers too large for a float anywhere in the body: they are not valid JSON, and the request to the worker could not be encoded. A full 131,072-token prompt of English text is about 0.5 MB; the rest leaves room for JSON escaping, tool schemas and RAG metadata.

- **The ingress must also stop reading at this size.** `parse_request` sees the body only once it is in memory.
- **Threads:** `parse_request` and `validate` (field checks, rendering, tokenizing, hashing) use no index, clock or metrics, so the ingress runs them in a worker thread. `stamp` and `charge_compute` stay on the event loop. `validate` refuses an over-long prompt before hashing it.
- **What a thread does not fix:** parsing the JSON holds Python's global lock, so the event loop waits for it even then. A 3.9 MB body of 135,000 empty messages stalled the loop for about 57 ms on a development laptop; one long text of the same size parses in about 1 ms. The size limit is what bounds this, so lower it if such stalls show up.

### SI-046 Refund when a later stage rejects
**Status:** adopted and built (January 2027); the queue calls it for its own rejections, and main has to for those of admit and place

Guard charges the compute bucket before admission. When admit, place or queue rejects the request, the whole charge goes back to the tenant, because no GPU work was done and a retry would otherwise pay twice.

- Return the units that were charged, not a cost recomputed after truncation or clamping.
- Refund each request at most once, on the path that releases its KV reservation, and never above the bucket's capacity.
- Return the units to the store that was charged: Redis, or the in-memory fallback (SI-042).
- Client disconnects and deadline aborts are not rejections (SI-017) and keep their charge. `queue_ttft_deadline_expired` is a rejection, so it is refunded.
- `charge_compute` returns a `ChargeReceipt`, and `release_and_refund` in `guard.py` undoes the charge and the KV reservation together. The receipt remembers that it was used, before the store is called, so a lost reply cannot lead to a second refund. The refund is also made when the release before it fails or is cancelled.
- If the charge was made in Redis and Redis is unreachable, or skipped after a failure (SI-042), the refund is dropped and logged as `refund_dropped`. The bucket's normal refill makes up for it.

### SI-047 Request-count limits belong to the gateway
**Status:** adopted (January 2027)

Guard limits compute, not the number of requests: at the default Free rates, requests of 14 units can run at about 70 per second after the burst. Envoy therefore enforces a per-tenant requests-per-minute limit next to its token budget. The numbers per tier are chosen when the gateway is built. These 429s never reach the control plane, so they appear in Envoy's metrics and not in `llm_cp_requests_rejected_total`.

### SI-048 Chunk truncation with a cached prefix
**Status:** adopted (January 2027); amends SI-011

Dropping a chunk inside the cached prefix cuts the prefix there, which raised N_compute instead of lowering it. The request's counts and hashes also no longer matched its prompt.

- **Which chunks:** one pass from the end of the list while N_compute > B_prefill_cap. A chunk stays if dropping it would not lower N_compute, or would empty the prompt. Because it is a single pass, it can stop slightly above the cap although another drop would fit by then (20 of 14,109 random cases, by at most 556 tokens). This is accepted.
- **Cached prefix:** cut at the earliest dropped chunk start, rounded down to a block boundary. As in guard (SI-022), it also ends at a block boundary before the last token.
- **Token ids:** hashes after the first cut change, so guard keeps the prompt's ids (4 bytes each) for requests that carry `rag_chunk_offsets`. They are prompt content: never logged, and left out of `repr` and comparisons. Admission drops them again when it drops no chunk.
- **Result:** n_total, n_hit, block hashes, ids, `rag_tokens` and the remaining offsets all describe the shorter prompt. The priority class is fixed before degradation and does not change. The offsets in the request body (`cp.rag_chunk_offsets`, `cp.tool_schema_offset`) still describe the original prompt, so later stages must not use them for a shortened request. They can derive the shifted `tool_schema_offset` from `AdmitDecision.dropped_chunks`.
- **For hop:** when `ctx.token_ids` is set, the workers must run those ids. A vLLM v0.34.0 chat request takes them in `kv_transfer_params["prompt_token_ids"]` and then does not render `messages`; tool parsing still works (`_reused_prompt_token_ids` in `vllm/renderers/online_renderer.py`). Hop must send them on **both** the prefill and the decode call, and on the single call of a colocated request. Clients cannot set the field (SI-040).
- **Limit:** a hit also needs a saved recurrent state (SI-037), and there may be none at the new cut. The workers can then reuse less than N_hit, so admission's N_compute is a lower bound. Placement looks up the new hashes and sees the real value per node.

### SI-049 WRED while decode-bound
**Status:** adopted (January 2027); amends SI-009

γ = 0 made short RAG requests more likely to be shed, the opposite of relaxing: P5 at Ψ = 0.94 with 256 uncached tokens went from 0.17 to 1.00. While decode-bound, RAG requests use the factor min(1, (max(1, N_compute)/N_ref)^γ_c) instead. A long prompt no longer raises the probability, a short one still lowers it, and the result is never above the normal one.

Only P1 benefits. Decode-bound means Ψ > 0.93, where P_base of P3 and P5 is already 1, so the cap on the factor changes nothing for them; P0 has γ = 0.

### SI-050 Cluster KV terms in admission
**Status:** adopted (January 2027)

All of them describe the decode pool:
- The denominator of ΔU is the summed `kv_token_capacity` of the WARM nodes.
- AvailableKVTokens_cluster = Σ max(0, 1 − U_KV) · capacity over the WARM nodes.
- U_KV of the tiered ceiling is the mean over the WARM nodes.
- KV_cluster,total of the tenant cap and of `llm_cp_tenant_kv_share_ratio` also includes DRAINING nodes. KV_tenant counts the reservations on them, so leaving them out would refuse tenants that are under their cap.

A role without WARM nodes adds 0 to Ψ. Without a WARM decode node the share, ceiling and trajectory checks are skipped, so that placement can report the precise `no_warm_workers`.

**Turn-1 gate:** at 823,680 tokens (one decode node) it cannot fire, because the ceiling refuses first. The ceiling leaves at least (1 − U_ceil) · capacity free, plus the request itself (1,730 tokens or more). That is below θ · R_traj only when the capacity is under about 322,000 tokens for P4, 250,000 for P5, 271,000 for P2 and 232,000 for P1.

**U_pending** is the sum of ΔU over the admitted requests that U_KV does not show yet. Requests bound for a decode worker that is not WARM are left out, because U_KV and the capacity leave that worker out too. `PendingRequests` in `collector.py` keeps the list:
- A request joins it right after the admission checks, before anything is awaited, so that a burst sees itself. It leaves when it ends, for whatever reason, or at the latest 5 s after its deadline (`redis.lease_margin_ms`, as in SI-051), so that an end that nobody reported cannot block capacity for good.
- Admission reads the snapshot after its last wait, so that it belongs to the same poll as the list.
- U_KV is smoothed (90% of a step takes about 7 polls, or 3.5 s at α = 0.3 and 500 ms). So a request does not vanish at the first poll that shows it. From the start of its KV transfer, its share shrinks by the factor 1 − α per poll, as fast as it grows in U_KV.
- Only the ceiling uses U_pending. Ψ and the trajectory gate describe measured load.

Before this was built, 30 Free RAG requests of 30,000 tokens were all admitted against one snapshot with U_KV = 0.5, for a projected 1.66 against P5's ceiling of 0.82.

### SI-051 Tenant KV ledger
**Status:** adopted (January 2027)

- **Size and lease:** a request reserves N_total + max_tokens + N_state after degradation, with the N_state of a decode worker (SI-035). The lease is the time left to its deadline plus `redis.lease_margin_ms`, so a reservation that is never released frees itself. `renew` extends a lease and never shortens it. Both Redis keys of a tenant expire at its latest lease end.
- **Request ids:** generated by main, never taken from a client. `reserve` accepts an id that already holds a reservation without counting it again, so a repeated id would bypass the cap.
- **Cap:** ⌊share · KV_cluster,total⌋ tokens from Ψ ≥ 0.85, computed once in `admit`. The pure check uses it first, for the reason order of SI-014. `reserve` then enforces the same number atomically, and a refusal there is the same 429.
- **Mirror:** each replica also keeps its own reservations in memory at all times. A reservation is taken there first and then in Redis; either can refuse. A tenant's total is the larger of the two.
- **Redis unreachable:** the mirror decides alone, with the cap divided by `redis.control_plane_replicas`. The pause after a failure is the one of SI-042.
- **Recovery:** reservations taken during the outage are not copied to Redis. This replica keeps counting them until they are released or expire; other replicas do not see them. A release that Redis missed is sent with the tenant's next ledger call, if Redis may hold the reservation, and forgotten once its lease has ended.
- **Accuracy around an outage:** with one replica the cap stays exact. With more, a tenant can hold up to twice its cap, because the reservations from before, during and after the outage are not all known to every replica.
- **`llm_cp_tenant_kv_share_ratio`** is updated on reserve and release. The `telemetry.label_top_n` largest tenants are named and the rest are summed as `__other__`, per tier. A tenant is dropped at the first update, by any tenant, after the latest lease end this replica knows for it. Releases by other replicas, and single leases that expire, show only at this replica's next update for that tenant. The sweeper (lifecycle) should refresh the gauge.

### SI-052 Slack
**Status:** adopted (January 2027)

`cp.jct_budget_ms` is what was left of the agent's job budget when the request arrived, so σ = jct_budget_ms − (now − created_mono_ms) − T̂_E2E. The request is shed when σ < 0, or σ < −2500 for P0. Without a budget there is no check.

### SI-053 Backoff attempt
**Status:** adopted (January 2027); the window is tunable

`attempt` in SI-012 is the tenant's number of consecutive rejections. Only dispatch from the queue resets the count. If an earlier stage did, a request that passes it and is then rejected again and again would never back off. The session is registered at the same moment (SI-054). The count is also forgotten `admit.rejection_window_ms` after the last rejection, which has to be longer than `retry_max_s`: clients that wait as told would otherwise always start again at 0.

The count is only a hint, so it stays in process, for at most `admit.rejection_tenants_max` tenants. Admit, place and queue add their rejections to the same `AdmissionController.rejections`.

### SI-054 Verified session turns
**Status:** adopted (January 2027, CLAUDE.md Part 3 §3.1); the expiry and the memory limit are tunable

`cp.session_turn` is a client's claim, and turn ≥ 2 gives a better class. It counts only if the tenant's `cp.session_id` has had a turn admitted within `admit.session_ttl_sec` (3,600 s). Otherwise, or without a session id, the request is turn 1 for every rule: class, truncation, ceiling, WRED, trajectory gate and Retry-After. `decision.ctx.session_turn` is then 1 as well, and later stages read that one.

- **Recording:** at dispatch. Recording earlier would let a client register a session with a request that is then shed, also by the queue. Every admitted turn restarts the expiry.
- **Lookup:** only for a claimed turn ≥ 2. The replica asks its own memory first, and Redis only for a session that it does not know, for example after a restart or when another replica admitted it.
- **Redis unreachable:** an unknown session is turn 1. A turn admitted during the outage is known only to this replica until the session's next admitted turn.
- **Storage:** one key per session, `cp:{tenant}:session:<digest>`. The id is client text of any length, so only its 128-bit digest is kept, and it is never logged. Each replica remembers at most `redis.sessions_in_memory_max` sessions and forgets the longest idle one first.
- **Guard:** runs before this check, so the priority class on its own rejections is the claimed one. There it is only a label and a header.
- **Limit:** this stops false claims on new sessions only. A client that reuses one `session_id` for unrelated requests still counts as active, and the value of a turn above 2 is not checked. New sessions are limited only by the compute bucket, so the gateway's requests-per-minute limit (SI-047) and the memory of Redis have to allow for one key per new session and hour.

### SI-055 Estimated output length
**Status:** adopted (January 2027); both settings are tunable

N̂_out = min(max_tokens, mean output length of the request's `workload_type`). The mean is an EWMA with α = `place.output_tokens_alpha`, kept in process. It starts at `place.output_tokens_prior` (256) instead of at max_tokens: many clients send a large max_tokens by habit, and the predicted decode time would then fail the deadline gates until the first requests had finished.

Hop reports the output tokens of every stream that ends normally (`stop`, `length` or `tool_calls`). Aborted streams are left out, because their length says nothing about the request.

### SI-056 Usable pairs and saturated readings
**Status:** adopted (January 2027); the cap is tunable

A (P_i, D_j) pair is usable when both nodes are WARM with a known KV capacity and `ClusterSnapshot.links` has a bandwidth above 0 for it. The two rejections follow from that:
- `no_warm_workers`: there is no usable pair.
- `oom_watermark_exceeded`: there are usable pairs, and every one exceeds the OOM limit of SI-004. Only this limit makes a usable pair infinitely expensive.

ρ_HBM and ρ_net count as at most `place.saturation_cap` (0.99) in 1/(1 − ρ). CLAUDE.md's formulas have no such cap; it changes their result only above 0.99. A saturated node or link is then expensive, but still usable when there is no other. Without the cap, a network card that reads 1.0 for 10 s would raise the predicted transfer time about 1,250 times through the EWMA, and further with every poll. With one prefill and one decode worker (SI-038), every request would be refused, for a reason that has nothing to do with memory.

**For the collector:** `links` needs an entry for every pair of WARM nodes. Until a link has carried a transfer, use its nominal bandwidth; otherwise the pair is never chosen and never measured. Drop readings that are not finite: a node with a NaN would win every placement, and one NaN stays in an EWMA for good. A node's `state` must follow the worker registry at once, not at the next poll, because the preemption guard drains a node "immediately" (CLAUDE.md Part 3 §4).

### SI-057 Requests placed since the last poll
**Status:** adopted (January 2027, CLAUDE.md changed with the user's approval); built with the queue and hop, the collector still has to report its polls

Placement reads one snapshot, so on its own it does not see the requests it has placed since the last poll. All of them go to the same pair, and together they can exceed the OOM limit. With every worker at U_KV = 0.5 and one pair, 30 requests of 30,000 tokens were all placed, for a projected 1.78 on the prefill node and 1.66 on the decode node. The limit is 0.92.

CLAUDE.md Part 3 §2 therefore counts them in every per-node load input. `Placer` adds them itself from `PendingRequests`, so a caller always passes the measured snapshot. Ψ is computed from that snapshot, because it describes measured load, also in the fast-lane rule.

**When a request belongs to a node:** from its dispatch. Until then its placement is only a forecast, which is made again at dispatch (SI-006).

| Input | Counts |
|---|---|
| Q_tokens(P_i) | requests dispatched to P_i and not yet prefilled, plus an equal share of the waiting tokens that run before this one |
| U_KV, B_free of P_i | its dispatched requests, until the transfer starts |
| U_KV, KV_active, B_free, \|B_decode\| of D_j | its dispatched requests |

- Shares in U_KV, B_free and \|B_decode\| fade as in SI-050: on the prefill node from dispatch, on the decode node from the start of the transfer.
- Waiting tokens matter only on arrival, for the slack check. They are everything in the lanes above, the tenant's own backlog b, and at most r · 4096 tokens of every other tenant in the lane, where r = ⌈(b + N_compute)/4096⌉ is the number of DRR rounds the request needs. Otherwise one tenant's backlog would make the slack check shed the agents of all others. At dispatch nothing runs before the request, so there are none.
- Waiting requests hold no memory on a node yet. The KV ceilings limit their total through U_pending (SI-050), and dispatch checks each node again.

**Hop** calls `Dispatcher.prefilled` when the prefill response arrives, and `decoding` when it sends the decode request. `migrated` gives a request a new pair, and `colocated` takes it off the decode worker. Main reports the end (SI-060).

**For the collector:** call `PendingRequests.polled` for each node that was polled successfully, without an await between that and the swap of the snapshot. Smooth |B_decode| and B_free like U_KV, with the same α, and fill Q_tokens from `queued_tokens`.

### SI-058 Decode workers keep the KV of earlier turns
**Status:** adopted (January 2027, CLAUDE.md changed with the user's approval); read in the v0.34.0 source, not run

Decode workers run `MooncakeConnector` alone, without `MooncakeStoreConnector`. For the next turn of a session, a decode worker then reuses the attention blocks it still holds, and the prefill worker sends only the rest plus one state copy:
- vLLM reuses attention blocks without a saved state only if every configured connector supports it (`supports_divergent_local_hybrid_hits`). `MooncakeConnector` does on a `kv_consumer`, v0.34.0's `MooncakeStoreConnector` does not.
- With both connectors, a hit would also need a saved state (SI-037). Decode receives only the state after N_total − 1 tokens, and vLLM keeps a state only at a block boundary. That leaves one in 576 prompts, so practically every turn would send the whole prompt.

N_hit,HBM(D_j) is the contiguous prefix of attention blocks on D_j, up to the last block boundary below N_total. T_transfer, ΔB_new(D_j) and the delta copy of hop all use it. Estimated for a link that carries 1 GB/s (10 Gbit/s at 20% congestion), for a turn that adds 600 tokens:

| Prompt | Whole prompt | Missing blocks only |
|---|---|---|
| 8,000 tokens | 319 ms | up to 95 ms |
| 16,000 tokens | 581 ms | up to 95 ms |
| 30,000 tokens | 1,040 ms | up to 95 ms |

From about 13,500 tokens, sending the whole prompt alone would take longer than the 500 ms that `PaidAgentSLOBreach` allows for TTFT.

What decode gives up:
- After a preemption it recomputes the prompt, where it could have loaded it from the pool.
- It cannot save generated tokens to the pool (`save_decode_cache`, off by default). The prefill worker therefore computes the answers of earlier turns again, as it would with the default. Inter-turn pins cover only what prefill workers have saved.
- The skip reason `local_mooncake_zero_copy` of CLAUDE.md Part 3 §4 cannot occur for a decode worker.
- If the store runs in its embedded mode, where each worker lends host memory to the pool, decode workers lend none.

One rare case is ignored: if decode holds every full block of a prompt with k · 576 + 1 tokens, v0.34.0 finds nothing to pull and recomputes from the last saved state, possibly the whole prompt. That takes the blocks of a longer prompt with the same prefix, or a state that was evicted.

In agent sessions, a turn can share less than it seems. The chat template keeps the empty think block of each answer during a tool loop, but drops it from earlier answers when the next user message arrives. The prompt then differs from the first answer of that loop onwards, so the KV after it is computed and sent again. The block hashes show this correctly.

**To check on the first A100 pair:** on the second turn of a session, `vllm:mooncake_bytes_transferred_sum` should grow by the missing blocks and one state, not by the whole prompt.

### SI-059 Finishing a turn must not erase its cache
**Status:** adopted (January 2027, CLAUDE.md Part 3 §4 changed with the user's approval)

- **On `stop`:** release the tenant's KV reservation and the session's pins, and free no blocks. The LRU of vLLM and Mooncake reclaims them when it needs the room.
- **Blocks in vLLM's HBM** leave the index only when vLLM reports them as removed, whatever ended the request.
- **Blocks in Mooncake** that the control plane really frees, for example after an abort or when a pin expires, go through `AtomicKVEvictor`: first out of the index, then physically.

The spec used to purge the blocks from the index on `stop` as well, and then free them in Mooncake and vLLM. That conflicted with the reuse of earlier turns (SI-058):
- Almost every chat answer ends with `stop`, and the next turn starts with the same blocks. After a purge, N_hit,HBM would be 0 on both workers. Placement would predict a full prefill and a full transfer, and nothing would lead the session back to the workers that hold its KV.
- vLLM v0.34.0 cannot free single blocks. Its only HTTP route, `/reset_prefix_cache`, clears the whole cache, and only when no block is in use. So the blocks stay cached, and the index would deny KV that is there. It would not recover by itself either, because vLLM sends `BlockStored` only for newly cached blocks. Example: for a 30,000-token turn, placement would pick another decode node and predict 963 ms more.
- Blocks are shared. Purging those of one request would also hide the system prompt that other sessions reuse.

An abort must also spare blocks that other requests share, so hop frees only the pool blocks that no other request or pin uses. The eviction reason `session_completed` stays in the metric contract, but nothing counts it any more.

### SI-060 When a request leaves the queue
**Status:** adopted (January 2027); the window is tunable

CLAUDE.md orders the queue but does not say when a request may leave it. Without a limit, every request would go straight to vLLM and wait there, first come, first served, without lanes, tenants or deadlines. The next request in order is dispatched when:

1. **A pair fits**, by placement with the requests dispatched so far (SI-057).
2. **The prefill worker has less than `queue.prefill_window_tokens` of work** that was sent to it and is not prefilled. 2,304 tokens are one vLLM step, so the next step is ready when the current one ends. A request of any size fits on an idle worker.
3. **The decode worker runs fewer than 128 sequences** (`--max-num-seqs`). Beyond that, vLLM would queue the request itself, while prefill holds its KV for a lease of only 30 s. Placement leaves out full decode workers as long as another one can take the request.

**The window** was chosen with a simulation of one prefill worker at the placeholder R_base, in overload, with half short chats and half batch requests of 1,500 tokens:

| Window | Tokens/s | P99 wait of a chat for its first token |
|---|---|---|
| 1,152 | 9,461 | 535 ms |
| 2,304 | 9,721 | 684 ms |
| 4,608 | 9,820 | 1,030 ms |
| 9,216 | 9,831 | 1,509 ms |

Measure this again on an A100. A faster GPU empties the window sooner, so it may need a larger one.

**Waiting for capacity:** a request for which 1 or 3 fails keeps its place and is tried again with the next snapshot. Until then:
- Other tenants in its lane may pass it. A large request cannot block everyone.
- Requests in lower lanes may not, or small batch requests would keep taking the memory that an interactive one waits for. This includes P0, although it may fill memory up to 0.96: what it takes above 0.92 has to drain again before the other request fits. In a test with one P0 batch request per poll, a chat waiting at 0.93 was evicted after 10 polls, and without the exception it ran after 7. So while an interactive request waits for memory, only interactive P0 requests use the range from 0.92 to 0.96.

If only 2 fails, others may go to another prefill worker. A request may wait for a busy worker although another is idle, when its cached prefix makes that the faster choice. It is then tried again when a worker becomes free that it has not turned down yet, or with the next snapshot. Trying all of them at every event would block the service: with four workers per role, one round takes about 15 ms for 200 waiting tenants and 70 ms for 1,024.

**Queue-exit gate:** it runs when the request's turn comes, with the new placement. At every poll interval it also runs for requests whose deadline has passed. A client that has gone is not a rejection and keeps its charge. Every other failure is a 503 `queue_ttft_deadline_expired`, whatever the exact reason in `llm_cp_timeout_work_prevented_total`, because CLAUDE.md names no other reason for it.

`leaked_tenant_quota` counts evicted and expired requests whose reservation was released, as CLAUDE.md says, but not a new request refused by a full queue.

**For main:**
- Run `Dispatcher.run()` with the other background loops.
- At every end of an admitted request, call `Dispatcher.finished` and `ledger.release`, in one `finally`. That covers a normal answer, an abort in hop, a rejection and a cancellation. Nobody else releases the reservation of a request that has been dispatched. Calling either of them twice does no harm.
- After a rejection by admit, place or the slack check, call `release_and_refund`, because the charge has to go back as well (SI-046). `wait_turn` does this itself.
- `ClientDisconnected` is neither a rejection nor an outcome (SI-017).

### SI-061 RetentionScore and memory pressure in the queue
**Status:** adopted (January 2027)

- **N_sunk** is N_hit from the session's second turn on, and 0 on the first. It stands for the work of earlier turns that would be lost with the session. What is no longer cached is lost already, and a cached system prompt is not the session's work.
- **H_cache** = N_hit/N_total, and N_compute is the value at admission.
- **Full queue** (`queue.max_depth`): the lowest score goes. A new request needs a strictly higher score than the lowest waiting one, otherwise it is refused with `queue_full_low_retention`. Among equal scores, the one that came last goes.
- **Memory pressure** is U_KV + U_pending > 0.96, the highest limit of any class. Above it, the admitted requests cannot all run soon. This happens when running streams grow after the others were admitted. The lowest scores are evicted until the sum is back at 0.96, but never a request that no other one outranks: it waits for memory instead. This also holds when U_KV alone is above 0.96, because then none of them can run soon.
- **Running streams:** the preemption guard (lifecycle) sheds the stream with the lowest score. It has to keep the scores itself, because the queue forgets a request at dispatch.

### SI-062 The scale-out alert counts the waiting requests of both queues
**Status:** adopted (January 2027, CLAUDE.md Part 2 §4 and Part 3 §1.3 changed with the user's approval)

The second clause of `DisaggregatedHopBottleneck` used to need `sum(vllm:num_requests_waiting) > 20`. Requests now wait in the control plane, and a prefill worker gets only about one step of work in advance (SI-060). vLLM's own queues therefore stay short, and the clause would hardly ever have fired, however long the real queue was.

The condition is now `sum(vllm:num_requests_waiting) + sum(llm_cp_queue_depth) > 20`. The new gauge counts the requests waiting in the control plane by `traffic_class`. A batch request that has aged into the lane above still counts as batch.

Every class is exported from the start, also at 0. In PromQL, a sum with a missing series is empty, so without them the clause could not fire.

### SI-063 Session pins are kept in the control plane's memory
**Status:** adopted (January 2027); replaces the Redis registry planned in SI-028

The registry (session → blocks, tier, expiry) lives in the process, next to the block index:
- **A pin is only useful together with the index.** The index is in memory too and is rebuilt from events after a restart. CLAUDE.md asks for one active control-plane replica, so nobody else would read the pins.
- **Little is lost in a restart:** pins last 60 s. After a restart their leases run out within 10 s and the blocks become ordinary cache, which the pool evicts only when it needs the room.
- **Checks stay atomic.** Whether a block is pinned has to be known in the same step that removes it from the index. A call to Redis in between would let another request pin it meanwhile.

`claim_expired_pins` is therefore gone from the `StateStore`.

**For the sweeper (lifecycle):** at every run, claim the expired pins and evict their blocks (`ttl_expired`), renew the others with `backend.pin`, and call `AtomicKVEvictor.sweep()`. It has to run more often than every 10 s, or the leases end before the pins do.

### SI-064 How a request ends, and what is cleaned up
**Status:** adopted (January 2027)

| End | Session's pin | Pool blocks the request added |
|---|---|---|
| `tool_calls`, P0/P1 with a session id | new pin for 60 s, replaces the old one | stay |
| `stop`, `length` or any other normal end | released | stay (SI-059) |
| Abort before decode, whatever the reason | released | freed |
| Client gone during decode | released | freed |
| Deadline during decode | released | stay: the client is still there and may retry |
| Worker failure | stays | stay, for the retry |

- **Session's pin** is the one that the request found when it started. If another request of the same session has set a new pin meanwhile, that one stays.
- **Added** blocks are those of the prompt that the pool did not hold when the request started. What was there before belongs to earlier turns. If requests with the same blocks overlap, they share the result: the blocks stay as soon as one of them ends in a row that says "stay", because its next turn may need them. If all of them are aborted, the blocks go.
- **Blocks that others need are kept.** The evictor knows the blocks of all running requests and of all pins and leaves them out.
- **Blocks can arrive late.** vLLM writes to the pool after its answer, and the event follows later still. Right after an abort, the index often does not show them yet. The evictor therefore remembers the blocks for `hop.orphan_grace_ms` (10 s, tunable), and the sweeper tries again. This also covers keys that are still leased and failed calls. If a new request uses the block meanwhile, it stays.
- **Blocks that Mooncake keeps return to the index.** If Mooncake refuses to remove a leased block and the evictor then gives up, or a new request uses the block, the block goes back into the index. vLLM reports only blocks that it really writes, so the index would otherwise never learn of it again, and no prompt with that prefix would count as a pool hit or be pinned. After a failed call nobody knows whether the block is still there, so it stays out.
- **Counting:** evictions and ghost entries count when blocks leave the index, reclaimed bytes only when Mooncake confirms the removal. A released pin counts one `abandoned_session_pin`, with the reason `session_completed` after a normal end and `hop_aborted` after an abort.
- **Wasted prefill tokens** count only if the prefill had finished. If the client leaves during it, nobody knows how much was computed. Such an abort still counts at the gate `pre_decode_hop`.
- **KV on the prefill worker:** after an abort before decode, nobody can release it, because v0.34.0 has no call for that. It stays until the lease ends, so `kv_lease_duration` must be short. Without it, it stays for 480 s.

A deadline during decode ends the stream with an SSE `error` event and `[DONE]`. Before decode it is a 504. Neither is a rejection (SI-017).

### SI-065 What the workers receive
**Status:** adopted (January 2027); read in the v0.34.0 source, not run

Both calls carry the client's body without `cp` and with the same prompt fields, because both workers must render exactly the same prompt. The only header is `X-Request-Id`.

**Prefill:** no streaming, one output token, no `min_tokens`, `ignore_eos: true`, and no `stop` or `stop_token_ids`. The last three matter: prefill keeps the KV for decode only if the request ended at its length limit, and v0.34.0 checks for a stop token before that. If the first token happened to be a stop token, the KV would be gone, and decode would wait for it until the deadline.

**Decode:** the output limit after all clamps, in both `max_tokens` and `max_completion_tokens`, because the second one wins in vLLM. `min_tokens` is lowered to the limit, or vLLM would refuse the request. Streams always ask for usage, because some tokens produce no event and cannot be counted otherwise. The usage event is removed if the client did not ask for it.

**Order:** decode is called only after prefill has answered. vLLM's example proxy sends both at once, but then there would be no gate before the transfer.

### SI-066 When a worker fails
**Status:** adopted (January 2027)

- **Before the answer begins:** a connection error, a 5xx, a prefill that did not end with `length`, or an error in the stream raises `WorkerError`, and the client gets an HTTP status. A 4xx from vLLM goes to the client with its body. vLLM opens every stream with an empty chunk that only names the role, and sends it even when the KV transfer has failed and the error comes next. Hop therefore holds that chunk back until the next event.
- **Afterwards:** the status has been sent already, so the stream ends with an SSE `error` event and `[DONE]`. This includes a stream that stops without a `finish_reason`.
- **No retry.** The prefill KV may be gone, and a retry would skip admission and the queue. The client can send the request again and finds most of its prompt cached.
- **Counting:** it is neither a rejection, since all four stages accepted the request, nor an outcome. `llm_cp_worker_failures_total{node_role, tier}` counts it (CLAUDE.md Part 3 §1.3), and `PaidAgentSLOBreach` includes the Paid ones in its 1%, because otherwise it would stay silent while every Paid request fails on a worker. Each failed request counts once, however far it got. `node_role` is the role of the worker that failed, `prefill` for a colocated request. A failure after the last token does not count, because the client has its whole answer.
- **A 400 does not count:** vLLM uses it for invalid requests, such as a bad tool schema. Otherwise one client with a broken request could set off the alert. All other errors count, also other 4xx: a 404, for example, means that the worker serves a different model.
- **Log:** the line `worker_failed` has node, status and error type, never the worker's message, which can quote the prompt. Main answers 502, or passes on a 4xx.

**What a wrong transfer contract does in v0.34.0:**

| Decode request | Result |
|---|---|
| no `do_remote_prefill` | decode silently computes the whole prompt |
| one of the three `remote_*` and `transfer_id` fields is missing | the request hangs: it waits for a transfer that nobody starts |
| unknown engine id, expired transfer, failed pull | the request fails, because `kv_load_failure_policy` is `fail` by default |
| `transfer_id` that prefill does not know, or whose prefill was aborted | prefill waits for it for 480 s (`VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT`), then the request fails |

Hop always sends all fields, and its deadline ends the two waits. We keep `fail`: a decode worker that computes a 30,000-token prompt stalls every stream on it, and the error shows the problem at once.

### SI-067 Watching a request, and what is measured
**Status:** adopted (January 2027)

- **Watcher:** every chunk is checked as CLAUDE.md says. A worker that sends nothing would never trigger that check, so one task per request also looks every `hop.watch_interval_ms` (250 ms, tunable) and at the deadline, and cancels the waiting call. If the client is connected but does not read, nothing waits for the worker. The watcher then closes the worker's response and cleans up itself. The ingress still hangs in its send at that point, so **main needs a time limit for sending**: only its `finally` gives the worker's capacity and the tenant's reservation back (SI-060).
- **Transfer latency:** from sending the decode request to its first event, minus one predicted decode step. The first event is the chunk with the role, which vLLM sends together with the first token. vLLM reports the real transfer time only as a total per worker, not per pair. The value contains the wait in decode's queue, which is short because of the 128-sequence limit (SI-060). Only streams are measured.
- **Blocks** count as transferred or skipped, and the latency is recorded, when the event after the role chunk is not an error (SI-066). If the transfer fails, nothing counts.
- **Output tokens** come from vLLM's usage event. If a stream is cut before it, the events with content are counted instead.
- **`tenant_id`** label: the first `telemetry.label_top_n` tenants get their own, all others share `__other__`. A counter cannot move to another label later, so a real top N is not possible here.
