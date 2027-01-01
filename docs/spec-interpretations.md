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

Cost is in milliseconds. R_base in tokens/s, bandwidths in bytes/s, S_token in bytes/token (2·full_attention_layers·kv_heads·head_dim·dtype_bytes), S_state in bytes per saved state copy (SI-035), utilizations in [0, 1]. Ψ_fastlane constants (0.25, 8.0, 500.0) are taken as milliseconds. η, λ1, λ2, λ3 are tunables in `config.py` (defaults η=0.5, λ1=1.0, λ2=50.0 ms, λ3=5.0 ms/block) and are calibrated by load tests, not by CLAUDE.md.

### SI-004 ΔU terms and the OOM limit
**Status:** adopted (default)

ΔU_in = (N_total·S_token + c_state·S_state) / KV_capacity_bytes(P_i); ΔU_total = ((N_total + N̂_out)·S_token + c_state·S_state) / KV_capacity_bytes(D_j), with KV_capacity_bytes = `num_gpu_blocks` · block_size · S_token. Φ_OOM = inf when either projected utilization is **strictly greater** than 0.92 (0.96 for P0) or ≥ 1.

### SI-005 Ψ_evict scope
**Status:** adopted (default)

Ψ_evict(P_i, D_j) = Ψ_evict(P_i) + Ψ_evict(D_j) with ΔB_new(P_i) = ⌈(N_total − N_hit,HBM(P_i)) / block_size⌉ + B_state (computed and pool-fetched blocks both need HBM) and ΔB_new(D_j) = max(0, ⌈(N_total + N̂_out) / block_size⌉ − resident_blocks(D_j)) + B_state. B_state = ⌈c_state·S_state / block_bytes⌉ is the recurrent-state blocks of one request, 9 for the serving target (SI-035). R_prot(n) = protected P0/P1 blocks / used blocks on n.

### SI-006 When `eviction_avoided_routing` increments
**Status:** adopted (default)

Only when the argmin **without** the λ3·Ψ_evict term would have chosen a different pair whose overflow hit a node with R_prot > 0. Increment by that pair's overflow blocks on protected nodes.

### SI-007 When `placement_fast_lane_reserve` increments
**Status:** adopted (default)

Only when the +500 reservation penalty changed the chosen prefill node. If every prefill node has Q < 1024 the penalty is uniform and nothing increments.

### SI-008 KV ceiling inputs
**Status:** adopted (default)

U_KV for the tiered ceiling is the decode-pool aggregate (decode HBM is where sessions live). ΔU = (N_total + max_tokens + N_state) / decode_pool_kv_capacity_tokens, evaluated **after** degradation, where N_state = c_state·S_state / S_token is the recurrent state as token equivalents (SI-035). A ceiling rejection increments `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}` by ⌈(N_total + max_tokens + N_state)/block_size⌉.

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
**Status:** adopted; hint limited to lowering the class in January 2027

Precedence: trusted `x-traffic-class` header → `batch` (non-streaming, batch API, or max_tokens ≥ 4096) → `rag_heavy` (is_rag with rag_tokens ≥ 4096, or N_total ≥ 8192) → `interactive` (streaming chat and agent turns). `cp.traffic_class_hint` comes from the client, so without the header it can lower the class these rules give (`interactive` > `rag_heavy` > `batch`) but never raise it: only the gateway raises priority.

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

n_compute_prefill at guard time = N_total − longest cached prefix found in `GlobalBlockIndex` on any node (cheap lookup; N_total if the index is unavailable). The hit is capped at the last block boundary below N_total, because vLLM always recomputes at least the last token. Buckets refill continuously at the tier's units/s with a burst capacity, both in `config.py`.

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

`prefill_queue_migration` re-targets P_i* → P_k* before execution when Q(P_i*)/R_eff(P_i*) > T_migrate + T_exec(P_k*), where T_migrate is the time to move P_i*'s cached prefix blocks and one state copy to P_k* over the P↔P link (0 if P_k* already holds them). Evaluated once at dispatch; no mid-prefill migration.

### SI-028 Inter-turn pinning backend
**Status:** adopted (default)

Prefer Mooncake Store leases/soft-pin for P0/P1 blocks on `finish_reason == "tool_calls"` with ttl 60 s; if the deployed Mooncake build has no pin API, keep a control-plane pin registry (Redis ZSET) and re-put blocks before TTL lapses. Restores on turn k+1 count `llm_cp_mooncake_pinned_hits_total`.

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
| `guard.default_max_tokens` | 1,024 | assumed when the client omits `max_tokens` |
| `guard.bucket_capacity_units` | 2,000,000 paid, 600,000 free | above the costliest valid request, 4 x 131,072 units; startup fails below that, because such a request could never pass |
| `guard.bucket_refill_units_per_s` | 10,000 paid, 1,000 free | one prefill replica (SI-038): Paid equals its placeholder prefill speed, Free is a tenth |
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
| `model.s_token_bytes`, `model.s_state_bytes`, `model.state_copies_per_request` | 32,768; 56,623,104; 3 | derived for Qwen3.5-4B in BF16 from its `config.json` and the vLLM v0.34.0 source (SI-035) |
| `model.weights_bytes`, `model.hbm_peak_bps` | 8.41e9; 1.555e12 | text weights from the safetensors headers; A100 40GB datasheet |
| `model.r_base_tps` | 10,000 | placeholder; placement quality depends on calibrating it (Tier 4) |

### SI-035 Recurrent state of the hybrid serving target
**Status:** adopted (December 2026, with the move to Qwen3.5-4B on A100 40GB); constants to be confirmed on Tier 4

8 of Qwen3.5-4B's 32 layers keep per-token KV. The other 24 (Gated DeltaNet) keep a state whose size does not depend on prompt length, so CLAUDE.md Part 3 §2 adds `S_state` and `c_state`:

- **S_state = 56,623,104 bytes** per saved copy. The raw state is 2,146,304 bytes per layer; vLLM pads it to the attention page size (2,359,296 bytes) and stores the 24 layers as three groups of 8, so a copy is exactly three KV blocks. Mooncake transfers the padded pages.
- **c_state = 3** copies per running request: v0.34.0 reserves two for the running state plus one prefill checkpoint (`MambaSpec.max_memory_usage_bytes`). That is B_state = 9 blocks, or N_state = 5,184 token equivalents.

Where each applies:
- Transfer and decode terms use one copy. `KV_active(D_j)` counts one copy per running sequence.
- Every KV-occupancy quantity uses c_state copies: ΔU, ΔB_new, the KV ceilings, tenant reservations and the tenant share cap.
- `avg_tokens_per_seq` for `theoretical_max_concurrency` includes N_state. The formula itself is unchanged.
- The trajectory gate's R_traj stays in prompt tokens, as CLAUDE.md defines it.
- The recompute gate also stays as written. Ignoring the state there only matters for a pool hit of a single block, where fetching and recomputing cost about the same at 10 Gbit/s.
- State blocks are not counted by `llm_cp_kv_blocks_transferred_total` or `llm_cp_kv_blocks_skipped_copy_total`, which count prompt blocks. Add S_state when comparing with `vllm:mooncake_bytes_transferred_sum`.

### SI-036 Block size of 576 tokens
**Status:** adopted (December 2026)

vLLM v0.34.0 raises `--block-size` for hybrid models until an attention page can hold a state page: 2,146,304 bytes / 4,096 bytes per token and layer = 524 tokens, rounded up to a multiple of 64 = 576 (`_align_hybrid_block_size` in `vllm/platforms/interface.py`). Passing 64 would leave the workers on 576 and the control plane on 64, and no predicted hit would match. Both sides therefore set 576 explicitly.

Consequences: prefixes shorter than 576 tokens are never cached, and reuse is counted in steps of 576 tokens. `--prefix-match-unit 64` offers finer matching inside a block and is left for later tuning.

### SI-037 A prefix hit needs a saved state
**Status:** adopted (December 2026)

vLLM can resume from a cached prefix only where it holds the attention blocks and a saved state for all three state groups. It saves states at a few boundaries (the end of the prompt and where prompts branch), not at every block. `GlobalBlockIndex.longest_prefix` therefore takes the contiguous attention prefix and cuts it back to the last boundary with a saved state in every state group. N_hit,HBM, N_hit,pool and H_cache all use the result.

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
**Status:** adopted (December 2026)

Refused as `invalid_payload`: `rag_chunk_offsets` that overlap or end after N_total, `rag_tokens` above N_total, and a `tool_schema_offset` at or after N_total. Adjacent chunks are fine. Otherwise truncation (SI-011) and segment attribution would miscount.

### SI-042 Compute buckets while Redis is unreachable
**Status:** adopted (December 2026)

On a Redis error or timeout, each control-plane replica enforces `capacity / n` and `refill / n` per tenant in memory, with n = `redis.control_plane_replicas` (default 1). Dividing both keeps the cluster-wide limit unchanged. `redis_degraded` and `redis_recovered` are logged once per transition, with the error type only.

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

A body over `guard.max_body_bytes` (4 MiB) is refused as `invalid_payload` before it is parsed, since a refused request costs the tenant nothing. A full 131,072-token prompt of English text is about 0.5 MB; the rest leaves room for JSON escaping, tool schemas and RAG metadata.

- **The ingress must also stop reading at this size.** `parse_request` sees the body only once it is in memory.
- **Threads:** `parse_request` and `validate` (field checks, rendering, tokenizing, hashing) use no index, clock or metrics, so the ingress runs them in a worker thread. `stamp` and `charge_compute` stay on the event loop. `validate` refuses an over-long prompt before hashing it.
- **What a thread does not fix:** parsing the JSON holds Python's global lock, so the event loop waits for it even then. A 3.9 MB body of 135,000 empty messages stalled the loop for about 57 ms on a development laptop; one long text of the same size parses in about 1 ms. The size limit is what bounds this, so lower it if such stalls show up.

### SI-046 Refund when a later stage rejects
**Status:** adopted (January 2027); to be built with admit

Guard charges the compute bucket before admission. When admit, place or queue rejects the request, the whole charge goes back to the tenant, because no GPU work was done and a retry would otherwise pay twice.

- Return the units that were charged, not a cost recomputed after truncation or clamping.
- Refund each request at most once, on the path that releases its KV reservation, and never above the bucket's capacity.
- Return the units to the store that was charged: Redis, or the in-memory fallback (SI-042).
- Client disconnects and deadline aborts are not rejections (SI-017) and keep their charge. `queue_ttft_deadline_expired` is a rejection, so it is refunded.

### SI-047 Request-count limits belong to the gateway
**Status:** adopted (January 2027)

Guard limits compute, not the number of requests: at the default Free rates, requests of 14 units can run at about 70 per second after the burst. Envoy therefore enforces a per-tenant requests-per-minute limit next to its token budget. The numbers per tier are chosen when the gateway is built. These 429s never reach the control plane, so they appear in Envoy's metrics and not in `llm_cp_requests_rejected_total`.
