---
name: load-testing-and-tuning
description: Load generation and calibration for the disaggregated cluster - realistic chat/agent/RAG/batch mixes across Paid and Free tenants, vllm bench serve and a multi-turn agent load generator, calibrating placement constants (R_base, eta, bandwidths, S_token) from measurements, tuning only knobs CLAUDE.md leaves unspecified, the 90-95% utilization acceptance gates, and the tuning log. Use when planning or analysing a load test, calibrating config.py constants, or asking why utilization or goodput misses target.
---

# Load testing and tuning

## What may be tuned
- **Fixed by CLAUDE.md (never tune):** KV ceilings, WRED Ψmin/Ψmax/γ, N_ref, truncation thresholds, clamp 512 at Ψ ≥ 0.86, θ_free/θ_paid, tenant caps 0.15/0.05 at Ψ ≥ 0.85, P0 slack −2500 ms, `cost_units` formula, `aging_promotion_ms = 2000`, `quantum_tokens = 4096`, OOM limits 0.92/0.96, Ψ_fastlane constants, limiter thresholds, pin TTL 60 s, alert thresholds, histogram buckets.
- **Tunable (unspecified):** λ1, λ2, λ3, η, the saturation cap of 1/(1 − ρ) (SI-056), the prior and EWMA α of the output length (SI-055), N_max for the truncation budget, the "high-output" threshold for decode-bound Free shedding, EWMA α, poll interval (inside 250–1000 ms), token bucket capacity and refill per tier, k_avg, N̄_std, p_rag, N̄_rag_chunks, retention weights (w_tier, α, β, δ), Retry-After base/max, the spare-HBM condition for `colocated_no_hop` (the `N_total < 512` part is fixed), straggler-migration margin, idle timeout and CV threshold for scale-in.
- Calibrated (measured, not tuned): R_base per GPU type and model, B_RDMA per link, B_pool→P, S_token, S_state, c_state, Bytes_weights, B_HBM_peak.
Starting values for the formula-level tunables are the `spec-oracle` skill's `DEFAULT_PARAMS` (the SI defaults); every change is logged in `docs/tuning-log.md` and applied in `config.py` only.

## Calibrating the placement model
- `S_token = 2 × full_attention_layers × num_kv_heads × head_dim × dtype_bytes` (from the model's `config.json`). Count only full-attention layers: 8 of 32 for Qwen3.5-4B, which gives 32,768 B.
- `S_state` (SI-035): check it against Mooncake bytes per transfer at several block-aligned prompt lengths; the intercept of a linear fit is `S_state`.
- `c_state` (SI-035): with n requests decoding, `vllm:kv_cache_usage_perc` × (`num_gpu_blocks` − 1) should be about n × (⌈tokens/576⌉ + 3) blocks on a decode worker. On a prefill worker, expect 3 to 12 state blocks per request during the prefill, and 3 while it waits for the pull.
- `Bytes_weights` = loaded text parameters × 2 bytes (BF16), 8.41 GB.
- `B_HBM_peak`: GPU datasheet value per GPU type; verify with a decode microbenchmark rather than trusting the label.
- `R_base` and `η`: run prefill-only requests (`max_tokens=1`) with uncached random prompts at several load levels, record per-request prefill time and DCGM `SM_ACTIVE`. Since `N/T_exec = R_base − R_base·η·ρ_SM`, a linear fit of throughput against ρ_SM gives intercept `R_base` and slope `−R_base·η` (`numpy.polyfit(rho, tokens_per_s, 1)`).
- Pool gate: with `R_base` and `B_pool→P` measured, set `enable_lookup: false` on every prefill worker where `S_token / B_pool ≥ 1 / R_base` (CLAUDE.md Part 3 §2, SI-002).
- `B_RDMA(P→D)`: time Mooncake transfers of known size per link (control-plane `llm_cp_kv_transfer_latency_ms` with block counts); use the median of large transfers to avoid fixed-overhead bias. Do this first on the A100 40GB target: it runs over Ethernet, Lambda publishes no bandwidth for it, and at an assumed 10 Gbit/s a 4K-token prompt already takes about 150 ms, the `DisaggregatedHopBottleneck` limit.
- Check calibration by comparing predicted `T_TTFT` (`spec_oracle.py placement` with measured inputs) to observed TTFT; aim for median absolute error < 20%.

## Workload model
| Class | Shape | Notes |
|---|---|---|
| Interactive chat | 1–6 turns, short new turn, 200–800 output tokens | `traffic_class=interactive`; measures p99_spread |
| Standard agent | 4–12 turns, shared system prompt + tool schemas, tool-call pauses 0.5–10 s | exercises pinning (`finish_reason=tool_calls`) and turn-1 gating |
| RAG agent | as agent plus 4–20 retrieved chunks of 300–800 tokens, `rag_chunk_offsets` set | exercises truncation, WRED γ, phase-split shedding |
| Batch | long prompts or many requests, relaxed deadlines | `traffic_class=batch`; should absorb spare capacity only |
Tenants: Zipf-distributed volume (a few heavy tenants), Paid/Free split configurable (e.g. 30/70 by requests), all with `loadtest-` tenant id prefix so dashboards can exclude them.

## Tools
- `vllm bench serve` for single-endpoint throughput/latency curves (e.g. `--backend openai-chat --endpoint /v1/chat/completions --base-url http://<gateway> --dataset-name random --random-input-len 2048 --random-output-len 256 --request-rate 20 --burstiness 1.0 --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result`). Run it from the same v0.34.0 image as the workers (`vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0`) (e.g. a one-off pod with `command: ["vllm", "bench", "serve", ...]`) so client and server versions match, and confirm flags with `vllm bench serve --help` in that image.
- It does not model multi-turn tool loops, tenant headers, or RAG metadata, so the project should keep a small async generator (`tools/loadgen.py`, httpx, seeded RNG) that replays the workload model above with `x-tenant-id`/`x-tier` headers and the `cp` body extension, honoring `Retry-After` the way real clients should.
- Ray actors can drive the generator at scale (see `ray-kuberay`).

## Procedure
1. Baseline at low load: verify no shedding, record TTFT/TPOT by class and the zero-copy ratio.
2. Step load (e.g. +10% offered load every 5 min) until Free shedding starts; note Ψ at the knee.
3. Hold at the target point and check acceptance gates for 15 minutes.
4. Change one tunable at a time, repeat step 3, and keep the change only if goodput improves without breaking a gate.
5. Burst test: 3× spike for 60 s; Paid interactive TTFT must hold, Free sheds, no preemption storm.

## Acceptance gates
- Bottleneck pool `DCGM_FI_PROF_SM_ACTIVE` (prefill) or `DCGM_FI_PROF_DRAM_ACTIVE` (decode) between 0.90 and 0.95 at steady state.
- Paid non-guard rejection ratio < 1%; interactive Paid P99 TTFT < 500 ms.
- Decode preemptions < 0.5/s; protected decode HBM ratio < 0.88.
- Ghost drift + wasted prefill < 5% of prompt tokens; P99 KV transfer < 150 ms.
- Goodput = completed requests per second that met their SLO; report it next to raw throughput.

## Tuning log entry (`docs/tuning-log.md`)
```markdown
## YYYY-MM-DD <knob> <old> -> <new>
- Hypothesis:
- Workload: mix, offered load, duration, model, GPU types, replica counts
- Before / after: goodput, SM/DRAM active, Paid P99 TTFT, p99_spread, rejection ratio by tier, preemptions/s
- Decision: keep / revert, and why
```
Load tests against shared or production clusters require explicit user approval; `/load-test` is user-invoked only.

## Fake stack vs. real hardware
`tools/loadgen.py` also drives the compose and kind stacks (CLAUDE.md Part 4) to check that shedding, queuing, pinning, scaling signals and alerts react correctly (`/scenario`). Those runs are functional only: fake latencies and GPU saturation come from illustrative profiles, so never fit `R_base`, `η`, bandwidths or `S_token` from them, never log them as tuning entries, and never report the 90–95% utilization gates from them.
