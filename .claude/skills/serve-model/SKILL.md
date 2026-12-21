---
name: serve-model
description: 'Adds, resizes or changes an LLM served by vLLM with prefill/decode disaggregation over Mooncake. Covers sizing HAMi GPU slices, choosing the prefill:decode ratio, vLLM flags and kv-transfer-config, KEDA bounds, and registering the model in deploy/models.yaml, then proves the KV cache really moves from prefill to decode. Use for any question or change about which model runs, vLLM arguments, tensor parallelism, context length, GPU memory or slicing, the PD ratio, Mooncake errors, or "prefill/decode is slow".'
argument-hint: "<hf-model-id> [prefill:decode ratio]"
---

# Serve a model with PD disaggregation

Input: `$ARGUMENTS`. The router side of the PD handshake lives in `.claude/rules/control-plane.md`; the chart conventions live in `.claude/rules/kubernetes.md`.

## 1. Size it

Get the facts from the model's `config.json` on Hugging Face: `num_hidden_layers`, `num_key_value_heads`, `head_dim` (or `hidden_size / num_attention_heads`), dtype, and maximum context.

```
weights      ≈ params × bytes        (bf16 2, fp8 1, int4 ≈ 0.5)
kv per token ≈ 2 × layers × kv_heads × head_dim × kv_bytes
kv total     ≈ kv per token × max_model_len × concurrent sequences
slice        ≈ (weights + kv total + 2–4 GiB for activations and CUDA graphs) × 1.1
```

Worked example, an 8B model in bf16 (32 layers, 8 KV heads, head_dim 128):

- weights ≈ 16 GB
- KV ≈ 128 KiB per token, so 32 sequences × 8k tokens ≈ 32 GiB
- the decode slice is therefore about 55 GB

How the roles differ:

- **Decode** holds weights plus a large KV pool, so it is memory-bound: give it `gpumem`.
- **Prefill** holds weights plus a small KV pool and is compute-bound: give it `gpucores`. A larger `--max-num-batched-tokens` raises prefill throughput.

GPU and slice rules:

- Tensor parallelism needs whole GPUs, because slices of one GPU can't form a TP group.
- Slicing suits small models and the `dev` profile, where prefill and decode of a 1–3B model share one GPU.
- HAMi enforces `nvidia.com/gpumem` when memory is allocated, and NVML reports the slice as the total. Still, check vLLM's startup log for the KV cache size and maximum concurrency it actually chose. If it sized itself against the whole GPU, it will run out of memory under load.
  - The fix is a lower `--gpu-memory-utilization`, or an explicit KV cache size if the pinned version supports one (`vllm serve --help | grep -i kv-cache`).

## 2. Pick the prefill:decode ratio

- Start at 1:1.
- Long prompts with short answers (RAG, summarization) need more prefill.
- Chat with long answers needs more decode.
- After a `/load-test`, rebalance using two signals: prefill saturation (time and queueing on the prefill role) and decode KV pressure (`vllm:kv_cache_usage_perc` and preemptions).

## 3. Configure (`deploy/models.yaml` entry plus `vllm-pd` values)

- **Identical on both roles**: the model id (`--served-model-name`), revision, dtype or quantization, `--max-model-len` and block size. Prefill and decode must agree on how KV is laid out.
- **KV transfer** (`mooncake_protocol` defaults to `"rdma"`; Lambda on-demand nodes need `tcp`):

```
prefill: --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
decode:  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
```

- **Alternative connector**: `MooncakePullConnector`, where decode pulls instead of prefill pushing. Use the same name on both roles.
- **Prefill ports**: prefill pods expose `VLLM_MOONCAKE_BOOTSTRAP_PORT` (default 8998), and NetworkPolicies must allow decode to reach it and the transfer ports.
- **Mooncake package**: it must match the image's CUDA major version (`mooncake-transfer-engine` for CUDA 12, `-cuda13` for CUDA 13).
- **HAMi resources** per role: `nvidia.com/gpu: 1`, plus `nvidia.com/gpumem` (MiB) and, optionally, `nvidia.com/gpucores` (%). Any value below 100 throttles that pod by design.
- **KEDA bounds**: `minReplicaCount` ≥ 1, and `maxReplicaCount` no higher than the free slices of that size across nodes.

## 4. Roll out

Run `/deploy vllm`, then `/deploy gateway` and `/deploy control-plane` so the route and registry pick up the model. Open WebUI lists it automatically through `/v1/models`.

## 5. Prove PD is working, not just answering

1. Run `python3 scripts/smoke_test.py --model <id> --long-prompt-tokens 4000`. The prompt is long and unique, so no prefix-cache hit hides the transfer.
2. `scripts/promql.sh 'sum by (pod) (increase(vllm:mooncake_bytes_transferred_sum[10m]))'` should be above zero.
3. Failures should be flat: `scripts/promql.sh 'sum(increase(vllm:mooncake_num_failed_transfers_total[10m])) + sum(increase(vllm:mooncake_num_failed_recvs_total[10m]))'` should be 0, and so should `vllm:mooncake_num_kv_expired_reqs_total`.
4. Decode should not be recomputing:
   - Run `scripts/promql.sh 'histogram_quantile(0.5, sum by (le, role) (rate(vllm:request_prefill_time_seconds_bucket[10m])))'`.
   - The decode role should be near zero and much smaller than the prefill role.
   - Similar values mean decode is redoing the prefill, so the router is missing part of the Mooncake handshake (`transfer_id`, bootstrap address).
5. Grep both pods' logs for the smoke test's `x-request-id`: the request must appear on the prefill pod and on the decode pod.

## Failure modes

| Symptom | Cause |
|---|---|
| Transfers fail right away | protocol left at rdma on nodes without RDMA, or the bootstrap or transfer ports are blocked |
| Answers fine, zero bytes transferred | router handshake incomplete; decode recomputes |
| `kv_expired_reqs` rising | decode phase sent too late (router queueing between the phases), past `VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT` (480 s) |
| Out of memory at startup | slice too small for weights plus KV, or `--gpu-memory-utilization` too high for the slice |
| Pod Pending | no free slice with that much `gpumem` on any single GPU |
| `import mooncake` / CUDA errors | Mooncake package doesn't match the image's CUDA major version |
| Decode ITL high, KV usage near 1, preemptions | decode memory-bound: more decode slices or memory, lower `--max-num-seqs`, shorter `--max-model-len` |
