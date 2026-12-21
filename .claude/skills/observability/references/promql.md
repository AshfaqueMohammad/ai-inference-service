# PromQL library

Run queries with `scripts/promql.sh '<query>'`, which goes through the API-server proxy to `kps-prometheus`. To cover a load-test window, wrap an expression in a subquery right after the run, for example `max_over_time((<expr>)[10m:15s])` or `avg_over_time(...)`.

How names appear:

- Counters are exposed with `_total`; histograms with `_bucket`, `_sum` and `_count`.
- vLLM series carry `model_name`, and our PodMonitor copies the pod labels `role` (prefill or decode) and `model` onto them.

Names were checked against the vLLM docs source and the AI gateway repo in Dec 2026. Items marked † are unverified. Before building on any name, confirm it with `scripts/promql.sh 'count by (__name__) ({__name__=~"vllm:.*"})'`.

## End to end (control plane)

```promql
histogram_quantile(0.95, sum by (le, model) (rate(cp_ttft_seconds_bucket[5m])))          # TTFT as the client sees it, minus the gateway
sum by (outcome) (rate(cp_requests_total[5m]))
sum by (reason) (rate(cp_admission_rejections_total[5m]))
sum by (model) (cp_queue_depth)
histogram_quantile(0.95, sum by (le, model) (rate(cp_queue_wait_seconds_bucket[5m])))
sum by (phase) (rate(cp_errors_total[5m]))
sum by (role) (cp_inflight)
```

## vLLM engines

```promql
histogram_quantile(0.95, sum by (le, role) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
histogram_quantile(0.95, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket{role="decode"}[5m])))
histogram_quantile(0.95, sum by (le) (rate(vllm:e2e_request_latency_seconds_bucket{role="decode"}[5m])))
histogram_quantile(0.95, sum by (le, role) (rate(vllm:request_queue_time_seconds_bucket[5m])))
sum by (role, pod) (vllm:num_requests_running)
sum by (role, pod) (vllm:num_requests_waiting)                 # should stay ~0: the control plane queues instead
max by (role, pod) (vllm:kv_cache_usage_perc)                  # 0–1
sum by (role) (rate(vllm:prompt_tokens_total[1m]))
sum by (role) (rate(vllm:generation_tokens_total[1m]))
sum(rate(vllm:prefix_cache_hits_total{role="prefill"}[5m])) / sum(rate(vllm:prefix_cache_queries_total{role="prefill"}[5m]))
sum by (pod) (rate(vllm:request_num_preemptions_sum[5m]))      # † histogram name
```

## PD transfer (Mooncake)

```promql
sum by (pod) (rate(vllm:mooncake_bytes_transferred_sum[5m]))   # > 0 whenever long prompts flow
histogram_quantile(0.95, sum by (le) (rate(vllm:mooncake_xfer_time_seconds_bucket[5m])))
sum(increase(vllm:mooncake_num_failed_transfers_total[15m]))   # must be 0
sum(increase(vllm:mooncake_num_failed_recvs_total[15m]))       # must be 0
sum(increase(vllm:mooncake_num_kv_expired_reqs_total[15m]))    # must be 0; rising = decode phase arrives too late
histogram_quantile(0.5, sum by (le, role) (rate(vllm:request_prefill_time_seconds_bucket[10m])))   # decode ≈ 0 when KV really moved
```

## Gateway

```promql
sum by (gen_ai_token_type) (rate(gen_ai_client_token_usage_sum[5m]))                       # † label name
histogram_quantile(0.95, sum by (le) (rate(gen_ai_server_time_to_first_token_bucket[5m])))
histogram_quantile(0.95, sum by (le) (rate(gen_ai_server_request_duration_bucket[5m])))
sum by (envoy_response_code_class) (rate(envoy_cluster_upstream_rq_xx[5m]))                # †
```

## GPU (dcgm-exporter) and HAMi

```promql
avg by (Hostname, gpu) (DCGM_FI_DEV_GPU_UTIL)
max by (Hostname, gpu) (DCGM_FI_DEV_FB_USED)      # MiB
max by (Hostname, gpu) (DCGM_FI_DEV_POWER_USAGE)  # W
```

With HAMi sharing, DCGM's pod attribution is approximate; use it per GPU, not per pod.

## Scaling and Redis

```promql
kube_deployment_status_replicas_available{namespace="inference"}
kube_horizontalpodautoscaler_status_desired_replicas{horizontalpodautoscaler=~"keda-hpa-.*"}
redis_memory_used_bytes / redis_memory_max_bytes
rate(redis_evicted_keys_total[5m])                 # must be 0 (noeviction)
```

## KEDA trigger examples (one number even when idle)

```promql
sum(cp_queue_depth{model="<id>"}) or vector(0)                                     # prefill / decode backlog
max(vllm:kv_cache_usage_perc{model="<id>", role="decode"}) or vector(0)            # decode memory pressure
```
