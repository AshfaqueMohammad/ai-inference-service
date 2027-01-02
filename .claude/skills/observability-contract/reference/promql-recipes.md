# PromQL recipes for the CLAUDE.md dashboard and alerts

Use `[$__rate_interval]` in Grafana panels; the `[5m]` windows below are for ad-hoc queries (`/promql`).

## Mandatory PrometheusRule (paste into k8s/monitoring.yaml)

```yaml
apiVersion: monitoring.coreos.com/v1
kind: PrometheusRule
metadata:
  name: llm-cp-alerts
  namespace: monitoring
  labels:
    release: kube-prometheus-stack   # must match the Prometheus ruleSelector
spec:
  groups:
    - name: llm-control-plane.rules
      rules:
        - alert: PaidAgentSLOBreach
          expr: |
            (
              ((sum(rate(llm_cp_requests_rejected_total{tier="paid", stage!="guard"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m]))) / clamp_min((sum(rate(llm_cp_requests_outcome_total{tier="paid"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m])), 0.001) > 0.01
            )
            or
            (
              histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class="interactive", tier="paid"}[2m]))) > 500
            )
          for: 2m
          labels:
            severity: critical
          annotations:
            summary: More than 1% of Paid requests rejected or failed by a worker, or interactive Paid P99 TTFT above 500ms
            runbook: .claude/skills/incident-runbooks/runbooks/PaidAgentSLOBreach.md
        - alert: VLLMDecodeKVThrashing
          expr: |
            (
              sum by (instance) (rate(vllm:num_preemptions_total[1m])) > 0.5
            )
            or on()
            (
              avg(llm_cp_kv_protected_hbm_ratio{node_role="decode"}) > 0.88
            )
          for: 2m
          labels:
            severity: critical
          annotations:
            summary: Decode preemptions above 0.5/s or protected P0/P1 KV above 88% of Decode HBM
            runbook: .claude/skills/incident-runbooks/runbooks/VLLMDecodeKVThrashing.md
        - alert: ControlPlaneGhostCacheDrift
          expr: |
            (sum(rate(llm_cp_ghost_index_drift_total[5m])) + sum(rate(llm_cp_wasted_prefill_tokens_total[5m]))) / clamp_min(sum(rate(vllm:prompt_tokens_total[5m])), 1) > 0.05
          for: 2m
          labels:
            severity: warning
          annotations:
            summary: Ghost index drift plus wasted prefill exceeds 5% of prompt tokens
            runbook: .claude/skills/incident-runbooks/runbooks/ControlPlaneGhostCacheDrift.md
        - alert: DisaggregatedHopBottleneck
          expr: |
            (
              histogram_quantile(0.99, sum by (le) (rate(llm_cp_kv_transfer_latency_ms_bucket[2m]))) > 150
            )
            or on()
            (
              (
                count(max by (node_id) (llm_cp_gpu_concurrency_limiter_state{bottleneck=~"kv_hbm_capacity|interconnect_rdma_bw"}) == 1)
                /
                count(count by (node_id) (llm_cp_gpu_concurrency_limiter_state))
                > 0.8
              )
              and on()
              (
                sum(vllm:num_requests_waiting) + sum(llm_cp_queue_depth) > 20
              )
            )
          for: 2m
          labels:
            severity: warning
          annotations:
            summary: P99 RDMA KV transfer above 150ms, or >80% of GPUs KV/RDMA-bound with >20 waiting (scale out)
            runbook: .claude/skills/incident-runbooks/runbooks/DisaggregatedHopBottleneck.md
```
`or on()` is needed where the two sides carry different label sets (`instance` vs none). Validate with `promtool check rules` after extracting the `spec` into a plain rules file.

## Shared vs. unique tokens & cache reuse
- Tokens by cache status: `sum by (status) (rate(llm_cp_prompt_tokens_total[5m]))`
- Segment hit rate: `sum by (segment) (rate(llm_cp_prompt_tokens_total{status=~"shared_hbm|shared_pool"}[5m])) / sum by (segment) (rate(llm_cp_prompt_tokens_total[5m]))`
- Turn-depth reuse heatmap: `sum by (le) (rate(llm_cp_prefix_reuse_ratio_bucket{turn_type="multi_turn"}[5m]))` (heatmap panel, format=heatmap)
- vLLM ground-truth hit rate: `sum(rate(vllm:prefix_cache_hits_total{job=~".*prefill.*"}[5m])) / clamp_min(sum(rate(vllm:prefix_cache_queries_total{job=~".*prefill.*"}[5m])), 1)` (decode workers count hits too, SI-058; chart them separately with `.*decode.*`)
- Routing cache-miss drift: `sum(rate(llm_cp_cache_drift_tokens_total[5m])) / clamp_min(sum(rate(vllm:prefix_cache_hits_total{job=~".*prefill.*"}[5m])), 1)` (SI-033)

## Stage-level rejection funnel
- Funnel: `sum by (stage) (increase(llm_cp_requests_rejected_total[$__range]))` (bar gauge, ordered guard→admit→place→queue).
- Breakdown: `topk(10, sum by (stage, reason) (rate(llm_cp_requests_rejected_total[5m])))`.
- Rejection ratio by tier: `sum by (tier) (rate(llm_cp_requests_rejected_total[5m])) / clamp_min(sum by (tier) (rate(llm_cp_requests_outcome_total[5m])), 0.001)`.
- Worker failures, next to the funnel: `sum by (node_role, tier) (rate(llm_cp_worker_failures_total[5m]))`. They are no rejections and have no outcome (SI-066).
- Hidden unmet demand (scaling advisor row): `sum by (reason) (rate(llm_cp_requests_rejected_total{stage="admit"}[5m]))`.

## Zombie work & timeout prevention
- `sum by (gate, reason) (rate(llm_cp_timeout_work_prevented_total[5m]))`
- Saved vs wasted prefill tokens: `sum(rate(llm_cp_saved_prefill_tokens_total[5m]))` and `sum(rate(llm_cp_wasted_prefill_tokens_total[5m]))`
- vLLM aborts: `sum(rate(vllm:request_success_total{finished_reason="abort"}[5m]))`

## KV protection, evictions & ghosts
- `sum by (mechanism) (rate(llm_cp_kv_blocks_protected_total[5m]))`
- `llm_cp_kv_protected_hbm_ratio` (by `node_role`, threshold line at 0.88)
- `sum by (tier) (rate(llm_cp_mooncake_pinned_hits_total[5m]))`, `sum by (instance) (rate(vllm:num_preemptions_total[5m]))`
- `sum by (layer, reason) (rate(llm_cp_kv_evictions_total[5m]))`
- `sum by (ghost_type) (rate(llm_cp_ghost_entries_prevented_total[5m]))`; leaked quotas: `{ghost_type="leaked_tenant_quota"}`
- `topk(10, sum by (node_id, ghost_type) (rate(llm_cp_ghost_index_drift_total[5m])))`
- `sum by (tier) (rate(llm_cp_orphaned_kv_reclaimed_bytes_total[5m]))` (unit: bytes/sec)

## Hop routing & zero-copy
- Hop mix: `sum by (hop_type) (rate(llm_cp_hop_decisions_total[5m]))`
- Skipped copies: `sum by (reason) (rate(llm_cp_kv_blocks_skipped_copy_total[5m]))`
- Zero-copy savings ratio:
  `sum(rate(llm_cp_kv_blocks_skipped_copy_total{reason!="aborted_pre_hop"}[5m])) / clamp_min(sum(rate(llm_cp_kv_blocks_skipped_copy_total{reason!="aborted_pre_hop"}[5m])) + sum(rate(llm_cp_kv_blocks_transferred_total[5m])), 1)`
- P99 transfer per link: `histogram_quantile(0.99, sum by (le, source_node, target_node) (rate(llm_cp_kv_transfer_latency_ms_bucket[5m])))`

## Multi-tenant fairness
- `topk(10, sum by (tenant_id) (rate(llm_cp_tenant_compute_tokens_total[5m])))`
- `topk(10, max by (tenant_id) (llm_cp_tenant_kv_share_ratio))` (threshold lines 0.05 free / 0.15 paid)
- `sum by (gate) (rate(llm_cp_tenant_isolated_total[5m]))`
- Jain's Fairness Index \(J = (\sum x_i)^2 / (n \sum x_i^2)\) over active tenants:
  ```
  (sum(rate(llm_cp_tenant_compute_tokens_total[5m])))^2
  /
  (
    count(sum by (tenant_id) (rate(llm_cp_tenant_compute_tokens_total[5m])) > 0)
    *
    sum((sum by (tenant_id) (rate(llm_cp_tenant_compute_tokens_total[5m])))^2)
  )
  ```
  1.0 = perfectly fair; 1/n = one tenant takes everything. Tenants folded into `__other__` count as one tenant.

## Interactive latency isolation (p99_spread)
- TTFT spread: `histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class!="interactive"}[5m]))) - histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class="interactive"}[5m])))`
- Queue-wait spread: same with `llm_cp_queue_wait_ms_bucket`.
- Waiting requests: `sum by (traffic_class) (llm_cp_queue_depth)`, next to `sum(vllm:num_requests_waiting)`, which stays short because requests wait in the control plane (SI-060).
- Side-by-side: `histogram_quantile(0.99, sum by (le, traffic_class) (rate(llm_cp_ttft_ms_bucket[5m])))` and the same for `llm_cp_tpot_ms_bucket`.
- `sum by (mechanism) (rate(llm_cp_interactive_fasttrack_total[5m]))`

## GPU concurrency roofline
- Time-weighted limiter share per role: `avg by (role, bottleneck) (avg_over_time(llm_cp_gpu_concurrency_limiter_state[$__range]))` (stacked bars sum to 1 per role).
- Active vs theoretical: `sum by (role) (llm_cp_gpu_active_concurrency)` vs `sum by (role) (llm_cp_gpu_theoretical_max_concurrency)`.
- Hardware: `avg(DCGM_FI_PROF_SM_ACTIVE)`, `avg(DCGM_FI_PROF_DRAM_ACTIVE)` (join to role via the pod/node labels DCGM exporter adds; target band 0.90–0.95).

## Disaggregated capacity & scaling advisor
- `llm_cp_pool_pressure_index` (threshold 0.93), `llm_cp_pool_marginal_slo_gain_ms`
- Current recommendation: `llm_cp_scaling_recommendation_state == 1` (state timeline panel)
- KEDA trigger example (decode pool): query `max(llm_cp_scaling_recommendation_state{target=~"scale_decode|scale_both"})`, threshold `1`.
