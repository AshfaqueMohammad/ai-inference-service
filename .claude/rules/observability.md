---
paths:
  - "control_plane/telemetry/**"
  - "k8s/monitoring.yaml"
  - "k8s/dashboards/**"
---

# Observability conventions

- `.claude/skills/observability-contract/metrics_catalog.json` is the machine-readable copy of every `llm_cp_*` metric, rejection reason, scrape target and alert in CLAUDE.md. Code, dashboards and alerts must match it; run `python .claude/skills/observability-contract/scripts/check_contract.py` after any change here (the post-edit hook runs a drift check automatically).
- Use `/add-metric` for new metrics: CLAUDE.md first (with user approval), then catalog, then code, dashboard panel and test.
- Declare counters with the full exported name (`Counter("llm_cp_requests_rejected_total", ...)`) so the code greps the same as dashboards; `prometheus_client` normalizes the `_total` suffix either way and the catalog lists the exported name.
- Use the metric names exported by `vllm/vllm:v0.34.0` (V1 engine) everywhere (collector, PromQL, dashboards, tests), written as exported: counters with `_total` (`vllm:num_preemptions_total`), histograms with `_bucket` / `_sum` / `_count`. The full list is in the vllm-mooncake-serving skill. Pre-V1 names (`gpu_cache_usage_perc`, `time_per_output_token_seconds`, `gpu_prefix_cache_*`) and `num_prefill_tokens` are not exported by V1; `check_contract.py --section legacy` flags them.
- The four mandatory alerts (`PaidAgentSLOBreach`, `VLLMDecodeKVThrashing`, `ControlPlaneGhostCacheDrift`, `DisaggregatedHopBottleneck`) keep their exact expressions, severities and `for: 2m`.
- Dashboards: every panel has a title and description, units set, and thresholds that do not rely on color alone (use text/threshold markers and a colorblind-safe palette).
