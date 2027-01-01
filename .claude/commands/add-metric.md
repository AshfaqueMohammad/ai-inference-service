---
description: Add or wire up a Prometheus metric following the observability contract - declaration, recording call site, test, dashboard panel, and contract check.
argument-hint: "<metric_name> [where it is recorded]"
---

Add or wire the metric: $ARGUMENTS

1. Look the name up in `.claude/skills/observability-contract/metrics_catalog.json`.
   - **In the catalog:** use the exact type, labels, enum values, and buckets. Declare it in the catalog's module (`metrics.py`, or `token_tracker.py` for token attribution metrics) inside `build_metrics(registry)`.
   - **Not in the catalog:** it is an extension beyond CLAUDE.md. Confirm with the user that it is needed, name it `llm_cp_<snake_case>` with a unit suffix, bounded labels only, and add an SI entry describing it. The checker will report it as `unknown_metric` (warning), which is expected.
2. Add the recording call where the event happens, using enum values for labels; one-hot gauges set every state; gauges for departed entities are removed.
3. Add a test in `control_plane/tests/test_telemetry.py` (or the capability's test file) asserting the sample value via an isolated `CollectorRegistry`.
4. Add or update the dashboard panel in `k8s/monitoring.yaml` if that file exists (PromQL from `reference/promql-recipes.md`; title, description, unit, text thresholds).
5. Run `python .claude/skills/observability-contract/scripts/check_contract.py --allow-missing` and the tests; report results.
