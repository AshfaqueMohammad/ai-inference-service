---
description: Read-only snapshot of the running inference cluster - nodes by role and GPU capacity, workload health, warm state, pool pressure, limiter states, scaling recommendation, and firing alerts.
argument-hint: "[namespace]"
---

Produce a read-only status report for the current cluster. Optional namespace filter: $ARGUMENTS

Use only read commands (`kubectl get/describe/top`, `promql.py`). If a command needs credentials or a port-forward that is not available, say which part of the report is missing.

1. **Context**: `kubectl config current-context` and whether it is protected.
2. **Nodes**: `kubectl get nodes -L role -o wide` and GPU allocatable/allocated per node (`kubectl describe nodes` filtered to `nvidia.com/gpu`); flag NotReady or cordoned nodes.
3. **Workloads**: pods for prefill, decode, Mooncake, control plane, Redis, gateway, DCGM, with restarts in the last hour and any not Ready.
4. **Signals** via `python .claude/skills/incident-runbooks/scripts/promql.py`: `--firing`, `--recipe pool_pressure`, `--recipe limiter_state`, `--recipe scaling_recommendation`, `--recipe p99_ttft_by_class`, `--recipe rejections_by_stage_reason`, `--recipe sm_dram_by_role_hint`.
5. **Summary** (top of the report): overall health in one sentence, GPU utilization versus the 90–95% target, anything needing attention with the suggested next command (`/triage <alert>` for firing alerts).
