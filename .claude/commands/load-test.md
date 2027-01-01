---
description: Plan, run (with confirmation), and analyse a load test against the inference stack, checking the 90-95% GPU utilization and SLO acceptance gates and logging tuning decisions.
argument-hint: "<plan|run|analyse> [target url] [mix e.g. chat=30,agent=40,rag=20,batch=10] [rate] [duration]"
disable-model-invocation: true
---

Load test: $ARGUMENTS

## plan (default)
Use the load-testing-and-tuning skill to propose: workload mix and tenant split, offered-load steps, duration, the tool (`vllm bench serve` for single-endpoint curves; the project's multi-turn generator for agent/RAG mixes), the metrics to watch, and the acceptance gates. Show the exact commands. Do not start traffic.

If the target is the fake stack (compose or kind, CLAUDE.md Part 4), say so up front: the run is functional only (does shedding, queuing, pinning and alerting behave), its latencies and utilization come from illustrative profiles, and nothing from it may calibrate constants or count toward the 90–95% gates. Prefer `/scenario` for that purpose.

## run
1. Confirm the target URL and kube context with the user; refuse to target a protected (production) context unless the user explicitly confirms this run is approved.
2. Record start time, versions (image tags, `config.py` tunables), and replica counts.
3. Run the commands from the plan step by step, watching `promql.py --firing` between steps; stop early if a critical alert fires or Paid rejection exceeds 1%.

## analyse
Delegate to the `capacity-tuning-analyst` subagent with the result files, the time window, and the plan. Report gate results, the bottleneck pool, calibration updates, and the proposed tuning change; append the entry to `docs/tuning-log.md`.
