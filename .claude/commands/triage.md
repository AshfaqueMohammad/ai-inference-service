---
description: Investigate a firing alert or production symptom with the sre-incident-responder subagent (read-only evidence first, mitigations proposed for approval).
argument-hint: "[PaidAgentSLOBreach|VLLMDecodeKVThrashing|ControlPlaneGhostCacheDrift|DisaggregatedHopBottleneck|NoWarmWorkers|RetryStorm|SilentKVRecompute|<symptom>]"
---

Triage: $ARGUMENTS

1. If no alert or symptom was given, run `python .claude/skills/incident-runbooks/scripts/promql.py --firing` and triage the most severe firing alert (critical before warning).
2. Delegate to the `sre-incident-responder` subagent with the alert/symptom, the firing-alert output, and the current kube context.
3. Present its report: status, the clause that fired, evidence, root cause or hypothesis, and proposed mitigations with exact commands. Do not run any mitigation until the user approves the specific command.
4. After an approved mitigation, ask the subagent to verify recovery and write the incident note under `docs/incidents/`.
