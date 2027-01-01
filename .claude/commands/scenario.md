---
description: Run a fault + load scenario from fakes/scenarios against the local compose or kind stack and report expected vs observed control-plane reactions and alerts; alert scenarios double as runbook rehearsals. Local stacks only.
argument-hint: "<scenario name|list> [compose|kind]"
---

Scenario: $ARGUMENTS (target defaults to `compose`). Load the fake-stack skill (`reference/scenarios.md`) and, for alert scenarios, the incident-runbooks skill.

1. `list` (or no name): show the scenarios in `fakes/scenarios/*.yaml` with name, description, duration and the alert each one expects.
2. Check the stack is up (`/dev-stack status <target>`) and running the worker profile the scenario names; if not, say what to start and stop.
3. Run `python -m fakes.scenarios fakes/scenarios/<name>.yaml --target <target> --prometheus http://localhost:9090` (kind: port-forward Prometheus first). The runner refuses any kube context other than `kind-llm-cp-dev`; never point it elsewhere.
4. While it runs, poll `python .claude/skills/incident-runbooks/scripts/promql.py --firing --url http://localhost:9090` at a modest interval and note when expected alerts go pending and firing.
5. For an alert scenario, walk the matching runbook against the local Prometheus (`promql.py --alert <AlertName> --url http://localhost:9090`) and note any step whose query or guidance did not match what the stack showed.
6. Report a table of expectations (alert or metric query, expected, observed, pass/fail), the runner's exit code, and runbook mismatches. A pass shows the mechanism works on the fakes; it says nothing about real-cluster latency or the 90–95% utilization gates.
