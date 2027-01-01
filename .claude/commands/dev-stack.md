---
description: Bring the hardware-free stack up or down and inspect it - docker compose (Tier 2) or a kind cluster with the k8s/overlays/dev-fake overlay (Tier 3). Local targets only; every mutating step asks first.
argument-hint: "<up|down|status|logs> [compose|kind] [service]"
---

Manage the local stack: $ARGUMENTS (default `status compose`). Load the fake-stack skill (`reference/dev-stack.md` has the services, ports and steps).

Safety: this command only touches `docker compose -f dev/docker-compose.yaml` and the kind cluster `llm-cp-dev` (context `kind-llm-cp-dev`). Pass `--context kind-llm-cp-dev` explicitly on every kubectl/helm call; if that context does not exist, stop. Never target any other context.

## compose
- **up**: `docker build -f fakes/Dockerfile -t llm-cp-fakes:dev .`, then `docker compose -f dev/docker-compose.yaml up -d --build`. Wait for health (`docker compose ... ps`), then check the control plane `/readyz`, Prometheus targets (`localhost:9090/api/v1/targets`: all `up`) and loaded rules. Run one smoke request through the gateway on port 1975.
- **status**: `docker compose -f dev/docker-compose.yaml ps`, control-plane `/readyz`, worker states from the control plane's `/metrics`, and `python .claude/skills/incident-runbooks/scripts/promql.py --firing --url http://localhost:9090`.
- **logs**: `docker compose -f dev/docker-compose.yaml logs --tail 200 <service>` (default `control-plane`).
- **down**: `docker compose -f dev/docker-compose.yaml down`. Use `down -v` only when the user asks to wipe data; the guard hook asks first.

## kind
- **up**: follow the kind steps in `reference/dev-stack.md`: create the cluster from `dev/kind/cluster.yaml`, add GPU capacity (extended-resource patch by default), install the pinned operators, `kind load docker-image llm-cp-fakes:dev llm-cp:dev --name llm-cp-dev`, then `kubectl --context kind-llm-cp-dev apply -k k8s/overlays/dev-fake`. Before applying, render the overlay (`kubectl kustomize k8s/overlays/dev-fake`) and confirm no real `vllm/vllm` image remains. Wait for rollout, then check `/readyz`, ServiceMonitor targets and the PrometheusRule.
- **status**: `kubectl --context kind-llm-cp-dev get pods -A`, warm state from the control plane, firing alerts (port-forward Prometheus first).
- **logs**: `kubectl --context kind-llm-cp-dev logs -n <ns> deploy/<name> --tail 200`.
- **down**: `kind delete cluster --name llm-cp-dev` (asks).

Report a short table: component, state, endpoint, problems found.
