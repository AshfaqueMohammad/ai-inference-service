---
description: Staged, confirmed rollout of the inference stack to the current Kubernetes context (namespaces, telemetry, Mooncake, Redis, vLLM prefill/decode, control plane, gateway routes, monitoring) with health checks between stages.
argument-hint: "<all|stage-name> [--image-tag <tag>]"
disable-model-invocation: true
---

Deploy: $ARGUMENTS

## Pre-flight (read-only; stop on any failure)
1. Show the current kube context and namespace. If it matches the protected pattern (`CP_PROTECTED_KUBE_CONTEXTS`, default `prod|production`), state that mutations will be blocked unless the user sets `CP_ALLOW_PROD_MUTATIONS=1` themselves; do not set it.
2. `/verify` must pass, and `/k8s-validate` must report no errors.
3. Images are pinned (no `:latest`) and match the requested tag. `--image-tag` applies to the control-plane image only; vLLM manifests must use `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (CLAUDE.md Part 2 §3) and the rollout stops if they do not. GPU nodes report CUDA 13.0 or higher in `nvidia-smi` (check through the GPU Operator or node bootstrap logs). Secrets referenced by manifests exist (`kubectl get secret <name>` only; never print values).
4. `kubectl diff -f <file>` for each stage file and show a summary of the changes.

## Stages (each needs an explicit "yes" from the user before applying)
| # | Stage | Files | Health check before moving on |
|---|---|---|---|
| 1 | namespaces | `k8s/namespaces.yaml` | namespaces exist |
| 2 | telemetry | `k8s/dcgm-exporter.yaml` | DaemonSet ready on every GPU node; `DCGM_FI_PROF_SM_ACTIVE` scraped |
| 3 | kv store | `k8s/mooncake-store.yaml` | master and store pods ready; port 50051 reachable in-cluster |
| 4 | state | Redis manifest (if present) | pod ready; `PING` via the app's health endpoint |
| 5 | prefill | `k8s/vllm-prefill.yaml` | rollout complete; running pods report image `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (`kubectl get pods -l app=vllm-prefill -o jsonpath='{..image}'`); `/health` ok; warm-up done |
| 6 | decode | `k8s/vllm-decode.yaml` | rollout complete; a P→D test request succeeds |
| 7 | control plane | `k8s/control-plane.yaml` | `/readyz` ok; workers WARM; a test chat completion streams |
| 8 | gateway | Envoy AI Gateway routes and rate-limit policies (if present) | request through the gateway succeeds with tenant headers |
| 9 | monitoring | `k8s/monitoring.yaml` | targets up; rules loaded; no alert firing |

For each stage: `kubectl apply -f <files>` (asks for permission), `kubectl rollout status ... --timeout=10m`, then the health check. Use `python .claude/skills/incident-runbooks/scripts/promql.py --firing` after stages 5–9.

## On failure
Stop the rollout, show the failing resource's events and logs, and propose `kubectl rollout undo` for the affected Deployment (asks). Never continue to the next stage after a failed health check.

## Finish
Report the stages applied, versions deployed, health results, and anything skipped.
