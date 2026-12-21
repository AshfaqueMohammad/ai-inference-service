# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

An end-to-end LLM inference service. Terraform launches GPU instances on Lambda Cloud, Ansible turns them into a k3s cluster with HAMi GPU slicing and KEDA, and helmfile deploys the serving stack onto it:

```
Open WebUI ─┐                                           ┌─▶ vLLM prefill (kv_producer) ──┐
Locust ─────┼─▶ Envoy AI Gateway ─▶ control plane ──────┤        Mooncake KV transfer     │
clients ────┘   API keys, model     admission → queue   └─▶ vLLM decode  (kv_consumer) ◀──┘
                routing, timeouts   → router (Python)        on HAMi GPU slices, KEDA-scaled
                                         │
                                       Redis  (admission, queue, router state, error log)
Prometheus scrapes every hop · Grafana dashboards · KEDA scales prefill/decode from Prometheus
```

**Status: greenfield.** The layout and commands below are the target. Create components at these paths, and update this file in the same change whenever a path, command or contract moves.

Envoy AI Gateway is now named **Agent Router** (repo `github.com/theagentrouter/agent-router`; `aigateway.envoyproxy.io` redirects to `theagentrouter.ai`). Its CRD group `aigateway.envoyproxy.io`, Helm charts and images kept their names.

## Layout and ownership

Each layer owns its resources. Fix drift in the owning layer and re-apply. Don't hand-patch nodes, and don't `kubectl edit` objects that helmfile manages.

| Path | Owns | Guide |
|---|---|---|
| `infra/terraform/base/` | long-lived: SSH key, firewall rules, persistent filesystem (model cache) | `.claude/rules/terraform.md` |
| `infra/terraform/cluster/` | ephemeral: GPU instances; renders the Ansible inventory | 〃 |
| `infra/ansible/` | nodes and platform: NVIDIA container runtime, k3s, HAMi, KEDA; writes `.kube/config` | `.claude/rules/ansible.md` |
| `deploy/` | every workload via `deploy/helmfile.yaml`: Envoy Gateway + AI gateway, Redis, control plane, vLLM, Open WebUI, Prometheus/Grafana | `.claude/rules/kubernetes.md` |
| `deploy/models.yaml` | single source of truth for served models; gateway routes, the control-plane registry and vLLM releases all render from it | 〃 |
| `control-plane/` | Python service: admission, queue, router, PD dispatch, error log | `.claude/rules/control-plane.md` |
| `images/` | Dockerfiles: `vllm-mooncake/`, `control-plane/` | `.claude/rules/kubernetes.md` |
| `loadtest/` | Locust scenarios; `results/<run>/summary.md` is committed, raw output is not | `.claude/rules/loadtest.md` |
| `scripts/` | `lambda-instances.sh`, `promql.sh`, `smoke_test.py` | — |

The guides in `.claude/rules/` load automatically when you touch matching files. Read the relevant one before creating a component's first file. Avoid `build/`, `lib/` and `env/` as source directory names, because the Python `.gitignore` template ignores them everywhere.

## Request path

1. **Gateway** authenticates the API key, forwards the tenant as `x-tenant-id`, and routes on the model to the control plane. It extracts the model from the body into `x-ai-eg-model`. `AIServiceBackend` can only reach the control plane through an Envoy Gateway `Backend` (FQDN), not a Service. The gateway itself answers `GET /v1/models` from the AIGatewayRoute rules, and that's where Open WebUI's model list comes from.
2. **Admission** (Redis) atomically reserves tenant concurrency and token budget. It rejects with 429 (tenant over limit) or 503 (system overloaded), both with `Retry-After`.
3. **Queue** (Redis): a per-model priority queue where requests wait until an endpoint has headroom. Past the deadline the request gets a 503.
4. **Router** (Redis) picks a prefill endpoint (prefix-cache affinity, bounded by load) and a decode endpoint (least loaded). It decides from per-endpoint in-flight counters plus scraped vLLM metrics.
5. **Dispatch** is a two-phase call: prefill with `max_tokens=1` plus `kv_transfer_params`, then decode with the `kv_transfer_params` that prefill returned. The decode SSE stream is relayed to the client.
6. **Release**: reservations are released on every exit path (success, error, timeout, client disconnect). Failures go to the Redis error stream, tagged with the phase that failed.

The control plane binds a request to an endpoint as late as possible, holding it in its own queue instead of letting vLLM's internal queue grow. If `vllm:num_requests_waiting` stays above zero, the router's capacity model is wrong.

## Invariants that span components

- **Timeouts nest.** From outermost to innermost: client, then the gateway route timeout (`AIGatewayRoute rules[].timeouts`, default 60 s, which cuts off long generations), then the control-plane queue deadline plus generation budget, then the per-chunk idle timeout to vLLM. Changing one means checking the others.
- **`x-request-id` joins** Envoy access logs, control-plane logs, the error stream and vLLM logs. It's sent as `X-Request-Id` on both PD phases and echoed on every response, including errors.
- **Errors use the OpenAI error schema** (`{"error": {"message", "type", "code"}}`). 429 means a tenant limit, 503 means overload or queue timeout, and 502/504 mean a vLLM failure. Open WebUI, Locust and SDK clients depend on this.
- **Correct answers don't prove PD works.** If the router misses part of the Mooncake handshake, decode silently recomputes the prefill and every answer still looks right. Prove that KV moved using the Mooncake transfer metrics (see `/serve-model`).
- **One model id everywhere.** `deploy/models.yaml` drives the AIGatewayRoute header match, the control-plane registry and vLLM's `--served-model-name`.
- **No prompt or completion text** goes into Redis, logs, metric labels or error records; store token counts only.
- **Only the gateway and Open WebUI are reachable from outside.** vLLM, Redis, the control plane (including its admin port), Prometheus and Grafana stay cluster-internal; reach them with `kubectl port-forward` in the background.
- **Each limit lives in one layer.** Tenant quotas live in control-plane admission. The gateway's token rate limiting (`llmRequestCosts`) stays off unless quotas move there on purpose.
- **Check fields and flags against the pinned version, not memory.** The AI gateway, vLLM, Mooncake and HAMi change quickly. Use `kubectl explain <kind>.spec --recursive`, `vllm serve --help`, the release notes, and `/metrics` output.

## Commands

A SessionStart hook (`.claude/hooks/session-start.sh`) exports `KUBECONFIG=<repo>/.kube/config` (written by Ansible) and `ANSIBLE_CONFIG`, and it sources `.env` before every Bash command. So tools always target this cluster, and secrets are available without appearing in the transcript.

```bash
# Control plane (uv, Python 3.13)
cd control-plane && uv sync
uv run pytest                                   # all tests; integration tests need Redis on localhost:6379
uv run pytest -m "not integration"              # no Redis needed
uv run pytest tests/unit/test_admission.py::test_rejects_over_budget    # a single test
uv run ruff check . && uv run ruff format --check . && uv run mypy src
docker run -d --rm --name cp-redis -p 6379:6379 redis:7.4-alpine         # Redis for integration tests

# Terraform: base = long-lived, cluster = GPU instances. Apply only reviewed saved plans.
terraform -chdir=infra/terraform/cluster init
terraform -chdir=infra/terraform/cluster plan -var-file=profiles/dev.tfvars -out=tfplan
terraform -chdir=infra/terraform/cluster apply tfplan
terraform fmt -check -recursive infra/terraform && terraform -chdir=infra/terraform/cluster validate

# Ansible (put flags first so permission rules can match check mode)
ansible-playbook --check --diff infra/ansible/site.yml [--tags nvidia,k3s,hami,keda] [--limit <host>]
ansible-playbook infra/ansible/site.yml
ansible-lint infra/ansible

# Workloads
helmfile -f deploy/helmfile.yaml diff  [-l component=vllm]
helmfile -f deploy/helmfile.yaml apply [-l component=vllm]

# Checks
python3 scripts/smoke_test.py [--long-prompt-tokens 4000]  # /v1/models + blocking and streaming chat via the gateway
scripts/promql.sh 'sum by (role) (vllm:num_requests_waiting)'   # instant PromQL via the API server proxy
scripts/lambda-instances.sh [--capacity]                         # what is billing now / where capacity exists

# Load (see /load-test)
cd loadtest && uv run locust -f locustfile.py --headless -u 50 -r 5 -t 10m --host "$GATEWAY_URL" --csv results/<run>/locust
```

Workstation tools: terraform, ansible, ansible-lint, kubectl, helm with the helm-diff plugin (`helm plugin install https://github.com/databus23/helm-diff`), helmfile, uv, docker with buildx, and jq.

## Cost and safety

- **GPU instances bill until terminated.** Each session opens with a one-line Lambda spend summary. `/gpu-up` and `/gpu-down` run only when the user types them, so suggest them rather than reproducing their steps.
- **Terraform**: run `plan -out`, summarize the plan, and apply the saved plan once the user approves. `.claude/hooks/guard-bash.sh` blocks `-auto-approve` and bare `terraform destroy`. To destroy, use `plan -destroy -out=destroy.tfplan` and apply that plan.
- The same hook also:
  - blocks Redis `FLUSHALL`/`FLUSHDB`
  - blocks printing secrets: `.env`, the kubeconfig, Terraform state, `kubectl get secret -o …`
  - blocks overriding the kube context
  - blocks never-ending commands (`logs -f`, `port-forward`, `--watch`, `locust` without `--headless`) unless they run in the background
  - asks before `kubectl delete namespace|pvc`, `helm uninstall`, `helmfile destroy` and image pushes
- **Secrets** come from `.env` (template: `.env.example`). Never write them into values files, tfvars or manifests. Create Kubernetes Secrets from env vars with `kubectl create secret … --dry-run=client -o yaml | kubectl apply -f -`.
- **Images**: the workstation is macOS arm64 and the GPU nodes are x86_64. Build with `docker buildx build --platform linux/amd64`, tag with the git short SHA, and never use `latest`. Avoid arm64 instance types (GH200).
- **Pin every external version** (k3s, charts, images including vLLM and Mooncake) in `infra/ansible/group_vars/all.yml`, `deploy/helmfile.yaml` or the Dockerfiles.

## Skills and agents

| Skill | Purpose |
|---|---|
| `/gpu-up [dev\|perf]` | user-only: Terraform, then Ansible, ending with a verified kubeconfig and GPU slices |
| `/gpu-down` | user-only: save what lives only on the cluster, destroy instances, confirm nothing still bills |
| `/converge` | Ansible layer: check mode, apply, idempotency check, verify GPUs are schedulable |
| `/deploy <component\|all>` | images, secrets, helmfile diff and apply, rollout, smoke test |
| `/serve-model <model>` | add or resize a model: HAMi slices, PD ratio, vLLM/Mooncake flags, KEDA; proves KV moves |
| `/load-test <scenario>` | Locust run correlated with Prometheus, written to `loadtest/results/<run>/summary.md` |
| `/triage [request-id\|symptom]` | walk a failing or slow request hop by hop |
| `/observability` | metrics, scrape configs, dashboards, alerts, PromQL library |

Agents in `.claude/agents/`:

- `cluster-debugger`: read-only pod and GPU diagnosis that keeps noisy output out of the main context.
- `perf-analyst`: finds bottlenecks from Locust output and Prometheus.
- `infra-reviewer`: reviews diffs under `infra/`, `deploy/` and `images/` for cost, exposure, pinning, secrets and GPU sizing.
