---
name: deploy
description: 'Deploys or upgrades workloads on the k3s cluster with helmfile: the Envoy AI Gateway routes, Redis, the Python control plane, vLLM prefill/decode, Open WebUI, and Prometheus/Grafana. Covers image builds, Secrets created from .env, diff review, rollout checks and an end-to-end smoke test. Use for any change under deploy/ or images/, for getting control-plane code changes onto the cluster, for first-time installs on a fresh cluster, or when the user says ship it, roll out, redeploy or apply.'
argument-hint: "<gateway|redis|control-plane|vllm|webui|monitoring|all>"
---

# Deploy

Component: `$ARGUMENTS`. With `all`, follow the install order in `.claude/rules/kubernetes.md`, which `needs:` in `deploy/helmfile.yaml` also encodes. Read that rule file before changing charts or values.

## 0. Preconditions

- `kubectl get nodes` answers; the SessionStart hook has pointed `KUBECONFIG` at `.kube/config`. If it doesn't answer, the cluster isn't up, so suggest `/gpu-up`.

## 1. Images (control-plane and vllm only, and only when their sources changed)

```bash
tag=$(git rev-parse --short HEAD); git diff --quiet HEAD -- control-plane images || tag="$tag-dirty"
docker buildx build --platform linux/amd64 -f images/control-plane/Dockerfile \
  -t "$IMAGE_REGISTRY/control-plane:$tag" --push control-plane
docker buildx build --platform linux/amd64 -t "$IMAGE_REGISTRY/vllm-mooncake:$tag" --push images/vllm-mooncake
```

- The workstation is arm64, so `--platform linux/amd64` is mandatory.
- The vLLM base image is several GB under emulation. Building it on a GPU node over SSH is much faster: the node has Docker and is already amd64.
- Pushing uploads to the user's registry, and the guard hook asks before each push.
- After a push, set the new tag in the component's values file. A `-dirty` tag is fine for experiments but shouldn't be committed.

## 2. Secrets

Create Secrets from the environment, never from files in the repo. `create … --dry-run=client -o yaml | kubectl apply -f -` makes this idempotent.

| Secret | Namespace | Keys and source |
|---|---|---|
| `gateway-api-keys` | inference | `operator`=`$GATEWAY_API_KEY`, `webui`=`$WEBUI_API_KEY`, `loadtest`=`$LOADTEST_API_KEY` |
| `hf-token` | inference | `token`=`$HF_TOKEN` |
| `regcred` (docker-registry) | inference | `$IMAGE_REGISTRY`, `$IMAGE_REGISTRY_USER`, `$IMAGE_REGISTRY_TOKEN` |
| `webui-secrets` | webui | `secret-key`=`$WEBUI_SECRET_KEY`, `openai-api-key`=`$WEBUI_API_KEY` |
| `grafana-admin` | monitoring | `admin-user`=admin, `admin-password`=`$GRAFANA_ADMIN_PASSWORD` |

Example: `kubectl create secret generic hf-token -n inference --from-literal=token="$HF_TOKEN" --dry-run=client -o yaml | kubectl apply -f -`. Check a Secret with `kubectl describe secret <name>`, which shows keys and sizes but never the values.

## 3. Diff, then apply

```bash
helmfile -f deploy/helmfile.yaml diff -l component=<c>
```

Summarize the diff for the user, and call out anything that:

- restarts pods (Deployment template changes). vLLM restarts take minutes and drop in-flight requests.
- touches a StatefulSet or PVC (Redis data)
- changes CRDs
- changes Service exposure

Then apply:

```bash
helmfile -f deploy/helmfile.yaml apply -l component=<c>
```

## 4. Rollout

Use `kubectl rollout status -n <ns> deploy/<name> --timeout=<t>`, with 3 minutes for the control plane and 20 minutes for vLLM, since weights load and CUDA graphs are captured.

If it hangs, check whether a GPU pod is Pending (no free slice because the strategy isn't `Recreate`) or failing its startupProbe. Hand pod-level digging to the `cluster-debugger` agent.

## 5. Verify end to end

- `python3 scripts/smoke_test.py` runs through the gateway.
- For vLLM changes, also run `python3 scripts/smoke_test.py --long-prompt-tokens 4000`, then confirm `scripts/promql.sh 'sum(rate(vllm:mooncake_bytes_transferred_sum[5m]))'` is above zero. Correct answers alone don't prove the KV cache moved; see `/serve-model`.
- `curl -s localhost:8081/admin/errors?limit=20` on the control plane (background port-forward) shows no new errors.
- `helmfile -f deploy/helmfile.yaml diff -l component=<c>` is now empty.

## Rollback

Revert the values change and apply again. For a quick escape, use `helm -n <ns> history <release>` and then `helm -n <ns> rollback <release> <rev>`, then bring the repo back in line so the next `helmfile diff` is empty.
