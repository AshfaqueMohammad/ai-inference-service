---
description: Validate Kubernetes manifests offline - YAML lint, kubeconform schemas, helm lint/template, the observability contract for manifests/alerts/dashboard, and promtool rule checks. Never touches a cluster.
argument-hint: "[path under k8s/] (default: k8s/)"
---

Validate manifests in: $ARGUMENTS (default `k8s/`)

Run each available tool and report a table (check, result, first error). Mark missing tools as "not run" with an install hint.
1. `yamllint -d relaxed <path>` (if installed).
2. `kubeconform -strict -summary -ignore-missing-schemas -ignore-filename-pattern 'overlays/' <path>` (overlays hold partial patches); for CRDs (ServiceMonitor, PrometheusRule, RayCluster, Envoy Gateway/AI Gateway resources) add `-schema-location default -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'` when network access is allowed.
3. For Helm charts or values: `helm lint` and `helm template ... | kubeconform -strict -summary -`. For each Kustomize overlay (at least `k8s/overlays/dev-fake`): `kubectl kustomize <overlay> | kubeconform -strict -summary -ignore-missing-schemas -`, and check the rendered dev-fake output contains no real `vllm/vllm` or `kvcacheai/mooncake` image and still carries the base probes, Services and ServiceMonitors.
4. `python .claude/skills/observability-contract/scripts/check_contract.py --section k8s`, `--section alerts`, `--section dashboard` and `--section fakes` (add `--allow-missing` while incomplete).
5. If `promtool` is installed: extract the PrometheusRule `spec` from `k8s/monitoring.yaml` into a temporary rules file and run `promtool check rules` on it; run `promtool test rules dev/prometheus/tests/*.yaml` when the alert unit tests exist.
6. Review for the checks tools miss: images pinned (no `:latest`), every vLLM container on `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` with `--dtype bfloat16`, `--tensor-parallel-size 1`, `--block-size 576` and the other CLAUDE.md Part 2 §3 limits identical on both roles, no `--gpu-memory-utilization` and no `WITH_NVIDIA_PEERMEM=1`, `MOONCAKE_CONFIG_PATH` set, `nvidia.com/gpu: 1` per vLLM pod, RDMA resource, store JSON `protocol` and connector `mooncake_protocol` all consistent with the cluster's RDMA toggle, `mooncake_protocol` and `kv_lease_duration` inside the MooncakeConnector entry (ignored at the MultiConnector top level), `/dev/shm` volume, `IPC_LOCK`, readiness wired to Declare-Warm, nodeSelector `role=...`, resource requests and limits on every container, no secrets in plain manifests, and no fake or reference image (`llm-cp-fakes`, `llm-d-inference-sim`, `vllm/vllm-openai-cpu`, `ai-gateway-testupstream`) outside `k8s/overlays/dev-fake/`.
