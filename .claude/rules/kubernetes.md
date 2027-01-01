---
paths:
  - "k8s/**"
---

# Kubernetes manifest conventions

- Namespaces: `llm-serving` (vLLM prefill/decode, Mooncake), `llm-control` (control plane, control-plane Redis), `monitoring` (Prometheus, Grafana, DCGM exporter), `gpu-operator`, `envoy-gateway-system`.
- Pin every image to a version tag or digest; never `:latest`. vLLM pods (prefill, decode, and Ray workers that host vLLM) use `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (CLAUDE.md Part 2 §3; same image) with `--dtype bfloat16`, `--tensor-parallel-size 1` and `--block-size 576` on both roles, `nvidia.com/gpu: 1` per pod, no `--gpu-memory-utilization`, and never `WITH_NVIDIA_PEERMEM=1`; Mooncake components use Mooncake 0.3.14 to match the bundled transfer engine. GPU resource name is `nvidia.com/gpu`. RDMA (`rdma/rdma_shared_device_a`) is requested only on clusters with RDMA devices; on Ethernet-only clusters drop it and set both Mooncake transports to TCP: `protocol: tcp` in the store JSON and `mooncake_protocol: tcp` in `kv_connector_extra_config` (the P→D connector defaults to `rdma` independently). Drive all three from one toggle (Helm value or Kustomize overlay) rather than maintaining two copies of the manifests.
- Base manifests use only real images. Fake and reference images (`llm-cp-fakes`, `llm-d-inference-sim`, `vllm/vllm-openai-cpu`, `ai-gateway-testupstream`) belong in `k8s/overlays/dev-fake/` alone (CLAUDE.md Part 4 §5; enforced by the post-edit hook and `check_contract.py --section fakes`). The overlay may swap images and strip GPU-only settings, but must not change probes, Services, ServiceMonitors, alert rules or dashboards beyond what the fake topology requires.
- Mooncake: `k8s/mooncake-store.yaml` runs the Store master `mooncake_master` on port 50051 (Service `mooncake-store`) plus store segments on `role=kv-store` nodes backed by `/mnt/nvme/mooncake`. vLLM workers compose `MooncakeConnector` (P→D, bootstrap port 8998) with `MooncakeStoreConnector` (pool) via `MultiConnector`.
- vLLM pods: `/dev/shm` as `emptyDir: {medium: Memory}` with an explicit `sizeLimit`, `IPC_LOCK` capability for RDMA, node affinity on `role=prefill|decode`, matching `kv_role` (`kv_producer` on prefill, `kv_consumer` on decode), `--enable-prefix-caching`, unique `VLLM_MOONCAKE_BOOTSTRAP_PORT` per instance on a host.
- Readiness wires into Declare Warm: vLLM readiness = `/health`; control-plane `/readyz` returns 200 only when at least one Prefill and one Decode worker are `WARM` (CUDA-graph warm-up done and a P→D transfer test succeeded). Liveness never depends on downstreams.
- Every Deployment/StatefulSet has resource requests and limits, a `PodDisruptionBudget`, `terminationGracePeriodSeconds` long enough to drain streams, and a `preStop` that flips the worker to `DRAINING` first.
- Secrets (HF token, Grafana admin, Redis password) come from `Secret` objects via `secretKeyRef`; never inline credentials.
- Validate before proposing apply: `/k8s-validate` (kubeconform with CRD schemas, `kubectl apply --dry-run=server`, `promtool check rules` on the extracted PrometheusRule). Mutations to protected contexts are blocked by the guard hook.
