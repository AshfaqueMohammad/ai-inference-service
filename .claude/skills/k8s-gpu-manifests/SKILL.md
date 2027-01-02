---
name: k8s-gpu-manifests
user-invocable: false
description: Conventions and templates for the k8s/ manifests - namespaces, GPU/RDMA resources, vLLM prefill/decode Deployments (probes wired to Declare Warm, /dev/shm, IPC_LOCK, hostNetwork vs Multus), Mooncake store, DCGM exporter with 1s profiling metrics, control-plane Deployment and readiness, PDBs, NetworkPolicies, ServiceMonitors, the dev-fake Kustomize overlay for GPU-free kind clusters, and validation with kubeconform, server dry-run and promtool. Use when creating or reviewing anything under k8s/ or planning a rollout.
---

# Kubernetes GPU manifests

## Layout (CLAUDE.md Part 2 plus integration files)
`namespaces.yaml`, `dcgm-exporter.yaml`, `mooncake-store.yaml`, `vllm-prefill.yaml`, `vllm-decode.yaml`, `control-plane.yaml`, `monitoring.yaml`; optional `gateway.yaml` (Envoy AI Gateway), `redis.yaml` (control-plane Redis), `ray/` (KubeRay). Namespaces: `llm-serving`, `llm-control`, `monitoring`, `gpu-operator`, `envoy-gateway-system`.

## Cluster prerequisites
- Host NVIDIA driver that supports CUDA 13.0 (R580 or newer), required by `vllm/vllm:v0.34.0`; the Terraform bootstrap asserts it.
- NVIDIA GPU Operator (Lambda images ship drivers: `driver.enabled=false`; on RKE2 point the toolkit at `/var/lib/rancher/rke2/agent/etc/containerd/config.toml.tmpl` and socket `/run/k3s/containerd/containerd.sock`). Disable its bundled DCGM exporter if you deploy `dcgm-exporter.yaml` (only one profiling client per GPU).
- RDMA (only when the cluster has it, CLAUDE.md Part 1 §2): Mellanox `k8s-rdma-shared-dev-plugin` exposing `rdma/rdma_shared_device_a`. GPUDirect RDMA in `vllm/vllm:v0.34.0` goes through DMA-BUF, not `nvidia-peermem`; never set `WITH_NVIDIA_PEERMEM=1` (the Mooncake connector refuses it with the default extensible KV cache). Without InfiniBand/RoCE (Terraform output `rdma_enabled=false`), skip the plugin, drop the RDMA resource lines below and set both Mooncake transports to TCP: store JSON `protocol: tcp` and `mooncake_protocol: tcp` in `kv_connector_extra_config` (both default to `rdma`, independently). Keep this as one toggle (Helm value `rdma.enabled` or a Kustomize overlay). The A100 40GB target is Ethernet-only, so the toggle defaults to off.
- Node labels `role=prefill|decode|kv-store` (set by Terraform bootstrap); taint GPU nodes `nvidia.com/gpu=present:NoSchedule` and tolerate it in GPU pods.

## vLLM worker template (decode shown; prefill differs in role/kv_role/name)
One replica per node, one A100 40GB per replica. Lambda's single-GPU A100 hosts have 30 vCPUs and about 220 GiB of RAM, so the requests below leave room for system pods.
```yaml
spec:
  replicas: 1                               # first deployment: 1 prefill + 1 decode (SI-038); the next step is 2 of each
  strategy: {type: RollingUpdate, rollingUpdate: {maxUnavailable: 1, maxSurge: 0}}   # a surge pod would need a spare GPU node; with 1 replica, a rollout stops serving until the new pod is WARM
  template:
    metadata: {labels: {app: vllm-decode, role: decode}}
    spec:
      nodeSelector: {role: decode}
      tolerations: [{key: nvidia.com/gpu, operator: Exists, effect: NoSchedule}]
      hostNetwork: true                     # Mooncake uses the host NIC directly; fixed ports are safe with one replica per node
      dnsPolicy: ClusterFirstWithHostNet
      terminationGracePeriodSeconds: 600    # let in-flight streams finish after DRAINING
      containers:
        - name: vllm
          image: vllm/vllm:v0.34.0          # or vllm/vllm-openai:v0.34.0 (CLAUDE.md Part 2 §3); same on P and D
          # Decode runs MooncakeConnector (P->D) alone: with the store connector, every turn would send the whole prompt (SI-058).
          # Prefill uses MultiConnector = MooncakeConnector (kv_producer) + MooncakeStoreConnector (shared pool, kv_both); there,
          # connector settings go inside each entry, because MultiConnector ignores them at the top level:
          # {"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[
          #   {"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"tcp","kv_lease_duration":30}},
          #   {"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}]}}   # + "enable_lookup":false if its pool link is too slow (SI-002)
          # Leave --gpu-memory-utilization unset (v0.34.0 sizes the KV cache).
          args: ["--model=/models/Qwen3.5-4B", "--served-model-name=qwen3.5-4b", "--dtype=bfloat16", "--tensor-parallel-size=1",
                 "--language-model-only", "--max-model-len=131072", "--max-num-seqs=128", "--max-num-batched-tokens=2304",
                 "--enable-prefix-caching", "--block-size=576", "--port=8000", "--default-chat-template-kwargs={\"enable_thinking\":false}",
                 "--reasoning-parser=qwen3", "--enable-auto-tool-choice", "--tool-call-parser=qwen3_coder",
                 "--kv-transfer-config={\"kv_connector\":\"MooncakeConnector\",\"kv_role\":\"kv_consumer\",\"kv_connector_extra_config\":{\"mooncake_protocol\":\"tcp\",\"kv_lease_duration\":30}}",
                 "--kv-events-config={\"enable_kv_cache_events\":true,\"publisher\":\"zmq\",\"endpoint\":\"tcp://*:5557\",\"replay_endpoint\":\"tcp://*:5558\",\"topic\":\"kv-events\"}"]
          env:
            - {name: VLLM_MOONCAKE_BOOTSTRAP_PORT, value: "8998"}
            # prefill only, required there: {name: MOONCAKE_CONFIG_PATH, value: /etc/mooncake/store.json}; ConfigMap: master_server_address mooncake-store:50051, protocol tcp (vLLM defaults to rdma)
            - {name: HF_TOKEN, valueFrom: {secretKeyRef: {name: hf-token, key: token, optional: true}}}   # Qwen/Qwen3.5-4B is not gated
          ports: [{name: http, containerPort: 8000}, {name: bootstrap, containerPort: 8998}, {name: kv-events, containerPort: 5557}]
          resources:
            requests: {cpu: "24", memory: 64Gi, nvidia.com/gpu: 1}    # add rdma/rdma_shared_device_a: 1 only when rdma.enabled=true
            limits: {memory: 64Gi, nvidia.com/gpu: 1}                 # includes /dev/shm; prefill needs 160Gi, because it also lends a 64GB Mooncake segment
          securityContext: {capabilities: {add: ["IPC_LOCK"]}}
          startupProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 10, failureThreshold: 180}
          readinessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 5, failureThreshold: 3}
          livenessProbe: {httpGet: {path: /health, port: 8000}, periodSeconds: 15, failureThreshold: 4}
          lifecycle:
            preStop: {exec: {command: ["sh", "-c", "curl -sf -XPOST http://control-plane.llm-control:8000/internal/workers/${POD_NAME}/drain; sleep 20"]}}
          volumeMounts: [{name: dshm, mountPath: /dev/shm}, {name: models, mountPath: /models, readOnly: true}]
      volumes:
        - {name: dshm, emptyDir: {medium: Memory, sizeLimit: 16Gi}}
        - {name: models, hostPath: {path: /lambda/nfs/<filesystem>/models, type: Directory}}   # or an init container pulling from S3
```
Resource name is `nvidia.com/gpu` (the post-edit hook and contract checker reject `https://nvidia.com`). The image must be `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (optionally with their shared digest); the contract checker errors when a vLLM manifest has neither and the post-edit hook flags any other vLLM tag. Add `POD_NAME` via the downward API. Kubernetes readiness only says "process healthy"; placement eligibility (WARM) is decided by the control plane after warm-up and the P→D probe.

## Other workloads
- **Mooncake store** (CLAUDE.md Part 2 §2): Store master `mooncake_master --port 50051` (Deployment, 1 replica, Service `mooncake-store`) plus store segments on `role=kv-store` nodes (DaemonSet, hostNetwork, `hostPath: /mnt/nvme/mooncake`, DRAM sized via `global_segment_size`, `protocol` from the RDMA toggle). Port 50051 is the master only; P→D transfers go through each prefill worker's bootstrap port (8998). Use Mooncake 0.3.14 for the master and segments, the `mooncake-transfer-engine` version bundled in `vllm/vllm:v0.34.0`.
- **DCGM exporter**: DaemonSet on GPU nodes, image `nvcr.io/nvidia/k8s/dcgm-exporter:<pinned>`, args `-f /etc/dcgm-exporter/counters.csv -c 1000`, `SYS_ADMIN` capability for profiling fields, port 9400, `DCGM_EXPORTER_KUBERNETES=true`. counters.csv lines are `FIELD, type, help`: include `DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_DRAM_ACTIVE`, `DCGM_FI_PROF_NVLINK_TX_BYTES`, `DCGM_FI_PROF_NVLINK_RX_BYTES`, `DCGM_FI_PROF_PCIE_TX_BYTES`, `DCGM_FI_PROF_PCIE_RX_BYTES`. On RDMA clusters, InfiniBand port counters come from node-exporter's `infiniband` collector (CLAUDE.md Part 2 §1), not DCGM. Single-GPU nodes have no NVLink peer, so keep the NVLink fields but expect no traffic in them; on Ethernet, take NIC load from node-exporter's `netdev` collector.
- **Control plane**: Deployment in `llm-control` (1 active replica + standby, SI single-queue note), port 8000 (`/v1/*`, `/metrics`), `livenessProbe` `/livez` (process only), `readinessProbe` `/readyz` (200 only with ≥ 1 WARM prefill and ≥ 1 WARM decode), config via ConfigMap → `CP_*` env, Redis URL from a Secret.
- **ServiceMonitors** (label must match the Prometheus `serviceMonitorSelector`, e.g. `release: kube-prometheus-stack`): control-plane, vllm-prefill, vllm-decode on port 8000 `/metrics`; dcgm-exporter on 9400 with `interval: 1s` and `scrapeTimeout` < 1s.
- **PDBs** for vLLM pools and the control plane (`maxUnavailable: 1` for the vLLM pools: with one replica, `minAvailable: 1` would block every node drain); **NetworkPolicies**: gateway → control-plane:8000; control-plane → vLLM 8000/8998 and ZMQ 5557/5558; P ↔ D bootstrap/transfer ports; monitoring → all metrics ports; control-plane → Redis.

## Dev-fake overlay (`k8s/overlays/dev-fake/`, CLAUDE.md Part 4)
Runs the same base manifests on kind without GPUs. It only swaps images (`images:` for `vllm/vllm`, `vllm/vllm-openai` and `kvcacheai/mooncake` to `llm-cp-fakes:dev`), sets the fake worker command while keeping the base args, requests `nvidia.com/gpu: 1` (satisfied by a patched extended resource or fake-gpu-operator), drops `hostNetwork`, `IPC_LOCK`, RDMA and big resource requests, sets both Mooncake protocols to `tcp`, replaces the DCGM DaemonSet with a `dcgm-exporter` Service over the fake workers, and removes the Mooncake segment DaemonSet. Probes, Services, ServiceMonitors, the PrometheusRule and the dashboard stay untouched, so Tier 3 tests the real wiring. Full patch list and kind steps: fake-stack → `reference/dev-stack.md`. Fake images never appear in base manifests (post-edit hook, `check_contract.py --section fakes`).

## Validate before proposing apply (`/k8s-validate`)
```bash
kubeconform -strict -summary -ignore-missing-schemas -ignore-filename-pattern 'overlays/' \
  -schema-location default \
  -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json' k8s/
kubectl kustomize k8s/overlays/dev-fake | kubeconform -strict -summary -ignore-missing-schemas -schema-location default \
  -schema-location 'https://raw.githubusercontent.com/datreeio/CRDs-catalog/main/{{.Group}}/{{.ResourceKind}}_{{.ResourceAPIVersion}}.json'   # reads stdin
kubectl apply --dry-run=server -f k8s/      # needs a cluster context; never against a protected context without approval
promtool check rules <(yq '.spec' <prometheusrule-extracted>.yaml)
promtool test rules dev/prometheus/tests/*.yaml   # alert unit tests (fake-stack → fake-components)
python .claude/skills/observability-contract/scripts/check_contract.py --section k8s --section alerts --section dashboard --section fakes
```
Rollout order: namespaces → operators/CRDs → Redis/Mooncake → DCGM/monitoring → vLLM decode → vLLM prefill → control plane → gateway route. Use `/deploy` (asks before every mutating step).
