---
paths:
  - "deploy/**"
  - "images/**"
---

# Workloads on k3s (helmfile)

`deploy/helmfile.yaml` declares every release with a pinned chart version, a namespace, values files and a `component` label (`gateway`, `redis`, `control-plane`, `vllm`, `webui` or `monitoring`).

- Our own components are small local charts in `deploy/charts/`.
- Third-party charts are pinned, and any remote values file is vendored at the pinned tag rather than fetched from `main` at deploy time.
- `deploy/models.yaml` feeds the gateway routes, the control-plane registry ConfigMap and one `vllm-pd` release per model, so a model id can't drift between them.
- Every pod carries `app.kubernetes.io/name` and `app.kubernetes.io/component`. vLLM pods also carry `role` (prefill or decode) and `model`.

## Namespaces and install order

| Namespace | Holds |
|---|---|
| `envoy-gateway-system` | Envoy Gateway and the proxy pods |
| `envoy-ai-gateway-system` | AI gateway controller |
| `inference` | Gateway `inference-gw`, routes, control plane, Redis, vLLM, ScaledObjects |
| `webui` | Open WebUI |
| `monitoring` | Prometheus and Grafana |

Ansible owns `kube-system` (HAMi) and `keda`.

Encode the install order with `needs:`:

1. kube-prometheus-stack (for its CRDs)
2. Envoy Gateway
3. AI gateway CRDs
4. AI gateway controller
5. Redis
6. control plane
7. vLLM
8. gateway routes
9. Open WebUI
10. dashboards

## Gateway

Versions: AI gateway v1.3.0 needs Envoy Gateway v1.10.0 or later and Kubernetes 1.32 or later.

- **Charts:**
  - `oci://docker.io/envoyproxy/gateway-helm` in `envoy-gateway-system`, installed with the AI gateway's `manifests/envoy-gateway-values.yaml` vendored from the matching agent-router tag
  - `oci://docker.io/envoyproxy/ai-gateway-crds-helm` and `oci://docker.io/envoyproxy/ai-gateway-helm` in `envoy-ai-gateway-system`
- **API**: `aigateway.envoyproxy.io/v1beta1` (`v1alpha1` is deprecated). Check fields on the cluster with `kubectl explain aigatewayroute.spec --recursive`. Minimal shape:

```yaml
apiVersion: aigateway.envoyproxy.io/v1beta1
kind: AIGatewayRoute
metadata: { name: inference, namespace: inference }
spec:
  parentRefs: [{ name: inference-gw, kind: Gateway, group: gateway.networking.k8s.io }]
  rules:                                   # one rule per model in deploy/models.yaml
    - matches: [{ headers: [{ type: Exact, name: x-ai-eg-model, value: "<model-id>" }] }]
      backendRefs: [{ name: control-plane }]
      timeouts: { request: 600s }          # the default is 60 s, which cuts off long generations
---
apiVersion: aigateway.envoyproxy.io/v1beta1
kind: AIServiceBackend                     # can't reference a Service directly; goes through an EG Backend
metadata: { name: control-plane, namespace: inference }
spec:
  schema: { name: OpenAI }
  backendRef: { name: control-plane, kind: Backend, group: gateway.envoyproxy.io }
---
apiVersion: gateway.envoyproxy.io/v1alpha1
kind: Backend
metadata: { name: control-plane, namespace: inference }
spec:
  endpoints: [{ fqdn: { hostname: control-plane.inference.svc.cluster.local, port: 8080 } }]
```

- **`GET /v1/models`** is answered by the gateway from the rules' header values, and that's how Open WebUI discovers models. Hide a rule with `excludeFromModelsEndpoint: true`.
- **API-key auth and the `x-tenant-id` header** come from an Envoy Gateway `SecurityPolicy` on the route. Check its fields with `kubectl explain securitypolicy.spec`.
- **Stable in-cluster address.** The generated proxy Service name contains a hash. Give in-cluster clients (Open WebUI, the Locust Job) a stable name, either with `EnvoyProxy` `envoyService.name` or a Service selecting `gateway.envoyproxy.io/owning-gateway-name=inference-gw`.
- **Token rate limiting** (`llmRequestCosts` with BackendTrafficPolicy global limits) needs its own Redis and only charges a stream when it ends. It's off by design, because control-plane admission owns quotas.

## vLLM prefill/decode (`deploy/charts/vllm-pd`, one release per model)

- **Image** (`images/vllm-mooncake/`): a pinned `vllm/vllm-openai:<version>` plus the Mooncake transfer engine matching the image's CUDA major version: `mooncake-transfer-engine` for CUDA 12, `mooncake-transfer-engine-cuda13` for CUDA 13. Check inside the image with `python -c "import torch; print(torch.version.cuda)"`.
- **Two Deployments per model**: `role: prefill` (`kv_role: kv_producer`) and `role: decode` (`kv_role: kv_consumer`). Each has a headless Service, because the control plane discovers pods through EndpointSlices. Both expose 8000 (HTTP); prefill also exposes 8998 (`VLLM_MOONCAKE_BOOTSTRAP_PORT`).
- **Mooncake transport** defaults to `mooncake_protocol: "rdma"`. Lambda on-demand instances have no RDMA between nodes, so set `"tcp"` in `kv_connector_extra_config` unless RDMA NICs are verified.
- **GPU resources** come from HAMi: `nvidia.com/gpu`, `nvidia.com/gpumem` (MiB) and `nvidia.com/gpucores` (%). HAMi rejects privileged containers, and tensor parallelism needs whole GPUs.
- **Rollout**: use `strategy: Recreate` (or `maxSurge: 0`). A rolling update otherwise waits forever for a free slice.
- **Probes and storage**:
  - Give the startupProbe a long budget; loading weights and capturing CUDA graphs takes minutes. Readiness is `/health`.
  - Mount an `emptyDir: {medium: Memory}` at `/dev/shm`.
  - Point `HF_HOME` at the node's Lambda filesystem (hostPath) so restarts don't download the weights again. `HF_TOKEN` comes from a Secret.
- **Autoscaling**: one KEDA `ScaledObject` per role, using the Prometheus trigger (`serverAddress: http://kps-prometheus.monitoring.svc:9090`).
  - Prefill scales on `cp_queue_depth` and the prompt-token rate. Decode scales on `vllm:num_requests_running` and `vllm:kv_cache_usage_perc`.
  - Set `minReplicaCount` to at least 1, because a cold start takes minutes. Set `cooldownPeriod` to at least 600.
  - `maxReplicaCount` can't exceed the free HAMi slices. Nodes are fixed and there's no cluster autoscaler on Lambda, so extra replicas just sit Pending.

## Redis (control plane)

Run the official `redis` image (pinned) as a StatefulSet `redis` with a PVC, `maxmemory` set, and `maxmemory-policy noeviction`. Don't use Bitnami charts or images; Bitnami stopped publishing free versioned images in 2025. Open WebUI and the gateway's rate limiter never share this instance.

## Open WebUI (`webui`)

Chart `open-webui/open-webui` (repo `https://helm.openwebui.com/`) with Ollama disabled. Environment:

- `OPENAI_API_BASE_URL=http://<stable gateway service>/v1`
- `OPENAI_API_KEY`: the `webui` tenant's gateway key (`WEBUI_API_KEY`), from a Secret
- `WEBUI_SECRET_KEY`, from a Secret
- `ENABLE_SIGNUP=false` once the admin account exists

Open WebUI sends background task requests (titles, tags, follow-ups) to the chat model, which show up as extra traffic. Turn them off or tag that tenant when measuring.

## Monitoring (`monitoring`)

- **kube-prometheus-stack** is release `kps` with `fullnameOverride: kps`, so Prometheus is `kps-prometheus:9090` and Grafana is `kps-grafana`. Its Prometheus only selects ServiceMonitors and PodMonitors labelled `release: kps`, and a missing label is the usual cause of "no data".
- **Scrape targets:**

| Target | Endpoint | Notes |
|---|---|---|
| vLLM | `:8000/metrics` | PodMonitor with `podTargetLabels: [role, model]` |
| control plane | `:8081/metrics` | |
| Envoy proxy pods | `/stats/prometheus` on the admin port, plus the AI gateway ext_proc container's metrics port | read the port from the pod spec |
| Redis | `redis_exporter` | |
| GPUs | dcgm-exporter | `runtimeClassName: nvidia`, `NVIDIA_VISIBLE_DEVICES=all`, and no HAMi resource request, or it takes a slot |

- **Dashboards** are JSON files in `deploy/monitoring/dashboards/`, loaded as ConfigMaps labelled `grafana_dashboard: "1"`. A dashboard edited in the UI is lost unless you export it back to the repo.

## General

- `/deploy` creates Secrets from `.env`; values files hold only Secret names.
- Images are `linux/amd64`, tagged with the git short SHA and pushed to `$IMAGE_REGISTRY`. `/deploy` creates the pull secret.
- Changes go through `helmfile diff`, then `apply`. After experimenting with `kubectl edit|scale|patch`, port the change into values so `helmfile diff` is empty again.
