# Local stacks: docker compose (Tier 2) and kind (Tier 3)

Both stacks run the real control plane, Redis, Prometheus and Grafana, with fake vLLM workers, Mooncake and DCGM. Run all commands from the repo root. Replace `<pinned>` with exact tags when writing the files.

## Tier 2: `dev/docker-compose.yaml`
| Service | Image | Host ports | Notes |
|---|---|---|---|
| `gateway` | `llm-cp-fakes:dev` (`python -m fakes.gateway`) | 1975 | API key → `x-tenant-id` / `x-tier`; or `aigw` container (routing only) |
| `control-plane` | `llm-cp:dev` (repo `Dockerfile`) | 8000 | real app, static upstreams |
| `vllm-prefill-0`, `vllm-prefill-1` | `llm-cp-fakes:dev` | 8101/8102 → 8000, 9401/9402 → 9400 | `kv_role: kv_producer`; bootstrap 8998, KV events 5557/5558 on the compose network |
| `vllm-decode-0`, `vllm-decode-1` | `llm-cp-fakes:dev` | 8201/8202 → 8000, 9411/9412 → 9400 | `MooncakeConnector` alone with `kv_role: kv_consumer` (SI-058) |
| `mooncake-store` | `llm-cp-fakes:dev` (`python -m fakes.mooncake`) | 50051 | HTTP fake; profile `real-mooncake` swaps in `kvcacheai/mooncake:0.3.14-cuda13` |
| `redis` | `redis:<pinned 7.x>` | 6379 | `--maxmemory-policy noeviction` |
| `prometheus` | `prom/prometheus:<pinned>` | 9090 | `dev/prometheus/prometheus.yml` + extracted rules |
| `grafana` | `grafana/grafana:<pinned>` | 3000 | provisioned data source + extracted dashboard |
| `loadgen` | `llm-cp:dev` (`python tools/loadgen.py`) | — | profile `load` |
| `vllm-cpu-reference` | `vllm/vllm-openai-cpu:v0.34.0` | 8300 → 8000 | profile `parity`; real v0.34.0 on CPU for recordings |

Fake worker definition (shared by the four workers through a YAML anchor; only the role, connectors, ports and seed differ):
```yaml
x-fake-worker: &fake-worker
  image: llm-cp-fakes:dev
  build: {context: .., dockerfile: fakes/Dockerfile}
  environment:
    FAKE_FAULT_API: "1"
    FAKE_TOKENIZER: bytes                    # must equal CP_TOKENIZER__MODE (SI-030)
    MOONCAKE_CONFIG_PATH: /etc/mooncake/store.json   # only prefill reads it: decode has no store connector (SI-058)
  volumes: ["./mooncake/store.json:/etc/mooncake/store.json:ro"]   # master_server_address mooncake-store:50051, protocol tcp
  healthcheck:
    test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"]
    interval: 5s
    retries: 30
services:
  vllm-prefill-0:
    <<: *fake-worker
    command: >-
      python -m fakes.vllm_worker --served-model-name qwen3.5-4b --block-size 576 --enable-prefix-caching
      --kv-transfer-config '{"kv_connector":"MultiConnector","kv_role":"kv_producer","kv_connector_extra_config":{"connectors":[{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"kv_lease_duration":30,"mooncake_protocol":"tcp"}},{"kv_connector":"MooncakeStoreConnector","kv_role":"kv_both"}]}}'
      --kv-events-config '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"tcp://*:5557","replay_endpoint":"tcp://*:5558","topic":"kv-events"}'
      --fake-profile fakes/vllm_worker/profiles/tiny-pressure.yaml --fake-seed 1 --fake-dcgm-port 9400
    ports: ["8101:8000", "9401:9400"]
```
Control-plane environment (the same settings the Kubernetes ConfigMap sets, with static discovery, SI-031):
```yaml
  control-plane:
    image: llm-cp:dev
    build: {context: .., dockerfile: Dockerfile}
    environment:
      CP_UPSTREAMS__DISCOVERY: static
      CP_UPSTREAMS__STATIC_WORKERS: >-
        [{"node_id":"prefill-0","role":"prefill","url":"http://vllm-prefill-0:8000","bootstrap_url":"http://vllm-prefill-0:8998",
          "kv_events":"tcp://vllm-prefill-0:5557","kv_replay":"tcp://vllm-prefill-0:5558","dcgm_url":"http://vllm-prefill-0:9400/metrics"},
         ... one entry per worker ...]
      CP_MOONCAKE__BACKEND: fake-http
      CP_MOONCAKE__URL: http://mooncake-store:50051
      CP_REDIS__URL: redis://redis:6379/0
      CP_TOKENIZER__MODE: bytes
    depends_on:
      redis: {condition: service_started}
      vllm-prefill-0: {condition: service_healthy}
      vllm-decode-0: {condition: service_healthy}
```
`depends_on` only orders startup. The control plane must still handle workers that are missing or restart later (warm.py keeps them COLD until they answer), which is exactly what the `worker-restart` scenario tests.

Commands:
```bash
docker build -f fakes/Dockerfile -t llm-cp-fakes:dev .
docker compose -f dev/docker-compose.yaml up -d --build            # core stack
docker compose -f dev/docker-compose.yaml ps
docker compose -f dev/docker-compose.yaml logs -f control-plane
docker compose -f dev/docker-compose.yaml --profile load run --rm loadgen --mix steady-mixed --duration 300
docker compose -f dev/docker-compose.yaml --profile parity up -d vllm-cpu-reference
docker compose -f dev/docker-compose.yaml down                     # keeps volumes; `down -v` asks first
```
Smoke test: `curl -s localhost:1975/v1/chat/completions -H "Authorization: Bearer dev-paid-1" -H "Content-Type: application/json" -d '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"hi"}],"stream":true}'`. In PowerShell use `curl.exe` (the bare `curl` alias is `Invoke-WebRequest`) and put the JSON body in a file (`-d "@body.json"`) to avoid quoting problems. Then check `localhost:9090/targets` (all up), `localhost:9090/alerts`, and the Grafana dashboard at `localhost:3000`.

## Tier 3: kind with `k8s/overlays/dev-fake`
`dev/kind/cluster.yaml`:
```yaml
kind: Cluster
apiVersion: kind.x-k8s.io/v1alpha4
name: llm-cp-dev                      # kube context: kind-llm-cp-dev
nodes:
  - role: control-plane
    image: kindest/node:<pinned>
  - role: worker
    image: kindest/node:<pinned>
    labels: {role: prefill}
  - role: worker
    image: kindest/node:<pinned>
    labels: {role: decode}
  - role: worker
    image: kindest/node:<pinned>
    labels: {role: kv-store}
```
Steps (`/dev-stack up kind` runs them and stops at each mutating command for approval):
1. `kind create cluster --config dev/kind/cluster.yaml`
2. GPU capacity on the prefill and decode nodes: option A (extended-resource patch) or B (fake-gpu-operator); see fake-components.
3. Operators, each pinned: kube-prometheus-stack (release name must match the ServiceMonitor `release` label), Envoy Gateway + Envoy AI Gateway, KubeRay (only for Ray tests).
4. `docker build` both images, then `kind load docker-image llm-cp-fakes:dev llm-cp:dev --name llm-cp-dev`.
5. `kubectl --context kind-llm-cp-dev apply -k k8s/overlays/dev-fake`
6. Verify: `kubectl --context kind-llm-cp-dev get pods -A`; control-plane `/readyz` returns 200 once one prefill and one decode are WARM; Prometheus targets up; alert rules loaded; run `/scenario steady-mixed --target kind`.
Tear down with `kind delete cluster --name llm-cp-dev` (asks).

### Overlay `k8s/overlays/dev-fake/kustomization.yaml`
```yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - ../../namespaces.yaml
  - ../../mooncake-store.yaml
  - ../../vllm-prefill.yaml
  - ../../vllm-decode.yaml
  - ../../control-plane.yaml
  - ../../monitoring.yaml
  - ../../redis.yaml                       # if present
  - ../../gateway.yaml                     # if present
  - fake-dcgm.yaml                         # Service dcgm-exporter in llm-serving selecting fake-dcgm: "true" pods on 9400
images:                                    # names must match the base exactly (with or without docker.io/)
  - {name: vllm/vllm, newName: llm-cp-fakes, newTag: dev}
  - {name: vllm/vllm-openai, newName: llm-cp-fakes, newTag: dev}
  - {name: kvcacheai/mooncake, newName: llm-cp-fakes, newTag: dev}
replicas:                                  # base runs 1 + 1 (SI-038); two per role keep routing and failover testable
  - {name: vllm-prefill, count: 2}
  - {name: vllm-decode, count: 2}
patches:
  - path: patches/vllm-fake-worker.yaml    # strategic merge, once per Deployment (target by name)
    target: {kind: Deployment, name: vllm-prefill}
  - path: patches/vllm-fake-worker.yaml
    target: {kind: Deployment, name: vllm-decode}
  - path: patches/mooncake-fake-master.yaml
    target: {kind: Deployment, name: mooncake-store}
  - path: patches/delete-gpu-only.yaml     # $patch: delete for the DCGM DaemonSet and the Mooncake segment DaemonSet
  - path: patches/servicemonitor-dcgm.yaml # namespaceSelector → llm-serving
  - path: patches/control-plane-env.yaml   # CP_MOONCAKE__BACKEND=fake-http, CP_TOKENIZER__MODE, discovery stays kubernetes
```
What `patches/vllm-fake-worker.yaml` changes (and nothing else):
- `command: ["python", "-m", "fakes.vllm_worker"]` with the base `args` unchanged. The fake parses the real flags, so `--kv-transfer-config`, `--kv-events-config` and `--block-size` are tested as written. Add `--fake-profile`, `--fake-dcgm-port 9400` and `--enable-fault-api` through env (`FAKE_*`) so the args list stays identical.
- `hostNetwork: false`; drop `IPC_LOCK`, `/dev/shm` size limits and `rdma/rdma_shared_device_a`; resources `nvidia.com/gpu: 1`, `cpu: 500m`, `memory: 512Mi`; `/models` becomes an `emptyDir`; `imagePullPolicy: IfNotPresent` (images come from `kind load`).
- Pod label `fake-dcgm: "true"`, container port 9400, and downward-API env `NODE_NAME` / `POD_NAME` / `POD_NAMESPACE`, so fake DCGM series carry `Hostname`, `pod` and `namespace` like the real exporter with Kubernetes mapping.
- Store JSON ConfigMap and connector config: both `protocol: tcp` (store JSON) and `mooncake_protocol: tcp` (in `kv_connector_extra_config`); these are the same two settings an Ethernet-only production cluster needs.

Validate the overlay without a cluster: `kubectl kustomize k8s/overlays/dev-fake | kubeconform -strict -summary -ignore-missing-schemas`, and check the rendered output to confirm no `vllm/vllm` image remains (a digest-pinned base image must still be rewritten). `check_contract.py --section fakes` enforces the reverse: fake images never appear outside this overlay.
