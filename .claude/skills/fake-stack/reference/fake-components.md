# Fakes and mocks for the rest of the stack

One section per component: what is real, what is faked, and the pinned tool or image. Versions marked `<pinned>` must be pinned to an exact tag (and preferably a digest) in `dev/` when the file is written. Check the current release with the listed command, never `latest`.

## Mooncake Store
The control plane reaches the pool only through its `MooncakeBackend` adapter (SI-032). It has three implementations, selected by `CP_MOONCAKE__BACKEND`:
| Backend | Used in | Talks to |
|---|---|---|
| `store` | Tier 4 (and Tier 2 with the optional real master) | `mooncake.store.MooncakeDistributedStore` (`mooncake-transfer-engine` wheel) |
| `fake-http` | Tier 2 and 3 | `fakes.mooncake` service |
| `memory` | Tier 0 and 1 | `InMemoryMooncakeBackend` in the test process |

Adapter surface, the only operations the control plane uses: `batch_exists(keys)`, `pin(keys, ttl_sec)`, `unpin(keys)`, `remove(keys)`, `stats()`. Keep it this small so the fake cannot drift into features the real store lacks (kv-cache-lifecycle: pinning backend SI-028).

`fakes.mooncake` (dev only, HTTP on `:50051` so the Service name and port match `k8s/mooncake-store.yaml`; the real master speaks RPC there):
- `POST /v1/batch_exists {"keys": [...]}` → `{"exists": [true, false, ...]}`
- `POST /v1/batch_put {"entries": [{"key": "...", "size": <bytes>}]}` (fake workers' store connector; stores sizes, not data)
- `POST /v1/pin {"keys": [...], "ttl_sec": 60}`, `POST /v1/unpin`, `POST /v1/remove`; `remove` answers `removed`, `absent` or `leased` per key
- As in the real store, a pin is only a read lease: it ends after 10 s (`FAKE_MOONCAKE_LEASE_TTL_SEC`), whatever `ttl_sec` says, unless it is repeated. `unpin` does not end it early, a leased key cannot be removed, and `batch_exists` grants no lease (SI-028).
- `GET /v1/stats` → `{"keys", "bytes", "pinned_keys", "capacity_bytes"}`
- `GET /metrics`: `fake_mooncake_keys`, `fake_mooncake_bytes`, `fake_mooncake_pinned_keys`, `fake_mooncake_evictions_total{reason="capacity_lru|ttl_expired|removed"}`. The `fake_` prefix keeps these out of any dashboard or alert.
- Capacity (`FAKE_MOONCAKE_CAPACITY_BYTES`) with LRU over keys without a lease. Faults: `latency`, `http_error`, `drop_all` (pool restart).
- `InMemoryMooncakeBackend` has the same semantics, driven by the injected clock.

Optional real master in Tier 2 (to test the `store` adapter without GPUs): `kvcacheai/mooncake:0.3.14-cuda13` running `mooncake_master --port 50051`, with clients using `protocol: tcp` and `metadata_server: P2PHANDSHAKE`. It is unverified whether the `mooncake-transfer-engine` wheel imports on a host without an NVIDIA driver, so try it in the container first, and if the import fails, keep the `store` adapter covered only at Tier 4.

## NVIDIA GPU and DCGM
**Telemetry.** Each fake vLLM worker embeds a DCGM-format exporter (`--fake-dcgm-port 9400`); `python -m fakes.dcgm --source http://<worker>:8000` runs it standalone. It emits every field in `metrics_catalog.json` `dcgm_required_fields` and `dcgm_recommended_fields`, as gauges with DCGM exporter labels (`gpu`, `UUID`, `device`, `modelName`, `Hostname`, plus `pod`, `namespace`, `container` as the exporter adds with Kubernetes mapping), one series per simulated GPU (`gpus_per_worker`, default 1):
- `DCGM_FI_PROF_SM_ACTIVE` = prefill busy fraction of the last 1 s window; `DCGM_FI_PROF_DRAM_ACTIVE` = decode busy fraction (weights + KV reads); both in [0, 1].
- `DCGM_FI_PROF_NVLINK_TX_BYTES` / `DCGM_FI_PROF_NVLINK_RX_BYTES` = 0 with one GPU per worker (no NVLink peer); `DCGM_FI_PROF_PCIE_TX_BYTES` / `DCGM_FI_PROF_PCIE_RX_BYTES` from KV pulls and pool loads.
- Anything else a dashboard needs (for example framebuffer usage) is added to the catalog first, then to the fake.
The values come from the same engine accounting as the vLLM metrics, so a placement or admission decision driven by DCGM saturation is consistent with the queue and KV picture. `surface_diff.py --profile dcgm --catalog` checks the names.

**GPU capacity on kind.** The dev-fake overlay requests `nvidia.com/gpu: 1` per fake worker so scheduling, node roles and quotas are exercised. Three ways to satisfy it:
- A. **Extended resource patch** (simplest, nothing to install). Per labeled worker node:
  ```bash
  kubectl --context kind-llm-cp-dev patch node llm-cp-dev-worker --subresource=status --type=json \
    -p '[{"op":"add","path":"/status/capacity/nvidia.com~1gpu","value":"4"}]'
  ```
  The value is 4 because a kind cluster has one node per role, and all of a pool's single-GPU replicas land on it. Repeat for `rdma~1rdma_shared_device_a` only when testing the RDMA manifest toggle. The kubelet does not reset extended resources it doesn't manage, but the patch is lost when the cluster is recreated, so `/dev-stack up kind` reapplies it.
- B. **Run:ai fake-gpu-operator** (device plugin, simulated `nvidia-smi` inside pods, GPU sharing and utilization annotations). Chart `oci://ghcr.io/run-ai/fake-gpu-operator/fake-gpu-operator --version <pinned>` in namespace `gpu-operator` (label it `pod-security.kubernetes.io/enforce=privileged`), nodes labeled `run.ai/simulated-gpu-node-pool=default`, values `topology.nodePools.default.{gpuProduct: NVIDIA-A100-SXM4-40GB, gpuCount: 4, gpuMemory: 40960}`. Its status exporter publishes fake DCGM-style metrics; set `statusExporter.enabled=false` unless you have checked that its series names and labels don't collide with `fakes/dcgm`. Never install it next to the real NVIDIA GPU Operator.
- C. **KWOK** (hundreds of fake nodes, no pods actually run) for scheduler-scale tests only; not for the serving path.

**nvidia-smi / ibv_devices shims** for cloud-init tests: see Terraform below.

## Envoy AI Gateway
What must be tested: tenant identity (API key → trusted `x-tenant-id` / `x-tier`, client-supplied copies stripped), routing to the control-plane Service, SSE passthrough without buffering, no retries on 429/503, and the coarse usage-based token budget (envoy-ai-gateway skill).
- **Tier 0–1:** tests set the trusted headers directly, as the gateway would.
- **Tier 2 shim** (`fakes.gateway`, port 1975): `tenants.yaml` maps `Authorization: Bearer <key>` → `{tenant_id, tier}`; removes any incoming `x-tenant-id`, `x-tier` and `x-traffic-class` before setting its own; streams responses chunk by chunk; never retries; optional `post_charge_budget` that decrements a per-tenant token counter from the final `usage` (after the response, like the real `llmRequestCosts`) and returns 429 when it is exhausted. It exists because the rate-limit and quota features need Kubernetes.
- **Tier 2 alternative, routing only:** `aigw run dev/aigw/config.yaml` (Linux/macOS binary, or the `envoyproxy/ai-gateway-cli:<pinned>` container on Windows) listens on `1975`, with admin on `1064`. It validates route, header-mutation and backend config, but not rate limiting.
- **Tier 3, the real thing:** Envoy Gateway + Envoy AI Gateway Helm charts at `<pinned>` versions, with the real `AIGatewayRoute`, `BackendTrafficPolicy` and rate-limit Redis from `k8s/gateway.yaml`. `docker.io/envoyproxy/ai-gateway-testupstream:<pinned>` (port 8080, `/health`, env `TESTUPSTREAM_ID`) can stand in for the control plane when testing gateway config in isolation. Test list: header strip/stamp, 401 on an unknown key, 429 after budget exhaustion (checking the charge happens after the response), no retry of 503, SSE first byte not delayed, long streams not cut by timeouts.

## Redis
- Tier 0: `fakeredis[lua]` (runs the real Lua scripts), or the in-memory `StateStore` for pure logic tests (redis-control-plane-state skill).
- Tier 2: `redis:<pinned 7.x>` with `--maxmemory-policy noeviction --appendonly no`, separate from the gateway's rate-limit Redis, as in production.
- Tier 3: `k8s/redis.yaml` unchanged. Failure tests: `docker compose pause redis` (Tier 2) to exercise timeouts and the fail-open/fail-closed policy per operation.

## Ray and KubeRay
Ray has no GPU-only code path in this project (ray-kuberay skill): RayJobs for RAG ingestion, batch and load generation.
- Tier 2: `ray start --head --num-cpus 4 --num-gpus 1` declares a logical GPU, so `num_gpus=1` actors schedule without hardware. Jobs that would load a model call the fake worker's API instead.
- Tier 3: KubeRay operator `<pinned>` with RayCluster/RayJob manifests whose worker groups request CPU only (the dev-fake overlay removes `nvidia.com/gpu` from Ray worker groups, or uses the extended-resource patch).

## Prometheus and Grafana
- **Alert unit tests (no cluster):** `dev/extract_monitoring.py` writes the `PrometheusRule` groups from `k8s/monitoring.yaml` to `dev/prometheus/rules/cp-alerts.yaml` and the dashboard JSON to `dev/grafana/dashboards/`, so the rules and dashboard are never copied by hand. `promtool test rules dev/prometheus/tests/*.yaml` tests each alert with synthetic series, one firing and one non-firing case per OR-branch:
  ```yaml
  # dev/prometheus/tests/vllm-decode-kv-thrashing.yaml
  rule_files: [../rules/cp-alerts.yaml]
  evaluation_interval: 15s
  tests:
    - interval: 15s
      input_series:
        - series: 'vllm:num_preemptions_total{instance="decode-0"}'
          values: '0+9x40'          # 9 per 15 s = 0.6/s > 0.5/s
      alert_rule_test:
        - eval_time: 5m
          alertname: VLLMDecodeKVThrashing
          exp_alerts:
            - exp_labels: {severity: critical, instance: decode-0}
    - interval: 15s
      input_series:
        - series: 'vllm:num_preemptions_total{instance="decode-0"}'
          values: '0+6x40'          # 0.4/s: must not fire
      alert_rule_test:
        - eval_time: 5m
          alertname: VLLMDecodeKVThrashing
          exp_alerts: []
  ```
  Check `exp_labels` against the real rule: an alert whose expression aggregates with `sum by (instance)` keeps `instance`; one that uses `avg(...)` or a bare `sum(...)` does not. The `for: 2m` means `eval_time` must be at least 2 minutes after the condition starts.
- **Tier 2:** `prom/prometheus:<pinned>` with `dev/prometheus/prometheus.yml` mirroring the ServiceMonitor targets (`control-plane:8000`, each fake worker's `:8000/metrics`, each fake worker's DCGM `:9400`, `mooncake-store:50051` for `fake_mooncake_*`) at the same intervals (1 s for DCGM), with the extracted rules loaded. `grafana/grafana:<pinned>` provisions the extracted dashboard and a Prometheus data source. Label names must match what the ServiceMonitors produce (`instance`, `job`, plus `pod`, `namespace`, `service` added through `relabel_configs`), or dashboard queries that group by pod break only in compose.
- **Tier 3:** kube-prometheus-stack `<pinned>` (operator, Prometheus, Grafana) consuming the real ServiceMonitors, PrometheusRule and dashboard ConfigMap from `k8s/monitoring.yaml`. `scripts/check_contract.py` and `promtool check rules` run against the same files.

## Terraform and host bootstrap
- `terraform/tests/*.tftest.hcl` with `mock_provider "lambdalabs" {}` and `override_resource` / `override_data` for `lambdalabs_instance` (ip, id) and `data.lambdalabs_firewall` (rules). Assert instance counts per role, labels passed to bootstrap, the firewall `check` failing when `6443` or `443` is missing (`expect_failures = [check.firewall_ports]`), and `rdma_enabled` plumbing. `command = plan` needs no credentials; `terraform test` runs it offline. Requires Terraform ≥ 1.7.
- Cloud-init scripts: run each script twice in a throwaway `ubuntu:22.04` container with shims on `PATH` (`dev/shims/nvidia-smi` printing a chosen `CUDA Version: 13.0` or `12.8`, `dev/shims/ibv_devices` printing a device list or nothing) and `BOOTSTRAP_DRY_RUN=1` (log, don't call `systemctl`, `mount` or the RKE2 installer). Assert: CUDA < 13.0 fails fast, both RDMA branches pick the right toggle, `rdma_enabled=true` with no devices fails, and the second run changes nothing (idempotence).
- Real `terraform apply` is Tier 4 only and always asks (settings.json).
