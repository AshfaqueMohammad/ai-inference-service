---
name: fake-stack
description: Project setup and hardware-free development for the inference stack - dev environment bootstrap, the test tiers (unit, in-process integration, docker compose, kind, GPU), the fake vLLM v0.34.0 worker (OpenAI API + SSE, V1 metrics, KV events, Mooncake P/D contract, engine model, fault injection), fake Mooncake, fake DCGM, gateway shim and aigw, Redis/Prometheus/Grafana/Ray/KubeRay on CPU, fake GPUs on kind, scenarios, and parity checks against real vLLM images. Use when setting up the project, writing or changing anything under fakes/, dev/, k8s/overlays/dev-fake/ or tools/loadgen.py, running the stack without GPUs, or reproducing an alert locally.
---

# Fake stack and hardware-free development

CLAUDE.md Part 4 states the requirements; this skill says how to meet them. Fakes replace only what needs GPU hardware (vLLM workers, Mooncake's GPU-side pool, DCGM, GPU capacity). Everything else runs for real, even on a laptop.

## Setup (once per machine)
```bash
uv venv --python 3.11 && uv sync --extra dev --extra fakes     # or: python -m venv .venv && pip install -e ".[dev,fakes]"
python -m pytest                                              # Tier 0 + Tier 1 (default markers)
```
- Windows: activate with `.venv\Scripts\Activate.ps1`. Docker Desktop with the WSL 2 backend runs Tier 2 and kind. `aigw` runs on Linux/macOS only, so on Windows use its container image.
- Tool check per tier: `docker compose version` (2), `kind version`, `kubectl version --client`, `helm version` (3), `promtool --version` (alert tests), `terraform version` ≥ 1.7 (mocked `terraform test`). `/setup-dev` does all of this and reports what is missing.
- `pyproject.toml` additions (the `/scaffold` command writes them):
```toml
[project]
dependencies = [..., "pyzmq>=26", "msgspec>=0.18"]          # control-plane KV-event subscriber

[project.optional-dependencies]
fakes = ["uvicorn[standard]>=0.30", "pyzmq>=26", "msgspec>=0.18", "pyyaml>=6"]

[tool.pytest.ini_options]
testpaths = ["control_plane/tests", "fakes/tests"]
markers = [
  "integration: control plane + in-process fakes (Tier 1)",
  "stack: needs dev/docker-compose.yaml running (Tier 2)",
  "kind: needs the kind cluster with k8s/overlays/dev-fake (Tier 3)",
]
addopts = "-q --strict-markers -m 'not stack and not kind'"
```

## Test tiers
| Tier | Command | Needs |
|---|---|---|
| 0 unit + 1 in-process | `python -m pytest` | venv only |
| 2 compose | `/dev-stack up compose`, then `python -m pytest -m stack` or `/scenario <name>` | Docker |
| 3 kind | `/dev-stack up kind`, then `python -m pytest -m kind` | Docker, kind, kubectl, helm |
| 4 GPU | `/deploy`, `/load-test` | Lambda Cloud (asks) |

Tiers 0–3 prove logic, contracts, observability and failure handling. Never calibrate `R_base`, `η`, bandwidths or `S_token` from fakes, and never claim the 90–95% utilization gates from them. Latencies on fakes are whatever the profile says.

## Layout
```text
fakes/
  common/            SimClock (virtual time), seeds, profile loader, tokenizer modes (bytes | hf)
  vllm_worker/       __main__ (flag/env parsing), core.py (FakeWorker.handle), engine.py (scheduler, prefix cache, timing),
                     metrics.py (v0.34.0 names), kv_events.py (ZMQ + in-memory bus), pd.py (bootstrap /query, pull, lease),
                     store_connector.py (pool lookups), faults.py, transport.py (InProcessTransport), profiles/*.yaml
  mooncake/          HTTP pool service + InMemoryMooncakeBackend
  dcgm/              DCGM-format exporter (embedded in the worker or standalone)
  gateway/           API-key -> x-tenant-id / x-tier shim, tenants.yaml
  scenarios/         *.yaml + runner (python -m fakes.scenarios <file> --target compose|kind)
  tests/             parity + behavior tests, fixtures/ (recordings from real images)
  Dockerfile         one image `llm-cp-fakes:<tag>`; the component is chosen by command
dev/
  docker-compose.yaml, prometheus/ (prometheus.yml, rules/ generated, tests/ promtool), grafana/ (provisioning),
  kind/cluster.yaml, extract_monitoring.py (writes rules + dashboard JSON from k8s/monitoring.yaml)
k8s/overlays/dev-fake/   kustomization.yaml + patches (fake images, fake GPU request, RDMA off, small resources)
tools/loadgen.py         seeded multi-turn chat/agent/RAG/batch generator (load-testing-and-tuning skill)
control_plane/tests/integration/   Tier 1 tests (marker `integration`)
```

## The fake vLLM worker in one screen
Full specification: [reference/fake-vllm-worker.md](reference/fake-vllm-worker.md).
- The same image arguments as `k8s/vllm-*.yaml`: it parses `--kv-transfer-config` (role comes from the MooncakeConnector `kv_role`, lease from `kv_lease_duration`, transport from `mooncake_protocol`), `--kv-events-config`, `--block-size`, `--served-model-name`/`--model`, `VLLM_MOONCAKE_BOOTSTRAP_PORT` and `MOONCAKE_CONFIG_PATH`. Unknown real flags are logged and ignored, so the dev overlay swaps only the image and command.
- Surface: OpenAI chat/completions with SSE, `/v1/models`, `/health`, `/metrics` using the v0.34.0 names, labels `model_name` and `engine`, KV events in the v0.34.0 ZMQ wire format, bootstrap `/query` on 8998, and the MooncakeConnector P/D contract. A wrong contract recomputes, hangs or fails exactly as in v0.34.0 (table in SI-066).
- Engine: chained block hashing with block size 576, a fixed block capacity with LRU shared by attention KV and recurrent state (a prefix hit needs both), FCFS scheduling with a token budget, chunked prefill, and recompute preemption. Prefill time comes from `R_base(1 − η·ρ)` and decode steps from `(weights + active KV) / B_HBM`. The physics mirror the placement Cost terms, so routing decisions can be checked qualitatively.
- Control: `/fake/state` (live blocks, queues, busy fractions, engine id) for test assertions, and `/fake/faults` for injection. Both exist only with `--enable-fault-api`, and the control plane never calls them.
- Tier 1: `FakeWorker.handle(...)` behind `InProcessTransport` streams chunks lazily, with the control plane and fakes sharing one `SimClock`. `httpx.ASGITransport` returns the whole body at once, which hides TTFT and mid-stream aborts.

Off-the-shelf alternative: `ghcr.io/llm-d/llm-d-inference-sim:v1.1.0` (Go; OpenAI API, a subset of vLLM metrics, ZMQ KV events, P/D latency simulation, failure injection). Use it only for raw control-plane throughput checks, and only after `surface_diff.py --catalog` passes against it. It does not implement this project's MooncakeConnector contract or every metric the alerts read.

## Other components
Details, configs and commands: [reference/fake-components.md](reference/fake-components.md).
| Component | Tier 0–1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Mooncake Store | `InMemoryMooncakeBackend` | `fakes.mooncake` on :50051 (HTTP) | same, as Service `mooncake-store:50051` |
| GPU / DCGM | snapshots in tests | DCGM series on each fake worker's :9400 | extended-resource patch or fake-gpu-operator; fake DCGM |
| Envoy AI Gateway | headers set by test | `fakes.gateway` shim or `aigw run` (routing only) | Envoy Gateway + AI Gateway + rate-limit Redis |
| Redis | fakeredis[lua] / `StateStore` | `redis` container, `noeviction` | `k8s/redis.yaml` |
| Ray / KubeRay | — | `ray start --head --num-cpus 4 --num-gpus 1` (logical GPU) | KubeRay, CPU RayJobs |
| Prometheus / Grafana | `promtool test rules` | real, provisioned from `k8s/monitoring.yaml` | kube-prometheus-stack |
| Terraform | `terraform test` + `mock_provider` | cloud-init in a container with shims | — |

Stack wiring (compose services, ports, `CP_*` env, kind steps, overlay patches): [reference/dev-stack.md](reference/dev-stack.md).

## Scenarios
[reference/scenarios.md](reference/scenarios.md) defines the scenario file schema and the catalog: steady, burst, prefill-bound, decode-bound, decode KV thrashing, ghost drift, slow RDMA link, silent recompute, worker restart, client disconnects, tenant flood, agent tool loops, and paid SLO breach. Each alert scenario doubles as a rehearsal of its runbook in incident-runbooks. Run them with `/scenario <name>`.

## Parity with real vLLM
```bash
# fake vs catalog (names, types, base labels the control plane and alerts depend on)
python .claude/skills/fake-stack/scripts/surface_diff.py http://localhost:8101/metrics --catalog
# fake vs a recording from a real image
python .claude/skills/fake-stack/scripts/surface_diff.py http://localhost:8101/metrics --reference fakes/tests/fixtures/vllm-cpu-v0.34.0.metrics.txt
# record from the CPU build of the pinned release (compose profile `parity`, host port 8300)
python .claude/skills/fake-stack/scripts/surface_diff.py http://localhost:8300/metrics --save fakes/tests/fixtures/vllm-cpu-v0.34.0.metrics.txt
# fake DCGM series of vllm-prefill-0 (container port 9400, host port 9401)
python .claude/skills/fake-stack/scripts/surface_diff.py http://localhost:9401/metrics --profile dcgm --catalog
```
- `vllm/vllm-openai-cpu:v0.34.0` (digest `sha256:1640fdc27ae499572f611ffd4dc55e0b07ce97608f33566d5834c98671b115d4`, amd64 + arm64) runs the same API server and V1 metrics code on CPU with a tiny model. It has no Mooncake connector path, so connector metric names are checked against the catalog (verified from v0.34.0 source) and against Tier 4 recordings.
- `check_contract.py --section fakes` statically checks that the fake declares every catalog vLLM metric and DCGM field, and that no fake or reference image appears in `k8s/` outside `k8s/overlays/dev-fake/`.
- When a recording and the fake disagree, change the fake (never the catalog or the control plane) unless the recording shows CLAUDE.md is wrong. In that case stop and ask (spec-fidelity rule).

## Rules for writing fakes
- Mirror verified v0.34.0 behavior; put anything fake-only under `/fake/*`, `FAKE_*` env or `--fake-*` flags. Never add metric names to `/metrics` that real vLLM lacks; fake diagnostics go to `/fake/state`.
- Fakes never import `control_plane` (and vice versa), so a shared misunderstanding cannot make both sides agree. Block hashing, tokenization and the P/D contract are implemented independently from the specs.
- Deterministic: one seed, injected clock, no wall-clock reads in the engine. Service mode maps virtual time to real time with `--time-scale` (1.0 by default; other values distort every latency SLO and alert).
- No GPU, CUDA, torch or vLLM imports. Keep the image small (`python:3.11-slim` base, pinned) and the resource requests tiny.
- Fake and reference images live only in `fakes/`, `dev/`, `k8s/overlays/dev-fake/` and tests. The post-edit hook and `check_contract.py --section fakes` flag them anywhere else in `k8s/`.
