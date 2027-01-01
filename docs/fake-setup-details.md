`CLAUDE.md` and `.claude/` now cover setting up the project and running the control plane and the whole serving stack with no GPUs. All of it passes validation: hook tests, contract-checker fixtures, the new metrics-parity tool's tests, structure checks, the spec-oracle self-test, and the PromQL and Redis Lua tests. One change to `CLAUDE.md` Part 1 still needs your approval (question below).

**What changed in** `CLAUDE.md`

- The repo tree adds `fakes/`, `dev/`, `k8s/overlays/dev-fake/`, `control_plane/tests/integration/` and `tools/loadgen.py`.
- A new **Part 4: Project Setup & Hardware-Free Development** defines five test tiers:
  - **Tier 0:** unit tests.
  - **Tier 1:** in-process integration on virtual time. It uses a streaming in-process transport because `httpx.ASGITransport` buffers whole responses.
  - **Tier 2:** docker compose.
  - **Tier 3:** a kind cluster with the dev-fake overlay.
  - **Tier 4:** real Lambda GPUs.
- Part 4 also has the fake-worker spec and guardrails. The main guardrail: fakes never calibrate cost-model constants and never count toward the 90–95% utilization gates.
- The execution order is now control plane, then fakes and the dev stack, then k8s, then terraform.

**How each component is faked**

| **Component**        | **Without hardware**                                                                                                                                                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| vLLM v0.34.0         | Fake worker. It accepts the real flags, OpenAI API with streaming, the V1 metric names, the KV-event stream, the MooncakeConnector prefill/decode contract, and named faults. A CPU build of vLLM and `llm-d-inference-sim` serve as references. |
| Mooncake store       | Fake HTTP service on port 50051, plus an in-memory backend for tests                                                                                                                                                                             |
| DCGM exporter        | Built into the fake worker on port 9400                                                                                                                                                                                                          |
| GPUs in Kubernetes   | kind with a patched extended resource, fake-gpu-operator, or KWOK                                                                                                                                                                                |
| Envoy AI Gateway     | A small gateway shim, or `aigw run`                                                                                                                                                                                                              |
| Redis                | `fakeredis` with Lua in tests; real Redis in compose                                                                                                                                                                                             |
| Prometheus / Grafana | Real in compose; alert unit tests with `promtool test rules`                                                                                                                                                                                     |
| Ray                  | Local Ray declaring logical GPUs; KubeRay on kind with CPU-only workers                                                                                                                                                                          |
| Terraform            | `terraform test` with `mock_provider`; cloud-init scripts run in a container in dry-run mode                                                                                                                                                     |

**What changed in** `.claude/`

- **New:**
  - The `fake-stack` skill, with four reference docs.
  - A stdlib-only tool, `surface_diff.py`, that compares a worker's `/metrics` against the catalog or a recorded real surface.
  - A `fake-stack-engineer` agent, a `fakes.md` rule, and three commands: `/setup-dev`, `/dev-stack` and `/scenario`.
- **Hooks:**
  - The Bash guard now asks before `compose down -v`/`--rmi`, `kind delete`, `docker system prune`, and `docker volume rm/prune`.
  - The edit hook and the contract checker both block fake images in base manifests. They are allowed only in the dev-fake overlay.
  - The stop gate runs `fakes/tests` after edits to fakes and skips the `stack` and `kind` test markers.
- **Contract checker:** a new `fakes` section checks that the fake worker declares every v0.34.0 metric and the required DCGM fields.
- **Existing skills, agents and commands:** updated to point at the fake stack, including testing, k8s, observability, gateway, Redis, Ray, Terraform and runbooks.
- **Mooncake transport:** `.claude/` now says an Ethernet-only cluster must set both the connector's `mooncake_protocol` and the store's `protocol` to `tcp`. Previously it named only the store setting.

**Fixed during validation:** `surface_diff.py` crashed on a truncated label value. It now exits with code 2 and a clear message.

**Not yet verified:**

- The labels on the Mooncake connector metrics (marked unverified in the catalog, so they only produce warnings).
- The Mooncake store's key format.
- Whether the Mooncake Python wheel imports on a machine without an NVIDIA driver.
- The status exporter in fake-gpu-operator.

**Still needs real GPUs:** calibrating the cost-model constants, the 90–95% utilization gates, real RDMA transfer latency, CUDA-graph warm-up timing, real DCGM values, and recording the connector metrics.

**Needs your approval:** `CLAUDE.md` Part 1 §2 says Ethernet-only clusters use `protocol: tcp`. That setting only configures the store. The vLLM connector also has `mooncake_protocol`, which defaults to `rdma` and must be set to `tcp` as well.



I've updated `CLAUDE.md` Part 1 §2. It now says that without RDMA, both the Mooncake store's `protocol` and the vLLM connector's `mooncake_protocol` must be set to `tcp`. The connector setting lives in `kv_connector_extra_config` and defaults to `rdma`.

The k8s, Terraform and KV-cache skills already used this wording. I also updated one comment in `metrics_catalog.json` that still mentioned only the store setting. After these edits, the catalog parses, the contract-checker tests and the `.claude` structure check still pass, and no build caches are left in `.claude`.

The rest of the earlier summary still applies. The open items are the unverified Mooncake details and the work that needs real GPUs.