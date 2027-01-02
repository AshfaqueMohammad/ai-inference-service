# CLAUDE.md — Disaggregated LLM Inference Control Plane & Lambda Cloud Infrastructure

## Project Goal

Build a production-grade, cache-aware control plane in Python alongside Infrastructure-as-Code (Terraform + Kubernetes) to deploy a disaggregated Prefill/Decode LLM inference cluster on **Lambda Cloud** GPU instances. The control plane must sustain **90%–95% GPU utilization** while serving **interactive chat**, **AI agents**, and **RAG-enabled AI agents** across **Paid** and **Free** customer tiers, with full token-level observability, deadline abort gates, multi-layer KV-cache protection, and strict interactive latency isolation (`p99_spread`).

**Serving target:** `Qwen/Qwen3.5-4B` (the instruct release) in BF16, one replica per **NVIDIA A100 40GB** GPU (TP=1, PP=1). Capacity grows by adding replicas, never by splitting a replica across GPUs. Engine flags are in Part 2 §3.

---

## Repository Structure

Generate and maintain the following directory layout:

```text
├── terraform/                  # Lambda Cloud provisioning & K8s bootstrap
│   ├── main.tf
│   ├── variables.tf
│   ├── outputs.tf
│   └── cloud-init/             # Idempotent RKE2/K3s bootstrap + NVIDIA/RDMA setup scripts (run via remote-exec)
├── k8s/                        # Kubernetes manifests & Helm values
│   ├── namespaces.yaml
│   ├── dcgm-exporter.yaml      # Hardware telemetry DaemonSet
│   ├── mooncake-store.yaml     # Mooncake Store master (mooncake_master) + DRAM/NVMe pool segments
│   ├── vllm-prefill.yaml       # Prefill worker Deployment (kv_producer)
│   ├── vllm-decode.yaml        # Decode worker Deployment (kv_consumer)
│   ├── control-plane.yaml      # Python Control Plane Deployment & Service
│   ├── monitoring.yaml         # Prometheus ServiceMonitors, PrometheusRule alerts & Grafana dashboard
│   └── overlays/dev-fake/      # Kustomize overlay for kind: fake images, fake GPU capacity, RDMA off (Part 4)
├── control_plane/              # Python asyncio control plane service
│   ├── main.py                 # FastAPI OpenAI-compatible ingress & lifecycle loop
│   ├── config.py               # Weights, SLO thresholds, watermarks
│   ├── models.py               # Pydantic schemas for telemetry, nodes, requests, traffic_class
│   ├── state_store.py          # Shared tenant state: Redis, with an in-memory fallback
│   ├── telemetry/
│   │   ├── collector.py        # Async scrapers for vLLM, Mooncake, DCGM
│   │   ├── ewma.py             # Exponential moving average smoother
│   │   ├── metrics.py          # Canonical Prometheus counters/histograms (rejections, aborts, KV, p99_spread)
│   │   └── token_tracker.py    # Shared vs. unique token attribution & Prometheus exporter
│   ├── capabilities/
│   │   ├── guard.py            # Compute-weighted rate limiting, token validation, RequestDeadline & traffic_class stamp
│   │   ├── admit.py            # 6-class RAG + Agent shedding, degradation & tiered KV ceilings
│   │   ├── place.py            # Joint (Prefill, Decode) cache-aware, eviction-risk & fast-lane scorer
│   │   ├── queue.py            # Interactive Priority + SJF + Retention-Score queue + deadline gate
│   │   ├── hop.py              # Disaggregated P -> D KV transfer, deadline gates, KV pinning & burst yield
│   │   ├── warm.py             # Readiness & CUDA graph warm-up tracker
│   │   └── lifecycle.py        # Stay vs. Leave (worker scale & mid-decode KV preemption guard)
│   └── tests/
│       ├── test_placement.py   # Unit tests verifying placement math, eviction risk & fast-lane bias
│       ├── test_admit.py       # Unit tests for RAG WRED, chunk truncation, phase shedding & KV ceilings
│       ├── test_telemetry.py   # Unit tests for segment attribution, stage rejections, KV & p99_spread metrics
│       └── integration/        # Tier 1: full control plane against in-process fakes (Part 4)
├── fakes/                      # Hardware-free stand-ins, dev/test only (Part 4)
│   ├── vllm_worker/            # Fake vLLM v0.34.0 worker: OpenAI API + SSE, /metrics, KV events, Mooncake P/D contract, faults
│   ├── mooncake/               # Fake Mooncake Store pool (exists, put, pin with TTL, remove)
│   ├── dcgm/                   # Fake DCGM exporter: DCGM_FI_PROF_* derived from fake-worker load
│   ├── gateway/                # Gateway shim for compose: API key -> trusted tenant/tier headers
│   ├── scenarios/              # Fault + load scenarios with expected reactions and alerts
│   └── tests/                  # Parity and behavior tests for the fakes
├── dev/                        # Local environments: docker-compose.yaml (Tier 2), prometheus/, grafana/, kind/ (Tier 3)
├── tools/
│   └── loadgen.py              # Multi-turn chat/agent/RAG/batch load generator (seeded)
└── pyproject.toml
```

---

## Part 1: Terraform & Lambda Cloud Infrastructure (`terraform/`)

1. **Provider & Compute:**
   - Use the community `lambdalabs` Terraform provider (`elct9620/lambdalabs` `~> 0.8`) or REST API automation to provision Lambda Cloud GPU instances. Prefill and decode nodes are single-GPU A100 40GB instances (`gpu_1x_a100_sxm4` or `gpu_1x_a100`), one vLLM replica per node. The provider manages `lambdalabs_instance`, `lambdalabs_ssh_key` and `lambdalabs_filesystem`; it has **no `user_data`** argument and **cannot create firewall rules** (`lambdalabs_firewall` is a read-only data source).
   - If deploying on Lambda Managed Kubernetes (1-Click Clusters), configure Terraform's `kubernetes` and `helm` providers directly against the cluster `kubeconfig`. Lambda does not list A100 GPUs for 1-Click Clusters (checked December 2026), so the serving target uses the on-demand path below.
   - If using standalone on-demand instances, bootstrap an RKE2/K3s Kubernetes cluster with the scripts in `terraform/cloud-init/`. Because the provider has no `user_data`, Terraform copies and runs them over SSH (`terraform_data` with `file` + `remote-exec` provisioners), so every script must be idempotent. The scripts verify the host NVIDIA driver supports CUDA 13.0 (required by `vllm/vllm:v0.34.0`, Part 2 §3), configure host-level RDMA interfaces when RDMA hardware is present (see Storage & Networking) and label nodes:
     - `role=prefill`
     - `role=decode`
     - `role=kv-store`
   - **Firewall:** open TCP `6443` and `443` (plus `9345` for RKE2 node joins if nodes connect over public IPs) in the Lambda Cloud firewall settings or firewall API, then assert them in Terraform with a `check` block over `data.lambdalabs_firewall`.
2. **Storage & Networking:**
   - Mount local NVMe scratch disks (`/mnt/nvme/mooncake`) on `kv-store` nodes for Mooncake's tiered DRAM/NVMe KV cache.
   - Do **not** manage model weights in Terraform; mount Lambda persistent filesystems or stream weights from S3-compatible storage inside Kubernetes init containers.
   - **RDMA availability:** InfiniBand is available on 1-Click Clusters; standalone on-demand instances are typically Ethernet-only. The A100 40GB target is therefore Ethernet-only and **TCP is the default**; RDMA stays available behind the same toggle. Bootstrap detects RDMA devices (`ibv_devices`). With RDMA, the Mooncake store config uses `protocol: rdma` (the vLLM connector's `mooncake_protocol` in `kv_connector_extra_config` defaults to `rdma`) and pods request `rdma/rdma_shared_device_a`; without it, set both the store `protocol` and the connector `mooncake_protocol` to `tcp` and omit the RDMA resource from the manifests (a single deployment toggle, not separate manifests).

---

## Part 2: Kubernetes Workload & Observability Specifications (`k8s/`)

1. **Telemetry (**`dcgm-exporter.yaml`**):**
   - Deploy NVIDIA DCGM Exporter with profiling metrics enabled (`DCGM_FI_PROF_SM_ACTIVE`, `DCGM_FI_PROF_DRAM_ACTIVE`, and NVLink bandwidth counters `DCGM_FI_PROF_NVLINK_TX_BYTES` / `DCGM_FI_PROF_NVLINK_RX_BYTES`) scraped at 1-second intervals. On RDMA clusters, InfiniBand port counters come from node-exporter's `infiniband` collector.
2. **Mooncake KV Pool (**`mooncake-store.yaml`**):**
   - Deploy the Mooncake Store master (`mooncake_master`) listening on RPC port `50051` (Service `mooncake-store`), plus Mooncake store segments on `role=kv-store` nodes that contribute host DRAM and `/mnt/nvme/mooncake` to the pool and serve Transfer Engine traffic (RDMA, or TCP where RDMA is unavailable).
3. **Disaggregated vLLM Workers (**`vllm-prefill.yaml`**,** `vllm-decode.yaml`**):**
   - **vLLM version:** run every prefill and decode worker (and any Ray worker that hosts vLLM) from `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (two names for the same CUDA 13.0 image); never `latest` or a different tag. Flags, connector names and metric names in this document are those of v0.34.0. Pass `--block-size 576` explicitly on prefill and decode, and use the same value for the control plane's block hashing: v0.34.0 defaults to 64 but raises it to 576 for this model so that one block can hold a recurrent-state page. Changing the vLLM version requires editing this line first.
   - **Model and GPU:** every prefill and decode worker serves `Qwen/Qwen3.5-4B` as `qwen3.5-4b` on one A100 40GB (`nvidia.com/gpu: 1`) with `--dtype bfloat16` (the A100 has no FP8 tensor cores, so no FP8 weights or KV), `--tensor-parallel-size 1`, `--language-model-only`, `--max-model-len 131072`, `--max-num-seqs 128`, `--max-num-batched-tokens 2304` and `--default-chat-template-kwargs '{"enable_thinking": false}'`. Leave `--gpu-memory-utilization` unset. The control plane renders the same chat template with the same `enable_thinking` value. Changing the model, the GPU or one of these limits requires editing this line first and updating `ModelConfig` in `control_plane/config.py`.
   - Enable `--enable-prefix-caching` on all vLLM workers so `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total` are exported.
   - Configure vLLM with `MooncakeConnector` for direct P→D KV transfer (`kv_role="kv_producer"` on `role=prefill` nodes; `kv_role="kv_consumer"` on `role=decode` nodes; decode reaches the prefill worker through its bootstrap port, default `8998`). On prefill, compose it with `MooncakeStoreConnector` through `MultiConnector` so that all prefill workers share the Mooncake Store pool whose master is `mooncake-store:50051`. Decode workers run `MooncakeConnector` alone: for a hybrid model, v0.34.0 reuses the attention blocks that a decode worker already holds only if every configured connector supports it, and `MooncakeStoreConnector` does not. A prefill worker that fails the pool gate in Part 3 §2 sets `enable_lookup: false` in the `kv_connector_extra_config` of its `MooncakeStoreConnector` entry.
   - Request `nvidia.com/gpu` resources, plus `rdma/rdma_shared_device_a` on clusters with RDMA (see Part 1 §2), and `/dev/shm` volume mounts for NCCL/Mooncake IPC.
   - Expose vLLM `/metrics` endpoints (names as exported by vLLM v0.34.0, all prefixed `vllm:`; counters carry the `_total` suffix: `num_requests_waiting`, `request_prefill_kv_computed_tokens_bucket`, `kv_cache_usage_perc`, `num_requests_running`, `num_preemptions_total`, `prefix_cache_hits_total`, `prefix_cache_queries_total`, `prompt_tokens_total`, `generation_tokens_total`, `request_success_total` with `finished_reason="abort"`, `time_to_first_token_seconds_bucket`, `inter_token_latency_seconds_bucket`, `request_time_per_output_token_seconds_bucket`, `request_queue_time_seconds_bucket`).
4. **Prometheus & Grafana (**`monitoring.yaml`**):**
   - Scrape `control-plane:8000/metrics`, `vllm-prefill:8000/metrics`, `vllm-decode:8000/metrics`, and `dcgm-exporter:9400/metrics`.
   - Provision a Grafana ConfigMap dashboard tracking:
     - Shared vs. unique tokens, segment-level hit rates, turn-depth reuse heatmaps, and routing cache-miss drift.
     - Stage-Level Rejection Funnel & Breakdown (`guard`, `admit`, `place`, `queue`).
     - Zombie Work & Timeout Prevention (`llm_cp_timeout_work_prevented_total`, saved vs. wasted prefill tokens, and `finished_reason="abort"`).
     - KV-Cache Protection & Preemption Health (`llm_cp_kv_blocks_protected_total` by mechanism, `llm_cp_kv_protected_hbm_ratio`, `llm_cp_mooncake_pinned_hits_total`, and `vllm:num_preemptions_total`).
     - **KV Evictions & Ghost-State Prevention:** Tracks evictions by layer and reason (`llm_cp_kv_evictions_total`), ghost entries prevented (`llm_cp_ghost_entries_prevented_total`), stale index drift discovered during vLLM reconciliation (`llm_cp_ghost_index_drift_total`), orphaned KV bytes reclaimed (`llm_cp_orphaned_kv_reclaimed_bytes_total`), and leaked tenant KV quotas.
     - **Hop Routing & Zero-Copy Efficiency:** Tracks hop distribution (`llm_cp_hop_decisions_total` across `prefill_to_decode`, `prefill_queue_migration`, and `colocated_no_hop`), skipped-copy savings by reason (`llm_cp_kv_blocks_skipped_copy_total`), zero-copy bandwidth savings ratio, and P99 RDMA transfer latency per `(source_node, target_node)` pair (`llm_cp_kv_transfer_latency_ms`).
     - **Multi-Tenant Fairness & Noisy-Neighbor Isolation:** Tracks `topk(10)` tenant GPU compute tokens, `topk(10)` tenant KV-cache share ratios (`llm_cp_tenant_kv_share_ratio`), per-gate tenant isolation counters (`llm_cp_tenant_isolated_total`), and **Jain's Fairness Index** across active tenants.
     - **Interactive Latency Isolation (**`p99_spread`**):** Tracks $\text{P99}(\text{TTFT}_{\text{non-interactive}}) - \text{P99}(\text{TTFT}_{\text{interactive}})$, queue-wait `p99_spread`, side-by-side P99 TTFT/TPOT curves by `traffic_class`, and `llm_cp_interactive_fasttrack_total` by mechanism.
     - **GPU Concurrency Roofline & Bottleneck Attribution:** Tracks time-weighted binding concurrency limits per GPU role (`llm_cp_gpu_concurrency_limiter_state` across `kv_hbm_capacity`, `decode_hbm_bandwidth`, `prefill_sm_compute`, `interconnect_rdma_bw`, and `policy_slo_or_fairness`) alongside `llm_cp_gpu_active_concurrency` vs. `llm_cp_gpu_theoretical_max_concurrency`.
     - **Mandatory `PrometheusRule` Production Alerts (`for: 2m`):**
     1. **`PaidAgentSLOBreach` (`severity: critical`):** Fires when more than `1%` of Paid requests are rejected by a non-guard stage or failed by a worker (`((sum(rate(llm_cp_requests_rejected_total{tier="paid", stage!="guard"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m]))) / clamp_min((sum(rate(llm_cp_requests_outcome_total{tier="paid"}[2m])) or vector(0)) + sum(rate(llm_cp_worker_failures_total{tier="paid"}[2m])), 0.001) > 0.01`) OR interactive Paid P99 TTFT exceeds `500ms` (`histogram_quantile(0.99, sum by (le) (rate(llm_cp_ttft_ms_bucket{traffic_class="interactive", tier="paid"}[2m]))) > 500`).
     2. **`VLLMDecodeKVThrashing` (`severity: critical`):** Fires when Decode preemption rate exceeds `0.5/s` (`sum by (instance) (rate(vllm:num_preemptions_total[1m])) > 0.5`) OR protected `P0`/`P1` agent KV blocks exceed `88%` of Decode HBM (`avg(llm_cp_kv_protected_hbm_ratio{node_role="decode"}) > 0.88`).
     3. **`ControlPlaneGhostCacheDrift` (`severity: warning`):** Fires when combined ghost index drift and wasted prefill tokens exceed `5%` of total prompt tokens (`(sum(rate(llm_cp_ghost_index_drift_total[5m])) + sum(rate(llm_cp_wasted_prefill_tokens_total[5m]))) / clamp_min(sum(rate(vllm:prompt_tokens_total[5m])), 1) > 0.05`).
     4. **`DisaggregatedHopBottleneck` (`severity: warning`):** Fires when P99 RDMA KV transfer latency exceeds `150ms` (`histogram_quantile(0.99, sum by (le) (rate(llm_cp_kv_transfer_latency_ms_bucket[2m]))) > 150`) OR `>80%` of GPUs are pinned in `kv_hbm_capacity` / `interconnect_rdma_bw` bottlenecks while `sum(vllm:num_requests_waiting) + sum(llm_cp_queue_depth) > 20` (signals autoscaler scale-out).
     - **Disaggregated Capacity & Scaling Advisor:** Tracks Prefill vs. Decode phase pressure (`llm_cp_pool_pressure_index`), marginal E2E SLO latency gain per added replica (`llm_cp_pool_marginal_slo_gain_ms`), active scaling recommendation (`llm_cp_scaling_recommendation_state` across `scale_prefill`, `scale_decode`, `scale_both`, and `hold_or_scale_in`), and hidden unmet demand split by `admit` shedding reason.

---

## Part 3: Python Control Plane Architecture (`control_plane/`)

Implement an async Python 3.11+ service (`FastAPI` + `httpx` + `pydantic` + `numpy` + `prometheus-client`) implementing all seven control plane capabilities plus observability:

### 1. Telemetry Collector, EWMA Smoother & Observability (`telemetry/`)

1. **Cluster Telemetry & vLLM HBM Reverse-Sync Reconciliation (`collector.py` & `ewma.py`):**
Poll endpoints asynchronously every `250ms–1000ms` and smooth hardware signals using Exponentially Weighted Moving Average ($x_t = \alpha_{\text{ewma}} x_{\text{raw}} + (1 - \alpha_{\text{ewma}}) x_{t-1}$) to prevent route flapping:
   - **Mooncake:** Prefix block hash matches ($N_{\text{hit,HBM}}(P_i)$, $N_{\text{hit,HBM}}(D_j)$, $N_{\text{hit,pool}}$) and RDMA link goodput ($B_{\text{RDMA}}(P_i \to D_j)$).
   - **vLLM (v0.34.0 metrics):** Queued prefill tokens ($Q_{\text{tokens}}(P_i)$; v0.34.0 exports no queued-token gauge, so take it from the control plane's in-flight prefill ledger and cross-check it against `vllm:num_requests_waiting` × mean `vllm:request_prefill_kv_computed_tokens`), KV cache usage ($U_{\text{KV}}$, `vllm:kv_cache_usage_perc`), active decode batch ($\vert B_{\text{decode}}(D_j) \vert$, `vllm:num_requests_running`), `vllm:num_preemptions_total`, and ground-truth `vllm:prefix_cache_hits_total`.
   - **DCGM:** Compute saturation ($\rho_{\text{SM}}(P_i)$), HBM bandwidth saturation ($\rho_{\text{HBM}}(D_j)$), NIC congestion ($\rho_{\text{net}}(P_i, D_j)$).
   - **vLLM HBM Eviction Reverse-Sync:** Subscribe to vLLM's KV-cache block event stream (or diff live block hashes on each poll cycle) to detect blocks silently evicted by vLLM's local HBM LRU (`ghost_hashes = cp_tracked_hashes - vllm_live_hashes`). Immediately purge those hashes from the control plane's `GlobalBlockIndex` so `place.py` never routes to a ghost cache entry, incrementing `llm_cp_ghost_index_drift_total` and `llm_cp_kv_evictions_total{layer="vllm_hbm_lru"}`.
   - **GPU Concurrency Bottleneck Classifier (`classify_gpu_concurrency_limiter`):** On every poll cycle, evaluate each GPU node's `NodeConcurrencySnapshot` (`running_seqs`, `waiting_seqs`, `kv_cache_usage`, `sm_active`, `dram_active`, `nic_congestion`, `avg_tokens_per_seq`, `total_kv_token_capacity`, and `policy_throttled_recently`) to compute `theoretical_max_concurrency = int(total_kv_token_capacity / max(256.0, avg_tokens_per_seq))` and emit the active one-hot `ConcurrencyBottleneck` state:
     - `kv_hbm_capacity`: `kv_cache_usage >= 0.91`
     - `decode_hbm_bandwidth`: `role == "decode"` and `dram_active >= 0.88`
     - `prefill_sm_compute`: `role == "prefill"` and `sm_active >= 0.90`
     - `interconnect_rdma_bw`: `nic_congestion >= 0.85`
     - `policy_slo_or_fairness`: `policy_throttled_recently` and `waiting_seqs == 0`
     - `unconstrained`: none of the above ceilings are active.
2. **Shared vs. Unique Token Attribution (**`token_tracker.py`**):**
Track token reuse across multi-turn agents and RAG pipelines at block-hash granularity:
   - **Segment Classification:** Parse OpenAI chat message roles and explicit request metadata (`rag_chunk_offsets`, `tool_schema_offset`) to map every KV block (`--block-size` tokens, 576 for the serving target) to: `system`, `tools`, `rag`, `history`, or `new_turn`.
   - **Cache-Status Attribution:** Classify tokens into `shared_hbm` ($N_{\text{hit,HBM}}$), `shared_pool` ($N_{\text{hit,pool}}$), or `unique` ($N_{\text{compute}}$).
   - **Required Prometheus Metrics:**
     - `llm_cp_prompt_tokens_total` (`Counter`: `agent_id`, `tier`, `status`, `segment`)
     - `llm_cp_prefix_reuse_ratio` (`Histogram`: `agent_id`, `turn_type` [`turn_1` | `multi_turn`], buckets: `[0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]`)
     - `llm_cp_cache_drift_tokens_total` (`Counter` tracking delta between predicted `shared_hbm` tokens and `vllm:prefix_cache_hits_total`).

3. **Canonical Rejection, Timeout, KV-Protection, `p99_spread`, Tenant Fairness, Hop & Eviction/Ghost Metrics (`metrics.py` + FastAPI Middleware):**

- **Stage-Level Rejections:**
  - `llm_cp_requests_rejected_total` (`Counter`: `stage` [`guard` | `admit` | `place` | `queue`], `reason`, `tier`, `priority_class`, `workload_type`)
  - `llm_cp_requests_outcome_total` (`Counter`: `outcome` [`completed` | `rejected` | `degraded`], `stage`, `tier`)
  - `llm_cp_worker_failures_total` (`Counter`: `node_role` [`prefill` | `decode`], `tier`) — accepted requests that failed on a vLLM worker. They have no outcome. An HTTP 400 from the worker does not count, because the client's request was invalid. Every label set is exported, also at `0`.
  - Required `reason` labels:
      - `guard`: `max_context_exceeded`, `tenant_compute_bucket_exhausted`, `invalid_payload`
      - `admit`: `shed_pressure`, `shed_turn1_gate`, `shed_slo_slack`, `kv_ceiling_exceeded`, `tenant_kv_share_exceeded`
      - `place`: `no_warm_workers`, `oom_watermark_exceeded`
      - `queue`: `queue_full_low_retention`, `evicted_by_higher_retention`, `queue_ttft_deadline_expired`
  - Attach headers (X-CP-Reject-Stage, X-CP-Reject-Reason, X-CP-Priority-Class, jittered Retry-After) and emit structured JSON audit logs on every rejection.
- **Timeout & Zombie-Work Prevention:**
  - `llm_cp_timeout_work_prevented_total` (`Counter`: `gate` [`admit` | `queue_exit` | `pre_decode_hop` | `mid_decode_stream`], `reason` [`client_disconnected` | `insufficient_e2e_slack` | `insufficient_decode_slack` | `deadline_expired`], `tier`)
  - `llm_cp_saved_prefill_tokens_total` (`Counter`: `gate`, `tier`)
  - `llm_cp_wasted_prefill_tokens_total` (`Counter`: `tier`)
- **KV-Cache Protection Metrics:**
  - `llm_cp_kv_blocks_protected_total` (`Counter`: `mechanism` [`tiered_ceiling_block` | `mooncake_inter_turn_pin` | `eviction_avoided_routing` | `preemption_guard_drain`], `tier`)
  - `llm_cp_kv_protected_hbm_ratio` (`Gauge`: `node_role` [`prefill` | `decode`]) — fraction of HBM KV blocks currently held by `P0`/`P1` protected agent sessions.
  - `llm_cp_mooncake_pinned_hits_total` (`Counter`: `tier`) — pinned inter-turn agent KV blocks restored on Turn $k+1$.
- **Interactive Prioritization &** `p99_spread` **Metrics:**
  - `llm_cp_ttft_ms` (`Histogram`: `traffic_class` [`interactive` | `rag_heavy` | `batch`], `tier`, `priority_class`, buckets: `[15, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000, 5000, 10000]`)
  - `llm_cp_tpot_ms` (`Histogram`: `traffic_class`, `tier`, buckets: `[5, 10, 15, 20, 30, 50, 75, 100, 150, 250, 500]`)
  - `llm_cp_queue_wait_ms` (`Histogram`: `traffic_class`, `tier`, buckets: `[1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000]`)
  - `llm_cp_queue_depth` (`Gauge`: `traffic_class`) — requests waiting in the control plane's queue; every class is exported, also at `0`.
  - `llm_cp_interactive_fasttrack_total` (`Counter`: `mechanism` [`queue_head_of_line_bypass` | `placement_fast_lane_reserve` | `decode_burst_yield`])
- **Multi-Tenant Fairness & Jain's Index Metrics:**
     - `llm_cp_tenant_isolated_total` (`Counter` with labels: `gate` [`guard_compute_bucket` | `admit_kv_share_cap` | `queue_drr_yield`], `tier`)
     - `llm_cp_tenant_kv_share_ratio` (`Gauge` with labels: `tenant_id`, `tier`) — fraction of total cluster KV-cache HBM occupied by a tenant.
     - `llm_cp_tenant_compute_tokens_total` (`Counter` with labels: `tenant_id`, `tier`, `phase` [`prefill` | `decode`]) — effective GPU compute tokens consumed per tenant (used in Grafana to compute Jain's Fairness Index: $J = \frac{(\sum x_i)^2}{n \sum x_i^2}$).
- **Disaggregated Hop & Zero-Copy Metrics (`metrics.py`):**
     - `llm_cp_hop_decisions_total` (`Counter` with labels: `hop_type` [`prefill_to_decode` | `prefill_queue_migration` | `colocated_no_hop`], `tier`)
     - `llm_cp_kv_blocks_transferred_total` (`Counter` with labels: `source_role`, `target_role`, `tier`) — delta KV blocks actually copied over RDMA/NVLink during a hop.
     - `llm_cp_kv_blocks_skipped_copy_total` (`Counter` with labels: `reason` [`already_resident_on_decode` | `local_mooncake_zero_copy` | `colocated_local_execution` | `aborted_pre_hop`], `tier`) — KV blocks NOT copied during a hop.
     - `llm_cp_kv_transfer_latency_ms` (`Histogram` with labels: `source_node`, `target_node`, buckets: `[1, 2, 5, 10, 20, 40, 75, 150, 300, 600]`) — RDMA/NVLink transfer latency for copied delta blocks.
- **KV Eviction & Ghost-Prevention Metrics (`metrics.py`):**
     - `llm_cp_kv_evictions_total` (`Counter` with labels: `layer` [`vllm_hbm_lru` | `mooncake_pool` | `preemption_abort`], `reason` [`capacity_lru` | `session_completed` | `hop_aborted` | `ttl_expired` | `hbm_pressure_eviction`], `tier`)
     - `llm_cp_ghost_entries_prevented_total` (`Counter` with labels: `ghost_type` [`stale_cache_route` | `orphaned_kv_block` | `leaked_tenant_quota` | `abandoned_session_pin`], `reason`)
     - `llm_cp_ghost_index_drift_total` (`Counter` with labels: `node_id`, `ghost_type`) — ghost cache entries discovered during reconciliation with vLLM/Mooncake.
     - `llm_cp_orphaned_kv_reclaimed_bytes_total` (`Counter` with label: `tier`) — bytes of Mooncake DRAM/NVMe freed by sweeping aborted hops and abandoned agent sessions.
- **GPU Concurrency Roofline & Limiter Metrics (`metrics.py`):**
     - `llm_cp_gpu_concurrency_limiter_state` (`Gauge` with labels: `node_id`, `role` [`prefill` | `decode`], `bottleneck` [`unconstrained` | `kv_hbm_capacity` | `decode_hbm_bandwidth` | `prefill_sm_compute` | `interconnect_rdma_bw` | `policy_slo_or_fairness`]) — one-hot indicator (`1.0` or `0.0`) of the active binding concurrency limiter on a GPU node.
     - `llm_cp_gpu_active_concurrency` (`Gauge` with labels: `node_id`, `role`) — current number of active sequences (`vllm:num_requests_running`) executing on the GPU node.
     - `llm_cp_gpu_theoretical_max_concurrency` (`Gauge` with labels: `node_id`, `role`) — maximum sequences that fit in HBM given current average RAG/Agent context length.
- **Disaggregated Pool Scaling Advisor Metrics (`metrics.py`):**
     - `llm_cp_pool_pressure_index` (`Gauge` with label: `pool` [`prefill` | `decode`]) — composite saturation index combining hardware utilization, queue backlog, and active shedding pressure.
     - `llm_cp_pool_marginal_slo_gain_ms` (`Gauge` with label: `pool` [`prefill` | `decode`]) — estimated E2E latency reduction (ms) from adding `+1` GPU replica to the specified pool.
     - `llm_cp_scaling_recommendation_state` (`Gauge` with label: `target` [`scale_prefill` | `scale_decode` | `scale_both` | `hold_or_scale_in`]) — one-hot autoscaler signal (`1.0` or `0.0`) indicating which disaggregated pool to scale (exposed for KEDA / Kubernetes HPA external metrics).

**2. Core Placement Math, Eviction-Risk & Fast-Lane Scoring (**`capabilities/place.py`**)**

For each incoming request ($N_{\text{total}}$ prompt tokens, $\hat{N}_{\text{out}}$ estimated output tokens, $S_{\text{token}}$ KV bytes/token, $S_{\text{state}}$ fixed recurrent-state bytes per saved copy, $c_{\text{state}}$ copies resident per request), evaluate every valid $(P_i, D_j)$ pair and pick $\arg\min_{P_i, D_j} \text{Cost}(P_i, D_j)$:

$$\text{Cost}(P_i, D_j) = T_{\text{TTFT}}(P_i, D_j) + \lambda_1 T_{\text{TPOT\_penalty}}(D_j) + \lambda_2 \Phi_{\text{OOM}}(P_i, D_j) + \lambda_3 \Psi_{\text{evict}}(P_i, D_j) + \Psi_{\text{fastlane}}(P_i, D_j, \text{traffic\_class})$$

The serving target is a hybrid model: 8 of its 32 layers keep per-token KV and 24 keep a recurrent state whose size does not depend on prompt length. $S_{\text{state}}$ and $c_{\text{state}}$ are `0` for attention-only models. Every KV-occupancy quantity in Part 3 ($\Delta U$, $\Delta B_{\text{new}}$, $\text{KV}_{\text{tenant}}$, $\text{KV}_{\text{incoming}}$) includes $c_{\text{state}} \cdot S_{\text{state}}$ per request. Every per-node load input below ($Q_{\text{tokens}}$, $U_{\text{KV}}$, $\text{KV}_{\text{active}}$, $B_{\text{free}}$, $\vert B_{\text{decode}} \vert$) also counts the requests already placed on that node that do not yet show in its telemetry.

Implement the exact sub-equations:

- **Recompute vs. Remote Fetch Gate:**  
The gate applies per prefill worker, at deployment, because v0.34.0 always loads a pool hit that is longer than the local one. A worker looks up Mooncake DRAM/NVMe only if $\frac{S_{\text{token}}}{B_{\text{pool} \to P_i}} < \frac{1}{R_{\text{base}}(P_i)}$; otherwise it runs with `enable_lookup: false` (Part 2 §3), $N_{\text{hit,pool}} = 0$, and it recomputes locally. On a worker with lookup enabled, always count $N_{\text{hit,pool}}$ as fetched.
- **Prefill Execution Time:**  
$$N_{\text{compute}}(P_i) = N_{\text{total}} - \big(N_{\text{hit,HBM}}(P_i) + N_{\text{hit,pool}}\big)$$  
$$T_{\text{exec}}(P_i) = \frac{Q_{\text{tokens}}(P_i) + N_{\text{compute}}(P_i)}{R_{\text{base}}(P_i) \cdot \big(1 - \eta \cdot \rho_{\text{SM}}(P_i)\big)}$$
- **KV Transfer Time:**  
$$T_{\text{transfer}}(P_i, D_j) = \frac{N_{\text{hit,pool}} \cdot S_{\text{token}} + \mathbb{I}(N_{\text{hit,pool}} > 0) \cdot S_{\text{state}}}{B_{\text{pool} \to P_i}} + \frac{\big(N_{\text{total}} - N_{\text{hit,HBM}}(D_j)\big) \cdot S_{\text{token}} + S_{\text{state}}}{B_{\text{RDMA}}(P_i \to D_j) \cdot \big(1 - \rho_{\text{net}}(P_i, D_j)\big)}$$  
where $N_{\text{hit,HBM}}(D_j)$ is the prompt prefix, in whole attention blocks, that $D_j$ already holds. It needs no saved state, because the transfer always brings one.  
$$T_{\text{TTFT}}(P_i, D_j) = T_{\text{exec}}(P_i) + T_{\text{transfer}}(P_i, D_j)$$
- **Decode HBM Bandwidth Penalty:**  
$$T_{\text{TPOT\_penalty}}(D_j) = \hat{N}_{\text{out}} \cdot \left( \frac{\text{Bytes}_{\text{weights}} + \big(\text{KV}_{\text{active}}(D_j) + N_{\text{total}} \cdot S_{\text{token}} + S_{\text{state}}\big)}{B_{\text{HBM\_peak}}(D_j) \cdot \big(1 - \rho_{\text{HBM}}(D_j)\big)} \right)$$
- **OOM Barrier:**  
$$\Phi_{\text{OOM}}(P_i, D_j) = \frac{1}{1 - \big(U_{\text{KV}}(P_i) + \Delta U_{\text{in}}\big)} + \frac{1}{1 - \big(U_{\text{KV}}(D_j) + \Delta U_{\text{total}}\big)}$$  
$$\Delta U_{\text{in}} = \frac{N_{\text{total}} \cdot S_{\text{token}} + c_{\text{state}} \cdot S_{\text{state}}}{\text{KV}_{\text{capacity}}(P_i)}, \quad \Delta U_{\text{total}} = \frac{(N_{\text{total}} + \hat{N}_{\text{out}}) \cdot S_{\text{token}} + c_{\text{state}} \cdot S_{\text{state}}}{\text{KV}_{\text{capacity}}(D_j)}$$  
Return `float('inf')` if projected utilization exceeds `0.92` (or `0.96` for `P0` Paid Active Agents).
- **Eviction-Cost-Aware Placement Penalty ($\Psi_{\text{evict}}$) [KV Protection #3]:**  
Penalize routing onto a node whose free blocks are smaller than the incoming request's new KV blocks ($\Delta B_{\text{new}}$) when that node holds protected `P0`/`P1` agent state ($R_{\text{prot}} \in [0, 1]$):  
$$\Psi_{\text{evict}}(n) = \max(0, \Delta B_{\text{new}} - B_{\text{free}}(n)) \cdot \big(1 + 10 \cdot R_{\text{prot}}(n)\big)$$  
Increment `llm_cp_kv_blocks_protected_total{mechanism="eviction_avoided_routing"}` when a placement avoids evicting protected blocks on an otherwise preferred node.
- **Interactive Fast-Lane Placement Bias ($\Psi_{\text{fastlane}}$):**
  - For `traffic_class == "interactive"`: apply an explicit head-of-line interference penalty $\Psi_{\text{fastlane}} = 0.25 \cdot Q_{\text{tokens}}(P_i) + 8.0 \cdot \vert B_{\text{decode}}(D_j) \vert$ to steer interactive turns away from congested batches.
  - For `traffic_class != "interactive"` (`rag_heavy` or `batch`) when cluster pressure $\Psi \ge 0.90$: add a `+500.0` reservation penalty onto low-queue Prefill nodes ($Q_{\text{tokens}}(P_i) < 1024$) so at least one fast-lane Prefill worker stays responsive for interactive bursts, incrementing `llm_cp_interactive_fasttrack_total{mechanism="placement_fast_lane_reserve"}`.

**3. RAG + Agent Request Shedding & Tiered KV Ceilings (**`capabilities/admit.py`**)**

To hold GPU utilization tightly at **90%–95%** across standard AI agents and context-heavy RAG agents without Prefill compute spikes or OOM thrashing, implement:

1. **6-Class Priority Taxonomy & Tiered KV Ceilings [KV Protection #1]:**  
Classify incoming requests by **Tier (**`paid` **vs.** `free`**)**, **Session Turn (**`turn == 1` **vs.** `turn >= 2`**)**, and **RAG Context (**`is_rag == True` **/** `rag_tokens > 0`**)**. A request counts as `turn >= 2` only if the control plane has already admitted an earlier turn of the same `(tenant_id, session_id)`; otherwise it is classified as `turn == 1`, whatever `session_turn` the client sends. Enforce hard per-class HBM KV-occupancy ceilings ($U_{\text{KV}} + U_{\text{pending}} + \Delta U \le U_{\text{ceil}, c}$, where $U_{\text{pending}}$ is the sum of $\Delta U$ over admitted requests that do not yet show in $U_{\text{KV}}$) so Free-tier traffic never consumes the final 8%–12% HBM buffer reserved for active Paid agents (reject with `reason="kv_ceiling_exceeded"` and increment `llm_cp_kv_blocks_protected_total{mechanism="tiered_ceiling_block"}`):
   - `P0` **(Paid — Active RAG / Std Agent,** `turn >= 2`**):** $U_{\text{ceil}} = 0.96$
   - `P1` **(Paid — New RAG Agent,** `turn == 1`**):** $U_{\text{ceil}} = 0.93$
   - `P2` **(Paid — New Std Agent,** `turn == 1`**):** $U_{\text{ceil}} = 0.94$
   - `P3` **(Free — Active RAG / Std Agent,** `turn >= 2`**):** $U_{\text{ceil}} = 0.88$
   - `P4` **(Free — New Std Agent,** `turn == 1`**):** $U_{\text{ceil}} = 0.86$
   - `P5` **(Free — New RAG Agent,** `turn == 1`**):** $U_{\text{ceil}} = 0.82$
2. **Effective-Compute WRED (Token-Weighted Pressure Shedding):**  
Compute composite cluster pressure $\Psi = \max\big(U_{\text{KV}},\; \rho_{\text{SM}}(\text{Prefill}),\; \rho_{\text{HBM}}(\text{Decode})\big)$ and scale base WRED drop probability by the request's **uncached prefill compute** $N_{\text{compute}}(r) = N_{\text{total}} - N_{\text{hit}}$ relative to reference block size $N_{\text{ref}} = 2048$:  
$$P_{\text{shed}}(r, \Psi) = \min\left(1.0,\; P_{\text{base}}(c, \Psi) \cdot \left(\frac{\max(1, N_{\text{compute}}(r))}{N_{\text{ref}}}\right)^{\gamma_c}\right)$$  
Target thresholds for 90%–95% utilization:
   - `P0`**:** $\Psi_{\min}=0.96,\; \Psi_{\max}=0.99,\; \gamma=0.00$
   - `P1`**:** $\Psi_{\min}=0.92,\; \Psi_{\max}=0.97,\; \gamma=0.35$
   - `P2`**:** $\Psi_{\min}=0.94,\; \Psi_{\max}=0.98,\; \gamma=0.25$
   - `P3`**:** $\Psi_{\min}=0.87,\; \Psi_{\max}=0.93,\; \gamma=0.50$
   - `P4`**:** $\Psi_{\min}=0.84,\; \Psi_{\max}=0.91,\; \gamma=0.50$
   - `P5`**:** $\Psi_{\min}=0.78,\; \Psi_{\max}=0.87,\; \gamma=0.85$
3. **RAG Context-Budget Degradation (Intra-Request Token Shedding):**
   - **Dynamic** `top-k` **Chunk Truncation:** For `P3` ($\Psi \ge 0.85$), `P5` ($\Psi \ge 0.80$), and `P1` ($\Psi \ge 0.93$), if `rag_chunk_offsets` are provided, drop lowest-relevance tail chunks so $N_{\text{compute}}(r) \le B_{\text{prefill\_cap}}(\Psi) = N_{\max} \cdot \left(1 - \frac{\Psi - \Psi_{\text{trunc}}}{0.10}\right)$.
   - **Output Clamping:** Clamp `max_tokens` to `512` on Free-tier requests (`P3`–`P5`) when $\Psi \ge 0.86$.
4. **Multi-Turn + RAG Trajectory Gatekeeping (Turn-1 Admission) & Phase-Split Shedding:**
   - **Trajectory KV Reservation:** On `session_turn == 1`, estimate cumulative multi-turn KV footprint including expected future RAG retrieval spikes:  
   $$R_{\text{traj}}(r) = k_{\text{avg}} \cdot \big(\bar{N}_{\text{std}} + p_{\text{rag}} \cdot \bar{N}_{\text{rag\_chunks}}\big)$$  
   Shed Turn 1 if $\text{AvailableKVTokens}_{\text{cluster}} < \theta_{\text{tier}} \cdot R_{\text{traj}}(r)$ ($\theta_{\text{free}} = 1.3$, $\theta_{\text{paid}} = 0.5$).
   - **Disaggregated Phase-Split Shedding:**
     - If **Prefill-Bound** ($\rho_{\text{SM}}(P) > 0.93$ and $\rho_{\text{HBM}}(D) < 0.75$): aggressively shed uncached Free RAG requests ($N_{\text{compute}} > 4\text{K}$) while continuing to admit cache-warm (`H_cache > 0.7`) or decode-heavy turns. Free turns that are cache-warm or decode-heavy skip the WRED check while prefill-bound; chunk truncation, the tenant KV cap, the KV ceiling, the trajectory gate and the slack check still apply.
     - If **Decode-Bound** ($\rho_{\text{HBM}}(D) > 0.93$ and $\rho_{\text{SM}}(P) < 0.75$): relax RAG prefill shedding and enforce `max_tokens` clamping + high-output Free-tier shedding.
5. **Per-Tenant KV-Cache Share Cap (Noisy-Neighbor KV Gate):**
   Track active KV tokens per `tenant_id`. When cluster pressure $\Psi \ge 0.85$, enforce hard per-tenant caps on total cluster KV-cache occupancy ($S_{\text{tenant}} = \frac{\text{KV}_{\text{tenant}} + \text{KV}_{\text{incoming}}}{\text{KV}_{\text{cluster\_total}}}$):
   - **`paid` tier:** Max `15%` (`0.15`) of cluster KV HBM per tenant.
   - **`free` tier:** Max `5%` (`0.05`) of cluster KV HBM per tenant.
   Reject breaches with `HTTP 429` (`stage="admit"`, `reason="tenant_kv_share_exceeded"`) and increment `llm_cp_tenant_isolated_total{gate="admit_kv_share_cap"}`.
6. **Goodput Slack Check, Sunk-Work Retention & Retry-Storm Backoff:**
   - **Slack Check:** Predict end-to-end latency on $(P_i^*, D_j^*)$ and shed if remaining agent JCT slack $\sigma_r = (\tau_{\text{JCT}} - T_{\text{elapsed}}) - \hat{T}_{\text{E2E}}(r) < 0$ (allow `-2500ms` grace window for `P0`).
   - **Retention Score (for Queue Eviction):**  
   $$\text{RetentionScore}(r) = w_{\text{tier}}(c) + \alpha \ln(1 + N_{\text{sunk}}) + \beta H_{\text{cache}}(r) - \delta \left(\frac{N_{\text{compute}}(r)}{1024}\right)$$
   - **Backoff Contract:** All shed responses return `HTTP 503` with an exponential + full-jitter `Retry-After` header scaled by priority class and $\Psi$.

**4. Remaining Control Plane Capabilities (**`capabilities/`**)**

- **`guard.py` (Guard):**
  - **Compute-Weighted Token Bucket:** Enforce per-tenant rate limits charged in effective GPU compute units (`cost_units = n_compute_prefill + 4 * max_tokens`) so uncached RAG floods or massive decode requests cannot saturate GPUs. Reject breaches with `HTTP 429` (`stage="guard"`, `reason="tenant_compute_bucket_exhausted"`) and increment `llm_cp_tenant_isolated_total{gate="guard_compute_bucket"}`.
  - **Validation & Stamping:** Enforce `max_model_len`, stamp monotonic `RequestDeadline` (`created_mono_ms`, `deadline_mono_ms`), and tag `traffic_class` (`interactive`, `rag_heavy`, or `batch`).
- **`queue.py` (Queue):**
  - **Interactive Priority + Deficit Round-Robin (DRR) Fair Queue:** Sort by `(effective_priority, enqueued_mono_ms, n_compute_tokens)` with bounded anti-starvation aging (`aging_promotion_ms = 2000.0`) so `interactive` turns always jump ahead of `rag_heavy`/`batch` items (`llm_cp_interactive_fasttrack_total{mechanism="queue_head_of_line_bypass"}`). Within each priority lane, dispatch across active tenants using **Deficit Round-Robin (DRR)** with a token compute quantum (`quantum_tokens = 4096`), rotating tenants whenever a tenant exhausts its quantum (`llm_cp_tenant_isolated_total{gate="queue_drr_yield"}`).
  - **Retention-Score Eviction & Queue-Exit Deadline Gate:** Under micro-burst memory pressure, evict queued requests with the lowest `RetentionScore` first. Before dispatching to Prefill, verify `not await http_req.is_disconnected()` and `deadline.remaining_ms() >= (predicted_prefill_ms + predicted_decode_ms)`. Abort immediately on failure, increment `llm_cp_timeout_work_prevented_total{gate="queue_exit"}`, and credit `llm_cp_saved_prefill_tokens_total`.
  - **Atomic Quota Release on Queue Eviction:** Whenever a request is evicted by `RetentionScore` (`evicted_by_higher_retention`) or expires in queue (`queue_ttft_deadline_expired`), atomically decrement the tenant's reserved KV token counter in `admit.py` and increment `llm_cp_ghost_entries_prevented_total{ghost_type="leaked_tenant_quota"}` so evicted requests never leave ghost quota locks.
- **`hop.py` (Hop):** Orchestrates disaggregated execution and zero-copy KV transitions via a deterministic `HopPlan` (`hop_type`, `source_node`, `target_node`, `blocks_to_copy`, `blocks_not_copied`):
  - **Hop Routing & Colocated Bypass:**
    - Evaluate three hop paths: standard `prefill_to_decode` ($P_i^* \to D_j^*$), pre-execution straggler `prefill_queue_migration` ($P_i^* \to P_k^*$ when local queue wait exceeds predicted migration + execution time on an idle peer), and `colocated_no_hop` (bypassing disaggregation entirely for short prompts $N_{\text{total}} < 512$ when $P_i^*$ has spare decode HBM capacity). Increment `llm_cp_hop_decisions_total` per decision.
  - **Delta-Copy Masking (`blocks_to_copy` vs. `blocks_not_copied`):**
    - Before initiating RDMA/NVLink transfer to $D_j^*$, filter `total_block_hashes` against $D_j^*$'s resident HBM block index. Decode workers do not read the Mooncake pool (Part 2 §3), so `local_mooncake_zero_copy` stays at `0` for them. Only transfer delta blocks (`blocks_to_copy`); skip and tag all other blocks in `blocks_not_copied` with explicit reasons (`already_resident_on_decode`, `local_mooncake_zero_copy`, `colocated_local_execution`, or `aborted_pre_hop`). Emit `llm_cp_kv_blocks_transferred_total`, `llm_cp_kv_blocks_skipped_copy_total`, and `llm_cp_kv_transfer_latency_ms`.
  - **Pre-Decode Hop Gate:** After Prefill completes on $P_i^*$, check `http_req.is_disconnected()` and `deadline.remaining_ms() >= predicted_decode_ms` before initiating RDMA KV transfer to $D_j^*$. On failure, release Mooncake KV blocks immediately, credit `llm_cp_kv_blocks_skipped_copy_total{reason="aborted_pre_hop"}`, and increment `llm_cp_timeout_work_prevented_total{gate="pre_decode_hop"}` and `llm_cp_wasted_prefill_tokens_total`.
  - **Decode Burst Yielding (Interactive TPOT Protection):** If an `interactive` request is actively streaming on Decode node $D_j^*$ and $D_j^*$'s HBM bandwidth saturation exceeds `0.88`, briefly throttle/yield dispatching new `batch` or `rag_heavy` decode hops to $D_j^*$ (or clamp their `max_tokens`) until interactive TPOT settles within SLO, incrementing `llm_cp_interactive_fasttrack_total{mechanism="decode_burst_yield"}`.
  - **Mid-Decode Streaming Abort:** Wrap the `httpx` SSE stream from $D_j^*$ with per-chunk checks for `http_req.is_disconnected()` and `deadline.remaining_ms() <= 0`. Immediately call `await vllm_resp.aclose()` on disconnect/expiry so TCP socket closure propagates to vLLM (`gate="mid_decode_stream"`). Record observed `llm_cp_ttft_ms` and `llm_cp_tpot_ms` histograms tagged by `traffic_class`.
  - **Atomic Cleanup on Abort or Session Completion (`AtomicKVEvictor`):**
    - On `pre_decode_hop` abort, `mid_decode_stream` client disconnect (`HTTP 499`), or agent turn completion with `finish_reason == "stop"`, release the tenant's KV reservation and the session's Mooncake pins. On `stop`, free no blocks: the next turn reuses them, and the LRU of vLLM and Mooncake reclaims them. Whenever the control plane does free blocks in Mooncake, invoke `AtomicKVEvictor.evict_blocks(...)` to **first** purge their pool entries from `GlobalBlockIndex` and **second** issue the physical free RPCs. Blocks in vLLM's HBM leave the index only when vLLM reports them as removed (§1.1), because v0.34.0 cannot free single blocks. Increment `llm_cp_ghost_entries_prevented_total` (`orphaned_kv_block` / `abandoned_session_pin`) and `llm_cp_orphaned_kv_reclaimed_bytes_total`.
  - **Inter-Turn Agent KV Pinning [KV Protection #2]:** When a `P0` or `P1` multi-turn agent finishes a turn (`finish_reason == "tool_calls"`), explicitly pin the KV blocks that the prefill worker has saved in Mooncake's DRAM/NVMe pool (`ttl_sec=60`) so idle GPU HBM blocks can be reclaimed safely during external tool calls without losing the agent's prefix. Increment `llm_cp_kv_blocks_protected_total{mechanism="mooncake_inter_turn_pin"}` and track restores on Turn $k+1$ via `llm_cp_mooncake_pinned_hits_total`.
- `warm.py` **(Declare Warm):** Tracks worker state (`COLD` -> `LOADING` -> `WARM` -> `DRAINING`). Runs dummy warm-up prompts to trigger CUDA graph capture before adding a replica to the candidate placement pool.
- `lifecycle.py` **(Stay vs. Leave):** Background loop evaluating:
  - *Worker level:* Emits scale-down signals (`DRAINING`) when a node's idle duration exceeds `idle_timeout_sec` and arrival burstiness (coefficient of variation) is below threshold.
  - *Mid-Decode Preemption Guard [KV Protection #4]:* Continuously polls vLLM `vllm:num_preemptions_total` and `vllm:kv_cache_usage_perc`. When a Decode node crosses `0.94` HBM usage or registers active preemptions, immediately mark the node `DRAINING` for new hops, increment `llm_cp_kv_blocks_protected_total{mechanism="preemption_guard_drain"}`, and shed/clamp lowest-`RetentionScore` Free-tier streams so `P0` Paid agents never suffer HBM swap/recompute stalls.
  - *Periodic Orphan & TTL Sweeper (`AtomicKVEvictor`):* Sweep expired inter-turn agent pins (`ttl_sec=60`) and abandoned sessions in Mooncake DRAM/NVMe, atomically purging `GlobalBlockIndex` first before freeing Mooncake blocks (`llm_cp_kv_evictions_total{layer="mooncake_pool", reason="ttl_expired"}`).
  - *Disaggregated Pool Scaling Advisor (`evaluate_disaggregated_scaling`):* Every `10s`, evaluate `DisaggregatedPoolMetrics` across both pools to compute:
    - `prefill_pressure`: $\max\big(\rho_{\text{SM}}(P), U_{\text{KV}}(P), \min(1.2, \frac{Q_{\text{tokens}}(P)}{R_P \cdot 16384})\big) + 0.15 \cdot \mathbb{I}(\text{shed\_rate}_{\text{prefill}} > 0.5)$
    - `decode_pressure`: $\max\big(\rho_{\text{HBM}}(D), U_{\text{KV}}(D)\big) + 0.20 \cdot \mathbb{I}(\text{preemptions/s} > 0.1 \lor \text{shed\_rate}_{\text{decode}} > 0.5)$
    - Marginal SLO recovery (`llm_cp_pool_marginal_slo_gain_ms`) for adding `+1` Prefill GPU (TTFT excess recovery) vs. `+1` Decode GPU (TPOT excess recovery weighted by `256` output tokens).
    - Emit one-hot `ScaleTarget` (`scale_prefill`, `scale_decode`, `scale_both`, or `hold_or_scale_in`) to `llm_cp_scaling_recommendation_state` whenever phase pressure exceeds `0.93`, P99 TTFT/TPOT breaches SLO, or Decode preemptions exceed `0.1/s`.
  - *Worker Scale-In (`DRAINING`):* Emits scale-down signals (`DRAINING`) when `ScaleTarget == "hold_or_scale_in"`, a node's idle duration exceeds `idle_timeout_sec`, and arrival burstiness (coefficient of variation) is below threshold.

---

## Part 4: Project Setup & Hardware-Free Development (`fakes/`, `dev/`)

The control plane and the serving stack must be developable and testable end to end without GPUs, RDMA or a Lambda Cloud account. Fakes replace only what needs GPU hardware; everything that runs on a laptop CPU (the control plane, Redis, Prometheus, Grafana, Envoy, Kubernetes via kind, Ray) runs for real.

### 1. Setup

- Python 3.11+ virtualenv (`uv` or `pip`). `pyproject.toml` defines the extras `dev` (pytest, pytest-asyncio, hypothesis, fakeredis[lua], asgi-lifespan, ruff, mypy) and `fakes` (uvicorn, pyzmq, msgspec, pyyaml). The control plane itself depends on `pyzmq` and `msgspec` for the vLLM KV-event subscriber.
- pytest markers: `integration` (Tier 1, runs by default), `stack` (needs the Tier 2 compose stack) and `kind` (needs the Tier 3 cluster). The default selection is `-m "not stack and not kind"`.
- Tools per tier: Docker with Compose v2 (Tier 2); `kind`, `kubectl` and `helm` (Tier 3); `promtool` (alert unit tests); Terraform ≥ 1.7 (`terraform test` with mocked providers). Tiers 0–3 need no CUDA, NVIDIA driver or GPU.

### 2. Test Tiers

| Tier | Location | Real | Faked | Run |
|---|---|---|---|---|
| 0 Unit | `control_plane/tests`, `fakes/tests` | pure functions, metric registries | clock, RNG, HTTP (`httpx.MockTransport`), Redis (`fakeredis`) | every change |
| 1 In-process integration | `control_plane/tests/integration` | the whole control-plane app | vLLM workers, Mooncake, KV events (in-memory bus), time (virtual clock) | every change |
| 2 Local stack | `dev/docker-compose.yaml` | processes and sockets, Redis, Prometheus, Grafana, `tools/loadgen.py` | vLLM workers, Mooncake, DCGM, gateway (shim or `aigw run`) | before merging cross-component changes |
| 3 kind | `k8s/overlays/dev-fake` | the `k8s/` manifests, probes, ServiceMonitors, PrometheusRule, Envoy Gateway + Envoy AI Gateway, KubeRay | GPU capacity, vLLM workers, Mooncake, DCGM | before changing manifests or gateway config |
| 4 GPU | Lambda Cloud | everything | nothing | calibration, acceptance gates, parity recordings |

Tiers 0–3 validate logic, contracts, observability and failure handling. They never calibrate constants (`R_base`, `η`, bandwidths, `S_token`) and never satisfy the 90%–95% utilization acceptance gates; those require Tier 4.

### 3. Fake vLLM Worker (`fakes/vllm_worker/`)

A Python stand-in for one vLLM v0.34.0 instance (prefill, decode or colocated role), runnable as a process that accepts the same flags and environment as the real worker (`--kv-transfer-config`, `--kv-events-config`, `--block-size`, `VLLM_MOONCAKE_BOOTSTRAP_PORT`, `MOONCAKE_CONFIG_PATH`) and as an in-process object for Tier 1. It reproduces the v0.34.0 surface the control plane depends on:

- **API:** `POST /v1/chat/completions` and `/v1/completions` (SSE and non-streaming, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `ignore_eos`, `stop`, `tools` with `finish_reason="tool_calls"`), `GET /v1/models`, `GET /health` (the port opens only after the simulated model load) and `GET /metrics`.
- **Metrics:** the v0.34.0 names listed in Part 2 §3 and Part 3 §1, including the Mooncake connector metrics, with the same types and the labels `model_name` and `engine` (plus `finished_reason` on `vllm:request_success_total`). No invented names.
- **Engine model:** deterministic simulation with `--block-size 576` chained prefix caching over a fixed KV-block capacity with LRU eviction, recurrent-state blocks that share that capacity (on a prefill worker, a prefix hit needs a saved state at its boundary; a decode worker needs only the attention blocks, because every transfer brings it a state), a waiting/running scheduler with a per-step token budget, prefill throughput $R_{\text{base}}(1 - \eta\,\rho_{\text{SM}})$, decode step time $(\text{Bytes}_{\text{weights}} + \text{KV}_{\text{active}}) / B_{\text{HBM\_peak}}$, and recompute preemption when blocks run out. Parameters come from profile files whose values are illustrative until replaced by Tier 4 calibration.
- **KV events:** ZMQ PUB on `5557` and replay ROUTER on `5558` with the v0.34.0 wire format (multipart topic, 8-byte big-endian sequence number, msgpack `KVEventBatch` of `BlockStored`, `BlockRemoved` and `AllBlocksCleared`).
- **P/D contract:** the MooncakeConnector request contract (prefill `do_remote_decode`; decode `do_remote_prefill` with `remote_engine_id`, `remote_bootstrap_addr` and `transfer_id`), bootstrap `GET /query` on `8998`, `kv_lease_duration` expiry, transfer time from per-link bandwidth, and, as in v0.34.0, a silent full recompute without `do_remote_prefill`, a request that hangs if another field is missing, and a failed request for an unknown engine id, an expired transfer or a failed pull.
- **Fault injection** through `/fake/*` admin endpoints (enabled only by flag) or scenario files: latency multipliers, HTTP errors, stalled or dropped streams, restarts with a new engine id, forced preemptions, KV capacity changes, dropped, delayed or overflowed KV events, and slow or failing P→D links.
- **Determinism and independence:** one seed drives all randomness, so the same seed and request sequence produce the same tokens, timings and events. No GPU, CUDA or torch dependency, and no imports from `control_plane`.

### 4. Fakes and Mocks for the Rest of the Stack

| Component | Tier 0–1 | Tier 2 (compose) | Tier 3 (kind) |
|---|---|---|---|
| Mooncake Store | in-memory backend behind the control plane's Mooncake adapter | `fakes/mooncake` HTTP service | the same fake behind Service `mooncake-store:50051` |
| NVIDIA GPU / DCGM | telemetry snapshots built in tests | `fakes/dcgm` series on `9400` (`DCGM_FI_PROF_*` derived from fake-worker load) | `nvidia.com/gpu` as a patched node extended resource or Run:ai `fake-gpu-operator`; `fakes/dcgm` for the profiling fields |
| Envoy AI Gateway | trusted headers set by the test | `fakes/gateway` shim, or `aigw run` for routing only | real Envoy Gateway + Envoy AI Gateway with rate limiting and its own Redis |
| Redis | `fakeredis[lua]` or the in-memory `StateStore` | real Redis (pinned, `noeviction`) | real Redis |
| Ray / KubeRay | not used | local Ray on CPU (logical `--num-gpus` for scheduling tests) | KubeRay operator with CPU-only RayJobs |
| Prometheus / Grafana | `promtool test rules` unit tests for the four alerts | real Prometheus and Grafana provisioned from `k8s/monitoring.yaml` | kube-prometheus-stack with the real ServiceMonitors, PrometheusRule and dashboard |

Terraform is tested with `terraform test` and `mock_provider "lambdalabs"`; the `terraform/cloud-init/` scripts run in a throwaway container with shim `nvidia-smi` and `ibv_devices` binaries to exercise the CUDA 13.0 check, both RDMA branches and idempotence.

### 5. Guardrails for Fakes

- Fake and reference images (`llm-cp-fakes`, `ghcr.io/llm-d/llm-d-inference-sim`, `vllm/vllm-openai-cpu`, `envoyproxy/ai-gateway-testupstream`) appear only in `fakes/`, `dev/`, `k8s/overlays/dev-fake/` and tests. Base `k8s/` manifests always use the real images (Part 2 §3).
- The control plane has no fake-specific code paths. It reaches fakes through the same HTTP, ZMQ and Mooncake adapters it uses in production, selected by configuration.
- Fakes mirror verified v0.34.0 behavior. When a fake and the real system disagree, the fake is wrong: fix it and add the observed real behavior to the parity fixtures.
- Parity is checked against the metrics catalog and against recordings from real images: the CPU build `vllm/vllm-openai-cpu:v0.34.0` (same release, no GPU) for the API and core metrics, and Tier 4 workers for the Mooncake connector path.

---

**Coding Standards & Execution Order**

1. Generate `control_plane/` first with strict type hints, dataclasses/Pydantic models, and deterministic `pytest` unit tests (`test_placement.py`, `test_admit.py`, and `test_telemetry.py`) validating placement math, eviction-risk penalties, interactive fast-lane bias, Effective-Compute WRED curves, `rag_chunk_offsets` truncation, tiered KV ceilings, per-tenant KV share caps, DRR fair queuing, Mooncake inter-turn KV pinning, `HopPlan` delta-copy masking (`blocks_to_copy` vs. `blocks_not_copied`), straggler `prefill_queue_migration` hops, `AtomicKVEvictor` index-first cleanup, vLLM HBM reverse-sync reconciliation, `classify_gpu_concurrency_limiter` roofline classification, `evaluate_disaggregated_scaling` pool recommendations, shared vs. unique token attribution, stage-specific rejection headers, `p99_spread` histogram recording, and `RequestDeadline` abort gates across `queue.py` and `hop.py`.
2. Generate `fakes/` (the vLLM worker first, then Mooncake, DCGM, the gateway shim and scenarios) with parity tests, the Tier 1 integration tests in `control_plane/tests/integration/`, `tools/loadgen.py`, and the `dev/` compose stack, so every capability can be exercised end to end without GPUs (Part 4).
3. Generate `k8s/` manifests with readiness probes wired to the `Declare Warm` lifecycle, Prometheus `ServiceMonitor` scrape configs, the four mandatory `PrometheusRule` alerts (`PaidAgentSLOBreach`, `VLLMDecodeKVThrashing`, `ControlPlaneGhostCacheDrift`, `DisaggregatedHopBottleneck`), and the consolidated Grafana dashboard ConfigMap in `k8s/monitoring.yaml`, plus `k8s/overlays/dev-fake/` and `promtool` unit tests for the alerts.
4. Generate `terraform/` modules with clear `variables.tf` for Lambda API keys, region, GPU instance type, and node counts, plus `terraform test` files with a mocked provider.
