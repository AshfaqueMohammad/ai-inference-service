# DisaggregatedHopBottleneck (warning, for 2m)

Fires when P99 KV transfer latency exceeds 150 ms, **or** more than 80% of GPU nodes are bound by `kv_hbm_capacity` / `interconnect_rdma_bw` while more than 20 requests wait, in vLLM and in the control plane's queue together. Nearly all of them wait in the control plane, which gives a worker only about one step of work in advance (SI-060). The second clause is the scale-out signal.

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert DisaggregatedHopBottleneck
```
1. Transfer-latency clause: `rdma_p99_by_link`.
   - One link slow: a bad NIC/cable, wrong interface (traffic on TCP instead of RDMA), or a congested node. Check Mooncake logs on both ends for the transport and device (`mooncake_protocol` in `kv_connector_extra_config` drives P→D; the store JSON `protocol` drives the pool; both default to `rdma`); check `DCGM` NVLink/IB counters.
   - All links slow: transfers are too large (`zero_copy_ratio` low means delta-copy masking is not skipping resident blocks) or the network is saturated.
   - On Ethernet-only clusters (RDMA toggle off), Mooncake runs over TCP and 150 ms may be unreachable for long prompts. The threshold comes from CLAUDE.md: report the measured transfer P99 to the user and propose a change rather than silencing the alert.
2. Capacity clause: `kv_or_rdma_bound_fraction`, `requests_waiting`, `queue_depth`, `limiter_state`, `scaling_recommendation`.
   - Mostly `kv_hbm_capacity` on decode: scale decode.
   - Mostly `interconnect_rdma_bw`: more replicas will not help unless they spread the traffic across more links; check `hop_mix` (more `colocated_no_hop` for short prompts reduces transfers).

## Mitigate
1. Scale per `scaling_recommendation` (approval required; KEDA may already be acting on it).
2. Bad link: drain the affected decode or prefill node (approval required).
3. Delta-copy regression: if `zero_copy_ratio` dropped after a deploy, roll back the control plane (approval required) and add a HopPlan masking test.

## Verify
`rdma_p99` < 150 and `kv_or_rdma_bound_fraction` < 0.8 (or waiting ≤ 20) over `--range 15m`.
