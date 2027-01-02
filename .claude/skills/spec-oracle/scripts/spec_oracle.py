#!/usr/bin/env python3
"""Independent reference implementation of the CLAUDE.md control-plane math.

Use it to produce golden vectors for tests and to explain a decision term by term.
It is deliberately written separately from control_plane/ so the two can disagree.
Where CLAUDE.md is ambiguous it follows the defaults in
.claude/skills/control-plane-architecture/reference/spec-interpretations.md (SI-xxx).

Subcommands (scenario JSON from --input FILE or stdin):
  placement   joint (P_i, D_j) Cost with every sub-term, argmin, steering flags
  admission   6-class admission pipeline with degradations and the deciding check
  classify    GPU concurrency limiter one-hot + theoretical max concurrency
  scaling     disaggregated pool pressure, marginal SLO gain, ScaleTarget
  retention   queue RetentionScore
  wred        quick P_shed:  wred --class P3 --psi 0.9 --n-compute 4096
  example K   print an example scenario for K
  selftest    hand-computed checks of every formula

Units: time ms, throughput tokens/s, bandwidth bytes/s, sizes bytes, utilizations 0..1.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

INF = float("inf")
PRIORITY_CLASSES = ("P0", "P1", "P2", "P3", "P4", "P5")

# CLAUDE.md Part 3 §3.1 tiered KV ceilings
KV_CEILING = {"P0": 0.96, "P1": 0.93, "P2": 0.94, "P3": 0.88, "P4": 0.86, "P5": 0.82}
# CLAUDE.md Part 3 §3.2 Effective-Compute WRED (psi_min, psi_max, gamma)
WRED = {
    "P0": (0.96, 0.99, 0.00),
    "P1": (0.92, 0.97, 0.35),
    "P2": (0.94, 0.98, 0.25),
    "P3": (0.87, 0.93, 0.50),
    "P4": (0.84, 0.91, 0.50),
    "P5": (0.78, 0.87, 0.85),
}
N_REF = 2048
# CLAUDE.md Part 3 §3.3 truncation thresholds
TRUNC_PSI = {"P3": 0.85, "P5": 0.80, "P1": 0.93}
FREE_CLAMP_PSI = 0.86
FREE_CLAMP_TOKENS = 512
THETA = {"free": 1.3, "paid": 0.5}
TENANT_KV_CAP = {"paid": 0.15, "free": 0.05}
TENANT_CAP_PSI = 0.85
P0_SLACK_GRACE_MS = -2500.0
PREFILL_BOUND = (0.93, 0.75)
DECODE_BOUND = (0.93, 0.75)
PHASE_SPLIT_COMPUTE = 4096
WARM_CACHE_H = 0.7
OOM_LIMIT = 0.92
OOM_LIMIT_P0 = 0.96
FASTLANE_PSI = 0.90
FASTLANE_Q = 1024
FASTLANE_RESERVE = 500.0
MAX_NUM_SEQS = 128

DEFAULT_PARAMS = {
    "eta": 0.5,
    "lambda1": 1.0,
    "lambda2": 50.0,
    "lambda3": 5.0,
    "block_size_tokens": 576,
    "state_kv_tokens": 0,
    "saturation_cap": 0.99,
    "n_max_prefill": 16384,
    "k_avg": 6.0,
    "n_std": 3000.0,
    "p_rag": 0.5,
    "n_rag_chunks": 6000.0,
    "high_output_tokens": 2048,
    "retry_base_s": 1.0,
    "retry_max_s": 60.0,
    "w_tier": {"P0": 6.0, "P1": 5.0, "P2": 4.0, "P3": 3.0, "P4": 2.0, "P5": 1.0},
    "alpha": 1.0,
    "beta": 2.0,
    "delta": 0.5,
}


def fmt(x: Any) -> Any:
    if isinstance(x, float):
        if math.isinf(x):
            return "inf" if x > 0 else "-inf"
        if math.isnan(x):
            return "nan"
        return round(x, 6)
    if isinstance(x, dict):
        return {k: fmt(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [fmt(v) for v in x]
    return x


def params_from(scn: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(DEFAULT_PARAMS)
    p.update(scn.get("params") or {})
    return p


def safe_div(num: float, den: float) -> float:
    if den <= 0:
        return INF if num > 0 else 0.0
    return num / den


# --------------------------------------------------------------------------- placement


def placement(scn: Dict[str, Any]) -> Dict[str, Any]:
    p = params_from(scn)
    req = scn["request"]
    model = scn["model"]
    s_tok = float(model["s_token_bytes"])
    w_bytes = float(model.get("bytes_weights", 0.0))
    blk = int(model.get("block_size_tokens", p["block_size_tokens"]))
    s_state = float(model.get("s_state_bytes", 0.0))  # SI-035: one saved copy of the recurrent state
    # SI-035: bytes of state that one request holds on a prefill and on a decode worker
    state_p = float(model.get("state_copies_prefill", 3)) * s_state
    state_d = float(model.get("state_copies_decode", 1)) * s_state
    rho_cap = float(p["saturation_cap"])  # SI-056
    n_total = float(req["n_total"])
    n_out = float(req.get("n_out_est", 0))
    tclass = req.get("traffic_class", "batch")
    pclass = req.get("priority_class", "P2")
    pool_prefix = float(req.get("pool_prefix_tokens", 0))
    psi = float((scn.get("cluster") or {}).get("psi", 0.0))
    oom_limit = OOM_LIMIT_P0 if pclass == "P0" else OOM_LIMIT
    links = scn.get("links") or {}
    default_link = scn.get("default_link") or {}

    def candidates(role: str) -> List[Dict[str, Any]]:
        return [n for n in scn[role] if n.get("state", "WARM") == "WARM" and float(n["kv_capacity_bytes"]) > 0]

    prefills, decodes = candidates("prefill"), candidates("decode")
    # SI-025: nodes that other traffic leaves alone while an interactive stream runs there
    yielding = set() if tclass == "interactive" else set(req.get("yielding_decode", ()))

    rows: List[Dict[str, Any]] = []
    for P in prefills:
        r_base = float(P["r_base_tps"])
        n_hbm = min(float(P.get("n_hit_hbm", 0)), n_total)
        pool_eff = max(0.0, min(pool_prefix, n_total) - n_hbm)  # SI-002
        b_pool = float(P.get("b_pool_bps", 0.0))
        fetch = b_pool > 0  # a worker with lookup enabled always loads a longer hit; 0 means it is disabled (SI-002)
        n_pool = pool_eff if fetch else 0.0
        n_compute = max(0.0, n_total - (n_hbm + n_pool))
        eff_rate = r_base * (1.0 - p["eta"] * float(P.get("rho_sm", 0.0)))
        t_exec = safe_div(float(P.get("q_tokens", 0)) + n_compute, eff_rate) * 1000.0
        d_u_in = (n_total * s_tok + state_p) / float(P["kv_capacity_bytes"])  # SI-004
        u_p = float(P.get("u_kv", 0.0)) + d_u_in
        dB_p = math.ceil(max(0.0, n_total - n_hbm) / blk) + math.ceil(state_p / (blk * s_tok))  # SI-005
        over_p = max(0, dB_p - int(P.get("b_free_blocks", 0)))
        evict_p = over_p * (1.0 + 10.0 * float(P.get("r_prot", 0.0)))
        for D in decodes:
            link = links.get("%s->%s" % (P["id"], D["id"])) or default_link
            b_rdma = float(link.get("b_rdma_bps", 0.0))
            if b_rdma <= 0:  # SI-056: not a usable pair
                continue
            rho_net = min(float(link.get("rho_net", 0.0)), rho_cap)
            t_pool = safe_div(n_pool * s_tok + s_state, b_pool) * 1000.0 if n_pool > 0 else 0.0
            n_resident = min(float(D.get("resident_prefix_tokens", 0)), n_total)  # N_hit,HBM(D_j): attention only (SI-058)
            t_rdma = ((n_total - n_resident) * s_tok + s_state) / (b_rdma * (1.0 - rho_net)) * 1000.0
            t_transfer = t_pool + t_rdma
            t_ttft = t_exec + t_transfer
            running = float(D.get("batch_size", 0))
            if "kv_active_bytes" in D:
                kv_active = float(D["kv_active_bytes"])
            else:  # SI-035: U_KV counts the blocks that requests hold, and no idle cached ones
                kv_active = float(D.get("u_kv", 0.0)) * float(D["kv_capacity_bytes"])
            # SI-020: N_out steps of reading the weights and the active KV at peak bandwidth
            t_decode = n_out * (w_bytes + kv_active + n_total * s_tok + s_state) / float(D["b_hbm_peak_bps"]) * 1000.0
            t_tpot = t_decode / (1.0 - min(float(D.get("rho_hbm", 0.0)), rho_cap))
            d_u_total = ((n_total + n_out) * s_tok + state_d) / float(D["kv_capacity_bytes"])  # SI-004
            u_d = float(D.get("u_kv", 0.0)) + d_u_total
            if u_p > oom_limit or u_d > oom_limit or u_p >= 1.0 or u_d >= 1.0:
                phi = INF
            else:
                phi = 1.0 / (1.0 - u_p) + 1.0 / (1.0 - u_d)
            resident = math.ceil(n_resident / blk)
            dB_d = max(0, math.ceil((n_total + n_out) / blk) - resident) + math.ceil(state_d / (blk * s_tok))
            over_d = max(0, dB_d - int(D.get("b_free_blocks", 0)))
            evict_d = over_d * (1.0 + 10.0 * float(D.get("r_prot", 0.0)))
            psi_evict = evict_p + evict_d
            q_p = float(P.get("q_tokens", 0))
            interactive_pen = 0.0
            reserve_pen = 0.0
            if tclass == "interactive":
                interactive_pen = 0.25 * q_p + 8.0 * running
            elif psi >= FASTLANE_PSI and q_p < FASTLANE_Q:
                reserve_pen = FASTLANE_RESERVE
            fastlane = interactive_pen + reserve_pen
            other = INF if math.isinf(phi) else t_ttft + p["lambda1"] * t_tpot + p["lambda2"] * phi + interactive_pen
            weighted_evict = p["lambda3"] * psi_evict
            protected_overflow = {P["id"]: over_p if float(P.get("r_prot", 0)) > 0 else 0, D["id"]: over_d if float(D.get("r_prot", 0)) > 0 else 0}
            rows.append({
                "prefill": P["id"], "decode": D["id"], "cost": other + weighted_evict + reserve_pen,
                "cost_without_evict": other + reserve_pen, "cost_without_reserve": other + weighted_evict,
                "fetch_from_pool": fetch, "n_hit_hbm": n_hbm, "n_hit_pool": n_pool, "n_compute": n_compute,
                "t_exec_ms": t_exec, "t_transfer_ms": t_transfer, "t_ttft_ms": t_ttft,
                "kv_active_bytes": kv_active, "t_decode_ms": t_decode,
                "t_tpot_penalty_ms": t_tpot, "phi_oom": phi, "u_projected_prefill": u_p, "u_projected_decode": u_d,
                "psi_evict": psi_evict, "delta_blocks_prefill": dB_p, "delta_blocks_decode": dB_d,
                "protected_overflow_blocks": protected_overflow,
                "psi_fastlane": fastlane, "fastlane_reserve_penalty": reserve_pen, "decode_slots_left": MAX_NUM_SEQS - running,
            })

    out: Dict[str, Any] = {"params_used": {k: p[k] for k in ("eta", "lambda1", "lambda2", "lambda3")}, "psi": psi, "pairs": rows}
    fits = [r for r in rows if not math.isinf(r["cost"])]
    if not fits:
        out.update({"chosen": None, "reason": "oom_watermark_exceeded" if rows else "no_warm_workers"})
        return out

    def argmin(key: str) -> Dict[str, Any]:
        return min(fits, key=lambda r: (r[key], r["prefill"], r["decode"]))

    fits = [r for r in fits if r["decode_slots_left"] > 0] or fits  # SI-060
    undisturbed = [r for r in fits if r["decode"] not in yielding]
    moved = bool(undisturbed) and argmin("cost")["decode"] in yielding  # SI-024
    fits = undisturbed or fits
    best = argmin("cost")
    out["chosen"] = {"prefill": best["prefill"], "decode": best["decode"], "cost": best["cost"]}

    no_evict = argmin("cost_without_evict")
    flags: Dict[str, Any] = {"eviction_avoided_routing": False, "eviction_avoided_blocks": 0, "placement_fast_lane_reserve": False}
    avoided = sum(blocks for node, blocks in no_evict["protected_overflow_blocks"].items() if node not in (best["prefill"], best["decode"]))
    if avoided > 0:
        flags["eviction_avoided_routing"] = True  # SI-006
        flags["eviction_avoided_blocks"] = avoided
    no_reserve = argmin("cost_without_reserve")
    if no_reserve["prefill"] != best["prefill"] and no_reserve["fastlane_reserve_penalty"] > 0:
        flags["placement_fast_lane_reserve"] = True  # SI-007
    flags["decode_burst_yield"] = moved
    out["steering"] = flags
    return out


# --------------------------------------------------------------------------- admission


def classify_priority(tier: str, turn: int, is_rag: bool) -> str:
    if tier == "paid":
        if turn >= 2:
            return "P0"
        return "P1" if is_rag else "P2"
    if turn >= 2:
        return "P3"
    return "P5" if is_rag else "P4"


def wred_p_base(pclass: str, psi: float) -> float:
    lo, hi, _ = WRED[pclass]
    if psi < lo:
        return 0.0
    if psi >= hi:
        return 1.0
    return (psi - lo) / (hi - lo)  # SI-010 linear RED ramp


def wred_p_shed(pclass: str, psi: float, n_compute: float, relax_prefill: bool = False) -> Dict[str, float]:
    gamma = WRED[pclass][2]
    base = wred_p_base(pclass, psi)
    factor = (max(1.0, n_compute) / N_REF) ** gamma
    if relax_prefill:  # SI-049: a long uncached prompt no longer raises the probability, a short one still lowers it
        factor = min(1.0, factor)
    return {"p_base": base, "gamma": gamma, "compute_factor": factor, "p_shed": min(1.0, base * factor)}


def retry_after_upper_s(pclass: str, psi: float, p: Dict[str, Any], attempt: int = 0) -> float:
    rank = PRIORITY_CLASSES.index(pclass)
    pressure = min(1.0, max(0.0, (psi - 0.80) / 0.20))
    return min(float(p["retry_max_s"]), float(p["retry_base_s"]) * (2 ** (rank + min(attempt, 4))) * (1.0 + 4.0 * pressure))  # SI-012


def admission(scn: Dict[str, Any]) -> Dict[str, Any]:
    p = params_from(scn)
    req = dict(scn["request"])
    cl = scn["cluster"]
    tier = req["tier"]
    # Turn >= 2 counts only for a session with an earlier admitted turn (Part 3 §3.1)
    turn = int(req.get("session_turn", 1)) if req.get("session_known", True) else 1
    is_rag = bool(req.get("is_rag")) or float(req.get("rag_tokens", 0)) > 0
    pclass = classify_priority(tier, turn, is_rag)
    u_kv_p = float(cl.get("u_kv_prefill", cl.get("u_kv", 0.0)))
    u_kv_d = float(cl.get("u_kv_decode", cl.get("u_kv", 0.0)))
    rho_sm = float(cl.get("rho_sm_prefill", 0.0))
    rho_hbm = float(cl.get("rho_hbm_decode", 0.0))
    psi = float(cl["psi"]) if "psi" in cl else max(u_kv_p, u_kv_d, rho_sm, rho_hbm)  # SI-001
    n_total = float(req["n_total"])
    n_hit = min(float(req.get("n_hit", 0)), n_total)
    max_tokens = int(req.get("max_tokens", 0))
    requested_max_tokens = max_tokens
    blk = int(p["block_size_tokens"])
    rng_u = float(scn.get("rng_u", 0.5))
    checks: List[Dict[str, Any]] = []
    degr: Dict[str, Any] = {"dropped_chunks": [], "max_tokens_clamped": False}
    prefill_bound = rho_sm > PREFILL_BOUND[0] and rho_hbm < PREFILL_BOUND[1]
    decode_bound = rho_hbm > DECODE_BOUND[0] and rho_sm < DECODE_BOUND[1]

    def reject(stage_reason: str, status: int, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        res = {
            "admit": False, "stage": "admit", "reason": stage_reason, "http_status": status,
            "priority_class": pclass, "psi": psi, "phase": "prefill_bound" if prefill_bound else ("decode_bound" if decode_bound else "balanced"),
            "degradations": degr, "checks": checks,
            "retry_after_upper_s": retry_after_upper_s(pclass, psi, p, int(req.get("retry_attempt", 0))),
        }
        res.update(extra or {})
        return res

    # Degrade: dynamic top-k chunk truncation (chunks in descending relevance, SI-011)
    chunks = [tuple(c) for c in (req.get("rag_chunk_offsets") or [])]
    if pclass in TRUNC_PSI and psi >= TRUNC_PSI[pclass] and chunks:
        cap = max(0.0, float(p["n_max_prefill"]) * (1.0 - (psi - TRUNC_PSI[pclass]) / 0.10))
        for start, end in reversed(chunks):
            if n_total - n_hit <= cap:
                break
            new_total = n_total - float(end - start)
            if new_total < 1:
                continue
            # SI-048: a hit ends at a block boundary, before the cut and before the last token
            new_hit = min(n_hit, float(start // blk * blk), float((int(new_total) - 1) // blk * blk))
            if new_total - new_hit >= n_total - n_hit:
                continue  # a chunk inside the cached prefix: dropping it would add compute
            n_total, n_hit = new_total, new_hit
            degr["dropped_chunks"].append([start, end])
        checks.append({"check": "rag_truncation", "prefill_cap": cap, "n_compute_after": n_total - n_hit})
    # Degrade: output clamping (Free tier at psi >= 0.86, or any Free request while decode-bound)
    if tier == "free" and (psi >= FREE_CLAMP_PSI or decode_bound) and max_tokens > FREE_CLAMP_TOKENS:
        max_tokens = FREE_CLAMP_TOKENS
        degr["max_tokens_clamped"] = True
    degr.update({"n_total": n_total, "n_hit": n_hit, "max_tokens": max_tokens})
    n_compute = max(0.0, n_total - n_hit)
    h_cache = n_hit / n_total if n_total > 0 else 0.0
    incoming_kv = n_total + max_tokens + float(p["state_kv_tokens"])  # SI-035: state as token equivalents

    # Tenant KV share cap (429). Its cluster total includes DRAINING decode nodes, which still hold reservations.
    # The capacity checks are skipped without a WARM decode node, so that placement reports it (SI-050).
    capacity = float(cl["kv_capacity_tokens"])
    share_capacity = float(cl.get("tenant_kv_capacity_tokens", capacity))
    if psi >= TENANT_CAP_PSI and capacity > 0:
        share = (float((scn.get("tenant") or {}).get("kv_tokens", 0)) + incoming_kv) / share_capacity
        ok = share <= TENANT_KV_CAP[tier]
        checks.append({"check": "tenant_kv_share", "share": share, "cap": TENANT_KV_CAP[tier], "passed": ok})
        if not ok:
            return reject("tenant_kv_share_exceeded", 429, {"tenant_isolated_gate": "admit_kv_share_cap"})

    # Tiered KV ceiling on the decode pool (SI-008)
    d_u = incoming_kv / capacity if capacity > 0 else 0.0
    u_pending = float(cl.get("pending_kv_tokens", 0)) / capacity if capacity > 0 else 0.0  # admitted, not yet in U_KV
    ok = capacity <= 0 or u_kv_d + u_pending + d_u <= KV_CEILING[pclass]
    checks.append({"check": "kv_ceiling", "u_kv": u_kv_d, "u_pending": u_pending, "delta_u": d_u, "ceiling": KV_CEILING[pclass], "passed": ok})
    if not ok:
        return reject("kv_ceiling_exceeded", 503, {"kv_blocks_protected": math.ceil(incoming_kv / blk), "kv_protection_mechanism": "tiered_ceiling_block"})

    # Turn-1 trajectory gate
    if turn == 1 and capacity > 0:
        r_traj = float(p["k_avg"]) * (float(p["n_std"]) + float(p["p_rag"]) * float(p["n_rag_chunks"]))
        need = THETA[tier] * r_traj
        ok = float(cl["available_kv_tokens"]) >= need
        checks.append({"check": "turn1_trajectory", "r_traj": r_traj, "required_available": need, "available": cl["available_kv_tokens"], "passed": ok})
        if not ok:
            return reject("shed_turn1_gate", 503)

    # Phase-split shedding
    relax_prefill = False
    skip_wred = False
    if prefill_bound:
        skip_wred = tier == "free" and (h_cache > WARM_CACHE_H or max_tokens >= n_compute)  # cache-warm or decode-heavy
        shed = tier == "free" and is_rag and n_compute > PHASE_SPLIT_COMPUTE and not skip_wred
        checks.append({"check": "phase_split_prefill_bound", "n_compute": n_compute, "h_cache": h_cache, "passed": not shed})
        if shed:
            return reject("shed_pressure", 503)
    elif decode_bound:
        shed = tier == "free" and requested_max_tokens > int(p["high_output_tokens"])
        checks.append({"check": "phase_split_decode_bound", "requested_max_tokens": requested_max_tokens, "passed": not shed})
        if shed:
            return reject("shed_pressure", 503)
        relax_prefill = is_rag  # SI-009, SI-049: relax RAG prefill weighting while decode-bound

    # Effective-compute WRED
    w = wred_p_shed(pclass, psi, n_compute, relax_prefill)
    shed = rng_u < w["p_shed"] and not skip_wred
    checks.append(dict({"check": "wred", "rng_u": rng_u, "skipped": skip_wred, "passed": not shed}, **w))
    if shed:
        return reject("shed_pressure", 503)

    # Goodput slack
    if req.get("jct_budget_ms") is not None and req.get("predicted_e2e_ms") is not None:
        sigma = (float(req["jct_budget_ms"]) - float(req.get("elapsed_ms", 0))) - float(req["predicted_e2e_ms"])
        limit = P0_SLACK_GRACE_MS if pclass == "P0" else 0.0
        ok = sigma >= limit
        checks.append({"check": "slo_slack", "sigma_ms": sigma, "limit_ms": limit, "passed": ok})
        if not ok:
            return reject("shed_slo_slack", 503)

    return {
        "admit": True, "priority_class": pclass, "psi": psi,
        "phase": "prefill_bound" if prefill_bound else ("decode_bound" if decode_bound else "balanced"),
        "degradations": degr, "outcome": "degraded" if (degr["dropped_chunks"] or degr["max_tokens_clamped"]) else "admitted",
        "n_compute": n_compute, "h_cache": h_cache, "checks": checks,
    }


# --------------------------------------------------------------------------- classify / scaling / retention


def classify(scn: Dict[str, Any]) -> Dict[str, Any]:
    nodes = scn["nodes"] if "nodes" in scn else [scn]
    out = []
    for n in nodes:
        role = n["role"]
        if float(n["kv_cache_usage"]) >= 0.91:
            b = "kv_hbm_capacity"
        elif role == "decode" and float(n["dram_active"]) >= 0.88:
            b = "decode_hbm_bandwidth"
        elif role == "prefill" and float(n["sm_active"]) >= 0.90:
            b = "prefill_sm_compute"
        elif float(n["nic_congestion"]) >= 0.85:
            b = "interconnect_rdma_bw"
        elif bool(n.get("policy_throttled_recently")) and int(n.get("waiting_seqs", 0)) == 0:
            b = "policy_slo_or_fairness"
        else:
            b = "unconstrained"
        tmax = int(float(n["total_kv_token_capacity"]) / max(256.0, float(n["avg_tokens_per_seq"])))
        out.append({"node_id": n.get("node_id"), "role": role, "bottleneck": b, "theoretical_max_concurrency": tmax, "active_concurrency": n.get("running_seqs")})
    return {"nodes": out}


def scaling(scn: Dict[str, Any]) -> Dict[str, Any]:
    P, D = scn["prefill"], scn["decode"]
    r_p = max(1.0, float(P["warm_replicas"]))
    backlog = min(1.2, float(P["q_tokens"]) / (r_p * 16384.0))
    prefill_pressure = max(float(P["rho_sm"]), float(P["u_kv"]), backlog) + (0.15 if float(P.get("shed_rate", 0)) > 0.5 else 0.0)
    decode_flag = float(D.get("preemptions_per_s", 0)) > 0.1 or float(D.get("shed_rate", 0)) > 0.5
    decode_pressure = max(float(D["rho_hbm"]), float(D["u_kv"])) + (0.20 if decode_flag else 0.0)
    ttft_excess = max(0.0, float(P["p99_ttft_ms"]) - float(P["ttft_slo_ms"]))
    tpot_excess = max(0.0, float(D["p99_tpot_ms"]) - float(D["tpot_slo_ms"]))
    gain_p = ttft_excess / (float(P["warm_replicas"]) + 1.0)  # SI-013
    gain_d = 256.0 * tpot_excess / (float(D["warm_replicas"]) + 1.0)
    need_p = prefill_pressure > 0.93 or ttft_excess > 0
    need_d = decode_pressure > 0.93 or tpot_excess > 0 or float(D.get("preemptions_per_s", 0)) > 0.1
    target = "scale_both" if (need_p and need_d) else "scale_prefill" if need_p else "scale_decode" if need_d else "hold_or_scale_in"
    return {
        "prefill_pressure": prefill_pressure, "decode_pressure": decode_pressure, "prefill_backlog_term": backlog,
        "marginal_slo_gain_ms": {"prefill": gain_p, "decode": gain_d}, "target": target,
        "one_hot": {t: (1.0 if t == target else 0.0) for t in ("scale_prefill", "scale_decode", "scale_both", "hold_or_scale_in")},
    }


def retention(scn: Dict[str, Any]) -> Dict[str, Any]:
    p = params_from(scn)
    pc = scn["priority_class"]
    score = float(p["w_tier"][pc]) + float(p["alpha"]) * math.log1p(float(scn.get("n_sunk", 0))) + float(p["beta"]) * float(scn.get("h_cache", 0)) - float(p["delta"]) * (float(scn.get("n_compute", 0)) / 1024.0)
    return {"retention_score": score, "params_used": {k: p[k] for k in ("alpha", "beta", "delta")}, "w_tier": p["w_tier"][pc]}


# --------------------------------------------------------------------------- examples & selftest

EXAMPLES: Dict[str, Dict[str, Any]] = {
    "placement": {
        "request": {"n_total": 4000, "n_out_est": 100, "traffic_class": "interactive", "priority_class": "P2", "pool_prefix_tokens": 2000},
        "model": {"s_token_bytes": 100000, "bytes_weights": 1e10, "block_size_tokens": 16},
        "params": {"eta": 0.5, "lambda1": 1.0, "lambda2": 50.0, "lambda3": 5.0},
        "cluster": {"psi": 0.80},
        "prefill": [
            {"id": "p0", "state": "WARM", "r_base_tps": 10000, "q_tokens": 500, "rho_sm": 0.5, "u_kv": 0.5, "kv_capacity_bytes": 1e11, "n_hit_hbm": 1000, "b_pool_bps": 1e10, "b_free_blocks": 100, "r_prot": 0.1},
            {"id": "p1", "state": "WARM", "r_base_tps": 10000, "q_tokens": 4000, "rho_sm": 0.7, "u_kv": 0.3, "kv_capacity_bytes": 1e11, "n_hit_hbm": 0, "b_pool_bps": 1e10, "b_free_blocks": 5000, "r_prot": 0.0},
        ],
        "decode": [
            {"id": "d0", "state": "WARM", "kv_active_bytes": 4e9, "b_hbm_peak_bps": 1e12, "rho_hbm": 0.5, "u_kv": 0.6, "kv_capacity_bytes": 1e11, "batch_size": 10, "b_free_blocks": 1000, "r_prot": 0.2, "resident_prefix_tokens": 0},
        ],
        "default_link": {"b_rdma_bps": 1e10, "rho_net": 0.2},
    },
    # Qwen3.5-4B on one A100 40GB. Link speed, R_base and KV capacity are illustrative, not measured.
    "placement_hybrid": {
        "request": {"n_total": 4000, "n_out_est": 200, "traffic_class": "interactive", "priority_class": "P2", "pool_prefix_tokens": 2304},
        "model": {"s_token_bytes": 32768, "s_state_bytes": 56623104, "state_copies_prefill": 3, "state_copies_decode": 1, "bytes_weights": 8.41e9, "block_size_tokens": 576},
        "params": {"eta": 0.5, "lambda1": 1.0, "lambda2": 50.0, "lambda3": 5.0},
        "cluster": {"psi": 0.60},
        "prefill": [
            {"id": "p0", "state": "WARM", "r_base_tps": 10000, "q_tokens": 0, "rho_sm": 0.5, "u_kv": 0.4, "kv_capacity_bytes": 2.7e10, "n_hit_hbm": 1152, "b_pool_bps": 1.25e9, "b_free_blocks": 10, "r_prot": 0.1},
        ],
        "decode": [
            {"id": "d0", "state": "WARM", "kv_active_bytes": 4e9, "b_hbm_peak_bps": 1.555e12, "rho_hbm": 0.4, "u_kv": 0.5, "kv_capacity_bytes": 2.7e10, "batch_size": 5, "b_free_blocks": 700, "r_prot": 0.0, "resident_prefix_tokens": 0},
        ],
        "default_link": {"b_rdma_bps": 1.25e9, "rho_net": 0.2},
    },
    "admission": {
        "request": {"tier": "free", "session_turn": 1, "is_rag": True, "rag_tokens": 6000, "n_total": 9000, "n_hit": 1000, "max_tokens": 1024,
                    "rag_chunk_offsets": [[1000, 2500], [2500, 4000], [4000, 5500], [5500, 7000]], "predicted_e2e_ms": 2500},
        "tenant": {"kv_tokens": 10000},
        "cluster": {"u_kv": 0.80, "rho_sm_prefill": 0.84, "rho_hbm_decode": 0.70, "kv_capacity_tokens": 2000000, "available_kv_tokens": 400000},
        "params": {"n_max_prefill": 16384},
        "rng_u": 0.5,
    },
    "classify": {"nodes": [
        {"node_id": "d0", "role": "decode", "running_seqs": 48, "waiting_seqs": 3, "kv_cache_usage": 0.80, "sm_active": 0.5, "dram_active": 0.90, "nic_congestion": 0.2, "avg_tokens_per_seq": 6000, "total_kv_token_capacity": 400000, "policy_throttled_recently": False},
        {"node_id": "p0", "role": "prefill", "running_seqs": 4, "waiting_seqs": 0, "kv_cache_usage": 0.40, "sm_active": 0.6, "dram_active": 0.3, "nic_congestion": 0.1, "avg_tokens_per_seq": 100, "total_kv_token_capacity": 400000, "policy_throttled_recently": True},
    ]},
    "scaling": {
        "prefill": {"rho_sm": 0.88, "u_kv": 0.5, "q_tokens": 20000, "warm_replicas": 2, "shed_rate": 0.8, "p99_ttft_ms": 650, "ttft_slo_ms": 500},
        "decode": {"rho_hbm": 0.80, "u_kv": 0.85, "preemptions_per_s": 0.0, "shed_rate": 0.0, "warm_replicas": 4, "p99_tpot_ms": 40, "tpot_slo_ms": 50},
    },
    "retention": {"priority_class": "P3", "n_sunk": 5000, "h_cache": 0.6, "n_compute": 2048},
}


def selftest() -> int:
    failures: List[str] = []

    def close(name: str, got: float, want: float, tol: float = 1e-3) -> None:
        if not (abs(got - want) <= tol * max(1.0, abs(want))):
            failures.append("%s: got %r want %r" % (name, got, want))

    def eq(name: str, got: Any, want: Any) -> None:
        if got != want:
            failures.append("%s: got %r want %r" % (name, got, want))

    # WRED (CLAUDE.md §3.2)
    close("wred P3 psi=.90 n=2048", wred_p_shed("P3", 0.90, 2048)["p_shed"], 0.5)
    close("wred P3 psi=.90 n=8192", wred_p_shed("P3", 0.90, 8192)["p_shed"], 1.0)
    close("wred P3 psi=.90 n=512", wred_p_shed("P3", 0.90, 512)["p_shed"], 0.25)
    close("wred P0 psi=.97", wred_p_shed("P0", 0.97, 100000)["p_shed"], 1.0 / 3.0)
    close("wred P5 below min", wred_p_shed("P5", 0.7799, 9000)["p_shed"], 0.0)
    close("wred P1 at max", wred_p_shed("P1", 0.97, 2048)["p_shed"], 1.0)
    close("wred P3 relaxed, long prompt", wred_p_shed("P3", 0.90, 8192, True)["p_shed"], 0.5)  # 0.5 * min(1, 2)
    close("wred P3 relaxed, short prompt", wred_p_shed("P3", 0.90, 512, True)["p_shed"], 0.25)  # 0.5 * 0.5
    for tier, turn, rag, want in (("paid", 3, True, "P0"), ("paid", 2, False, "P0"), ("paid", 1, True, "P1"), ("paid", 1, False, "P2"),
                                  ("free", 2, True, "P3"), ("free", 1, False, "P4"), ("free", 1, True, "P5")):
        eq("classify %s t%d rag=%s" % (tier, turn, rag), classify_priority(tier, turn, rag), want)

    # Placement worked example (see EXAMPLES["placement"], pair p0/d0)
    res = placement(EXAMPLES["placement"])
    row = next(r for r in res["pairs"] if r["prefill"] == "p0")
    close("t_exec", row["t_exec_ms"], 333.3333)
    close("t_transfer", row["t_transfer_ms"], 60.0)
    close("t_tpot_penalty", row["t_tpot_penalty_ms"], 2880.0)
    close("phi_oom", row["phi_oom"], 1 / (1 - 0.504) + 1 / (1 - 0.6041))
    close("psi_evict", row["psi_evict"], 176.0)
    close("psi_fastlane", row["psi_fastlane"], 205.0)
    close("cost", row["cost"], 333.3333 + 60 + 2880 + 50 * (1 / (1 - 0.504) + 1 / (1 - 0.6041)) + 5 * 176 + 205)
    # Hybrid model: fixed recurrent state in transfer, decode, KV use and eviction (SI-035)
    row = placement(EXAMPLES["placement_hybrid"])["pairs"][0]
    close("hybrid t_exec", row["t_exec_ms"], 226.13333)  # (4000 - 2304) / 7500 tok/s
    # pool: (1152 * 32768 + 56623104) / 1.25e9; link: (4000 * 32768 + 56623104) / 1e9
    close("hybrid t_transfer", row["t_transfer_ms"], 75.497472 + 187.695104)
    close("hybrid t_tpot_penalty", row["t_tpot_penalty_ms"], 2700.47055)  # 200 * 12597695104 / 9.33e11
    close("hybrid u_prefill", row["u_projected_prefill"], 0.4 + 300941312 / 2.7e10, 1e-9)
    close("hybrid u_decode", row["u_projected_decode"], 0.5 + 194248704 / 2.7e10, 1e-9)
    close("hybrid t_decode", row["t_decode_ms"], 1620.28233, 1e-6)  # 200 * 12597695104 / 1.555e12, SI-020
    eq("hybrid delta blocks", (row["delta_blocks_prefill"], row["delta_blocks_decode"]), (5 + 9, 8 + 3))
    close("hybrid psi_evict", row["psi_evict"], 8.0)  # (14 - 10) * (1 + 10 * 0.1)
    # OOM barrier
    scn = json.loads(json.dumps(EXAMPLES["placement"]))
    scn["decode"][0]["u_kv"] = 0.92
    res = placement(scn)
    eq("oom inf when projected > 0.92", (res["chosen"], res["reason"]), (None, "oom_watermark_exceeded"))
    scn["params"]["lambda2"] = 0.0
    eq("the barrier does not depend on lambda2", placement(scn)["reason"], "oom_watermark_exceeded")
    scn["request"]["priority_class"] = "P0"
    eq("oom P0 allows up to 0.96", placement(scn)["chosen"] is not None, True)
    # Pool lookup: a slow pool is still fetched from, and only a worker without lookup recomputes (SI-002)
    scn = json.loads(json.dumps(EXAMPLES["placement_hybrid"]))
    scn["prefill"][0]["b_pool_bps"] = 1e8
    row = placement(scn)["pairs"][0]
    eq("slow pool is still fetched", (row["fetch_from_pool"], row["n_hit_pool"]), (True, 1152.0))
    close("slow pool t_transfer", row["t_transfer_ms"], 943.7184 + 187.695104)  # (1152 * 32768 + 56623104) / 1e8
    scn["prefill"][0]["b_pool_bps"] = 0
    row = placement(scn)["pairs"][0]
    eq("no lookup, no pool hit", (row["fetch_from_pool"], row["n_hit_pool"], row["n_compute"]), (False, 0.0, 2848.0))
    # Delta copy: decode gets only the attention KV it lacks, and always one state (SI-058)
    scn = json.loads(json.dumps(EXAMPLES["placement_hybrid"]))
    scn["decode"][0]["resident_prefix_tokens"] = 3456
    row = placement(scn)["pairs"][0]
    close("delta transfer", row["t_transfer_ms"], 75.497472 + 74.448896)  # (544 * 32768 + 56623104) / 1e9
    eq("resident blocks", row["delta_blocks_decode"], 8 - 6 + 3)
    # Fast-lane reserve: non-interactive at psi>=0.90 penalizes low-queue prefill
    scn = json.loads(json.dumps(EXAMPLES["placement"]))
    scn["request"]["traffic_class"] = "batch"
    scn["cluster"]["psi"] = 0.95
    row = next(r for r in placement(scn)["pairs"] if r["prefill"] == "p0")
    close("fastlane reserve", row["fastlane_reserve_penalty"], 500.0)
    # KV_active from U_KV, whatever the number of running requests (SI-035)
    scn = json.loads(json.dumps(EXAMPLES["placement_hybrid"]))
    del scn["decode"][0]["kv_active_bytes"]
    close("kv_active from telemetry", placement(scn)["pairs"][0]["kv_active_bytes"], 1.35e10, 1e-12)  # 0.5 * 2.7e10
    # Same memory in use, more streams: an interactive request goes to the calmer node, 8 ms per stream
    scn["decode"].append(dict(scn["decode"][0], id="d1"))
    scn["decode"][0]["batch_size"] = 60
    res = placement(scn)
    eq("fewer streams win", res["chosen"]["decode"], "d1")
    close("8 ms per stream", res["pairs"][0]["cost"] - res["pairs"][1]["cost"], 440.0, 1e-9)
    del scn["decode"][1]
    # Saturated readings count as 0.99, and only a missing link makes a pair unusable (SI-056)
    scn["decode"][0]["rho_hbm"] = scn["default_link"]["rho_net"] = 1.0
    row = placement(scn)["pairs"][0]
    close("rho_hbm cap", row["t_tpot_penalty_ms"] / row["t_decode_ms"], 100.0, 1e-9)
    close("rho_net cap", row["t_transfer_ms"], 75.497472 + 187.695104 * 80.0, 1e-9)  # (1 - 0.2) / (1 - 0.99)
    scn["default_link"]["b_rdma_bps"] = 0
    eq("no link, no pair", placement(scn)["reason"], "no_warm_workers")
    # Steering: d0 is 46 ms faster (2700.47 * 0.6 / 0.59), but taking it would evict protected blocks (SI-006)
    scn = json.loads(json.dumps(EXAMPLES["placement_hybrid"]))
    scn["decode"].append(dict(scn["decode"][0], id="d1", rho_hbm=0.41))
    res = placement(scn)
    eq("faster decode node", (res["chosen"]["decode"], res["steering"]["eviction_avoided_routing"]), ("d0", False))
    scn["decode"][0].update({"b_free_blocks": 1, "r_prot": 0.5})  # overflow 10, penalty 5 * 10 * 6 = 300 ms
    res = placement(scn)
    eq("eviction avoided", (res["chosen"]["decode"], res["steering"]["eviction_avoided_blocks"]), ("d1", 10))  # not the 4 on p0
    scn["decode"][0].update({"b_free_blocks": 0, "r_prot": 0.0})  # overflow 11, penalty 5 * 11 = 55 ms
    res = placement(scn)
    eq("no protected blocks avoided", (res["chosen"]["decode"], res["steering"]["eviction_avoided_routing"]), ("d1", False))
    # Burst yield (SI-025): batch traffic leaves d0 alone, unless nothing else fits
    scn = json.loads(json.dumps(EXAMPLES["placement_hybrid"]))
    scn["decode"].append(dict(scn["decode"][0], id="d1", rho_hbm=0.45))
    scn["request"].update({"yielding_decode": ["d0"]})
    def yielded() -> Tuple[str, bool]:
        res = placement(scn)
        return res["chosen"]["decode"], res["steering"]["decode_burst_yield"]

    eq("interactive ignores yielding", yielded(), ("d0", False))
    scn["request"]["traffic_class"] = "batch"
    eq("batch avoids yielding", yielded(), ("d1", True))
    scn["request"]["yielding_decode"] = ["d1"]
    eq("the yielding node was not preferred", yielded(), ("d0", False))
    scn["request"]["yielding_decode"] = ["d0"]
    scn["decode"][1]["u_kv"] = 0.92
    eq("batch falls back to yielding", yielded(), ("d0", False))
    # Decode slots (SI-060): a full node is used only when every node is full
    scn["request"]["yielding_decode"] = []
    scn["decode"][1]["u_kv"] = scn["decode"][0]["u_kv"]
    for full, chosen in (((127, 0), "d0"), ((128, 127), "d1"), ((128, 128), "d0")):
        scn["decode"][0]["batch_size"], scn["decode"][1]["batch_size"] = full
        eq("decode slots %d/%d" % full, yielded()[0], chosen)

    # Admission pipeline
    a = admission(EXAMPLES["admission"])
    eq("admission example class", a["priority_class"], "P5")
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"]["u_kv"] = 0.876
    scn["request"]["session_turn"] = 2
    scn["request"]["rag_chunk_offsets"] = []
    a = admission(scn)
    eq("P3 ceiling 0.88 (0.876 + 9512/2e6 > 0.88)", (a["priority_class"], a.get("reason"), a["degradations"]["max_tokens"]), ("P3", "kv_ceiling_exceeded", 512))
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.86, "kv_capacity_tokens": 1000000})
    scn["tenant"]["kv_tokens"] = 45000
    eq("free tenant cap 5%", admission(scn)["reason"], "tenant_kv_share_exceeded")
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.86, "kv_capacity_tokens": 1000000})
    scn["request"]["rag_chunk_offsets"] = []
    scn["request"]["session_turn"] = 2
    scn["tenant"]["kv_tokens"] = 40000  # 40000 + 9000 + 512 = 49512 fits in 50000; 1728 state tokens push it over
    eq("tenant cap without state", admission(scn).get("reason") == "tenant_kv_share_exceeded", False)
    scn["params"]["state_kv_tokens"] = 1728
    eq("tenant cap with state", admission(scn)["reason"], "tenant_kv_share_exceeded")
    # Truncation (SI-011, SI-048): P3 at psi 0.90 has a cap of 16384 * (1 - 0.05 / 0.10) = 8192
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.5, "rho_sm_prefill": 0.90})
    scn["rng_u"] = 0.999
    scn["request"].update({"session_turn": 2, "n_total": 30000, "n_hit": 17280, "max_tokens": 256})
    scn["request"]["rag_chunk_offsets"] = [[24000, 29000], [1000, 4000]]
    d = admission(scn)["degradations"]  # [1000, 4000) is cached, so only the other chunk goes: 12720 - 5000
    eq("cached chunk kept", (d["dropped_chunks"], d["n_total"], d["n_hit"]), ([[24000, 29000]], 25000.0, 17280.0))
    scn["request"]["rag_chunk_offsets"] = [[17000, 29000]]  # partly cached: the hit falls to 29 * 576 = 16704
    d = admission(scn)["degradations"]
    eq("cut at a block boundary", (d["n_total"], d["n_hit"]), (18000.0, 16704.0))
    scn["request"]["rag_chunk_offsets"] = [[0, 30000]]
    eq("prompt never emptied", admission(scn)["degradations"]["dropped_chunks"], [])
    # Decode-bound high-output shed comes after the tenant cap (SI-014)
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.5, "rho_sm_prefill": 0.5, "rho_hbm_decode": 0.94})
    scn["request"].update({"session_turn": 2, "max_tokens": 2049})
    eq("decode-bound high output", admission(scn)["reason"], "shed_pressure")
    scn["tenant"]["kv_tokens"] = 100000  # the whole 5% of 2,000,000
    eq("tenant cap before phase-split", admission(scn)["reason"], "tenant_kv_share_exceeded")
    scn["cluster"]["tenant_kv_capacity_tokens"] = 4000000  # one more decode node, DRAINING
    eq("draining node keeps the tenant under its cap", admission(scn)["reason"], "shed_pressure")
    # Prefill-bound: P_base of P3 is 1, so only the exemptions let a turn through (Part 3 §3.4)
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.5, "rho_sm_prefill": 0.94, "rho_hbm_decode": 0.5})
    scn["rng_u"] = 0.0
    scn["request"].update({"session_turn": 2, "n_total": 20000, "n_hit": 14976, "max_tokens": 100, "rag_chunk_offsets": []})
    eq("cache-warm turn skips WRED", admission(scn)["admit"], True)  # H = 0.7488
    scn["request"]["n_hit"] = 13824  # H = 0.6912
    eq("cold turn is shed", admission(scn)["reason"], "shed_pressure")
    scn["request"].update({"n_total": 400, "n_hit": 0, "max_tokens": 400})
    eq("decode-heavy turn skips WRED", admission(scn)["admit"], True)
    scn["request"]["max_tokens"] = 399
    eq("not decode-heavy", admission(scn)["reason"], "shed_pressure")
    scn["request"].update({"max_tokens": 400, "is_rag": False, "rag_tokens": 0})
    eq("the exemption does not depend on RAG", admission(scn)["admit"], True)
    scn["request"]["tier"] = "paid"
    scn["cluster"]["rho_sm_prefill"] = 0.98  # P0: P_base = 2/3
    eq("only Free turns are exempt", admission(scn)["reason"], "shed_pressure")
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["request"].update({"session_turn": 2, "session_known": False})
    eq("unknown session is turn 1", admission(scn)["priority_class"], "P5")
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.5, "rho_sm_prefill": 0.5})
    eq("P5 under its ceiling", admission(scn)["admit"], True)
    scn["cluster"]["pending_kv_tokens"] = 640000  # 0.5 + 0.32 is the whole ceiling of 0.82
    eq("pending requests count", admission(scn)["reason"], "kv_ceiling_exceeded")
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"].update({"u_kv": 0.5, "rho_sm_prefill": 0.5, "kv_capacity_tokens": 0, "available_kv_tokens": 0})
    eq("no WARM decode node", admission(scn)["admit"], True)
    scn = json.loads(json.dumps(EXAMPLES["admission"]))
    scn["cluster"]["available_kv_tokens"] = 1000
    eq("turn-1 trajectory gate", admission(scn)["reason"], "shed_turn1_gate")

    # Classifier & scaling
    c = classify(EXAMPLES["classify"])["nodes"]
    eq("classify decode dram", c[0]["bottleneck"], "decode_hbm_bandwidth")
    eq("classify policy", c[1]["bottleneck"], "policy_slo_or_fairness")
    eq("theoretical max", c[0]["theoretical_max_concurrency"], 66)
    eq("theoretical max floor 256", c[1]["theoretical_max_concurrency"], 1562)
    s = scaling(EXAMPLES["scaling"])
    close("prefill pressure", s["prefill_pressure"], 1.03)
    close("decode pressure", s["decode_pressure"], 0.85)
    close("gain prefill", s["marginal_slo_gain_ms"]["prefill"], 50.0)
    eq("scale target", s["target"], "scale_prefill")
    close("retention", retention(EXAMPLES["retention"])["retention_score"], 3.0 + math.log1p(5000) + 1.2 - 1.0)

    if failures:
        print("selftest FAILED:\n  " + "\n  ".join(failures))
        return 1
    print("selftest OK (%s)" % "WRED, priority classes, placement terms, recurrent state, OOM barrier, pool lookup, delta transfer, fast-lane, admission gates, classifier, scaling, retention")
    return 0


# --------------------------------------------------------------------------- CLI


def load_input(path: Optional[str]) -> Dict[str, Any]:
    if path and path != "-":
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    return json.load(sys.stdin)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("placement", "admission", "classify", "scaling", "retention"):
        sp = sub.add_parser(name)
        sp.add_argument("--input", "-i", default="-")
    w = sub.add_parser("wred")
    w.add_argument("--class", dest="pclass", required=True, choices=PRIORITY_CLASSES)
    w.add_argument("--psi", type=float, required=True)
    w.add_argument("--n-compute", type=float, required=True)
    ex = sub.add_parser("example")
    ex.add_argument("kind", choices=sorted(EXAMPLES))
    sub.add_parser("selftest")
    args = ap.parse_args(argv)

    if args.cmd == "selftest":
        return selftest()
    if args.cmd == "example":
        print(json.dumps(EXAMPLES[args.kind], indent=2))
        return 0
    if args.cmd == "wred":
        print(json.dumps(fmt(wred_p_shed(args.pclass, args.psi, args.n_compute)), indent=2))
        return 0
    fn = {"placement": placement, "admission": admission, "classify": classify, "scaling": scaling, "retention": retention}[args.cmd]
    print(json.dumps(fmt(fn(load_input(args.input))), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
