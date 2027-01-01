# Spec fidelity (always on)

CLAUDE.md is the contract for this repository. Treat its numbers and names as requirements, not suggestions.

## Copy, don't paraphrase
- Metric names, label names, label values, histogram buckets, thresholds, weights, HTTP status codes, header names, alert names, alert expressions, and `for:` durations are copied **verbatim** from CLAUDE.md. `.claude/skills/observability-contract/metrics_catalog.json` mirrors them in machine-readable form; `check_contract.py` enforces it.
- Every numeric constant from the spec (KV ceilings, WRED Ψmin/Ψmax/γ, θ_free/θ_paid, 0.92/0.96 OOM limits, 2000 ms aging, 4096 DRR quantum, 512-token clamps, 60 s pin TTL, 10 s advisor period, …) lives in `control_plane/config.py` exactly once, with a `description=` that cites the CLAUDE.md section. Capabilities import it; they never inline literals.

## When the spec is ambiguous or wrong
- Ambiguity (units, which pool's U_KV, ordering of admission checks, …): pick the default documented in `.claude/skills/control-plane-architecture/reference/spec-interpretations.md`, then record the decision as a new `### SI-NNN` entry in `docs/spec-interpretations.md` (create it via `/scaffold` if missing). Reference the SI id in a code comment only where the code would otherwise look like it contradicts the spec.
- If CLAUDE.md conflicts with verified upstream facts (a flag, metric, resource, daemon or provider argument that does not exist in `vllm/vllm:v0.34.0` or the pinned version of another component), stop and tell the user, cite the source you checked, and propose the CLAUDE.md edit. Never work around it silently and never edit CLAUDE.md without approval.
- Changing a spec value requires the user's explicit approval **and** a matching CLAUDE.md edit in the same change. Edits to CLAUDE.md always prompt.

## Order of work
1. `control_plane/` with deterministic tests → 2. `k8s/` → 3. `terraform/` (CLAUDE.md "Coding Standards & Execution Order").
- Envoy AI Gateway, Ray/KubeRay and Redis are integrated through their skills. The Python control plane remains the **single routing authority** for (Prefill, Decode) placement; the gateway authenticates, stamps tenant/tier headers and does coarse token budgets; Ray never runs a competing router.
- Build with `/implement <capability>`, which delegates to the specialist subagents in `.claude/agents/` and then to the verifiers (`placement-math-verifier`, `spec-conformance-reviewer`). For one-off reviews use `/spec-check` and `/verify-math`; for running clusters use `/cluster-status`, `/promql`, and `/triage` (all read-only until the user approves a change).

## Done means verified
- Run `/verify` (ruff, mypy --strict, pytest, observability contract) before declaring work complete or committing. Report anything you could not run.
- Never weaken a test or a threshold to make it pass. If a test encodes a spec value you believe is wrong, stop and ask.
