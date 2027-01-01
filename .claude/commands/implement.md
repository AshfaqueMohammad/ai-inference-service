---
description: Implement one control-plane capability end to end (code, tests, metrics, review) by delegating to the right specialist subagents.
argument-hint: "<guard|admit|place|queue|hop|warm|lifecycle|collector|token-tracker|metrics|main|fakes|dev-stack|integration-tests|k8s|terraform> [notes]"
---

Implement this capability from CLAUDE.md: $ARGUMENTS

If no capability was given, list the candidates with their status (which required files exist, which tests pass) and ask which one to do.

## Routing
| Capability | Builder subagent | Verifier(s) |
|---|---|---|
| guard, queue, warm, main, lifecycle (worker scale, scaling advisor) | control-plane-engineer | test-engineer, spec-conformance-reviewer |
| admit, place | control-plane-engineer | placement-math-verifier, spec-conformance-reviewer |
| hop, lifecycle (preemption guard, TTL/orphan sweeper), collector reverse-sync | kv-cache-lifecycle-engineer | test-engineer, spec-conformance-reviewer |
| collector limiter classifier | control-plane-engineer | placement-math-verifier |
| metrics, token-tracker, monitoring.yaml | observability-engineer | spec-conformance-reviewer |
| fakes (vLLM worker first, then Mooncake, DCGM, gateway shim, scenarios), dev-stack (compose, kind overlay), loadgen | fake-stack-engineer | test-engineer, spec-conformance-reviewer |
| integration-tests (Tier 1) | test-engineer | kv-cache-lifecycle-engineer for hop/reverse-sync cases |
| k8s (other manifests) | gpu-platform-engineer | spec-conformance-reviewer |
| terraform | terraform-lambda-engineer | spec-conformance-reviewer |

## Steps
1. Read the CLAUDE.md section for the capability and confirm prerequisites exist (`/scaffold` done, config/models/metrics present). Respect the execution order: control_plane, then fakes/dev (CLAUDE.md Part 4), then k8s, then terraform.
2. Delegate the build to the builder subagent with: the capability, the exact CLAUDE.md section, files in scope, the user's notes, and "finish with ruff, mypy, pytest, and the contract checker".
3. Delegate verification to the verifier subagents (in parallel when independent). Give the math verifier the list of equations involved.
4. If verifiers report defects, send them back to the builder with the findings; repeat until clean or until a spec question needs the user.
5. Run `/verify` and report: what was built, tests and results, SI entries added, open questions.
