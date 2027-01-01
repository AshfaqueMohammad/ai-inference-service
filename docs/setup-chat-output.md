The `.claude` directory is finished and validated. It has 15 skills, 10 subagents, 13 slash commands, 6 rules, 5 safety/quality hooks, and a permissions file. I didn't touch `CLAUDE.md` or use anything from sibling folders. The project root contains only `CLAUDE.md` and `.claude/`.

## What's in `.claude/`

| Area | Contents |
|---|---|
| `settings.json` | Read-only and lint/test commands run without prompting. Cluster changes, `terraform apply`/`destroy`, Redis writes, and `git push` always ask first. Reading `.env`, tfstate, tfvars, kubeconfig and SSH keys is blocked. Hooks are wired here. |
| `hooks/` | **guard_bash** blocks dangerous infra commands (e.g. `-auto-approve`, `FLUSHALL`, deleting namespaces, printing secrets, changes to prod contexts) and catches them inside nested shells too. **scan_secrets** stops API keys or tokens being written into files. **post_edit_check** formats and lints edited files, validates YAML/manifests, and runs the metrics check. **stop_test_gate** runs the unit tests for any control-plane code edited in the session. **session_context** shows build progress at startup. |
| `rules/` | One always-on rule: copy CLAUDE.md numbers and names exactly, and record ambiguous points as "spec interpretation" (SI) entries. Five rules that apply only under their own folders: Python, tests, k8s, terraform, observability. |
| `skills/` (core) | Architecture map plus 29 default readings of ambiguous spec points; placement math; admission math; KV-cache lifecycle; deterministic testing. |
| `skills/` (tools) | **spec-oracle** computes expected numbers straight from the CLAUDE.md equations. **observability-contract** holds all 32 metrics and the 4 alerts as a catalog, plus a checker for code and manifests. |
| `skills/` (stack) | vLLM + Mooncake, k8s GPU manifests, Envoy AI Gateway, Ray/KubeRay, Redis (with tested Lua scripts), Lambda Terraform. |
| `skills/` (ops) | Incident runbooks (the 4 alerts plus 3 common symptoms) with `promql.py`, a read-only Prometheus query tool; load testing and tuning. |
| `agents/` | Builders: control-plane, KV-cache lifecycle, observability, GPU platform, Terraform. Checkers: placement-math verifier, test engineer, read-only spec reviewer. Ops: SRE responder (keeps project memory), capacity analyst. |
| `commands/` | `/scaffold`, `/implement <capability>`, `/verify`, `/spec-check`, `/verify-math`, `/add-metric`, `/k8s-validate`, `/tf-plan`, `/deploy`, `/cluster-status`, `/promql`, `/triage`, `/load-test`. You can only start `/deploy` and `/load-test` yourself; Claude can't trigger them. |

**Getting started:** open Claude Code in this folder, run `/scaffold`, then work through `/implement guard`, `/implement admit`, and so on, in CLAUDE.md's order (control plane, then k8s, then terraform). `/verify` runs before anything counts as done. The 11 background-knowledge skills are hidden from the `/` menu but still load automatically when relevant.

## Problems found in CLAUDE.md
The skills handle each of these and the SI log records them; CLAUDE.md itself is unchanged:
- **GPU resource name:** `https://nvidia.com` should be `nvidia.com/gpu`.
- **Old vLLM metric names:** current vLLM exports `kv_cache_usage_perc` and `inter_token_latency_seconds` instead of `gpu_cache_usage_perc` and `time_per_output_token_seconds`. The checker warns when the old names appear.
- **Mooncake daemon:** the process listening on 50051 is `mooncake_master`, not `mooncaked`.
- **Terraform provider:** I checked `elct9620/lambdalabs` 0.8.2 against the registry. It has no `user_data`, and firewall rules can only be read, not created. So the `cloud-init/` scripts run over SSH, and ports 6443/443 have to be opened in the Lambda console.
- **InfiniBand:** it's typical of 1-Click Clusters, but on-demand instances are likely Ethernet-only. Mooncake then falls back to TCP, and the RDMA resource request has to be optional.

## Verification
- **Hooks:** 17 new guard cases and the full earlier suite pass, and the post-edit hook passes all 44 `.claude` markdown files.
- **Redis Lua scripts:** 12/12 checks pass on `fakeredis`.
- **`promql.py`:** tested against a mock Prometheus server.
- **Spec oracle:** self-test passes.
- **Metrics checker:** accepts the ready-to-paste alert rules, and skips cleanly on the still-empty repo.
- **Cross-references:** every agent→skill link, slash-command reference, runbook path and metric name resolves.
- **Not run:** ruff, mypy, pytest, terraform, kubectl, kubeconform and promtool aren't installed on this machine. The hooks report missing tools instead of failing.

## Before you use it
The hooks need Git Bash and Python 3.8+ on `PATH`. After `/scaffold`, install the dev dependencies so the test and lint gates actually run.

## Optional next steps
- **Shorten `CLAUDE.md`:** it's about 10k tokens loaded every session, and much of its detail is now in the skills.
- **Add MCP servers:** Prometheus, Grafana and Kubernetes servers would give `/triage` and `/cluster-status` direct access.