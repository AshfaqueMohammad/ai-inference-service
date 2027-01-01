---
description: Run the project's quality gates - ruff, ruff format check, mypy strict, pytest, and the observability contract (plus terraform/k8s checks when those directories exist). Run before declaring work complete and before every commit.
argument-hint: "[strict] [quick]"
---

Run the verification gates and report results as a table (gate, command, result, key output). Arguments: $ARGUMENTS
- `strict`: run the contract checker with `--strict` (all metrics, alerts, and manifests must exist).
- `quick`: only ruff and the tests for files changed since `HEAD`.

Use `uv run <tool>` when `uv.lock` exists, otherwise `python -m <tool>` (the project's virtualenv must be active). If a tool is not installed, mark the gate "not run" with the install hint; do not silently skip it.

1. `ruff check` and `ruff format --check` on `control_plane`, plus `fakes` and `tools` when they exist
2. `mypy control_plane` (strict mode comes from pyproject); also `mypy fakes` when it exists
3. `pytest -q -p no:cacheprovider` (testpaths and the default `-m "not stack and not kind"` come from pyproject: Tier 0 unit + Tier 1 integration, no Docker needed)
4. `python .claude/skills/observability-contract/scripts/check_contract.py --allow-missing` (or `--strict` when requested); this includes the `fakes` section (fake metric surface, fake images outside the dev overlay). Treat drift error codes as failures; `missing_*` are failures only in strict mode.
5. If `terraform/` exists: `terraform -chdir=terraform fmt -check -recursive` and `terraform -chdir=terraform validate` (after `init -backend=false` if needed). Run `terraform -chdir=terraform test` only when every `*.tftest.hcl` declares `mock_provider "lambdalabs"`; otherwise mark it "not run" (an unmocked test run would create real instances).
6. If `k8s/` exists and `kubeconform` is installed: `kubeconform -strict -summary -ignore-missing-schemas -ignore-filename-pattern 'overlays/' k8s/`, and if `k8s/overlays/dev-fake` exists, `kubectl kustomize k8s/overlays/dev-fake | kubeconform -strict -summary -ignore-missing-schemas`. If `promtool` is installed, extract the PrometheusRule `spec` from `k8s/monitoring.yaml` to a temp file and run `promtool check rules` on it, and run `promtool test rules dev/prometheus/tests/*.yaml` when those tests exist.
7. If `dev/docker-compose.yaml` exists and Docker is installed: `docker compose -f dev/docker-compose.yaml config -q`. The stack itself is not started; `python -m pytest -m stack` runs only when the user asks and the stack is up.

Fix nothing automatically except `ruff check --fix`/`ruff format` when the user asked to fix. On failure, show the first relevant error for each gate and stop short of claiming success.
