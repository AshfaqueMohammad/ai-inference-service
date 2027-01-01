---
description: Set up or check the local development environment - Python venv with the dev and fakes extras, a Tier 0/1 test run, and the tools each test tier needs (Docker, kind, kubectl, helm, promtool, terraform, kubeconform). Reports what is missing; never installs system software without asking.
argument-hint: "[check|install]"
---

Set up the hardware-free development environment (CLAUDE.md Part 4 §1). Arguments: $ARGUMENTS (default `check`). Load the fake-stack skill first.

1. Report the OS and shell, the Python version (needs 3.11+), whether `.venv` exists, and whether `uv` is available.
2. **check** (default): probe each tool and show a table (tier, tool, version or "missing", what it is needed for, install hint for this OS):
   - Tier 0–1: Python venv, `pytest`, `ruff`, `mypy` (from the venv).
   - Tier 2: `docker version`, `docker compose version`, and whether the Docker daemon answers (`docker info`).
   - Tier 3: `kind version`, `kubectl version --client`, `helm version --short`, `kubeconform -v`.
   - Alert tests and IaC: `promtool --version`, `terraform version` (needs ≥ 1.7 for `mock_provider`).
   No GPU, NVIDIA driver or CUDA is needed below Tier 4; say so if `nvidia-smi` is absent.
3. **install**: if `pyproject.toml` is missing, stop and suggest `/scaffold`. Otherwise create the venv and install the project with `uv sync --extra dev --extra fakes` (or `python -m venv .venv` then `pip install -e ".[dev,fakes]"`). For missing system tools, print the install command for this OS (winget on Windows, brew on macOS, the distro package manager or release binary on Linux) and ask before running any of them. Pin versions where the fake-stack references say `<pinned>`.
4. Run `python -m pytest` (Tier 0 + Tier 1 under the default markers) and report the result, or "no tests yet".
5. Windows specifics: activate with `.venv\Scripts\Activate.ps1`; Docker Desktop must use the WSL 2 backend; use `curl.exe` rather than the PowerShell `curl` alias; `aigw` runs only through its container image.
6. End with the next step: `/scaffold` if the skeleton is missing, `/implement fakes` if `fakes/` is empty, otherwise `/dev-stack up compose`.
