#!/usr/bin/env python3
"""SessionStart hook: print a short, factual project snapshot as session context.

Covers layout progress against the CLAUDE.md repository structure, recorded
spec interpretations, git state, the active kube context (and whether the guard
hook treats it as protected), Prometheus reachability config, and which CLI
tools are installed. Everything here is cheap; slow probes have 3s timeouts.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from typing import List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hooklib import project_dir, read_event  # noqa: E402

REQUIRED_PATHS = [
    "control_plane/main.py",
    "control_plane/config.py",
    "control_plane/models.py",
    "control_plane/telemetry/collector.py",
    "control_plane/telemetry/ewma.py",
    "control_plane/telemetry/metrics.py",
    "control_plane/telemetry/token_tracker.py",
    "control_plane/capabilities/guard.py",
    "control_plane/capabilities/admit.py",
    "control_plane/capabilities/place.py",
    "control_plane/capabilities/queue.py",
    "control_plane/capabilities/hop.py",
    "control_plane/capabilities/warm.py",
    "control_plane/capabilities/lifecycle.py",
    "control_plane/tests/test_placement.py",
    "control_plane/tests/test_admit.py",
    "control_plane/tests/test_telemetry.py",
    "pyproject.toml",
    "fakes/vllm_worker/",
    "fakes/mooncake/",
    "fakes/dcgm/",
    "fakes/gateway/",
    "fakes/scenarios/",
    "fakes/tests/",
    "fakes/Dockerfile",
    "control_plane/tests/integration/",
    "tools/loadgen.py",
    "dev/docker-compose.yaml",
    "k8s/namespaces.yaml",
    "k8s/dcgm-exporter.yaml",
    "k8s/mooncake-store.yaml",
    "k8s/vllm-prefill.yaml",
    "k8s/vllm-decode.yaml",
    "k8s/control-plane.yaml",
    "k8s/monitoring.yaml",
    "k8s/overlays/dev-fake/kustomization.yaml",
    "terraform/main.tf",
    "terraform/variables.tf",
    "terraform/outputs.tf",
    "terraform/cloud-init/",
]
TOOLS = ["ruff", "mypy", "pytest", "docker", "kind", "terraform", "kubectl", "helm", "kubeconform", "promtool"]


def probe(cmd: List[str], cwd: str) -> Optional[str]:
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe] + cmd[1:], capture_output=True, text=True, timeout=3, cwd=cwd)
        return out.stdout.strip() if out.returncode == 0 else None
    except Exception:
        return None


def main() -> int:
    event = read_event()
    root = project_dir(event)
    lines: List[str] = ["Project snapshot (.claude/hooks/session_context.py):"]

    missing = [p for p in REQUIRED_PATHS if not os.path.exists(os.path.join(root, p))]
    done = len(REQUIRED_PATHS) - len(missing)
    lines.append("- Layout: %d/%d CLAUDE.md paths exist." % (done, len(REQUIRED_PATHS)))
    if missing:
        area = missing[0].split("/", 1)[0]
        lines.append("  Missing (first 12): " + ", ".join(missing[:12]))
        if done == 0:
            lines.append("  Nothing scaffolded yet: run /setup-dev, then /scaffold (execution order control_plane -> fakes/dev -> k8s -> terraform).")
        else:
            lines.append("  Next area per execution order: %s." % area)

    interp = os.path.join(root, "docs", "spec-interpretations.md")
    if os.path.isfile(interp):
        try:
            with open(interp, "r", encoding="utf-8") as fh:
                n = len(re.findall(r"^### SI-\d+", fh.read(), re.M))
            lines.append("- Spec interpretations recorded: %d (docs/spec-interpretations.md; read before changing formulas)." % n)
        except Exception:
            pass
    else:
        lines.append("- docs/spec-interpretations.md not created yet (/scaffold seeds it).")

    branch = probe(["git", "rev-parse", "--abbrev-ref", "HEAD"], root)
    if branch:
        status = probe(["git", "status", "--porcelain"], root) or ""
        dirty = len([ln for ln in status.splitlines() if ln.strip()])
        lines.append("- Git: branch `%s`, %d changed file(s)." % (branch, dirty))
    else:
        lines.append("- Git: not a repository (or git missing).")

    kctx = probe(["kubectl", "config", "current-context"], root)
    if kctx:
        pattern = os.environ.get("CP_PROTECTED_KUBE_CONTEXTS") or "prod|production"
        try:
            protected = bool(re.search(pattern, kctx, re.I))
        except re.error:
            protected = False
        lines.append(
            "- kube context: `%s`%s" % (kctx, " (PROTECTED: guard hook blocks mutations)" if protected else "")
        )
    elif shutil.which("kubectl"):
        lines.append("- kube context: none configured.")

    prom = os.environ.get("PROMETHEUS_URL")
    lines.append("- PROMETHEUS_URL: %s" % (prom if prom else "unset (promql.py defaults to http://localhost:9090)"))

    have = [t for t in TOOLS if shutil.which(t)]
    lack = [t for t in TOOLS if t not in have]
    lines.append("- CLI tools present: %s; missing: %s" % (", ".join(have) or "none", ", ".join(lack) or "none"))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        sys.exit(0)
