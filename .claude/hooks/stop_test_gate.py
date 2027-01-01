#!/usr/bin/env python3
"""Stop hook: keep Claude working until the Tier 0/1 tests for edited code pass.

Runs only when this session edited control_plane/**.py or fakes/**.py (recorded by
post_edit_check.py). control_plane edits run control_plane/tests; fakes edits run
fakes/tests plus control_plane/tests/integration (Tier 1 uses the fakes). Tests
marked `stack` or `kind` are deselected (they need a running stack). Skips when
pytest is not installed or nothing is collected. Never re-blocks while
`stop_hook_active`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hooklib import clear_state, load_state, project_dir, read_event, tail_lines  # noqa: E402

PYTEST_TIMEOUT_SEC = 240


def find_python(root: str) -> str:
    for cand in (
        os.path.join(root, ".venv", "Scripts", "python.exe"),
        os.path.join(root, ".venv", "bin", "python"),
    ):
        if os.path.isfile(cand):
            return cand
    return sys.executable


def test_targets(root: str, edited: List[str]) -> List[str]:
    def exists(rel: str) -> bool:
        return os.path.isdir(os.path.join(root, *rel.split("/")))

    targets: List[str] = []
    if any(p.startswith("control_plane/") for p in edited) and exists("control_plane/tests"):
        targets.append("control_plane/tests")
    if any(p.startswith("fakes/") for p in edited):
        if exists("fakes/tests"):
            targets.append("fakes/tests")
        if "control_plane/tests" not in targets and exists("control_plane/tests/integration"):
            targets.append("control_plane/tests/integration")
    return targets


def main() -> int:
    event = read_event()
    if event.get("stop_hook_active"):
        return 0
    edited: List[str] = list(load_state(event).get("edited") or [])
    if not edited:
        return 0
    root = project_dir(event)
    targets = test_targets(root, edited)
    if not targets:
        return 0
    py = find_python(root)
    try:
        probe = subprocess.run([py, "-c", "import pytest"], capture_output=True, text=True, timeout=30, cwd=root)
    except Exception:
        return 0
    if probe.returncode != 0:
        return 0

    cmd = [py, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", "-m", "not stack and not kind"] + targets
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=PYTEST_TIMEOUT_SEC, cwd=root)
    except subprocess.TimeoutExpired:
        print(json.dumps({"systemMessage": "stop_test_gate: %s exceeded %ds; not blocking. Check for a hanging async test or a wall-clock sleep in a fake." % (" ".join(targets), PYTEST_TIMEOUT_SEC)}))
        return 0

    if res.returncode in (0, 5):
        clear_state(event)
        return 0

    shown = ", ".join(edited[:6]) + (" ..." if len(edited) > 6 else "")
    reason = (
        "Tests fail after this session's edits to %s. Fix the code (or the test, if the test itself "
        "is wrong). If a failing test encodes a CLAUDE.md value you believe is wrong, stop and ask the "
        "user instead of changing it. If a fake disagrees with verified vLLM v0.34.0 behavior, fix the "
        "fake, not the control plane.\n\n$ %s\n%s"
        % (shown, " ".join(cmd[1:]), tail_lines(res.stdout + "\n" + res.stderr, 40))
    )
    print(json.dumps({"decision": "block", "reason": reason}))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.stderr.write("stop_test_gate.py internal error (not blocking): %r\n" % (exc,))
        sys.exit(0)
