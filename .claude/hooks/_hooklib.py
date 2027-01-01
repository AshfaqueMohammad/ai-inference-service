"""Shared helpers for this project's Claude Code hook scripts.

Stdlib only and Python 3.8+ compatible: hooks run under whatever interpreter is
first on PATH, before the project virtualenv necessarily exists.
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from typing import Any, Dict, List


def _force_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


_force_utf8_streams()


def read_event() -> Dict[str, Any]:
    try:
        raw = sys.stdin.buffer.read().decode("utf-8", errors="replace")
        data = json.loads(raw) if raw.strip() else {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def project_dir(event: Dict[str, Any]) -> str:
    root = os.environ.get("CLAUDE_PROJECT_DIR") or event.get("cwd") or os.getcwd()
    return os.path.abspath(str(root))


def rel_to_project(path: str, root: str) -> str:
    try:
        rel = os.path.relpath(os.path.abspath(path), root)
    except ValueError:
        return path.replace("\\", "/")
    return rel.replace("\\", "/")


def emit_pretool_decision(decision: str, reason: str) -> None:
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": decision,
                    "permissionDecisionReason": reason,
                }
            }
        )
    )


def _state_path(event: Dict[str, Any]) -> str:
    sid = re.sub(r"[^A-Za-z0-9_.-]", "_", str(event.get("session_id") or "nosession"))[:80]
    return os.path.join(tempfile.gettempdir(), "claude-cp-%s.json" % sid)


def load_state(event: Dict[str, Any]) -> Dict[str, Any]:
    try:
        with open(_state_path(event), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(event: Dict[str, Any], state: Dict[str, Any]) -> None:
    try:
        with open(_state_path(event), "w", encoding="utf-8") as fh:
            json.dump(state, fh)
    except Exception:
        pass


def clear_state(event: Dict[str, Any]) -> None:
    try:
        os.remove(_state_path(event))
    except Exception:
        pass


def tail_lines(text: str, n: int) -> str:
    lines: List[str] = text.strip().splitlines()
    return "\n".join(lines[-n:])
