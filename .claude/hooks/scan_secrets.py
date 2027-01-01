#!/usr/bin/env python3
"""PreToolUse(Edit|Write|MultiEdit) secret scanner.

Denies writes that contain vendor-format credentials (private keys, AWS, GitHub,
Hugging Face, Slack, Grafana, OpenAI/Anthropic-style keys, JWTs) and asks before
writing generic high-entropy `*_key/secret/token/password = "..."` literals.
Lambda Cloud API keys, HF tokens and Grafana tokens belong in env vars or
Kubernetes Secrets referenced via secretKeyRef, never in tracked files.
"""

from __future__ import annotations

import math
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hooklib import emit_pretool_decision, project_dir, read_event, rel_to_project  # noqa: E402

VENDOR_PATTERNS: List[Tuple[str, "re.Pattern[str]"]] = [
    ("private key block", re.compile(r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----")),
    ("AWS access key id", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})\b")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("Slack token", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b")),
    ("Grafana service-account token", re.compile(r"\bglsa_[A-Za-z0-9_]{32,}\b")),
    ("OpenAI/Anthropic-style API key", re.compile(r"\bsk-(?:proj-|ant-[a-z0-9]+-)?[A-Za-z0-9_-]{32,}")),
    ("JSON Web Token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
]

ASSIGN_QUOTED = re.compile(
    r"(?i)\b([A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd|credential)[A-Za-z0-9_.-]*)"
    r"[\"']?\s*[:=]\s*[\"']([^\"'\s]{16,})[\"']"
)
ASSIGN_BARE = re.compile(
    r"(?im)^\s*-?\s*([A-Za-z0-9_.-]*(?:api[_-]?key|secret|token|password|passwd)[A-Za-z0-9_.-]*)"
    r"\s*[:=]\s*([A-Za-z0-9+/_.=-]{24,})\s*$"
)
PLACEHOLDER_HINTS = (
    "example", "changeme", "change-me", "change_me", "dummy", "fake", "test", "sample",
    "xxxx", "placeholder", "your", "redacted", "replace", "todo", "${", "{{", "<", ">",
    "%(", "environ", "getenv", "secretkeyref", "valuefrom", "lookup", "var.", "local.",
)
SKIP_SUFFIXES = (".example", ".sample", ".template", ".tmpl", ".dist")


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = float(len(s))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def looks_like_real_secret(value: str, min_entropy: float) -> bool:
    low = value.lower()
    if any(h in low for h in PLACEHOLDER_HINTS):
        return False
    segments = re.split(r"[_.\-]", value)
    if not any(len(s) >= 12 and re.search(r"\d", s) and re.search(r"[A-Za-z]", s) for s in segments):
        return False
    return shannon_entropy(value) >= min_entropy


def collect_new_text(tool: str, tool_input: Dict[str, Any]) -> List[str]:
    if tool == "Write":
        return [str(tool_input.get("content") or "")]
    if tool == "Edit":
        return [str(tool_input.get("new_string") or "")]
    if tool == "MultiEdit":
        return [str(e.get("new_string") or "") for e in (tool_input.get("edits") or []) if isinstance(e, dict)]
    return []


def line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def scan(texts: List[str]) -> Tuple[Optional[str], Optional[str]]:
    """Return (deny_reason, ask_reason)."""
    for t_idx, text in enumerate(texts):
        where = "edit %d, " % (t_idx + 1) if len(texts) > 1 else ""
        for label, pattern in VENDOR_PATTERNS:
            m = pattern.search(text)
            if m and not any(h in m.group(0).lower() for h in ("example", "xxxx", "placeholder")):
                return ("%s at %sline %d of the new text" % (label, where, line_of(text, m.start())), None)
        for regex, min_entropy in ((ASSIGN_QUOTED, 3.5), (ASSIGN_BARE, 4.0)):
            for m in regex.finditer(text):
                if looks_like_real_secret(m.group(2), min_entropy):
                    return (
                        None,
                        "high-entropy literal assigned to `%s` at %sline %d of the new text"
                        % (m.group(1), where, line_of(text, m.start())),
                    )
    return None, None


def main() -> int:
    event = read_event()
    tool = str(event.get("tool_name") or "")
    tool_input = event.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return 0
    path = str(tool_input.get("file_path") or "")
    if path.lower().endswith(SKIP_SUFFIXES):
        return 0
    deny, ask = scan(collect_new_text(tool, tool_input))
    if not deny and not ask:
        return 0
    rel = rel_to_project(path, project_dir(event)) if path else "<unknown file>"
    advice = (
        "Read credentials from env vars (e.g. LAMBDALABS_API_KEY, HF_TOKEN) or a Kubernetes Secret via "
        "secretKeyRef; commit only `.example` files with placeholders."
    )
    if deny:
        emit_pretool_decision("deny", "scan_secrets: possible %s in %s. %s" % (deny, rel, advice))
    else:
        emit_pretool_decision("ask", "scan_secrets: %s in %s. Approve only if it is not a real credential. %s" % (ask, rel, advice))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.stderr.write("scan_secrets.py internal error (allowing write): %r\n" % (exc,))
        sys.exit(0)
