#!/usr/bin/env python3
"""PostToolUse(Edit|Write|MultiEdit): format and validate the file that was just edited.

- *.py: ruff format + ruff check --fix (falls back to py_compile); control_plane/ and fakes/
  paths are recorded so the Stop hook runs their tests for this session.
- *.yaml/*.yml: parse (PyYAML if installed); under k8s/ also flag unpinned images,
  vLLM images other than vllm/vllm:v0.34.0 or vllm/vllm-openai:v0.34.0 (CLAUDE.md Part 2 §3),
  fake/reference images outside k8s/overlays/dev-fake/ (CLAUDE.md Part 4 §5)
  and the invalid `https://nvidia.com` GPU resource name (use nvidia.com/gpu).
- metrics.py / token_tracker.py / k8s/monitoring.yaml: observability contract drift check.
- *.json: parse.  *.tf: terraform fmt.  .claude/**/*.md: frontmatter shape.

Problems are written to stderr with exit code 2 so Claude sees and fixes them.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _hooklib import load_state, project_dir, read_event, rel_to_project, save_state, tail_lines  # noqa: E402

CONTRACT_TRIGGERS = (
    "control_plane/telemetry/metrics.py",
    "control_plane/telemetry/token_tracker.py",
    "k8s/monitoring.yaml",
)


def run(cmd: List[str], cwd: str, timeout: int = 40) -> "subprocess.CompletedProcess[str]":
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)


def ruff_cmd(root: str) -> Optional[List[str]]:
    for cand in (
        os.path.join(root, ".venv", "Scripts", "ruff.exe"),
        os.path.join(root, ".venv", "bin", "ruff"),
    ):
        if os.path.isfile(cand):
            return [cand]
    exe = shutil.which("ruff")
    if exe:
        return [exe]
    try:
        import importlib.util

        if importlib.util.find_spec("ruff") is not None:
            return [sys.executable, "-m", "ruff"]
    except Exception:
        pass
    return None


def check_python(path: str, rel: str, root: str) -> List[str]:
    problems: List[str] = []
    ruff = ruff_cmd(root) if not rel.startswith(".claude/") else None
    if ruff:
        try:
            run(ruff + ["check", "--fix", "--quiet", path], root)
            run(ruff + ["format", "--quiet", path], root)
            res = run(ruff + ["check", "--quiet", "--output-format", "concise", path], root)
            if res.returncode != 0:
                out = (res.stdout + res.stderr).strip()
                if out:
                    problems.append("ruff check reported issues:\n" + tail_lines(out, 30))
            return problems
        except Exception:
            pass
    try:
        with open(path, "r", encoding="utf-8") as fh:
            compile(fh.read(), path, "exec")
    except SyntaxError as exc:
        problems.append("Python syntax error at line %s: %s" % (exc.lineno, exc.msg))
    except Exception:
        pass
    return problems


IMAGE_RE = re.compile(r"^\s*-?\s*image:\s*[\"']?([^\"'\s#]+)")
VLLM_IMAGE_RE = re.compile(r"^(?:docker\.io/)?vllm/vllm(?:-openai)?(?=[:@]|$)")
VLLM_IMAGES = ("vllm/vllm:v0.34.0", "vllm/vllm-openai:v0.34.0")
VLLM_DIGEST = "sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
DEV_OVERLAY = "k8s/overlays/dev-fake/"
FAKE_IMAGE_PATTERNS = ("llm-cp-fakes", "llm-d-inference-sim", "vllm/vllm-openai-cpu", "ai-gateway-testupstream")


def fake_image_patterns(root: str) -> List[str]:
    catalog = os.path.join(root, ".claude", "skills", "observability-contract", "metrics_catalog.json")
    try:
        with open(catalog, "r", encoding="utf-8") as fh:
            patterns = json.load(fh)["fake_stack"]["fake_image_patterns"]
        if isinstance(patterns, list) and patterns:
            return [str(p) for p in patterns]
    except Exception:
        pass
    return list(FAKE_IMAGE_PATTERNS)


def check_k8s_text(text: str, rel: str = "", fake_patterns: Optional[List[str]] = None) -> List[str]:
    problems: List[str] = []
    fakes_allowed = rel.startswith(DEV_OVERLAY)
    for lineno, line in enumerate(text.splitlines(), 1):
        if not fakes_allowed and not line.lstrip().startswith("#"):
            for pattern in fake_patterns or FAKE_IMAGE_PATTERNS:
                if pattern in line:
                    problems.append(
                        "line %d: `%s` is a fake/reference image; it belongs only in %s, fakes/, dev/ "
                        "and tests, never in base k8s/ manifests (CLAUDE.md Part 4 §5)." % (lineno, pattern, DEV_OVERLAY.rstrip("/"))
                    )
        m = IMAGE_RE.match(line)
        if m:
            image = m.group(1)
            last = image.rsplit("/", 1)[-1]
            if "{{" in image or "$" in image or "@sha256:" in image:
                pass
            elif ":" not in last:
                problems.append("line %d: image `%s` has no tag; pin a version or digest." % (lineno, image))
            elif last.endswith(":latest"):
                problems.append("line %d: image `%s` uses :latest; pin a version or digest." % (lineno, image))
            if VLLM_IMAGE_RE.match(image):
                name, _, digest = image.partition("@")
                if name.replace("docker.io/", "", 1) not in VLLM_IMAGES or (digest and digest != VLLM_DIGEST):
                    problems.append(
                        "line %d: vLLM image `%s`; CLAUDE.md Part 2 §3 requires `%s` or `%s` (optionally `@%s`)."
                        % (lineno, image, VLLM_IMAGES[0], VLLM_IMAGES[1], VLLM_DIGEST)
                    )
        if re.search(r"https://nvidia\.com(?!/)", line):
            problems.append(
                "line %d: `https://nvidia.com` is not a valid resource name; the GPU extended "
                "resource is `nvidia.com/gpu` (CLAUDE.md Part 2 §3)." % lineno
            )
    return problems


def check_yaml(path: str, rel: str, root: str) -> List[str]:
    problems: List[str] = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except Exception as exc:
        return ["could not read file: %r" % (exc,)]
    for lineno, line in enumerate(text.splitlines(), 1):
        if re.match(r"^ *\t", line):
            problems.append("line %d: tab indentation is invalid YAML." % lineno)
            break
    if "/templates/" not in "/" + rel:
        try:
            import yaml  # type: ignore[import-untyped]

            try:
                list(yaml.safe_load_all(text))
            except yaml.YAMLError as exc:
                problems.append("YAML parse error: %s" % str(exc).strip())
        except ImportError:
            pass
    if rel.startswith("k8s/"):
        problems.extend(check_k8s_text(text, rel, fake_image_patterns(root)))
    return problems


def check_json(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            json.load(fh)
    except Exception as exc:
        return ["JSON parse error: %s" % exc]
    return []


def check_tf(path: str, root: str) -> List[str]:
    exe = shutil.which("terraform")
    if not exe:
        return []
    try:
        res = run([exe, "fmt", path], root)
        if res.returncode != 0:
            return ["terraform fmt failed (likely HCL syntax error):\n" + tail_lines(res.stderr or res.stdout, 20)]
    except Exception:
        pass
    return []


def parse_frontmatter(text: str) -> Optional[Dict[str, str]]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None
    fields: Dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_-]*):\s*(.*)$", line)
        if m:
            fields[m.group(1)] = m.group(2).strip().strip("\"'")
    return None


def check_claude_md(path: str, rel: str) -> List[str]:
    parts = rel.split("/")
    kind = None
    if len(parts) == 3 and parts[1] == "agents":
        kind = "agent"
    elif len(parts) >= 4 and parts[1] == "skills" and parts[-1] == "SKILL.md":
        kind = "skill"
    elif len(parts) == 3 and parts[1] == "commands":
        kind = "command"
    elif len(parts) == 3 and parts[1] == "rules":
        kind = "rule"
    if kind is None:
        return []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    except Exception:
        return []
    if kind == "rule" and not text.startswith("---"):
        return []
    fm = parse_frontmatter(text)
    if fm is None:
        return ["frontmatter must start with `---` on line 1 and be closed by a second `---` line."]
    problems: List[str] = []
    if kind in ("agent", "skill", "command") and not fm.get("description"):
        problems.append("frontmatter needs a non-empty `description` (Claude uses it to decide when to delegate/load).")
    if kind == "agent":
        name = fm.get("name", "")
        if not name:
            problems.append("agent frontmatter needs `name`.")
        elif not re.match(r"^[a-z0-9][a-z0-9-]*$", name):
            problems.append("agent name `%s` should be lowercase letters, digits and hyphens (no `:`)." % name)
    if kind == "skill":
        name = fm.get("name")
        if name and name != parts[-2]:
            problems.append("skill `name: %s` should match its directory `%s`." % (name, parts[-2]))
        if text.count("\n") > 500:
            problems.append("SKILL.md exceeds 500 lines; move detail into reference files next to it.")
    return problems


def check_contract(root: str) -> List[str]:
    script = os.path.join(root, ".claude", "skills", "observability-contract", "scripts", "check_contract.py")
    if not os.path.isfile(script):
        return []
    try:
        res = run([sys.executable, script, "--root", root, "--json"], root, timeout=40)
        report = json.loads(res.stdout or "{}")
    except Exception:
        return []
    drift = [e for e in report.get("errors", []) if not str(e.get("code", "")).startswith("missing_")]
    if not drift:
        return []
    lines = ["- [%s] %s" % (e.get("code"), e.get("message")) for e in drift[:15]]
    return ["observability contract drift (metrics_catalog.json mirrors CLAUDE.md):\n" + "\n".join(lines)]


def record_edit(event: Dict[str, object], rel: str) -> None:
    state = load_state(event)  # type: ignore[arg-type]
    edited = list(state.get("edited") or [])
    if rel not in edited:
        edited.append(rel)
    state["edited"] = edited
    save_state(event, state)  # type: ignore[arg-type]


def main() -> int:
    event = read_event()
    tool_input = event.get("tool_input") or {}
    if not isinstance(tool_input, dict):
        return 0
    raw = str(tool_input.get("file_path") or "")
    if not raw:
        return 0
    root = project_dir(event)
    path = raw if os.path.isabs(raw) else os.path.join(str(event.get("cwd") or root), raw)
    if not os.path.isfile(path):
        return 0
    rel = rel_to_project(path, root)
    if rel.startswith("../"):
        return 0
    ext = os.path.splitext(path)[1].lower()
    problems: List[str] = []

    if ext == ".py":
        if rel.startswith(("control_plane/", "fakes/")):
            record_edit(event, rel)
        problems += check_python(path, rel, root)
    elif ext in (".yaml", ".yml"):
        problems += check_yaml(path, rel, root)
    elif ext == ".json":
        problems += check_json(path)
    elif ext == ".tf":
        problems += check_tf(path, root)
    elif ext == ".md" and rel.startswith(".claude/"):
        problems += check_claude_md(path, rel)

    if rel in CONTRACT_TRIGGERS:
        problems += check_contract(root)

    if problems:
        sys.stderr.write("post_edit_check found problems in %s:\n%s\n" % (rel, "\n".join("* " + p for p in problems)))
        return 2
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        sys.stderr.write("post_edit_check.py internal error (ignored): %r\n" % (exc,))
        sys.exit(0)
