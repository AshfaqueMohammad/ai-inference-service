#!/usr/bin/env bash
# PostToolUse(Edit|Write): format the file Claude just wrote, when a formatter applies.
# Never blocks and stays quiet; a missing formatter is simply skipped.

f=$(jq -r '.tool_input.file_path // empty' 2>/dev/null)
[ -n "$f" ] && [ -f "$f" ] || exit 0

case "$f" in
  *.py)
    # Prefer the ruff pinned by the nearest uv project, so the hook and CI agree.
    d=$(dirname "$f")
    while [ "$d" != "/" ] && [ "$d" != "." ] && [ ! -f "$d/pyproject.toml" ]; do d=$(dirname "$d"); done
    if [ -f "$d/pyproject.toml" ] && grep -q ruff "$d/pyproject.toml" && command -v uv >/dev/null 2>&1; then
      uv run --quiet --project "$d" ruff format --quiet "$f" >/dev/null 2>&1
    elif command -v ruff >/dev/null 2>&1; then
      ruff format --quiet "$f" >/dev/null 2>&1
    fi
    ;;
  *.tf | *.tfvars)
    command -v terraform >/dev/null 2>&1 && terraform fmt "$f" >/dev/null 2>&1
    ;;
esac
exit 0
