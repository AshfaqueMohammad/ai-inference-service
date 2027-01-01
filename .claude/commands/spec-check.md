---
description: Review code or manifests against CLAUDE.md with the read-only spec-conformance-reviewer and the observability contract checker.
argument-hint: "[path|module|'staged'|'diff'] (default: uncommitted changes)"
---

Check conformance with CLAUDE.md for: $ARGUMENTS

1. Determine scope: a path or module name if given; `staged` means `git diff --staged`; otherwise uncommitted changes (`git diff` plus untracked files under `control_plane/`, `k8s/`, `terraform/`). If there are no changes, review the whole of `control_plane/`.
2. Run `python .claude/skills/observability-contract/scripts/check_contract.py --allow-missing` and keep the output.
3. Delegate to the `spec-conformance-reviewer` subagent with the scope, the checker output, and any SI entries relevant to the files.
4. Present its findings grouped by severity with `file:line` and the CLAUDE.md passage. Do not fix anything unless the user asks; offer to route fixes through `/implement`.
