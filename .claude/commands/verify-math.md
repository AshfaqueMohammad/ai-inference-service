---
description: Independently verify placement, admission, classifier, or scaling math against CLAUDE.md equations using the spec oracle, and add regression tests.
argument-hint: "<place|admit|classify|scaling|retention|wred|all> [scenario notes]"
---

Verify the math for: $ARGUMENTS

1. Run `python .claude/skills/spec-oracle/scripts/spec_oracle.py selftest` to make sure the oracle itself is healthy.
2. Delegate to the `placement-math-verifier` subagent with the target, the relevant CLAUDE.md equations, and any scenario notes from the user. It writes tests only under `control_plane/tests/` and never edits production code.
3. Show its check table (equation, scenario, expected, actual, pass/fail) and the defect list. For each defect, offer to route the fix to the builder via `/implement`.
4. If the module does not exist yet, produce the expected-value table from the oracle instead, so tests can be written first.
