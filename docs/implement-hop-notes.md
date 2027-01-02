the builder is still working on hop.py and its tests, and the two reviews start once it finishes.

Reading the vLLM v0.34.0 and Mooncake v0.3.14 sources turned up three things that affect the design:

- Pinning works differently than planned. Mooncake can't pin a block that is already stored. Checking that a block exists protects it from eviction for 10 seconds, so the control plane will repeat that check until the 60 seconds are over. The spec's wording still holds. The behaviour is described in Mooncake's store design document (https://github.com/kvcache-ai/Mooncake/blob/v0.3.14/docs/source/design/store/mooncake-store.md).
- The first call needs extra settings. If the prefill worker's only output token happens to be a stop token, vLLM discards the cached data that decode needs. The prefill request therefore tells vLLM to ignore stop tokens.
- One sentence in CLAUDE.md is only partly right. Part 4 §3 says decode silently recomputes the prompt when the transfer parameters are wrong. That is true only when a parameter is missing. With a wrong engine ID or an expired transfer, vLLM fails the request by default.

I've recorded the decisions as SI-063 to SI-067 and updated the older entries they change. I haven't touched CLAUDE.md; I'll propose the exact wording for that sentence in the final report.

hop is built, and both reviews' findings are fixed. It can't serve requests yet, because main.py, the block index, the worker registry and the cleanup loop are still stubs. Nothing is committed.

What it does

- Running a request: it calls prefill, checks that the client is still there and has time left, then calls decode and streams the answer. Short prompts stay on the prefill worker.
- Aborts: it stops when the client leaves or the deadline passes, even if the worker hangs or the client stops reading.
- Cache: it pins a paid agent's blocks for 60 seconds during tool calls. After an abort it frees only blocks nobody else needs.

Checks

┌──────────────────────┬──────────────────────────────────────────────────┐
│        Check         │                      Result                      │
├──────────────────────┼──────────────────────────────────────────────────┤
│ ruff, mypy strict    │ clean                                            │
├──────────────────────┼──────────────────────────────────────────────────┤
│ pytest               │ 1,132 passed (824 before)                        │
├──────────────────────┼──────────────────────────────────────────────────┤
│ Metrics contract     │ 0 errors; alerts, k8s, dashboard and fakes       │
│                      │ skipped because they don't exist yet             │
├──────────────────────┼──────────────────────────────────────────────────┤
│ Random overlapping   │ no failures in 390 new seeds                     │
│ requests             │                                                  │
├──────────────────────┼──────────────────────────────────────────────────┤
│ Real network         │ all 10 scenarios behaved correctly               │
│ connections          │                                                  │
└──────────────────────┴──────────────────────────────────────────────────┘

None of this ran against a real vLLM or Mooncake; their behaviour comes from reading the source.

What the reviews found

- Failed transfers counted as successful, which could have set off the "slow link" alert.
- Deadlines weren't enforced for clients that stopped reading.
- Blocks Mooncake refused to free disappeared from our index for good.
- NaN in a request body passed the guard and crashed later. The guard now refuses it with a 400.

The decisions are in SI-063 to SI-067, and I updated the older entries they change. main.py will need a time limit on sending, or a client that stops reading keeps its reserved capacity.

Questions for you

1. Can I correct the transfer sentence in CLAUDE.md Part 4 §3? It says a wrong transfer contract makes decode silently recompute, and my earlier correction to you was also wrong. The new text would be: "as in v0.34.0, a silent full recompute without do_remote_prefill, a request that hangs if another field is missing, and a failed request for an unknown engine id, an expired transfer or a failed pull".
2. Should worker failures be counted? No metric covers them now, so if every paid request failed at decode, PaidAgentSLOBreach would stay silent. I recommend a new counter, llm_cp_worker_failures_total, with paid failures included in that alert's 1% limit. This changes the metric list and the alert in CLAUDE.md.

Both CLAUDE.md edits are in, and hop now counts worker failures. All gates pass, but the new alert expression hasn't been run through Prometheus. Nothing is committed.

CLAUDE.md changes

- Transfer contract (Part 4 §3): it now has the text I proposed: a silent recompute, a hang or a failed request, depending on what is wrong.
- New counter (Part 3 §1.3): llm_cp_worker_failures_total, labelled by worker role (node_role) and tier.
- PaidAgentSLOBreach (Part 2 §4): it now fires when more than 1% of paid requests are rejected after guard or fail on a worker. It can also fire when there are no rejections or completed requests at all.

How failures are counted

- Each accepted request that fails on a worker counts once, whether it fails before or during the answer.
- An HTTP 400 from vLLM doesn't count. It means the client's request was invalid, and one client's broken requests could otherwise set off a critical alert. I added this rule, and it's written into CLAUDE.md.
- Client disconnects, missed deadlines and failures after a complete answer don't count either.

I also updated the metrics catalog, the alert recipes, the PaidAgentSLOBreach runbook and SI-066. In the PromQL helper, paid_reject_ratio is now paid_error_ratio, because it includes failures.

Checks

┌────────────────────┬────────────────────────────────────────────────────┐
│       Check        │                       Result                       │
├────────────────────┼────────────────────────────────────────────────────┤
│ ruff, mypy strict  │ clean                                              │
├────────────────────┼────────────────────────────────────────────────────┤
│ pytest             │ 1,135 passed                                       │
├────────────────────┼────────────────────────────────────────────────────┤
│ Metrics contract   │ 34 of 34 metrics, 0 errors; alerts, k8s, dashboard │
│                    │  and fakes skipped because they don't exist yet    │
├────────────────────┼────────────────────────────────────────────────────┤
│ Random overlapping │ no failures in 120 new seeds; the counter matched  │
│  requests          │ the failure log every time                         │
├────────────────────┼────────────────────────────────────────────────────┤
│ Real network       │ all 10 scenarios ran; this script doesn't check    │
│ connections        │ the new counter                                    │
├────────────────────┼────────────────────────────────────────────────────┤
│ Deliberate         │ all 9 caught by the tests                          │
│ counting mistakes  │                                                    │
└────────────────────┴────────────────────────────────────────────────────┘

Not run: promtool isn't installed and Docker isn't running, so I only checked that the alert's copies match and its brackets balance. It needs a real promtool test when k8s/monitoring.yaml is built.

If you commit, note that the working tree also has your own docs/implement-queue-notes changes and the empty docs/implement-hop-notes.md. I'd leave both out.