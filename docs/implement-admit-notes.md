- Decode-bound shedding (SI-009): the "relaxed" rule shed small RAG requests more often. For a new Free RAG request with 256 uncached tokens at pressure 0.94, the shed probability went from 17% to 100%. The relaxed probability can now never be higher than the normal one.
- RAG chunk truncation (SI-011): dropping a chunk that was already cached increased the compute instead of reducing it. Those chunks are now kept, and cached prefixes are cut at block boundaries.

I updated the independent calculator (spec_oracle.py) and the reference notes to match, and the calculator's self-test passes. The builder is recording both changes as new SI entries.

Truncation also has to change the prompt the workers actually run. vLLM v0.34.0 accepts exact token ids from the control plane, so admit will pass on the shortened prompt's ids. hop will have to send them when we build it.

The spec reviewer found no defect in the normal path and no changed constants. It did find real problems around Redis outages, state cleanup and metrics, and it reproduced most of them. I'm holding the fix round until the math verifier reports, because it may be adding tests to the same files.

Report:
I've settled how to handle each finding:

- Fix now:
  - slow Redis outages
  - a limit on the number of RAG chunks
  - draining nodes in the tenant cap
  - lost releases
  - leftover Redis keys
  - the stale share gauge
  - the check order
  - the two weak tests
- For you to decide, in the final report:
  - CLAUDE.md says to keep admitting cache-warm turns, but its own WRED table sheds all of them.
  - A burst of requests between two telemetry polls can go past the KV ceilings.

Follow-up:
I've sent the builder 16 items: 9 code fixes, 2 test fixes and 5 clarifications to the SI notes. It's working on them now, so nothing from this round is verified yet.

One of them corrects my own instruction. I had told it to shed long Free outputs before checking the tenant cap, which hid the 429 and broke the recorded check order (SI-014). The oracle already has the right order, and its self-test passes.

When the builder reports back, I'll rerun every check, compare the code with the oracle myself, and retest the failures the reviewers reproduced. After that you'll get the final report with the questions that need your decision.

Final report:
What was built
- Admission checks: all six items of CLAUDE.md Part 3 §3. My final comparison with the spec calculator matched on all 90,000 random requests.
- Tenant KV limits: each tenant's share is reserved atomically, and limits still hold in memory if Redis is down. A hung Redis now costs one wait of about 53 ms per second, instead of a delay on every request.
- Refund: when admit, place or queue rejects a request, its charge goes back once. main and queue still have to call this.
- RAG truncation: when chunks are dropped, the shortened prompt's token ids are kept so that hop can send the workers exactly that prompt.

I added SI-048 to SI-053 and updated six earlier entries, plus the spec calculator and its reference notes. CLAUDE.md is unchanged.

Worth knowing
- With one decode GPU and pressure at 0.85 or higher, a Free request above 36,000 tokens (prompt plus output) is always refused. For Paid the limit is 118,368. This follows from the 5% and 15% caps.
- The check that holds back new sessions when KV space is short can't trigger at this GPU size, because the KV ceiling always rejects first.

Not tested: a real Redis server, and vLLM running a shortened prompt. I only confirmed the vLLM part in its source code.

Questions for you
1. Should cache-warm Free RAG requests skip random shedding when prefill is the bottleneck? CLAUDE.md says to keep admitting them, but its own shedding table rejects every Free request with 2,048 or more uncached tokens at that point. I'd let them skip it; the KV ceiling and tenant cap would still apply.
2. Should requests that were just admitted count toward the KV ceiling before telemetry shows them? Today they don't. In a test, 30 large requests were all admitted at once, for a projected 179% of KV memory against an 82% ceiling. I'd count them, and build it with the collector and queue.
3. Should the control plane verify session_turn? A client can claim turn 2 on a new session and get the highest priority in its tier. I'd treat a session we haven't seen before as turn 1.

Yes, to all three.

What changed
1. Cache-warm turns: Free RAG turns that are cache-warm or decode-heavy now skip random shedding when prefill is the bottleneck. Every other check still applies to them.
2. Just-admitted requests and the KV ceiling: this is in CLAUDE.md but not built, as agreed. It comes with the collector and queue; until then a burst can still go past the ceiling.
3. Session turns: a claimed turn 2 or later counts only if that tenant's session already had a turn admitted in the last hour (configurable). Otherwise the request is treated as turn 1 everywhere. The reviewer tried empty IDs, other tenants' IDs, outages and restarts, and none got through.

Also fixed after the second review
- One tenant's broken Redis key no longer pushes every tenant off Redis.
- Session and agent IDs are limited to 256 characters; before, a 4 MB ID was accepted.
- A tenant's KV share metric no longer sticks when Redis replies arrive out of order.

Before you deploy
- Agent clients must send both session_id and session_turn, or every turn counts as a first turn.
- None of this has run against a real Redis server yet.

One decision for you

is_rag is only the client's claim, and edit 1 now rewards setting it falsely. When prefill is the bottleneck, a cache-warm Free turn with 2,240 uncached tokens is always shed without the flag and always admitted with it.

I'd give the exemption to every Free turn that is cache-warm or decode-heavy, so there is nothing to gain by lying. The cost is more Free traffic at that point, still limited by the tenant cap and compute budget. The edit to Part 3 §3.4 is one word:
-Free RAG turns that are cache-warm or decode-heavy skip the WRED check while prefill-bound; ...
+Free turns that are cache-warm or decode-heavy skip the WRED check while prefill-bound; ...


Should I make this edit in CLAUDE.md and extend the exemption in admit to all Free turns?


The edit is in CLAUDE.md, and the exemption in admit now covers every Free turn that is cache-warm or decode-heavy, with or without RAG. All 513 tests pass, lint, types and the metrics contract are clean, and the code matched the spec calculator on 120,000 random decisions. Nothing is committed.

Does lying about is_rag still pay?
- Turn 2 and later: no, a false claim gains nothing.
- Turn 1: slightly, for prompts under 2,048 uncached tokens. At pressure 0.94 with 256 uncached tokens, a Free request marked as RAG is shed 17% of the time instead of 35%. This comes from the shedding table in CLAUDE.md, not from the exemption. RAG requests also start being shed at lower pressure and have a lower memory ceiling, so I'd leave it and have recorded it in SI-009.

admit is finished except for these, which depend on parts not built yet:
- Just-admitted requests and the KV ceiling: waits for the collector and queue. Until then, a burst can still go past the ceiling.
- Refunds and the session check: both work and are tested, but main and queue still have to call them.
- Shortened RAG prompts: hop has to send the workers the shortened prompt.
- Real Redis: everything so far ran against a simulated one. Test against a real server before deploying.
