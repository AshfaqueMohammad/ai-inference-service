Still to decide: the two A100s cover only the vLLM workers. The design also puts the shared KV cache (Mooncake) on its own node, and the control plane needs somewhere to run. Settle both before the Terraform is written, because they add to the $3.98/hour GPU cost.

From implementing gaurd:
Your decisions
1. Can clients mark their own requests interactive? The current rule allows it, so anyone can jump the queue. I'd let only the gateway raise priority.
2. Should a tenant get its budget back if a later stage rejects the request? Today it doesn't, so a retry pays twice. I'd refund it, and build that with admit.
3. Do you want a requests-per-minute limit? CLAUDE.md mentions RPM, but the guard limits only compute, so a Free tenant could send about 70 tiny requests a second. I'd leave RPM to the Envoy gateway.

If you agree on the third, CLAUDE.md needs two small edits to its file layout.

Should I edit CLAUDE.md to add state_store.py to the layout and change the guard.py line from "Rate limiting (RPM/TPM)" to "Compute-weighted rate limiting"?

Decisions given
1. only gateway raise priority 2. Yes, refund it 3. leave RPM to Envoy gateway. and yes edit CLAUDE.md

Final report for implementing gaurd:
All three decisions are in place, and both CLAUDE.md edits are made. All 273 tests pass, along with linting, type checks, the metrics contract and the spec-oracle self-test. Nothing is committed.

1. Priority (working now): only the gateway's x-traffic-class header can raise a request's class. A client's own hint can lower it, for example to mark work as batch, but an attempt to raise it is ignored.
2. Refund (recorded, not built): when admit, place or queue rejects a request, the tenant gets the full charge back, once. Until admit is built, charges are still kept. The rules are in SI-046.
3. Requests per minute (recorded, not built): this is now the Envoy gateway's job, noted in SI-047 and the gateway instructions. You'll need to choose the Paid and Free limits when we build the gateway.

In CLAUDE.md, state_store.py is now in the file layout, and the guard.py line says "Compute-weighted rate limiting".

Side effect of the priority rule: any request that doesn't stream counts as batch, the lowest priority, and clients can no longer override that. If you have chat or agent clients that don't stream, the gateway must send x-traffic-class: interactive for them.

