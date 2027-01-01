Four replicas on two A100s would work, but I recommend starting with 1 prefill + 1 decode, one per GPU. Sharing each GPU between two workers gives you less capacity than that, because the model weights get loaded twice.

These are my estimates, not measurements:

┌───────────────────────┬────────────────┬────────────────┬──────────────┐
│                       │ 1 prefill + 1  │ 2 + 2 sharing  │ 2 + 2 on 4   │
│                       │     decode     │     2 GPUs     │     GPUs     │
├───────────────────────┼────────────────┼────────────────┼──────────────┤
│ KV memory per replica │ ~27 GB         │ ~9 GB          │ ~27 GB       │
├───────────────────────┼────────────────┼────────────────┼──────────────┤
│ Decode requests at    │ ~84            │ ~56            │ ~168         │
│ once (4K tokens)      │                │                │              │
├───────────────────────┼────────────────┼────────────────┼──────────────┤
│ One 131K-token        │ 17% of a       │ 49% of a       │ 17% of a     │
│ request uses          │ replica        │ replica        │ replica      │
├───────────────────────┼────────────────┼────────────────┼──────────────┤
│ GPU cost at Lambda's  │ $3.98/hour     │ $3.98/hour     │ $7.96/hour   │
│ listed $1.99/hour     │                │                │              │
└───────────────────────┴────────────────┴────────────────┴──────────────┘

Sharing would also undo rules we just set in CLAUDE.md:
- One replica per GPU: this would have to change.
- Automatic KV sizing: each worker sizes its cache from whatever GPU memory is free after warm-up, so two on one GPU would compete. Each would need a fixed limit (--kv-cache-memory-bytes).
- Routing signals: GPU load is measured per GPU, so the control plane couldn't tell a busy prefill worker from a busy decode worker beside it.

What sharing does give you is two workers to choose from in each role, which real routing and failover tests need. The planned fake workers can cover the routing logic without GPUs. The downside of 1 + 1 is that there's no spare: if either worker restarts, normal prefill-to-decode serving stops until it's back.