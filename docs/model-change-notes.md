The repo now targets Qwen3.5-4B in BF16 on single A100 40GB GPUs, using all 11 recommended values from the plan. Nothing has run on a real A100 yet, and nothing is committed.

Checks
- Stale references: none left for the old model, the old GPUs, 80GB or TP=8, including in .claude/.
- Quality gates: ruff, mypy, the metrics contract check and the spec-oracle self-test pass, as do all 9 tests (6 of them new, in test_config.py).
- Not checked: the k8s/, terraform/ and fake-worker code doesn't exist yet, so only its specs and templates changed.

Worth knowing when you review
- Existing config bug, now fixed: the fake-stack examples set mooncake_protocol: tcp at the top level of the MultiConnector config, where vLLM v0.34.0 ignores it. Workers would have silently tried RDMA, which these A100 nodes don't have. The setting now sits inside the MooncakeConnector entry in every template.
- One constant beyond the plan: each running request holds three copies of the model's fixed-size state, about 170 MB. I added this as state_copies_per_request = 3, and the KV-use formulas in CLAUDE.md include it. Without it, a 4K-token request's memory would be undercounted by more than a third.
- One formula left alone: the rule for fetching cached blocks versus recomputing them still ignores that state. By my estimate it only matters when a single block is cached.

Before you rely on this
1. Replica counts: how many prefill and decode replicas do you plan to run? The new rate-limit refill (40,000 Paid / 4,000 Free units/s) is a placeholder until I know.
2. Instance names: confirm gpu_1x_a100_sxm4 and gpu_1x_a100 against Lambda's live list before the first Terraform plan.
3. First A100 test: measure the link speed and run one prefill-to-decode transfer. At an assumed 10 Gbit/s, a 4K-token prompt already takes about 150 ms, which is the alert limit.

The reasoning behind the new constants is in docs/spec-interpretations.md, entries SI-035 to SI-037.