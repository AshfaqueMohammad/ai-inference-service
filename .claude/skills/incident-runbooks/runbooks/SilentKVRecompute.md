# Silent KV recompute

Symptom: the control plane predicts high `shared_hbm` reuse, but vLLM's prefix hit rate is low; TTFT and prefill load are higher than the placement model expects, with no alert firing yet.

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert SilentKVRecompute
```
1. `cache_drift_ratio` high and `vllm_prefix_hit_rate` low: predictions and reality disagree.
2. Hash mismatch: the CP must hash blocks exactly like vLLM (same block size, token ids after chat templating, and hash seed; `PYTHONHASHSEED` or `--prefix-caching-hash-algo` settings). A mismatch shows as near-zero hits on every node from day one.
3. Templating mismatch: the CP counts tokens of raw messages while vLLM hashes templated prompts; shared system/tool prefixes then shift by a few tokens and never align on block boundaries.
4. Eviction churn: `kv_evictions` with `vllm_hbm_lru` high means prefixes are evicted before reuse; Mooncake pool hits should catch them (check `--recipe kv_protection_by_mechanism` and pinned hits).
5. Ghosts: `ghost_drift_by_node` rising means reverse-sync is lagging (see ControlPlaneGhostCacheDrift.md).

## Mitigate
Fix hashing/templating alignment in code with a test that compares CP block hashes against vLLM KV events for a fixed prompt. Operational mitigations do not help a hashing bug.
