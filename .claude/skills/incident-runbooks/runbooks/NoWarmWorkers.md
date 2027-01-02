# No warm workers (`place/no_warm_workers`)

Symptom: requests rejected at placement because no (prefill, decode) pair is usable. Both workers must be WARM with a known KV capacity, and the link between them needs a bandwidth above 0 (SI-056).

## Diagnose
```bash
python .claude/skills/incident-runbooks/scripts/promql.py --alert NoWarmWorkers
kubectl get pods -n <inference-ns> -l 'app.kubernetes.io/component in (prefill,decode)' -o wide
kubectl describe pod <pod> -n <inference-ns>
kubectl logs <pod> -n <inference-ns> --tail=200
```
1. `scrape_health`: if vLLM targets are down, the control plane cannot see them and treats them as not WARM.
2. Pods NotReady: model still loading (weights streaming from S3 or the persistent filesystem), CUDA graph capture still running (warm-up prompts), or startup failure (`max_model_len` too large; an explicit `--gpu-memory-utilization`, which `vllm/vllm:v0.34.0` should not get because it sizes the KV cache itself; `WITH_NVIDIA_PEERMEM=1`, which the Mooncake connector refuses; a host driver older than CUDA 13.0; a missing `MOONCAKE_CONFIG_PATH`). Confirm the pods actually run `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0`.
3. Pods Ready but control plane says COLD: the warm-up prompt failed (check CP logs for the warm tracker) or the CP's worker registry does not include them (Service/endpoint discovery mismatch).
4. After a rollout: all replicas restarted at once; check the Deployment strategy (`maxUnavailable`).
5. Everything DRAINING: the preemption guard or scale-in drained too much; check `kv_usage_by_instance` and `scaling_recommendation` history. With one decode replica (SI-038), the guard alone causes this at 0.94 KV usage; it clears once usage stays below 0.90 for three polls.
6. Workers WARM, but still refused: the collector has no KV capacity for a node (`num_gpu_blocks`, read when a worker becomes WARM), or no bandwidth for the link between the two (`links` in the snapshot).

## Mitigate
Wait for warm-up if it is progressing; otherwise roll back the last change (approval required). Fix rollout strategy so at least one prefill and one decode replica stay WARM. With one replica per role (SI-038) no rollout can do that: schedule restarts for quiet periods, or move to two per role.
