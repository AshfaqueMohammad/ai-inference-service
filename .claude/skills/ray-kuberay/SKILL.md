---
name: ray-kuberay
user-invocable: false
description: Where Ray fits in this stack and how to run it with KubeRay - RayJob for RAG ingestion/embedding and offline batch or evaluation, distributed load generation, and the rule that Ray Serve never competes with the control plane's router. Use when building RAG indexing or batch pipelines, or when writing k8s/ray/ manifests.
---

# Ray and KubeRay

## Decide whether Ray is needed
| Need | Use Ray? |
|---|---|
| Serving chat and agent traffic | No. Qwen3.5-4B fits on one A100 40GB (TP=1), so every replica is a plain vLLM pod on its own node. Add replicas for more capacity; no replica spans GPUs or nodes. |
| RAG document ingestion, chunking, embedding into the vector store | Yes: `RayJob` with Ray Data on CPU/GPU workers; runs off the serving GPUs or in off-peak windows. |
| Offline batch inference / evaluation / synthetic agent traces | Yes: `RayJob`; send traffic **through the gateway/control plane** with `traffic_class=batch` so it is admitted, fairly queued and measured, instead of calling vLLM directly. |
| Distributed load generation for tuning | Optional: Ray actors as load clients (see load-testing-and-tuning). |
| Online request routing / autoscaling of chat traffic | **No.** Ray Serve (including Ray Serve LLM's router) must not route chat traffic; the control plane is the only router. Ray Serve is acceptable for auxiliary models (embedder, reranker) used by RAG retrieval. |

## KubeRay basics
- Install the operator with Helm (`kuberay/kuberay-operator`, pinned chart version); CRDs are `ray.io/v1` `RayCluster`, `RayJob`, `RayService`.
- If a RayJob hosts vLLM itself (for example offline evaluation), its pods use `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` with the serving-target flags (CLAUDE.md Part 2 §3). Ray is not in v0.34.0's requirements files, so check `python3 -c "import ray; print(ray.__version__)"` in that image first. If Ray is missing, stop and tell the user: a derived image needs a CLAUDE.md amendment. Sending the work through the control plane avoids the question.
- Head group on a CPU node (`num-gpus: 0` / `rayStartParams: {num-gpus: "0"}`); GPU worker groups request `nvidia.com/gpu: 1` per worker and run on nodes outside the `role=prefill|decode` pools.
- RayJob for pipelines: `entrypoint: python -m rag_ingest ...`, `shutdownAfterJobFinishes: true`, `ttlSecondsAfterFinished`, `submissionMode: K8sJobMode`. Submitting jobs (`ray job submit`) asks for permission.

## Guardrails
- Ray workloads that need serving GPUs must be expressed as capacity the control plane knows about (registered WARM workers) or scheduled on separate nodes; never steal GPUs from vLLM pods.
- Batch/eval traffic carries `x-traffic-class: batch` (or `cp.traffic_class_hint`) and a tenant id so DRR fairness and Free/Paid ceilings apply.
- Record Ray, KubeRay, and vLLM versions together in `docs/spec-interpretations.md`.

## Without GPUs (CLAUDE.md Part 4)
- Local Ray: `ray start --head --num-cpus 4 --num-gpus 1` declares a logical GPU, so `num_gpus=1` actors schedule on a laptop. Pipelines that would load a model call the fake vLLM workers' OpenAI API instead.
- kind: install the pinned KubeRay operator and run RayJobs/RayClusters whose worker groups request CPU only (the dev-fake overlay drops `nvidia.com/gpu`, or relies on the patched extended resource).
