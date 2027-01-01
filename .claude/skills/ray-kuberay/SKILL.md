---
name: ray-kuberay
user-invocable: false
description: Where Ray fits in this stack and how to run it with KubeRay - multi-node vLLM replicas via the Ray distributed executor, RayJob for RAG ingestion/embedding and offline batch or evaluation, distributed load generation, and the rule that Ray Serve never competes with the control plane's router. Use when a replica must span nodes, when building RAG indexing or batch pipelines, or when writing k8s/ray/ manifests.
---

# Ray and KubeRay

## Decide whether Ray is needed
| Need | Use Ray? |
|---|---|
| Model fits one 8-GPU node (TP ≤ 8) | No. vLLM's default multiprocessing executor; one pod per node. |
| Replica spans nodes (TP×PP > 8 GPUs) | Yes: a RayCluster per replica, `vllm serve ... --distributed-executor-backend ray --tensor-parallel-size 8 --pipeline-parallel-size N` on the head. The control plane still sees one prefill or decode *node* (the head's OpenAI endpoint). |
| RAG document ingestion, chunking, embedding into the vector store | Yes: `RayJob` with Ray Data on CPU/GPU workers; runs off the serving GPUs or in off-peak windows. |
| Offline batch inference / evaluation / synthetic agent traces | Yes: `RayJob`; send traffic **through the gateway/control plane** with `traffic_class=batch` so it is admitted, fairly queued and measured, instead of calling vLLM directly. |
| Distributed load generation for tuning | Optional: Ray actors as load clients (see load-testing-and-tuning). |
| Online request routing / autoscaling of chat traffic | **No.** Ray Serve (including Ray Serve LLM's router) must not route chat traffic; the control plane is the only router. Ray Serve is acceptable for auxiliary models (embedder, reranker) used by RAG retrieval. |

## KubeRay basics
- Install the operator with Helm (`kuberay/kuberay-operator`, pinned chart version); CRDs are `ray.io/v1` `RayCluster`, `RayJob`, `RayService`.
- When Ray runs vLLM, every head and worker pod uses `vllm/vllm:v0.34.0` or `vllm/vllm-openai:v0.34.0` (CLAUDE.md Part 2 §3; same image). Ray is not in v0.34.0's requirements files, so check `python3 -c "import ray; print(ray.__version__)"` in that image before planning a multi-node replica. If Ray is missing, stop and tell the user: CLAUDE.md allows only those two names for that image, so the options are keeping replicas single-node (TP=8 on one node, the default topology) or a CLAUDE.md amendment that allows one derived image (`FROM vllm/vllm:v0.34.0` plus a pinned `ray[default]`) shared by head and workers (mismatched Ray between head and workers fails at join).
- Head group on a CPU node (`num-gpus: 0` / `rayStartParams: {num-gpus: "0"}`); GPU worker groups with `nodeSelector: {role: prefill|decode}`, the same GPU/RDMA resources, `/dev/shm`, and `IPC_LOCK` as the plain vLLM pods.
- For multi-node vLLM: one RayCluster per replica, the head runs `vllm serve` (with the same Mooncake/KV-events flags as single-node workers), and the head Service exposes 8000/8998/5557 to the control plane.
- RayJob for pipelines: `entrypoint: python -m rag_ingest ...`, `shutdownAfterJobFinishes: true`, `ttlSecondsAfterFinished`, `submissionMode: K8sJobMode`. Submitting jobs (`ray job submit`) asks for permission.

## Guardrails
- Ray workloads that need serving GPUs must be expressed as capacity the control plane knows about (registered WARM workers) or scheduled on separate nodes; never steal GPUs from vLLM pods.
- Batch/eval traffic carries `x-traffic-class: batch` (or `cp.traffic_class_hint`) and a tenant id so DRR fairness and Free/Paid ceilings apply.
- Record Ray, KubeRay, and vLLM versions together in `docs/spec-interpretations.md`.

## Without GPUs (CLAUDE.md Part 4)
- Local Ray: `ray start --head --num-cpus 4 --num-gpus 8` declares logical GPUs, so placement groups and `num_gpus=1` actors schedule on a laptop. Pipelines that would load a model call the fake vLLM workers' OpenAI API instead.
- kind: install the pinned KubeRay operator and run RayJobs/RayClusters whose worker groups request CPU only (the dev-fake overlay drops `nvidia.com/gpu`, or relies on the patched extended resource).
- The Ray-hosted multi-node vLLM path (`--distributed-executor-backend ray`) needs real GPUs and is Tier 4 only.
