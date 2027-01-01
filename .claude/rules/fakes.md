---
paths:
  - "fakes/**"
  - "dev/**"
  - "k8s/overlays/dev-fake/**"
  - "tools/loadgen.py"
---

# Fakes and local-stack conventions (CLAUDE.md Part 4)

- Fakes mirror verified vLLM v0.34.0, Mooncake 0.3.14 and dcgm-exporter behavior; the fake-stack skill and its references are the specification. When a fake and the real system disagree, the fake is wrong: fix it and record the real behavior in `fakes/tests/fixtures/`.
- Never add names to a fake's `/metrics` that the real component does not export. Fake-only diagnostics and controls live under `/fake/*` (behind `--enable-fault-api`), `FAKE_*` env or `--fake-*` flags, and the control plane never calls them.
- Fakes never import `control_plane`, and the control plane never imports `fakes`. Block hashing, tokenization and the MooncakeConnector contract are implemented independently on each side so a shared misunderstanding cannot pass.
- Deterministic by construction: one seed drives all randomness, time comes from the injected clock (`SimClock` in-process, scaled wall clock in service mode), and the same seed and request script produce identical tokens, timings and KV-event bytes.
- No GPU, CUDA, torch or vLLM dependency; pinned slim base images; tiny resource requests.
- Profile numbers are illustrative. Never copy them into `control_plane/config.py`, `docs/tuning-log.md` or calibration; those come from Tier 4 measurements only.
- Fake and reference images (`llm-cp-fakes`, `llm-d-inference-sim`, `vllm/vllm-openai-cpu`, `ai-gateway-testupstream`) appear only in `fakes/`, `dev/`, `k8s/overlays/dev-fake/` and tests. The overlay swaps images and strips GPU-only settings; it never changes control-plane behavior, alert rules or dashboard queries.
- Pin every image in `dev/` to an exact tag (preferably a digest). Local ports and service names mirror production (`control-plane:8000`, `mooncake-store:50051`, worker `:8000`, DCGM `:9400`) so configs and PromQL carry over unchanged.
- Prometheus rules and the Grafana dashboard in `dev/` are generated from `k8s/monitoring.yaml` (`dev/extract_monitoring.py`), never edited by hand.
- Local stack commands target only `docker compose -f dev/docker-compose.yaml` and the kind context `kind-llm-cp-dev`. Destructive commands (`down -v`, `kind delete cluster`, volume removal) ask first.
