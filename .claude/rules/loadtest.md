---
paths:
  - "loadtest/**"
---

# Load testing (Locust)

`loadtest/` is its own uv project. It contains `locustfile.py`, scenario modules, `k8s/` (an in-cluster Locust Job and the ConfigMap holding the locustfile), and `results/`.

## Measuring correctly

- **Streaming is the default**, because it's how real clients behave. Use `HttpUser` with `stream=True` and iterate the SSE lines. Locust's built-in response time only covers the whole request, so fire custom events for what matters: `self.environment.events.request.fire(request_type="LLM", name="ttft", response_time=ms, response_length=0, exception=None, context={})`. Do the same for mean inter-token latency (`itl`) and output tokens per second. They show up as separate rows in the stats and CSV.
- **Control output length**: set a fixed `max_tokens` with `"ignore_eos": true` (a vLLM extension that the control plane passes through), and `stream_options: {"include_usage": true}` to read the server's token counts. Without these, throughput numbers aren't comparable between runs.
- **Prompts** are either synthetic with controlled token counts (count them with the model's tokenizer) or come from a pinned dataset file. Seed `random` so runs are reproducible. To stop runs from warming each other's prefix cache, prefix each prompt with a per-run nonce, unless prefix caching is what you're measuring.
- **429 and 503 are outcomes, not errors**, in overload scenarios. Record them per status code and report the shed rate separately from real failures.

## Scenarios (one `User` class each, chosen on the command line)

| Scenario | Shape | Exercises |
|---|---|---|
| `chat-short` | ~200 in / ~200 out, realistic think time | baseline latency |
| `long-prompt` | 4–8k in / 128 out | prefill throughput, Mooncake transfer, TTFT |
| `long-gen` | 256 in / 1024 out | decode, KV-cache pressure, ITL, preemption |
| `tenants` | several API keys with different weights and limits | admission fairness, 429s |
| `burst` | `LoadTestShape` step function | queueing, shedding, KEDA reaction time |

## Where to run and what to hit

- Run in the cluster (`loadtest/k8s/` Job in `inference`, with master and workers above about 500 users) or from a host in the same Lambda region. From the laptop you're measuring your WAN. If Locust's CPU passes 90 %, the client is the bottleneck, so add workers.
- `--host` picks the hop: the gateway (default, full path), the control plane (`kubectl port-forward svc/control-plane 8080`), or a vLLM decode pod directly. Comparing them isolates each layer's overhead.

## Results

Each run writes to `loadtest/results/<YYYYMMDD-HHMM>-<scenario>/`. Locust's `--csv` and `--html` output there is gitignored. The run's `summary.md` (template in `/load-test`) is committed, because it's the record later runs compare against.
