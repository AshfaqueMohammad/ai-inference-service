#!/usr/bin/env python3
"""End-to-end smoke test through the gateway (stdlib only).

Checks GET /v1/models, a blocking chat completion, and a streaming one (TTFT, inter-token
gaps, final usage chunk, [DONE]). Exits non-zero on the first failure and says which hop
most likely answered.

    python3 scripts/smoke_test.py [--url URL] [--model ID] [--max-tokens N] [--long-prompt-tokens N]

GATEWAY_URL and GATEWAY_API_KEY come from the environment, or from <repo>/.env if unset.
--long-prompt-tokens 4000 sends a long, unique prompt so PD/Mooncake transfer shows up in
metrics (vllm:mooncake_bytes_transferred) without prefix-cache hits from earlier runs.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid

REPO = pathlib.Path(__file__).resolve().parent.parent


def load_dotenv() -> None:
    """Fill missing GATEWAY_* vars from .env (simple KEY=VALUE lines only)."""
    env = REPO / ".env"
    if not env.is_file():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        if key.startswith("GATEWAY_") and key not in os.environ:
            os.environ[key] = value.strip().strip("'\"")


def call(url: str, key: str, body: dict | None = None, rid: str | None = None, timeout: float = 120):
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if rid:
        headers["x-request-id"] = rid
    data = json.dumps(body).encode() if body is not None else None
    return urllib.request.urlopen(urllib.request.Request(url, data=data, headers=headers), timeout=timeout)


def fail(step: str, err: object) -> None:
    if isinstance(err, urllib.error.HTTPError):
        body = err.read().decode(errors="replace")[:600]
        print(f"FAIL {step}: HTTP {err.code}: {body}")
        if body.lstrip().startswith("{"):
            print("     JSON error body: answered by the control plane (or vLLM through it); see /triage")
        else:
            print("     plain-text body: answered by Envoy (auth, route, timeout or upstream connect); see /triage")
    else:
        print(f"FAIL {step}: {err}")
    sys.exit(1)


def main() -> None:
    load_dotenv()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("GATEWAY_URL") or "http://localhost:8080")
    p.add_argument("--key", default=os.environ.get("GATEWAY_API_KEY", ""))
    p.add_argument("--model", default=None, help="default: first id from /v1/models")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--long-prompt-tokens", type=int, default=0, help="approximate prompt length")
    args = p.parse_args()
    if not args.key:
        sys.exit("GATEWAY_API_KEY is not set (see .env.example)")
    base = args.url.rstrip("/")
    run = uuid.uuid4().hex[:10]

    # 1. Model list (served by the gateway from AIGatewayRoute rules).
    try:
        with call(f"{base}/v1/models", args.key, timeout=15) as r:
            ids = [m["id"] for m in json.load(r).get("data", [])]
    except Exception as e:  # noqa: BLE001
        fail("GET /v1/models", e)
    if not ids:
        fail("GET /v1/models", "empty model list (no AIGatewayRoute rules?)")
    model = args.model or ids[0]
    print(f"ok   /v1/models -> {ids}")

    prompt = "Reply with the single word: pong."
    if args.long_prompt_tokens:
        filler = "the quick brown fox jumps over the lazy dog " * (args.long_prompt_tokens // 10)
        prompt = f"[{run}] {filler}\n{prompt}"  # unique prefix: no prefix-cache hit from earlier runs
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 8, "temperature": 0}

    # 2. Blocking completion.
    rid = f"smoke-{run}-a"
    t0 = time.monotonic()
    try:
        with call(f"{base}/v1/chat/completions", args.key, body, rid) as r:
            echoed = r.headers.get("x-request-id")
            out = json.load(r)
    except Exception as e:  # noqa: BLE001
        fail("chat (blocking)", e)
    text = (out.get("choices") or [{}])[0].get("message", {}).get("content")
    if not text:
        fail("chat (blocking)", f"no content in response: {json.dumps(out)[:300]}")
    print(f"ok   chat blocking {time.monotonic() - t0:.2f}s x-request-id={rid} "
          f"echoed={'yes' if echoed == rid else f'no ({echoed})'} usage={out.get('usage')} -> {text!r}")

    # 3. Streaming completion.
    rid = f"smoke-{run}-b"
    body.update(stream=True, stream_options={"include_usage": True}, max_tokens=args.max_tokens)
    first = last = None
    gaps: list[float] = []
    chunks, usage, done = 0, None, False
    t0 = time.monotonic()
    try:
        with call(f"{base}/v1/chat/completions", args.key, body, rid, timeout=300) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                chunk = json.loads(data)
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    if (choice.get("delta") or {}).get("content"):
                        now = time.monotonic()
                        if first is None:
                            first = now
                        else:
                            gaps.append(now - last)
                        last = now
                        chunks += 1
    except Exception as e:  # noqa: BLE001
        fail("chat (streaming)", e)
    problems = []
    if first is None:
        problems.append("no content chunks")
    if not done:
        problems.append("stream ended without [DONE] (cut off? check gateway timeouts)")
    if usage is None:
        problems.append("no usage chunk (stream_options.include_usage not honoured)")
    ttft = f"{first - t0:.3f}s" if first is not None else "-"
    itl = f"mean={statistics.mean(gaps) * 1000:.1f}ms max={max(gaps) * 1000:.1f}ms" if gaps else "-"
    print(f"{'ok  ' if not problems else 'FAIL'} chat stream x-request-id={rid} ttft={ttft} chunks={chunks} itl {itl} "
          f"total={time.monotonic() - t0:.2f}s usage={usage}")
    if problems:
        for problem in problems:
            print(f"     {problem}")
        sys.exit(1)
    print(f"PASS model={model} via {base}")


if __name__ == "__main__":
    main()
