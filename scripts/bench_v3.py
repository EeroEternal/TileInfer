#!/usr/bin/env python3
"""Vendor-first streaming benchmark for a v3 server (no v2 phase/CUSTOM assumptions).

Why a second script
-------------------
``scripts/ti_trace.py`` was written for the v2 stack: it starts the server with
``--attention-backend CUSTOM`` and reads ``TILEINFER_PHASE_*`` timers.  v3 serving keeps the
vendor backend and graph path; those defaults are wrong here.  This script only speaks
OpenAI HTTP, so it measures whatever the server actually runs:

* TTFT = first non-empty SSE chunk, TPOT = (last - first) / (tokens - 1);
* prompts are pre-tokenised lengths approximated by repeated words, so this is a *smoke*
  benchmark, not a C4 number - it prints JSON and refuses to guess a pass/fail threshold.

Usage:
    python scripts/bench_v3.py --base-url http://127.0.0.1:8360 --model muse \
        --prompt-words 900 --max-tokens 128 --requests 4
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request


def _stream_one(base_url: str, model: str, prompt: str, max_tokens: int, timeout: float) -> dict:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
    ).encode()
    request = urllib.request.Request(
        base_url.rstrip("/") + "/v1/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    first = None
    tokens = 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            for choice in chunk.get("choices") or []:
                text = choice.get("text") or ""
                if text:
                    tokens += 1
                    if first is None:
                        first = time.perf_counter()
    end = time.perf_counter()
    if first is None or tokens == 0:
        raise RuntimeError("server produced no text; check the prompt and --max-tokens")
    return {
        "ttft_s": first - start,
        "tpot_s": (end - first) / max(tokens - 1, 1),
        "tokens": tokens,
        "wall_s": end - start,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8360")
    parser.add_argument("--model", required=True, help="served model name")
    parser.add_argument("--prompt-words", type=int, default=512)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--requests", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600.0)
    args = parser.parse_args(argv)

    prompt = " ".join(["benchmark"] * args.prompt_words)
    samples = []
    for index in range(args.requests):
        try:
            samples.append(_stream_one(args.base_url, args.model, prompt, args.max_tokens, args.timeout))
        except urllib.error.URLError as exc:
            print(f"request {index} failed: {exc}", file=sys.stderr)
            return 2

    ttfts = [s["ttft_s"] for s in samples]
    tpots = [s["tpot_s"] for s in samples]
    wall = [s["wall_s"] for s in samples]
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "requests": len(samples),
        "prompt_words": args.prompt_words,
        "max_tokens": args.max_tokens,
        "ttft_s_median": statistics.median(ttfts),
        "tpot_s_median": statistics.median(tpots),
        "wall_s_median": statistics.median(wall),
        "samples": samples,
        "note": "smoke benchmark; C4 evidence requires the acceptance procedure",
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
