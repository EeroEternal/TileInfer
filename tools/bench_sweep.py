#!/usr/bin/env python3
"""End-to-end metrics sweep: TTFT / TPOT / throughput at several concurrencies.

Why a separate tool: ``tools/ab_client.py`` exists to compare *two arms* at one fixed load,
so it reports a single TPOT and deliberately shares one prompt.  What is wanted here is the
service's own curve -- how first-token latency, inter-token latency and throughput move with
concurrency -- which needs per-request first-token timestamps and a per-concurrency summary.

Definitions (fixed here so numbers from different runs are comparable):

* TTFT  = request start -> first streamed content token, per request; reported p50/p90.
* TPOT  = median of that request's inter-token intervals (after the first token); the p50/p90
          are taken over requests, so one slow request cannot move the whole figure.
* output throughput = total output tokens / wall clock of the whole concurrency level.
* total throughput  = (prompt + output tokens) / wall clock (prompt tokens are counted as the
          server sees them, from ``usage`` when present, else from the local tokenizer-free
          estimate -- the estimate is labelled so it is never confused with a measured count).

Arrival is closed-loop: ``--concurrency`` streams are kept in flight, a finished one is
replaced immediately, which is what a serving benchmark means by "at concurrency N".

    python tools/bench_sweep.py --base http://127.0.0.1:8001 --concurrency 1,4,8,16 \
        --requests 24 --out .work/qwen4/design/raw/e2e.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures the "
    "inter-token interval of a decode step on an accelerator. "
)


def make_prompt(tokens: int) -> str:
    reps = (tokens * 4) // len(FILLER) + 1
    return (FILLER * reps)[: tokens * 4]


def stream_once(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    stamps: list[float] = []
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                if (ch.get("text") or "") == "":
                    continue
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                stamps.append(now)
    end = time.perf_counter()
    # A chunk is **not** a token.  Speculative decoding streams the accepted tokens of one step
    # either as several chunks at the same instant or as one chunk carrying several tokens, so
    # "median gap between chunks" stops being a per-token latency: with two tokens per step it
    # alternates (step, ~0, step, ~0) and the median reports **half** the real step time, while
    # ``len(stamps)`` under-counts the tokens.  Both errors showed up in R131/R135/R136 (MTP
    # looked 20-49%% slower) and vanished once the counts came from ``usage``.
    tokens = int((usage or {}).get("completion_tokens") or 0) or len(stamps)
    decode_s = (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
    return {
        "ttft_ms": None if ttft is None else ttft * 1e3,
        "tpot_ms": (decode_s * 1e3 / (tokens - 1)) if tokens > 1 and decode_s > 0 else None,
        "out_tokens": tokens,
        "chunks": len(stamps),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "wall_ms": (end - t0) * 1e3,
    }


def pct(vals: list[float], q: float) -> float | None:
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round(q * (len(vals) - 1)))))
    return round(vals[idx], 3)


def run_level(base: str, model: str, prompt: str, conc: int, requests: int,
              max_tokens: int) -> dict:
    results: list[dict] = []
    lock = threading.Lock()
    next_id = [0]
    t_start = time.perf_counter()

    def worker():
        while True:
            with lock:
                if next_id[0] >= requests:
                    return
                next_id[0] += 1
            try:
                r = stream_once(base, model, prompt, max_tokens)
            except Exception as exc:  # noqa: BLE001
                r = {"error": f"{type(exc).__name__}: {exc}"}
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(conc)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t_start

    ok = [r for r in results if "error" not in r and r.get("tpot_ms")]
    out_tokens = sum(r.get("out_tokens") or 0 for r in ok)
    prompt_tokens = [r.get("prompt_tokens") for r in ok if r.get("prompt_tokens")]
    pt = statistics.median(prompt_tokens) if prompt_tokens else None
    return {
        "concurrency": conc,
        "requests": requests,
        "ok": len(ok),
        "failed": [r["error"] for r in results if "error" in r][:3],
        "wall_s": round(wall, 3),
        "ttft_p50_ms": pct([r["ttft_ms"] for r in ok], 0.50),
        "ttft_p90_ms": pct([r["ttft_ms"] for r in ok], 0.90),
        "tpot_p50_ms": pct([r["tpot_ms"] for r in ok], 0.50),
        "tpot_p90_ms": pct([r["tpot_ms"] for r in ok], 0.90),
        "out_tokens_per_s": round(out_tokens / wall, 1) if wall else None,
        "total_tokens_per_s": (
            round((out_tokens + (pt or 0) * len(ok)) / wall, 1) if wall else None
        ),
        "prompt_tokens_median": pt,
        "prompt_tokens_source": "server usage" if pt else "unavailable",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8001")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--concurrency", default="1,4,8,16")
    ap.add_argument("--requests", type=int, default=24)
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prompt = make_prompt(args.prompt_tokens)
    levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
    out = {"model": args.model, "isl": args.prompt_tokens, "osl": args.max_tokens,
           "requests_per_level": args.requests, "levels": []}
    for c in levels:
        for _ in range(args.warmup):          # keeps JIT/capture out of the sampled window
            run_level(args.base, args.model, prompt, c, min(c, 2), args.max_tokens)
        row = run_level(args.base, args.model, prompt, c, args.requests, args.max_tokens)
        out["levels"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
