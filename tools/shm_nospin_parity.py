#!/usr/bin/env python3
"""Fixed-prompt token parity between two serving arms (same host, same checkpoint).

The SHM no-spin fix changes *when* a worker thread sleeps, not any arithmetic, so the served
token stream must be bit-identical.  Greedy decoding is the strict check (any changed logit can
flip an argmax), and a fixed-seed sampled run is the second one because it also exercises the
per-request RNG.  Token ids are compared, not text: detokenisation can hide a divergence.

    python tools/shm_nospin_parity.py --base http://127.0.0.1:18310 --out arm0.json
    python tools/shm_nospin_parity.py --compare arm0.json arm1.json

Exit code 0 = identical, 1 = different (so a runner can gate on it).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures the "
    "inter-token interval of a decode step on an accelerator. "
)

#: Fixed prompts, each with a unique opening so the model cannot collapse them to one context.
PROMPTS = (
    "Parity probe 01. " + FILLER * 3,
    "Parity probe 02: name three prime numbers and explain why 2 is special. " + FILLER * 2,
    "Parity probe 03. " + FILLER,
    "Parity probe 04: write one sentence about shared memory in a worker process. " + FILLER * 2,
    "Parity probe 05. " + FILLER * 2,
    "Parity probe 06: count from one to five, then stop. " + FILLER,
)

#: (name, sampling body).  Greedy first: it is the strict one.
MODES = (
    ("greedy", {"temperature": 0.0}),
    ("seeded", {"temperature": 0.8, "top_p": 0.95, "seed": 20261210}),
)


def ask(base: str, model: str, prompt: str, sampling: dict, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": False,
        **sampling,
    }
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as exc:
        # The body says which model name the server expects; without it a 404 is a guessing game.
        print(f"[parity] HTTP {exc.code} for model={model!r}: "
              f"{exc.read()[:400].decode('utf-8', 'replace')}", file=sys.stderr)
        raise
    with resp:
        obj = json.loads(resp.read().decode())
    choice = (obj.get("choices") or [{}])[0]
    return {
        "text": choice.get("text"),
        "token_ids": choice.get("token_ids"),
        "finish_reason": choice.get("finish_reason"),
        "usage": obj.get("usage"),
    }


def digest(rows: list[dict]) -> str:
    ids = [row.get("token_ids") for row in rows]
    return hashlib.sha256(json.dumps(ids, sort_keys=True).encode()).hexdigest()


def run(base: str, model: str, out: str, max_tokens: int) -> int:
    rows = []
    for name, sampling in MODES:
        for i, prompt in enumerate(PROMPTS):
            got = ask(base, model, prompt, sampling, max_tokens)
            row = {"mode": name, "prompt": i, **got}
            rows.append(row)
            print(
                f"[parity] {name} p{i} tokens={None if got['token_ids'] is None else len(got['token_ids'])} "
                f"finish={got['finish_reason']}",
                flush=True,
            )
            if got["token_ids"] is None:
                print("[parity] WARNING: server returned no token_ids; text is the fallback",
                      file=sys.stderr)
    blob = {"base": base, "model": model, "max_tokens": max_tokens, "rows": rows}
    with open(out, "w") as fh:
        json.dump(blob, fh, indent=1)
    print(f"[parity] sha256(token_ids)={digest(rows)} -> {out}")
    return 0


def compare(a: str, b: str) -> int:
    left = json.load(open(a))
    right = json.load(open(b))
    rows_a, rows_b = left["rows"], right["rows"]
    if len(rows_a) != len(rows_b):
        print(f"DIFFERENT: {len(rows_a)} vs {len(rows_b)} rows")
        return 1
    bad = 0
    for ra, rb in zip(rows_a, rows_b):
        key = f"{ra['mode']} p{ra['prompt']}"
        ids_ok = ra.get("token_ids") == rb.get("token_ids")
        text_ok = ra.get("text") == rb.get("text")
        if not ids_ok:
            bad += 1
            da, db = ra.get("token_ids") or [], rb.get("token_ids") or []
            first = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), min(len(da), len(db)))
            print(f"DIFFERENT {key}: first divergence at token {first} "
                  f"({da[first:first + 3] if first < len(da) else 'EOF'} vs "
                  f"{db[first:first + 3] if first < len(db) else 'EOF'})")
        elif not text_ok:
            bad += 1
            print(f"DIFFERENT {key}: same token ids, different text (detokenisation only)")
    print(f"rows={len(rows_a)} token_ids_identical={len(rows_a) - bad}/{len(rows_a)}")
    print(f"sha256 a={digest(rows_a)}")
    print(f"sha256 b={digest(rows_b)}")
    print("PARITY " + ("OK" if bad == 0 else f"FAILED ({bad} rows)"))
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18310")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--out", default=None)
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), default=None)
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    if not args.out:
        ap.error("--out is required unless --compare is used")
    return run(args.base, args.model, args.out, args.max_tokens)


if __name__ == "__main__":
    sys.exit(main())
