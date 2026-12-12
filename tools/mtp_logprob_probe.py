"""Forensic probe: was the MTP divergence the draft's fault, or the target's own numerics?

The trial's gate says the MTP arm's text differs from the non-MTP baseline for 7 of 8 prompts
while the server reports a 100 % draft acceptance rate.  Those two facts can only coexist if the
token that the MTP run emitted at the divergence point was *not* the target's argmax in that run
(acceptance would have rejected it) or *was* the target's argmax (in which case the target's own
forward pass under verification differs from its forward pass under plain decode).

This probe answers it from the target's own logprobs: start one MTP server, replay the eight
consistency prompts with ``logprobs=5``, then (offline) look at the first position where the
token differs from the recorded baseline and check the emitted token's rank in the top-5 the
target reported for that position.

Usage:  python tools/mtp_logprob_probe.py --baseline <baseline_consistency.json> --out <json>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.mtp_trial import (  # noqa: E402
    CONSISTENCY_PROMPTS,
    DEFAULT_PORT,
    OSL,
    http_json,
    start_server,
    stop_server,
)

ARM = {"name": "mtp1_logprob", "spec": {"method": "mtp", "num_speculative_tokens": 1}}


def probe(baseline: pathlib.Path, out: pathlib.Path, port: int = DEFAULT_PORT) -> dict:
    out_dir = out.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    start = start_server(ARM, out_dir, port)
    result: dict = {"start": start, "cards": start.get("cards")}
    if not start.get("started"):
        result["error"] = start.get("first_error")
        return result
    base = f"http://127.0.0.1:{port}"
    model = start["model"]
    try:
        result["prompts"] = []
        for idx, prompt in enumerate(CONSISTENCY_PROMPTS):
            body = http_json(base + "/v1/completions", {
                "model": model,
                "prompt": prompt,
                "max_tokens": OSL,
                "temperature": 0.0,
                "ignore_eos": True,
                "stream": False,
                "seed": 0,
                "return_token_ids": True,
                "logprobs": 5,
            })
            choice = body["choices"][0]
            result["prompts"].append({
                "index": idx,
                "token_ids": choice.get("token_ids"),
                "text": choice.get("text"),
                "logprobs": choice.get("logprobs"),
            })
            print(f"p{idx}: {len(choice.get('token_ids') or [])} tokens", flush=True)
    finally:
        result["stop"] = stop_server(port=port)

    # offline comparison against the baseline arm of the trial run
    if baseline.exists():
        base_rows = json.loads(baseline.read_text())
        verdicts = []
        for b, m in zip(base_rows, result["prompts"]):
            bt = b.get("token_ids") or []
            mt = m.get("token_ids") or []
            first = next((i for i, (x, y) in enumerate(zip(bt, mt)) if x != y), None)
            entry = {"index": m["index"], "first_diff": first,
                     "same_text": b.get("text") == m.get("text")}
            if first is not None and m.get("logprobs"):
                content = m["logprobs"].get("content") or []
                if first < len(content):
                    cell = content[first]
                    emitted = cell.get("token")
                    top = cell.get("top_logprobs") or []
                    rank = next((r for r, item in enumerate(top)
                                 if item.get("token") == emitted), None)
                    entry.update({
                        "emitted": emitted,
                        "baseline_token": bt[first],
                        "emitted_logprob": cell.get("logprob"),
                        "top": [(item.get("token"), item.get("logprob")) for item in top[:3]],
                        "emitted_rank_in_top5": (None if rank is None else rank + 1),
                    })
            verdicts.append(entry)
        result["diff"] = verdicts
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False))
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    result = probe(args.baseline, args.out, args.port)
    print(json.dumps(result.get("diff") or result.get("error"), indent=1, ensure_ascii=False))
    return 0 if result.get("diff") else 1


if __name__ == "__main__":
    raise SystemExit(main())
