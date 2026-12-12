#!/usr/bin/env python3
"""Recompute an arm's liveness from its own log, using the exact feature field.

Why this exists: the live detector in ``tools/run_b2_step_prep.sh`` first matched with

    step[._]prep[^:]*: *installed | feature=step_prep.*installed | installed.*step[._]prep

and the third alternative matches the *neighbouring* field on the same line --
``hc_mix=installed(mode=auto; ...) ... step_prep=not-requested(...)`` -- so a **baseline**
arm that had correctly *not* installed the capability was recorded as ``installed``.
That is the one failure this field exists to prevent (a false negative becomes a false
positive about which arm ran), so the recorded value cannot be trusted once it disagrees
with the exact field.

This tool does not judge performance; it only re-derives a label from a strictly more
specific pattern: ``step_prep=<state>``.  Both values are kept, so the disagreement stays
visible instead of being overwritten.

    tools/relabel_liveness.py --jsonl raw/R60_b2.jsonl --logs .work/qwen4/logs \\
        --out raw/R60_b2.relabeled.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from liveness_probe import probe_log  # noqa: E402  (single source of truth, R75 M1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--pattern", default="r60_{arm}_{round}.log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.jsonl).read_text().splitlines() if l.strip()]
    out = []
    disagree = 0
    for r in rows:
        log = Path(args.logs) / args.pattern.format(arm=r["arm"], round=r["round"])
        exact = probe_log(log) if log.exists() else "unknown"
        rec = dict(r)
        rec["liveness_recorded"] = r.get("liveness")
        rec["liveness"] = exact
        if exact != "unknown" and exact != r.get("liveness"):
            disagree += 1
        out.append(rec)

    Path(args.out).write_text("\n".join(json.dumps(r, sort_keys=True) for r in out) + "\n")
    print(f"rows={len(out)} rewritten={disagree} -> {args.out}")
    for r in out:
        print(f"  {r['arm']:<5} r{r['round']}  recorded={r.get('liveness_recorded'):<10} "
              f"exact={r['liveness']:<10} qsa={r['qsa']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
