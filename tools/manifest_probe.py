#!/usr/bin/env python3
"""Summarise the ``TILEINFER_STEP_PREP_MANIFEST`` lines of one serving log.

R74 F4: ``tools/run_b2_step_prep.sh`` set ``TILEINFER_STEP_PREP_MANIFEST_EVERY=100`` but not
``TILEINFER_STEP_PREP_MANIFEST=1``, while ``tileinfer/bridge/qwen4_step_prep.py`` installs the
dump only under ``if env["manifest"]:`` -- so the hot-path self-proof produced **zero lines** in
four logs.  That is the one mechanism that proves "the code path ran" without a profiler.

This tool only parses; it does not decide.  ``tools/ab_analyze.py`` (M5) turns

    metadata_calls_delta  (final counter; 0 when no line exists)
    manifest_fallbacks    (gate + error counters, max over lines)
    manifest_lines        (how many lines the arm produced)

into an effectiveness gate: a fused arm must show calls > 0 and fallbacks == 0, a baseline arm
must show calls == 0.  ``environ`` only proves the variable was set; this proves the seam was hit.

    tools/manifest_probe.py .work/qwen4/logs/r60_fuse_1.log
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_PREFIX = "TILEINFER_STEP_PREP_MANIFEST "


def _counters(entry: dict) -> tuple[int, int]:
    c = entry.get("counters") or {}
    calls = int(c.get("metadata_calls") or 0)
    fallbacks = int(c.get("metadata_fallback_gate") or 0) + int(
        c.get("metadata_fallback_error") or 0
    )
    return calls, fallbacks


def probe_text(text: str) -> dict:
    calls: list[int] = []
    fallbacks: list[int] = []
    for line in text.splitlines():
        idx = line.find(_PREFIX)
        if idx < 0:
            continue
        try:
            entry = json.loads(line[idx + len(_PREFIX):].strip())
        except json.JSONDecodeError:
            continue
        if not isinstance(entry, dict):
            continue
        c, f = _counters(entry)
        calls.append(c)
        fallbacks.append(f)
    return {
        "lines": len(calls),
        "metadata_calls": max(calls) if calls else 0,
        "metadata_calls_min": min(calls) if calls else 0,
        "fallbacks": max(fallbacks) if fallbacks else 0,
    }


def probe_log(path: str | Path) -> dict:
    try:
        return probe_text(Path(path).read_text(errors="replace"))
    except OSError:
        return {"lines": 0, "metadata_calls": 0, "metadata_calls_min": 0, "fallbacks": 0}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    args = ap.parse_args()
    print(json.dumps(probe_log(args.log), sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
