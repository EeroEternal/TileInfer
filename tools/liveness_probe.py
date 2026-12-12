#!/usr/bin/env python3
"""Derive one arm's step-prep liveness from its own log, using the exact feature field.

R74 F1: the old detector in ``tools/run_b2_step_prep.sh`` matched

    step[._]prep[^:]*: *installed | feature=step_prep\\b.*installed | installed.*step[._]prep

and the third alternative matched the *neighbouring* field on the same line --
``hc_mix=installed(mode=auto; ...) ... step_prep=not-requested(...)`` -- so a baseline arm that
had correctly *not* installed the capability was recorded as ``installed``.  Every pair was then
discarded at judgement time (fail-closed) or, after a hand relabel, one pair was enough to PASS
(fail-open).  Both directions are fixed by parsing only ``step_prep=<state>``.

Observed states (``tileinfer/bridge/qwen4_step_prep.py``):

    installed                    -> "installed"   (the seam is bound)
    not-requested                -> "disabled"    (switch off / no opt-in)
    requested-but-not-installed  -> "disabled"    (asked for, refused: the false-negative case)
    anything else / absent       -> "unknown"     (no evidence is *not* evidence of clean)
    two different states in one log -> "conflict" (two processes disagree)

``unknown``/``conflict`` are deliberately not mapped onto either side: the judge turns them into
INVALID for that round (M1), and ``run_b2_step_prep.sh`` refuses to measure after seeing them.

    tools/liveness_probe.py .work/qwen4/logs/r60_base_1.log   # prints "disabled"
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# Only the field itself, and only the token right after it.  ``[a-z-]`` cannot cross a space or
# a ``(``, so ``hc_mix=installed`` can never be read as a step-prep state.
_EXACT = re.compile(r"step_prep=([a-z-]+)")

_MAP = {
    "installed": "installed",
    "not-requested": "disabled",
    "requested-but-not-installed": "disabled",
}


def probe_text(text: str) -> str:
    """Return installed / disabled / unknown / conflict for one log body."""
    seen = {_MAP.get(m, "unknown") for m in _EXACT.findall(text)}
    if not seen:
        return "unknown"
    if len(seen) == 1:
        return next(iter(seen))
    return "conflict"


def probe_log(path: str | Path) -> str:
    try:
        return probe_text(Path(path).read_text(errors="replace"))
    except OSError:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", help="serving log for one arm")
    args = ap.parse_args()
    print(probe_log(args.log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
