#!/usr/bin/env python3
"""Rebuild the trace cache for an arbitrary capture and print the idle budget.

Why: the loop's last step ("re-monitor after a change") needs the *same* budget
(B1 peer wait / B2 comm hand-off / B3 embed cluster / B4 QSA seam / B5 prep / B6 sampler)
that we used to prioritize, or the before/after numbers are not comparable.  The two
existing scripts hard-code the R49 trace directories, so re-running them on a fresh
capture required editing them -- which is exactly how口径 drift starts.

    tools/budget_report.py --trace .work/qwen4/profile/raw/trace/<new> --group ours

R74 F13: this script used to do ``idle = load_module("r68_idle", ...); return idle.main()``,
but ``r68_idle.py`` has no ``main`` -- it is an ``if __name__ == "__main__":`` argparse block.
Every invocation therefore died with ``AttributeError`` (rc=1) before computing anything, and
``tools/capture_profile.sh`` still tells the reader to run it.  The fixed entry runs the script
as a real subprocess (same interpreter) and propagates its return code verbatim, so a failure
stays visible instead of being swallowed.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / ".work/qwen4/design/raw"


def load_module(name: str, path: Path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_idle(group: str, extra: list[str] | None = None) -> int:
    """Run ``r68_idle.py`` as a script and propagate its exit code (R74 F13 / R75 M3)."""
    script = RAW / "r68_idle.py"
    if not script.exists():
        print(f"[idle] missing {script}", file=sys.stderr)
        return 2
    cmd = [sys.executable, str(script), "--group", group, "--all"]
    if extra:
        cmd.extend(extra)
    proc = subprocess.run(cmd, cwd=str(ROOT))
    return int(proc.returncode)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True,
                    help="capture root (contains rank{0,1}_*/.../mindstudio_profiler_output)")
    ap.add_argument("--group", default="ours", choices=("ours", "vendor"))
    ap.add_argument("--cache", default=None, help="override output npz path")
    ap.add_argument("--skip-cache", action="store_true")
    args = ap.parse_args(argv)

    if not args.skip_cache:
        loader = load_module("r49_load", RAW / "r49_load.py")
        out = loader.load_group(args.group, str(Path(args.trace).resolve()))
        print(f"[cache] {out}", flush=True)
    else:
        # Do not import the loader at all: --skip-cache must work on a box (or with a RAW)
        # where r49_load.py is absent, which is exactly what R74 F13 exercised.
        print("[cache] skipped; r68_idle.py will read the existing npz", flush=True)

    # r68_idle.py reads the npz via R49's group cache name, so a custom --cache only
    # affects the loader; keep one name to avoid a silent口径 mismatch.
    return run_idle(args.group)


if __name__ == "__main__":
    raise SystemExit(main())
