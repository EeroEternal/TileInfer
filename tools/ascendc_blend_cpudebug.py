#!/usr/bin/env python
"""Prove the AscendC ``hc_combine`` blend slice on CPU -- no NPU, no bisheng, no torch_npu.

What it does
------------
1. builds ``research/src/tileinfer/kernels/ascendc/`` with ``build.sh cpu`` (g++ + CANN's CPU
   debug harness);
2. runs the real AscendC kernel through ``blend_binding.launch_cpu_debug`` on bf16 tensors;
3. compares against the pure-torch form of the same contract with ``torch.equal`` -- the
   acceptance gate ``hc_combine.py`` uses ("Bitwise, not approximate"), not an ULP threshold;
4. prints ``n_diff`` and ``max_abs`` per case and exits non-zero if any case differs.

One case per process
--------------------
CANN's CPU debug harness is one-shot: ``ICPU_RUN_KF`` forks one interpreter per block (x3 core
images), keeps a process-global print lock and leaves ``g_sysWorkspaceReserved`` behind, and a
*second* call in the same process hangs in ``pipe_read`` (measured).  So the driver runs each case
in a fresh child of itself (``--worker``), which also means the tensor data never has to cross a
process boundary: the worker builds the inputs from a seed, calls the kernel, and computes the
reference itself.

The reference is written the same way the kernel is written -- ``f32(residual) +
f32(block) * f32(injection)``, one rounding at the store -- but with torch's own bf16 rounding,
so an accidental FMA or an early narrowing in the kernel shows up as ``n_diff > 0``.

Usage
-----
    python tools/ascendc_blend_cpudebug.py                # rows 1, 2, 4 + one grid-stride case
    python tools/ascendc_blend_cpudebug.py --rows 64 --block-dim 4
    python tools/ascendc_blend_cpudebug.py --no-build --quiet

Runtime note: cost is linear in ``block_dim`` (three interpreter forks per block); ``--block-dim``
smaller than ``rows`` exercises the grid-stride loop that production needs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import tileinfer  # noqa: E402

# The kernel lives in the research overlay (research/src/tileinfer/...), exactly like
# tileinfer.kernels.{attention,gdn,moe,sampling}; conftest.py wires it the same way for pytest.
_RESEARCH_SRC = REPO / "research" / "src"
if _RESEARCH_SRC.is_dir():
    _overlay = str(_RESEARCH_SRC / "tileinfer")
    if _overlay not in tileinfer.__path__:
        tileinfer.__path__.append(_overlay)

import torch  # noqa: E402

from tileinfer.kernels.ascendc import blend_binding as bb  # noqa: E402


def _tensors(spec: dict):
    """Deterministic inputs: the worker rebuilds exactly what the driver built."""
    rows, seed = int(spec["rows"]), int(spec["seed"])
    hc, gd, d = bb.HC, bb.H, bb.D
    g = torch.Generator().manual_seed(seed)
    if spec["strided"]:
        # stride(0) = 2*D: the vendor only requires unit inner strides and the design forbids a
        # .contiguous() copy, so the binding must carry the stride through (design §3).
        buf = torch.randn(rows, 2 * d, generator=g, dtype=torch.bfloat16)
        residual = buf.as_strided((rows, d), (2 * d, 1))
    else:
        residual = torch.randn(rows, d, generator=g, dtype=torch.bfloat16)
    block = torch.randn(rows, gd, generator=g, dtype=torch.bfloat16)
    inj = (
        torch.randn(rows, hc, generator=g, dtype=torch.bfloat16)
        if spec["has_inj"]
        else None
    )
    out = torch.zeros(rows, d, dtype=torch.bfloat16)
    return residual, block, inj, out


def worker(spec: dict) -> int:
    """Run one case in this fresh process and print a single JSON result line."""
    residual, block, inj, out = _tensors(spec)
    ref = bb.reference(residual, block, inj)
    bd = int(spec["block_dim"] or 0) or int(spec["rows"])
    t0 = time.perf_counter()
    rc = bb.launch_cpu_debug(residual, block, inj, out, block_dim=bd)
    secs = time.perf_counter() - t0
    res = {
        "rows": int(spec["rows"]),
        "has_inj": bool(spec["has_inj"]),
        "strided": bool(spec["strided"]),
        "block_dim": bd,
        "n_diff": int((out != ref).sum()),
        "max_abs": float((out.float() - ref.float()).abs().max()) if out.numel() else 0.0,
        "equal": bool(torch.equal(out, ref)),
        "secs": secs,
        "rc": int(rc is not None),
    }
    print("RESULT " + json.dumps(res), flush=True)
    return 0


def run_case(spec: dict) -> dict:
    """Dispatch one case to a fresh interpreter: the harness cannot be called twice in a process."""
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--worker", json.dumps(spec)],
        capture_output=True,
        text=True,
        cwd=str(bb.BUILD_DIR),  # the harness writes cceprint/npuchk/stub_reg.log into the cwd
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
    raise RuntimeError(f"worker for {spec} produced no result (rc={proc.returncode}):\n{tail}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--rows", type=int, action="append", default=None,
                    help="row counts to test (repeatable); default 1, 2, 4")
    ap.add_argument("--block-dim", type=int, default=None,
                    help="blocks to launch; default = rows (one block per row)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-build", action="store_true", help="use the existing .so")
    ap.add_argument("--no-injection", action="store_true", help="skip the injection=None arm")
    ap.add_argument("--no-grid-stride", action="store_true", help="skip the fewer-blocks case")
    ap.add_argument("--strided", action="store_true", help="also test stride(0) = 2*D")
    ap.add_argument("--quiet", action="store_true", help="drop the harness chatter")
    args = ap.parse_args()

    if args.worker:
        if args.quiet:
            sys.stdout = open(os.devnull, "w")
        return worker(json.loads(args.worker))

    if not args.no_build:
        print(f"[build] bash {bb.HERE / 'build.sh'} cpu")
        bb.build("cpu")
        print(f"[build] {bb.CPU_SO}")

    rows_list = args.rows or [1, 2, 4]
    specs = []
    for rows in rows_list:
        specs.append({"rows": rows, "has_inj": True, "strided": False,
                      "seed": args.seed, "block_dim": args.block_dim})
        if not args.no_injection:
            specs.append({"rows": rows, "has_inj": False, "strided": False,
                          "seed": args.seed + 1, "block_dim": args.block_dim})
    if args.strided:
        specs.append({"rows": rows_list[-1], "has_inj": True, "strided": True,
                      "seed": args.seed + 2, "block_dim": args.block_dim})
    if not args.no_grid_stride and args.block_dim is None and rows_list[-1] > 1:
        specs.append({"rows": rows_list[-1], "has_inj": True, "strided": False,
                      "seed": args.seed + 3, "block_dim": 1})

    print(f"{'rows':>5} {'inj':>3} {'str':>3} {'blocks':>6} {'n_diff':>7} {'max_abs':>10} "
          f"{'equal':>5} {'secs':>6}")
    ok = True
    results = []
    for spec in specs:
        r = run_case(spec)
        results.append(r)
        ok &= r["equal"]
        print(f"{r['rows']:>5} {int(r['has_inj']):>3} {int(r['strided']):>3} {r['block_dim']:>6} "
              f"{r['n_diff']:>7} {r['max_abs']:>10.3e} {str(r['equal']):>5} {r['secs']:>6.2f}")

    total_diff = sum(r["n_diff"] for r in results)
    worst = max(r["max_abs"] for r in results)
    print(f"\n{len(results)} case(s), {sum(r['rows'] * bb.D for r in results)} elements, "
          f"n_diff={total_diff}, max_abs={worst:.3e}")
    if ok:
        print("PASS: every case torch.equal to the pure-torch reference")
    else:
        print("FAIL: the AscendC kernel is not bitwise equal to the reference")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
