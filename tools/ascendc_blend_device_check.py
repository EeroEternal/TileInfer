#!/usr/bin/env python
"""The device-path check that has NOT run yet: run it the moment a card is free.

No NPU was available when the slice was built, so everything below is untested.  It is written
now, against the binding that exists, so that the first minute with a card produces the four
numbers the effort estimate is missing:

  1. correctness   -- ``torch.equal`` against the pure-torch reference on real bf16 device tensors;
  2. per-call cost -- median us/call over N calls on a plain ACLRT stream (empty-tensor baseline
                      included, because a 2-3 us launch overhead is the whole question at T=1);
  3. graph capture -- the same call inside ``torch.npu.graph``: does capture succeed, does replay
                      stay bitwise, and what does the replay cost;
  4. stream sanity -- the call must not synchronise: wall time of 100 enqueues without
                      ``synchronize`` must be far below 100 x the measured call time.

Prerequisite (once, on the card box):

    export ASCEND_HOME_PATH=/home/dlb/Ascend/install/cann-9.3.0
    cd .work/ascendc_blend
    cmake -S ../../research/src/tileinfer/kernels/ascendc -B cmbuild \\
          -DSOC_VERSION=Ascend950PR_9599 -DASCEND_CANN_PACKAGE_PATH=$ASCEND_HOME_PATH
    cmake --build cmbuild -j            # generates include/hc_combine_blend/aclrtlaunch_*.h
    # then link the host shim (see docs/topics/platform_facts.md §8; original docs/notes/ascendc_spike_20261211.md §5, 已归档)
    #   g++ -shared -fPIC research/src/tileinfer/kernels/ascendc/hc_combine_blend_launcher.cpp \\
    #       -I cmbuild/include/hc_combine_blend -I $ASCEND_HOME_PATH/include \\
    #       -L$ASCEND_HOME_PATH/lib64 -lascendcl -o .work/ascendc_blend/build/libhc_combine_blend_host.so

Usage: python tools/ascendc_blend_device_check.py [--rows 1,64,512] [--iters 100]
Exit codes: 0 pass, 1 the kernel is wrong, 2 the device path could not be exercised.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import tileinfer  # noqa: E402

_RESEARCH_SRC = REPO / "research" / "src"
if _RESEARCH_SRC.is_dir():
    _overlay = str(_RESEARCH_SRC / "tileinfer")
    if _overlay not in tileinfer.__path__:
        tileinfer.__path__.append(_overlay)

import torch  # noqa: E402

from tileinfer.kernels.ascendc import blend_binding as bb  # noqa: E402


def _why_not() -> str:
    if not bb.HOST_SO.exists():
        return f"{bb.HOST_SO} is missing -- build the host shim first (see the module docstring)"
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:
        return f"torch_npu import failed: {type(exc).__name__}: {exc}"
    if not torch.npu.is_available():
        return "torch.npu.is_available() is False"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,64,512")
    ap.add_argument("--iters", type=int, default=100)
    args = ap.parse_args()

    why = _why_not()
    if why:
        print(f"SKIP: {why}")
        return 2

    rows_list = [int(x) for x in args.rows.split(",") if x.strip()]
    ok = True
    print(f"{'rows':>5} {'n_diff':>7} {'max_abs':>10} {'calls us':>9} {'empty us':>9} "
          f"{'graph':>6} {'enqueue us':>10}")
    for rows in rows_list:
        g = torch.Generator().manual_seed(0)
        res = torch.randn(rows, bb.D, generator=g, dtype=torch.bfloat16).npu()
        blk = torch.randn(rows, bb.H, generator=g, dtype=torch.bfloat16).npu()
        inj = torch.randn(rows, bb.HC, generator=g, dtype=torch.bfloat16).npu()
        out = torch.zeros(rows, bb.D, dtype=torch.bfloat16).npu()
        ref = bb.reference(res.cpu(), blk.cpu(), inj.cpu())

        bb.launch_npu(res, blk, inj, out)          # warm: also does the one-time register
        torch.npu.synchronize()
        n_diff = int((out.cpu() != ref).sum())
        max_abs = float((out.cpu().float() - ref.float()).abs().max())
        ok &= n_diff == 0

        bb.launch_npu(res, blk, inj, out)          # time steady state
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.iters):
            bb.launch_npu(res, blk, inj, out)
        torch.npu.synchronize()
        calls_us = (time.perf_counter() - t0) / args.iters * 1e6

        # an out-of-place no-op of the same shape: how much of the above is the operator?
        t0 = time.perf_counter()
        for _ in range(args.iters):
            out.copy_(res)
        torch.npu.synchronize()
        empty_us = (time.perf_counter() - t0) / args.iters * 1e6

        # no synchronise inside the loop: if this is ~= calls_us the operator is synchronising
        t0 = time.perf_counter()
        for _ in range(args.iters):
            bb.launch_npu(res, blk, inj, out)
        enqueue_us = (time.perf_counter() - t0) / args.iters * 1e6
        torch.npu.synchronize()

        graph_ok = "n/a"
        try:
            gph = torch.npu.CUDAGraph()
            with torch.npu.graph(gph):
                bb.launch_npu(res, blk, inj, out)
            out.zero_()
            gph.replay()
            torch.npu.synchronize()
            graph_ok = "pass" if torch.equal(out.cpu(), ref) else "WRONG"
            ok &= graph_ok == "pass"
        except Exception as exc:                   # capture is the open question, not a gate
            graph_ok = f"fail:{type(exc).__name__}"

        print(f"{rows:>5} {n_diff:>7} {max_abs:>10.3e} {calls_us:>9.2f} {empty_us:>9.2f} "
              f"{graph_ok:>6} {enqueue_us:>10.2f}")
        del res, blk, inj, out

    print("\nPASS" if ok else "\nFAIL: device output is not bitwise equal to the reference")
    print("fill these four into the note's effort table: calls us, empty us, graph result, "
          "enqueue us (a slow enqueue means the shim synchronises)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
