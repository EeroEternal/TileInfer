"""The one question the rest of the fused kernel rests on, asked as a control that can fail.

Production shape, minimum parts: **one** block publishes a value to GM, every block then
reads it, and only the *ordering* differs between the arms.

    arm ``nobar``  store -> read            (no barrier at all: the negative control)
    arm ``mte3``   store -> arrive(MTE3) -> wait(MTE3) -> read
    arm ``mte2``   store -> arrive(MTE3) -> wait(MTE2) -> read   (what the kernel emits)

Readers do **not** write anything before reading, and the reader has no local store to
wait on: that was the flaw in the first probe -- every block stored to its own slot before
reading, so the intra-core "store completed" wait in front of each load ordered the whole
grid by accident and even the no-barrier arm passed.  Here the producer is also the only
block that does work first (64 x 32 KiB GM round trips, ~100 us), so a reader that is not
actually held at the flag reads a slot that is still NaN.

Run:  tools/device_lane.py --cards 1 --wait-min 30 -- \
          artifacts/tilelang_hc_fuse_20261210/env.sh \
          .work/qwen4/venv/bin/python benchmarks/probes/tilelang_gm_handoff.py --arms nobar,mte2
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

import tilelang  # noqa: E402
import tilelang.ascend.language as T  # noqa: E402

COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]
DLEN = 8192      # 32 KiB per delay round trip
PAYLOAD = 2048   # 8 KiB published value


def build(grid: int, arm: str, delay_reps: int):
    wait_pipe = {"nobar": None, "mte3": "PIPE_MTE3", "mte2": "PIPE_MTE2"}[arm]

    @T.prim_func
    def main(DLY: T.Tensor((grid, DLEN), "float32"),
             VAL: T.Tensor((DLEN,), "float32"),
             S: T.Tensor((1, PAYLOAD), "float32"),
             OUT: T.Tensor((grid, PAYLOAD), "float32")):
        with T.Kernel(grid) as bx:
            ub = T.alloc_shared((DLEN,), "float32")
            ubv = T.alloc_shared((PAYLOAD,), "float32")
            T.copy(DLY[bx, 0:DLEN], ub)
            if bx == 0:
                for _ in T.serial(delay_reps):
                    T.copy(DLY[bx, 0:DLEN], ub)
                    T.copy(ub, DLY[bx, 0:DLEN])
                T.copy(VAL[PAYLOAD:2 * PAYLOAD], ubv)
                T.copy(ubv, S[0, 0:PAYLOAD])
            if wait_pipe is not None:
                T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                T.ascend_sync_inter_wait(wait_pipe, 0)
            T.copy(S[0, 0:PAYLOAD], ubv)
            T.copy(ubv, OUT[bx, 0:PAYLOAD])
    return main


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="nobar,mte3,mte2")
    ap.add_argument("--grid", type=int, default=28)
    ap.add_argument("--delay-reps", type=int, default=64)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    out = {}
    for arm in [v.strip() for v in a.arms.split(",") if v.strip()]:
        kern = tilelang.compile(build(a.grid, arm, a.delay_reps), out_idx=None,
                                compile_flags=COMPILE_FLAGS)
        src = kern.get_kernel_source()
        dly = torch.ones((a.grid, DLEN), dtype=torch.float32, device="npu")
        val = torch.arange(2 * PAYLOAD, dtype=torch.float32, device="npu")
        for attempt in range(3):        # a race may pass once; run it a few times
            s = torch.full((1, PAYLOAD), float("nan"), dtype=torch.float32, device="npu")
            res = torch.full((a.grid, PAYLOAD), float("nan"), dtype=torch.float32, device="npu")
            for _ in range(3):          # warm: JIT module load + first touch
                kern(dly, val, s, res)
            torch.npu.synchronize()
            kern(dly, val, s, res)
            torch.npu.synchronize()
            want = val[PAYLOAD:2 * PAYLOAD]
            ok = int((res == want.unsqueeze(0)).all(dim=1).sum().item())
            stale = int(torch.isnan(res).all(dim=1).sum().item())
            ts = []
            for _ in range(a.iters):
                e0 = torch.npu.Event(enable_timing=True)
                e1 = torch.npu.Event(enable_timing=True)
                e0.record(); kern(dly, val, s, res); e1.record()
                torch.npu.synchronize()
                ts.append(e0.elapsed_time(e1) * 1000.0)
            us = statistics.median(ts)
            print(f"[{arm}] rows_ok {ok}/{a.grid} stale_nan_rows={stale} {us:7.1f}us "
                  f"arrive={src.count('asc_sync_inter_arrive')} "
                  f"wait={src.count('asc_sync_inter_wait')}", flush=True)
            out.setdefault(arm, []).append(
                {"rows_ok": ok, "stale": stale, "us": round(us, 2)})
        print(f"[{arm}] visible={all(r['rows_ok'] == a.grid for r in out[arm])}", flush=True)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
