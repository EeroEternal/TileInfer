#!/usr/bin/env python3
"""Does a grid barrier on Ascend 950PR also make GM writes *visible*?

Why this exists
---------------
`benchmarks/probes/tilelang_barrier_price.py` proved `ascend_sync_inter_arrive/wait`
executes, costs 0.15-0.25 us, and scales linearly.  It did **not** prove the part
that actually decides whether `hc_mix`'s down+up can be one kernel: the barrier
synchronises *arrival*, it says nothing about whether the AIV store of block i
(`PIPE_MTE3`) has reached a point where block j's `PIPE_MTE2` load can see it.
CANN's `sync.h` says mode 0 is "cross-AI-Core synchronization of all AICs or all
AIVs"; it does not promise data visibility, and `asc_sync_data_barrier(DSB_DDR)`
exists as a separate memory fence, which is a hint that the two are not the same
thing.  A fused `hc_mix` is only possible if write -> barrier -> read is correct
for **all** reader/writer pairs, so this probe is the gate: fail here and the
whole TileLang fusion is dead.

Kernel (deliberately dumb: no arithmetic to be wrong about)
-----------------------------------------------------------
`G` blocks.  Each block:
  1. copies its own `IN[bx]` row (host-filled, value = bx) into UB and stores it
     to its own GM slot `S[bx]`   (the producer side, `PIPE_MTE3`);
  2. the barrier under test;
  3. copies **every** slot `S[j]`, j = 0..G-1, out to `OUT[bx, j]`.

The host then checks `OUT[i, j] == j` for every (i, j).  `S` is pre-filled with
NaN so a slot that was never written (or read before it was written) cannot
accidentally compare equal.  Because every block reads every slot, one bad
visibility edge fails the test; and because the value is the producer's own id,
a stale read is identified exactly (the host prints `i, j, got, want`).

Variants (all with the same payload and the same grid):
  * `nobar`      - the control: no barrier at all.  This *must* fail at least
                   some of the time; if it "passes" the probe is not sensitive
                   and the pass of the other arms means nothing.
  * `mte3`       - `T.ascend_sync_inter_arrive("PIPE_MTE3", 0)` right after the
                   store, then `..._wait("PIPE_MTE3", 0)` before the reads.
  * `mte3_drain` - the same, plus an in-core `PIPE_ALL` barrier before the arrive.
  * `gemm`       - the shape the real fused kernel uses: a bf16 GEMM into L0C,
                   `dual_copy` L0C->UB, `dual_copy` UB->GM, barrier, then read
                   the other blocks' GEMM results back.  This is the arm whose
                   result decides the design: if only the pure-copy arm works,
                   the fix is still available (put the store before the arrive in
                   the same AIV stream), but it must be measured, not assumed.

Usage (needs one free card):

    tools/device_lane.py --cards 1 --wait-min 30 -- \
        .work/qwen4/venv/bin/python benchmarks/probes/tilelang_gm_visibility.py \
            --check --grid 28 --payload 2048 --json artifacts/...

`--compile-only` builds and dumps the generated CCE for source inspection without
touching a device.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

import torch
import torch_npu  # noqa: F401  (registers torch.npu)
import tilelang
import tilelang.ascend.language as T

# Host g++ is 10.3 and its libstdc++ lacks std::bit_cast, which
# tl_templates/ascend/numeric_limits.h requires (docs/optimization-lessons-deepseek.md).
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]
#: Payload of one delay round trip (32 KiB).  A GM->UB->GM trip of this size is ~2 us, so the
#: `l` arm pushes block 0's store ~60 us past everyone else's.
DLEN = 8192


#: Variant name = <wait-pipe><suffixes>.  ``mte3`` waits on the pipe the *producer*
#: used; ``mte2`` waits on the pipe the *consumer* is about to use.  ``r`` = the read
#: order is rotated per block (so the first read is not always slot 0 -- the first
#: version showed that the only ever-stale slot was j=0, i.e. the read that was issued
#: before the flag, which is a *position* artefact and would have hidden a broken arm).
#: ``d`` = each block delays its own store by ``bx % 4`` extra 8 KiB GM->GM round trips,
#: which skews the store times; a barrier that does not actually order the load then
#: fails loudly instead of passing on timing luck.
def _parse(variant: str) -> tuple[str, bool, bool, bool]:
    """``(wait_pipe, rotate, skew, late)`` from the variant name."""
    wait = "PIPE_MTE3" if variant.startswith("mte3") else ("PIPE_MTE2" if variant.startswith("mte2") else "")
    rest = variant[len("mte3") if wait == "PIPE_MTE3" else len("mte2"):] if wait else variant
    return wait, "r" in rest, "d" in rest, "l" in rest


def build_copy(grid: int, payload: int, variant: str):
    """Pure-copy visibility kernel: write own slot -> barrier -> read all slots."""
    wait_pipe, rotate, skew, late = _parse(variant)

    @T.prim_func
    def main(IN: T.Tensor((grid, payload), "float32"),
             DLY: T.Tensor((grid, DLEN), "float32"),
             S: T.Tensor((grid, payload), "float32"),
             OUT: T.Tensor((grid, grid, payload), "float32")):
        with T.Kernel(grid) as bx:
            ubw = T.alloc_shared((payload,), "float32")
            ubr = T.alloc_shared((payload,), "float32")
            ubd = T.alloc_shared((DLEN,), "float32")
            T.copy(IN[bx, 0:payload], ubw)
            # The delay must come *before* this block's store, or it delays nothing --
            # the first version put it after and every arm "passed", which is exactly how a
            # probe lies.
            if skew:
                # every block delays by a *different* amount (0 .. 27 round trips)
                for _d in T.serial(bx):
                    T.copy(DLY[0, 0:DLEN], ubd)
                    T.copy(ubd, DLY[bx, 0:DLEN])
            if late:
                # only block 0 is late: its slot is the one every block reads *first*, so a
                # barrier that does not actually order the load shows up as 27 stale reads
                # instead of a timing coincidence.  This is the sensitivity control.
                if bx == 0:
                    for _l in T.serial(64):
                        T.copy(DLY[0, 0:DLEN], ubd)
                        T.copy(ubd, DLY[0, 0:DLEN])
            T.copy(ubw, S[bx, 0:payload])
            if wait_pipe:
                # Producer side: ``arrive`` on the pipe that owns the store (MTE3), so the
                # store is ordered before the arrival.  Consumer side: ``wait`` on the pipe
                # the next *load* uses (MTE2).  Waiting on MTE3 blocks only the store pipe,
                # which leaves the load free to be issued before the flag -- measured.
                T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                T.ascend_sync_inter_wait(wait_pipe, 0)
            for jj in T.serial(grid):
                j = (bx + jj) % grid if rotate else jj
                T.copy(S[j, 0:payload], ubr)
                T.copy(ubr, OUT[bx, j, 0:payload])

    return main


def build_gemm(grid: int, bm: int, bn: int, k: int, variant: str):
    """The production shape: GEMM -> L0C -> UB -> GM, barrier, read others' results."""

    @T.prim_func
    def main(A: T.Tensor((bm, k), "bfloat16"),
             B: T.Tensor((bn, k), "bfloat16"),
             C: T.Tensor((grid * bm, bn), "float32"),
             OUT: T.Tensor((grid, grid * bm, bn), "float32")):
        with T.Kernel(grid) as bx:
            a_l1 = T.alloc_l1((bm, k), "bfloat16")
            b_l1 = T.alloc_l1((bn, k), "bfloat16")
            acc = T.alloc_l0c((bm, bn), "float32")
            ub = T.alloc_shared((bm // 2, bn), "float32")
            ubr = T.alloc_shared((bm // 2, bn), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, ub)
            T.dual_copy(ub, C[bx * bm:(bx + 1) * bm, 0:bn])
            if variant == "mte3":
                T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                T.ascend_sync_inter_wait("PIPE_MTE3", 0)
            elif variant == "mte3_drain":
                # `T.ascend_threadfence()` is NOT usable here: it lowers to a bare
                # `asc_threadfence()`, which only exists in the SIMT API headers, so the
                # CCE build fails ("no matching function for call").  The nearest exposed
                # fence is an in-core pipeline barrier; it is a *weaker* thing than a GM
                # flush, but it is the only one the frontend offers, so it is measured.
                T.ascend_pipe_barrier("PIPE_ALL")
                T.ascend_sync_inter_arrive("PIPE_MTE3", 0)
                T.ascend_sync_inter_wait("PIPE_MTE3", 0)
            elif variant != "nobar":
                raise ValueError(variant)
            for j in T.serial(grid):
                T.dual_copy(C[j * bm:(j + 1) * bm, 0:bn], ubr)
                T.dual_copy(ubr, OUT[bx, j * bm:(j + 1) * bm, 0:bn])

    return main


def compile_kernel(fn):
    return tilelang.compile(fn, out_idx=None, compile_flags=COMPILE_FLAGS)


def dump_source(kern, path: pathlib.Path) -> str:
    src = kern.get_kernel_source()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(src)
    return src


def check_copy(grid: int, payload: int, variant: str, dump: pathlib.Path) -> dict:
    kern = compile_kernel(build_copy(grid, payload, variant))
    src = dump_source(kern, dump / f"copy_{variant}_g{grid}.cpp")
    pos_store = src.find("asc_copy_ub2gm")
    pos_arr = src.find("asc_sync_inter_arrive")
    pos_wait = src.find("asc_sync_inter_wait")
    pos_read = src.find("asc_copy_gm2ub",
                        max(pos_wait, 0) if pos_wait >= 0 else max(pos_store, 0))
    order_ok = (pos_store >= 0 and pos_read > pos_store
                and (_parse(variant)[0] == ""
                     or (pos_store < pos_arr < pos_wait < pos_read)))
    torch.manual_seed(0)
    inp = torch.arange(grid, dtype=torch.float32, device="npu")[:, None].repeat(1, payload)
    s = torch.full((grid, payload), float("nan"), dtype=torch.float32, device="npu")
    out = torch.full((grid, grid, payload), float("nan"), dtype=torch.float32, device="npu")
    dly = torch.zeros((grid, DLEN), dtype=torch.float32, device="npu")
    ev0, ev1 = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
    ev0.record()
    kern(inp, dly, s, out)
    ev1.record()
    torch.npu.synchronize()
    us = ev0.elapsed_time(ev1) * 1000.0
    want = torch.arange(grid, dtype=torch.float32, device="npu")[None, :, None]
    ok_mat = (out == want).all(dim=2)                       # [i, j]
    bad = (~ok_mat).nonzero()
    res = {
        "variant": variant, "grid": grid, "payload": payload, "us": round(us, 2),
        "dtype": "float32", "path": "copy",
        "slots_total": int(ok_mat.numel()),
        "slots_ok": int(ok_mat.sum().item()),
        "pairs_total": int(out.numel()),
        "pairs_ok": int((out == want).sum().item()),
        "order_ok": bool(order_ok),
        "store_pos": pos_store, "arrive_pos": pos_arr, "wait_pos": pos_wait,
        "read_pos": pos_read,
        "src": str(dump / f"copy_{variant}_g{grid}.cpp"),
        "first_bad": [] if bad.numel() == 0 else
        [[int(i), int(j), float(out[i, j, 0].item())] for i, j in bad[:8].tolist()],
    }
    res["pass"] = bool(ok_mat.all().item())
    print(f"[copy/{variant}] pass={res['pass']} slots {res['slots_ok']}/{res['slots_total']} "
          f"{us:.1f}us order_ok={order_ok} order(store={pos_store},arr={pos_arr},"
          f"wait={pos_wait},read={pos_read})", flush=True)
    if res["first_bad"]:
        print(f"    first bad (i,j,got): {res['first_bad']}  (want j)", flush=True)
    return res


def check_gemm(grid: int, bm: int, bn: int, k: int, variant: str, dump: pathlib.Path) -> dict:
    kern = compile_kernel(build_gemm(grid, bm, bn, k, variant))
    src = dump_source(kern, dump / f"gemm_{variant}_g{grid}.cpp")
    pos_store = src.find("asc_copy_ub2gm")
    pos_arr = src.find("asc_sync_inter_arrive")
    pos_wait = src.find("asc_sync_inter_wait")
    pos_read = src.find("asc_copy_gm2ub", max(pos_wait, 0) if pos_wait >= 0 else 0)
    order_ok = (pos_store >= 0 and pos_read > pos_store
                and (variant == "nobar"
                     or (pos_store < pos_arr < pos_wait < pos_read)))
    torch.manual_seed(0)
    a = torch.randn(bm, k, device="npu", dtype=torch.bfloat16)
    b = torch.randn(bn, k, device="npu", dtype=torch.bfloat16)
    c = torch.full((grid * bm, bn), float("nan"), dtype=torch.float32, device="npu")
    out = torch.full((grid, grid * bm, bn), float("nan"), dtype=torch.float32, device="npu")
    kern(a, b, c, out)
    torch.npu.synchronize()
    # reference for block 0's own result (all blocks compute the same GEMM)
    ref = (a.float() @ b.float().T)
    ok_mat = torch.ones(grid, grid, dtype=torch.bool, device="npu")
    for j in range(grid):
        blk = out[:, j * bm:(j + 1) * bm, :]
        ok_mat[:, j] = torch.isclose(blk, ref[None, :, :], rtol=1e-3, atol=1e-3).all(dim=(1, 2))
    bad = (~ok_mat).nonzero()
    res = {
        "variant": variant, "grid": grid, "bm": bm, "bn": bn, "k": k,
        "dtype": "bfloat16", "path": "gemm",
        "slots_total": int(ok_mat.numel()), "slots_ok": int(ok_mat.sum().item()),
        "order_ok": bool(order_ok),
        "store_pos": pos_store, "arrive_pos": pos_arr, "wait_pos": pos_wait,
        "read_pos": pos_read,
        "src": str(dump / f"gemm_{variant}_g{grid}.cpp"),
        "nan_slots": int(torch.isnan(out).any(dim=2).any(dim=1).sum().item()),
        "first_bad": [] if bad.numel() == 0 else [[int(i), int(j)] for i, j in bad[:8].tolist()],
    }
    res["pass"] = bool(ok_mat.all().item())
    print(f"[gemm/{variant}] pass={res['pass']} slots {res['slots_ok']}/{res['slots_total']} "
          f"order_ok={order_ok} nan_slots={res['nan_slots']}", flush=True)
    if res["first_bad"]:
        print(f"    first bad (block,src_block): {res['first_bad']}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--grid", type=int, default=28)
    ap.add_argument("--payload", type=int, default=2048, help="float32 per block slot (8 KiB)")
    ap.add_argument("--bm", type=int, default=16)
    ap.add_argument("--bn", type=int, default=256)
    ap.add_argument("--k", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=3, help="repeat the whole check N times")
    ap.add_argument("--variants", default="nobar,mte3,mte2,mte3r,mte2r,mte3rd,mte2rd")
    ap.add_argument("--gemm-variants", default="nobar,mte3,mte3_drain")
    ap.add_argument("--only", default="", help="run exactly one arm: copy:<v> or gemm:<v>")
    ap.add_argument("--json", default="")
    ap.add_argument("--dump-dir", default="/tmp/tl_vis_src")
    args = ap.parse_args()

    dump = pathlib.Path(args.dump_dir)
    report = {"args": vars(args), "copy": [], "gemm": []}
    t0 = time.time()

    if args.compile_only:
        # Source-order audit only: no device, no tensors.
        for v in args.variants.split(","):
            k = compile_kernel(build_copy(args.grid, args.payload, v))
            src = dump_source(k, dump / f"copy_{v}_g{args.grid}.cpp")
            print(f"[compile/copy/{v}] {len(src.splitlines())} lines -> "
                  f"{dump}/copy_{v}_g{args.grid}.cpp", flush=True)
        for v in args.gemm_variants.split(","):
            k = compile_kernel(build_gemm(args.grid, args.bm, args.bn, args.k, v))
            src = dump_source(k, dump / f"gemm_{v}_g{args.grid}.cpp")
            print(f"[compile/gemm/{v}] {len(src.splitlines())} lines -> "
                  f"{dump}/gemm_{v}_g{args.grid}.cpp", flush=True)
        report["seconds"] = round(time.time() - t0, 1)
        if args.json:
            pathlib.Path(args.json).write_text(json.dumps(report, indent=1))
        return 0

    if args.check:
        if args.only:
            # One arm per process: a wrong barrier placement hangs the AIVs until the
            # device watchdog (~19 s) instead of returning an error, so the driver runs
            # each arm in its own process to keep one deadlock from eating the others.
            kind, _, var = args.only.partition(":")
            r = (check_copy(args.grid, args.payload, var, dump) if kind == "copy"
                 else check_gemm(args.grid, args.bm, args.bn, args.k, var, dump))
            report[kind].append(r)
            if args.json:
                pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
                pathlib.Path(args.json).write_text(json.dumps(report, indent=1))
            return 0
        for rep in range(args.reps):
            for v in args.variants.split(","):
                r = check_copy(args.grid, args.payload, v, dump)
                r["rep"] = rep
                report["copy"].append(r)
            for v in args.gemm_variants.split(","):
                r = check_gemm(args.grid, args.bm, args.bn, args.k, v, dump)
                r["rep"] = rep
                report["gemm"].append(r)
        if args.json:
            pathlib.Path(args.json).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(args.json).write_text(json.dumps(report, indent=1))
            print(f"wrote {args.json}", flush=True)
        return 0

    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
