#!/usr/bin/env python3
"""Price one grid-wide barrier on Ascend 950PR with TileLang-ascend.

Why this exists
---------------
`hc_mix`'s down/up dots cannot be fused into one kernel because `up` needs the
grid-wide reduction of `part`, which needs a grid barrier; Triton-ascend has
none.  TileLang-ascend exposes `T.ascend_sync_inter_arrive(pipe, flag_id)` /
`T.ascend_sync_inter_wait(pipe, flag_id)` (codegen: `asc_sync_inter_arrive` /
`asc_sync_inter_wait`, CANN `CrossCoreSetFlag/WaitFlag<mode=0, pipe>`), which
CANN documents as "cross-AI-Core synchronization of all AICs or all AIVs".
The open question is the *price*: `docs/design/hc_fuse3.md` §4.3 and
`docs/design/textgated_residual.md:150` both leave it unmeasured.

Kernel (deliberately minimal, shape identical across variants)
--------------------------------------------------------------
28 blocks (= 28 cube cores), each block runs the same two back-to-back
128x128x256 bf16 GEMMs; variant with N barriers executes N
``arrive+wait`` pairs between them.  Both gemms and the barrier are PIPE_M
tasks, so the scheduler cannot move the barrier off the critical path (it is
ordered between the two gemms on the same hardware pipe) and the baseline has
identical work.  delta = (t_N - t_0) / N is one barrier's price.

Usage (always through the device lane, needs one free card):

    tools/device_lane.py --cards 1 --wait-min 90 -- \
        .work/qwen4/venv/bin/python benchmarks/probes/tilelang_barrier_price.py --bench
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
import torch_npu  # noqa: F401  (registers torch.npu)
import tilelang
import tilelang.ascend.language as T

# Host g++ is 10.3 and its libstdc++ lacks std::bit_cast, which
# tl_templates/ascend/numeric_limits.h requires.  Bisheng must use the
# gcc-14 toolset headers; this is the documented qwen4 fix
# (docs/optimization-lessons-deepseek.md "一·补"), not a tilelang change.
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

BM, BN, K = 128, 128, 256
PIPE = "PIPE_M"  # arrive is ordered after the first gemm's PIPE_M work


def build(nb: int, grid: int, groups: int = 64):
    @T.prim_func
    def main(A: T.Tensor((BM, K), "bfloat16"),
             B: T.Tensor((BN, K), "bfloat16"),
             C: T.Tensor((grid * BM, BN), "float32")):
        with T.Kernel(grid) as bx:
            a_l1 = T.alloc_l1((BM, K), "bfloat16")
            b_l1 = T.alloc_l1((BN, K), "bfloat16")
            acc = T.alloc_l0c((BM, BN), "float32")
            ub = T.alloc_shared((BM // 2, BN), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            # groups x gemm before and after the barrier: each launch must be long
            # enough that host launch overhead (~15-20 us on this adapter) cannot
            # mask a device-side barrier.  Calibration showed 2 gemms (~3 us of
            # device work) measured as ~19 us => host-bound; 2*groups gemms moves
            # the comparison onto the device.
            for _ in T.serial(groups):
                T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            # One flag id per barrier: back-to-back pairs on the *same* flag are
            # collapsed by the scheduler (verified: N=2 emitted 1 pair), and
            # distinct ids also keep the hardware from coalescing the rounds.
            for i in T.unroll(nb, explicit=True):
                T.ascend_sync_inter_arrive(PIPE, i)
                T.ascend_sync_inter_wait(PIPE, i)
            for _ in T.serial(groups):
                T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, ub)
            T.dual_copy(ub, C[bx * BM:(bx + 1) * BM, 0:BN])
    return main


def kernel(nb: int, grid: int, groups: int = 64):
    return tilelang.compile(build(nb, grid, groups), out_idx=None, compile_flags=COMPILE_FLAGS)


def run_once(kern, a, b, c):
    kern(a, b, c)


def time_kernel(kern, a, b, c, reps: int, warmup: int = 20) -> list[float]:
    """Per-launch device time in us, launches enqueued back-to-back."""
    for _ in range(warmup):
        run_once(kern, a, b, c)
    torch.npu.synchronize()
    events = [torch.npu.Event(enable_timing=True) for _ in range(reps + 1)]
    for i in range(reps):
        events[i].record()
        run_once(kern, a, b, c)
    events[reps].record()
    torch.npu.synchronize()
    return [events[i].elapsed_time(events[i + 1]) * 1000.0 for i in range(reps)]


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def check_matmul() -> bool:
    """256x256x256 bf16 matmul, compare against torch (rtol=atol=1e-2)."""
    M, N, Kk = 256, 256, 256

    @T.prim_func
    def mm(A: T.Tensor((M, Kk), "bfloat16"),
           B: T.Tensor((N, Kk), "bfloat16"),
           C: T.Tensor((M, N), "float32")):
        with T.Kernel(1) as bx:
            a_l1 = T.alloc_l1((M, Kk), "bfloat16")
            b_l1 = T.alloc_l1((N, Kk), "bfloat16")
            acc = T.alloc_l0c((M, N), "float32")
            ub = T.alloc_shared((M // 2, N), "float32")
            T.copy(A, a_l1)
            T.copy(B, b_l1)
            T.gemm(a_l1, b_l1, acc, transpose_B=True, clear_accum=True)
            T.dual_copy(acc, ub)
            T.dual_copy(ub, C)
    kern = tilelang.compile(mm, out_idx=None, compile_flags=COMPILE_FLAGS)
    torch.manual_seed(0)
    a = torch.randn(M, Kk, device="npu", dtype=torch.bfloat16)
    b = torch.randn(N, Kk, device="npu", dtype=torch.bfloat16)
    c = torch.empty(M, N, device="npu", dtype=torch.float32)
    kern(a, b, c)
    torch.npu.synchronize()
    ref = a.float() @ b.float().T
    ok = bool(torch.allclose(c, ref, rtol=1e-2, atol=1e-2))
    print(f"[check] 256x256x256 bf16 matmul allclose(rtol=1e-2,atol=1e-2)={ok} "
          f"max_abs_err={(c - ref).abs().max().item():.3e} "
          f"first={c[0, 0].item():.4f} ref={ref[0, 0].item():.4f}", flush=True)
    return ok


def compile_only(grid: int = 28, ns=(0, 1, 2, 4, 8), groups: int = 64,
                 dump_dir: str = "/tmp/tl_barrier_src") -> dict:
    """Build every variant without a device and prove the barrier is between the gemms."""
    os.makedirs(dump_dir, exist_ok=True)
    out = {}
    for nb in ns:
        t0 = time.time()
        kern = kernel(nb, grid, groups)
        dt = time.time() - t0
        src = kern.get_kernel_source()
        i_a = src.find("asc_sync_inter_arrive")
        i_w = src.rfind("asc_sync_inter_wait")
        i_g1 = src.find("ascend_gemm_l1")
        i_g2 = src.find("ascend_gemm_l1", i_g1 + 1) if i_g1 >= 0 else -1
        n_arr = src.count("asc_sync_inter_arrive")
        n_wait = src.count("asc_sync_inter_wait")
        order_ok = (nb == 0 and n_arr == 0) or (i_g1 < i_a < i_w < i_g2)
        assert order_ok, f"N={nb}: barrier not between the two gemms (gemm1@{i_g1} arrive@{i_a} gemm2@{i_g2})"
        assert n_arr == nb and n_wait == nb, f"N={nb}: expected {nb} arrive + {nb} wait, got {n_arr}/{n_wait}"
        path = os.path.join(dump_dir, f"k_grid{grid}_n{nb}.cpp")
        open(path, "w").write(src)
        out[nb] = {"seconds": dt, "arrive": n_arr,
                   "wait": n_wait, "order_ok": order_ok,
                   "gemm1": i_g1, "arrive_pos": i_a, "gemm2": i_g2, "src": path,
                   "kernel_lines": src.count(chr(10))}
        print(f"[compile] grid={grid} N={nb}: {dt:.1f}s arrive={n_arr} wait={n_wait} "
              f"order_ok={order_ok} -> {path}", flush=True)
    return out


def bench(grid: int = 28, reps: int = 200, groups: int = 64, ns=(0, 1, 2, 4, 8)) -> dict:
    torch.manual_seed(0)
    a = torch.randn(BM, K, device="npu", dtype=torch.bfloat16)
    b = torch.randn(BN, K, device="npu", dtype=torch.bfloat16)
    c = torch.empty(grid * BM, BN, device="npu", dtype=torch.float32)
    out = {}
    for nb in ns:
        kern = kernel(nb, grid, groups)
        if nb == 0:
            src = kern.get_kernel_source()
            print(f"[check] barrier calls in generated N=0 kernel: "
                  f"{src.count('asc_sync_inter_arrive')}/"
                  f"{src.count('asc_sync_inter_wait')}", flush=True)
        if nb == 1:
            src = kern.get_kernel_source()
            i_m = src.find("asc_sync_inter_arrive")
            i_g1 = src.find("ascend_gemm_l1")
            i_g2 = src.find("ascend_gemm_l1", i_g1 + 1)
            print(f"[check] generated order: gemm1@{i_g1} arrive@{i_m} gemm2@{i_g2}", flush=True)
            assert i_g1 < i_m < (i_g2 if i_g2 >= 0 else 10**9), \
                "barrier is not between the two gemms in the generated kernel"
        ts = time_kernel(kern, a, b, c, reps)
        out[nb] = ts
        print(f"[time] grid={grid} N={nb}: p50={pct(ts, 0.5):.3f} us "
              f"p95={pct(ts, 0.95):.3f} mean={statistics.mean(ts):.3f} "
              f"min={min(ts):.3f} n={len(ts)}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="256x256 matmul correctness")
    ap.add_argument("--bench", action="store_true", help="barrier sweep")
    ap.add_argument("--compile-only", action="store_true", help="build + inspect sources, no device")
    ap.add_argument("--dump-dir", default="/tmp/tl_barrier_src")
    ap.add_argument("--grid", type=int, default=28)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--groups", type=int, default=64, help="gemm groups before/after the barrier")
    ap.add_argument("--grid-sweep", default="", help="e.g. 8,16,28: N=1 per grid")
    ap.add_argument("--ns", default="0,1,2,4,8,16", help="barrier counts")
    ap.add_argument("--rounds", type=int, default=1, help="repeat the sweep, report each round")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    print(f"[host] loadavg={open('/proc/loadavg').read().strip()} "
          f"nproc={os.cpu_count()} visible={os.environ.get('ASCEND_RT_VISIBLE_DEVICES')}",
          flush=True)

    result = {"grid": args.grid, "reps": args.reps, "visible": os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
              "loadavg": open('/proc/loadavg').read().strip(), "ts": time.strftime('%Y-%m-%dT%H:%M:%S')}
    if args.compile_only:
        result["compile"] = compile_only(grid=args.grid, groups=args.groups, dump_dir=args.dump_dir)
    if args.check:
        result["matmul_ok"] = check_matmul()
    if args.bench:
        ns = tuple(int(x) for x in args.ns.split(","))
        rounds = []
        for r in range(args.rounds):
            print(f"[round {r}]", flush=True)
            data = bench(grid=args.grid, reps=args.reps, groups=args.groups, ns=ns)
            rounds.append({str(nb): {"p50": pct(t, 0.5), "p95": pct(t, 0.95),
                                     "mean": statistics.mean(t), "min": min(t)}
                           for nb, t in data.items()})
        data = {int(k): [v["p50"]] for k, v in rounds[0].items()}
        result["rounds"] = rounds
        base = rounds[0]["0"]["p50"]
        rows = []
        for nb in sorted(int(k) for k in rounds[0]):
            r0 = rounds[0][str(nb)]
            price = (r0["p50"] - base) / nb if nb else 0.0
            rows.append({"N": nb, "p50": r0["p50"], "p95": r0["p95"],
                         "mean": r0["mean"], "min": r0["min"],
                         "barrier_p50_us": price})
        result["sweep"] = rows
        for r in rows:
            print(f"[sweep] N={r['N']}: p50={r['p50']:.3f} p95={r['p95']:.3f} "
                  f"barrier_price_p50={r['barrier_p50_us']:.3f} us", flush=True)
        # least-squares slope over N (price per barrier) and intercept
        xs = [r["N"] for r in rows]
        ys = [r["p50"] for r in rows]
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        den = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0
        icpt = my - slope * mx
        result["fit"] = {"slope_us_per_barrier": slope, "intercept_us": icpt}
        print(f"[fit] t = {slope:.4f} us * N + {icpt:.3f} us", flush=True)
    if args.grid_sweep:
        result["grid_sweep"] = {}
        for g in [int(x) for x in args.grid_sweep.split(",")]:
            d = bench(grid=g, reps=args.reps, groups=args.groups, ns=(0, 1))
            price = pct(d[1], 0.5) - pct(d[0], 0.5)
            result["grid_sweep"][g] = {"p50_0": pct(d[0], 0.5), "p50_1": pct(d[1], 0.5),
                                       "price_p50": price}
            print(f"[grid] grid={g}: t0={pct(d[0], 0.5):.3f} t1={pct(d[1], 0.5):.3f} "
                  f"price={price:.3f} us", flush=True)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(result, fh, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
