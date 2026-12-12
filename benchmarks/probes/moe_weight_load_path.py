#!/usr/bin/env python3
"""Which GM->L1 weight path can actually feed route B/D?  (the 7.5 us gate)

Why this probe exists
=====================
Route B and D both die or fly on one number: how fast a core can pull a hit expert's
weight slice from GM into L1.  TileLang's plain ``T.copy(GM -> L1)`` is lowered to an
**nd2nz conversion at ~50 GB/s per core** (E36, ``docs/notes/...``; it is the documented
root cause of the self-written MoE kernels running at 0.813-0.842x of aclnn).  At that
rate route B's floor is 24.5 us (BN=256) / 14.0 us (BN=64), i.e. the 14 us bar is missed.
The alternative already exists in the repo: ``asc_copy_gm2l1_align`` (a raw ``call_extern``
into the CANN c_api, ``research/src/tileinfer/kernels/moe/align.py``) which does a plain
**identity load** - but only from a host-side **pre-packed** layout
(``pack_gate_up``: strip = ``[K, BN]`` k-major, i.e. ``w[e, :, nt*BN:+BN].T``).

This probe isolates exactly that choice and nothing else:

  * every arm runs the **same** 16-step gemm chain (32 x BN x BK, ``clear_accum=True``,
    the accumulator is copied out every step so nothing is dead code);
  * every arm loads the **same 8 MiB** in **exactly the production tiling**
    (work item = (expert, n-tile), BK=128 chunks, 4 experts);
  * the arms differ only in *where the weight tile comes from*:
      ``null``        no per-chunk load at all (the floor: gemm + schedule only)
      ``nd2nz``       ``T.copy(W13[eid, n0:n0+BN, k0:k0+BK], w_l1)``   (native [E,2I,K])
      ``align``       ``asc_copy_gm2l1_align`` from the packed [E,NT,K,BN] buffer
      ``nd2nz_pre``   ``T.copy`` from the same packed buffer (does a pre-packed layout
                      alone help, without the raw call_extern? -> the portable answer)

``t_arm - t_null`` is the pure load time; the reported bandwidth is 8 MiB / that.

Gate (pre-registered, do not tune after the run): **<= 7.5 us for 8 MiB** (1.07 TB/s
effective).  Pass -> write B's two kernels.  Fail -> the nd2nz path is dead and the
fallback is a pre-packed (k-major) weight buffer, whose extra cost this probe also
answers: extra GM = one more copy of the weights (+100% for that projection, or 0 if
packed in place at load time), one-time conversion ~ tens of ms.

Usage
-----
    tools/device_lane.py --cards 1 --wait-min 10 -- ./artifacts/.../env.sh \\
        .work/qwen4/venv/bin/python benchmarks/probes/moe_weight_load_path.py \\
        --check --json .work/moe_compact/loadpath.json

    # CPU only: build the TIR, no device
    .work/qwen4/venv/bin/python benchmarks/probes/moe_weight_load_path.py --compile-only
"""

# NOTE: no `from __future__ import annotations` -- tilelang resolves the prim_func
# annotations with get_type_hints in the factory scope (see tools/moe_compact_gmm.py).

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

NUM_CORES = 28
BURST_BYTES = 4096


def _slice_bursts(block_n: int, block_k: int):
    total = block_n * block_k * 2
    assert total % BURST_BYTES == 0, f"{total} not a multiple of {BURST_BYTES}"
    return total // BURST_BYTES, BURST_BYTES


def build_kernel(
    variant: str,
    block_n: int = 64,
    block_k: int = 128,
    e_hit: int = 4,
    num_experts: int = 8,
    hidden: int = 2048,
    n_cols: int = 512,
    block_m: int = 32,
    dtype: str = "bfloat16",
    chunked: bool = False,
):
    """One prim_func per arm.  Geometry is fixed so the only variable is the load path."""
    import tilelang  # noqa: F401
    import tilelang.ascend.language as T
    from tilelang.language.tir.op import call_extern

    BN, BK, K = block_n, block_k, hidden
    NT = n_cols // BN
    items = e_hit * NT
    total = items
    rounds = (total + NUM_CORES - 1) // NUM_CORES
    ROWS = block_m // 2
    bursts, blen = _slice_bursts(BN, BK)
    # The *whole* strip is copied per item (BN*K*2 bytes) so the DMA is the critical
    # path; the gemm below consumes only the first BK columns, i.e. one gemm per item
    # instead of one per chunk.  The first version of this probe chained 16 gemms per
    # item and the null arm already cost 16.3 us -- the DMA hid under the cube and the
    # load looked free (0.2 us), which is a measurement artefact, not a result.
    strip_bursts, strip_blen = _slice_bursts(BN, K)
    strip = K * BN                       # elements in one packed (e,nt) strip
    assert variant in ("null", "nd2nz", "align", "nd2nz_pre")

    @T.prim_func
    def main(
        X: T.Tensor((block_m, K), dtype),
        W: T.Tensor((num_experts, n_cols, K), dtype),
        Wp: T.Tensor((num_experts * NT, K, BN), dtype),
        Out: T.Tensor((items * ROWS, BN), dtype),
        Shift: T.Tensor((1,), "int32"),
    ):
        with T.Kernel(NUM_CORES) as bx:
            a_l1 = T.alloc_l1((block_m, BK), dtype)
            # The native [E,2I,K] tile maps to a (BN,BK) L1 tile; the packed layout is
            # k-major, so it must land in a (BK,BN) tile -- same bytes, same cube work,
            # only the B-operand orientation differs (transpose_B=False).
            if chunked:
                w_l1 = T.alloc_l1((BK, BN) if variant == "nd2nz_pre" else (BN, BK), dtype)
            else:
                w_l1 = T.alloc_l1((K, BN) if variant == "nd2nz_pre" else (BN, K), dtype)
            ga = T.alloc_l0a((block_m, BK), dtype)
            gb = T.alloc_l0b((BK, BN) if variant == "nd2nz_pre" else (BN, BK), dtype)
            acc = T.alloc_l0c((block_m, BN), "float32")
            o_ub = T.alloc_shared((ROWS, BN), dtype)
            f_ub = T.alloc_shared((ROWS, BN), "float32")

            T.copy(X[0:block_m, 0:BK], a_l1)
            T.copy(a_l1, ga)
            if variant == "null":
                # fill w_l1 once, so the gemm chain has data but no GM traffic
                if chunked:
                    T.copy(W[0, 0:BN, 0:BK] if variant != "nd2nz_pre"
                           else Wp[0, 0:BK, 0:BN], w_l1)
                else:
                    T.copy(W[0, 0:BN, 0:K] if variant != "nd2nz_pre"
                           else Wp[0, 0:K, 0:BN], w_l1)

            for it in T.serial(rounds):
                idx = bx + it * NUM_CORES
                with T.If(idx < total):
                    with T.Then():
                        item = idx
                        eid = (item // NT + Shift[0]) % num_experts
                        nt_i = item % NT
                        n0 = nt_i * BN
                        nchunk = (K // BK) if chunked else 1
                        for kb in T.serial(nchunk):
                            k0 = kb * BK
                            if variant == "nd2nz":
                                if chunked:
                                    T.copy(W[eid, n0:n0 + BN, k0:k0 + BK], w_l1)
                                else:
                                    T.copy(W[eid, n0:n0 + BN, 0:K], w_l1)
                            elif variant == "nd2nz_pre":
                                if chunked:
                                    T.copy(Wp[eid * NT + nt_i, k0:k0 + BK, 0:BN], w_l1)
                                else:
                                    T.copy(Wp[eid * NT + nt_i, 0:K, 0:BN], w_l1)
                            elif variant == "align":
                                T.evaluate(call_extern("void", "asc_set_gm2l1_loop_size", 1, 1))
                                T.evaluate(call_extern("void", "asc_set_gm2l1_loop1_stride", 0, 0))
                                T.evaluate(call_extern("void", "asc_set_gm2l1_loop2_stride", 0, 0))
                                T.evaluate(call_extern(
                                    "void", "asc_copy_gm2l1_align",
                                    T.access_ptr(w_l1, "w"),
                                    T.access_ptr(Wp[eid * NT + nt_i, k0, 0], "r"),
                                    (bursts if chunked else strip_bursts),
                                    (blen if chunked else strip_blen), 0, 0, 0, 0,
                                    blen, blen))
                                T.evaluate(T.ascend_pipe_barrier("PIPE_MTE2"))
                        w_src = w_l1[0:BN, 0:BK] if variant != "nd2nz_pre" else w_l1[0:BK, 0:BN]
                        T.copy(w_src, gb)
                        if variant == "nd2nz_pre":
                            T.gemm(ga, gb, acc, transpose_B=False, clear_accum=True)
                        else:
                            T.gemm(ga, gb, acc, transpose_B=True, clear_accum=True)
                        T.dual_copy(acc, f_ub)
                        with T.SimtVF(threads=128):
                            for r, c in T.Parallel(ROWS, BN):
                                o_ub[r, c] = T.Cast(dtype, f_ub[r, c])
                        T.copy(o_ub, Out[item * ROWS:(item + 1) * ROWS, 0:BN])

    return main


def pack_for_align(w, block_n: int, hidden: int, n_cols: int):
    """[E, n, K] -> flat (E, NT, K, BN) k-major strips = ``align``'s expected order.

    This is ``pack_gate_up`` at an arbitrary BN (the shipped one hardcodes BN=256):
    ``w.view(E, NT, BN, K).permute(0, 1, 3, 2).contiguous()``, i.e. element order
    ``(e, nt, k, c)``.  The ``k0*BN`` offset in the kernel is then a contiguous slice.
    """
    import torch
    e = w.shape[0]
    nt = n_cols // block_n
    wp = w.view(e, nt, block_n, hidden).permute(0, 1, 3, 2).contiguous()
    assert wp.shape == (e, nt, hidden, block_n)
    return wp.reshape(-1).contiguous()


def _make_tensors(block_n: int, hidden: int, n_cols: int, num_experts: int, dev: str):
    import torch
    w = (torch.randn((num_experts, n_cols, hidden), dtype=torch.float32) * 0.02).to(torch.bfloat16)
    x = (torch.randn((32, hidden), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    wp = pack_for_align(w, block_n, hidden, n_cols)
    e = w.shape[0]
    nt = n_cols // block_n
    return w.to(dev), wp.view(e * nt, hidden, block_n).to(dev), x.to(dev)


def check(args: argparse.Namespace) -> int:
    try:
        import torch
        import torch_npu  # noqa: F401
    except Exception as exc:
        print(f"CHECK unavailable: {exc}")
        return 2
    dev = "npu"
    bn = args.bn
    nt = args.n_cols // bn
    items = args.e_hit * nt
    arms: List[Dict[str, Any]] = []
    out: Dict[str, Any] = {
        "geometry": {"block_n": bn, "block_k": args.bk, "hidden": args.hidden,
                     "n_cols": args.n_cols, "e_hit": args.e_hit, "items": items,
                     "num_experts": args.num_experts, "cores": NUM_CORES,
                     "chunked": bool(args.chunk),
                     "mode": "cold" if args.cold else "loop"},
        "gate_us": 7.5,
    }
    mb = args.e_hit * args.n_cols * args.hidden * 2
    shift = torch.zeros((1,), dtype=torch.int32, device=dev)

    for variant in [v for v in ("null", "nd2nz", "nd2nz_pre", "align") if v in args.arms]:
        try:
            prim = build_kernel(variant, block_n=bn, block_k=args.bk, e_hit=args.e_hit,
                                num_experts=args.num_experts, hidden=args.hidden,
                                n_cols=args.n_cols, chunked=args.chunk)
            fn = tilelang_compile(prim)
        except Exception as exc:
            print(f"arm {variant}: BUILD FAILED {type(exc).__name__}: {exc}")
            out.setdefault("failed", {})[variant] = f"{type(exc).__name__}: {exc}"
            continue
        w, wp, x = _make_tensors(bn, args.hidden, args.n_cols, args.num_experts, dev)
        o = torch.zeros((items * 16, bn), dtype=torch.bfloat16, device=dev)
        try:
            if args.cold:
                us, spread = measure_cold(fn, x, w, wp, o, shift, args)
            else:
                us, spread = loop_us(lambda: fn(x, w, wp, o, shift), args.iters, args.rounds_), 0.0
        except Exception as exc:
            print(f"arm {variant}: RUN FAILED {type(exc).__name__}: {exc}")
            out.setdefault("failed", {})[variant] = f"{type(exc).__name__}: {exc}"
            continue
        arms.append({"variant": variant, "us": round(us, 3), "spread_us": round(spread, 3),
                     "gbs": round(mb / (us * 1e3), 3) if us > 0 else None})
        print(f"arm {variant:10s} {us:8.3f} us (+-{spread:5.3f})  "
              f"{mb / (us * 1e3):7.3f} GB/s  (payload {mb / 2**20:.2f} MiB, "
              f"{'cold' if args.cold else 'loop/L2-hot'})")
        del w, wp, x, o
        torch.npu.empty_cache()

    by = {a["variant"]: a for a in arms}
    ref = by.get("null")
    if ref and len(arms) > 1:
        for a in arms:
            if a["variant"] != "null":
                load = a["us"] - ref["us"]
                a["load_us"] = round(load, 3)
                a["load_gbs"] = round(mb / (load * 1e3), 3) if load > 0 else None
                a["verdict"] = "PASS" if load <= 7.5 else "FAIL"
                print(f"  -> {a['variant']:10s} load = {load:7.3f} us  "
                      f"{mb / (load * 1e3):7.3f} GB/s  {a['verdict']} (gate 7.5 us)")
    out["arms"] = arms
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=2)
        print(f"json -> {args.json}")
    passed = [a for a in arms if a.get("verdict") == "PASS"]
    print("SUM load_path arms=%d pass=%d best=%s" % (
        len(arms), len(passed),
        min((a for a in arms if "load_us" in a), key=lambda a: a["load_us"],
            default={}).get("variant", "n/a")))
    return 0


def measure_cold(fn, x, w, wp, o, shift, args) -> Any:
    """One launch per data point, each reading a *different* slice of a big buffer.

    The loop variant is L2-hot: the same 8 MiB is re-read 200 times, and the marginal
    cost came out at 4.5 TB/s (above HBM peak, i.e. the cache was doing the work).
    Real per-layer weights are cold, so rotate the expert window instead: with
    num_experts=64 and e_hit=4 a full sweep touches 128 MiB, far past L2.
    """
    import torch
    n = min(args.cold_launches, args.num_experts - args.e_hit)
    for k in range(5):                      # warm the kernel, not the data
        shift.fill_(k % n)
        fn(x, w, wp, o, shift)
    torch.npu.synchronize()
    ts = []
    for k in range(n):
        shift.fill_(k)
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        fn(x, w, wp, o, shift)
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)
    ts.sort()
    med = ts[len(ts) // 2]
    spread = (ts[int(len(ts) * 0.9)] - ts[int(len(ts) * 0.1)]) / 2.0
    return med, spread


def tilelang_compile(prim):
    import tilelang
    return tilelang.compile(prim, pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})


def loop_us(fn, iters: int = 60, rounds: int = 3) -> float:
    import torch
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(rounds):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        for _ in range(iters):
            fn()
        e.record()
        torch.npu.synchronize()
        best = min(best, s.elapsed_time(e) / iters * 1000.0)
    return best


def compile_only(args: argparse.Namespace) -> int:
    ok = True
    for variant in ("null", "nd2nz", "nd2nz_pre", "align"):
        try:
            prim = build_kernel(variant, block_n=args.bn, block_k=args.bk,
                                e_hit=args.e_hit, num_experts=args.num_experts,
                                hidden=args.hidden, n_cols=args.n_cols)
            print(f"COMPILE-ONLY {variant}: prim_func built ({len(str(prim))} chars)")
        except Exception as exc:
            ok = False
            print(f"COMPILE-ONLY {variant}: FAILED {type(exc).__name__}: {exc}")
    print(f"SUM compile_only ok={ok}")
    return 0 if ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--compile-only", action="store_true")
    ap.add_argument("--bn", type=int, default=64)
    ap.add_argument("--bk", type=int, default=128)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--n-cols", type=int, default=512)
    ap.add_argument("--e-hit", type=int, default=4)
    ap.add_argument("--num-experts", type=int, default=8)
    ap.add_argument("--arms", default="null,nd2nz,nd2nz_pre,align")
    ap.add_argument("--chunk", action="store_true",
                    help="copy BK=block_k chunks (production tiling for BN=256)")
    ap.add_argument("--cold", action="store_true",
                    help="rotate the expert window (cold HBM) instead of looping hot")
    ap.add_argument("--cold-launches", type=int, default=25)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--rounds", dest="rounds_", type=int, default=3)
    ap.add_argument("--json", default="")
    args = ap.parse_args(argv)
    if args.compile_only:
        return compile_only(args)
    if args.check:
        return check(args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
