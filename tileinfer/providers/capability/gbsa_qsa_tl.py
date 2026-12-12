"""TileLang ports of the two G2 kernels (env-gated, **default off**).

What this replaces
------------------
``gbsa_qsa.py`` carries two ``@triton.jit`` kernels:

1. ``_compress_qsa_groups_kernel`` — the vendor QSA group compressor, launched by G2 on a
   *group-sized* grid (``ceil(rows/ratio) + num_requests`` programs) instead of the vendor's
   row-sized one.  Per output row: pool ``COMPRESS_RATIO`` key rows (from the raw ring or the
   compressor-state ring, depending on whether the row is inside the current chunk), round to
   bf16, RMS-normalise, apply the interleaved-MRoPE rotation and store into the compressed cache.
2. ``_prefix_kernel`` — the inclusive cumsum of ``ceil(L_r / ratio)`` that gives G2 its
   program -> (request, group) ordering.

This module re-implements the compressor in TileLang-ascend, and folds the prefix **into that
kernel's prologue**: the TL arm issues one launch per G2 call, the same one launch the Triton arm
issues, so the standalone prefix kernel (2.42 us on the TL arm at 16 requests, 1.07 us on the
Triton arm -- 96 ns above the empty-kernel floor) is gone from this path
(``docs/topics/platform_facts.md`` §3; original ``docs/design/tl_slow_shapes_rootcause_20261211.md`` §2.2/§2.8, 已归档).  ``group_prefix_tl`` is kept
because ``gbsa_qsa.group_prefix`` still routes through it when the Triton arm is the one that
runs (fallback, a shape outside the fused ABI, a direct call, or the device probe that compares
the fused prefix against a separately launched one).

Nothing here is on the default path: ``gbsa_qsa.enabled_tl()`` reads
``TILEINFER_QWEN4_GBSA_TL`` (``1|true|yes|on``); with it unset both calls still go through the
Triton arms unchanged.

Kernel shape
------------
The G2 row program is a *row* kernel: 128 lanes = one head, plus one scalar phase that resolves
the program's row.  It is written that way (SIMT, one thread per head element) instead of as a
tile kernel because the program -> row map is a data-dependent binary search over the request
prefix and every load address is data dependent; a tile/DMA formulation cannot express either
without a host round trip.

The arithmetic is transcribed operation for operation, including every bf16 rounding point the
vendor kernel documents (pooling, the two rotary products, and the final add) and the
``fp32 -> bf16`` rounding of the RMS scale.  The one thing that is *not* guaranteed identical
is the reduction order of the variance: ``tl.sum`` and the Ascend ``AscendAllReduce`` tree are
both pairwise trees but not necessarily the same tree, so the parity report in
``docs/topics/platform_facts.md`` measures the difference instead of claiming zero.

No ``from __future__ import annotations``: TileLang resolves the ``T.Tensor`` annotations at
definition time.
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch

#: Selects this module over the Triton arms in ``gbsa_qsa``.  Unset = off.
TL_ENV = "TILEINFER_QWEN4_GBSA_TL"
_TRUE = ("1", "true", "yes", "on")

#: Host g++ 10.3 lacks ``std::bit_cast``; the same flag every TileLang kernel here compiles with.
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

#: G2's locator is a fixed 12-step binary search (``gbsa_qsa.G2_SEARCH_STEPS``): 4096 requests.
SEARCH_STEPS = 12

#: ``query_start_loc`` rows the compiled kernels can hold (``gbsa_qsa.PREFIX_BLOCK``): the
#: standalone prefix kernel guards every access by the runtime count, so it only needs the bound,
#: and the G2 kernel *computes* that many prefix words in its block prologue (one shared vector,
#: no separate launch).
PREFIX_CAP = 256

try:  # a CPU-only box has no tilelang; the module must still import
    import tilelang
    import tilelang.ascend.language as T

    _TL = True
    _TL_ERR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TL = False
    _TL_ERR = f"{type(exc).__name__}: {exc}"

__all__ = [
    "COMPILE_FLAGS",
    "PREFIX_CAP",
    "SEARCH_STEPS",
    "TL_ENV",
    "available",
    "enabled",
    "g2_cfg",
    "group_prefix_tl",
    "launch_g2_tl",
    "supported",
]


def enabled(tl: Optional[bool] = None) -> bool:
    """``TILEINFER_QWEN4_GBSA_TL`` resolved to a bool, default **off** (fail closed)."""
    if tl is not None:
        return bool(tl)
    return os.environ.get(TL_ENV, "").strip().lower() in _TRUE


def available() -> Tuple[bool, str]:
    if not _TL:
        return False, f"tilelang is not importable here: {_TL_ERR}"
    try:
        if not bool(torch.npu.is_available()):
            return False, "torch.npu.is_available() is False"
    except Exception as exc:  # noqa: BLE001
        return False, f"torch_npu is not usable: {type(exc).__name__}: {exc}"
    return True, ""


# --------------------------------------------------------------------------------------------
# kernel 1: the request prefix (inclusive cumsum of ceil(L_r / ratio))
# --------------------------------------------------------------------------------------------
#: **Not launched by the TL G2 path any more** — ``_build_g2`` computes this same cumsum in its
#: own block prologue (see the two ``SimtVF`` phases there).  Kept for ``gbsa_qsa.group_prefix``'s
#: TL arm, which the Triton path (and the fused-vs-separate device probe) still uses.

_PREFIX_CACHE: Dict[int, Any] = {}


def _build_prefix(cap: int):
    R1 = T.symbolic("R1")
    RN = T.symbolic("RN")
    N1 = PREFIX_CAP + 1

    @T.prim_func
    def main(QSL: T.Tensor((R1,), "int32"),
             OUT: T.Tensor((RN,), "int32"),
             n: T.int32,
             ratio: T.int32):
        with T.Kernel(1) as bx:
            qsh = T.alloc_shared((N1,), "int32")
            res = T.alloc_shared((N1,), "int32")
            # Stage the vector, then keep the whole recurrence in UB: read one element at a time
            # and the 16 adds of the Triton arm become 64 *dependent* global loads plus a
            # barrier per iteration (5.45 us vs 1.06 us, measured at 16 requests).
            with T.SimtVF(threads=128):
                for r in T.Parallel(N1):
                    qsh[r] = QSL[r] if r <= n else 0
            # One lane per output: lane r sums the r+1 group counts of its own prefix.  The
            # recurrence is a scan either way, but doing it in lanes keeps it in UB with no
            # per-element barrier and one (scattered) store instruction for the whole vector --
            # the Triton arm, 1.06 us at 16 requests, is the number to beat.
            with T.SimtVF(threads=128):
                for r in T.Parallel(N1):
                    if r < n:
                        res[r] = 0
                        for j in T.serial(r + 1):
                            # `ceil(L/ratio)` in floordiv, exactly like the Triton arm's `//`
                            res[r] = res[r] + ((qsh[j + 1] - qsh[j] + ratio - 1) // ratio)
                        OUT[r] = res[r]

    return main


def _prefix_kernel(cap: int):
    kern = _PREFIX_CACHE.get(cap)
    if kern is None:
        if not _TL:
            raise RuntimeError(f"tilelang is not importable here: {_TL_ERR}")
        kern = tilelang.compile(_build_prefix(cap), out_idx=None, compile_flags=COMPILE_FLAGS)
        _PREFIX_CACHE[cap] = kern
    return kern


def group_prefix_tl(query_start_loc: torch.Tensor, ratio: int,
                    out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """TileLang arm of ``gbsa_qsa.group_prefix``: same values, same inclusive ordering."""
    num_requests = int(query_start_loc.numel()) - 1
    if out is None:
        out = torch.empty(num_requests, dtype=torch.int32, device=query_start_loc.device)
    _prefix_kernel(PREFIX_CAP)(query_start_loc, out, num_requests, int(ratio))
    return out


# --------------------------------------------------------------------------------------------
# kernel 2: the G2 compressor
# --------------------------------------------------------------------------------------------

_G2_CACHE: Dict[Tuple[Any, ...], Any] = {}

#: Shared-scalar slots of the per-program phase (``int64`` / ``int32`` banks).
_I64 = {"row": 0, "qs": 1, "qe": 2, "chunk": 3, "end": 4, "csb": 5, "slot": 6,
        "p0": 7, "p1": 8, "p2": 9, "lo": 10, "hi": 11}
_I32 = {"vrow": 0, "vslot": 1, "vcsb": 2, "vbody": 3}


def g2_cfg(nprog: int) -> Tuple[int, int]:
    """``(grid, programs_per_block)`` covering ``nprog`` programs.

    The buckets are powers of two so a serving run compiles one kernel per program-count class
    instead of one per step: decode (20 programs) lands in the smallest bucket, a 8k-token
    prefill chunk in the largest.
    """
    for grid, ppb in ((8, 1), (32, 1), (64, 1), (128, 1), (256, 1), (256, 4), (256, 8),
                      (256, 16)):
        if nprog <= grid * ppb:
            return grid, ppb
    raise ValueError(f"G2: {nprog} programs exceed the compiled capacity {256 * 16}")


def _build_g2(grid: int, ppb: int, head_dim: int, rope_dim: int, ratio: int,
              mrope_h: int, mrope_w: int, norm_eps: float):
    half = rope_dim // 2
    M = T.symbolic("M")       # token rows
    R = T.symbolic("R")       # num_requests
    R1 = T.symbolic("R1")     # num_requests + 1
    NB = T.symbolic("NB")     # compressor-state ring blocks
    SS = T.symbolic("SS")     # rows per ring block
    RC = T.symbolic("RC")     # rotary-cache rows
    NP = T.symbolic("NP")     # compressed-cache blocks
    PG = T.symbolic("PG")     # compressed-cache page size
    W = T.symbolic("W")       # compressor-state block table columns

    @T.prim_func
    def main(RAW: T.Tensor((M, 1, head_dim), "bfloat16"),
             RAW_POS: T.Tensor((M, 1, 3), "int64"),
             STATE: T.Tensor((NB, SS, 1, head_dim), "bfloat16"),
             ROPE: T.Tensor((NB, SS, 1, 3), "int64"),
             STBL: T.Tensor((R, W), "int32"),
             T2R: T.Tensor((M,), "int32"),
             QSL: T.Tensor((R1,), "int32"),
             LPOS: T.Tensor((M,), "int64"),
             SLOTS: T.Tensor((M,), "int64"),
             NW: T.Tensor((head_dim,), "bfloat16"),
             ROT: T.Tensor((RC, rope_dim), "bfloat16"),
             COMP: T.Tensor((NP, PG, 1, head_dim), "bfloat16"),
             GP: T.Tensor((R,), "int32"),
             num_rows: T.int32,
             num_requests: T.int32,
             num_state_blocks: T.int32,
             num_slots: T.int32,
             rotary_rows: T.int32,
             nprog: T.int32):
        with T.Kernel(grid) as bx:
            gp = T.alloc_shared((PREFIX_CAP,), "int32")
            cnt = T.alloc_shared((PREFIX_CAP,), "int32")
            s64 = T.alloc_shared((16,), "int64")
            s32 = T.alloc_shared((8,), "int32")
            acc = T.alloc_shared((head_dim,), "float32")
            pool = T.alloc_shared((head_dim,), "float32")
            psq = T.alloc_shared((1, head_dim), "float32")
            vraw = T.alloc_shared((1,), "float32")
            nb = T.alloc_shared((head_dim,), "bfloat16")

            # ---------------- the request prefix, folded into this kernel's prologue -----------
            # This is the work ``gbsa_qsa._prefix_kernel`` / ``_build_prefix`` used to do in a
            # *separate launch*: 2.42 us for the TL arm at 16 requests, 1.07 us for the Triton
            # arm -- which is 96 ns above the 0.97 us empty-kernel floor (``moe_finalize.py:66``),
            # i.e. a launch that could only ever be removed, never optimised.  It has to run
            # before the first dependent load: the locator below is a scalar binary search over
            # this vector and every row address follows from it.
            #
            # Phase 1 -- one group count per request, from the same expression and the same int32
            # type as the standalone kernel: ``(end - start + ratio - 1) // ratio``.  Reading QSL
            # itself (instead of a staged copy) keeps this to one vector pass; ``T.min`` clamps
            # the index into the tensor for the lanes past ``num_requests``, whose value is
            # discarded by the predicate -- the standalone kernel instead read up to
            # ``PREFIX_CAP`` words past the end of the prefix buffer.
            with T.SimtVF(threads=128):
                for r in T.Parallel(PREFIX_CAP):
                    cnt[r] = ((QSL[T.min(r + 1, num_requests)]
                               - QSL[T.min(r, num_requests)] + ratio - 1) // ratio) \
                        if r < num_requests else 0
            # Phase 2 -- inclusive scan.  Lane r sums the r+1 counts below it **ascending**, the
            # standalone kernel's exact accumulation order, into the same shared word it starts
            # from zero.  Same terms, same order, same int32 add: bitwise identical for every
            # shape, by construction and not by tolerance (the counts themselves are identical
            # because phase 1 evaluates the very expression the standalone loop evaluated per
            # term).  The two phases are two ``SimtVF`` regions on purpose: phase 2 reads words
            # other lanes wrote, so it needs the region barrier, and this is the same
            # stage-then-scan split the standalone kernel already validates on device
            # (tests/test_stage_kernels_tilelang.py::test_group_prefix_parity).
            with T.SimtVF(threads=128):
                for r in T.Parallel(PREFIX_CAP):
                    if r < num_requests:
                        gp[r] = 0
                        for j in T.serial(r + 1):
                            gp[r] = gp[r] + cnt[j]
                        # Publish block 0's copy: ``GP`` used to be the *input* the prefix launch
                        # filled, and it is now a write-only mirror of the value this kernel
                        # computed, so a probe can compare the folded arithmetic against the
                        # standalone kernel bitwise.  The prefix is block-invariant, hence one
                        # writer; no block reads GP.
                        if bx == 0:
                            GP[r] = gp[r]

            for t in T.serial(ppb):
                prog = T.Cast("int64", bx) + T.Cast("int64", t) * grid
                # The condition is uniform over the block (it only reads ``bx``/``t``), so
                # guarding the whole program slot cannot diverge the thread domain -- an idle
                # slot costs one compare instead of four full vector passes.
                if prog < T.Cast("int64", nprog):
                    with T.SimtVF(threads=1):
                        s32[_I32["vrow"]] = 0
                        s32[_I32["vslot"]] = 0
                        s32[_I32["vbody"]] = 0
                        s64[_I64["row"]] = 0
                        s64[_I64["qs"]] = 0
                        s64[_I64["qe"]] = 0
                        s64[_I64["chunk"]] = 0
                        s64[_I64["end"]] = 0
                        s64[_I64["csb"]] = 0
                        s64[_I64["slot"]] = 0
                        s64[_I64["p0"]] = 0
                        s64[_I64["p1"]] = 0
                        s64[_I64["p2"]] = 0
                        if prog < T.Cast("int64", gp[num_requests - 1]):
                            # ---- G2 locator: first request whose inclusive prefix exceeds prog ----
                            s64[_I64["lo"]] = 0
                            s64[_I64["hi"]] = T.Cast("int64", num_requests - 1)
                            for _s in T.serial(SEARCH_STEPS):
                                if s64[_I64["lo"]] < s64[_I64["hi"]]:
                                    mid = (s64[_I64["lo"]] + s64[_I64["hi"]]) // 2
                                    if T.Cast("int64", gp[T.min(mid, PREFIX_CAP - 1)]) > prog:
                                        s64[_I64["hi"]] = mid
                                    else:
                                        s64[_I64["lo"]] = mid + 1
                            ri = s64[_I64["lo"]]
                            gbase = T.Cast("int64", gp[ri - 1]) if ri > 0 else T.Cast("int64", 0)
                            gi = prog - gbase
                            qs = T.Cast("int64", QSL[ri])
                            qe = T.Cast("int64", QSL[ri + 1])
                            first_position = LPOS[qs]
                            phase = (ratio - 1 - first_position % ratio) % ratio
                            row = qs + phase + ratio * gi
                            if (row < qe) and (gi >= 0):
                                s32[_I32["vbody"]] = 1
                                s64[_I64["row"]] = row
                                # ---- vendor body, scalars (identical masks, in order) ----
                                rowc = T.max(T.min(row, T.Cast("int64", num_rows - 1)),
                                             T.Cast("int64", 0))
                                request = T2R[rowc]
                                end_position = LPOS[rowc]
                                slot_in = SLOTS[rowc]
                                valid_request = (request >= 0) and (request < num_requests)
                                sreq = T.max(T.min(request, num_requests - 1), 0)
                                qsb = T.Cast("int64", QSL[sreq])
                                qeb = T.Cast("int64", QSL[sreq + 1])
                                chunk_start = end_position - (rowc - qsb)
                                csb = T.Cast("int64", STBL[sreq, 0])
                                s64[_I64["qs"]] = qsb
                                s64[_I64["qe"]] = qeb
                                s64[_I64["chunk"]] = chunk_start
                                s64[_I64["end"]] = end_position
                                s64[_I64["csb"]] = csb
                                s64[_I64["slot"]] = T.max(
                                    T.min(slot_in, T.Cast("int64", num_slots - 1)), T.Cast("int64", 0))
                                s32[_I32["vcsb"]] = 1 if ((csb >= 0)
                                                          and (csb < num_state_blocks)) else 0
                                s32[_I32["vrow"]] = 1 if (
                                    valid_request and (rowc >= qsb) and (rowc < qeb)
                                    and (end_position >= ratio - 1) and (slot_in >= 0)) else 0
                                s32[_I32["vslot"]] = 1 if (
                                    (slot_in >= 0) and (slot_in < num_slots)) else 0
                                # ---- the group's first position (3 packed axes) ----
                                first = end_position - ratio + 1
                                from_raw = first >= chunk_start
                                raw_first = qsb + first - chunk_start
                                in_raw_p = (s32[_I32["vrow"]] != 0) and from_raw \
                                    and (raw_first >= qsb) and (raw_first < qeb) \
                                    and (raw_first < num_rows)
                                s64[_I64["p0"]] = RAW_POS[raw_first, 0, 0] if in_raw_p else 0
                                s64[_I64["p1"]] = RAW_POS[raw_first, 0, 1] if in_raw_p else 0
                                s64[_I64["p2"]] = RAW_POS[raw_first, 0, 2] if in_raw_p else 0
                                in_state_p = (s32[_I32["vrow"]] != 0) and (not from_raw) \
                                    and (s32[_I32["vcsb"]] != 0)
                                sp = first % T.Cast("int64", SS)
                                if in_state_p:
                                    s64[_I64["p0"]] = ROPE[csb, sp, 0, 0]
                                    s64[_I64["p1"]] = ROPE[csb, sp, 0, 1]
                                    s64[_I64["p2"]] = ROPE[csb, sp, 0, 2]

                    # ---------------- lanes: pool COMPRESS_RATIO ring rows -------------------
                    with T.SimtVF(threads=head_dim):
                        for d in T.Parallel(head_dim):
                            acc[d] = T.float32(0)
                            for go in range(ratio):
                                position = s64[_I64["end"]] - (ratio - 1 - go)
                                use_raw = position >= s64[_I64["chunk"]]
                                raw_row = s64[_I64["qs"]] + position - s64[_I64["chunk"]]
                                in_raw = (s32[_I32["vrow"]] != 0) and use_raw \
                                    and (raw_row >= s64[_I64["qs"]]) \
                                    and (raw_row < s64[_I64["qe"]]) \
                                    and (raw_row < T.Cast("int64", num_rows))
                                rv = T.Cast("float32", RAW[raw_row, 0, d]) if in_raw \
                                    else T.float32(0)
                                in_state = (s32[_I32["vrow"]] != 0) and (not use_raw) \
                                    and (s32[_I32["vcsb"]] != 0)
                                sp = position % T.Cast("int64", SS)
                                sv = T.Cast("float32", STATE[s64[_I64["csb"]], sp, 0, d]) \
                                    if in_state else T.float32(0)
                                acc[d] = acc[d] + (rv if use_raw else sv)

                    # ---------------- bf16 rounding point 1: pooling -------------------------
                    # Its own vector pass on purpose: folding it into the accumulation above
                    # makes the scheduler hoist a barrier into the unrolled group loop, and four
                    # barriers per program cost more than the dispatch they save
                    # (measured: 265 -> 292 us at the 7681-row prefill shape).
                    with T.SimtVF(threads=head_dim):
                        for d in T.Parallel(head_dim):
                            pool[d] = T.Cast("float32", T.Cast("bfloat16",
                                                              acc[d] / T.float32(ratio)))
                            psq[0, d] = pool[d] * pool[d]
                        T.reduce_sum(psq, vraw, dim=1, clear=True)

                    # ---------------- bf16 rounding point 2/3/4: norm, both products, add -----
                    with T.SimtVF(threads=head_dim):
                        for d in T.Parallel(head_dim):
                            nb[d] = T.Cast("bfloat16", pool[d]
                                           * T.rsqrt(vraw[0] / T.float32(head_dim)
                                                     + T.float32(norm_eps))
                                           * (T.Cast("float32", NW[d]) + T.float32(1.0)))
                        for d in T.Parallel(head_dim):
                            offs = d % half
                            axis = 1 if (((offs % 3) == 1) and (offs < 3 * mrope_h)) \
                                else (2 if (((offs % 3) == 2) and (offs < 3 * mrope_w)) else 0)
                            pv = s64[_I64["p0"]] if axis == 0 \
                                else (s64[_I64["p1"]] if axis == 1 else s64[_I64["p2"]])
                            rp = T.max(T.min(pv, T.Cast("int64", rotary_rows - 1)),
                                       T.Cast("int64", 0))
                            cos = T.Cast("float32", ROT[rp, offs]) if d < rope_dim \
                                else T.float32(1)
                            sin = T.Cast("float32", ROT[rp, offs + half]) if d < rope_dim \
                                else T.float32(0)
                            pd = (d + half) if (d < half) \
                                else ((d - half) if (d < rope_dim) else d)
                            pc = T.Cast("bfloat16", T.Cast("float32", nb[d]) * cos)
                            ps = T.Cast("bfloat16", T.Cast("float32", nb[pd]) * sin)
                            rot = T.Cast("bfloat16",
                                         T.Cast("float32", pc)
                                         + (-T.Cast("float32", ps) if d < half
                                            else T.Cast("float32", ps)))
                            values = rot if d < rope_dim else nb[d]
                            if s32[_I32["vslot"]] != 0:
                                COMP[s64[_I64["slot"]] // PG, s64[_I64["slot"]] % PG, 0, d] = values

    return main


def _g2_kernel(cfg: Tuple[int, int], head_dim: int, rope_dim: int, ratio: int,
               mrope_h: int, mrope_w: int, norm_eps: float):
    key = (cfg, head_dim, rope_dim, ratio, mrope_h, mrope_w, round(float(norm_eps), 12))
    kern = _G2_CACHE.get(key)
    if kern is None:
        if not _TL:
            raise RuntimeError(f"tilelang is not importable here: {_TL_ERR}")
        kern = tilelang.compile(
            _build_g2(cfg[0], cfg[1], head_dim, rope_dim, ratio, mrope_h, mrope_w, norm_eps),
            out_idx=None, compile_flags=COMPILE_FLAGS)
        _G2_CACHE[key] = kern
    return kern


def supported(raw_keys, raw_positions, compressor_state_cache, rope_cache,
              compressor_state_block_table, token_to_req, query_start_loc,
              logical_positions, compressed_slots, norm_weight, rotary_cache,
              compressed_cache, ratio: int, num_requests: int,
              rotary_dim: int, mrope_h: int, mrope_w: int) -> Tuple[bool, str]:
    """Everything the TileLang arm hard-codes; anything else stays on the Triton path."""
    if not _TL:
        return False, f"tilelang is not importable here: {_TL_ERR}"
    if raw_keys.dtype != torch.bfloat16 or raw_keys.shape[1:] != (1, 128):
        return False, "fused compression requires bf16 keys of width 128"
    if int(rotary_dim) != 64 or (int(mrope_h), int(mrope_w)) != (11, 10):
        return False, f"rotary/mrope constants {rotary_dim}/{mrope_h}/{mrope_w} are not the fused ABI"
    if int(ratio) not in (1, 2, 4, 8):
        return False, f"compress_ratio {ratio} is not a power of two <= 8"
    if int(num_requests) > PREFIX_CAP - 1:
        return False, f"num_requests={num_requests} exceeds the compiled capacity {PREFIX_CAP - 1}"
    for name, t in (("raw_keys", raw_keys), ("raw_positions", raw_positions),
                    ("compressor_state_cache", compressor_state_cache),
                    ("rope_cache", rope_cache),
                    ("compressor_state_block_table", compressor_state_block_table),
                    ("token_to_req", token_to_req), ("query_start_loc", query_start_loc),
                    ("logical_positions", logical_positions),
                    ("compressed_slots", compressed_slots), ("norm_weight", norm_weight),
                    ("rotary_cache", rotary_cache), ("compressed_cache", compressed_cache)):
        if not t.is_contiguous():
            return False, f"{name} is not contiguous"
    if compressor_state_block_table.dtype != torch.int32:
        return False, "compressor-state block table must be int32"
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        return False, "compressor-state cache must be [blocks, rows, 1, head]"
    if compressor_state_cache.shape[1] < int(ratio):
        return False, "compressor-state ring is narrower than the compression ratio"
    if rotary_cache.ndim != 2 or rotary_cache.shape[1] != 64:
        return False, "rotary cache must be [rows, 64]"
    if norm_weight.shape != (128,) or norm_weight.dtype != torch.bfloat16:
        return False, "norm weight must be bf16 [128]"
    if compressed_cache.ndim != 4 or compressed_cache.shape[2:] != (1, 128):
        return False, "compressed cache must be [blocks, page, 1, 128]"
    return True, ""


def launch_g2_tl(
    raw_keys, raw_positions, compressor_state_cache, rope_cache,
    compressor_state_block_table, token_to_req, query_start_loc,
    logical_positions, compressed_slots, norm_weight, rotary_cache, compressed_cache,
    rows: int, ratio: int, num_compressor_state_blocks: int, num_requests: int,
    rotary_dim: int, mrope_h: int, mrope_w: int, norm_eps: float = 1e-6,
    rotary_rows: int = 0, prefix: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """TileLang arm of ``gbsa_qsa.launch_g2`` (fused norm+store variant only).

    **One launch.**  The prefix is computed inside the kernel's prologue from ``query_start_loc``,
    so the standalone prefix launch this function used to issue
    (``group_prefix_tl`` before the compressor, 2.42 us at 16 requests) no longer exists.  The
    Triton arm cannot follow: its G2 kernel takes the prefix as an *input argument*
    (``gbsa_qsa.py:326-339``).

    ``prefix`` is now the **output** the kernel publishes its computed prefix into (write-only;
    nothing reads it back on device).  Passing one only selects where that mirror lands -- a
    caller with a graph-capture-safe buffer can supply it, and a probe can then compare the
    folded arithmetic against ``group_prefix_tl`` bitwise.  When it is ``None`` a fresh tensor is
    allocated, exactly as ``group_prefix_tl`` used to allocate it, so the host-side allocation
    count is unchanged.
    """
    rows = int(rows)
    if prefix is None:
        prefix = torch.empty(int(num_requests), dtype=torch.int32,
                             device=query_start_loc.device)
    nprog = -(-rows // int(ratio)) + int(num_requests)
    grid, ppb = g2_cfg(nprog)
    kern = _g2_kernel((grid, ppb), int(raw_keys.shape[2]), int(rotary_dim), int(ratio),
                      int(mrope_h), int(mrope_w), norm_eps)
    kern(
        raw_keys, raw_positions, compressor_state_cache, rope_cache,
        compressor_state_block_table, token_to_req, query_start_loc,
        logical_positions, compressed_slots, norm_weight, rotary_cache, compressed_cache,
        prefix,
        rows, int(num_requests), int(num_compressor_state_blocks),
        int(compressed_cache.shape[0] * compressed_cache.shape[1]),
        int(rotary_rows or rotary_cache.shape[0]),
        nprog,
    )
    return prefix
