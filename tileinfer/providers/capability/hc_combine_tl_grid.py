"""``HC.combine`` as a **flat-grid TileLang** kernel (the grid-parallel rewrite of ``hc_combine_tl``).

Why this module exists
======================
``hc_combine_tl`` is bitwise on ``out``/``inj`` but 2-3.5x slower than the Triton incumbent at the
decode shapes and 6x slower with ``WRITE_STATS``.  Its decomposition is the known-bad one (the same
disease ``docs/topics/platform_facts.md`` diagnosed in ``moe_finalize``): **one program walks
``ROWS_PER_PROG`` rows serially**, and *inside* the row loop each phase is its own
``[DMA into UB, wait, vector op]`` round trip -- ``T.copy`` residual, ``T.copy`` block,
``T.copy`` injection, one ``T.SimtVF`` blend, ``T.copy`` store, and (stats) a second full pass to
square the stored value, a ``T.reduce_sum``, an ``rsqrt`` pass and another store.  The UB working
set is single-buffered, so the DMA never overlaps the vector pipe and every row pays ~8
notify/wait.

This carrier is the same three moves the probe validated on ``moe_finalize``:

1. **flat grid** -- ``pid`` is decoded into ``(row block, stream group, column chunk)`` at the top
   of the kernel, there is no per-row TIR loop and no serial row walk;
2. **all gathers before one wait** -- every ``T.copy`` in the block is issued back to back and the
   scheduler coalesces them into a single MTE2->V wait (measured: 16 gm2ub + 4 ub2gm at
   ``BR=4`` lower to 2 notify / 2 wait, 0 ``asc_syncthreads``);
3. **one ``T.SimtVF`` region** -- the blend for the whole owned tile is one compile-time-unrolled
   expression (``for r, st, cc in T.Parallel(BR, SP, WB)``), one V->MTE3 wait, one store per row.

Two decompositions, because the stats variant is a different problem
--------------------------------------------------------------------
* **plain** (``WRITE_STATS=False``): the tile is ``(BR rows) x (SP of the HC streams) x
  (WB of the GROUP_DIM columns)`` and all three are tunable, because an elementwise blend has no
  coupling along any axis.  ``SP=HC, WB=GD`` is the DMA-cheapest tile (one contiguous copy per
  row); splitting ``WB`` is what buys occupancy at ``T <= 16``.
* **stats** (``WRITE_STATS``): ``rstd[r, s]`` is a mean over the **whole**
  ``GROUP_DIM``, so a program that owns only a column chunk cannot finish a reduction without a
  cross-block combine (a GM atomic or a second kernel, both of which make the result
  non-reproducible or add a launch).  The reduction shape therefore changes instead of the grid:
  a program owns **one row and all HC streams** (``BR=1, SP=HC, WB=GD``) and the sum of squares of
  all four streams is a **single** ``T.reduce_sum(fq[HC, GD] -> ssq[HC], dim=1)`` call -- one SIMT
  tree, not one per row per stream.  What the grid removes here is the *rest*: the squares are
  written in the **same** ``T.SimtVF`` region as the blend (the old carrier paid a second full
  8192-lane pass over the stored value), and the row's DMAs are still one batch.

The L2 store policy (measured, and the reason the large shapes are not hopeless)
-------------------------------------------------------------------------------
TileLang's UB->GM copy defaults to ``asc_store_l2_cache_mode::NOTALLOC_CLEAN`` (4), i.e. the store
**does not allocate in L2**.  Triton's store allocates.  On this chip that default alone costs
1.7-1.9x on a pure 16 KiB copy at ``T >= 640`` (``.work/port_tl/hc_combine_l2_probe.json``: a
16 KiB in / 16 KiB out copy per row at ``T=640`` is 8.0 us with the default, 4.7 us with
``NORMAL_FIRST_VICTIM`` (0), against 4.2 us for the Triton copy).  It changes no bytes, so this
carrier passes ``l2_cache_ctrl=0`` on the stores, which is the documented default write-back
policy.  That single annotation is worth more than the whole decomposition at the prefill shapes.

Selection
---------
**Default ON** (policy flip 2026-12-11, ``docs/topics/step_ledger.md``): this carrier is
what ``hc_combine.launch`` uses for the shapes it wins -- the **plain** variant at ``1 <= T <= 16``
(0.62-0.76x Triton, bitwise ``out``).  ``TILEINFER_QWEN4_HC_COMBINE_TL_GRID=0`` is the module-level
kill switch, and ``TILEINFER_QWEN4_HC_COMBINE_TL=0`` is the capability-level rollback; both restore
the Triton kernel.  :func:`supported` still refuses every shape this kernel cannot honour, so an
unmeasured shape (non-dense row stride, wider than the UB budget) is served by Triton, never by a
guess.
"""

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

try:  # a CPU-only box has no tilelang, and must still be able to import the contract
    import tilelang
    import tilelang.ascend.language as T

    _TL_AVAILABLE = True
    _TL_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only without tilelang
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TL_AVAILABLE = False
    _TL_ERROR = f"{type(exc).__name__}: {exc}"

_log = logging.getLogger("tileinfer.providers.hc_combine_tl_grid")

#: Qwen4-35B-A3B hyper-connection geometry (the caller passes HC/GD; these document the shape).
HC = 4
H = 2048
D = HC * H

#: The incumbent's frozen rule.  Kept only so a test can pin that this carrier does *not* use it
#: (its whole point is that the row-serial tiling is the disease); imported nowhere.
ROWS_PER_PROG_BIG = 4
ROWS_PER_PROG_SMALL = 2
RPP_BIG_AT = 1024

#: Grid tiling of the **plain** kernel.  ``WB`` must divide ``GROUP_DIM`` (a column chunk stays
#: inside one stream, so the stream index is a per-program constant) and be at least ``MIN_WB``
#: elements.  ``BR`` is 1 or 2 and must divide ``rows`` (there is no tail mask: a guarded copy
#: would have to be written twice, once per branch, and the flat grid's whole point is that the
#: body is branch-free).
#:
#: The two regimes come from the measurement, not from a model
#: (``.work/port_tl/hc_combine_grid.json``, 11 rounds x 100 replays, median of round medians):
#:
#: * ``T <= 16`` (decode band): the kernel is **latency**-bound -- one wave of 16-32 programs
#:   hides nothing, so the tile wants ~16-32 programs and the *narrowest* column chunk that gets
#:   there (a 128-wide chunk at ``T=1`` is 0.77x Triton; the whole-row tile is 1.26x).
#: * ``T >= 128`` (prefill/verify): the kernel is **throughput**-bound, the tile wants the whole
#:   row (one contiguous DMA per row) and, when ``rows`` is even, 2 rows per program: 640 x
#:   whole-row is 2.98x Triton at ``BR=1`` and 2.69x at ``BR=2``, and 1165 with ``BR=5`` was
#:   1.3 % off ``BR=1`` -- not worth an irregular rule.
PLAIN_TARGET_P = 32          # measured best at T=8..16 (one wave of 32 programs)
PLAIN_TARGET_P_SMALL = 16    # measured best at T<=4
PLAIN_SMALL_T_MAX = 4
PLAIN_SPLIT_T_MAX = 16       # above this the whole-row tile wins
PLAIN_BR2_AT = 128           # above this, 2 rows per program (when rows is even)
PLAIN_MAX_BR = 16
MIN_WB = 128
#: UB budget used by the tiling rule.  192 KiB is the 910B figure; the 950 UB is larger, but the
#: rule is checked against the conservative number so a refused shape is refused here, not by a
#: compile error.
UB_BUDGET = 192 * 1024

#: L2 cache policy for the GM->UB loads and the UB->GM stores.  ``0`` is
#: ``NORMAL_FIRST_VICTIM`` (allocate in L2) for both directions -- the documented default
#: write-back behaviour, and what Triton's generated copies use.  TileLang's store default is
#: ``NOTALLOC_CLEAN`` (4); see the module docstring for the measurement.
LOAD_L2 = 0
STORE_L2 = 0

#: Thread count of a SimtVF region: at most ``MAX_ELEMS_PER_THREAD`` bf16 per thread, never fewer
#: than 128 threads, never more than ``MAX_THREADS`` (``docs/topics/platform_facts.md``
#: rule 2: a wrong thread/tile ratio cost 11 points on ``moe_finalize`` at a 1024-wide tile).
MAX_ELEMS_PER_THREAD = 4
MAX_THREADS = 2048
MIN_THREADS = 128


def threads_for(width: int) -> int:
    """Thread count for an elementwise region of ``width`` elements.  Pure integer function."""
    return max(MIN_THREADS, min(MAX_THREADS, int(width) // MAX_ELEMS_PER_THREAD))

#: Host g++ is 10.3; its libstdc++ lacks std::bit_cast, which tl_templates/ascend needs (same flag
#: as the other carriers).
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

#: **Default ON.**  The capability module owns *which shapes* (the plain decode band); this
#: switch is the carrier-level kill switch, and only an explicit false spelling turns it off.
ENV = "TILEINFER_QWEN4_HC_COMBINE_TL_GRID"
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

_ENABLED: Optional[bool] = None


def available() -> bool:
    return _TL_AVAILABLE


def unavailable_reason() -> str:
    return _TL_ERROR


def enabled() -> bool:
    """Cached kill switch: ON unless the variable spells an explicit false."""
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get(ENV, "").strip().lower() not in _FALSE
    return _ENABLED


def reset_for_tests() -> None:
    global _ENABLED
    _ENABLED = None
    _CACHE.clear()


# --------------------------------------------------------------------------- #
# tiling (pure integer functions: a captured graph must not read a device value)
# --------------------------------------------------------------------------- #
def _ub_bytes(br: int, sp: int, wb: int, hc: int, need_stats: bool, write_inj: bool) -> int:
    """Static UB footprint of one program's working set, in bytes."""
    b = br * sp * wb * 2      # residual tile
    b += br * sp * wb * 2     # output tile
    b += br * wb * 2          # block-output slice (shared by all streams)
    b += br * hc * 2          # injection row(s)
    if need_stats:
        b += br * hc * wb * 4  # squares, fp32
        b += br * hc * 8      # ssq + rstd
    if write_inj:
        b += hc * wb * 4       # gamma chunk
        b += hc * wb * 2       # gate chunk
        b += wb * 2            # normalised stream
    return b


def _make_tile(br: int, sp: int, wb: int, hc: int, gd: int, rows: int) -> Dict[str, int]:
    return {"BR": br, "SP": sp, "WB": wb,
            "P": (rows // br) * (hc // sp) * (gd // wb)}


def _chunks(rows: int, target: int, gd: int) -> int:
    """Column chunks per row: the smallest power of two that reaches ``target`` programs."""
    n = max(1, -(-int(target) // max(1, int(rows))))
    n = 1 << (n - 1).bit_length()
    while n > 1 and gd // n < MIN_WB:
        n //= 2
    return n


def tiles_for(rows: int, hc: int, gd: int, write_stats: bool = False,
              write_inj: bool = False) -> Dict[str, int]:
    """The flat-grid tiling for one shape/flags combination.  Pure integer rule.

    * ``write_inj``: one program per row, all streams, whole width (the per-stream ``gamma``/
      ``gate`` loop is the incumbent's, not the grid's).
    * ``write_stats``: same shape, because ``rstd`` needs the whole ``GROUP_DIM`` per stream; 2
      rows per program when that is expressible (640 stats: 3.55x Triton at ``BR=2`` vs 3.96x at
      ``BR=1``; at ``T=16`` ``BR=2`` is *worse*, 2.39x vs 1.59x, so the split only happens above
      ``PLAIN_BR2_AT``).
    * plain: whole row above ``PLAIN_SPLIT_T_MAX``, otherwise the narrowest chunk that reaches
      the measured occupancy target.
    """
    rows, hc, gd = int(rows), int(hc), int(gd)
    br2 = (rows % 2 == 0 and rows >= PLAIN_BR2_AT)
    if write_inj or write_stats:
        need = bool(write_stats or write_inj)
        br = 1
        if not write_inj and br2 and _ub_bytes(2, hc, gd, hc, need, write_inj) <= UB_BUDGET:
            br = 2
        return _make_tile(br, hc, gd, hc, gd, rows)

    if rows > PLAIN_SPLIT_T_MAX:
        br = 2 if (br2 and _ub_bytes(2, hc, gd, hc, False, False) <= UB_BUDGET) else 1
        return _make_tile(br, hc, gd, hc, gd, rows)

    target = PLAIN_TARGET_P_SMALL if rows <= PLAIN_SMALL_T_MAX else PLAIN_TARGET_P
    return _make_tile(1, hc, gd // _chunks(rows, target, gd), hc, gd, rows)


# --------------------------------------------------------------------------- #
# the kernel
# --------------------------------------------------------------------------- #
def build(rows: int, hc: int, gd: int, tiles: Dict[str, int], has_injection: bool,
          inj_dtype: str, write_stats: bool, write_inj: bool, eps: float):
    """One flat-grid ``prim_func`` for one (shape, tile, flags) combination."""
    inj_dtype = inj_dtype or "bfloat16"   # a disabled INJ argument still needs a declarable dtype
    rows, hc, gd = int(rows), int(hc), int(gd)
    dim = hc * gd
    br, sp, wb = int(tiles["BR"]), int(tiles["SP"]), int(tiles["WB"])
    nchunk, nsg = gd // wb, hc // sp
    if gd % wb or hc % sp or br < 1:
        raise ValueError(f"bad tile BR={br} SP={sp} WB={wb} for hc={hc} gd={gd}")
    tile_row = sp * wb          # elements of the [row, dim] axis this program owns
    nprog = max(1, (rows // br) * nsg * nchunk)
    need_stats = bool(write_stats or write_inj)
    if need_stats and (sp != hc or wb != gd):
        raise ValueError("the stats/inj variants need the whole row in one program")
    if write_inj and br != 1:
        raise ValueError("write_inj keeps BR=1")
    if rows % br:
        raise ValueError(f"BR={br} does not divide rows={rows}")
    contig = (sp == hc and wb == gd)   # the owned columns are the whole row: one DMA per row
    wid = br * hc                       # rows of the squares buffer
    th = int(tiles.get("TH") or 0) or threads_for(br * sp * wb)  # blend region
    th_w = threads_for(gd)              # one stream of the inj loop
    th_g = threads_for(hc * gd)         # the [HC, GD] gate product

    @T.prim_func
    def main(RES: T.Tensor((rows, dim), "bfloat16"),
             BLK: T.Tensor((rows, gd), "bfloat16"),
             INJ: T.Tensor((rows, hc), inj_dtype),
             OUT: T.Tensor((rows, dim), "bfloat16"),
             RSTD: T.Tensor((rows, hc), "float32"),
             STAMP: T.Tensor((1,), "int32"),
             INJ_OUT: T.Tensor((rows, hc), "bfloat16"),
             GAMMA: T.Tensor((dim,), "float32"),
             GATE: T.Tensor((hc, dim), "bfloat16"),
             SEQ: T.int32):
        with T.Kernel(nprog) as pid:
            # pid -> (row block, stream group, column chunk): no per-row loop anywhere below.
            rb = pid // (nsg * nchunk)
            sg = (pid % (nsg * nchunk)) // nchunk
            ck = pid % nchunk
            r0 = rb * br
            s0 = sg * sp
            c0 = ck * wb

            res_b = T.alloc_shared((br, tile_row), "bfloat16")
            ob = T.alloc_shared((br, tile_row), "bfloat16")
            blk_b = T.alloc_shared((br, wb), "bfloat16")
            ib = T.alloc_shared((br, hc), inj_dtype)
            # stats/inj working set (dead-code-eliminated in a plain build).
            fq = T.alloc_shared((wid, wb), "float32")
            ssq = T.alloc_shared((wid,), "float32")
            rst2 = T.alloc_shared((br, hc), "float32")
            red = T.alloc_shared((hc,), "float32")
            acc = T.alloc_shared((hc,), "float32")
            gv = T.alloc_shared((1, gd), "float32")
            gw = T.alloc_shared((hc, gd), "bfloat16")
            xn = T.alloc_shared((1, gd), "bfloat16")
            ivb = T.alloc_shared((1, hc), "bfloat16")

            if write_stats:
                # Only program 0 stores the stamp (every program writing the same 4-byte address
                # cost +19..+104 us in the Triton carrier, measured, p7s2_attr.json).
                if pid == 0:
                    STAMP[0] = SEQ

            # ---- 1. every gather of the tile, issued back to back -------------------------
            #   contig (SP=HC, WB=GD): the owned columns are the whole row, so it is ONE
            #   contiguous copy per row -- exactly Triton's memref.copy of the [HC, GD] tile.
            for r in tuple(range(br)):
                if contig:
                    T.copy(RES[r0 + r, 0:dim], res_b[r, 0:dim], l2_cache_ctrl=LOAD_L2)
                    T.copy(BLK[r0 + r, 0:gd], blk_b[r, 0:gd], l2_cache_ctrl=LOAD_L2)
                else:
                    for st in tuple(range(sp)):
                        T.copy(RES[r0 + r, (s0 + st) * gd + c0:(s0 + st) * gd + c0 + wb],
                               res_b[r, st * wb:st * wb + wb], l2_cache_ctrl=LOAD_L2)
                    T.copy(BLK[r0 + r, c0:c0 + wb], blk_b[r, 0:wb], l2_cache_ctrl=LOAD_L2)
            if has_injection:
                T.copy(INJ[r0:r0 + br, 0:hc], ib, l2_cache_ctrl=LOAD_L2)

            # ---- 2. the whole blend (+ squares) in ONE vector region, one wait ------------
            with T.SimtVF(threads=th):
                for r, st, cc in T.Parallel(br, sp, wb):
                    v = T.Cast("float32", res_b[r, st * wb + cc])
                    b = T.Cast("float32", blk_b[r, cc])
                    if has_injection:
                        b = b * T.Cast("float32", ib[r, s0 + st])
                    ob[r, st * wb + cc] = T.Cast("bfloat16", v + b)
                    if need_stats:
                        # The *stored* bf16 value, squared in fp32: read back from UB so the
                        # narrowing cannot be folded into the square's operand.
                        q = T.Cast("float32", ob[r, st * wb + cc])
                        fq[r * hc + st, cc] = q * q

            # ---- 3. one store per owned row ---------------------------------------------
            for r in tuple(range(br)):
                if contig:
                    T.copy(ob[r, 0:dim], OUT[r0 + r, 0:dim], l2_cache_ctrl=STORE_L2)
                else:
                    for st in tuple(range(sp)):
                        T.copy(ob[r, st * wb:st * wb + wb],
                               OUT[r0 + r, (s0 + st) * gd + c0:(s0 + st) * gd + c0 + wb],
                               l2_cache_ctrl=STORE_L2)

            # ---- 4. stats: ONE reduce over the whole [HC, GD] tile, then rsqrt -------------
            if need_stats:
                with T.SimtVF():
                    T.reduce_sum(fq, ssq, dim=1, clear=True)
                with T.SimtVF():
                    for r, st in T.Parallel(br, hc):
                        rst2[r, st] = T.rsqrt(ssq[r * hc + st] / T.float32(gd)
                                              + T.float32(eps))
                if write_stats:
                    T.copy(rst2, RSTD[r0:r0 + br, 0:hc], l2_cache_ctrl=STORE_L2)

            # ---- 5. WRITE_INJ: **reserved**, dead in the product path ----------------------
            # The stage-2b ``inj`` half was deleted on 2026-12-11 (measured net regression,
            # ``docs/topics/hc_chain.md``).  ``write_inj`` is pinned to ``False`` in
            # ``supported``/``launch`` and GAMMA/GATE are unread dummies, so this branch is
            # kept only so the kernel signature stays stable; nothing here may be re-armed.
            if write_inj:
                with T.SimtVF():
                    for st in T.Parallel(hc):
                        acc[st] = T.float32(0)
                for st in T.serial(hc):
                    T.copy(GAMMA[st * gd:st * gd + gd], gv[0, 0:gd], l2_cache_ctrl=LOAD_L2)
                    with T.SimtVF(threads=th_w):
                        for cc in T.Parallel(gd):
                            v = ((T.Cast("float32", ob[0, st * gd + cc])
                                  * (T.float32(1) + gv[0, cc])) * rst2[0, st])
                            xn[0, cc] = T.Cast("bfloat16", v)
                    T.copy(GATE[0:hc, st * gd:st * gd + gd], gw, l2_cache_ctrl=LOAD_L2)
                    with T.SimtVF(threads=th_g):
                        for r, cc in T.Parallel(hc, gd):
                            fq[r, cc] = (T.Cast("float32", gw[r, cc])
                                         * T.Cast("float32", xn[0, cc]))
                    with T.SimtVF():
                        T.reduce_sum(fq, red, dim=1, clear=True)
                    with T.SimtVF():
                        for r in T.Parallel(hc):
                            acc[r] = acc[r] + red[r]
                with T.SimtVF():
                    for r in T.Parallel(hc):
                        q = acc[r] / T.float32(hc)
                        # _bf16_rne, integer form, exactly the Triton carrier's rounding.
                        i32 = T.reinterpret(q, "int32")
                        r32 = T.reinterpret(
                            (i32 + 0x7FFF + ((i32 >> 16) & 1)) & -65536, "float32")
                        ivb[0, r] = T.Cast(
                            "bfloat16", T.float32(2) * (T.float32(1) / (T.float32(1)
                                                                       + T.exp(-r32))))
                T.copy(ivb, INJ_OUT[r0:r0 + 1, 0:hc], l2_cache_ctrl=STORE_L2)

    return main


# --------------------------------------------------------------------------- #
# host side
# --------------------------------------------------------------------------- #
_CACHE: Dict[Tuple[Any, ...], Any] = {}
#: Never-read pointers for the arguments a flag disables.  Keyed by (shape, dtype, device); the
#: shapes are part of the packed ABI, so a wrong one trips the check rather than reading garbage.
_DUMMY: Dict[Tuple[Any, ...], torch.Tensor] = {}


def _dummy(shape: Tuple[int, ...], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    key = (tuple(shape), dtype, str(device))
    buf = _DUMMY.get(key)
    if buf is None:
        buf = torch.zeros(tuple(shape), dtype=dtype, device=device)
        _DUMMY[key] = buf
    return buf


def _kernel(rows: int, hc: int, gd: int, tiles: Dict[str, int], has_injection: bool,
            inj_dtype: str, write_stats: bool, write_inj: bool, eps: float):
    t = (int(tiles["BR"]), int(tiles["SP"]), int(tiles["WB"]))
    key = (rows, hc, gd, t, has_injection, inj_dtype, write_stats, write_inj, float(eps))
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(
            build(rows, hc, gd, tiles, has_injection, inj_dtype, write_stats, write_inj, eps),
            out_idx=None,
            compile_flags=COMPILE_FLAGS,
        )
        _CACHE[key] = kern
    return kern


def supported(residual: torch.Tensor, block_output: torch.Tensor,
              injection: Optional[torch.Tensor], p: Dict[str, Any]) -> bool:
    """Whether this carrier can serve the plan.  ``False`` keeps the incumbent, never fails."""
    if not _TL_AVAILABLE or not enabled():
        return False
    try:
        rows, dim, hc, gd = int(p["T"]), int(p["D"]), int(p["HC"]), int(p["GD"])
    except (KeyError, TypeError, ValueError):
        return False
    if rows <= 0 or hc <= 0 or gd <= 0 or dim != hc * gd:
        return False
    if residual.dtype is not torch.bfloat16 or block_output.dtype is not torch.bfloat16:
        return False
    # Dense row stride only: a TileLang tensor argument is a contiguous buffer, while the
    # incumbent indexes with stride(0) (the vendor allows a view with stride(0) = 2*D).
    for t, shape in ((residual, (rows, dim)), (block_output, (rows, gd))):
        if tuple(t.shape) != shape or t.stride(0) != shape[1]:
            return False
    if injection is not None:
        if tuple(injection.shape) != (rows, hc) or injection.stride(0) != hc:
            return False
        if injection.dtype not in (torch.bfloat16, torch.float32):
            return False
    if hc & (hc - 1) or gd & (gd - 1):     # power-of-two widths (the [HC, GD] tile and WB)
        return False
    stats = p.get("stats")
    write_stats = stats is not None
    #: ``write_inj`` (the deleted stage-2b ``inj`` half) stays a **reserved** builder flag: the
    #: plan no longer carries an inj slot, so the product path always passes ``False`` here.
    write_inj = False
    tiles = p.get("tiles") or tiles_for(rows, hc, gd, write_stats, write_inj)
    br, sp, wb = int(tiles["BR"]), int(tiles["SP"]), int(tiles["WB"])
    th = int(tiles.get("TH") or 0)
    if br < 1 or sp not in (1, hc) or wb < MIN_WB or gd % wb or hc % sp:
        return False
    if rows % br or (th and not MIN_THREADS <= th <= MAX_THREADS):
        return False
    if write_stats and (sp != hc or wb != gd):
        return False
    if _ub_bytes(br, sp, wb, hc, write_stats, write_inj) > UB_BUDGET:
        return False
    return True


def launch(residual: torch.Tensor, block_output: torch.Tensor,
           injection: Optional[torch.Tensor], p: Dict[str, Any]) -> torch.Tensor:
    """Run the flat-grid kernel.  Same arguments and return contract as ``hc_combine.launch``."""
    rows, dim, hc, gd = int(p["T"]), int(p["D"]), int(p["HC"]), int(p["GD"])
    out = residual.new_empty(residual.shape)
    if not rows:
        return out
    stats = p.get("stats")
    write_stats = stats is not None
    #: Stage 2b's ``inj`` slot is gone (deleted 2026-12-11, §0.3): the plan carries no inj entry,
    #: so the reserved kernel flag is always off and the three inj-only arguments are dummies.
    write_inj = False
    seq = 0 if stats is None else int(stats["seq"])
    eps = 0.0 if stats is None else float(stats["eps"])
    inj_dtype = "bfloat16"
    if injection is not None:
        inj_dtype = "float32" if injection.dtype is torch.float32 else "bfloat16"
    tiles = p.get("tiles") or tiles_for(rows, hc, gd, write_stats, write_inj)
    dev = residual.device
    rstd = stats["rstd"] if write_stats else _dummy((rows, hc), torch.float32, dev)
    stamp = stats["stamp"] if write_stats else _dummy((1,), torch.int32, dev)
    inj_out = _dummy((rows, hc), torch.bfloat16, dev)
    gamma = _dummy((dim,), torch.float32, dev)
    gate = _dummy((hc, dim), torch.bfloat16, dev)
    inj_arg = injection
    if inj_arg is None:
        inj_arg = _dummy((rows, hc), torch.bfloat16, dev)
    _kernel(rows, hc, gd, tiles, injection is not None, inj_dtype, write_stats, write_inj,
            eps)(residual, block_output, inj_arg, out, rstd, stamp, inj_out, gamma, gate,
                 int(seq))
    return out


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["HC", "H", "D", "ROWS_PER_PROG_BIG", "ROWS_PER_PROG_SMALL", "RPP_BIG_AT",
           "PLAIN_TARGET_P", "PLAIN_TARGET_P_SMALL", "PLAIN_SMALL_T_MAX", "PLAIN_MAX_BR",
           "MIN_WB", "UB_BUDGET", "LOAD_L2", "STORE_L2", "ENV", "available",
           "unavailable_reason", "enabled", "reset_for_tests", "tiles_for", "build",
           "supported", "launch", "metrics"]
