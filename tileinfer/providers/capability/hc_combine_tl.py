"""``HC.combine`` (final injection write-back) as a **TileLang** kernel.

What this replaces
------------------
``tileinfer/providers/capability/hc_combine.py``'s ``_combine_final_kernel`` (Triton), which is
itself the replacement of the vendor ``_hc_combine_final_kernel``
(``vllm_ascend/ops/triton/qwen4_exp/hc.py:439``).  Same operator, same contract::

    out[row, s*GROUP_DIM + i] = residual[row, s*GROUP_DIM + i]
                                + injection[row, s] * block_output[row, i]

a pure elementwise blend whose only rounding is the single fp32 -> bf16 of the store, plus the
two optional write-through branches the Triton carrier grew:

* ``WRITE_STATS``  -- per-(row, stream) ``rstd = rsqrt(mean(o.^2) + eps)`` from the **stored**
  bf16 value, which is what ``HC.mix``'s stats kernel would otherwise re-read 62.9 MB to compute;
* ``WRITE_INJ``    -- **reserved**: the stage-2b ``[T, HC]`` injection half was measured a net
  regression end-to-end and deleted on 2026-12-11 (``docs/topics/hc_chain.md``).  The
  builder flag and its branch stay only so the kernel signature is unchanged; the product path
  always passes ``False``, i.e. the stage-2 operator.

Why this file exists
--------------------
The project rule is that every self-written kernel is TileLang; the Triton carrier exists only
because ``import tilelang`` was broken in the Qwen4 venv until 2026-12-10.  This module is the
TileLang carrier.  It is **no longer the default carrier**: the flat-grid rewrite
(``hc_combine_tl_grid.py``) is 0.62-0.76x Triton in the decode band while this one is 1.26x at
T=1 and slower at every larger measured shape, so ``hc_combine.launch`` selects the grid carrier
and reaches this one only through ``TILEINFER_QWEN4_HC_COMBINE_TL_CARRIER=legacy``.

Removal note (2026-12-11) — this carrier wins **no** measured shape
-------------------------------------------------------------------
Per the policy in ``docs/topics/step_ledger.md`` a TileLang implementation that is
slower with no concrete path to parity is deleted, not kept behind a default-off env.  This one is
superseded by the grid rewrite (``docs/topics/hc_chain.md`` §9; original ``docs/design/hc_combine_grid_probe.md`` §7, 已归档: "The carrier is 1.23x
faster than the old TileLang carrier at 640 and 1.12x at 1165", and 0.62-0.76x vs 1.26x+ in the
decode band).  It is kept for exactly one reason: it is the row-serial reference the grid rewrite
is argued against, and other in-flight measurements quote it.  **Scheduled for deletion on
2026-12-18** unless a shape is measured where it beats both Triton and the grid carrier.

Contract, and the one place it is narrower
------------------------------------------
Shapes / dtypes / in-place-ness are the Triton kernel's: same ``[rows, D]`` residual,
``[rows, GD]`` block output, optional ``[rows, HC]`` injection (bf16 **or** fp32), out-of-place
``new_empty`` output of ``residual.dtype``, strides taken from the tensors.  The narrowing is that
a TileLang ``T.Tensor((rows, D), ...)`` argument is a dense buffer, so a **non-unit row stride**
(``stride(0) != D``) is not expressible; :func:`supported` refuses it and the caller keeps the
Triton kernel, which does handle it.  Nothing delegates to the vendor differently -- a refused
shape simply stays on the incumbent Triton path.

Arithmetic (kept statement for statement, because the claim is about *this* order)
----------------------------------------------------------------------------------
``f32 load -> (multiply by injection) -> add -> single bf16 store``; the stats/inj branches read
the bf16 value back, square it in fp32, and reduce over the same 2048-wide axis with
``T.reduce_sum``; ``_injection_from_gate_dot`` uses the integer round-to-nearest-even narrowing
(``(i + 0x7FFF + ((i >> 16) & 1)) & -65536``) the Triton carrier uses, so a cast that feeds
arithmetic cannot be folded away.

Tiling
------
``ROWS_PER_PROG = 4`` when ``rows >= 1024`` else ``2`` (the same frozen integer rule the Triton
carrier uses: it is a Python constant chosen from ``rows``, never a device value), and one block
walks its rows serially with a ``[HC, GROUP_DIM]`` working set in UB.  ``rows`` is a compile-time
constant here (the Triton kernel takes it as a runtime scalar), so the kernel is compiled once per
token count; the wrapper caches compiled kernels per shape.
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

_log = logging.getLogger("tileinfer.providers.hc_combine_tl")

#: Qwen4-35B-A3B hyper-connection geometry (the caller passes HC/GD; these document the shape).
HC = 4
H = 2048
D = HC * H

#: The frozen tiling rule, copied from ``hc_combine`` (not imported: the two carriers must not
#: depend on each other, and a test pins the constants equal).
ROWS_PER_PROG_BIG = 4
ROWS_PER_PROG_SMALL = 2
RPP_BIG_AT = 1024

#: Host g++ is 10.3; its libstdc++ lacks std::bit_cast, which tl_templates/ascend/numeric_limits.h
#: needs.  Documented qwen4 fix, not a tilelang change (``hc_mix_tl`` uses the same list).
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

#: Default OFF.  ``hc_combine.launch`` asks :func:`enabled` once per process.
ENV = "TILEINFER_QWEN4_HC_COMBINE_TL"
_TRUE = {"1", "true", "yes", "on"}

_ENABLED: Optional[bool] = None


def available() -> bool:
    return _TL_AVAILABLE


def unavailable_reason() -> str:
    return _TL_ERROR


def enabled() -> bool:
    """Whether the TileLang carrier is selected (read once; ``ENV`` default unset -> False)."""
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get(ENV, "").strip().lower() in _TRUE
    return _ENABLED


def reset_for_tests() -> None:
    global _ENABLED
    _ENABLED = None
    _CACHE.clear()


def rows_per_prog(rows: int) -> int:
    return ROWS_PER_PROG_BIG if int(rows) >= RPP_BIG_AT else ROWS_PER_PROG_SMALL


# --------------------------------------------------------------------------- #
# the kernel
# --------------------------------------------------------------------------- #
def build(rows: int, hc: int, gd: int, rpp: int, has_injection: bool, inj_dtype: str,
          write_stats: bool, write_inj: bool, eps: float):
    """One ``prim_func`` for one (shape, flag) combination.  Pure data in, kernel out."""
    inj_dtype = inj_dtype or "bfloat16"   # a disabled INJ argument still needs a declarable dtype
    dim = hc * gd
    nprog = max(1, -(-rows // rpp))
    need_stats = bool(write_stats or write_inj)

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
        with T.Kernel(nprog) as bx:
            rb = T.alloc_shared((1, dim), "bfloat16")
            bb = T.alloc_shared((1, gd), "bfloat16")
            ib = T.alloc_shared((1, hc), inj_dtype)
            ob = T.alloc_shared((1, dim), "bfloat16")
            # The stats/inj working set is [HC, GD] fp32 (32 KiB at Qwen4) and is shared by the
            # two branches: squaring for the rstd reduction, gate-product for the injection dot.
            fq = T.alloc_shared((hc, gd), "float32")
            red = T.alloc_shared((hc,), "float32")
            ssq = T.alloc_shared((hc,), "float32")
            rst = T.alloc_shared((hc,), "float32")
            gv = T.alloc_shared((1, gd), "float32")
            gw = T.alloc_shared((hc, gd), "bfloat16")
            xn = T.alloc_shared((1, gd), "bfloat16")
            acc = T.alloc_shared((hc,), "float32")
            ivb = T.alloc_shared((1, hc), "bfloat16")

            if write_stats:
                # Only program 0 stores the stamp: letting every program write the same 4-byte
                # address cost +19..+104 us in the Triton carrier (measured, p7s2_attr.json).
                if bx == 0:
                    STAMP[0] = SEQ

            for k in T.serial(rpp):
                row = bx * rpp + k
                if row < rows:
                    T.copy(RES[row:row + 1, 0:dim], rb)
                    T.copy(BLK[row:row + 1, 0:gd], bb)
                    if has_injection:
                        T.copy(INJ[row:row + 1, 0:hc], ib)
                    with T.SimtVF():
                        for st, cc in T.Parallel(hc, gd):
                            b = T.Cast("float32", bb[0, cc])
                            if has_injection:
                                b = b * T.Cast("float32", ib[0, st])
                            ob[0, st * gd + cc] = T.Cast(
                                "bfloat16", T.Cast("float32", rb[0, st * gd + cc]) + b)
                    T.copy(ob, OUT[row:row + 1, 0:dim])
                    if need_stats:
                        # The stored bf16 value, squared in fp32 and reduced over the same
                        # 2048-wide axis the stats kernel uses.
                        with T.SimtVF():
                            for st, cc in T.Parallel(hc, gd):
                                fq[st, cc] = (T.Cast("float32", ob[0, st * gd + cc])
                                              * T.Cast("float32", ob[0, st * gd + cc]))
                        with T.SimtVF():
                            T.reduce_sum(fq, ssq, dim=1, clear=True)
                        with T.SimtVF():
                            for st in T.Parallel(hc):
                                rst[st] = T.rsqrt(ssq[st] / T.float32(gd) + T.float32(eps))
                        if write_stats:
                            T.copy(rst, RSTD[row:row + 1, 0:hc])
                    if write_inj:
                        # Sequential over the four streams, exactly like the stats kernel's
                        # ``inj += ...`` loop.  The row select is exact, so reading row ``st``
                        # directly is the same value the Triton carrier gets by summing the
                        # other three zero rows.
                        with T.SimtVF():
                            for st in T.Parallel(hc):
                                acc[st] = T.float32(0)
                        for st in T.serial(hc):
                            T.copy(GAMMA[st * gd:st * gd + gd], gv[0, 0:gd])
                            with T.SimtVF():
                                for cc in T.Parallel(gd):
                                    v = ((T.Cast("float32", ob[0, st * gd + cc])
                                          * (T.float32(1) + gv[0, cc])) * rst[st])
                                    xn[0, cc] = T.Cast("bfloat16", v)
                            T.copy(GATE[0:hc, st * gd:st * gd + gd], gw)
                            with T.SimtVF():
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
                                # _bf16_rne, integer form: the cast-and-back is folded away when
                                # it feeds arithmetic, so the rounding is done on the bit pattern.
                                i32 = T.reinterpret(q, "int32")
                                r32 = T.reinterpret(
                                    (i32 + 0x7FFF + ((i32 >> 16) & 1)) & -65536, "float32")
                                ivb[0, r] = T.Cast(
                                    "bfloat16",
                                    T.float32(2) * (T.float32(1) / (
                                        T.float32(1) + T.exp(-r32))))
                        T.copy(ivb, INJ_OUT[row:row + 1, 0:hc])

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


def _kernel(rows: int, hc: int, gd: int, rpp: int, has_injection: bool, inj_dtype: str,
            write_stats: bool, write_inj: bool, eps: float):
    key = (rows, hc, gd, rpp, has_injection, inj_dtype, write_stats, write_inj, float(eps))
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(
            build(rows, hc, gd, rpp, has_injection, inj_dtype, write_stats, write_inj, eps),
            out_idx=None,
            compile_flags=COMPILE_FLAGS,
        )
        _CACHE[key] = kern
    return kern


def supported(residual: torch.Tensor, block_output: torch.Tensor,
              injection: Optional[torch.Tensor], p: Dict[str, Any]) -> bool:
    """Whether this carrier can serve the plan.  ``False`` keeps the Triton kernel, never fails."""
    if not _TL_AVAILABLE or not enabled():
        return False
    rows, dim, hc, gd = int(p["T"]), int(p["D"]), int(p["HC"]), int(p["GD"])
    if residual.dtype is not torch.bfloat16:
        return False
    # Dense row stride only: a TileLang tensor argument is a contiguous buffer, while the Triton
    # kernel indexes with stride(0) (the vendor allows a view with stride(0) = 2*D).
    for t, shape in ((residual, (rows, dim)), (block_output, (rows, gd))):
        if tuple(t.shape) != shape or t.stride(0) != shape[1]:
            return False
    if injection is not None:
        if tuple(injection.shape) != (rows, hc) or injection.stride(0) != hc:
            return False
        if injection.dtype not in (torch.bfloat16, torch.float32):
            return False
    if hc * gd > 16384:  # the UB ceiling the Triton carrier also enforces
        return False
    return True


def launch(residual: torch.Tensor, block_output: torch.Tensor,
           injection: Optional[torch.Tensor], p: Dict[str, Any]) -> torch.Tensor:
    """Run the TileLang kernel.  Same arguments and same return contract as ``hc_combine.launch``."""
    rows, dim, hc, gd = int(p["T"]), int(p["D"]), int(p["HC"]), int(p["GD"])
    out = residual.new_empty(residual.shape)
    if not rows:
        return out
    rpp = int(p.get("rpp") or rows_per_prog(rows))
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
    dev = residual.device
    rstd = stats["rstd"] if write_stats else _dummy((rows, hc), torch.float32, dev)
    stamp = stats["stamp"] if write_stats else _dummy((1,), torch.int32, dev)
    inj_out = _dummy((rows, hc), torch.bfloat16, dev)
    gamma = _dummy((dim,), torch.float32, dev)
    gate = _dummy((hc, dim), torch.bfloat16, dev)
    inj_arg = injection
    if inj_arg is None:
        inj_arg = _dummy((rows, hc), torch.bfloat16, dev)
    _kernel(rows, hc, gd, rpp, injection is not None, inj_dtype, write_stats, write_inj,
            eps)(residual, block_output, inj_arg, out, rstd, stamp, inj_out, gamma, gate,
                 int(seq))
    return out


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["HC", "H", "D", "ROWS_PER_PROG_BIG", "ROWS_PER_PROG_SMALL", "RPP_BIG_AT",
           "ENV", "available", "unavailable_reason", "enabled", "reset_for_tests",
           "rows_per_prog", "build", "supported", "launch", "metrics"]
