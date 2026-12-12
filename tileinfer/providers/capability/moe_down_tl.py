"""Decode-band MoE ``down`` GMM as a **TileLang** kernel (vector-core GEMV).

What this replaces
------------------
``tileinfer/providers/capability/moe_down.py``'s ``_moe_down_main`` (Triton), which replaces the
vendor ``npu_grouped_matmul`` in ``AscendUnquantizedFusedMoEMethod.apply_gmm2``
(``vllm_ascend/ops/fused_moe/routed_experts.py:294``)::

    out[slot, n] = sum_k x[slot, k] * W[expert(slot), k, n]      # bf16 in, fp32 acc, bf16 out

Reachability, stated plainly
----------------------------
The module's own band is ``S <= moe_down.BAND_WIDE_S == 8`` slots, and ``band_for(s)`` only ever
returns the ``main`` grid shape there: ``_moe_down_wide`` (``16 < S <= 32``) is **unreachable dead
code in the incumbent** -- ``plan()`` rejects ``s > 8`` before the wide kernel could be selected.
No manifest installs the hook either (``bridge/compat_hooks.py`` declares it; no plan lists it), and
``moe_down``'s own docstring records that ``P=64`` and the 16..32 band lose to the vendor.  This
carrier therefore covers the only shape the operator can actually see, and does not resurrect the
wide tile: a second arithmetic carrier for code that cannot be called is a liability, not a port.

Why a vector GEMV and not ``T.gemm``
------------------------------------
At ``S <= 8`` the GMM is one matrix-vector product per slot (M == 1 per expert).  The incumbent
pads M to 16 and pays for a cube tile.  A cube path in TileLang would additionally need the ND->NZ
weight transform and a per-block dynamic expert base inside an L1 tile -- cost and risk for 8 rows.
This carrier keeps the K reduction on the **vector** unit instead: a ``[BK, BN]`` weight chunk in
UB, an fp32 accumulator per column, ascending k.  That is a different summation carrier from
``tl.dot`` (the cube reduces K in its own tree), so parity against the Triton arm is reported as a
ULP distribution, never as bitwise.

Selection
---------
``TILEINFER_QWEN4_MOE_DOWN_TL=1`` (default **unset/OFF**); ``moe_down.launch`` consults
:func:`enabled`, so the shipped path is untouched.
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch

try:
    import tilelang
    import tilelang.ascend.language as T

    _TL_AVAILABLE = True
    _TL_ERROR = ""
except Exception as exc:  # pragma: no cover
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TL_AVAILABLE = False
    _TL_ERROR = f"{type(exc).__name__}: {exc}"

#: Qwen4-35B-A3B geometry (copied from ``moe_down``; a test pins the values equal).
E = 256
K = 256
N = 2048
PER_E = K * N
BAND_MAIN_S = 8
BAND_WIDE_S = 8

#: K chunk held in UB: ``BK * BN`` bf16 = 64 KiB at BN=1024, so one column block streams 8 chunks.
BK = 32

COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]
ENV = "TILEINFER_QWEN4_MOE_DOWN_TL"
_TRUE = {"1", "true", "yes", "on"}
_ENABLED: Optional[bool] = None


def available() -> bool:
    return _TL_AVAILABLE


def unavailable_reason() -> str:
    return _TL_ERROR


def enabled() -> bool:
    global _ENABLED
    if _ENABLED is None:
        _ENABLED = os.environ.get(ENV, "").strip().lower() in _TRUE
    return _ENABLED


def reset_for_tests() -> None:
    global _ENABLED
    _ENABLED = None
    _CACHE.clear()


def band_for(s: int) -> Dict[str, Any]:
    """Same rule as ``moe_down.band_for`` for every ``s`` that ``plan`` accepts (``s <= 8``)."""
    s = int(s)
    if s <= 16:
        bn, ns = 1024, 2
    else:  # pragma: no cover - unreachable through plan(), kept so the rule cannot drift
        bn, ns = 512, 4
    return {"S": s, "BN": bn, "NS": ns, "P": s * ns}


def build(s: int, bn: int, ns: int, ne: int, kk: int, n: int, cdt: str):
    nprog = s * ns
    nchunk = kk // BK

    @T.prim_func
    def main(W: T.Tensor((ne, kk, n), "bfloat16"),
             X: T.Tensor((s, kk), "bfloat16"),
             CNT: T.Tensor((ne,), cdt),
             OUT: T.Tensor((s, n), "bfloat16")):
        with T.Kernel(nprog) as pid:
            e = pid // ns
            col = pid % ns
            n0 = col * bn
            eid = T.alloc_var("int32", init=0)
            row0 = T.alloc_var("int32", init=0)
            cnt = T.alloc_var("int32", init=0)
            total = T.alloc_var("int32", init=0)
            acc = T.alloc_shared((1, bn), "float32")
            ob = T.alloc_shared((1, bn), "bfloat16")
            xv = T.alloc_shared((1, kk), "bfloat16")
            wv = T.alloc_shared((BK, bn), "bfloat16")

            # ---- decode: the rank-e active expert, its first slot, its slot count.  Scalar on
            # purpose: row0/cnt end up in a DMA address, and a value written by the vector pipe
            # and read back from UB by the scalar unit has no ordering guarantee in the emitted
            # code (measured on ``moe_init``: the row landed in the wrong place).
            rank = T.alloc_var("int32", init=0)
            pref = T.alloc_var("int32", init=0)
            for j in T.serial(ne):
                c = T.Cast("int32", CNT[j])
                hit = (rank == e) & (c > 0)
                eid = eid + T.if_then_else(hit, j, 0)
                row0 = row0 + T.if_then_else(hit, pref, 0)
                cnt = cnt + T.if_then_else(hit, c, 0)
                rank = rank + T.if_then_else(c > 0, 1, 0)
                pref = pref + c
                total = total + c

            for r in T.serial(cnt):
                row = row0 + r
                T.copy(X[row:row + 1, 0:kk], xv)
                with T.SimtVF():
                    for j in T.Parallel(bn):
                        acc[0, j] = T.float32(0)
                for kc in T.serial(nchunk):
                    T.copy(W[eid, kc * BK:(kc + 1) * BK, n0:n0 + bn], wv)
                    with T.SimtVF():
                        for j in T.Parallel(bn):
                            for i in T.serial(BK):
                                acc[0, j] = acc[0, j] + (T.Cast("float32", wv[i, j])
                                                         * T.Cast("float32", xv[0, kc * BK + i]))
                with T.SimtVF():
                    for j in T.Parallel(bn):
                        ob[0, j] = T.Cast("bfloat16", acc[0, j])
                T.copy(ob, OUT[row:row + 1, n0:n0 + bn])

            # ---- graph padding rows [total, S): the vendor leaves them uninitialised, so the
            # op-level contract (and the incumbent) writes zeros.  Column ranges are disjoint
            # across blocks; only the e == 0 block does it, exactly like the incumbent.
            if e == 0:
                for r in T.serial(s):
                    if total + r < s:
                        with T.SimtVF():
                            for j in T.Parallel(bn):
                                ob[0, j] = T.Cast("bfloat16", T.float32(0))
                        T.copy(ob, OUT[total + r:total + r + 1, n0:n0 + bn])

    return main


_CACHE: Dict[Tuple[int, int, int, int, int, int, str], Any] = {}


def _kernel(s: int, bn: int, ns: int, ne: int, kk: int, n: int, cdt: str):
    key = (s, bn, ns, ne, kk, n, cdt)
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(build(s, bn, ns, ne, kk, n, cdt), out_idx=None,
                                compile_flags=COMPILE_FLAGS)
        _CACHE[key] = kern
    return kern


def supported(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> bool:
    if not _TL_AVAILABLE or not enabled():
        return False
    if x.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return False
    if counts.dtype not in (torch.int64, torch.int32):
        return False
    if not (x.is_contiguous() and w.is_contiguous() and counts.is_contiguous()):
        return False
    if w.shape[0] != E or w.shape[1] != K or w.shape[2] != N:
        return False
    if int(x.shape[1]) != K or int(counts.shape[0]) != E:
        return False
    return True


def launch(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Same arguments and return contract as ``moe_down.launch``."""
    s = int(x.shape[0])
    p = band_for(s)
    out = torch.empty((s, N), dtype=torch.bfloat16, device=x.device)
    cdt = "int64" if counts.dtype is torch.int64 else "int32"
    _kernel(p["S"], p["BN"], p["NS"], E, K, N, cdt)(w, x, counts, out)
    return out


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["E", "K", "N", "PER_E", "BAND_MAIN_S", "BAND_WIDE_S", "BK", "ENV", "available",
           "unavailable_reason", "enabled", "reset_for_tests", "band_for", "build",
           "supported", "launch", "metrics"]
