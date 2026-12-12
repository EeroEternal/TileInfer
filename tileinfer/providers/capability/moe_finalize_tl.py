"""``MoeFinalizeRoutingV2`` (token unpermute) as a **TileLang** kernel.

What this replaces
------------------
``tileinfer/providers/capability/moe_finalize.py``'s ``_decode_finalize`` (Triton), which replaces
the vendor ``npu_moe_token_unpermute`` (``aclnnMoeTokenUnpermute_MoeFinalizeRoutingV2``, called at
``vllm_ascend/ops/fused_moe/token_dispatcher.py:461``)::

    out[t] = sum_{k=0..K-1} permuted[idx[t*K+k]] * probs[t, k]

one program per ``(token, n-block)``, ``W = N / NB`` columns per program.

Bitwise by construction, and why
--------------------------------
``bf16 x bf16`` is exact in fp32 (8+8 significand bits <= 24), so the only degree of freedom in
the result is the **order of the fp32 additions**.  The incumbent's order is ascending
``k = 0..K-1`` with one final rounding to bf16, and the vendor reproduces that order (measured by
the incumbent over 299,008 values).  This kernel keeps it: ``for k in T.serial(KK)`` ascending, an
fp32 accumulator, one bf16 store.  Splitting on ``n`` cannot change any output element (each keeps
its own ascending ``k`` order), so the ``NB`` choice stays a pure occupancy decision.

Selection
---------
**No longer selectable by the capability switch.**  ``moe_finalize.launch`` now defaults to the
flat-grid carrier (``moe_finalize_tl_grid``, 0.9705x Triton at T=2) and reaches this module only
through ``TILEINFER_QWEN4_MOE_FINALIZE_TL_CARRIER=legacy`` (A/B arms).  Nothing here touches the
vendor delegation, the band, the probe or any counter.

Removal note (2026-12-11) -- this carrier wins **no** measured shape
--------------------------------------------------------------------
It is 2.5-4.2x Triton across ``T = 1..64`` (``docs/topics/platform_facts.md``): one
program per ``(token, n-block)`` walking ``K`` serial ``[DMA, wait, VF]`` round trips.  The
flat-grid rewrite removed that decomposition and is the default at T=2; this file is kept only as
the row-serial reference.  **Scheduled for deletion on 2026-12-18** unless a shape is measured
where it beats both Triton and the grid carrier.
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

#: Qwen4-35B-A3B geometry (copied from ``moe_finalize``; a test pins the values equal).
E = 256
K = 8
H = 2048

#: ``NB`` / ``W`` tiling rule, copied from ``moe_finalize.band_for`` (same reason).
TARGET_PROGRAMS = 32
MAX_NB = 4
MIN_W = 64

COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]
ENV = "TILEINFER_QWEN4_MOE_FINALIZE_TL"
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


def band_for(tokens: int, hidden: int) -> Dict[str, Any]:
    """Same pure-integer rule as ``moe_finalize.band_for``."""
    t, n = int(tokens), int(hidden)
    nb = 1
    while nb * 2 <= MAX_NB and nb * t < TARGET_PROGRAMS and n // (nb * 2) >= MIN_W:
        nb <<= 1
    return {"T": t, "N": n, "NB": nb, "W": n // nb, "P": t * nb}


def build(tokens: int, hidden: int, kk: int):
    p = band_for(tokens, hidden)
    nb, w, nprog = p["NB"], p["W"], p["P"]
    rows = tokens * kk

    @T.prim_func
    def main(X: T.Tensor((rows, hidden), "bfloat16"),
             IDX: T.Tensor((rows,), "int32"),
             PR: T.Tensor((tokens, kk), "bfloat16"),
             OUT: T.Tensor((tokens, hidden), "bfloat16")):
        with T.Kernel(nprog) as pid:
            t = pid // nb
            b = pid % nb
            n0 = b * w
            acc = T.alloc_shared((1, w), "float32")
            xv = T.alloc_shared((1, w), "bfloat16")
            ov = T.alloc_shared((1, w), "bfloat16")
            with T.SimtVF():
                for i in T.Parallel(w):
                    acc[0, i] = T.float32(0)
            for k in T.serial(kk):                      # ascending k: do not reverse
                src = IDX[t * kk + k]                   # row index of the (t, k) slot
                T.copy(X[src:src + 1, n0:n0 + w], xv)
                with T.SimtVF():
                    for i in T.Parallel(w):
                        acc[0, i] = acc[0, i] + (T.Cast("float32", xv[0, i])
                                                 * T.Cast("float32", PR[t, k]))
            with T.SimtVF():
                for i in T.Parallel(w):
                    ov[0, i] = T.Cast("bfloat16", acc[0, i])
            T.copy(ov, OUT[t:t + 1, n0:n0 + w])

    return main


_CACHE: Dict[Tuple[int, int, int, int, int], Any] = {}


def _kernel(tokens: int, hidden: int, kk: int):
    key = (tokens, hidden, kk)
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(build(tokens, hidden, kk), out_idx=None,
                                compile_flags=COMPILE_FLAGS)
        _CACHE[key] = kern
    return kern


def supported(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
              probs: torch.Tensor) -> bool:
    if not _TL_AVAILABLE or not enabled():
        return False
    t, k = int(probs.shape[0]), int(probs.shape[1])
    n = int(permuted_tokens.shape[1])
    if permuted_tokens.shape[0] != t * k:
        return False
    if sorted_indices.numel() != t * k:
        return False
    for tensor in (permuted_tokens, sorted_indices, probs):
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return False
    return True


def launch(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
           probs: torch.Tensor) -> torch.Tensor:
    """Same arguments and same return contract as ``moe_finalize.launch``."""
    p = band_for(int(probs.shape[0]), int(permuted_tokens.shape[1]))
    t, n, kk = int(probs.shape[0]), int(permuted_tokens.shape[1]), int(probs.shape[1])
    out = torch.empty((t, n), dtype=torch.bfloat16, device=permuted_tokens.device)
    _kernel(t, n, kk)(permuted_tokens, sorted_indices, probs, out)
    return out


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["E", "K", "H", "TARGET_PROGRAMS", "MAX_NB", "MIN_W", "ENV", "available",
           "unavailable_reason", "enabled", "reset_for_tests", "band_for", "build",
           "supported", "launch", "metrics"]
