"""``MoeFinalizeRoutingV2`` (token unpermute) as a **flat-grid TileLang** kernel.

Why this module exists (and what it is testing)
===============================================
The first TileLang port (``moe_finalize_tl.py``) is bitwise but 2.5-4.2x slower than the Triton
carrier across ``T = 1..64``.  Its decomposition is the suspect: one program per ``(token,
n-block)`` and, **inside that program**, ``K`` serial phases of *[DMA a row into UB, wait for the
DMA, run one vector op]*.  Every row therefore pays ``K`` MTE2->V round trips, and the UB row
buffer is single-buffered, so the DMA and the vector pipe never overlap.

Triton's kernel (``moe_finalize.py:_decode_finalize``) has the same ``(token, n-block)`` grid but
none of that: it lowers to one bulk GM->UB copy per gathered row (the ttadapter IR has eight
``memref.copy`` into eight UB buffers) and then **one** vector expression that consumes all eight,
so a block has a single producer/consumer phase boundary, not ``K`` of them.

This carrier is the TileLang translation of that structure, i.e. the experiment: *same grid,
same arithmetic, one phase boundary per block*.  The ``K`` row DMAs are issued back to back, the
scheduler coalesces them into **one** MTE2->V wait, and the whole reduction is a single
``T.SimtVF`` region over ``W`` elements (lowered CCE: 1 ``asc_copy_gm2ub`` loop, 2
``asc_sync_notify/wait`` -- one MTE2->V, one V->MTE3 -- and 0 ``asc_syncthreads``).  The
compile-time Python loop over ``k`` is expanded by the eager builder (iterate a Python tuple, not
``range``, which becomes a TIR loop), which is what keeps all eight UB reads and fp32 adds in one
vector region.  An earlier variant that read ``X[...]`` directly from GM inside the vector region
was measured 2.2-5.8x slower: on this hardware the vector unit's direct GM read is not a bulk
transfer, so the DMA path is required.

Bitwise, and why
----------------
``bf16 x bf16`` is exact in fp32, so only the order of the fp32 additions is observable.  The
accumulator is fp32 and the adds are ascending ``k = 0..K-1`` with one final bf16 rounding, the
same order ``moe_finalize._decode_finalize`` uses (and the vendor was measured to use).  Nothing
here reassociates: the eight terms are emitted as a left-associative chain in one expression.

Selection
---------
**Default ON** (policy flip 2026-12-11, ``docs/topics/step_ledger.md``).  This is the
carrier ``moe_finalize.launch`` uses at the token counts it was measured to win -- ``T == 2``
(0.9705x Triton, bitwise) -- and it is the *only* TileLang carrier the incumbent can reach.
``TILEINFER_QWEN4_MOE_FINALIZE_TL_GRID=0`` is the module kill switch and
``TILEINFER_QWEN4_MOE_FINALIZE_TL=0`` is the capability rollback; either one restores the Triton
kernel.  :func:`supported` still refuses every shape this kernel cannot honour.
"""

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

#: Qwen4-35B-A3B geometry (copied from ``moe_finalize``; a test pins the values equal).
E = 256
K = 8
H = 2048

#: The incumbent's rule (kept for the parity test and for callers that ask what the *Triton* band
#: is; this carrier does not use it to tile).
TARGET_PROGRAMS = 32
MAX_NB = 4
MIN_W = 64

#: This carrier's own occupancy rule, measured on the three-arm harness.  The best program count
#: is 16 at T<=2 and 32 above, with ``W >= 128``; splitting on ``n`` cannot change any output
#: element, so this is a pure occupancy decision.  (Measured at T=1: NB=16 1.109 us, NB=8 1.131,
#: NB=4 1.256; at T=8: NB=4 1.475, NB=8 2.078; at T=16: NB=2 1.628, NB=4 2.460, NB=1 2.284.)
GRID_TARGET_PROGRAMS = 32
GRID_TARGET_PROGRAMS_SMALL = 16   # T <= 2
GRID_SMALL_T_MAX = 2
GRID_MAX_NB = 16
GRID_MIN_W = 128

#: Tokens per block.  ``1`` keeps the grid exactly Triton's ``T * NB`` (one tile of the output per
#: block); the code also handles larger values, but they buy nothing here: the win is removing the
#: phase boundary, not batching rows.
BLOCK_ROWS = 1

#: Host g++ is 10.3; its libstdc++ lacks std::bit_cast, which tl_templates needs (same flag as the
#: other carriers).
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

#: **Default ON.**  The capability module owns *which shapes* (``T == 2``); this switch is the
#: carrier-level kill switch, and only an explicit false spelling turns it off.
ENV = "TILEINFER_QWEN4_MOE_FINALIZE_TL_GRID"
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


def band_for(tokens: int, hidden: int) -> Dict[str, Any]:
    """Same pure-integer rule as ``moe_finalize.band_for`` (pinned by a test).

    This is the *Triton* band, kept so the two carriers can be compared at the same grid; the
    kernel is tiled by :func:`tiles_for` instead.
    """
    t, n = int(tokens), int(hidden)
    nb = 1
    while nb * 2 <= MAX_NB and nb * t < TARGET_PROGRAMS and n // (nb * 2) >= MIN_W:
        nb <<= 1
    return {"T": t, "N": n, "NB": nb, "W": n // nb, "P": t * nb}


def tiles_for(tokens: int, hidden: int) -> Dict[str, Any]:
    """The flat-grid tiling: ``P = tokens * NB`` programs, best program count measured above."""
    t, n = int(tokens), int(hidden)
    target = GRID_TARGET_PROGRAMS_SMALL if t <= GRID_SMALL_T_MAX else GRID_TARGET_PROGRAMS
    nb = 1
    while nb * 2 <= GRID_MAX_NB and nb * t < target and n // (nb * 2) >= GRID_MIN_W:
        nb <<= 1
    return {"T": t, "N": n, "NB": nb, "W": n // nb, "P": t * nb}


# --------------------------------------------------------------------------- #
# the kernel
# --------------------------------------------------------------------------- #
def build(tokens: int, hidden: int, kk: int, block_rows: Optional[int] = None):
    """One flat-grid ``prim_func``: block -> ``(token slice, n-block)``, whole reduction inside.

    ``rows`` in the grid formula is ``tokens`` (output rows).  Each block owns
    ``BLOCK_ROWS`` contiguous output rows and ``W = N / NB`` columns: it issues the ``K`` row DMAs
    per owned row back to back, then one ``W``-wide vector region computes the ascending ``K``-term
    fp32 sum and one bf16 store.  No per-row TIR loop; one MTE2->V wait and one V->MTE3 wait.
    """
    p = tiles_for(tokens, hidden)
    nb, w = p["NB"], p["W"]
    br = int(block_rows or BLOCK_ROWS)
    if br < 1 or tokens % br != 0:
        raise ValueError(f"block_rows={br} does not divide tokens={tokens}")
    nprog = (tokens // br) * nb
    rows = tokens * kk

    @T.prim_func
    def main(X: T.Tensor((rows, hidden), "bfloat16"),
             IDX: T.Tensor((rows,), "int32"),
             PR: T.Tensor((tokens, kk), "bfloat16"),
             OUT: T.Tensor((tokens, hidden), "bfloat16")):
        with T.Kernel(nprog) as pid:
            tb = pid // nb
            b = pid % nb
            t0 = tb * br
            n0 = b * w
            # One UB row per gathered slot.  All ``br * K`` DMAs are issued back-to-back and the
            # scheduler coalesces them into ONE MTE2->V wait before the compute (the lowered CCE
            # has 1 gm2ub copy loop, 2 sync notify/wait in total, 0 asc_syncthreads).
            xb = [T.alloc_shared((1, w), "bfloat16") for _ in range(br * kk)]
            for r in tuple(range(br)):
                for k in tuple(range(kk)):
                    T.copy(X[IDX[t0 * kk + r * kk + k]:IDX[t0 * kk + r * kk + k] + 1,
                             n0:n0 + w], xb[r * kk + k])
            for r in tuple(range(br)):
                ov = T.alloc_shared((1, w), "bfloat16")
                with T.SimtVF():
                    for i in T.Parallel(w):
                        v = T.float32(0)
                        for k in tuple(range(kk)):      # ascending k: do not reverse
                            v = v + (T.Cast("float32", xb[r * kk + k][0, i])
                                     * T.Cast("float32", PR[t0 + r, k]))
                        ov[0, i] = T.Cast("bfloat16", v)
                T.copy(ov, OUT[t0 + r:t0 + r + 1, n0:n0 + w])

    return main


_CACHE: Dict[Tuple[int, int, int], Any] = {}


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
    """Whether this carrier can serve the call.  ``False`` keeps the incumbent, never fails."""
    if not _TL_AVAILABLE or not enabled():
        return False
    if permuted_tokens.ndim != 2 or probs.ndim != 2 or sorted_indices.ndim != 1:
        return False
    t, k = int(probs.shape[0]), int(probs.shape[1])
    n = int(permuted_tokens.shape[1])
    if t <= 0 or t > 64 or k <= 0 or k > 16:       # the kernel's own ceiling (MAX_T / MAX_K)
        return False
    if int(permuted_tokens.shape[0]) != t * k or sorted_indices.numel() != t * k:
        return False
    if n < MIN_W or n % MIN_W != 0 or (n & (n - 1)) != 0:
        return False
    if t % BLOCK_ROWS != 0:
        return False
    if permuted_tokens.dtype is not torch.bfloat16 or probs.dtype is not torch.bfloat16:
        return False
    if sorted_indices.dtype is not torch.int32:
        return False
    # Device is not re-checked: the operator's call site only ever passes same-device NPU tensors,
    # and the incumbent carriers leave that to ``plan``.  The CPU tests rely on this to exercise
    # the accept path.
    for tensor in (permuted_tokens, sorted_indices, probs):
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return False
    return True


def launch(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
           probs: torch.Tensor) -> torch.Tensor:
    """Same arguments and same return contract as ``moe_finalize.launch``."""
    t, kk = int(probs.shape[0]), int(probs.shape[1])
    n = int(permuted_tokens.shape[1])
    out = torch.empty((t, n), dtype=torch.bfloat16, device=permuted_tokens.device)
    _kernel(t, n, kk)(permuted_tokens, sorted_indices, probs, out)
    return out


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["E", "K", "H", "TARGET_PROGRAMS", "MAX_NB", "MIN_W", "GRID_TARGET_PROGRAMS",
           "GRID_TARGET_PROGRAMS_SMALL", "GRID_SMALL_T_MAX", "GRID_MAX_NB", "GRID_MIN_W",
           "BLOCK_ROWS", "ENV", "available", "unavailable_reason", "enabled", "reset_for_tests",
           "band_for", "tiles_for", "build", "supported", "launch", "metrics"]
