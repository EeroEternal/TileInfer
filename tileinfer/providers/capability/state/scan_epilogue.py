"""Fused epilogue for the batched chunk scan: ``out = (y_diag + y_off) + D*x``.

Why this exists
---------------
``_chunks_output`` used to finish a batched scan with four separate passes:

1. ``y_diag.add_(y_off)``                     -- 16.8 MB read + 16.8 MB write
2. ``y = y + xf * df``                        -- 16.8 MB + 8.4 MB read, 16.8 MB write
3. ``y.to(x.dtype)`` + ``permute``            -- 16.8 MB read, 8.4 MB write
4. ``dest.copy_(y)``                          -- 8.4 MB read + 8.4 MB write

That is ~105 MB of traffic per call for a result whose inputs are ~42 MB and whose output
is 8.4 MB.  This kernel reads the three inputs once and writes the final bf16 result
straight into the caller's ``[nc, T, H, P]`` slab -- the same destination the A4 change
already hands to the scan -- so the transposed store and the narrowing happen inside the
single pass that produces them.

Numerical contract
------------------
The arithmetic order is exactly the torch order, so the result is bit-identical whenever
the platform does not contract ``a*b + c`` into an FMA (fast-math is disabled for this
kernel on purpose):

* ``t = y_diag + y_off``            (fp32 add, same as ``add_``)
* ``t = t + fp32(x) * fp32(D[h])``  (fp32 multiply, then fp32 add -- not FMA-contracted)
* ``out = bf16(t)``                 (round-to-nearest-even, same as ``.to(bfloat16)``)

``x`` is read in the caller's ``[nc, T, H, P]`` layout (same as the destination), so the
input and output share one access pattern instead of forcing a transpose first.

``D`` is indexed by head only and broadcast over the P axis, matching
``y + xf * df[None, None, :, :]`` with ``df = D[:, None]``.
"""

import os

from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["available", "enabled", "epilogue_into", "supported", "try_epilogue",
           "warmup", "STATS"]

STATS: Dict[str, Any] = {
    "fused": 0,
    "fallback_supported": 0,
    "fallback_exc": 0,
    "last_exc": "",
}

_CACHE: Dict[Tuple[int, int, int, int, int], Any] = {}
_AVAILABLE: Optional[bool] = None


def available() -> bool:
    """True when TileLang can compile for this device (cached)."""
    global _AVAILABLE
    if _AVAILABLE is None:
        try:
            import tilelang  # noqa: F401
            import torch_npu  # noqa: F401

            _AVAILABLE = bool(torch.npu.is_available())
        except Exception:  # noqa: BLE001 - absence of the stack is a supported state
            _AVAILABLE = False
    return _AVAILABLE


def enabled() -> bool:
    """``TILEINFER_SCAN_EPI_FUSED``, on by default.

    A/B (3 interleaved rounds, conc8 8K, card 2) is the gate for keeping this on; the
    switch exists so a regression can be attributed without a rebuild.
    """
    raw = os.environ.get("TILEINFER_SCAN_EPI_FUSED", "1")
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def supported(y_diag: torch.Tensor, y_off: torch.Tensor, x: torch.Tensor,
              D: Optional[torch.Tensor], dest: torch.Tensor) -> bool:
    """Shape/dtype gate.  ``dest`` is the ``[nc, T, H, P]`` view of the caller's out."""
    if not (y_diag.is_contiguous() and y_off.is_contiguous() and x.is_contiguous()
            and dest.is_contiguous()):
        return False
    if y_diag.dtype != torch.float32 or y_off.dtype != torch.float32:
        return False
    if y_diag.shape != y_off.shape:
        return False
    nc, h, t, p = y_diag.shape
    # ``x`` and ``dest`` share the caller's [nc, T, H, P] layout, so both are read and
    # written with the same access pattern; y_diag/y_off are [nc, H, T, P].
    if dest.shape != (nc, t, h, p) or dest.dtype != torch.bfloat16:
        return False
    if x.shape != dest.shape or x.dtype != torch.bfloat16:
        return False
    if x.dtype != torch.bfloat16:
        return False
    if y_diag.dim() != 4 or y_diag.shape[2] <= 0 or y_diag.shape[2] % 32:
        return False
    if D is not None and (D.dtype != torch.float32 or D.numel() != y_diag.shape[1]):
        return False
    return True


def _build(nc: int, h: int, t: int, p: int, has_d: bool):
    import tilelang.ascend.language as T

    bm = 32 if t % 32 == 0 else t  # band height: matches the diag kernel's tile
    nb = t // bm

    @T.prim_func
    def main(YD: T.Tensor((nc, h, t, p), "float32"),
             YO: T.Tensor((nc, h, t, p), "float32"),
             X: T.Tensor((nc, t, h, p), "bfloat16"),
             DV: T.Tensor((h,), "float32"),
             OUT: T.Tensor((nc, t, h, p), "bfloat16")):
        with T.Kernel(h * nc) as bx:
            bh = bx % h
            bc = bx // h

            yb = T.alloc_shared((bm, p), "float32")
            ob = T.alloc_shared((bm, p), "float32")
            xb = T.alloc_shared((bm, p), "bfloat16")
            pb = T.alloc_shared((bm, p), "float32")
            ov = T.alloc_shared((bm, p), "bfloat16")
            dv = T.alloc_shared((1,), "float32")

            T.copy(DV[bh:bh + 1], dv)
            dval = dv[0]

            # Every load and the store go through T.copy: on this target that lowers to
            # DMA (multi-element bursts), while scalar global indexing inside the element
            # loop leaves the vector unit throttled by 128-byte strided transactions --
            # that version measured 73.8 us against the 68.7 us torch chain it replaces.
            for it in range(nb):
                i0 = it * bm
                T.copy(YD[bc, bh, i0:i0 + bm, 0:p], yb)
                T.copy(YO[bc, bh, i0:i0 + bm, 0:p], ob)
                T.copy(X[bc, i0:i0 + bm, bh, 0:p], xb)
                if has_d:
                    # The product is materialised in its own pass on purpose.  Written as
                    # ``v + x*d`` the compiler contracts it into an FMA, which rounds once
                    # instead of twice and made 0.001% of elements miss the 4.883e-4 gate
                    # (max 1 bf16 ulp).  Storing the product forces the fp32 rounding the
                    # torch chain performs, and the result is then bit-identical.
                    with T.SimtVF():
                        for r, c in T.Parallel(bm, p):
                            pb[r, c] = T.Cast("float32", xb[r, c]) * dval
                    with T.SimtVF():
                        for r, c in T.Parallel(bm, p):
                            ov[r, c] = T.Cast("bfloat16", yb[r, c] + ob[r, c] + pb[r, c])
                else:
                    with T.SimtVF():
                        for r, c in T.Parallel(bm, p):
                            ov[r, c] = T.Cast("bfloat16", yb[r, c] + ob[r, c])
                T.copy(ov, OUT[bc, i0:i0 + bm, bh, 0:p])

    return main


def _kernel(nc: int, h: int, t: int, p: int, has_d: bool):
    key = (nc, h, t, p, 1 if has_d else 0)
    kern = _CACHE.get(key)
    if kern is None:
        import tilelang

        kern = tilelang.compile(
            _build(nc, h, t, p, has_d),
            out_idx=None,
            # Fast math would be free to contract ``x*d + t`` into an FMA, which changes
            # the rounding and breaks the bit-identity the caller relies on.
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: False},
        )
        _CACHE[key] = kern
    return kern


def epilogue_into(y_diag: torch.Tensor, y_off: torch.Tensor, x: torch.Tensor,
                  D: Optional[torch.Tensor], dest: torch.Tensor) -> None:
    """``dest = (y_diag + y_off) + D*x`` in one pass, bf16, straight into ``dest``."""
    if not supported(y_diag, y_off, x, D, dest):
        raise ValueError(
            "scan_epilogue: unsupported geometry/dtype "
            f"yd={tuple(y_diag.shape)}/{y_diag.dtype} yo={tuple(y_off.shape)} "
            f"x={tuple(x.shape)}/{x.dtype} dest={tuple(dest.shape)}/{dest.dtype} "
            f"D={None if D is None else tuple(D.shape)}"
        )
    nc, h, t, p = y_diag.shape
    has_d = D is not None
    dv = D if has_d else torch.zeros(h, dtype=torch.float32, device=y_diag.device)
    if dv.dim() != 1:
        dv = dv.reshape(-1)
    if not dv.is_contiguous():
        dv = dv.contiguous()
    _kernel(nc, h, t, p, has_d)(y_diag, y_off, x, dv, dest)


def try_epilogue(y_diag: torch.Tensor, y_off: torch.Tensor, x: torch.Tensor,
                 D: Optional[torch.Tensor], dest: torch.Tensor) -> bool:
    """Serving entry point: run the kernel, or report that it was not run."""
    try:
        if not supported(y_diag, y_off, x, D, dest):
            STATS["fallback_supported"] += 1
            return False
        epilogue_into(y_diag, y_off, x, D, dest)
        STATS["fused"] += 1
        return True
    except Exception as exc:  # noqa: BLE001 - the caller falls back to the torch chain
        STATS["fallback_exc"] += 1
        STATS["last_exc"] = f"{type(exc).__name__}: {exc}"
        return False


def warmup(nc: int = 4, h: int = 64, t: int = 256, p: int = 64) -> int:
    """Compile the serving geometry ahead of the first real call."""
    try:
        if not available():
            return 0
        _kernel(nc, h, t, p, True)
        _kernel(nc, h, t, p, False)
        return 2
    except Exception:  # noqa: BLE001 - warmup must never break boot
        return 0
