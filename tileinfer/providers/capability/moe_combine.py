"""Fused gather + top-k weighted reduction for the grouped MoE combine.

``y`` arrives in expert-sorted slot order; the caller has ``inverse[slot]`` to
map a token-major slot back to its row in ``y``.  The torch path materialises the
gathered bf16 slot tensor and then a promoted fp32 multiply, so a 2048-token
chunk writes and rereads a 66 MB bf16 gather plus a 132 MB fp32 product.  This
kernel folds the gather, the router weight and the ``top_k`` reduction into one
pass and writes only the fp32 token output.

Two tiles are compiled, and the choice is static arithmetic over the geometry
(no device query, no synchronisation - a per-call ``mem_get_info`` costs ~1 ms
and would dwarf the kernel it selects):

* **full row**, ``8 tokens x hidden`` for ``tokens >= 1024``.  A 2688-wide row is
  one contiguous 5376 B copy per slot instead of seven 768 B copies, which is
  what the narrow tile was paying for: at 2048 tokens the ``8 x 384`` tile issues
  86,016 x 768 B DMAs, the row tile 12,288 x 5376 B, and the kernel goes
  0.229 ms -> 0.155 ms (385 -> 570 GB/s).  The improvement grows with the token
  count (8192: 1.89x) and reverses below ~1024 tokens (512: 0.83x), where the
  grid is too small to fill the device.
* ``8 x 384`` for ``256 <= tokens < 1024``, unchanged: 384 divides the 2688
  hidden size and 8 keeps the grid small (1792 blocks at 2048 tokens).

If one full row would not fit the per-block shared budget (``_UB_BUDGET``), the
row tile halves its column block (``hidden // 2``, measured 1.31x at H=2688) and
otherwise falls back to ``8 x 384``.

Both tiles keep the original mathematics and accumulation order: ``k = 0..top_k-1``
ascending fp32 accumulation, one FMA per element, so the output is bit-identical
to the pre-change kernel (``torch.equal``, ``max_abs = 0.0``).  The row tile only
adds two scheduling aids: the 48 inverse indices are preloaded into shared memory
once per block instead of being re-read from HBM for every ``k``, and the ``k``
loop ping-pongs between two staging buffers.

The row tile is **on by default**; ``TILEINFER_DISABLE_MOE_COMBINE_ROW=1`` is the
emergency off switch (read once at import, follows the ``TILEINFER_DISABLE_*``
bridge convention) and is what the end-to-end A/B runs drive.
"""

import os
from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["available", "combine", "supported"]

_CACHE: Dict[Tuple[int, int, int], Any] = {}
_AVAILABLE: Optional[bool] = None

#: Below this the caller's torch form stays; it is 3 small ops and wins at decode sizes.
_LEGACY_TOKENS = 256
#: At or above this the full-row tile wins end to end (2048 tokens: 1.42x, 8192: 1.89x).
_ROW_TOKENS = 1024
#: Column block of the narrow tile; divides 2688 into 7 blocks.
_LEGACY_BN = 384
#: Per-block shared-memory budget assumed for the row tile.  The measured maximum on
#: Ascend 950PR is the shipped geometry itself: 8 x 2688 needs 172,416 B and runs.
_UB_BUDGET = 192 * 1024

#: Diagnostic A/B switch following the ``TILEINFER_DISABLE_*`` bridge convention: set it
#: to force the pre-change narrow tile without editing this file.  Read once at import,
#: so it never reaches the hot path.
_FORCE_LEGACY = os.environ.get("TILEINFER_DISABLE_MOE_COMBINE_ROW", "").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def available() -> bool:
    global _AVAILABLE
    if _AVAILABLE:
        return True
    try:
        import tilelang  # noqa: F401
        import tilelang.ascend  # noqa: F401

        if bool(torch.npu.is_available()):
            _AVAILABLE = True
            return True
    except Exception:
        pass
    return False


def _shared_bytes(bt: int, bn: int, top_k: int) -> int:
    """Static per-block shared footprint of the row tile, in bytes.

    ``acc`` is fp32 (4 B) and the two ping-pong ``yb`` buffers are bf16 (2 B each),
    so the staging cost is 8 B per element; ``idxs`` is one int64 slate per block.
    """
    return bt * bn * 8 + bt * top_k * 8


def _shape(tokens: int, top_k: int, hidden: int) -> Optional[Tuple[int, int, bool]]:
    """Pick ``(bt, bn, row)`` for this geometry, or ``None`` for the torch fallback.

    The gate, lower bound inclusive, on ``H = 2688`` (Nemotron-3.5-Lightning-30B-A3B,
    ``top_k = 6``); the timings are one kernel call, per call, measured on one card in
    one window, so only the ratios are portable:

    * ``tokens < 256`` -> ``None``: the caller's torch 3-op form stays.  That is the
      decode geometry (8 tokens), which never hits this kernel.
    * ``256 <= tokens < 1024`` -> ``8 x 384``, unchanged.  The row tile *loses* here
      because the grid gets too small to fill the device: 512 tokens is
      0.0496 -> 0.0598 ms (0.83x), 624 is a wash.
    * ``tokens >= 1024`` -> full row ``8 x H``: 1024 -> 8x2688, 2048 is
      0.2169 -> 0.1528 ms (1.42x), 8192 is 1.1095 -> 0.5866 ms (1.89x).  A 2688-wide
      row is one 5376 B copy per slot instead of seven 768 B copies.
    * shared-memory cap: the row tile needs ``8*bn*8 + 8*top_k*8`` bytes per block
      (fp32 accumulator + two bf16 staging buffers + one int64 index slate).  When
      ``bn == H`` does not fit ``_UB_BUDGET`` the column block halves to ``H // 2``:
      at ``H = 3840`` the full row needs 245,760 B > 192 KiB, ``8 x 1920`` needs
      122,880 B and runs at 1.31x; ``H = 4096`` takes ``8 x 2048``.  ``H = 8192``
      fits neither (262,144 B) and falls through to ``8 x 384`` when
      ``hidden % 384 == 0``, otherwise to torch.

    End to end (C4 ``conc8_8k`` / ``conc8_4k``, ``--max-num-batched-tokens 2048``,
    same card, interleaved arms): 8K throughput 41.26 -> 41.88 tok/s (+1.5%) with
    ``moe.fused_experts`` 1885 -> 1797 ms device time; 4K 65.12 -> 66.54 tok/s
    (+2.1%).  The 8K gain is capped near 1.4% because the 6.11 s window is only 31%
    MoE (87.9 ms saved).  Long context does not regress - single request,
    ``prefill_long``: 32K TTFT 2.267 -> 2.229 s, 128K 11.904 -> 11.499 s, with
    ``moe.combine`` -41% / -40% and ``moe.fused_experts`` -6.5% at both sizes.
    Throughput is host-sensitive on a shared box (other agents' jobs moved the
    same 8K arm between 37.9 and 42.8 tok/s), so the device-side deltas are the
    stable evidence; the A/B runs drive ``TILEINFER_DISABLE_MOE_COMBINE_ROW``.

    Pure integer arithmetic over the three arguments - deliberately **no** device API
    call and no synchronisation.  A per-call ``mem_get_info`` costs ~1.1 ms and would
    cost more than the kernel it is choosing between.
    """
    if tokens < _LEGACY_TOKENS or top_k <= 0 or tokens % 8:
        return None
    if tokens >= _ROW_TOKENS and not _FORCE_LEGACY:
        for bn in (hidden, hidden // 2):
            if bn > 0 and hidden % bn == 0 and _shared_bytes(8, bn, top_k) <= _UB_BUDGET:
                return 8, bn, True
    if hidden % _LEGACY_BN == 0:
        return 8, _LEGACY_BN, False
    return None


def _build_legacy(tokens: int, top_k: int, hidden: int):
    """The pre-change ``8 x 384`` tile: one index load per row per ``k``, single buffer."""
    import tilelang.ascend.language as T

    bt, bn = 8, _LEGACY_BN
    ncol = hidden // bn
    nblk = (tokens // bt) * ncol

    @T.prim_func
    def main(
        Y: T.Tensor((tokens * top_k, hidden), "bfloat16"),
        INV: T.Tensor((tokens * top_k,), "int64"),
        W: T.Tensor((tokens * top_k,), "float32"),
        OUT: T.Tensor((tokens, hidden), "float32"),
    ):
        with T.Kernel(nblk) as bid:
            tb = bid // ncol
            cb = bid % ncol
            t0 = tb * bt
            c0 = cb * bn
            acc = T.alloc_shared((bt, bn), "float32")
            yb = T.alloc_shared((bt, bn), "bfloat16")
            with T.SimtVF():
                for i, j in T.Parallel(bt, bn):
                    acc[i, j] = T.float32(0)
            for k in T.serial(top_k):
                for i in T.serial(bt):
                    idx = INV[(t0 + i) * top_k + k]
                    T.copy(Y[idx:idx + 1, c0:c0 + bn], yb[i:i + 1, 0:bn])
                with T.SimtVF():
                    for i, j in T.Parallel(bt, bn):
                        acc[i, j] = acc[i, j] + T.Cast("float32", yb[i, j]) * W[(t0 + i) * top_k + k]
            T.copy(acc, OUT[t0:t0 + bt, c0:c0 + bn])

    return main


def _build_row(tokens: int, top_k: int, hidden: int, bt: int, bn: int):
    """Full-row tile: ``bt`` x ``bn`` columns, one row per slot, no column split at ``bn == hidden``.

    Same math and the same ascending-``k`` fp32 accumulation as :func:`_build_legacy`;
    only the inverse-index preload and the ``k`` double buffer are new.
    """
    import tilelang.ascend.language as T

    slots = tokens * top_k
    ncol = hidden // bn
    nblk = (tokens // bt) * ncol
    nk = bt * top_k

    @T.prim_func
    def main(
        Y: T.Tensor((slots, hidden), "bfloat16"),
        INV: T.Tensor((slots,), "int64"),
        W: T.Tensor((slots,), "float32"),
        OUT: T.Tensor((tokens, hidden), "float32"),
    ):
        with T.Kernel(nblk) as bid:
            tb = bid // ncol
            cb = bid % ncol
            t0 = tb * bt
            c0 = cb * bn
            acc = T.alloc_shared((bt, bn), "float32")
            idxs = T.alloc_shared((nk,), "int64")
            yb0 = T.alloc_shared((bt, bn), "bfloat16")
            yb1 = T.alloc_shared((bt, bn), "bfloat16")
            with T.SimtVF():
                for i, j in T.Parallel(bt, bn):
                    acc[i, j] = T.float32(0)
            T.copy(INV[t0 * top_k:(t0 + bt) * top_k], idxs[0:nk])
            for k in T.serial(top_k):
                if k % 2 == 1:
                    for i in T.serial(bt):
                        idx = idxs[i * top_k + k]
                        T.copy(Y[idx:idx + 1, c0:c0 + bn], yb1[i:i + 1, 0:bn])
                    with T.SimtVF():
                        for i, j in T.Parallel(bt, bn):
                            acc[i, j] = acc[i, j] + T.Cast("float32", yb1[i, j]) * W[(t0 + i) * top_k + k]
                else:
                    for i in T.serial(bt):
                        idx = idxs[i * top_k + k]
                        T.copy(Y[idx:idx + 1, c0:c0 + bn], yb0[i:i + 1, 0:bn])
                    with T.SimtVF():
                        for i, j in T.Parallel(bt, bn):
                            acc[i, j] = acc[i, j] + T.Cast("float32", yb0[i, j]) * W[(t0 + i) * top_k + k]
            T.copy(acc, OUT[t0:t0 + bt, c0:c0 + bn])

    return main


def _build(tokens: int, top_k: int, hidden: int):
    bt, bn, row = _shape(tokens, top_k, hidden)
    if row:
        return _build_row(tokens, top_k, hidden, bt, bn)
    return _build_legacy(tokens, top_k, hidden)


def _kernel(tokens: int, top_k: int, hidden: int):
    key = (tokens, top_k, hidden)
    kern = _CACHE.get(key)
    if kern is None:
        import tilelang

        kern = tilelang.compile(
            _build(tokens, top_k, hidden),
            out_idx=None,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
        _CACHE[key] = kern
    return kern


def supported(tokens: int, top_k: int, hidden: int, y: torch.Tensor,
              inverse: torch.Tensor, weights: torch.Tensor) -> bool:
    slots = tokens * top_k
    return (
        _shape(tokens, top_k, hidden) is not None
        and y.shape == (slots, hidden)
        and y.dtype == torch.bfloat16
        and y.is_contiguous()
        and inverse.shape == (slots,)
        and inverse.dtype == torch.int64
        and inverse.is_contiguous()
        and weights.shape == (slots,)
        and weights.dtype == torch.float32
        and weights.is_contiguous()
        and available()
    )


def combine(y: torch.Tensor, inverse: torch.Tensor, weights: torch.Tensor,
            tokens: int, top_k: int, hidden: int) -> torch.Tensor:
    """Gather ``y`` by ``inverse`` and reduce ``top_k`` with router weights."""
    if not supported(tokens, top_k, hidden, y, inverse, weights):
        raise ValueError("moe_combine: unsupported geometry")
    out = torch.empty((tokens, hidden), dtype=torch.float32, device=y.device)
    _kernel(tokens, top_k, hidden)(y, inverse, weights, out)
    return out
