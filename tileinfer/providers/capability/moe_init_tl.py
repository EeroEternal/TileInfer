"""``MoeInitRoutingV3`` (token dispatch) as a **TileLang** kernel.

What this replaces
------------------
``tileinfer/providers/capability/moe_init.py``'s ``_decode_init`` (Triton), which replaces the
vendor ``DeviceOperator.npu_moe_init_routing`` (``aclnnMoeInitRoutingV3``, called at
``vllm_ascend/ops/fused_moe/token_dispatcher.py:433``).  It produces four tensors:

* ``sorted_hidden_states`` bf16 ``(T*K, H)`` -- the token rows permuted into expert-contiguous order,
* ``expanded_row_idx``      int32 ``(T*K,)``  -- **slot -> dest**: the stable rank of the slot in an
  ascending sort of the flattened ``topk_ids``,
* ``expert_tokens_count``   int64 ``(E,)``    -- per-expert slot count,
* ``dynamic_scale``         fp32 ``(T*K,)``   -- the fused-quantizer placeholder (undefined in the
  vendor; this kernel writes zeros, exactly as the incumbent does).

One program per slot: rank (one vector compare-sum over all slots), one 4 KiB row copy, plus the
first ``E/NBC`` programs each histogramming an ``NBC``-expert chunk, and program 0 zeroing the
placeholder.  The two small branches are independent, so no program is the serial tail.

The tie-break is load bearing: within one expert the slots stay in **ascending slot order**
(``< mine`` or ``== mine and j < pid``).  Reversing it produces a valid permutation whose finalize
output is still right, and only a comparison of ``ERI`` itself catches it -- which is why the
incumbent's install probe compares ``ERI``.

Selection
---------
``TILEINFER_QWEN4_MOE_INIT_TL=1`` (default **unset/OFF**); ``moe_init.launch`` consults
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

#: Qwen4-35B-A3B geometry / lane width (copied from ``moe_init``; a test pins them equal).
E = 256
K = 8
H = 2048
NBC = 64

COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]
ENV = "TILEINFER_QWEN4_MOE_INIT_TL"
_TRUE = {"1", "true", "yes", "on"}
_ENABLED: Optional[bool] = None
#: int32 max: the padding lanes' sentinel, so "equal to a real expert id" is always false there.
_INT_MAX = 2147483647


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


def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


def band_for(slots: int) -> Dict[str, Any]:
    return {"S": int(slots), "SP": _next_pow2(int(slots)), "P": int(slots)}


def build(tokens: int, kk: int, n: int, ne: int):
    slots = tokens * kk
    sp = _next_pow2(slots)
    nh = ne // NBC

    @T.prim_func
    def main(X: T.Tensor((tokens, n), "bfloat16"),
             IDS: T.Tensor((tokens, kk), "int32"),
             OUT: T.Tensor((slots, n), "bfloat16"),
             ERI: T.Tensor((slots,), "int32"),
             CNT: T.Tensor((ne,), "int64"),
             DS: T.Tensor((slots,), "float32")):
        with T.Kernel(slots) as pid:
            eb = T.alloc_shared((sp,), "int32")
            rnk = T.alloc_var("int32", init=0)
            row = T.alloc_shared((1, n), "bfloat16")
            hm = T.alloc_shared((NBC, sp), "int32")
            hout = T.alloc_shared((NBC,), "int32")
            c64 = T.alloc_shared((NBC,), "int64")
            zds = T.alloc_shared((slots,), "float32")

            mine = IDS[pid // kk, pid % kk]
            # Rank of this slot: smaller expert first, then ascending slot index.  Scalar on
            # purpose -- the destination row goes into a DMA address, and a value produced by the
            # vector pipe and read back from UB by the scalar unit has no ordering guarantee in
            # the emitted code (measured: the row landed in the wrong place, and the full kernel
            # faulted the vector core).  A register has none of those semantics.
            for j in T.serial(slots):
                rnk = rnk + T.if_then_else(
                    IDS[j // kk, j % kk] < mine, 1,
                    T.if_then_else(IDS[j // kk, j % kk] == mine,
                                   T.if_then_else(j < pid, 1, 0), 0))
            ERI[pid] = rnk
            T.copy(X[pid // kk:pid // kk + 1, 0:n], row)
            T.copy(row, OUT[rnk:rnk + 1, 0:n])
            with T.SimtVF():
                for j in T.Parallel(sp):
                    eb[j] = T.int32(_INT_MAX)
            T.copy(IDS[0:tokens, 0:kk], eb[0:slots])
            if pid < nh:                        # one NBC-expert chunk per program
                with T.SimtVF():
                    for r, j in T.Parallel(NBC, sp):
                        hm[r, j] = T.if_then_else(eb[j] == pid * NBC + r,
                                                  T.int32(1), T.int32(0))
                with T.SimtVF():
                    T.reduce_sum(hm, hout, dim=1, clear=True)
                with T.SimtVF():
                    for r in T.Parallel(NBC):
                        c64[r] = T.Cast("int64", hout[r])
                T.copy(c64, CNT[pid * NBC:(pid + 1) * NBC])
            if pid == 0:                        # the vendor leaves this buffer undefined
                with T.SimtVF():
                    for j in T.Parallel(slots):
                        zds[j] = T.float32(0)
                T.copy(zds, DS[0:slots])

    return main


_CACHE: Dict[Tuple[int, int, int, int], Any] = {}


def _kernel(tokens: int, kk: int, n: int, ne: int):
    key = (tokens, kk, n, ne)
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(build(tokens, kk, n, ne), out_idx=None,
                                compile_flags=COMPILE_FLAGS)
        _CACHE[key] = kern
    return kern


def supported(x: torch.Tensor, topk_ids: torch.Tensor, expert_num: int) -> bool:
    if not _TL_AVAILABLE or not enabled():
        return False
    if x.dtype is not torch.bfloat16 or topk_ids.dtype is not torch.int32:
        return False
    if not (x.is_contiguous() and topk_ids.is_contiguous()):
        return False
    if x.storage_offset() != 0 or topk_ids.storage_offset() != 0:
        return False
    return int(expert_num) % NBC == 0


def launch(x: torch.Tensor, topk_ids: torch.Tensor, expert_num: int) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same arguments and same four-tensor return contract as ``moe_init.launch``."""
    t, n = int(x.shape[0]), int(x.shape[1])
    kk = int(topk_ids.shape[1])
    slots, ne = t * kk, int(expert_num)
    out = torch.empty((slots, n), dtype=torch.bfloat16, device=x.device)
    eri = torch.empty((slots,), dtype=torch.int32, device=x.device)
    cnt = torch.empty((ne,), dtype=torch.int64, device=x.device)
    ds = torch.empty((slots,), dtype=torch.float32, device=x.device)
    _kernel(t, kk, n, ne)(x, topk_ids, out, eri, cnt, ds)
    return out, eri, cnt, ds


def metrics() -> Dict[str, Any]:
    return {"enabled": enabled(), "compiled": len(_CACHE), "tilelang": _TL_AVAILABLE}


__all__ = ["E", "K", "H", "NBC", "ENV", "available", "unavailable_reason", "enabled",
           "reset_for_tests", "band_for", "build", "supported", "launch", "metrics"]
