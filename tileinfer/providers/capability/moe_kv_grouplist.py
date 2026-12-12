"""``[G, 2]`` sparse group list for `aclnnGroupedMatmulV5` -- the builder and its cost account.

What the probe established (``.work/qwen4/gscan/PROBE_RESULT.md``, 2026-12-12): the vendor accepts
``groupListType=2`` only with ``dim0 == weight.shape[0]`` (gid,size) pairs -- a *compact* ``[A,2]``
is rejected by ``CheckGroupListCommonTensor`` -- and with the full-length form the result is
**bitwise equal** to ``counts`` (``max|d| = 0``) while the per-slot group setup gets cheaper:
down ``-3.73 us/call``, gate_up ``-8.65 us/call`` (0.495 ms/step for 2x40 layers).

So the shape this module produces is ``[E,2]`` int64 with

* column 0 = ``arange(E)`` -- ``groupedIdx``, ascending, i.e. **row *i* is weight group *i***;
* column 1 = ``counts`` -- ``groupedSize``; empty groups stay ``0``, they are *not* dropped.

Cost (this is the whole reason the module exists, not the operator call):

* the tensor is a **persistent buffer**; only ``buf[:, 1].copy_(counts)`` runs per layer --
  **one kernel launch**, no allocation, no shape change, no host value read;
* column 0 is written once, when the buffer is created (``arange``), and never touched again;
* the buffer is shared by both projections of a layer through :func:`cached`, so a layer pays
  **one** copy, not two (the two ``apply_gmm*`` calls see the same ``group_list`` tensor object;
  ``tests/test_qwen4_gmm_kv.py`` asserts the sharing and the launch count).

Why it is ACL-graph capturable: nothing here reads a tensor value into the host -- no ``.item()``,
no ``.cpu()``, no ``.tolist()``, no ``int(tensor)``.  The only decisions are taken from static
metadata (``shape``, ``dtype``, ``data_ptr``), which is exactly what capture re-encodes.  The
module source is AST-checked for those five patterns in ``tests/test_qwen4_gmm_kv.py`` so the
claim cannot rot.  The persistent buffer is created *before* capture (the first eager call, or
an explicit :func:`prewarm`); if a buffer would have to be allocated **inside** capture the
module refuses and reports ``alloc_in_capture`` instead of allocating.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

_log = logging.getLogger("tileinfer.providers.moe_kv_grouplist")

#: Fallback expert count (Qwen4-35B-A3B, TP=2).  The real one is ``weight.shape[0]`` and every
#: caller passes it in; this is only used by :func:`prewarm` before a weight exists.
E_DEFAULT = 256

ENV = "TILEINFER_QWEN4_GMM_KV_GROUPLIST"
ENV_DISABLE = "TILEINFER_DISABLE_QWEN4_GMM_KV_GROUPLIST"
_TRUE = {"1", "true", "yes", "on"}

_ENABLED = False

#: ``(device_type, device_index, E)`` -> ``[E, 2]`` int64 buffer whose column 0 is ``arange(E)``.
_BUF: Dict[Tuple[str, int, int], torch.Tensor] = {}
#: ``id(counts)`` -> ``(counts, kv)``.  Holding the *counts* reference is what makes the key sound:
#: a live tensor cannot be handed the same address again, so a new layer's counts cannot collide.
_CACHE: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}

COUNTERS: Dict[str, Any] = {
    "builds": 0,
    "reuses": 0,
    "passthrough": 0,
    "refusals": {},
}


def configure(on: bool) -> None:
    global _ENABLED
    _ENABLED = bool(on)


def enabled() -> bool:
    return _ENABLED


def _refuse(why: str) -> None:
    ref = COUNTERS["refusals"]
    ref[why] = int(ref.get(why, 0)) + 1


def _capturing() -> bool:
    """True inside an ACL-graph capture; allocating or allocating-shaped work must not happen."""
    try:
        fn = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if fn is None:
            import torch_npu  # noqa: PLC0415

            fn = getattr(torch_npu, "is_current_stream_capturing", None)
        return bool(fn()) if fn is not None else False
    except Exception:  # noqa: BLE001
        return False


def _buffer(device: torch.device, rows: int) -> Optional[torch.Tensor]:
    """Persistent ``[rows, 2]`` int64 buffer with ``[:, 0] == arange(rows)``."""
    key = (device.type, device.index if device.index is not None else -1, int(rows))
    buf = _BUF.get(key)
    if buf is not None:
        return buf
    if _capturing():
        _refuse("alloc_in_capture")
        return None
    try:
        buf = torch.empty((int(rows), 2), dtype=torch.int64, device=device)
        buf[:, 0].copy_(torch.arange(int(rows), dtype=torch.int64, device=device))
        buf[:, 1].zero_()
    except Exception as exc:  # noqa: BLE001 - the caller degrades to the vendor form
        _refuse(f"alloc:{type(exc).__name__}")
        return None
    _BUF[key] = buf
    return buf


def build(counts: torch.Tensor, rows: int) -> Optional[torch.Tensor]:
    """Write ``counts`` into the sparse form's size column.  **One launch**, in place.

    Returns ``None`` when the buffer cannot be provided safely (capture-time allocation,
    device error); the caller must then fall back to the vendor ``group_list_type=1`` call.
    """
    if counts is None or int(counts.numel()) != int(rows):
        _refuse("bad_counts")
        return None
    buf = _buffer(counts.device, rows)
    if buf is None:
        return None
    try:
        # ``copy_`` casts on device when ``counts`` is int32, so this stays one kernel even for
        # the int32 producers; no ``.to()`` (that would be a second launch).
        buf[:, 1].copy_(counts.reshape(-1))
    except Exception as exc:  # noqa: BLE001
        _refuse(f"copy:{type(exc).__name__}")
        return None
    COUNTERS["builds"] = int(COUNTERS["builds"]) + 1
    return buf


def cached(counts: torch.Tensor, rows: int) -> Optional[torch.Tensor]:
    """``build`` once per ``counts`` tensor object, reuse for the second projection of the layer."""
    if counts is None:
        return None
    key = id(counts)
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is counts and int(hit[1].shape[0]) == int(rows):
        COUNTERS["reuses"] = int(COUNTERS["reuses"]) + 1
        return hit[1]
    kv = build(counts, rows)
    if kv is not None:
        _CACHE.clear()  # bound the memory: only the layer being executed stays alive
        _CACHE[key] = (counts, kv)
    return kv


def prewarm(device: Optional[torch.device] = None, rows: int = E_DEFAULT) -> bool:
    """Create the buffer outside capture.  Called by ``install()`` when a device is already up."""
    try:
        dev = device if device is not None else torch.device("npu:0")
        return _buffer(dev, int(rows)) is not None
    except Exception:  # noqa: BLE001
        return False


def metrics() -> Dict[str, Any]:
    return {
        "enabled": _ENABLED,
        "buffers": len(_BUF),
        "cached": len(_CACHE),
        **{k: v for k, v in COUNTERS.items() if k != "refusals"},
        "refusals": dict(COUNTERS["refusals"]),
    }


def reset_for_tests() -> None:
    """Drop the buffers and zero the counters.  Never called on a path the engine takes."""
    _BUF.clear()
    _CACHE.clear()
    COUNTERS.update({"builds": 0, "reuses": 0, "passthrough": 0, "refusals": {}})


__all__ = ["ENV", "ENV_DISABLE", "E_DEFAULT", "COUNTERS", "build", "cached", "configure",
           "enabled", "metrics", "prewarm", "reset_for_tests"]
