"""Generic MoE routing statistics, opt-in and engine-free.

This observes ``topk_ids`` at the MoE provider boundary: it knows nothing about the
model, only the standard ``[tokens, top_k]`` router output.  It answers the questions
that phase timing cannot:

* how many tokens each expert receives;
* how many experts are active, and the per-call max;
* group-size imbalance and padding-free routing skew;
* whether a batch touches a few experts or effectively all of them.

It deliberately does **not** claim to measure HBM bytes.  Weight traffic is a kernel
counter (``msprof`` / ``torch_npu.profiler``), not a routing statistic.

Enable with ``TILEINFER_MOE_STATS=1``; output defaults to
``/tmp/tileinfer-moe-stats.json`` and can be changed with
``TILEINFER_MOE_STATS_PATH``.  ``SIGUSR1`` dumps and resets the window; ``atexit``
also writes the file for ordinary Python processes.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import threading
from typing import Any, Dict, List, Optional, Tuple

__all__ = ["enabled", "configure", "observe", "snapshot", "dump", "reset"]

_MODE = os.environ.get("TILEINFER_MOE_STATS", "").strip().lower()
_ENABLED = _MODE in {"1", "true", "yes", "on"}
_PATH: Optional[str] = os.environ.get("TILEINFER_MOE_STATS_PATH") or "/tmp/tileinfer-moe-stats.json"
_LOCK = threading.Lock()
_ACC: Dict[Tuple[str, int], Dict[str, Any]] = {}
_HOOKED = False


def enabled() -> bool:
    """Whether routing statistics collection is enabled."""
    return _ENABLED


def _ensure_hooks() -> None:
    global _HOOKED
    if _HOOKED or not _ENABLED:
        return
    _HOOKED = True
    atexit.register(dump, True)
    try:
        signal.signal(signal.SIGUSR1, lambda *_: dump(True))
    except (ValueError, OSError):
        # Non-main thread or an environment without signals: atexit is still useful.
        pass


def configure(path: Optional[str] = None, enabled: Optional[bool] = None) -> None:
    """Set the output path / enable flag; mainly for tests and explicit harnesses."""
    global _PATH, _ENABLED
    if path is not None:
        _PATH = str(path)
    if enabled is not None:
        _ENABLED = bool(enabled)
    if _ENABLED:
        _ensure_hooks()


def observe(topk_ids: Any, num_experts: int) -> None:
    """Accumulate one router output without a host sync.

    ``topk_ids`` is ``[tokens, top_k]``.  The per-call counts stay on the device and are
    only materialised at :func:`dump`/``snapshot`` time.  This keeps the opt-in path from
    changing the serving schedule.
    """
    if not _ENABLED or num_experts <= 0:
        return
    _ensure_hooks()
    try:
        import torch  # noqa: PLC0415 - only needed when enabled
    except Exception:  # noqa: BLE001 - observation must never break serving
        return
    if not torch.is_tensor(topk_ids) or topk_ids.numel() == 0:
        return
    if topk_ids.dim() != 2:
        return
    ids = topk_ids.detach().reshape(-1)
    if ids.dtype != torch.int64:
        ids = ids.to(torch.int64)
    # Expert-parallel ``topk_ids`` may use -1 for "not on this rank"; those slots are not
    # routed and must not reach bincount (which rejects negative indices).
    if ids.numel() and bool((ids < 0).any()):
        ids = ids[ids >= 0]
    if ids.numel() == 0:
        return
    key = (str(topk_ids.device), int(num_experts))
    try:
        if ids.numel() and int(ids.max()) >= int(num_experts):
            # A malformed / mismatched global id would make bincount longer than the
            # accumulator; observation must not turn into a serving error.
            return
        with _LOCK:
            acc = _ACC.get(key)
            if acc is None:
                acc = {
                    "counts": torch.zeros(int(num_experts), dtype=torch.int64, device=topk_ids.device),
                    "calls": 0,
                    "tokens": 0,
                    "top_k": int(topk_ids.shape[1]),
                    "active_sum": torch.zeros((), dtype=torch.int64, device=topk_ids.device),
                    "active_max": torch.zeros((), dtype=torch.int64, device=topk_ids.device),
                    "group_max": torch.zeros((), dtype=torch.int64, device=topk_ids.device),
                }
                _ACC[key] = acc
            counts = torch.bincount(ids, minlength=int(num_experts))
            acc["counts"].add_(counts)
            acc["calls"] += 1
            acc["tokens"] += int(topk_ids.shape[0])
            active = (counts > 0).sum()
            acc["active_sum"].add_(active)
            acc["active_max"].copy_(torch.maximum(acc["active_max"], active))
            acc["group_max"].copy_(torch.maximum(acc["group_max"], counts.max()))
    except Exception:  # noqa: BLE001 - diagnostics must never break serving
        return


def _summary(acc: Dict[str, Any], device: str, num_experts: int) -> Dict[str, Any]:
    counts: List[int] = acc["counts"].detach().to("cpu").tolist()
    total = int(sum(counts))
    active = sum(1 for c in counts if c)
    top_k = int(acc["top_k"])
    top = sorted(counts, reverse=True)[: max(1, top_k)]
    mean = total / num_experts if num_experts else 0.0
    var = sum((c - mean) ** 2 for c in counts) / num_experts if num_experts else 0.0
    ordered = sorted(counts)
    p50 = ordered[len(ordered) // 2] if ordered else 0
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))] if ordered else 0
    return {
        "device": device,
        "num_experts": num_experts,
        "calls": int(acc["calls"]),
        "tokens": int(acc["tokens"]),
        "slots": total,
        "top_k": top_k,
        "active_experts": active,
        "active_experts_mean_per_call": float(acc["active_sum"].item()) / max(1, int(acc["calls"])),
        "active_experts_max_per_call": int(acc["active_max"].item()),
        "max_group": max(counts) if counts else 0,
        "max_group_max_per_call": int(acc["group_max"].item()),
        "mean_group": round(mean, 3),
        "p50_group": p50,
        "p95_group": p95,
        "top_k_share": round(sum(top) / total, 4) if total else 0.0,
        "cv": round((var ** 0.5) / mean, 4) if mean else 0.0,
        "tokens_per_expert": counts,
    }


def snapshot() -> Dict[str, Any]:
    """Return a JSON-serialisable summary and clear the window."""
    global _ACC
    if not _ENABLED:
        return {}
    with _LOCK:
        acc = _ACC
        _ACC = {}
    rows = [_summary(v, k[0], k[1]) for k, v in acc.items()]
    return {
        "mode": "moe-routing",
        "paths": rows,
        "note": "routing stats only; HBM bytes come from msprof/torch_npu.profiler",
    }


def dump(force: bool = False) -> Optional[str]:
    """Write the current snapshot to ``_PATH``; no-op when disabled/empty."""
    if not _ENABLED:
        return None
    data = snapshot()
    if not data.get("paths") and not force:
        return None
    path = _PATH
    if not path:
        return None
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
    return path


def reset() -> None:
    """Clear accumulated stats (tests / new measurement window)."""
    global _ACC
    with _LOCK:
        _ACC = {}
