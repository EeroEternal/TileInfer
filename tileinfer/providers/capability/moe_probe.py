"""Where does the MoE call actually enter?  A passive probe, counting only.

Why this exists
---------------
The real-machine census of ``TILEINFER_MOE_EXPERT_HIT`` came back with
``{"calls": 0, "skipped_capture": 0, "skipped_no_ids": 0}`` in the TP workers - installed, but
the wrapped ``AscendUnquantizedFusedMoEMethod.apply`` was never entered.  The static reading is
contradictory: ``routed_experts.py:619`` calls ``self.quant_method.apply(...)``, and
``routed_experts.py:414`` installs ``AscendUnquantizedFusedMoEMethod`` **when**
``self.quant_config is None``.  Two plausible mechanisms remain (a quant method selected by the
deployment, or a different class object owning the call), and code reading cannot separate
them.  This module records the one fact that separates them: **which target is entered, by
which class**.

Design constraints that shaped it
---------------------------------
* **No tensor access, no ``torch.unique``, no host sync.**  The probe only increments a Python
  integer and, on the *first* hit of a target, reads ``type(...).__name__``.  That is legal
  inside an ACLGraph capture and costs no device synchronisation, so it can run in the same
  process as a decode measurement - unlike :mod:`moe_expert_hit`, which must not.
* **It never raises.**  A missing vendor module, a property that raises, or a changed signature
  is data recorded as ``unresolved`` / ``errors``, never an exception into the MoE call.
* **Off is off.**  ``snapshot()`` returns ``{}`` unless enabled, so a normal process publishes
  no probe block at all.

Recording shape
---------------
Each target (``a``/``b``/``c``/``d``) gets ``resolved`` (was the class found on this stack),
``where`` (the module path the resolver used, when known), ``hits`` and ``first``::

    first = {"class": ..., "quant_method": ..., "mro": [...], "sub": "apply"}

``class`` is ``type(self).__name__`` of the instance that reached the wrapper; ``quant_method``
is ``type(getattr(self, "quant_method", None)).__name__`` (``None`` when absent) - that field is
what names the method class the deployment actually uses; ``mro`` is the first three names of
``type(self).__mro__``, which says whether the object is the Ascend subclass or the upstream
one; ``sub`` is which entry point of the target fired (``apply``, ``forward_impl``,
``forward_modular``, ...).
"""

from __future__ import annotations

import threading
import traceback
from typing import Any, Dict, Iterable, List, Optional

__all__ = [
    "DISABLE_ENV",
    "ENABLE_ENV",
    "LABELS",
    "MANIFEST_ENV",
    "MANIFEST_EVERY_ENV",
    "SEAM",
    "STACK_MARKERS",
    "STACK_MAX_FRAMES",
    "TARGETS",
    "configure",
    "declare",
    "enabled",
    "filter_stack",
    "mark_unresolved",
    "record_hit",
    "reset_for_tests",
    "snapshot",
    "summary_line",
    "target",
]

#: The switch.  Unset (the default) means "install nothing, count nothing".
ENABLE_ENV = "TILEINFER_MOE_PROBE"
#: Explicit "do not install", which wins over :data:`ENABLE_ENV` (the rollback arm).
DISABLE_ENV = "TILEINFER_DISABLE_MOE_PROBE"
#: Print one JSON manifest line with the counters at exit (and periodically if asked).
MANIFEST_ENV = "TILEINFER_MOE_PROBE_MANIFEST"
MANIFEST_EVERY_ENV = "TILEINFER_MOE_PROBE_MANIFEST_EVERY"

#: The manifest seam name and the self-report feature name derive from this.
SEAM = "moe.probe"

#: The candidates, in the order the report prints them.  ``e``/``f`` are the C-side operators:
#: they are the ground truth for "which Python frame called the MoE compute", because a real
#: kernel cannot be skipped by a class-name mismatch.
TARGETS = ("a", "b", "c", "d", "e", "f")

LABELS = {
    "a": "AscendUnquantizedFusedMoEMethod.apply",
    "b": "AscendFusedMoEMethod.apply (method_adapters)",
    "c": "AscendRoutedExperts.forward_impl",
    "d": "upstream RoutedExperts.forward_* / FusedMoE.forward",
    "e": "torch_npu.npu_grouped_matmul",
    "f": "torch_npu.npu_moe_init_routing",
}

#: A stack frame is worth keeping when it lives in the serving stack.  Everything else (the
#: probe wrapper itself, ``runpy``, test harnesses) is noise for "who called the kernel".
STACK_MARKERS = ("/vllm/", "/vllm_ascend/", "/fla_npu/")
#: Cap on kept frames: enough to see MoE layer -> runner -> quant method -> kernel, not a dump.
STACK_MAX_FRAMES = 25

_ENABLED = False
_ERRORS = 0
_STACK_LOCK = threading.Lock()

_TARGETS: Dict[str, Dict[str, Any]] = {
    key: {"label": LABELS[key], "resolved": False, "where": "", "hits": 0,
          "first": None, "first_stack": None, "note": ""}
    for key in TARGETS
}


def enabled() -> bool:
    """Whether the collector was armed (set by the bridge's ``install``)."""
    return _ENABLED


def configure(flag: bool) -> None:
    """Arm/disarm the collector (the bridge owns the env decision, this is the state)."""
    global _ENABLED
    _ENABLED = bool(flag)


def _entry(key: str) -> Dict[str, Any]:
    return _TARGETS.setdefault(
        key,
        {"label": key, "resolved": False, "where": "", "hits": 0, "first": None,
         "first_stack": None, "note": ""},
    )


def declare(key: str, label: Optional[str] = None, where: str = "") -> None:
    """Record that target ``key`` resolved on this stack (the class was found)."""
    entry = _entry(key)
    entry["resolved"] = True
    entry["where"] = str(where or "")
    entry["note"] = ""
    if label:
        entry["label"] = str(label)


def mark_unresolved(key: str, reason: str = "") -> None:
    """Record that target ``key`` is absent from this stack, and why (never raises)."""
    entry = _entry(key)
    entry["resolved"] = False
    entry["note"] = str(reason or "")[:300]


def _type_name(value: Any) -> Optional[str]:
    try:
        return type(value).__name__ if value is not None else None
    except Exception:  # noqa: BLE001 - a probe must never raise
        return None


def filter_stack(frames: Iterable[Any], max_frames: int = STACK_MAX_FRAMES) -> List[str]:
    """Keep only serving-stack frames, formatted ``file:line in func`` (last ``max_frames``).

    Pure and testable: it takes anything with ``filename`` / ``lineno`` / ``name`` attributes
    (``traceback.FrameSummary`` works), so a test can inject a frame list instead of pretending
    to call an NPU kernel.
    """
    kept: List[str] = []
    for frame in frames:
        filename = str(getattr(frame, "filename", "") or "")
        if not any(marker in filename for marker in STACK_MARKERS):
            continue
        kept.append(
            f"{filename}:{getattr(frame, 'lineno', '?')} in {getattr(frame, 'name', '?')}"
        )
    return kept[-int(max_frames):] if max_frames > 0 else []


def record_hit(key: str, sub: str = "", obj: Any = None, capture_stack: bool = False) -> None:
    """Count one entry into target ``key``; record the first hit's class names only once."""
    global _ERRORS
    try:
        entry = _entry(key)
        entry["hits"] = int(entry["hits"]) + 1
        if entry["first"] is None:
            quant_method = None
            try:
                quant_method = getattr(obj, "quant_method", None)
            except Exception:  # noqa: BLE001 - a property may raise; the probe stays quiet
                quant_method = None
            try:
                mro = [cls.__name__ for cls in type(obj).__mro__[:3]] if obj is not None else []
            except Exception:  # noqa: BLE001
                mro = []
            entry["first"] = {
                "class": _type_name(obj),
                "quant_method": _type_name(quant_method),
                "mro": mro,
                "sub": str(sub or ""),
            }
            if capture_stack and entry["first_stack"] is None:
                _capture_stack(entry)
    except Exception:  # noqa: BLE001 - counting must never break the MoE call
        _ERRORS += 1


def _capture_stack(entry: Dict[str, Any]) -> None:
    """Capture the caller stack exactly once per target (locked: concurrent MoE calls)."""
    with _STACK_LOCK:
        if entry["first_stack"] is not None:
            return
        try:
            entry["first_stack"] = filter_stack(traceback.extract_stack())
        except Exception:  # noqa: BLE001 - a stack is evidence, never a failure
            entry["first_stack"] = []


def target(key: str) -> Dict[str, Any]:
    """A copy of one target's record (tests and the manifest use this)."""
    return dict(_entry(key))


def snapshot() -> Dict[str, Any]:
    """A JSON-serialisable summary, or ``{}`` when the probe is disabled."""
    if not _ENABLED:
        return {}
    targets = {key: dict(_entry(key)) for key in TARGETS}
    hits_total = sum(int(entry["hits"]) for entry in targets.values())
    unresolved = [key for key, entry in targets.items() if not entry["resolved"]]
    first_stack = None
    for key in TARGETS:
        stack = targets[key].get("first_stack")
        if stack:
            first_stack = {"target": key, "frames": list(stack)}
            break
    return {
        "mode": "moe-probe",
        "measurement_only": True,
        "device_syncs_per_call": 0,
        "targets": targets,
        "hits_total": hits_total,
        "unresolved": unresolved,
        "first_stack": first_stack,
        "errors": _ERRORS,
    }


def _first_text(entry: Dict[str, Any]) -> str:
    first = entry.get("first")
    if not isinstance(first, dict):
        return "no-hit"
    cls = first.get("class") or "?"
    qm = first.get("quant_method")
    return f"{cls}/{qm}" if qm else f"{cls}/qm-none"


def summary_line(max_first: Optional[int] = None) -> str:
    """One line for the self-report: ``resolved:hits`` per target, plus first-hit classes."""
    parts: List[str] = []
    firsts: List[str] = []
    for key in TARGETS:
        entry = _TARGETS[key]
        if not entry["resolved"]:
            parts.append(f"{key}=unresolved")
            continue
        parts.append(f"{key}={int(entry['hits'])}")
        if entry.get("first") is not None:
            firsts.append(f"{key}:{_first_text(entry)}")
    if max_first is not None:
        firsts = firsts[:max_first]
    line = "probe " + " ".join(parts)
    if firsts:
        line += " first " + ", ".join(firsts)
    return line


def reset_for_tests() -> None:
    """Forget everything, including the armed flag (the default state)."""
    global _ENABLED, _ERRORS
    _ENABLED = False
    _ERRORS = 0
    for key in TARGETS:
        _TARGETS[key] = {"label": LABELS[key], "resolved": False, "where": "", "hits": 0,
                         "first": None, "first_stack": None, "note": ""}
