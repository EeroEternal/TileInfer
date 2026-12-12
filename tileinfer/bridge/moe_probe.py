"""Installation half of the MoE entry-point probe (``TILEINFER_MOE_PROBE``).

Why this is separate from ``moe_expert_hit``
--------------------------------------------
``TILEINFER_MOE_EXPERT_HIT`` counts ``E_hit`` by calling ``torch.unique(topk_ids)`` - a device
sync per MoE call - so it is a census, not a serving feature.  On the real machine it reported
``calls=0`` in the TP workers: the wrapper was installed, but the wrapped
``AscendUnquantizedFusedMoEMethod.apply`` was never entered.  Finding out *which* class owns the
call is a different question, and answering it must not need a tensor: this probe counts entries
into four candidate targets and records the first hit's class names.  No ``torch`` call, no
``topk_ids`` read, no host sync - so it is legal inside an ACLGraph capture and costs one
integer increment per MoE call.

What is installed
-----------------
================================  ==============================================  ============
key                               target                                          entry point
================================  ==============================================  ============
``a``                             ``AscendUnquantizedFusedMoEMethod``             ``apply``
``b``                             ``AscendFusedMoEMethod`` (method_adapters)      ``apply``
``c``                             ``AscendRoutedExperts``                         ``forward_impl``
``d``                             upstream ``RoutedExperts`` / ``FusedMoE``       ``forward*``
================================  ==============================================  ============

Each target is resolved independently: a class missing from this stack is recorded as
``unresolved`` (with the paths tried) and the install continues, so a partial stack still
produces evidence.  ``(d)`` wraps every entry point vLLM has used for the upstream container
(``forward``, ``forward_modular``, ``forward_monolithic``) under the same key; ``first.sub``
says which one fired.

Off by default: when the env switch is absent (or the disable env is set), ``install()`` returns
before importing or patching anything - zero overhead and no wrapper object, by construction.
The counters are published through the existing metrics block, the one-line self-report
(``moe_probe``) and the ``TILEINFER_MOE_PROBE_MANIFEST`` line.
"""

from __future__ import annotations

import atexit
import importlib
import inspect
import json
import os
import signal
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from ..providers.capability import moe_probe as MP

_ENV = MP.ENABLE_ENV
_DISABLE_ENV = MP.DISABLE_ENV
_MANIFEST_ENV = MP.MANIFEST_ENV
_MANIFEST_EVERY_ENV = MP.MANIFEST_EVERY_ENV
_MANIFEST_PREFIX = "TILEINFER_MOE_PROBE_MANIFEST"

_TRUTHY = {"1", "true", "yes", "on"}

_ENABLED = False
_INSTALLED = False
_REPORT: Dict[str, Any] = {}
_PATCHED: List[Tuple[Any, str, Any]] = []

_MANIFEST_ARMED = False
_MANIFEST_DUMPED = False
_MANIFEST_EVERY = 0
_SIGTERM_PREV: Any = None

_COUNTERS: Dict[str, int] = {
    "targets_patched": 0,
    "unresolved": 0,
    "observations": 0,
    "errors": 0,
}

#: ``key -> (label, owner spec)``.  An owner spec is either ``("compat", symbol)`` (resolved
#: through :mod:`tileinfer.bridge.compat`) or ``("module", module, attr)`` (an Ascend-owned
#: symbol that upstream never had, so it has no compatibility entry of its own).
_SPECS: Dict[str, Dict[str, Any]] = {
    "a": {
        "label": MP.LABELS["a"],
        "owners": (("compat", "AscendUnquantizedFusedMoEMethod"),),
        "attrs": ("apply",),
    },
    "b": {
        "label": MP.LABELS["b"],
        "owners": (("module", "vllm_ascend.quantization.method_adapters", "AscendFusedMoEMethod"),),
        "attrs": ("apply",),
    },
    "c": {
        "label": MP.LABELS["c"],
        "owners": (("module", "vllm_ascend.ops.fused_moe.routed_experts", "AscendRoutedExperts"),),
        "attrs": ("forward_impl",),
    },
    "d": {
        "label": MP.LABELS["d"],
        "owners": (("compat", "RoutedExperts"), ("compat", "FusedMoE")),
        "attrs": ("forward", "forward_modular", "forward_monolithic"),
    },
    # The C-side operators: a kernel cannot be bypassed by a class-name mismatch, so the first
    # call's Python stack names the function that actually owns the MoE compute.
    "e": {
        "label": MP.LABELS["e"],
        "kind": "callable",
        "owners": (("torch_npu", "npu_grouped_matmul"),
                   ("torch.ops.npu", "npu_grouped_matmul")),
        "attrs": (),
        "capture_stack": True,
    },
    "f": {
        "label": MP.LABELS["f"],
        "kind": "callable",
        "owners": (("torch_npu", "npu_moe_init_routing_v2"),
                   ("torch_npu", "npu_moe_init_routing"),
                   ("torch.ops.npu", "npu_moe_init_routing")),
        "attrs": (),
        "capture_stack": True,
    },
}


def configure_from_env() -> Dict[str, Any]:
    """Read the switches **once**, at install time."""
    global _ENABLED, _MANIFEST_EVERY
    enabled = os.environ.get(_ENV, "").strip().lower() in _TRUTHY
    disabled = os.environ.get(_DISABLE_ENV, "").strip().lower() in _TRUTHY
    if disabled:
        enabled = False
    manifest = os.environ.get(_MANIFEST_ENV, "").strip().lower() in _TRUTHY
    try:
        every = max(0, int(os.environ.get(_MANIFEST_EVERY_ENV, "0") or 0))
    except ValueError:
        every = 0
    _MANIFEST_EVERY = every
    _ENABLED = enabled
    return {"enabled": enabled, "disabled_by": _DISABLE_ENV if disabled else "",
            "manifest": manifest, "manifest_every": every}


def _module_for(module_name: str) -> Any:
    """Import ``module_name``; ``torch.ops.npu`` is a namespace package, reached via ``torch``."""
    if module_name == "torch.ops.npu":
        import torch

        return getattr(torch.ops, "npu", None)
    return importlib.import_module(module_name)


def _resolve_owner(spec: Tuple[str, ...]) -> Tuple[Optional[Any], str]:
    """``(owner, where)`` for one owner spec; never raises.

    ``owner`` is the class for ``("compat", symbol)`` / ``("module", module, attr)`` and the
    *module/namespace object* for the callable specs ``("module", module, attr)`` is not used -
    callables are resolved by :func:`_install_callable` because the attribute itself is the
    target, not a method of a class.
    """
    kind = spec[0]
    if kind == "compat":
        from . import compat  # local import: the bridge names upstream, never imports eagerly

        symbol = spec[1]
        obj = compat.resolve(symbol)
        return obj, compat.where(symbol)
    module_name, attr = spec[1], spec[2]
    try:
        module = _module_for(module_name)
    except Exception as exc:  # noqa: BLE001 - absent on CPU-only / older stacks
        return None, f"{module_name}.{attr} ({type(exc).__name__})"
    obj = getattr(module, attr, None)
    return obj, f"{module_name}.{attr}" if obj is not None else f"{module_name}.{attr} (absent)"


def _resolve_callable(candidate: Tuple[str, str]) -> Tuple[Optional[Any], str, str]:
    """``(holder, attr, where)`` for one ``(module, attr)`` callable candidate; never raises."""
    module_name, attr = candidate
    try:
        holder = _module_for(module_name)
    except Exception as exc:  # noqa: BLE001 - torch_npu absent on CPU / different op name
        return None, attr, f"{module_name}.{attr} ({type(exc).__name__})"
    if holder is None:
        return None, attr, f"{module_name} (absent)"
    obj = getattr(holder, attr, None)
    if obj is None or not callable(obj):
        return None, attr, f"{module_name}.{attr} (absent)"
    return holder, attr, f"{module_name}.{attr}"


def _install_callable(key: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Wrap every resolvable variant of one C-side operator under one key.

    The operator has several spellings in this stack (``torch_npu.npu_moe_init_routing`` vs
    ``..._v2`` vs ``torch.ops.npu...``) and we cannot know statically which one the model path
    calls, so all of them are counted into the same key; ``first`` / ``first_stack`` are still
    captured exactly once (the first variant actually used).
    """
    entry = {"label": spec["label"], "resolved": False, "where": "", "patched": []}
    tried: List[str] = []
    for candidate in spec["owners"]:
        holder, attr, where = _resolve_callable(candidate)
        if holder is None:
            tried.append(where)
            continue
        raw = getattr(holder, attr)
        if getattr(raw, "__tileinfer_moe_probe__", False):
            entry["patched"].append(f"{where} (already)")
        else:
            try:
                setattr(holder, attr, _wrap(holder, attr, key, raw, callable_target=True))
            except Exception as exc:  # noqa: BLE001 - a read-only namespace must not fail
                tried.append(f"{where} ({type(exc).__name__})")
                continue
            _PATCHED.append((holder, attr, raw))
            entry["patched"].append(where)
            _COUNTERS["targets_patched"] += 1
        if not entry["where"]:
            entry["where"] = where
            MP.declare(key, spec["label"], where)
        entry["resolved"] = True
    if not entry["resolved"]:
        entry["tried"] = tried
        entry["reason"] = "operator not found on this stack"
        MP.mark_unresolved(key, entry["reason"])
        _COUNTERS["unresolved"] += 1
    return entry


def _source_line(owner: Any, attr: str) -> str:
    """``file:line`` of ``owner.attr`` for the report; empty when it cannot be read."""
    try:
        fn = getattr(owner, attr)
        filename = inspect.getsourcefile(fn) or filename_of(fn)
        lines, first = inspect.getsourcelines(fn)
        del lines
        if filename:
            return f"{filename}:{first}"
    except Exception:  # noqa: BLE001 - evidence is a nicety, not a contract
        pass
    return ""


def filename_of(fn: Any) -> str:
    """``fn.__code__.co_filename`` without importing ``inspect`` internals."""
    code = getattr(fn, "__code__", None)
    return str(getattr(code, "co_filename", "") or "")


def _wrap(owner: Any, attr: str, key: str, orig: Any,
          callable_target: bool = False) -> Any:
    """Count entries into ``owner.attr``; call the original with identical arguments.

    ``callable_target`` is for the C-side operators: their first positional argument is a tensor
    (not a module), so the wrapper does not probe it for ``quant_method`` - it only counts and,
    on the first call, records the Python stack that reached the kernel.
    """

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            obj = None if callable_target else (args[0] if args else kwargs.get("layer"))
            MP.record_hit(key, attr, obj, capture_stack=callable_target)
            _COUNTERS["observations"] += 1
            _maybe_periodic_manifest()
        except Exception:  # noqa: BLE001 - the probe must never break the MoE call
            _COUNTERS["errors"] += 1
        return orig(*args, **kwargs)

    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    wrapper.__tileinfer_moe_probe__ = True  # type: ignore[attr-defined]
    wrapper.__name__ = getattr(orig, "__name__", attr)
    return wrapper


def _install_target(key: str, spec: Dict[str, Any]) -> Dict[str, Any]:
    """Resolve and patch one target; returns its report entry (never raises)."""
    if spec.get("kind") == "callable":
        return _install_callable(key, spec)
    owners = []
    entry = {"label": spec["label"], "resolved": False, "where": "", "patched": []}
    for owner_spec in spec["owners"]:
        owner, where = _resolve_owner(owner_spec)
        if owner is None:
            entry.setdefault("tried", []).append(where)
            continue
        owners.append((owner, where))
    if not owners:
        entry["reason"] = "class not found on this stack"
        MP.mark_unresolved(key, entry.get("reason", ""))
        _COUNTERS["unresolved"] += 1
        return entry

    entry["resolved"] = True
    entry["where"] = owners[0][1]
    MP.declare(key, spec["label"], entry["where"])
    for owner, where in owners:
        for attr in spec["attrs"]:
            raw = inspect.getattr_static(owner, attr, None)
            if raw is None:
                continue
            if isinstance(raw, (staticmethod, classmethod)):
                continue
            if not callable(raw):
                continue
            if getattr(raw, "__tileinfer_moe_probe__", False):
                entry["patched"].append(f"{where}.{attr} (already)")
                continue
            source = _source_line(owner, attr)  # read before the patch replaces the function
            try:
                setattr(owner, attr, _wrap(owner, attr, key, raw))
            except Exception as exc:  # noqa: BLE001 - a read-only class must not fail install
                entry.setdefault("tried", []).append(f"{where}.{attr} ({type(exc).__name__})")
                continue
            _PATCHED.append((owner, attr, raw))
            entry["patched"].append(f"{where}.{attr}")
            entry["source"] = source or entry.get("source", "")
    if not entry["patched"]:
        entry["resolved"] = False
        entry["reason"] = "entry point not found on the resolved class"
        MP.mark_unresolved(key, entry["reason"])
        _COUNTERS["unresolved"] += 1
        return entry
    _COUNTERS["targets_patched"] += len(entry["patched"])
    return entry


def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Install the counting wrappers.  Idempotent; off by default; never raises."""
    global _ENABLED, _INSTALLED, _REPORT, _MANIFEST_ARMED
    env = configure_from_env()
    if enabled is not None:
        _ENABLED = bool(enabled)
    if not _ENABLED:
        _REPORT = {
            "installed": False,
            "reason": (
                f"disabled by default: set {_ENV}=1 (counts MoE entry points only; no tensor "
                "read, no device sync)"
            ),
            **env,
        }
        MP.configure(False)
        return dict(_REPORT)

    if _INSTALLED:
        _REPORT = {"installed": True, "reason": "already installed", **env}
        return dict(_REPORT)

    MP.configure(True)
    targets = {}
    try:
        for key, spec in _SPECS.items():
            try:
                targets[key] = _install_target(key, spec)
            except Exception as exc:  # noqa: BLE001 - one target must not sink the others
                targets[key] = {"label": spec["label"], "resolved": False, "patched": [],
                                "reason": f"{type(exc).__name__}: {exc}"}
                MP.mark_unresolved(key, targets[key]["reason"])
                _COUNTERS["unresolved"] += 1
    except Exception as exc:  # noqa: BLE001 - installation must not break startup
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return dict(_REPORT)

    _INSTALLED = any(entry.get("patched") for entry in targets.values())
    unresolved = [key for key, entry in targets.items() if not entry.get("resolved")]
    reason = "ok" if _INSTALLED else "no target could be patched"
    if unresolved:
        reason += f"; unresolved={','.join(unresolved)}"
    _REPORT = {"installed": _INSTALLED, "reason": reason, "targets": targets, **env}
    if env.get("manifest"):
        _MANIFEST_ARMED = True
        _install_manifest_dump()
    try:  # the counters must land in the metrics dump, not only in process state
        from . import metrics as _metrics

        _metrics.record_moe_probe(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return dict(_REPORT)


def uninstall() -> None:
    """Put every original method back and stand down (the counters stay as evidence)."""
    global _INSTALLED, _REPORT, _MANIFEST_ARMED
    for owner, attr, orig in reversed(_PATCHED):
        try:
            setattr(owner, attr, orig)
        except Exception:  # noqa: BLE001
            pass
    _PATCHED.clear()
    MP.configure(False)
    _MANIFEST_ARMED = False
    _INSTALLED = False
    _REPORT = {"installed": False, "reason": "uninstalled"}


# ----------------------------------------------------------------------------------- manifest
def _manifest_payload(kind: str = "exit") -> Dict[str, Any]:
    """The one JSON line's payload: per-target resolved/hits/first, plus install state."""
    stats = MP.snapshot()
    return {
        "seam": MP.SEAM,
        "kind": kind,
        "measurement_only": True,
        "device_syncs_per_call": 0,
        "first_stack": stats.get("first_stack"),
        "counters": dict(_COUNTERS),
        "stats": stats,
        "state": {"installed": _INSTALLED, "enabled": _ENABLED,
                  "reason": str(_REPORT.get("reason") or "")},
    }


def _write_manifest(kind: str = "exit") -> None:
    """Emit one manifest line to stderr; never raises, no-op when the manifest is not armed."""
    if not _MANIFEST_ARMED:
        return
    try:
        sys.stderr.write(
            _MANIFEST_PREFIX + " " + json.dumps(_manifest_payload(kind), sort_keys=True) + "\n"
        )
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _dump_manifest() -> None:
    """Write the exit manifest exactly once (``SIGTERM`` and ``atexit`` both land here)."""
    global _MANIFEST_DUMPED
    if _MANIFEST_DUMPED:
        return
    _MANIFEST_DUMPED = True
    _write_manifest("exit")


def _maybe_periodic_manifest() -> None:
    every = _MANIFEST_EVERY
    if _MANIFEST_ARMED and every > 0 and _COUNTERS["observations"] % every == 0:
        _write_manifest("periodic")


def _on_sigterm(signum, frame):  # noqa: ANN001 - signal handler signature
    """Dump once, then chain to the previous disposition (the engine owns shutdown)."""
    _dump_manifest()
    previous = _SIGTERM_PREV
    if previous is signal.SIG_IGN:
        return
    if callable(previous):
        return previous(signum, frame)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
    except Exception:  # noqa: BLE001 - a failed re-raise must not mask shutdown
        pass


def _install_manifest_dump() -> None:
    """Arm both exit paths.  Idempotent; never raises."""
    global _SIGTERM_PREV
    try:
        on_main_thread = threading.current_thread() is threading.main_thread()
        if on_main_thread and signal.getsignal(signal.SIGTERM) is _on_sigterm:
            return
    except Exception:  # noqa: BLE001
        on_main_thread = False
    try:
        atexit.register(_dump_manifest)
    except Exception:  # noqa: BLE001
        pass
    if not on_main_thread:
        return
    try:
        previous = signal.getsignal(signal.SIGTERM)
        if previous is _on_sigterm:
            return
        _SIGTERM_PREV = previous
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:  # noqa: BLE001
        pass


# -------------------------------------------------------------------------------------- state
def metrics() -> Dict[str, Any]:
    """The metrics-dump block (``tileinfer.bridge.metrics`` calls this on every snapshot)."""
    return {
        "installed": _INSTALLED,
        "install": dict(_REPORT),
        "counters": dict(_COUNTERS),
        **MP.snapshot(),
    }


def state() -> Dict[str, Any]:
    """Self-report block: requested vs installed, the per-target counts and first-hit classes."""
    stats = MP.snapshot()
    if _INSTALLED:
        reason = MP.summary_line(max_first=2)
        reason += " (probe only: no tensor read, no device sync)"
    else:
        reason = str(_REPORT.get("reason") or f"disabled by default: set {_ENV}=1")
    return {
        "installed": _INSTALLED,
        "enabled": _ENABLED,
        "env": _ENV,
        "reason": reason,
        **stats,
        "counters": dict(_COUNTERS),
        "patched": [f"{getattr(o, '__module__', '?')}.{getattr(o, '__name__', '?')}.{a}"
                    for o, a, _ in _PATCHED],
        "manifest": {"armed": _MANIFEST_ARMED, "every": _MANIFEST_EVERY},
    }


def reset_for_tests() -> None:
    """Restore the default (closed) state."""
    global _ENABLED, _INSTALLED, _REPORT
    global _MANIFEST_ARMED, _MANIFEST_DUMPED, _MANIFEST_EVERY, _SIGTERM_PREV
    for owner, attr, orig in reversed(_PATCHED):
        try:
            setattr(owner, attr, orig)
        except Exception:  # noqa: BLE001
            pass
    _PATCHED.clear()
    _ENABLED = False
    _INSTALLED = False
    _REPORT = {}
    _MANIFEST_ARMED = False
    _MANIFEST_DUMPED = False
    _MANIFEST_EVERY = 0
    _SIGTERM_PREV = None
    _COUNTERS.update({"targets_patched": 0, "unresolved": 0, "observations": 0, "errors": 0})
    MP.reset_for_tests()
    try:  # drop the metrics block too, so a closed process publishes no probe at all
        from . import metrics as _metrics

        _metrics.record_moe_probe(None)
    except Exception:  # noqa: BLE001 - a test helper must not raise
        pass


__all__ = [
    "configure_from_env",
    "install",
    "metrics",
    "reset_for_tests",
    "state",
    "uninstall",
]
