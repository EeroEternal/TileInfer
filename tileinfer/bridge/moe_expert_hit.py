"""Installation half of ``E_hit``: wrap the vendor MoE call site, publish counters.

Split mirrors P3 (``qwen4_moe_down.py``): ``providers/capability/moe_expert_hit.py`` owns the
counting arithmetic, the env names and the snapshot (torch only); this module owns

* the call-site wrapper (``AscendUnquantizedFusedMoEMethod.apply`` - the one function per layer
  that receives ``topk_ids``; ``routed_experts.py:151-156`` in the installed vllm-ascend),
* the fail-safe rules (skip while a stream is capturing, never raise into the MoE call),
* the metrics block and the ``TILEINFER_MOE_EXPERT_HIT_MANIFEST`` line.

Where the router output is
--------------------------
``vllm_ascend/ops/fused_moe/routed_experts.py``::

    def apply(self, layer, x, topk_weights, topk_ids, shared_experts, ...)   # :151-156
        ...
        moe_comm_method.fused_experts(                                       # :164-176
            fused_experts_input=build_fused_experts_input(
                hidden_states=x, topk_weights=topk_weights, topk_ids=topk_ids, ...

so ``topk_ids`` is a positional/keyword parameter of ``apply`` - the wrapper reads it by name
from ``inspect.signature`` rather than assuming an index, and a vendor signature change makes
it count ``skipped_no_ids`` instead of reading the wrong tensor.

**Measurement mode, not a serving feature.**  ``torch.unique(...).numel()`` synchronises the
device once per MoE call.  Consequences, stated here so nobody has to rediscover them:

* it perturbs decode latency by construction, so an A/B measured with this switch on is not a
  performance result - it is a routing census;
* a synchronisation inside a captured ACLGraph is illegal, so the wrapper **skips** counting
  while ``is_current_stream_capturing()`` is true and counts the skip
  (``skipped_capture``).  Use ``--enforce-eager`` (or a dedicated profiling run) to collect.

Defaults and layering
---------------------
Off by default: when the environment does not ask for it (or the disable env does), ``install()``
returns immediately and **no wrapper is installed at all**, so the vendor method is the same
object it was before - bitwise and zero-overhead by construction, not by care.
The decision is the env switch alone (the same class as the other ``BRINGUP_HOOKS``); this is
deliberately *not* a plan capability, because it replaces nothing and must never be selected
as the implementation of ``moe.routed``.
"""

from __future__ import annotations

import atexit
import inspect
import json
import os
import signal
import sys
import threading
from typing import Any, Dict, Optional

from ..providers.capability import moe_expert_hit as MEH

_ENV = MEH.ENABLE_ENV
_DISABLE_ENV = MEH.DISABLE_ENV
_MANIFEST_ENV = MEH.MANIFEST_ENV
_MANIFEST_EVERY_ENV = MEH.MANIFEST_EVERY_ENV

_TRUTHY = {"1", "true", "yes", "on"}

_ENABLED = False
_INSTALLED = False
_TARGET: Optional[type] = None
_ORIGINAL: Any = None
_REPORT: Dict[str, Any] = {}

_MANIFEST_ARMED = False
_MANIFEST_DUMPED = False
_MANIFEST_EVERY = 0
_SIGTERM_PREV: Any = None

#: What happened at the call site.  ``calls`` counts recorded observations; the ``skipped_*``
#: counters are the honest account of observations that did **not** happen and why, so a census
#: with ``skipped_capture > 0`` is known to be partial instead of being read as complete.
_CALL_COUNTERS: Dict[str, int] = {
    "calls": 0,
    "skipped_capture": 0,
    "skipped_no_ids": 0,
    "errors": 0,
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


def _capture_active() -> bool:
    """Whether this stream is capturing an ACLGraph (where a host sync is illegal).

    Never raises: a diagnostic must not turn into a capture failure.  When neither
    ``torch.npu`` nor ``torch_npu`` exposes the probe, it returns ``False`` (eager).
    """
    try:
        import torch

        fn = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
        if fn is None:
            try:
                import torch_npu

                fn = getattr(torch_npu, "is_current_stream_capturing", None)
            except Exception:  # noqa: BLE001 - CPU-only installs are expected
                fn = None
        return bool(fn()) if fn is not None else False
    except Exception:  # noqa: BLE001
        return False


def _num_experts(layer: Any) -> int:
    """The *global* expert count, i.e. the space ``topk_ids`` indexes.

    Read from the layer's MoE config when present, then from a few names vllm-ascend uses, and
    finally from :data:`MEH.DEFAULT_NUM_EXPERTS` (256, Qwen4-35B-A3B).  A wrong total would
    only scale ``e_hit_ratio``; ``e_hit`` itself is a direct count.
    """
    for owner in (layer, getattr(layer, "moe_config", None), getattr(layer, "moe", None)):
        if owner is None:
            continue
        for attr in ("num_experts", "global_num_experts", "n_routed_experts"):
            value = getattr(owner, attr, None)
            if isinstance(value, int) and value > 0:
                return value
    return MEH.DEFAULT_NUM_EXPERTS


def _parameters(orig: Any):
    """``(topk_ids_index, layer_index)`` in the positional tuple **including** ``self``.

    ``-1`` means "not positional in this signature" (the caller uses the keyword or the vendor
    changed the shape): the wrapper then counts ``skipped_no_ids`` rather than guessing.
    """
    try:
        names = list(inspect.signature(orig).parameters)
    except (TypeError, ValueError):
        return -1, -1

    def index_of(name: str) -> int:
        try:
            # Index into the *bound call's* positional tuple, which still carries ``self``:
            # patching the class attribute means Python prepends the instance to ``args``.
            return names.index(name)
        except ValueError:
            return -1

    return index_of("topk_ids"), index_of("layer")


def _make_wrapper(orig: Any) -> Any:
    """Wrap ``apply`` with the counter, then call the vendor method with identical arguments."""
    ids_index, layer_index = _parameters(orig)

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        try:
            if "topk_ids" in kwargs:
                ids = kwargs["topk_ids"]
            elif 0 <= ids_index < len(args):
                ids = args[ids_index]
            else:
                ids = None
            if ids is None:
                _CALL_COUNTERS["skipped_no_ids"] += 1
            elif _capture_active():
                # A device sync inside a captured graph is illegal; skipping keeps capture
                # working and the skip counter keeps the census honest.
                _CALL_COUNTERS["skipped_capture"] += 1
            else:
                layer = kwargs.get("layer")
                if layer is None and 0 <= layer_index < len(args):
                    layer = args[layer_index]
                MEH.observe(ids, _num_experts(layer))
                _CALL_COUNTERS["calls"] += 1
                _maybe_periodic_manifest()
        except Exception:  # noqa: BLE001 - measurement must never break the MoE call
            _CALL_COUNTERS["errors"] += 1
        return orig(*args, **kwargs)

    wrapped.__wrapped__ = orig  # type: ignore[attr-defined]
    wrapped.__tileinfer_moe_expert_hit__ = True  # type: ignore[attr-defined]
    return wrapped


# ----------------------------------------------------------------------------------- manifest
def _manifest_payload(kind: str = "exit") -> Dict[str, Any]:
    """The one JSON line's payload.  ``stats`` is the provider's own snapshot."""
    return {
        "seam": "moe.expert_hit",
        "kind": kind,
        "measurement_only": True,
        "device_syncs_per_call": 1,
        "counters": dict(_CALL_COUNTERS),
        "stats": MEH.snapshot(),
        "state": {"installed": _INSTALLED, "enabled": _ENABLED,
                  "reason": str(_REPORT.get("reason") or "")},
    }


def _write_manifest(kind: str = "exit") -> None:
    """Emit one manifest line to stderr; never raises, no-op when the manifest was not asked for."""
    if not _MANIFEST_ARMED:
        return
    try:
        sys.stderr.write(
            "TILEINFER_MOE_EXPERT_HIT_MANIFEST "
            + json.dumps(_manifest_payload(kind), sort_keys=True)
            + "\n"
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
    if _MANIFEST_ARMED and every > 0 and _CALL_COUNTERS["calls"] % every == 0:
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


# ------------------------------------------------------------------------------------ install
def install(enabled: Optional[bool] = None, target: Optional[type] = None) -> Dict[str, Any]:
    """Install the counter wrapper.  Idempotent; off by default; never raises.

    ``target`` exists for tests (a stand-in class with an ``apply``); in service it is resolved
    through :mod:`tileinfer.bridge.compat`, which knows every location vllm-ascend has used for
    ``AscendUnquantizedFusedMoEMethod``.
    """
    global _ENABLED, _INSTALLED, _TARGET, _ORIGINAL, _REPORT, _MANIFEST_ARMED
    env = configure_from_env()
    if enabled is not None:
        _ENABLED = bool(enabled)
    if not _ENABLED:
        _REPORT = {
            "installed": False,
            "reason": (
                f"disabled by default: set {_ENV}=1 (measurement mode, syncs the device once "
                "per MoE call - not for performance runs)"
            ),
            **env,
        }
        return dict(_REPORT)

    cls = target
    if cls is None:
        from . import compat  # local import: the bridge may name upstream, never import eagerly

        symbol = "AscendUnquantizedFusedMoEMethod"
        cls = compat.resolve(symbol)
        if cls is None:
            tried = compat.where(symbol)
            _REPORT = {"installed": False,
                       "reason": f"vendor MoE method unavailable ({tried})",
                       **env}
            return dict(_REPORT)
    orig = getattr(cls, "apply", None)
    if not callable(orig):
        _REPORT = {"installed": False,
                   "reason": f"{getattr(cls, '__name__', cls)!r} has no callable apply",
                   **env}
        return dict(_REPORT)
    if getattr(orig, "__tileinfer_moe_expert_hit__", False):
        _INSTALLED = True
        _REPORT = {"installed": True, "reason": "already installed", **env}
        return dict(_REPORT)

    try:
        wrapped = _make_wrapper(orig)
        setattr(cls, "apply", wrapped)
    except Exception as exc:  # noqa: BLE001 - a failed patch leaves the vendor method intact
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return dict(_REPORT)

    _TARGET = cls
    _ORIGINAL = orig
    _INSTALLED = True
    MEH.configure(True)
    if env.get("manifest"):
        _MANIFEST_ARMED = True
        _install_manifest_dump()
    _REPORT = {"installed": True, "reason": "ok", **env,
               "target": f"{getattr(cls, '__module__', '?')}:"
                         f"{getattr(cls, '__name__', '?')}.apply"}
    try:  # the counters must land in the metrics dump, not only in process state
        from . import metrics as _metrics

        _metrics.record_moe_expert_hit(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return dict(_REPORT)


def uninstall() -> None:
    """Put the original method back and stand down (the counters stay as evidence)."""
    global _INSTALLED, _TARGET, _ORIGINAL, _REPORT, _MANIFEST_ARMED
    if _TARGET is not None and _ORIGINAL is not None:
        try:
            setattr(_TARGET, "apply", _ORIGINAL)
        except Exception:  # noqa: BLE001
            pass
    MEH.configure(False)
    _MANIFEST_ARMED = False
    _TARGET = None
    _ORIGINAL = None
    _INSTALLED = False
    _REPORT = {"installed": False, "reason": "uninstalled"}


def metrics() -> Dict[str, Any]:
    """The metrics-dump block (``tileinfer.bridge.metrics`` calls this on every snapshot)."""
    return {
        "installed": _INSTALLED,
        "install": dict(_REPORT),
        "call_counters": dict(_CALL_COUNTERS),
        **MEH.snapshot(),
    }


def state() -> Dict[str, Any]:
    """Self-report block: requested vs installed, plus the counts when they exist."""
    stats = MEH.snapshot()
    if _INSTALLED:
        reason = (
            MEH.summary_line(stats)
            + " (measurement only: 1 device sync per MoE call; not for performance runs)"
        )
    else:
        reason = str(
            _REPORT.get("reason")
            or f"disabled by default: set {_ENV}=1 (measurement mode, syncs the device once "
               "per MoE call - not for performance runs)"
        )
    return {
        "installed": _INSTALLED,
        "enabled": _ENABLED,
        "env": _ENV,
        "reason": reason,
        **stats,
        "call_counters": dict(_CALL_COUNTERS),
        "manifest": {"armed": _MANIFEST_ARMED, "every": _MANIFEST_EVERY},
    }


def reset_for_tests() -> None:
    """Restore the default (closed) state."""
    global _ENABLED, _INSTALLED, _TARGET, _ORIGINAL, _REPORT
    global _MANIFEST_ARMED, _MANIFEST_DUMPED, _MANIFEST_EVERY, _SIGTERM_PREV
    if _TARGET is not None and _ORIGINAL is not None:
        try:
            setattr(_TARGET, "apply", _ORIGINAL)
        except Exception:  # noqa: BLE001
            pass
    _ENABLED = False
    _INSTALLED = False
    _TARGET = None
    _ORIGINAL = None
    _REPORT = {}
    _MANIFEST_ARMED = False
    _MANIFEST_DUMPED = False
    _MANIFEST_EVERY = 0
    _SIGTERM_PREV = None
    _CALL_COUNTERS.update({"calls": 0, "skipped_capture": 0, "skipped_no_ids": 0, "errors": 0})
    MEH.reset_for_tests()
    try:  # drop the metrics block too, so a closed process publishes no census at all
        from . import metrics as _metrics

        _metrics.record_moe_expert_hit(None)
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
