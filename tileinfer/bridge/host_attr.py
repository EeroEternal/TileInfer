"""Installation half of the host-attribution probe (``TILEINFER_HOST_ATTR``).

The question
------------
The decode step is host-bound in the eager segment: 5.420 ms host busy out of a 6.470 ms
segment (83.8%), while the step-prep fusion removed 213 launches and bought only 238 us
end-to-end.  "Which Python/ATen function owns that time" is not answerable from the device
trace, and the previous attempt (eleven MoE entry points) answered a different question.
This module installs one instrument that ranks host functions by own time and publishes the
ranking; it changes nothing about what runs.

Where it hooks, and why that is exactly once per step
----------------------------------------------------
``NPUModelRunner.execute_model``.  The bridge already wraps it at
``tileinfer/bridge/seams.py:95-110`` (the ``timed_execute`` closure), installed by
``_maybe_hook_npu_step()`` (``seams.py:72``) from the per-step counter that runs at the first
scheduler step (``seams.py:128``, reached from the ``GPUModelRunner.execute_model`` hook at
``seams.py:266`` and the ``Scheduler.schedule`` hook at ``seams.py:325``); the probe binds at
``seams.py:117`` (and at ``seams.py:283`` for the non-NPU stack).  The worker calls
``execute_model`` exactly once per engine step; the same pass wraps ``sample_tokens``, which
is the step's other half on vLLM 0.23 (``vllm_ascend/worker/model_runner_v1.py:2404``), so the
profile window covers the sampler too instead of stopping before it.  ``sample_tokens`` is
optional: on a runner whose ``execute_model`` contains sampling, the window closes at the end
of ``execute_model``.

Switches
--------
=========================================  ================================================
``TILEINFER_HOST_ATTR=1``                   opt in.  **Default off**: when it is absent the
                                            module imports nothing and patches nothing - not
                                            one wrapper object and not one counter.
``TILEINFER_DISABLE_HOST_ATTR=1``           explicit "do not install", wins over the above.
``TILEINFER_HOST_ATTR_EVERY=N``             profile 1 step out of N (default 50; a value < 1
                                            falls back to 50 and the report says which value
                                            is in force).
``TILEINFER_HOST_ATTR_MANIFEST=0``          suppress the manifest line (it is **on** whenever
                                            the probe is on: the data is the point).
``TILEINFER_HOST_ATTR_SIZES=0``             stop wrapping ``torch.zeros`` / ``torch.arange``
                                            inside the sampled step (the wrappers are **on** by
                                            default: they are how a builtin row gets an
                                            allocation size).
=========================================  ================================================

Output
------
* the metrics dump gets a ``host_attr`` block (counters + the last sample's top 20) whose
  ``last`` also carries ``top_by_calls`` (top 30 by call count), ``call_share`` (how much of
  ``python_calls`` that covers) and ``by_prefix`` (calls/time grouped by owning package);
* every builtin row carries ``callers`` (the slowest 3 ``file:line in func`` that called it),
  and the sample carries ``alloc_sites`` (first 4 distinct ``torch.zeros``/``arange`` call
  sites, 8 rows max) - the size of an allocation is what the ranking could not say before;
* one ``TILEINFER_HOST_ATTR_MANIFEST {...}`` JSON line goes to stderr after every sample and
  once at exit (``atexit`` **and** ``SIGTERM``, chained to the previous handler: the usual
  teardown is ``kill -TERM``, which does not run ``atexit``);
* the one-line self-report gets a ``host_attr`` column.

What "installed" means here
---------------------------
The runner class does not exist yet when the plugin installs, and importing vllm-ascend that
early causes a circular import (the reason ``_maybe_hook_npu_step`` is lazy).  So ``install()``
**arms** the probe and the wrapper is bound by the first per-step hook.  ``installed=True``
therefore means "armed and scheduled to bind"; the evidence that it actually bound is
``wrapped`` (class methods named) and ``samples > 0`` in the same state/manifest.  A run with
``wrapped=0, samples=0`` is a failed probe, not a cheap one.

The overhead caveat (contract, repeated in the manifest)
--------------------------------------------------------
``cProfile`` costs roughly 1 us per Python function call, so the sampled step is slower than
its neighbours and the numbers rank functions / give shares only.  They are **not** absolute
latency and must not be quoted as such.  The probe adds no device synchronisation, no
``torch_npu.synchronize`` and no tensor read while sampling.
"""

from __future__ import annotations

import atexit
import functools
import json
import os
import signal
import sys
import threading
from typing import Any, Dict, List, Optional, Tuple

from ..observ import host_attr as HA

ENABLE_ENV = HA.ENABLE_ENV
DISABLE_ENV = HA.DISABLE_ENV
EVERY_ENV = HA.EVERY_ENV
MANIFEST_ENV = HA.MANIFEST_ENV
SIZES_ENV = HA.SIZES_ENV
SEAM = HA.SEAM
CAVEAT = HA.CAVEAT
MANIFEST_PREFIX = "TILEINFER_HOST_ATTR_MANIFEST"

_TRUTHY = {"1", "true", "yes", "on"}
_DISABLING = {"0", "false", "off", "no"}

_ARMED = False
_INSTALLED = False
_REPORT: Dict[str, Any] = {}
_PATCHED: List[Tuple[Any, str, Any]] = []
_WRAPPED: List[str] = []
_MANIFEST_ARMED = False
_MANIFEST_DUMPED = False
_SIGTERM_PREV: Any = None


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _falsy(name: str) -> bool:
    """Explicitly turned off.  Unset means "default", which is *on* for the manifest."""
    return os.environ.get(name, "").strip().lower() in _DISABLING


def configure_from_env() -> Dict[str, Any]:
    """Read the switches **once**, at install time.  Never raises."""
    enabled = _truthy(ENABLE_ENV)
    disabled = _truthy(DISABLE_ENV)
    if disabled:
        enabled = False
    try:
        every = int(os.environ.get(EVERY_ENV, str(HA.DEFAULT_EVERY)) or HA.DEFAULT_EVERY)
    except ValueError:
        every = HA.DEFAULT_EVERY
    if every < 1:
        every = HA.DEFAULT_EVERY
    # The manifest is on whenever the probe is on; only an explicit 0 turns it off.
    manifest = enabled and not _falsy(MANIFEST_ENV)
    return {
        "enabled": enabled,
        "disabled_by": DISABLE_ENV if disabled else "",
        "every": every,
        "top_n": HA.TOP_N,
        "manifest": bool(manifest),
    }


def _publish() -> None:
    """Push the current view into the metrics dump.  Never raises."""
    try:
        from . import metrics as metrics_mod

        metrics_mod.record_host_attr(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass


def _publish_none() -> None:
    """Drop the block: a probe that is off publishes nothing at all."""
    try:
        from . import metrics as metrics_mod

        metrics_mod.record_host_attr(None)
    except Exception:  # noqa: BLE001 - a diagnostic must not raise
        pass


def metrics() -> Dict[str, Any]:
    """The metrics-dump block (``tileinfer.bridge.metrics`` calls this on every snapshot)."""
    snapshot = HA.RECORDER.snapshot()
    return {
        "installed": _INSTALLED,
        "armed": _ARMED,
        "wrapped": list(_WRAPPED),
        "every": snapshot["every"],
        "steps_seen": snapshot["steps_seen"],
        "samples": snapshot["samples"],
        "errors": snapshot["errors"],
        "sizes": snapshot["sizes"],
        "sizes_errors": snapshot["sizes_errors"],
        "caveat": CAVEAT,
        "last": snapshot["last"],
        "history": snapshot["history"],
    }


# --------------------------------------------------------------------------------- install
def _wrap_execute(original: Any, *, split: bool) -> Any:
    """Start (or skip) the profile window for one step; never changes the call itself."""

    @functools.wraps(original)
    def execute_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        scheduler_output = args[0] if args else kwargs.get("scheduler_output")
        started = HA.RECORDER.begin(scheduler_output)
        try:
            return original(self, *args, **kwargs)
        except BaseException:
            if started and split:
                # The sampler half will not run after a raise, so close here instead of leaving
                # the profiler on until the next sampled step (which could be N steps away).
                HA.RECORDER.close_open("execute_model_raised")
            raise
        finally:
            # ``leave`` always clears the re-entrancy depth; it only closes the window on a
            # runner whose ``execute_model`` already contains sampling.
            HA.RECORDER.leave(close=not split)

    execute_model.__tileinfer_host_attr__ = "begin"  # type: ignore[attr-defined]
    return execute_model


def _wrap_sample_tokens(original: Any) -> Any:
    """Close the window after the sampler half of the step."""

    @functools.wraps(original)
    def sample_tokens(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(self, *args, **kwargs)
        finally:
            HA.RECORDER.end()

    sample_tokens.__tileinfer_host_attr__ = "end"  # type: ignore[attr-defined]
    return sample_tokens


def install_runner(cls: Any) -> Dict[str, Any]:
    """Bind the probe to one runner class.  Off unless armed; idempotent; never raises.

    Called from the bridge's existing lazy per-step hook, which is the first moment the class
    is importable.  A class without ``execute_model`` is reported, not patched.
    """
    global _INSTALLED, _REPORT
    if not _ARMED:
        return {"installed": False, "reason": f"probe not armed (set {ENABLE_ENV}=1)"}
    if cls is None:
        return {"installed": False, "reason": "no runner class to wrap"}
    if getattr(cls, "_tileinfer_host_attr_runner", False):
        return {"installed": True, "reason": "already installed", "wrapped": list(_WRAPPED)}

    name = f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__name__', '?')}"
    wrapped: List[str] = []

    # R90: the class the lazy hook resolved was NOT the one the worker instantiates -- the
    # manifest reported ``wrapped ... on GPUModelRunner`` while ``steps_seen`` stayed 0, i.e. the
    # probe sat on an unused alias and every sample was lost.  A runner subclass that overrides
    # ``execute_model`` shadows the base attribute, so wrapping the base alone measures nothing.
    # Wrap the class *and* every loaded subclass that defines its own ``execute_model``; the
    # first sample proves which one was live (``steps_seen > 0``) and the rest stay inert.
    targets: List[Any] = [cls]
    try:
        stack = list(getattr(cls, "__subclasses__", lambda: [])())
        while stack:
            sub = stack.pop()
            stack.extend(getattr(sub, "__subclasses__", lambda: [])())
            if "execute_model" in getattr(sub, "__dict__", {}) and sub not in targets:
                targets.append(sub)
    except Exception:  # noqa: BLE001 - diagnostics must never break a step
        pass
    patched_before = len(_PATCHED)
    try:
        for target in targets:
            tname = f"{getattr(target, '__module__', '?')}.{getattr(target, '__name__', '?')}"
            if getattr(target, "_tileinfer_host_attr_runner", False):
                continue
            original = target.__dict__.get("execute_model", None)
            if not callable(original):
                # inherited: wrap the effective attribute only for the class we were handed
                if target is not cls:
                    continue
                original = getattr(cls, "execute_model", None)
            if not callable(original):
                continue
            split = callable(getattr(target, "sample_tokens", None))
            setattr(target, "execute_model", _wrap_execute(original, split=split))
            _PATCHED.append((target, "execute_model", original))
            wrapped.append(f"{tname}.execute_model")
            if split and "sample_tokens" in getattr(target, "__dict__", {}):
                original_sample = target.__dict__["sample_tokens"]
                setattr(target, "sample_tokens", _wrap_sample_tokens(original_sample))
                _PATCHED.append((target, "sample_tokens", original_sample))
                wrapped.append(f"{tname}.sample_tokens")
            target._tileinfer_host_attr_runner = True
        if not wrapped:
            return {"installed": False, "reason": f"{name} has no callable execute_model"}
    except Exception as exc:  # noqa: BLE001 - a read-only class must not fail the step
        # Roll back a half-applied class patch: a later install must not wrap ``execute_model``
        # a second time on top of the wrapper this attempt already installed.
        for owner, attr, previous in reversed(_PATCHED[patched_before:]):
            try:
                setattr(owner, attr, previous)
            except Exception:  # noqa: BLE001
                pass
        del _PATCHED[patched_before:]
        return {"installed": False, "reason": f"{type(exc).__name__}: {exc}"}

    _WRAPPED.extend(wrapped)
    _INSTALLED = True
    _REPORT = {
        **_REPORT,
        "installed": True,
        "reason": f"wrapped {len(wrapped)} entry point(s) on {name}",
        "wrapped": list(_WRAPPED),
        "split_step": bool(split),
    }
    return {"installed": True, "reason": _REPORT["reason"], "wrapped": list(_WRAPPED)}


def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Arm the probe (the wrapper binds at the first engine step).  Never raises."""
    global _ARMED, _INSTALLED, _REPORT, _MANIFEST_ARMED
    env = configure_from_env()
    if enabled is not None:
        env["enabled"] = bool(enabled)
        env["forced"] = True
        env["manifest"] = bool(env["enabled"] and env["manifest"])
    if not env["enabled"]:
        _restore_wrapped()
        HA.RECORDER.on_sample = None
        HA.RECORDER.reset()
        _ARMED = False
        _INSTALLED = False
        _MANIFEST_ARMED = False
        _REPORT = {
            "installed": False,
            "reason": (
                f"disabled by default: set {ENABLE_ENV}=1 (host-function attribution; "
                "cProfile cost ~1 us/call, ranking only)"
            ),
            **env,
        }
        _publish_none()
        return dict(_REPORT)

    if _ARMED:
        # The bring-up pass runs twice in a normal start (plugin install, then apply_plan).
        # Re-arming would reset the reason - which is the only place ``wrapped`` appears - and
        # register a second exit path for the manifest that is already armed.
        return {
            "installed": True,
            "reason": str(_REPORT.get("reason") or "already armed"),
            "wrapped": list(_WRAPPED),
            **env,
        }

    HA.RECORDER.configure(
        True,
        int(env["every"]),
        int(env["top_n"]),
        on_sample=(lambda: _write_manifest("sample")) if env["manifest"] else None,
    )
    # The wrapper's own frame is instrument, not workload; keep it out of the ranking.
    HA.RECORDER.frame_filter.ignore_file(__file__)
    _ARMED = True
    _INSTALLED = True
    _REPORT = {
        "installed": True,
        "reason": (
            f"armed; the runner wrapper binds at the first engine step (every={env['every']})"
        ),
        "wrapped": list(_WRAPPED),
        **env,
    }
    if env["manifest"]:
        _MANIFEST_ARMED = True
        _install_manifest_dump()
    _publish()
    return dict(_REPORT)


def _restore_wrapped() -> None:
    """Put every original method back and forget the bind evidence.  Never raises."""
    for owner, attr, original in reversed(_PATCHED):
        try:
            setattr(owner, attr, original)
        except Exception:  # noqa: BLE001
            pass
        try:
            if hasattr(owner, "_tileinfer_host_attr_runner"):
                delattr(owner, "_tileinfer_host_attr_runner")
        except Exception:  # noqa: BLE001
            pass
    _PATCHED.clear()
    _WRAPPED.clear()


def uninstall() -> None:
    """Put every original method back and stand down; the counters stay as evidence."""
    global _ARMED, _INSTALLED, _MANIFEST_ARMED
    _restore_wrapped()
    HA.RECORDER.on_sample = None
    HA.RECORDER.close_open("uninstall")
    HA.RECORDER.enabled = False
    _ARMED = False
    _INSTALLED = False
    _MANIFEST_ARMED = False
    _restore_sigterm()
    _REPORT = {"installed": False, "reason": "uninstalled"}
    _publish_none()


# ---------------------------------------------------------------------------------- manifest
def manifest_payload(kind: str = "exit") -> Dict[str, Any]:
    """The one JSON line's payload: switches, bind evidence, counters, top 20, caveat."""
    snapshot = HA.RECORDER.snapshot()
    last = snapshot.get("last") or {}
    return {
        "seam": SEAM,
        "kind": kind,
        "measurement_only": True,
        "device_syncs_per_sample": 0,
        "tensor_reads_per_sample": 0,
        "caveat": CAVEAT,
        "installed": _INSTALLED,
        "armed": _ARMED,
        "wrapped": list(_WRAPPED),
        "switches": {
            "enable": ENABLE_ENV,
            "disable": DISABLE_ENV,
            "every": EVERY_ENV,
            "manifest": MANIFEST_ENV,
            "sizes": SIZES_ENV,
        },
        "every": snapshot["every"],
        "sizes": snapshot["sizes"],
        "steps_seen": snapshot["steps_seen"],
        "samples": snapshot["samples"],
        "errors": snapshot["errors"],
        "open_window": snapshot["open"],
        "last": {
            "step": last.get("step"),
            "kind": last.get("kind"),
            "closed_by": last.get("closed_by"),
            "wall_ms": last.get("wall_ms"),
            "frames": last.get("frames"),
            "included_frames": last.get("included_frames"),
            "python_calls": last.get("python_calls"),
            "total_tottime_ms": last.get("total_tottime_ms"),
            "included_tottime_ms": last.get("included_tottime_ms"),
            "included_share": last.get("included_share"),
            "top": list(last.get("top") or []),
            # Frequency view: the tottime top 20 of a 4182-call step covers 9.7%, so the
            # optimisable target is only visible in this ranking (calibrated ~1.1 us/call).
            "top_by_calls": list(last.get("top_by_calls") or []),
            "calls_covered": last.get("calls_covered"),
            "call_share": last.get("call_share"),
            "by_prefix": list(last.get("by_prefix") or []),
            "alloc_sites": list(last.get("alloc_sites") or []),
        },
        "history": list(snapshot["history"]),
        "install": dict(_REPORT),
    }


def _write_manifest(kind: str = "exit") -> None:
    """Emit one manifest line to stderr; never raises, no-op when the manifest is not armed."""
    if not _MANIFEST_ARMED:
        return
    try:
        payload = manifest_payload(kind)
        sys.stderr.write(MANIFEST_PREFIX + " " + json.dumps(payload, sort_keys=True) + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - a diagnostic must not break serving
        pass


def _dump_manifest() -> None:
    """Write the exit manifest exactly once (``SIGTERM`` and ``atexit`` both land here)."""
    global _MANIFEST_DUMPED
    if _MANIFEST_DUMPED:
        return
    _MANIFEST_DUMPED = True
    _write_manifest("exit")


def _on_sigterm(signum: int, frame: Any) -> None:  # noqa: ANN001 - signal handler signature
    """Dump once, then chain to the previous disposition (the engine owns shutdown)."""
    _dump_manifest()
    previous = _SIGTERM_PREV
    if previous is signal.SIG_IGN:
        return
    if callable(previous):
        previous(signum, frame)
        return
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
    except Exception:  # noqa: BLE001 - a worker thread cannot install a handler
        pass


# ------------------------------------------------------------------------------------- state
def state() -> Dict[str, Any]:
    """Self-report block: what was asked for, whether it bound, and the last ranking."""
    snapshot = HA.RECORDER.snapshot()
    last = snapshot.get("last") or {}
    top = (last.get("top") or [{}])[0]
    if not _ARMED:
        reason = (
            f"disabled by default: set {ENABLE_ENV}=1 (host-function attribution, cProfile "
            "ranking only - not absolute latency)"
        )
    elif not _WRAPPED:
        reason = (
            f"armed; binds at the first engine step (every={snapshot['every']}, "
            f"manifest={'on' if _MANIFEST_ARMED else 'off'})"
        )
    else:
        reason = f"wrapped={len(_WRAPPED)}; every={snapshot['every']}; samples={snapshot['samples']}"
        if top.get("func"):
            reason += f"; top={top['func']} {float(top.get('share') or 0.0) * 100:.1f}%"
    return {
        "installed": _ARMED,
        "enabled": snapshot["enabled"],
        "env": ENABLE_ENV,
        "reason": reason,
        "every": snapshot["every"],
        "steps_seen": snapshot["steps_seen"],
        "samples": snapshot["samples"],
        "errors": snapshot["errors"],
        "wrapped": list(_WRAPPED),
        "caveat": CAVEAT,
        "last": snapshot["last"],
    }


def _restore_sigterm() -> None:
    """Give the process its previous ``SIGTERM`` disposition back.  Never raises."""
    global _SIGTERM_PREV
    previous = _SIGTERM_PREV
    _SIGTERM_PREV = None
    if previous is None:
        return
    try:
        if signal.getsignal(signal.SIGTERM) is _on_sigterm:
            signal.signal(signal.SIGTERM, previous)
    except Exception:  # noqa: BLE001 - off the main thread this is simply skipped
        pass


def reset_for_tests() -> None:
    """Restore the default (closed) state without touching the environment."""
    global _ARMED, _INSTALLED, _REPORT
    global _MANIFEST_ARMED, _MANIFEST_DUMPED
    _restore_wrapped()
    HA.RECORDER.on_sample = None
    HA.RECORDER.reset()
    _ARMED = False
    _INSTALLED = False
    _REPORT = {}
    _MANIFEST_ARMED = False
    _MANIFEST_DUMPED = False
    _restore_sigterm()
    _publish_none()


__all__ = [
    "CAVEAT",
    "ENABLE_ENV",
    "DISABLE_ENV",
    "EVERY_ENV",
    "MANIFEST_ENV",
    "MANIFEST_PREFIX",
    "SEAM",
    "SIZES_ENV",
    "configure_from_env",
    "install",
    "install_runner",
    "manifest_payload",
    "metrics",
    "reset_for_tests",
    "state",
    "uninstall",
]
