"""Opt-in phase timing for the serving process.

This is the engine-free observation primitive the optimization loop uses.  It answers
"where did the time go" without teaching a model name to the bridge:

* ``TILEINFER_PHASE_TIMING`` selects the clock: ``host`` (enqueue time), ``device`` (NPU
  event time), ``both``, or off (unset / ``0``).
* ``TILEINFER_PHASE_PATH`` is the JSON output path (default ``/tmp/tileinfer-phase.json``).
* ``SIGUSR2`` dumps the current window and then resets it, so a harness can warm up,
  reset, and measure a clean interval without restarting the server.  This is the reliable
  path for EngineCore, which can exit without running ``atexit`` hooks.
* An ``atexit`` hook also writes the report for ordinary Python processes.  A process that
  recorded nothing writes nothing.

The names are capability/step names (``moe.gmm_down``, ``mamba2.state_update``,
``step.decode``), not model names.  A model-specific profile is just a set of scopes; the
observation layer stays reusable.

Device events are deliberately *not* resolved inside the timed block: ``elapsed_time``
synchronises the stream and would serialise the very pipeline being measured.  They are
resolved once at :func:`report`.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

__all__ = [
    "enabled",
    "device_enabled",
    "configure",
    "phase",
    "timed",
    "timed_fn",
    "record",
    "count_step",
    "steps_counted",
    "report",
    "reset",
    "dump",
]

_MODE = os.environ.get("TILEINFER_PHASE_TIMING", "").strip().lower()
_HOST_ON = _MODE in {"1", "true", "yes", "on", "host", "device", "both"}
_DEVICE_ON = _MODE in {"device", "both"}
_DEVICE_MAX = 200_000

_LOCK = threading.Lock()
_HOST_TOTALS: Dict[str, float] = {}
_HOST_COUNTS: Dict[str, int] = {}
_DEVICE: List[Tuple[str, Any, Any]] = []
_DEVICE_DROPPED = 0
_STEPS: Dict[str, int] = {"decode": 0, "prefill": 0}
_PATH: Optional[str] = None
_STARTED = time.time()
_HOOKED = False
_DUMP_EVENT = threading.Event()
_DUMP_LOCK = threading.Lock()
_DUMP_THREAD: Optional[threading.Thread] = None


def enabled() -> bool:
    """Whether host timing is on."""
    return _HOST_ON


def device_enabled() -> bool:
    """Whether NPU event timing is on."""
    return _DEVICE_ON


def _new_event() -> Any:
    """A timing event, or ``None`` on a CPU-only build.

    A failure switches device mode off for this process; a diagnostic must never make a
    serving process fail.
    """
    global _DEVICE_ON
    try:
        import torch  # noqa: PLC0415 - only needed when this path is enabled

        return torch.npu.Event(enable_timing=True)
    except Exception:  # noqa: BLE001 - no torch.npu / no device
        _DEVICE_ON = False
        return None


def record(name: str, seconds: float) -> None:
    """Add one host duration to ``name``."""
    if not _HOST_ON:
        return
    with _LOCK:
        _HOST_TOTALS[name] = _HOST_TOTALS.get(name, 0.0) + seconds
        _HOST_COUNTS[name] = _HOST_COUNTS.get(name, 0) + 1


def count_step(kind: str) -> None:
    """Count one engine step (``decode`` or ``prefill``); constant-time."""
    if not _HOST_ON:
        return
    with _LOCK:
        _STEPS[kind] = _STEPS.get(kind, 0) + 1


def steps_counted(kind: str) -> int:
    """Read a step counter without resolving device events."""
    with _LOCK:
        return _STEPS.get(kind, 0)


class phase:
    """Host clock only: ``with phase("name"):`` (no-op when disabled)."""

    __slots__ = ("_name", "_start")

    def __init__(self, name: str) -> None:
        self._name = name
        self._start = 0.0

    def __enter__(self) -> "phase":
        if _HOST_ON:
            self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        if _HOST_ON:
            record(self._name, time.perf_counter() - self._start)


class timed:
    """Host clock plus, when enabled, one device event pair for the same block."""

    __slots__ = ("_name", "_host_start", "_start_event", "_end_event")

    def __init__(self, name: str) -> None:
        self._name = name
        self._host_start = 0.0
        self._start_event = None
        self._end_event = None

    def __enter__(self) -> "timed":
        if _HOST_ON:
            self._host_start = time.perf_counter()
        if _DEVICE_ON:
            self._start_event = _new_event()
            if self._start_event is not None:
                self._start_event.record()
        return self

    def __exit__(self, *exc_info: object) -> None:
        global _DEVICE_DROPPED
        if _HOST_ON:
            record(self._name, time.perf_counter() - self._host_start)
        if _DEVICE_ON and self._start_event is not None:
            self._end_event = _new_event()
            if self._end_event is None:
                return
            self._end_event.record()
            with _LOCK:
                if len(_DEVICE) < _DEVICE_MAX:
                    _DEVICE.append((self._name, self._start_event, self._end_event))
                else:
                    _DEVICE_DROPPED += 1


def timed_fn(name: str):
    """Decorator form of :class:`timed`, with zero allocation when timing is off."""

    def decorate(fn):
        import functools

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if not _HOST_ON and not _DEVICE_ON:
                return fn(*args, **kwargs)
            with timed(name):
                return fn(*args, **kwargs)

        return wrapper

    return decorate


def _reset_locked() -> None:
    global _DEVICE_DROPPED
    _HOST_TOTALS.clear()
    _HOST_COUNTS.clear()
    _DEVICE.clear()
    _DEVICE_DROPPED = 0
    for key in _STEPS:
        _STEPS[key] = 0


def reset() -> None:
    """Forget the current window (used by ``SIGUSR2`` and tests)."""
    with _LOCK:
        _reset_locked()
    # The companion window must start at the same boundary; otherwise its first
    # report mixes warm-up tokens with the measured interval.
    try:
        from . import inference  # noqa: PLC0415

        inference.reset()
    except Exception:
        pass


def _device_totals() -> Tuple[Dict[str, Dict[str, float]], int]:
    """Resolve queued event pairs once; returns ``name -> stats`` in milliseconds."""
    if not _DEVICE_ON:
        return {}, 0
    with _LOCK:
        samples = list(_DEVICE)
        dropped = _DEVICE_DROPPED
    if not samples:
        return {}, dropped
    try:
        import torch  # noqa: PLC0415

        torch.npu.synchronize()
    except Exception:  # pragma: no cover - CPU-only fallback
        return {}, dropped

    durations: Dict[str, List[float]] = {}
    for name, start, end in samples:
        try:
            durations.setdefault(name, []).append(float(start.elapsed_time(end)))
        except Exception:  # pragma: no cover - an event that never completed
            continue
    out: Dict[str, Dict[str, float]] = {}
    for name, values in durations.items():
        values.sort()
        n = len(values)
        out[name] = {
            "calls": n,
            "total_ms": round(sum(values), 3),
            "mean_ms": round(sum(values) / n, 3) if n else 0.0,
            "p50_ms": round(values[n // 2], 3) if n else 0.0,
            "max_ms": round(values[-1], 3) if n else 0.0,
        }
    return out, dropped


def report() -> Dict[str, Any]:
    """A JSON-serialisable snapshot; resolves device events exactly once."""
    with _LOCK:
        host_totals = dict(_HOST_TOTALS)
        host_counts = dict(_HOST_COUNTS)
        steps = dict(_STEPS)
        dropped = _DEVICE_DROPPED
    device, dropped = _device_totals()
    host = {
        name: {
            "calls": host_counts[name],
            "total_ms": round(total * 1000.0, 3),
            "mean_ms": round(total * 1000.0 / host_counts[name], 3),
        }
        for name, total in host_totals.items()
    }
    try:
        from . import inference  # noqa: PLC0415 - optional companion module

        inference_snapshot = inference.snapshot()
        inference_snapshot["pid"] = os.getpid()
    except Exception:  # noqa: BLE001 - timing must not depend on the metric schema
        inference_snapshot = None
    try:
        from . import moestats  # noqa: PLC0415

        moe_snapshot = moestats.snapshot() if moestats.enabled() else None
    except Exception:  # noqa: BLE001
        moe_snapshot = None
    return {
        "pid": os.getpid(),
        "mode": _MODE or "off",
        "host_enabled": _HOST_ON,
        "device_enabled": _DEVICE_ON,
        "started_at": _STARTED,
        "uptime_s": round(time.time() - _STARTED, 3),
        "steps": steps,
        "host": host,
        "device": device,
        "device_dropped": dropped,
        "inference": inference_snapshot,
        "moe": moe_snapshot,
    }


def dump(path: Optional[str] = None, *, force: bool = False) -> Optional[str]:
    """Write the report atomically; a process with no samples writes nothing."""
    target = path or _PATH
    if not target:
        return None
    snap = report()
    if (
        not force
        and not snap["device"]
        and not snap["host"]
        and not snap["steps"]["decode"]
        and not snap["steps"]["prefill"]
    ):
        return None
    tmp = f"{target}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(snap, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        os.replace(tmp, target)
        return target
    except Exception:
        try:
            os.unlink(tmp)
        except Exception:
            pass
        return None


def _dumper() -> None:  # pragma: no cover - background thread
    """Write the window and start a fresh one when a dump is requested.

    The signal handler only sets an event: resolving NPU events synchronises the stream, and
    doing that inside a signal handler can land in the middle of a device call.  A daemon
    thread does the sync, so the serving thread is never re-entered.
    """
    while True:
        _DUMP_EVENT.wait()
        _DUMP_EVENT.clear()
        try:
            with _DUMP_LOCK:
                dump(force=True)
                reset()
        except Exception:
            # A diagnostic must not kill the serving process.
            pass


def configure(path: Optional[str] = None) -> None:
    """Enable the output path and the ``SIGUSR2`` snapshot/reset hook.  Never raises.

    ``SIGUSR2`` means "write the current window, then reset it".  A harness sends it after
    warm-up (discarding warm-up) and again after a measured scenario (capturing it), without
    restarting the server.  The write happens on a daemon thread; the signal handler is just
    an event set.
    """
    global _PATH, _HOOKED, _DUMP_THREAD
    if path:
        _PATH = path
    if _HOOKED:
        return
    _HOOKED = True

    def _on_usr2(_signum, _frame):  # pragma: no cover - signal path
        _DUMP_EVENT.set()

    try:
        signal.signal(signal.SIGUSR2, _on_usr2)
    except Exception:
        pass
    if _DUMP_THREAD is None:
        _DUMP_THREAD = threading.Thread(target=_dumper, name="tileinfer-phase-dump", daemon=True)
        _DUMP_THREAD.start()
    atexit.register(dump)
