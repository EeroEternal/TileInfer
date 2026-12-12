"""Per-step host-CPU vs device-span probe (measurement only, default off).

The question
------------
``wk.exec`` in :mod:`tileinfer.bridge.qwen4_step_timeline` is a ``perf_counter_ns`` bracket
around ``NPUModelRunner.execute_model``.  A wall-clock bracket cannot say whether the worker
spent that wall time *computing* or *blocked on the device*, so "4.5-5.9 ms of host time in a
9.4-11.1 ms step" is ambiguous by construction.  This probe resolves it without a profiler:

* **host CPU**: ``time.thread_time_ns()`` (``CLOCK_THREAD_CPUTIME_ID``) around the *same*
  segments.  Thread CPU time does not advance while the thread sits in a semaphore/ioctl
  waiting for the device, so ``cpu / wall`` is the discriminator: ~1 means the segment is
  host work, ~0 means the segment is a device (or lock) wait.
* **device span**: ``torch.npu.Event(enable_timing=True)`` pairs recorded on the worker's
  current stream at the same segment boundaries.  The elapsed pair is read **once per
  window**, after a single ``torch.npu.synchronize()`` that runs between the client's
  windows, so no per-step synchronisation is added to the measured steps.

Coverage per step: ``exec`` (the root, ``NPUModelRunner.execute_model``), ``gpu`` (the
``GPUModelRunner.execute_model`` body it calls), ``prep_inputs`` / ``prep_impl``,
``prepare_attn`` (``AscendMambaHybridModelState.prepare_attn``), ``replay``
(``ModelAclGraphManager.run_fullgraph``) and ``sample`` (``NPUModelRunner.sample_tokens``,
a separate root on the same thread).  ``rest`` is computed by subtraction in the analysis.

It is a probe, not a provider:

* **Default off**: with ``TILEINFER_EXEC_DECOMP`` unset nothing imports this module (the gate
  is in ``install.py``'s measurement block, before the ``TILEINFER_V3`` gate), no class is
  wrapped, and no clock is read.
* **Read-only**: it returns exactly what the original returned and re-raises exactly what the
  original raised; no argument, tensor or attribute is changed.  Disable with
  ``TILEINFER_DISABLE_EXEC_DECOMP=1``.
* **Fail-open**: a missing module/class/method costs that one label and is reported in
  ``state()``; a device-event failure downgrades the probe to host-only (``dev=False``) rather
  than raising.
* **Overhead**: ~8 clock reads per step (cheap syscalls) plus 6 event records.  The run keeps
  a ``TILEINFER_EXEC_DECOMP_DEV=0`` arm available to price the event records.

Output: ``<dir>/exec_decomp.<pid>.jsonl``; one ``{"k":"step"}`` line per step with the wall
and CPU nanoseconds of each segment and the device-span microseconds of ``exec``/``attn``/
``replay`` (when device events are on), plus a ``{"k":"meta"}`` line.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

ENV = "TILEINFER_EXEC_DECOMP"
DEV_ENV = "TILEINFER_EXEC_DECOMP_DEV"
DISABLE_ENV = "TILEINFER_DISABLE_EXEC_DECOMP"
GAP_NS = 100_000_000  # a gap this long between two steps is a window boundary

_TRUE = {"1", "true", "yes", "on", "on"}
_FALSE = {"0", "false", "off", "no"}

_state: Dict[str, Any] = {
    "installed": False,
    "reason": "",
    "path": "",
    "bound": [],
    "missing": [],
    "dev": False,
    "steps": 0,
    "windows": 0,
}

#: label -> (module, class, method, root, device-events)
TARGETS: Tuple[Tuple[str, str, str, str, bool, bool], ...] = (
    ("exec", "vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "execute_model", True, True),
    ("gpu", "vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "execute_model", False, False),
    ("prep_inputs", "vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "prepare_inputs",
     False, False),
    ("prep_impl", "vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "_prepare_inputs_impl",
     False, False),
    ("prepare_attn", "vllm_ascend.worker.v2.model_states.mamba_hybrid",
     "AscendMambaHybridModelState", "prepare_attn", False, True),
    ("replay", "vllm_ascend.worker.v2.aclgraph_utils", "ModelAclGraphManager", "run_fullgraph",
     False, True),
    ("sample", "vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "sample_tokens", True,
     False),
)

_tl = threading.local()
_pending: List[Dict[str, Any]] = []
_free_events: List[Any] = []
_dev_ok = False
_sink_fh: Optional[Any] = None
_last_step_t = 0


def requested() -> bool:
    """Whether the probe was asked for.  Reads the environment only."""
    if os.environ.get(DISABLE_ENV, "").strip().lower() in _TRUE:
        return False
    return bool(os.environ.get(ENV, "").strip())


def _event() -> Optional[Any]:
    """Record a timing event on the current stream, or ``None`` when device events are off."""
    if not _dev_ok:
        return None
    try:
        import torch

        if torch.npu.is_current_stream_capturing():
            return None
        ev = _free_events.pop() if _free_events else torch.npu.Event(enable_timing=True)
        ev.record()
        return ev
    except Exception:
        _state["dev_fail"] = _state.get("dev_fail", 0) + 1
        return None


def _is_graph_capture() -> bool:
    try:
        import torch

        return bool(torch.npu.is_current_stream_capturing())
    except Exception:
        return False


def _skip_step(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> bool:
    """Capture, profiling and dummy runs are not decode steps: measure nothing."""
    def arg(name: str, pos: int, default: Any = False) -> Any:
        if name in kwargs:
            return kwargs[name]
        # args[0] is self, args[1] scheduler_output, args[2] intermediate_tensors
        return args[pos] if len(args) > pos else default

    return bool(arg("dummy_run", 3) or arg("is_profile", 5))


def _new_record(label: str) -> Dict[str, Any]:
    return {"k": "step", "root": label, "t": time.perf_counter_ns(), "seg": {}, "dev": {}}


def _wrap(cls: type, method: str, label: str, *, root: bool, dev: bool,
          emit: Callable[[Dict[str, Any]], None]) -> bool:
    orig = getattr(cls, method, None)
    if not callable(orig):
        return False
    if getattr(orig, "__tileinfer_exec_decomp__", False):
        return True

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        cur = getattr(_tl, "cur", None)
        if root and cur is None:
            if _skip_step(args, kwargs) or _is_graph_capture():
                return orig(*args, **kwargs)
            rec = _new_record(label)
            _tl.cur = rec
            t0 = rec["t"]
            c0 = time.thread_time_ns()
            ev0 = _event() if dev else None
            try:
                return orig(*args, **kwargs)
            finally:
                ev1 = _event() if dev else None
                rec["wall"] = time.perf_counter_ns() - t0
                rec["cpu"] = time.thread_time_ns() - c0
                if ev0 is not None and ev1 is not None:
                    rec["dev"][label] = [ev0, ev1]
                _tl.cur = None
                emit(rec)
                _maybe_rotate(rec["t"])
        if cur is None:
            # an orphan child (called outside a step): pass through unmeasured
            return orig(*args, **kwargs)
        t0 = time.perf_counter_ns()
        c0 = time.thread_time_ns()
        ev0 = _event() if dev else None
        try:
            return orig(*args, **kwargs)
        finally:
            ev1 = _event() if dev else None
            seg = cur["seg"].setdefault(label, [0, 0])
            seg[0] += time.perf_counter_ns() - t0
            seg[1] += time.thread_time_ns() - c0
            if ev0 is not None and ev1 is not None:
                # keep the last pair; these labels fire once per step on this stack
                cur["dev"][label] = [ev0, ev1]

    wrapper.__tileinfer_exec_decomp__ = True  # type: ignore[attr-defined]
    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    try:
        import functools

        functools.update_wrapper(wrapper, orig)
    except Exception:
        pass
    setattr(cls, method, wrapper)
    return True


def _maybe_rotate(step_t: int) -> None:
    """Flush when a new window starts (the previous flush left ``_last_step_t`` alone)."""
    global _last_step_t
    if _last_step_t and step_t - _last_step_t > GAP_NS:
        _flush()
    _last_step_t = step_t


def _device_spans(rec: Dict[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, pair in rec.get("dev", {}).items():
        try:
            ev0, ev1 = pair
            out[name] = round(float(ev0.elapsed_time(ev1)) * 1000.0, 3)  # ms -> us
        except Exception:
            pass
    return out


def _flush() -> None:
    global _pending
    if not _pending:
        return
    if _dev_ok:
        try:
            import torch

            torch.npu.synchronize()  # once per window, between requests
        except Exception:
            pass
    lines: List[str] = []
    for rec in _pending:
        dev = _device_spans(rec)
        for pair in rec.get("dev", {}).values():
            for ev in pair:
                _free_events.append(ev)
        rec.pop("dev", None)
        rec["dev_us"] = dev
        rec["w"] = _state["windows"]
        try:
            lines.append(json.dumps(rec, separators=(",", ":")))
        except Exception:
            pass
    _state["windows"] += 1
    _state["steps"] += len(lines)
    _pending = []
    if _sink_fh is not None and lines:
        try:
            _sink_fh.write("\n".join(lines) + "\n")
            _sink_fh.flush()
        except Exception:
            pass


def _finish() -> None:
    _flush()
    if _sink_fh is not None:
        try:
            _sink_fh.flush()
            _sink_fh.close()
        except Exception:
            pass


def install() -> Dict[str, Any]:
    """Arm the probe when ``TILEINFER_EXEC_DECOMP`` names an output directory."""
    global _sink_fh, _dev_ok
    if _state["installed"]:
        return dict(_state)
    if os.environ.get(DISABLE_ENV, "").strip().lower() in _TRUE:
        _state["reason"] = "disabled by %s" % DISABLE_ENV
        return dict(_state)
    out_dir = os.environ.get(ENV, "").strip()
    if not out_dir:
        _state["reason"] = "disabled (%s unset)" % ENV
        return dict(_state)
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception as exc:  # noqa: BLE001
        _state["reason"] = "cannot create %r: %s" % (out_dir, exc)
        return dict(_state)

    path = os.path.join(out_dir, "exec_decomp.%d.jsonl" % os.getpid())
    try:
        _sink_fh = open(path, "a", buffering=1 << 20, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        _state["reason"] = "cannot open %r: %s" % (path, exc)
        return dict(_state)

    enabled_dev = os.environ.get(DEV_ENV, "1").strip().lower() not in _FALSE
    if enabled_dev:
        try:
            import torch  # noqa: F401
            import torch_npu  # noqa: F401

            try:
                # The device may not be selected yet at plugin-install time; a lazy Event is
                # fine.  If recording fails later the counter in state() says so.
                torch.npu.Event(enable_timing=True)
            except Exception:
                pass
            _dev_ok = True
        except Exception:
            _dev_ok = False
    bound: List[str] = []
    missing: List[str] = []
    for label, mod_name, cls_name, method, root, dev in TARGETS:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
        except Exception:
            missing.append("%s:%s.%s" % (mod_name, cls_name, method))
            continue
        try:
            ok = _wrap(cls, method, label, root=root, dev=dev and _dev_ok, emit=_emit)
        except Exception:
            ok = False
        (bound if ok else missing).append(label if ok else
                                          "%s:%s.%s" % (mod_name, cls_name, method))

    try:
        with open("/proc/self/cmdline", "rb") as fh:
            argv = [p.decode("utf-8", "replace") for p in fh.read().split(b"\0") if p][:4]
    except Exception:
        argv = []
    _sink_fh.write(
        json.dumps({"k": "meta", "p": os.getpid(), "ppid": os.getppid(), "argv": argv,
                    "dev": _dev_ok, "bound": bound, "missing": missing,
                    "t": time.perf_counter_ns()}, separators=(",", ":")) + "\n"
    )
    _state.update(installed=True, path=path, bound=bound, missing=missing, dev=_dev_ok,
                  reason="wrote %s (%d/%d bound, dev=%s)"
                         % (path, len(bound), len(bound) + len(missing), _dev_ok))
    atexit.register(_finish)
    return dict(_state)


def _emit(rec: Dict[str, Any]) -> None:
    _pending.append(rec)


def state() -> Dict[str, Any]:
    return dict(_state)


__all__ = ["install", "state", "requested", "TARGETS", "ENV", "DEV_ENV", "DISABLE_ENV"]
