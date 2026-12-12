"""Read-only per-step host timeline probe (measurement only, default off).

Why this exists: the decode step boundary shows 5-46 ms of device idle whose device-side
signature is fixed (after `postprocess_mamba_fused`, before the next `Arange`), but the
device trace cannot say *which host code* is running while the device is empty: the
msprof `CANN_API` table only proves that the host issued no ACL call for tens of
milliseconds, and `op_summary` has no Python frames.  This hook writes that missing
timeline: one JSONL record per entry/exit of the handful of functions that make up a
step, in the worker *and* in EngineCore, plus every GC pause.

It is a probe, not a provider:

* **Read-only**: it only wraps functions with enter/exit timestamps
  (``time.perf_counter_ns`` + ``time.time_ns``).  No tensor is read, no device sync is
  added, no argument is changed, no object attribute is set on a vendor object.  The
  wrapper returns exactly what the original returned and re-raises exactly what the
  original raised (``finally`` only records).
* **Default off**: without ``TILEINFER_STEP_TIMELINE=<dir>`` nothing is imported by any
  other module and not a single class is wrapped.
* **Fail-open**: a missing module/class/method only costs that one label; the hook still
  reports what it did bind in ``state()`` so "asked for it but bound nothing" cannot look
  like "measured zero".
* **Clock**: every record carries both a monotonic ``perf_counter_ns`` stamp (relative
  ordering, immune to NTP) and a ``time_ns`` wall stamp, so the file can be aligned with
  the profiler's epoch-ns device tables without assuming an offset.
* **Overhead**: two clock reads and one line per event, ~0.3 us/event.  A step produces
  ~40 events, i.e. ~15 us/step, which is below the measurement's own noise floor.

File: ``<dir>/step_timeline.<pid>.jsonl``.  Lines are flushed every
``TILEINFER_STEP_TIMELINE_FLUSH`` events (default 64) and at exit.
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

ENV = "TILEINFER_STEP_TIMELINE"
FLUSH_ENV = "TILEINFER_STEP_TIMELINE_FLUSH"
DISABLE_ENV = "TILEINFER_DISABLE_STEP_TIMELINE"

_TRUE = {"1", "true", "yes", "on"}

#: (module, class, method, label).  Resolved by attribute walk so a vendor rename costs one
#: label rather than the whole probe.  Order matters only for the self-report.
TARGETS: Tuple[Tuple[str, str, str, str], ...] = (
    # --- EngineCore (scheduler side) ---------------------------------------------------
    ("vllm.v1.engine.core", "EngineCore", "step_with_batch_queue", "core.step_batchq"),
    ("vllm.v1.engine.core", "EngineCore", "step", "core.step"),
    ("vllm.v1.engine.core", "EngineCoreProc", "_process_engine_step", "core.process_step"),
    ("vllm.v1.engine.core", "EngineCore", "_wait_for_output", "core.wait_output"),
    ("vllm.v1.core.sched.scheduler", "Scheduler", "schedule", "core.schedule"),
    ("vllm.v1.core.sched.scheduler", "Scheduler", "update_from_output", "core.update_out"),
    ("vllm.v1.executor.multiproc_executor", "Executor", "execute_model", "core.rpc_exec"),
    ("vllm.v1.executor.multiproc_executor", "Executor", "sample_tokens", "core.rpc_sample"),
    # --- worker: RPC service ----------------------------------------------------------
    ("vllm.v1.executor.multiproc_executor", "WorkerProc", "_execute_worker_rpc", "wk.rpc"),
    ("vllm.v1.executor.multiproc_executor", "WorkerProc", "handle_output", "wk.handle_out"),
    ("vllm.v1.executor.multiproc_executor", "WorkerProc", "enqueue_output", "wk.enqueue_out"),
    ("vllm.distributed.device_communicators.shm_broadcast", "MessageQueue",
     "dequeue", "wk.dequeue"),
    # --- worker: step ------------------------------------------------------------------
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "execute_model", "wk.exec"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "execute_model", "wk.exec.gpu"),
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "prepare_inputs", "wk.prep_inputs"),
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "_prepare_inputs_impl",
     "wk.prep_impl"),
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "_update_seq_lens_cpu",
     "wk.seq_lens_cpu"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "prepare_inputs", "wk.prep_gpu"),
    ("vllm_ascend.worker.v2.model_states.mamba_hybrid", "AscendMambaHybridModelState",
     "prepare_attn", "wk.prepare_attn"),
    ("vllm_ascend.worker.device_metadata", "TargetDeviceMetadata", "run_build", "wk.meta_build"),
    ("vllm_ascend.worker.device_metadata", "TargetDeviceMetadata", "build", "wk.meta_scope"),
    ("vllm_ascend.worker.device_metadata", "TargetDeviceMetadata", "begin_forward",
     "wk.meta_submit"),
    ("vllm_ascend.worker.device_metadata", "TargetDeviceMetadata", "finish", "wk.meta_finish"),
    ("vllm_ascend.worker.device_metadata", "DeviceMetadataExecutor", "submit", "wk.dme.submit"),
    ("vllm_ascend.worker.device_metadata", "DeviceMetadataExecutor", "wait", "wk.dme.wait"),
    ("vllm_ascend.worker.device_metadata", "DeviceMetadataExecutor", "release", "wk.dme.release"),
    ("vllm_ascend.worker.v2.aclgraph_utils", "ModelAclGraphManager", "run_fullgraph",
     "wk.replay"),
    ("vllm.compilation.cuda_graph", "CUDAGraphWrapper", "__call__", "wk.graph_call"),
    ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner", "sample_tokens", "wk.sample"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "sample_tokens", "wk.sample.gpu"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "sample", "wk.sample.inner"),
    ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner", "postprocess_sampled",
     "wk.postprocess"),
    # --- worker: async output thread ---------------------------------------------------
    ("vllm.v1.worker.gpu.async_utils", "AsyncOutput", "get_output", "wk.async.get_output"),
)

#: Functions whose *duration* is recorded only when it exceeds this many ns.  Used for the
#: device-sync path, which is called tens of times per step: logging every call would flood
#: the file, but a multi-millisecond synchronize is exactly what has to be visible.
SLOW_NS = 100_000

_state: Dict[str, Any] = {
    "installed": False,
    "reason": "",
    "path": "",
    "bound": [],
    "missing": [],
    "events": 0,
    "steps": 0,
}


class _Sink:
    def __init__(self, path: str, flush_every: int) -> None:
        self._fh = open(path, "a", buffering=1 << 20, encoding="utf-8")
        self._lock = threading.Lock()
        self._flush_every = flush_every
        self._n = 0

    def write(self, line: str) -> None:
        with self._lock:
            try:
                self._fh.write(line)
                self._n += 1
                if self._n % self._flush_every == 0:
                    self._fh.flush()
            except Exception:
                pass

    def flush(self) -> None:
        with self._lock:
            try:
                self._fh.flush()
            except Exception:
                pass


_sink: Optional[_Sink] = None
_local = threading.local()
#: Per-label emission cap.  A busy-poll helper runs at >100k calls/s; logging every call
#: would both flood the file and slow the very loop being measured, so a label that exceeds
#: this many records per window is muted for the rest of that window.
_RATE_WINDOW_NS = 100_000_000
_RATE_LIMIT = 400
_rate: Dict[str, Tuple[int, int]] = {}
_dropped = [0]


def _emit(kind: str, name: str, extra: str = "") -> None:
    sink = _sink
    if sink is None:
        return
    now = time.perf_counter_ns()
    win, cnt = _rate.get(name, (0, 0))
    if now - win >= _RATE_WINDOW_NS:
        win, cnt = now, 0
    cnt += 1
    _rate[name] = (win, cnt)
    if cnt > _RATE_LIMIT:
        _dropped[0] += 1
        return
    d = getattr(_local, "depth", 0)
    st = getattr(_local, "step", 0)
    try:
        line = (
            '{"k":"%s","n":"%s","t":%d,"w":%d,"th":%d,"d":%d,"st":%d%s}\n'
            % (kind, name, now, time.time_ns(),
               threading.get_ident(), d, st, extra)
        )
    except Exception:
        return
    sink.write(line)
    _state["events"] += 1


def _wrap(cls: type, method: str, label: str, *, rpc: bool = False,
          slow_ns: int = 0, step: bool = False) -> bool:
    orig = getattr(cls, method, None)
    if not callable(orig):
        return False
    if getattr(orig, "__tileinfer_timeline__", False):
        return True

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        name = label
        if rpc:
            try:
                first = args[0]
                if isinstance(first, tuple) and first and isinstance(first[0], str):
                    name = label + "." + first[0]
            except Exception:
                pass
        if step:
            _local.step = getattr(_local, "step", 0) + 1
            _state["steps"] += 1
        _local.depth = getattr(_local, "depth", 0) + 1
        t0 = time.perf_counter_ns()
        w0 = time.time_ns()
        if slow_ns:
            try:
                return orig(*args, **kwargs)
            finally:
                _local.depth -= 1
                dt = time.perf_counter_ns() - t0
                if dt >= slow_ns:
                    _emit("slow", name, ',"dur":%d,"w0":%d' % (dt, w0))
        else:
            _emit("b", name)
            try:
                return orig(*args, **kwargs)
            finally:
                _emit("e", name)
                _local.depth -= 1

    wrapper.__tileinfer_timeline__ = True  # type: ignore[attr-defined]
    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    try:
        import functools

        functools.update_wrapper(wrapper, orig)
    except Exception:
        pass
    setattr(cls, method, wrapper)
    return True


def _install_sync_probe() -> bool:
    """Record only the *slow* Event.synchronize calls (device-sync suspicion list)."""
    ok = False
    try:
        import torch_npu.npu.streams as _streams  # noqa: F401

        ok = _wrap(_streams.Event, "synchronize", "ev.sync", slow_ns=SLOW_NS) or ok
    except Exception:
        pass
    return ok


def _install_gc_probe() -> bool:
    try:
        import gc

        def _cb(phase: str, info: Dict[str, Any]) -> None:
            try:
                _emit("gcs" if phase == "start" else "gce", "gc",
                      ',"g":%d' % int(info.get("generation", -1)))
            except Exception:
                pass

        gc.callbacks.append(_cb)
        return True
    except Exception:
        return False


def install() -> Dict[str, Any]:
    """Arm the probe when ``TILEINFER_STEP_TIMELINE`` names an output directory."""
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

    global _sink
    path = os.path.join(out_dir, "step_timeline.%d.jsonl" % os.getpid())
    try:
        flush_every = max(1, int(os.environ.get(FLUSH_ENV, "64")))
    except Exception:
        flush_every = 64
    try:
        _sink = _Sink(path, flush_every)
    except Exception as exc:  # noqa: BLE001
        _state["reason"] = "cannot open %r: %s" % (path, exc)
        return dict(_state)

    argv: List[str] = []
    try:
        with open("/proc/self/cmdline", "rb") as fh:
            argv = [p.decode("utf-8", "replace") for p in fh.read().split(b"\0") if p][:4]
    except Exception:
        argv = list(sys.argv[:4])
    _sink.write(
        '{"k":"meta","p":%d,"ppid":%d,"argv":%s,"t":%d,"w":%d}\n'
        % (os.getpid(), os.getppid(), _json_list(argv),
           time.perf_counter_ns(), time.time_ns())
    )

    bound: List[str] = []
    missing: List[str] = []
    for mod_name, cls_name, method, label in TARGETS:
        try:
            mod = __import__(mod_name, fromlist=[cls_name])
            cls = getattr(mod, cls_name)
        except Exception:
            missing.append("%s:%s.%s" % (mod_name, cls_name, method))
            continue
        try:
            ok = _wrap(cls, method, label, rpc=label == "wk.rpc",
                       step=label in ("wk.exec", "core.process_step"))
        except Exception:
            ok = False
        (bound if ok else missing).append(label if ok else
                                          "%s:%s.%s" % (mod_name, cls_name, method))
    if _install_sync_probe():
        bound.append("ev.sync")
    if _install_gc_probe():
        bound.append("gc")

    _state.update(installed=True, path=path, bound=bound, missing=missing,
                  reason="wrote %s (%d/%d bound)" % (path, len(bound),
                                                     len(bound) + len(missing)))
    atexit.register(_sink.flush)
    return dict(_state)


def _json_list(items: List[str]) -> str:
    out = []
    for s in items:
        out.append('"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"')
    return "[" + ",".join(out) + "]"


def state() -> Dict[str, Any]:
    return dict(_state)


__all__ = ["install", "state", "TARGETS", "ENV", "DISABLE_ENV"]
