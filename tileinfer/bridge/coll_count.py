"""Application-side collective counter (measurement only, default off).

Why this exists: the profiler's per-body rows for HCCL do not have the same shape in every
arm.  In the c=1 comparison ``TILEINFER_V3=0`` recorded **11** ``hcom_allReduce`` bodies per
decode step while our arm recorded **82**, yet both arms run the same vLLM layers and both
record **83** ``HcclLaunchAicpuKernel`` rows.  A per-kernel table cannot say whether the
difference is a real extra collective or a recording artefact, so this probe counts the
collectives where they are *issued* instead of where they are *recorded*.

What it counts
--------------
``torch.distributed.all_reduce`` / ``all_gather`` / ``all_gather_into_tensor`` /
``reduce_scatter``, wrapped at the module attribute (the leaf every vLLM ``RowParallelLinear``
and vllm-ascend ``NPUCommunicator`` reaches).  Per call it records

* calls and total input bytes,
* a histogram keyed by ``(kind, shape, dtype, group size)``,
* one Python stack per histogram key (when the call happens at graph-capture time), so a
  difference between arms can name the layer path that issued the extra call.

Decode steps are graph replays, not Python calls
------------------------------------------------
At c=1 decode the whole model is one captured ACL graph (``decode_graph_hits`` ==
``decode_calls`` in the bridge's metrics), so ``torch.distributed.all_reduce`` is called 82
times *while the graph is being captured* and **zero** times per replay: the replay enqueues
the captured HCCL tasks from C++.  Counting Python calls alone would therefore report 0/step.
The probe wraps the capture context (``torch.npu.graph``) and records, per capture session, how
many collectives were issued inside it.  A decode step is one replay of one captured graph, so
``calls/step == calls per full-graph capture session`` (plus any eager calls observed outside
capture, divided by the replays).  ``capture_session_calls`` is published raw so the derivation
is auditable: if the sessions are not unanimous the note says so instead of averaging.

Default off, provably
---------------------
With ``TILEINFER_COLLECTIVE_COUNT`` unset (or the disable switch set) nothing is imported except
this module's docstring and one dict: no wrapper object is created, ``torch.distributed`` is
untouched, and no file is written.  The switch is read once, at install time.
``tileinfer.bridge.install`` calls :func:`requested` *before* the ``TILEINFER_V3`` gate, because
the arm whose collectives matter most is the one where the bridge is otherwise off
(``TILEINFER_V3=0``); a normal run never reaches the import.

Overhead: one integer/dict update per collective at *capture* time (a few thousand calls in
total), one wrapper call per replay.  In steady-state decode there are no Python collective
calls to wrap, so the serving path pays nothing.
"""

from __future__ import annotations

import atexit
import json
import os
import threading
import time
import traceback
from typing import Any, Dict, List, Optional, Tuple

ENV = "TILEINFER_COLLECTIVE_COUNT"
DISABLE_ENV = "TILEINFER_DISABLE_COLLECTIVE_COUNT"
PATH_ENV = "TILEINFER_COLLECTIVE_COUNT_PATH"
MANIFEST_ENV = "TILEINFER_COLLECTIVE_COUNT_MANIFEST"

_TRUE = {"1", "true", "yes", "on"}

#: ``("torch.distributed", attr)`` targets.  All four are patched on the module the caller
#: resolves at call time (``dist.all_reduce`` in vllm-ascend's NPUCommunicator), and the same
#: object is also reachable as ``torch.distributed.distributed_c10d.<attr>``.
DIST_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("torch.distributed", "all_reduce"),
    ("torch.distributed", "all_gather"),
    ("torch.distributed", "all_gather_into_tensor"),
    ("torch.distributed", "reduce_scatter"),
)

_KINDS = {
    "all_reduce": "all_reduce",
    "all_gather": "all_gather",
    "all_gather_into_tensor": "all_gather",
    "reduce_scatter": "reduce_scatter",
}

_ENABLED = False
_INSTALLED = False
_REPORT: Dict[str, Any] = {}
_PATCHED: List[Tuple[Any, str, Any]] = []
_REPLAY_PATCHED: List[Tuple[Any, str, Any]] = []

_sidecar_prefix = ""
_sidecar_path = ""
_sidecar_last: Dict[str, Any] = {}
_sidecar_lock = threading.Lock()

# ---- hot counters (ints; incremented from the one thread that issues collectives) ----------
_calls = 0
_nbytes = 0
_eager_calls = 0
_eager_bytes = 0
_hist: Dict[str, List[int]] = {}
_stacks: Dict[str, List[str]] = {}
_sessions: List[Dict[str, Any]] = []
_current: Optional[Dict[str, Any]] = None
_capture_depth = 0
_replays: Dict[str, int] = {}
_world_size = 0
_replay_hooked = False
#: Eager collectives issued between two consecutive replays of the same decode window: the
#: per-step count that is *not* inside the graph.  Keyed by the count, one entry per step.
_step_eager: Dict[int, int] = {}
_step_eager_steps = 0
_step_eager_gap_skipped = 0
_last_replay_ns = 0
_eager_at_last_replay = 0

_STATE: Dict[str, Any] = {
    "installed": False,
    "reason": "",
    "wrappers": [],
    "missing": [],
}


def requested() -> bool:
    """True when the env switch asks for the counter (and the disable switch does not)."""
    if os.environ.get(DISABLE_ENV, "").strip().lower() in _TRUE:
        return False
    return os.environ.get(ENV, "").strip().lower() in _TRUE


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


# ---------------------------------------------------------------------------------- group size
def _group_size(group: Any) -> int:
    global _world_size
    if group is not None:
        try:
            return int(group.size())
        except Exception:  # noqa: BLE001 - a non-ProcessGroup ``group`` is still countable
            pass
    if _world_size:
        return _world_size
    try:
        import torch.distributed as dist

        _world_size = int(dist.get_world_size())
    except Exception:  # noqa: BLE001 - not initialised (CPU test path)
        _world_size = -1
    return _world_size


def _tensor_bytes(tensor: Any) -> int:
    try:
        return int(tensor.numel()) * int(tensor.element_size())
    except Exception:  # noqa: BLE001 - a list / non-tensor payload is not fatal
        return 0


def _first_tensor(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Any:
    """The payload of one collective: a tensor, or the first tensor of a list (``all_gather``)."""
    cand = args[0] if args else None
    if cand is None:
        for key in ("tensor", "output_tensor", "input_tensor", "tensor_list"):
            if key in kwargs:
                cand = kwargs[key]
                break
    if isinstance(cand, (list, tuple)):
        cand = cand[0] if cand else None
    return cand


def _key(kind: str, tensor: Any, gsize: int) -> str:
    try:
        shape = "x".join(str(int(d)) for d in tensor.shape)
        dtype = str(tensor.dtype).replace("torch.", "")
    except Exception:  # noqa: BLE001
        shape, dtype = "?", "?"
    return "%s|%s|%s|g%d" % (kind, shape, dtype, gsize)


def _capture_stack() -> List[str]:
    """One stack per histogram key: the *caller* frames, outermost-last trimmed to 14."""
    try:
        frames = traceback.extract_stack(limit=24)
    except Exception:  # noqa: BLE001
        return []
    out = []
    for frame in frames[:-1]:  # drop this function
        name = os.path.basename(frame.filename)
        out.append("%s:%d:%s" % (name, frame.lineno, frame.name))
    return out[-14:]


def _count(kind: str, tensor: Any, group: Any) -> None:
    """Record one issued collective.  Must never raise: the collective still has to run."""
    global _calls, _nbytes, _eager_calls, _eager_bytes
    nbytes = _tensor_bytes(tensor)
    gsize = _group_size(group)
    key = _key(kind, tensor, gsize)
    _calls += 1
    _nbytes += nbytes
    entry = _hist.get(key)
    if entry is None:
        entry = [0, 0]
        _hist[key] = entry
        _stacks[key] = _capture_stack()
    entry[0] += 1
    entry[1] += nbytes
    session = _current
    if session is not None:
        session["calls"] += 1
        session["bytes"] += nbytes
        session["hist"][key] = session["hist"].get(key, 0) + 1
    else:
        _eager_calls += 1
        _eager_bytes += nbytes


# ------------------------------------------------------------------------------------ wrap/dist
def _make_wrapper(orig: Any, kind: str) -> Any:
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            tensor = _first_tensor(args, kwargs)
            group = kwargs.get("group")
            if group is None and kind == "all_gather" and len(args) > 2:
                # ``all_gather(tensor_list, tensor, group=...)``: the group is 3rd positional.
                group = args[2]
            _count(kind, tensor, group)
        except Exception:  # noqa: BLE001 - counting must never break a collective
            pass
        return orig(*args, **kwargs)

    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    wrapper.__tileinfer_coll_count__ = True  # type: ignore[attr-defined]
    wrapper.__name__ = getattr(orig, "__name__", kind)
    wrapper.__doc__ = getattr(orig, "__doc__", None)
    return wrapper


def _patch_dist() -> Tuple[List[str], List[str]]:
    import torch.distributed as dist

    wrappers: List[str] = []
    missing: List[str] = []
    for mod_name, attr in DIST_TARGETS:
        module = dist if mod_name == "torch.distributed" else None
        if module is None:
            missing.append("%s.%s" % (mod_name, attr))
            continue
        orig = getattr(module, attr, None)
        if not callable(orig):
            missing.append("%s.%s" % (mod_name, attr))
            continue
        if getattr(orig, "__tileinfer_coll_count__", False):
            wrappers.append("%s.%s (already)" % (mod_name, attr))
            continue
        try:
            setattr(module, attr, _make_wrapper(orig, _KINDS[attr]))
        except Exception:  # noqa: BLE001 - a frozen module must not fail install
            missing.append("%s.%s (read-only)" % (mod_name, attr))
            continue
        _PATCHED.append((module, attr, orig))
        # Keep ``torch.distributed.distributed_c10d`` consistent: most call sites import the
        # module object, but vLLM also does ``from torch.distributed import all_reduce``.
        c10d = getattr(dist, "distributed_c10d", None)
        if c10d is not None and getattr(c10d, attr, None) is orig:
            try:
                setattr(c10d, attr, getattr(module, attr))
            except Exception:  # noqa: BLE001
                pass
        wrappers.append("%s.%s" % (mod_name, attr))
    return wrappers, missing


# ------------------------------------------------------------------------------- graph capture
class _GraphSession:
    """Context proxy for ``torch.npu.graph``: counts the collectives issued inside one capture."""

    __slots__ = ("_cm", "_top")

    def __init__(self, cm: Any) -> None:
        self._cm = cm
        self._top = False

    def __enter__(self) -> Any:
        global _capture_depth, _current
        _capture_depth += 1
        if _current is None:
            session = {
                "mode": _flow_mode(),
                "calls": 0,
                "bytes": 0,
                "hist": {},
            }
            _sessions.append(session)
            _current = session
            self._top = True
        return self._cm.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        global _capture_depth, _current
        try:
            return self._cm.__exit__(exc_type, exc, tb)
        finally:
            _capture_depth = max(0, _capture_depth - 1)
            if self._top:
                _current = None


def _flow_mode() -> str:
    """The capture mode from vLLM's forward context, if it is readable this early."""
    try:
        from vllm.forward_context import get_forward_context

        ctx = get_forward_context()
        mode = getattr(ctx, "cudagraph_runtime_mode", None)
        if mode is None:
            return "unknown"
        return str(getattr(mode, "name", mode))
    except Exception:  # noqa: BLE001 - evidence only
        return "unknown"


def _patch_graph() -> Tuple[List[str], List[str]]:
    try:
        import torch

        npu = getattr(torch, "npu", None)
        if npu is None:
            return [], ["torch.npu (absent)"]
        orig = getattr(npu, "graph", None)
        if not callable(orig):
            return [], ["torch.npu.graph (absent)"]
        if getattr(orig, "__tileinfer_coll_count__", False):
            return ["torch.npu.graph (already)"], []

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return _GraphSession(orig(*args, **kwargs))

        wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
        wrapper.__tileinfer_coll_count__ = True  # type: ignore[attr-defined]
        setattr(npu, "graph", wrapper)
        _PATCHED.append((npu, "graph", orig))
        return ["torch.npu.graph"], []
    except Exception as exc:  # noqa: BLE001
        return [], ["torch.npu.graph (%s: %s)" % (type(exc).__name__, exc)]


def _patch_replay() -> Tuple[List[str], List[str]]:
    """Count FULL-graph replays (one per decode step) so calls/step can be divided out.

    The Ascend manager overrides ``run_fullgraph`` but always calls ``super().run_fullgraph``,
    so patching the upstream base class counts each replay exactly once.
    """
    global _replay_hooked
    if _replay_hooked:
        return ["ModelCudaGraphManager.run_fullgraph (already)"], []
    try:
        from vllm.v1.worker.gpu.cudagraph_utils import ModelCudaGraphManager
    except Exception as exc:  # noqa: BLE001 - replay counting is optional evidence
        return [], ["ModelCudaGraphManager.run_fullgraph (%s)" % type(exc).__name__]
    orig = getattr(ModelCudaGraphManager, "run_fullgraph", None)
    if not callable(orig) or getattr(orig, "__tileinfer_coll_count__", False):
        return [], ["ModelCudaGraphManager.run_fullgraph (absent)"]

    def wrapper(self: Any, desc: Any, *args: Any, **kwargs: Any) -> Any:
        global _last_replay_ns, _eager_at_last_replay, _step_eager_steps
        global _step_eager_gap_skipped
        try:
            mode = getattr(desc, "cg_mode", None)
            key = str(getattr(mode, "name", mode or "unknown"))
            _replays[key] = _replays.get(key, 0) + 1
            # A decode window's steps are ~10 ms apart; anything longer is a request boundary
            # (prefill/warmup eager calls would otherwise be charged to the first step).
            now = time.perf_counter_ns()
            delta = _eager_calls - _eager_at_last_replay
            if _last_replay_ns:
                if now - _last_replay_ns < 50_000_000 and 0 <= delta < 100_000:
                    _step_eager[delta] = _step_eager.get(delta, 0) + 1
                    _step_eager_steps += 1
                else:
                    _step_eager_gap_skipped += 1
            _last_replay_ns = now
            _eager_at_last_replay = _eager_calls
        except Exception:  # noqa: BLE001
            pass
        return orig(self, desc, *args, **kwargs)

    wrapper.__wrapped__ = orig  # type: ignore[attr-defined]
    wrapper.__tileinfer_coll_count__ = True  # type: ignore[attr-defined]
    try:
        setattr(ModelCudaGraphManager, "run_fullgraph", wrapper)
    except Exception as exc:  # noqa: BLE001
        return [], ["ModelCudaGraphManager.run_fullgraph (%s)" % type(exc).__name__]
    _PATCHED.append((ModelCudaGraphManager, "run_fullgraph", orig))
    _replay_hooked = True
    return ["ModelCudaGraphManager.run_fullgraph"], []


# ------------------------------------------------------------------------------------- publish
def data() -> Dict[str, Any]:
    """The metrics-JSON block.  Also writes the per-process sidecar when a prefix is set."""
    sessions = [dict(s) for s in _sessions]
    counts = [s["calls"] for s in sessions]
    full = [c for c in counts if c > 0]
    block = {
        "installed": _INSTALLED,
        "env": ENV,
        "calls": _calls,
        "bytes": _nbytes,
        "eager_calls": _eager_calls,
        "eager_bytes": _eager_bytes,
        "capture_sessions": len(sessions),
        "capture_session_calls": counts,
        "capture_session_mode": [s["mode"] for s in sessions],
        "capture_session_histogram": [
            {"mode": s["mode"], "calls": s["calls"], "hist": s["hist"]} for s in sessions
        ],
        "capture_calls_per_graph": (max(full) if full else 0),
        "capture_unanimous": bool(full) and len(set(full)) == 1,
        "replays": dict(_replays),
        "eager_per_step_histogram": {str(k): v for k, v in sorted(_step_eager.items())},
        "eager_per_step_steps": _step_eager_steps,
        "eager_per_step_mean": (
            (sum(k * v for k, v in _step_eager.items()) / _step_eager_steps)
            if _step_eager_steps
            else 0.0
        ),
        "eager_per_step_gap_skipped": _step_eager_gap_skipped,
        "histogram": [
            {"key": key, "calls": val[0], "bytes": val[1]}
            for key, val in sorted(_hist.items(), key=lambda kv: -kv[1][0])
        ],
        "stacks": dict(_stacks),
        "pid": os.getpid(),
        "role": _role(),
        "path": _sidecar_path,
        "state": dict(_STATE),
    }
    if _sidecar_path:
        _write_sidecar(block)
    return block


def _role() -> str:
    try:
        with open("/proc/self/cmdline", "rb") as fh:
            argv = [p.decode("utf-8", "replace") for p in fh.read().split(b"\0") if p]
    except Exception:  # noqa: BLE001
        return ""
    for item in argv:
        if "EngineCore" in item:
            return "EngineCore"
        if "VLLMWorker" in item or "WorkerProc" in item:
            return "Worker"
    if any("vllm" in item for item in argv[:3]):
        return "APIServer"
    return ""


def _write_sidecar(block: Dict[str, Any]) -> None:
    global _sidecar_last
    if not _sidecar_path:
        return
    with _sidecar_lock:
        _sidecar_last = block
        try:
            tmp = "%s.%d.tmp" % (_sidecar_path, os.getpid())
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(block, fh, ensure_ascii=False, indent=2)
                fh.write("\n")
            os.replace(tmp, _sidecar_path)
        except Exception:  # noqa: BLE001 - a diagnostic must not break serving
            pass


def flush() -> None:
    """Write the sidecar once more with the final counters (atexit path)."""
    if not _INSTALLED:
        return
    try:
        data()  # data() writes the sidecar
    except Exception:  # noqa: BLE001
        pass


def metrics() -> Dict[str, Any]:
    """Provider used by ``tileinfer.bridge.metrics`` on every snapshot."""
    return data()


# ------------------------------------------------------------------------------------- install
def install() -> Dict[str, Any]:
    """Install the wrappers.  Idempotent, off by default, never raises."""
    global _ENABLED, _INSTALLED, _REPORT, _sidecar_prefix, _sidecar_path
    if not requested():
        _REPORT = {
            "installed": False,
            "reason": "disabled by default: set %s=1" % ENV,
        }
        _STATE.update(installed=False, reason=_REPORT["reason"])
        return dict(_REPORT)
    if _INSTALLED:
        _REPORT = {"installed": True, "reason": "already installed"}
        return dict(_REPORT)

    _ENABLED = True
    _sidecar_prefix = os.environ.get(PATH_ENV, "").strip()
    if _sidecar_prefix:
        _sidecar_path = "%s.%d.json" % (_sidecar_prefix, os.getpid())

    wrappers, missing = _patch_dist()
    gw, gm = _patch_graph()
    wrappers += gw
    missing += gm
    rw, rm = _patch_replay()
    wrappers += rw
    missing += rm

    _INSTALLED = bool(_PATCHED)
    _STATE.update(
        installed=_INSTALLED,
        reason="ok" if _INSTALLED else "nothing could be wrapped",
        wrappers=wrappers,
        missing=missing,
        sidecar=_sidecar_path,
    )
    _REPORT = dict(_STATE)
    try:  # publish into the existing metrics JSON
        from . import metrics as _metrics

        _metrics.record_collectives(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    try:
        atexit.register(flush)
    except Exception:  # noqa: BLE001
        pass
    return dict(_REPORT)


def uninstall() -> None:
    """Put every original back (test helper; the counters stay as evidence)."""
    global _INSTALLED, _ENABLED, _replay_hooked
    for owner, attr, orig in reversed(_PATCHED):
        try:
            setattr(owner, attr, orig)
        except Exception:  # noqa: BLE001
            pass
    _PATCHED.clear()
    _INSTALLED = False
    _ENABLED = False
    _replay_hooked = False
    _STATE.update(installed=False, reason="uninstalled")
    try:
        from . import metrics as _metrics

        _metrics.record_collectives(None)
    except Exception:  # noqa: BLE001
        pass


def reset_for_tests() -> None:
    """Clear counters and state; restores the wrappers.  Never raises."""
    global _calls, _nbytes, _eager_calls, _eager_bytes, _sessions, _current
    global _capture_depth, _replays, _world_size, _sidecar_prefix, _sidecar_path
    global _step_eager, _step_eager_steps, _step_eager_gap_skipped
    global _last_replay_ns, _eager_at_last_replay
    uninstall()
    _calls = _nbytes = _eager_calls = _eager_bytes = 0
    _hist.clear()
    _stacks.clear()
    _sessions = []
    _current = None
    _capture_depth = 0
    _replays = {}
    _step_eager = {}
    _step_eager_steps = 0
    _step_eager_gap_skipped = 0
    _last_replay_ns = 0
    _eager_at_last_replay = 0
    _world_size = 0
    _sidecar_prefix = ""
    _sidecar_path = ""
    _STATE.update(installed=False, reason="", wrappers=[], missing=[])


def state() -> Dict[str, Any]:
    return dict(_STATE)


def snapshot() -> Dict[str, Any]:
    """Counters without the sidecar write (tests)."""
    return {
        "calls": _calls,
        "bytes": _nbytes,
        "eager_calls": _eager_calls,
        "capture_sessions": [dict(s) for s in _sessions],
        "histogram": {k: list(v) for k, v in _hist.items()},
        "replays": dict(_replays),
        "installed": _INSTALLED,
    }


__all__ = [
    "ENV",
    "DISABLE_ENV",
    "PATH_ENV",
    "data",
    "install",
    "metrics",
    "requested",
    "reset_for_tests",
    "snapshot",
    "state",
    "uninstall",
]
