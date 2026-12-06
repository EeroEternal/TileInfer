"""Unified inference metrics: steps, batch, launches, HBM classes, comm and experts.

This is the low-overhead, always-on companion to :mod:`tileinfer.observ.npu_metrics`.
The profiler answers "which kernel and how many bytes"; this module answers the
serving-level questions that were previously missing:

* how many engine steps, how many tokens/sequences per step, and their latency
  distribution (p50/p95/p99), not just an aggregate mean;
* graph replays vs fallbacks, kernel launches, and host enqueue time;
* HBM traffic split into matmul / elementwise / gather / reduce / conv / comm;
* per-token bytes and per-token time, which are the decode units;
* active experts and top-k slots per observation window;
* communication bytes/time, ready for TP/EP measurements.

The API is intentionally model-free.  A bridge or a profiler importer calls the
``record_*`` functions; :func:`snapshot` returns JSON.  All functions are cheap and
never raise; a metric failure must not break serving.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

__all__ = [
    "step",
    "record_batch",
    "record_step",
    "record_duration",
    "record_graph",
    "record_launch",
    "record_hbm",
    "record_comm",
    "record_experts",
    "ingest_profile",
    "snapshot",
    "reset",
]

_LOCK = threading.Lock()

_STEP_SAMPLES: Dict[str, list[dict[str, float]]] = {"prefill": [], "decode": []}
_BATCH: Dict[str, dict[str, float]] = {
    "prefill": {"steps": 0, "observations": 0, "tokens": 0, "seqs": 0},
    "decode": {"steps": 0, "observations": 0, "tokens": 0, "seqs": 0},
}
_HBM: Dict[str, dict[str, float]] = {}
_COMM: Dict[str, dict[str, float]] = {}
_EXPERTS: dict[str, float] = {"calls": 0, "active_sum": 0, "active_max": 0, "slots": 0}
_GRAPH: dict[str, float] = {"hits": 0, "fallbacks": 0}
_LAUNCHES: float = 0
_PROFILE_OPS: Dict[str, dict[str, Any]] = {}
_STARTED = time.time()


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def classify_op(name: str) -> str:
    """Coarse, model-free op class used for HBM attribution."""
    low = str(name).lower()
    if any(k in low for k in ("hccl", "allreduce", "all_reduce", "alltoall", "all_to_all", "reduce_scatter", "allgather", "all_gather")):
        return "comm"
    if any(k in low for k in ("conv",)):
        return "conv"
    if any(k in low for k in ("groupedmatmul", "matmul", "batchmatmul", "bmm", "addmm", "linear", "gemm")):
        return "matmul"
    if any(k in low for k in ("gather", "indexselect", "index_select", "scatter", "indexput", "index_put")):
        return "gather"
    if any(k in low for k in ("reduce", "sum", "cumsum", "softmax", "argmax", "topk")):
        return "reduce"
    if any(k in low for k in ("mul", "add", "sub", "div", "exp", "log", "relu", "square", "sqrt", "rsqrt", "sigmoid", "silu", "cast", "where", "masked", "clamp", "copy")):
        return "elementwise"
    return "other"


def record_step(
    kind: str,
    seconds: float,
    *,
    tokens: int = 0,
    seqs: int = 0,
    graph_hit: bool = False,
    graph_fallback: bool = False,
) -> None:
    """Record one engine step's host latency and its batch shape."""
    if kind not in _STEP_SAMPLES:
        return
    sec = max(0.0, _finite(seconds))
    with _LOCK:
        if len(_STEP_SAMPLES[kind]) < 200_000:
            _STEP_SAMPLES[kind].append({"ms": sec * 1000.0})
        b = _BATCH[kind]
        b["steps"] += 1
        b["observations"] += 1
        b["tokens"] += max(0, int(tokens))
        b["seqs"] += max(0, int(seqs))
        if graph_hit:
            _GRAPH["hits"] += 1
        if graph_fallback:
            _GRAPH["fallbacks"] += 1


class step:
    """Context manager: ``with step("decode", tokens=8, seqs=8): ...``.

    Host time is always measured.  Device step time comes from the profiler
    importer (:func:`ingest_profile`); measuring it here with NPU events would
    synchronise the stream and distort the very step being timed.
    """

    __slots__ = ("kind", "tokens", "seqs", "graph_hit", "graph_fallback", "_start")

    def __init__(
        self,
        kind: str,
        *,
        tokens: int = 0,
        seqs: int = 0,
        graph_hit: bool = False,
        graph_fallback: bool = False,
    ) -> None:
        self.kind = kind if kind in _STEP_SAMPLES else "prefill"
        self.tokens = int(tokens)
        self.seqs = int(seqs)
        self.graph_hit = bool(graph_hit)
        self.graph_fallback = bool(graph_fallback)
        self._start = 0.0

    def __enter__(self) -> "step":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: object) -> None:
        record_step(
            self.kind,
            time.perf_counter() - self._start,
            tokens=self.tokens,
            seqs=self.seqs,
            graph_hit=self.graph_hit,
            graph_fallback=self.graph_fallback,
        )


def record_duration(kind: str, seconds: float) -> None:
    """Record host latency for a step whose batch shape was recorded separately."""
    if kind not in _STEP_SAMPLES:
        return
    with _LOCK:
        if len(_STEP_SAMPLES[kind]) < 200_000:
            _STEP_SAMPLES[kind].append({"ms": max(0.0, _finite(seconds)) * 1000.0})


def record_batch(kind: str, tokens: int, seqs: int = 0) -> None:
    """Record batch shape when the step itself is timed elsewhere."""
    if kind not in _BATCH:
        return
    with _LOCK:
        _BATCH[kind]["observations"] += 1
        _BATCH[kind]["tokens"] += max(0, int(tokens))
        _BATCH[kind]["seqs"] += max(0, int(seqs))


def record_graph(*, hit: bool = False, fallback: bool = False) -> None:
    with _LOCK:
        if hit:
            _GRAPH["hits"] += 1
        if fallback:
            _GRAPH["fallbacks"] += 1


def record_launch(count: int = 1) -> None:
    global _LAUNCHES
    with _LOCK:
        _LAUNCHES += max(0, int(count))


def record_hbm(category: str, *, read_bytes: float = 0.0, write_bytes: float = 0.0) -> None:
    """Add measured or estimated HBM bytes for one category.

    Callers must pass *measured* bytes when available.  The profiler importer uses
    this with measured per-op bytes; model code that cannot measure must not
    invent numbers here.
    """
    cat = str(category or "other")
    with _LOCK:
        d = _HBM.setdefault(cat, {"read_bytes": 0.0, "write_bytes": 0.0})
        d["read_bytes"] += max(0.0, _finite(read_bytes))
        d["write_bytes"] += max(0.0, _finite(write_bytes))


def record_comm(kind: str, *, bytes_: float = 0.0, seconds: float = 0.0) -> None:
    key = str(kind or "unknown")
    with _LOCK:
        d = _COMM.setdefault(key, {"bytes": 0.0, "seconds": 0.0, "calls": 0})
        d["bytes"] += max(0.0, _finite(bytes_))
        d["seconds"] += max(0.0, _finite(seconds))
        d["calls"] += 1


def record_experts(active: int, slots: int = 0) -> None:
    a = max(0, int(active))
    with _LOCK:
        _EXPERTS["calls"] += 1
        _EXPERTS["active_sum"] += a
        _EXPERTS["active_max"] = max(_EXPERTS["active_max"], a)
        _EXPERTS["slots"] += max(0, int(slots))


def ingest_profile(result: dict[str, Any], *, tokens: Optional[int] = None) -> None:
    """Merge a :func:`npu_metrics.profile_inference` result into this window.

    Ops are attributed to a coarse class (matmul/gather/elementwise/reduce/conv/
    comm/other); kernel count and HBM bytes are summed.  ``steps`` from the
    profiler carry device span/busy/gap; their host latency is not duplicated
    here because it is measured by the engine step context.
    """
    try:
        ops = result.get("ops") or []
        per_class: Dict[str, dict[str, float]] = {}
        for op in ops:
            name = str(op.get("name") or "")
            cat = classify_op(name)
            d = per_class.setdefault(cat, {"read": 0.0, "write": 0.0, "us": 0.0, "calls": 0})
            d["read"] += _finite(op.get("read_bytes"))
            d["write"] += _finite(op.get("write_bytes"))
            d["us"] += _finite(op.get("duration_us"))
            d["calls"] += int(_finite(op.get("calls")))
            _PROFILE_OPS[name] = dict(op)
        for cat, d in per_class.items():
            record_hbm(cat, read_bytes=d["read"], write_bytes=d["write"])
            if cat == "comm":
                record_comm("hccl", bytes_=d["read"] + d["write"], seconds=d["us"] * 1e-6)
        if per_class:
            record_launch(sum(int(d["calls"]) for d in per_class.values()))
        if tokens:
            record_batch("prefill" if not result.get("kind") == "decode" else "decode", int(tokens))
    except Exception:
        return


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return ordered[idx]


def _step_stats(kind: str) -> dict[str, Any]:
    values = [s["ms"] for s in _STEP_SAMPLES[kind]]
    n = len(values)
    b = _BATCH[kind]
    tokens = int(b["tokens"])
    observations = max(n, int(b.get("observations", 0)))
    return {
        "steps": observations,
        "timed_steps": n,
        "tokens": tokens,
        "seqs": int(b["seqs"]),
        "tokens_per_step": round(tokens / observations, 3) if observations else 0.0,
        "seqs_per_step": round(float(b["seqs"]) / observations, 3) if observations else 0.0,
        "host_ms": {
            "mean": round(sum(values) / n, 3) if n else 0.0,
            "p50": round(_pct(values, 0.50), 3),
            "p95": round(_pct(values, 0.95), 3),
            "p99": round(_pct(values, 0.99), 3),
            "max": round(max(values), 3) if values else 0.0,
        },
        "host_ms_per_token": round((sum(values) / n) / (tokens / n), 3)
        if n and tokens
        else 0.0,
    }


def snapshot() -> dict[str, Any]:
    with _LOCK:
        steps = {k: _step_stats(k) for k in ("prefill", "decode")}
        hbm = {k: dict(v) for k, v in _HBM.items()}
        comm = {k: dict(v) for k, v in _COMM.items()}
        experts = dict(_EXPERTS)
        graph = dict(_GRAPH)
        launches = int(_LAUNCHES)
        profile_ops = dict(_PROFILE_OPS)
    total_read = sum(d["read_bytes"] for d in hbm.values())
    total_write = sum(d["write_bytes"] for d in hbm.values())
    total_tokens = steps["prefill"]["tokens"] + steps["decode"]["tokens"]
    total_steps = steps["prefill"]["timed_steps"] + steps["decode"]["timed_steps"]
    return {
        "pid": 0,  # caller may fill; avoids importing os on the hot path
        "uptime_s": round(time.time() - _STARTED, 3),
        "steps": steps,
        "graph": {"hits": int(graph["hits"]), "fallbacks": int(graph["fallbacks"])},
        "launches": launches,
        "launches_per_step": round(launches / total_steps, 3) if total_steps else 0.0,
        "hbm": {
            "by_class": {
                k: {
                    "read_gb": round(v["read_bytes"] / 1e9, 4),
                    "write_gb": round(v["write_bytes"] / 1e9, 4),
                }
                for k, v in sorted(hbm.items())
            },
            "total_read_gb": round(total_read / 1e9, 4),
            "total_write_gb": round(total_write / 1e9, 4),
            "read_gb_per_token": round(total_read / 1e9 / total_tokens, 6) if total_tokens else 0.0,
            "write_gb_per_token": round(total_write / 1e9 / total_tokens, 6) if total_tokens else 0.0,
        },
        "communication": {
            k: {
                "bytes": int(v["bytes"]),
                "seconds": round(v["seconds"], 6),
                "calls": int(v["calls"]),
            }
            for k, v in sorted(comm.items())
        },
        "experts": {
            "calls": int(experts["calls"]),
            "active_mean": round(experts["active_sum"] / experts["calls"], 3)
            if experts["calls"]
            else 0.0,
            "active_max": int(experts["active_max"]),
            "slots": int(experts["slots"]),
        },
        "ops": profile_ops,
    }


def reset() -> None:
    global _LAUNCHES
    with _LOCK:
        for k in _STEP_SAMPLES:
            _STEP_SAMPLES[k].clear()
            _BATCH[k].update({"steps": 0, "observations": 0, "tokens": 0, "seqs": 0})
        _HBM.clear()
        _COMM.clear()
        _EXPERTS.update({"calls": 0, "active_sum": 0, "active_max": 0, "slots": 0})
        _GRAPH.update({"hits": 0, "fallbacks": 0})
        _LAUNCHES = 0
        _PROFILE_OPS.clear()
