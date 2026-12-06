"""Generic per-op NPU metrics: time, main-memory bytes, L2, pipe ratios.

The profiler is deliberately *not* tied to MoE or Nemotron.  A caller passes a
zero-argument callable; the collector runs it under ``torch_npu.profiler`` at
level 1, parses ``op_summary.csv``, and returns one row per kernel name.

Why a separate module instead of the existing phase clock: the phase clock is a
host/device *timer*.  It can tell you that ``moe.gmm_gate_up`` is slow, but not
whether the time is HBM reads, HBM writes, L2 locality, or a pipe.  Those are the
generic metrics needed for a roofline decision, so they belong here.

Chip-v6 note
------------
On this Ascend 950 stack the profiler emits the main-memory PMU with the
pre-v6 coefficient (8 instead of 128), i.e. it is 16x too small.  The collector
applies ``main_mem_scale=16`` by default.  This was checked against a grouped
GEMM with 59 active experts: 59 * 9.98 MB of w1 weights predicts ~589 MB, while
the unscaled counter times duration gave ~38 MB; after the 16x correction it is
~616 MB.  Keep the scale explicit and override it for other chips.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

#: Measured large-copy HBM ceiling on this card; used only to annotate the
#: percentage, never to replace the measured bytes.
HBM_PEAK_BYTES_PER_S = 1.22e12
#: Measured BF16 matmul ceiling on this card.
BF16_PEAK_FLOPS = 371.7e12

#: See module docstring.
DEFAULT_MAIN_MEM_SCALE = 16.0


def _latest(root: Path, pattern: str) -> Path | None:
    found = sorted(root.rglob(pattern), key=lambda p: p.stat().st_mtime)
    return found[-1] if found else None


def _num(value: Any) -> float:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return 0.0


@dataclass
class OpMetric:
    name: str
    calls: int = 0
    duration_us: float = 0.0
    read_bytes: float = 0.0
    write_bytes: float = 0.0
    read_bw_gbs: float = 0.0
    write_bw_gbs: float = 0.0
    l2_hit_rate: float | None = None
    pipe: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        read_bw = self.read_bytes / (self.duration_us * 1e-6) / 1e9 if self.duration_us else 0.0
        write_bw = self.write_bytes / (self.duration_us * 1e-6) / 1e9 if self.duration_us else 0.0
        return {
            "name": self.name,
            "calls": self.calls,
            "duration_us": round(self.duration_us, 3),
            "read_bytes": round(self.read_bytes, 1),
            "write_bytes": round(self.write_bytes, 1),
            "read_gb": round(self.read_bytes / 1e9, 4),
            "write_gb": round(self.write_bytes / 1e9, 4),
            "read_bw_gbs": round(read_bw, 3),
            "write_bw_gbs": round(write_bw, 3),
            "hbm_read_pct": round(read_bw * 1e9 / HBM_PEAK_BYTES_PER_S * 100.0, 2),
            "hbm_write_pct": round(write_bw * 1e9 / HBM_PEAK_BYTES_PER_S * 100.0, 2),
            "l2_hit_rate": self.l2_hit_rate,
            "pipe": {k: round(v, 4) for k, v in self.pipe.items()},
        }


def aggregate_op_rows(
    rows: Iterable[dict[str, Any]],
    *,
    main_mem_scale: float = DEFAULT_MAIN_MEM_SCALE,
) -> dict[str, OpMetric]:
    """Aggregate raw ``op_summary`` rows by ``Op Name``.

    The raw fields are bandwidths, so bytes are reconstructed as
    ``bw * duration``.  Cube and vector ops use different counters; for a name
    that appears in both, the non-zero side is used.
    """
    out: dict[str, OpMetric] = {}
    for row in rows:
        name = str(row.get("Op Name") or row.get("Name") or "").strip()
        if not name:
            continue
        m = out.setdefault(name, OpMetric(name=name))
        dur = _num(row.get("Task Duration(us)") or row.get("Duration(us)"))
        m.calls += 1
        m.duration_us += dur
        # Main-memory PMU columns; cube path first, vector fallback.
        aic_r = _num(row.get("aic_main_mem_read_bw(GB/s)"))
        aic_w = _num(row.get("aic_main_mem_write_bw(GB/s)"))
        aiv_r = _num(row.get("aiv_main_mem_read_bw(GB/s)"))
        aiv_w = _num(row.get("aiv_main_mem_write_bw(GB/s)"))
        r_bw = aic_r if aic_r or aic_w else aiv_r
        w_bw = aic_w if aic_r or aic_w else aiv_w
        # GB/s * us = 1e3 bytes (1e9 / 1e6).
        m.read_bytes += r_bw * dur * 1e3 * main_mem_scale
        m.write_bytes += w_bw * dur * 1e3 * main_mem_scale
        for src, dst in (
            ("aiv_mte2_ratio", "mte2"),
            ("aiv_mte3_ratio", "mte3"),
            ("aiv_vec_ratio", "vector"),
            ("aic_mte2_ratio", "aic_mte2"),
            ("aic_mte3_ratio", "aic_mte3"),
            ("aic_mac_ratio", "cube_mac"),
            ("aic_cube_ratio", "cube"),
        ):
            if src in row:
                m.pipe[dst] = _num(row[src])
    for m in out.values():
        if m.duration_us:
            m.read_bw_gbs = m.read_bytes / (m.duration_us * 1e-6) / 1e9
            m.write_bw_gbs = m.write_bytes / (m.duration_us * 1e-6) / 1e9
    return out


def read_op_summary(
    path: Path,
    *,
    main_mem_scale: float = DEFAULT_MAIN_MEM_SCALE,
    l2_path: Path | None = None,
) -> dict[str, OpMetric]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = aggregate_op_rows(rows, main_mem_scale=main_mem_scale)
    if l2_path and l2_path.exists():
        with l2_path.open(newline="") as f:
            for row in csv.DictReader(f):
                name = str(row.get("Op Name") or "").strip()
                hit = row.get("Hit Rate")
                if name in metrics and hit not in (None, "", "N/A"):
                    metrics[name].l2_hit_rate = _num(hit)
    return metrics



def _bw_bytes(row: dict[str, Any], prefix: str, duration_us: float, scale: float) -> tuple[float, float]:
    """Main-memory bytes for one kernel row (cube counter first, vector fallback)."""
    if prefix == "read":
        aic = _num(row.get("aic_main_mem_read_bw(GB/s)"))
        aiv = _num(row.get("aiv_main_mem_read_bw(GB/s)"))
        return (aic if aic else aiv) * duration_us * 1e3 * scale, 0.0
    aic = _num(row.get("aic_main_mem_write_bw(GB/s)"))
    aiv = _num(row.get("aiv_main_mem_write_bw(GB/s)"))
    return 0.0, (aic if aic else aiv) * duration_us * 1e3 * scale

def read_kernel_steps(
    path: Path,
    *,
    main_mem_scale: float = DEFAULT_MAIN_MEM_SCALE,
    step_trace_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Aggregate ``kernel_details.csv`` into one row per profiler step.

    This answers the decode question the op-level table cannot: how much of a
    step is kernel busy time, how much is host/device gap, and how many launches
    it took.  ``Step Id`` is assigned by the profiler schedule, so a step is one
    profiler iteration, not one HTTP request.
    """
    by_step: dict[int, dict[str, Any]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            raw_sid = row.get("Step Id")
            if raw_sid in (None, "", "N/A"):
                continue
            try:
                sid = int(float(raw_sid))
            except (TypeError, ValueError):
                continue
            name = str(row.get("Name") or row.get("Op Name") or "").strip()
            start = _num(row.get("Start Time(us)"))
            dur = _num(row.get("Duration(us)"))
            if dur <= 0:
                continue
            read_b, _ = _bw_bytes(row, "read", dur, main_mem_scale)
            _, write_b = _bw_bytes(row, "write", dur, main_mem_scale)
            d = by_step.setdefault(
                sid,
                {
                    "step": sid,
                    "kernels": 0,
                    "start_us": math.inf,
                    "end_us": 0.0,
                    "busy_us": 0.0,
                    "read_bytes": 0.0,
                    "write_bytes": 0.0,
                    "ops": {},
                },
            )
            d["kernels"] += 1
            d["start_us"] = min(d["start_us"], start)
            d["end_us"] = max(d["end_us"], start + dur)
            d["busy_us"] += dur
            d["read_bytes"] += read_b
            d["write_bytes"] += write_b
            if name:
                op = d["ops"].setdefault(name, {"name": name, "calls": 0, "us": 0.0})
                op["calls"] += 1
                op["us"] += dur
    out: list[dict[str, Any]] = []
    for sid in sorted(by_step):
        d = by_step[sid]
        span = max(0.0, d["end_us"] - d["start_us"])
        top = sorted(d["ops"].values(), key=lambda x: -x["us"])[:5]
        out.append(
            {
                "step": sid,
                "kernels": d["kernels"],
                "span_us": round(span, 3),
                "busy_us": round(d["busy_us"], 3),
                "gap_us": round(max(0.0, span - d["busy_us"]), 3),
                "busy_ratio": round(d["busy_us"] / span, 4) if span else 0.0,
                "read_gb": round(d["read_bytes"] / 1e9, 4),
                "write_gb": round(d["write_bytes"] / 1e9, 4),
                "read_bw_gbs": round(d["read_bytes"] / (span * 1e-6) / 1e9, 3) if span else 0.0,
                "top_ops": [
                    {"name": x["name"], "calls": x["calls"], "us": round(x["us"], 3)} for x in top
                ],
            }
        )
    if step_trace_path and step_trace_path.exists():
        with step_trace_path.open(newline="") as f:
            for row in csv.DictReader(f):
                try:
                    sid = int(float(row.get("Step", "")))
                except (TypeError, ValueError):
                    continue
                for item in out:
                    if item["step"] == sid:
                        item["computing_us"] = round(_num(row.get("Computing")), 3)
                        item["free_us"] = round(_num(row.get("Free")), 3)
                        item["bubble_us"] = round(_num(row.get("Bubble")), 3)
                        item["stage_us"] = round(_num(row.get("Stage")), 3)
    return out

def profile_ops(
    fn: Callable[[], Any],
    out_dir: str | Path,
    *,
    warmup: int = 2,
    active: int = 2,
    metric: str = "Memory",
    main_mem_scale: float = DEFAULT_MAIN_MEM_SCALE,
    l2_cache: bool = True,
) -> dict[str, Any]:
    """Run ``fn`` under the NPU profiler and return per-op generic metrics.

    ``metric='Memory'`` is the supported level-1 group on this CANN stack and
    carries main-memory read/write bandwidth.  ``metric='PipeUtilization'`` can
    be used for MTE/vector/cube ratios; the two groups are separate runs on this
    stack, so callers that need both should call twice and merge on ``name``.
    """
    import torch
    import torch_npu
    from torch_npu.profiler import (
        AiCMetrics,
        ProfilerActivity,
        ProfilerLevel,
        _ExperimentalConfig,
        profile,
        schedule,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for _ in range(max(0, warmup)):
        fn()
    torch.npu.synchronize()
    metric_enum = getattr(AiCMetrics, metric)
    cfg = _ExperimentalConfig(
        profiler_level=ProfilerLevel.Level1,
        aic_metrics=metric_enum,
        l2_cache=l2_cache,
    )
    # The profiler's schedule needs at least one warmup step to emit
    # ``op_summary`` on this CANN stack; the external warmup above only fills
    # caches.  One extra profiled step is therefore intentional.
    active = max(1, active)
    sch = schedule(wait=0, warmup=1, active=active, repeat=1)
    with profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
        schedule=sch,
        experimental_config=cfg,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out)),
    ) as prof:
        for _ in range(active + 1):
            fn()
            torch.npu.synchronize()
            # Required by the schedule; without it the profiler stops in RECORD
            # and can leave an incomplete op_summary.
            prof.step()
    # Exporting the trace also flushes the CANN parser that emits op_summary.
    try:
        prof.export_chrome_trace(str(out / "trace.json"))
    except Exception:
        pass
    op_csv = _latest(out, "op_summary_*.csv")
    if op_csv is None:
        raise RuntimeError(f"profiler produced no op_summary under {out}")
    l2_csv = _latest(out, "l2_cache_*.csv")
    metrics = read_op_summary(op_csv, main_mem_scale=main_mem_scale, l2_path=l2_csv)
    rows = sorted((m.as_dict() for m in metrics.values()), key=lambda r: -r["duration_us"])
    total_us = sum(r["duration_us"] for r in rows)
    return {
        "metric": metric,
        "main_mem_scale": main_mem_scale,
        "op_summary": str(op_csv),
        "kernel_csv": str(kernel_csv) if (kernel_csv := _latest(out, "kernel_details*.csv")) else "",
        "out_dir": str(out),
        "total_us": round(total_us, 3),
        "ops": rows,
    }



def _op_class(name: str) -> str:
    low = str(name).lower()
    if any(k in low for k in ("hccl", "allreduce", "all_reduce", "alltoall", "all_to_all", "reduce_scatter", "allgather", "all_gather")):
        return "comm"
    if "conv" in low:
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


def profile_inference(
    fn: Callable[[], Any],
    out_dir: str | Path,
    *,
    warmup: int = 1,
    active: int = 2,
    tokens: int = 0,
    kind: str = "prefill",
    main_mem_scale: float = DEFAULT_MAIN_MEM_SCALE,
) -> dict[str, Any]:
    """One-shot generic profile: memory + pipe + per-step launch/gap metrics.

    Two profiler runs are needed because this CANN stack exposes memory and pipe
    counters in separate groups.  The result is merged by op name, so callers do
    not have to care which counter came from which run.
    """
    root = Path(out_dir)
    mem = profile_ops(
        fn, root / "memory", warmup=warmup, active=active, metric="Memory",
        main_mem_scale=main_mem_scale,
    )
    ops = {op["name"]: dict(op) for op in mem["ops"]}
    pipe_warning = ""
    try:
        pipe = profile_ops(
            fn, root / "pipe", warmup=warmup, active=active, metric="PipeUtilization",
            main_mem_scale=main_mem_scale,
        )
        for op in pipe["ops"]:
            if op["name"] in ops:
                ops[op["name"]]["pipe"] = op.get("pipe") or {}
            else:
                ops[op["name"]] = dict(op)
    except Exception as exc:  # noqa: BLE001 - pipe is useful, not fatal
        pipe_warning = str(exc)
    merged = sorted(ops.values(), key=lambda x: -float(x.get("duration_us") or 0.0))
    total_us = sum(float(x.get("duration_us") or 0.0) for x in merged)
    read_bytes = sum(float(x.get("read_bytes") or 0.0) for x in merged)
    write_bytes = sum(float(x.get("write_bytes") or 0.0) for x in merged)
    kernel_csv = Path(mem.get("kernel_csv") or "")
    step_trace = _latest(root / "memory", "step_trace_time*.csv")
    steps: list[dict[str, Any]] = []
    if kernel_csv and kernel_csv.is_file():
        steps = read_kernel_steps(kernel_csv, main_mem_scale=main_mem_scale, step_trace_path=step_trace)
    return {
        "kind": kind,
        "metric": "Memory+PipeUtilization" if not pipe_warning else "Memory",
        "main_mem_scale": main_mem_scale,
        "tokens": int(tokens),
        "ops": merged,
        "steps": steps,
        "launch_count": int(sum(int(x.get("calls") or 0) for x in merged)),
        "by_class": {
            cls: {
                "ops": sum(1 for x in merged if _op_class(x["name"]) == cls),
                "duration_us": round(sum(float(x.get("duration_us") or 0.0) for x in merged if _op_class(x["name"]) == cls), 3),
                "read_gb": round(sum(float(x.get("read_bytes") or 0.0) for x in merged if _op_class(x["name"]) == cls) / 1e9, 4),
                "write_gb": round(sum(float(x.get("write_bytes") or 0.0) for x in merged if _op_class(x["name"]) == cls) / 1e9, 4),
            }
            for cls in ("matmul", "gather", "elementwise", "reduce", "conv", "comm", "other")
            if any(_op_class(x["name"]) == cls for x in merged)
        },
        "totals": {
            "duration_us": round(total_us, 3),
            "read_gb": round(read_bytes / 1e9, 4),
            "write_gb": round(write_bytes / 1e9, 4),
            "read_gb_per_token": round(read_bytes / 1e9 / tokens, 6) if tokens else 0.0,
            "write_gb_per_token": round(write_bytes / 1e9 / tokens, 6) if tokens else 0.0,
            "read_bw_gbs": round(read_bytes / (total_us * 1e-6) / 1e9, 3) if total_us else 0.0,
        },
        "pipe_warning": pipe_warning,
    }

def write_json(result: dict[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return p
