#!/usr/bin/env python3
"""v3 semantics layer for the monitor kernel/perf table -- offline, CPU only.

Why this exists
---------------
``table_v2`` was numerically right and *asserted the wrong thing*.  What was wrong is not
arithmetic but what the table claimed a reader should conclude:

1. **A sum of device busy time is not a wall-clock decomposition.**
   ``Σkernel = 12.735 ms/step`` > wall ``TPOT = 9.314`` looks like an error and is not: the kernels
   belong to three streams that run concurrently.  By ``task_types``:
   ``compute = AI_CORE + AI_VECTOR_CORE + MIX_AIC + MIX_AIV = 8.360`` (89.8 % of the wall clock),
   ``aicpu = AI_CPU = 2.858`` and ``comm = COMMUNICATION = 1.517`` run beside it.
   ``Σ/TPOT = 1.367`` is the overlap coefficient.  v2 had no task-type / stream / exposed-time
   column, so the #1 row (``HcclLaunchAicpuKernel``, 2.7054 ms, 29.0 %) looked like the biggest
   cost when it is ``AI_CPU``: asynchronous to AI Core, **off the critical path**.

2. **A utilization percentage must not be printed when the metric cannot apply.**
   v2 printed ``0.02 % of peak`` for AICPU/COMMUNICATION rows.  A reader concludes "2 % of peak,
   optimize it"; the truth is "this row writes an 8 KB task descriptor, has no matrix/vector/memory
   mover unit, and is off the critical path".  **A table that sends the reader to optimize a row
   that cannot be optimized is simply wrong**, so every utilization number now sits behind the
   applicability conditions, and a bare ``n/a`` is never printed without an adjacent full-sentence
   explanation of *why* there is no optimization headroom.

3. **A mean is not a per-call cost.**  mean/p50 is 2.16 for ``aclnnMatmul_MatMulV3`` (9.07 µs vs
   4.19 µs/call x 242 calls/step) and 1.57 for ``hcom_allReduce`` (one 7.5 ms call lifts the mean).

How the decision is made auditable
----------------------------------
* rows are ordered by **exposed time** (time actually on the critical path) descending;
* ``optimizable_ms = exposed_ms_step x (1 - achievable_util)`` where ``achievable_util`` is the
  **measured ceiling** (1.356 TB/s), never the 1.22 TB/s contractual peak;
* every row carries ``verdict`` (enum), ``continue_optimizing`` ("是"/"否") and ``explain``
  (a full Chinese sentence: what the row does, why the number is what it is, and why optimization
  stops -- or what would make it worth revisiting).

Honesty rule: sums are provable; *who* overlapped *whom* needs a timeline, so all
AICPU/COMMUNICATION rows carry only the shared upper bound ``≤ 0.954 ms`` (unallocated) and are
never given a made-up per-row exposure.

    tools/perf_table_semantics.py \
        --v2-json .work/qwen4/monitor_r2/analysis/1211_213849/table_v2.json \
        --kt-json .work/qwen4/monitor_r2/json/kt_pooled_1211_213849.json \
        --derived-json .work/qwen4/monitor_r2/analysis/1211_213849/derived.json \
        --out-json .work/qwen4/monitor_r2/analysis/1211_213849/table_v3.json \
        --out-md .work/qwen4/monitor_r2/analysis/1211_213849/table_v3.md
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

#: Contractual peak (docs/notes/kernel-design-and-env.md, R42) -- kept for comparison only.
PEAK_BW_TBPS = 1.22
PEAK_TFLOPS = 371.71
#: Measured ceiling of this machine: the *achievable* denominator.  1.356 TB/s is derive.py's
#: ``PEAK_ALT`` (the "1360 GB/s" tier: 1356 GB/s).  Using 1.360 exactly makes lm_head read 99.5 %
#: instead of 99.8 %; either way it stays below 100 %, so the conclusion is rounding-independent.
PEAK_BW_CEIL_TBPS = 1.356
PEAK_BW = PEAK_BW_TBPS * 1e12
PEAK_BW_CEIL = PEAK_BW_CEIL_TBPS * 1e12
PEAK_TF = PEAK_TFLOPS * 1e12

#: Bandwidth-delay product (BDP) of the collective path: below ``fixed cost x achievable
#: bandwidth`` a collective is a launch, not a transfer, so a bandwidth percentage for it is
#: physically meaningless (12.43 µs x 797 GB/s ~= 9.91 MB per call).
COLLECTIVE_FIXED_US = 12.43
COLLECTIVE_BW_GBPS = 797.0
BANDWIDTH_DELAY_PRODUCT_BYTES = COLLECTIVE_FIXED_US * 1e-6 * COLLECTIVE_BW_GBPS * 1e9

#: The three streams.  ``compute`` is the critical path; the other two are asynchronous to it.
COMPUTE_TASK_TYPES = ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV")
AICPU_TASK_TYPES = ("AI_CPU",)
COMM_TASK_TYPES = ("COMMUNICATION",)
STREAMS = ("compute", "aicpu", "comm", "other")

NO_UNIT_TASK_TYPES = frozenset(AICPU_TASK_TYPES) | frozenset(COMM_TASK_TYPES)
#: Descriptive string kept for continuity with v2's wording.
NA_REASON_LEGACY = "no_cube/dma/vec_unit_on_aicpu"

#: Machine-readable codes for "why this column has no number".
NA_REASONS = (
    "no_such_unit",             # the task type has no such unit
    "not_on_critical_path",     # off the critical path -> no wall-clock lever
    "payload_below_reuse_law",  # per-call payload below the BDP -> latency bound
    "no_bytes",                 # no bytes/step at all
    "no_flops_class",           # not a GEMM/attention class
    "not_bandwidth_bound",      # achievable utilization < 10 % -> bandwidth is not the constraint
)
VERDICTS = (
    "optimize",                 # conditions hold, optimizable >= 0.05 ms AND reachable
    "no_headroom",              # conditions hold, headroom below the acceptance threshold
    "not_on_critical_path",     # off the critical path (exposure 0 / shared upper bound only)
    "metric_not_applicable",    # no unit / no payload metric for this row
    "payload_too_small",        # collective payload below the BDP
    # The sixth value exists because the five above would lie: a row can have real headroom that
    # no kernel change can cash (batch-1 GEMM, launch-bound row).  Calling that "no_headroom"
    # would repeat the earlier mistake in the opposite direction.
    "not_reachable",
)
#: A row must beat this to be an optimization candidate (contract: 0.05 ms/step).
OPTIMIZABLE_MIN_MS = 0.05
#: Fixed cost of one NPU graph node on this machine (measured; per-kernel dispatch floor).
LAUNCH_FLOOR_US = 19.3
#: Idle gap of one Event on this machine (measured).
EVENT_GAP_US = 8.09
#: Roofline ridge point: 371.71 TFLOPS / 1.356 TB/s ~= 274 FLOP/byte.  Below it a kernel is
#: bandwidth-bound by construction, so ``1 - util`` measures the *shape*, not the kernel.
RIDGE_FLOPS_PER_BYTE = PEAK_TF / PEAK_BW_CEIL
#: Bytes that the launch floor alone could stream at the measured ceiling (~26.2 MB).
BYTES_PER_LAUNCH_FLOOR = LAUNCH_FLOOR_US * 1e-6 * PEAK_BW_CEIL
#: A call moving less than a tenth of that (~2.6 MB) cannot be bandwidth-bound: at 1360 GB/s the
#: transfer would last 1.9 µs, an order of magnitude below the 19.3 µs dispatch floor.
LAUNCH_SMALL_BYTES = 0.1 * BYTES_PER_LAUNCH_FLOOR
#: ... unless it demonstrably moves data fast: at >= 40 % of the ceiling it is transfer-bound.
LAUNCH_BW_EXEMPT_PCT = 40.0
#: Reachability labels: whether ``optimizable_ms`` can actually be cashed by a kernel change.
REACHABILITY = (
    "可实施（implementation-limited）",
    "需改变批处理形态（requires_different_batching）",
    "受发射开销限制（launch-overhead-bound）",
)
REACH_IMPL, REACH_BATCH, REACH_LAUNCH = REACHABILITY
#: Below this share of the achievable ceiling, bandwidth is not the binding constraint.
UTIL_RELEVANT_PCT = 10.0
#: Anything below this mean/p50 is a flat distribution; above it, the mean is tail-driven.
TAIL_RATIO_MIN = 1.5

#: One sentence the table must carry so ``Σ > TPOT`` cannot be read as a bug.
READ_DECLARATION = (
    "Σkernel 是三条流的设备忙时分解（device busy-time breakdown），不是墙钟分解；"
    "Σ/TPOT 是重叠系数（overlap coefficient）"
)

#: Task-type -> what the row actually executes on, for the explanation column.
UNIT_TEXT = {
    "AI_CORE": "AI Core 的矩阵单元（cube）",
    "AI_VECTOR_CORE": "AI Core 的向量单元（vector）",
    "MIX_AIC": "AI Core 的混合任务（cube + vector，MIX_AIC）",
    "MIX_AIV": "AI Core 的混合任务（cube + vector，MIX_AIV）",
    "AI_CPU": "片上 AI CPU（ARM 核群）",
    "COMMUNICATION": "通信引擎（HCCL 集合通信）",
}
#: v2 pipeline labels in industry wording (never print the raw invented strings).
BOTTLENECK_TEXT = {
    "带宽受限": "受 HBM 带宽限制（bandwidth-limited）",
    "占用受限": "受并行度限制（occupancy-limited）",
    "延迟受限(固定开销)": "受发射固定开销限制（launch-latency-limited）",
    "算力受限": "受算力限制（compute-limited）",
}
BOUND_KIND_TEXT = {
    "bandwidth_bound": "受 HBM 带宽限制（bandwidth-bound）",
    "occupancy_bound": "受并行度限制（occupancy-bound）",
    "latency_bound": "受发射固定开销限制（latency-bound）",
    "compute_bound": "受算力限制（compute-bound）",
    "unknown": "未判定",
}

#: Column dictionary: Chinese full name + English gloss, one sentence each.
COLUMNS = {
    "v2_rank": "该行在 table_v2 里的原序号（v2 rank），用于和 P5 对照；v3 的行序按暴露时间重排。",
    "task_type": "该行的调度任务类型（task type，来自 CSV 的 Task Type 列），决定它属于哪条流、有没有矩阵/向量/内存搬运单元。",
    "stream": "流（stream）：compute = AI_CORE/AI_VECTOR_CORE/MIX_AIC/MIX_AIV；aicpu = AI_CPU；comm = COMMUNICATION。",
    "stream_ms": "该流所有行的设备忙时（device busy time）之和；同一流的每一行印同一个数。",
    "exposed_ms_step": "暴露时间（exposed time，未被掩盖的时间）：该行真正占用墙钟的时间；计算流行记满额，异步行只给共享上界。",
    "exposed_state": "关键路径状态（critical-path status）：PROVABLE = 由各流忙时与 TPOT 直接推出；UNVERIFIED = 只能给流级上界。",
    "exposed_display": "表里显示的形式；异步行是“≤0.954 ms（未分配，不可逐行归因）”，不是 0、也不是分配值。",
    "optimizable_ms": "可回收时间（optimizable time）= 暴露时间 x (1 − 可达利用率)：假设该行能达到实测带宽上限时的上界，只在带宽可见、暴露大于 0 且可达性 = 可实施 时给数。",
    "optimizable_theoretical_ms": "同一公式的理论上界，不论可达性；仅供对照与审计，不进入任何排序或候选合计。",
    "reachability": "可达性（reachability）：可实施 / 需改变批处理形态 / 受发射开销限制 —— 这个上界能不能靠改核兑现。",
    "potential_ms_if_batched": "若把批处理形态改到“多 token 共享一次权重读取”才能获得的潜在收益（需调度改动，不算算子优化）。",
    "launch_overhead_share_pct": "发射开销占比（launch overhead share）= 19.3 µs graph 单节点地板 / 单次均值，封顶 100%（100% 表示地板本身已超过实测单次时间）。",
    "achievable_util": "可达利用率（achievable utilization）= bw_pct_1360 / 100，封顶 1.0。",
    "verdict": "判决（verdict）：optimize / no_headroom / not_on_critical_path / metric_not_applicable / payload_too_small。",
    "continue_optimizing": "是否继续优化：只允许“是”或“否”；“是”的集合恒等于可回收时间 ≥ 0.05 ms 的集合。",
    "explain": "根因与理由：整句说明这一行在做什么、数字为什么是现在这个值、以及为什么停止优化（或什么条件下重新值得做）。",
    "overlap_excess_ms": "重叠溢出量（overlap excess）= Σ设备忙时 − TPOT：可证明的“至少这么多忙时与别的忙时并行”，不属于任何一行。",
    "bw_pct": "达峰带宽百分比（achieved bandwidth as % of the 1.22 TB/s contractual peak）；适用条件缺一即不输出数值。",
    "bw_pct_1360": "同上，分母换成 1.356 TB/s 实测上限（measured ceiling）；两列并列才看得出 1.22 不是可达读上限。",
    "bw_pct_measured": "未经适用条件筛选的原始测量值（raw measurement），仅供审计，不进入任何排序。",
    "payload_per_call_bytes": "每次调用载荷（payload per call）= bytes/步 ÷ calls/步；集合通信行用它对照带宽时延积（BDP）。",
    "mean_over_p50": "均值与中位数之比（mean / p50）：≥1.5 说明均值被中位以上的调用抬起（长尾主导）。",
    "tail_ms_step": "长尾时间（tail time）= 设备忙时 − 每步调用次数 x 中位单次耗时 / 1000。",
    "tail_share_pct": "长尾占比（tail share）= 长尾时间 / 设备忙时，即该行成本里来自中位以上调用的比例。",
    "p90_us": "90 分位单次耗时（p90 per call）。",
    "max_us": "最大单次耗时（max per call）。",
    "cube_pct": "矩阵单元占用率（cube occupancy，AI Core）；只在有该单元且在关键路径上时给数。",
    "dma_pct": "内存搬运引擎占用率（MTE2 occupancy，即通常所说的 dma 通道）。",
    "vec_pct": "向量单元占用率（vector occupancy，AI Core）。",
    "flops_pct": "浮点算力利用率（achieved FLOPs as % of 371.71 TFLOPS peak）。",
    "n/a_reason": "该行主指标没有数值的机器可读原因（enum）；必须与相邻整句解释同时出现。",
    "na_reasons": "逐列的机器可读原因（bw_pct / cube_pct / dma_pct / vec_pct / flops_pct），互不覆盖。",
    "bound_kind": "约束类型（binding constraint）：受带宽 / 并行度 / 发射固定开销 / 算力限制。",
}


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def norm_task_types(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw] if raw else []
    return [str(x) for x in raw if x]


def stream_of(task_types: Iterable[str]) -> str:
    ts = set(norm_task_types(list(task_types)))
    if not ts:
        return "other"
    if ts <= set(COMPUTE_TASK_TYPES):
        return "compute"
    if ts == set(AICPU_TASK_TYPES):
        return "aicpu"
    if ts == set(COMM_TASK_TYPES):
        return "comm"
    return "other"


def has_unit(task_types: Iterable[str]) -> bool:
    """False for task types with no matrix/vector/memory-mover unit."""
    return not (set(norm_task_types(list(task_types))) & NO_UNIT_TASK_TYPES)


def is_collective(row: dict[str, Any]) -> bool:
    """True for rows whose payload is a collective payload (the BDP test applies).

    ``COMMUNICATION`` is the collective task type; the HCCL *launch* rows are ``AI_CPU`` with
    ``bytes_kind == "assumed-payload"`` and move the same 8 KB per call, so they must be judged by
    the same law -- that is exactly the row that got optimized for the wrong reason.
    """
    if set(norm_task_types(row.get("task_types"))) == set(COMM_TASK_TYPES):
        return True
    return str(row.get("bytes_kind") or "") == "assumed-payload"


def per_call_bytes(row: dict[str, Any]) -> float | None:
    b, c = row.get("bytes_step"), row.get("calls_step")
    if not b or not c:
        return None
    return float(b) / float(c)


# --------------------------------------------------------------------------- #
# Rates and applicability conditions
# --------------------------------------------------------------------------- #
def bw_pct(bytes_step: float | None, ms_step: float | None,
           peak: float = PEAK_BW) -> float | None:
    """``100 x bytes / (time x peak)`` -- the only bandwidth definition used here."""
    if not bytes_step or not ms_step:
        return None
    return 100.0 * bytes_step / (ms_step * 1e-3 * peak)


def flops_pct(flops_step: float | None, ms_step: float | None) -> float | None:
    if not flops_step or not ms_step:
        return None
    return 100.0 * flops_step / (ms_step * 1e-3 * PEAK_TF)


def gate_bw(row: dict[str, Any], exposed: float) -> tuple[float | None, str | None]:
    """The bandwidth percentage, or ``(None, code)`` -- never a rankable number when invalid.

    Applicability conditions, checked in the order they are reported:

    1. the payload exists (``no_bytes``);
    2. a collective payload reaches the bandwidth-delay product (``payload_below_reuse_law``) --
       8 KB per call is a launch, not a transfer, and printing "0.02 % of peak" is what misled;
    3. the row is on the critical path (``not_on_critical_path``);
    4. bandwidth is what limits the row.  For a collective that is condition 2; for every other
       task type the test is the achieved share of the **measured** ceiling: below
       ``UTIL_RELEVANT_PCT`` the row is latency- or compute-bound and ``1 - util`` is not
       headroom (a 1.7 KB/call vector kernel "at 0.02 % of peak" has no bandwidth to optimize).
    """
    b = row.get("bytes_step")
    if not b or not row.get("ms_step"):
        return None, "no_bytes"
    pc = per_call_bytes(row)
    if is_collective(row) and (pc is None or pc < BANDWIDTH_DELAY_PRODUCT_BYTES):
        return None, "payload_below_reuse_law"
    if exposed <= 0.0:
        return None, "not_on_critical_path"
    v_ceil = bw_pct(b, row.get("ms_step"), PEAK_BW_CEIL)
    if not is_collective(row) and (v_ceil is None or v_ceil < UTIL_RELEVANT_PCT):
        return None, "not_bandwidth_bound"
    return bw_pct(b, row.get("ms_step"), PEAK_BW), None


def gate_unit(row: dict[str, Any], exposed: float) -> str | None:
    """Code for why a cube/MTE2/vector/FLOPs column has no number (or ``None``)."""
    if not has_unit(row.get("task_types")):
        return "no_such_unit"
    if exposed <= 0.0:
        return "not_on_critical_path"
    return None


def achievable_util(row: dict[str, Any]) -> float | None:
    """``min(1, bw_pct_1360 / 100)`` -- the measured ceiling, not the 1.22 TB/s peak."""
    v = row.get("bw_pct_1360")
    if not isinstance(v, (int, float)):
        return None
    return min(1.0, float(v) / 100.0)


def compute_optimizable(row: dict[str, Any]) -> tuple[float | None, str | None]:
    """``exposed x (1 - achievable_util)`` ms/step, or ``(None, code)``."""
    util = achievable_util(row)
    if util is None:
        return None, (row.get("na_reasons", {}).get("bw_pct") or "no_bytes")
    if util * 100.0 < UTIL_RELEVANT_PCT:
        return None, "not_bandwidth_bound"
    exposed = float(row.get("exposed_ms_step") or 0.0)
    if exposed <= 0.0:
        return None, "not_on_critical_path"
    return exposed * (1.0 - util), None


def is_dense_gemm(row: dict[str, Any]) -> bool:
    """A dense (non-grouped) GEMM family row -- the batch-1 weight-streaming shape."""
    fam = str(row.get("family") or "").strip().lower()
    return fam.endswith("gemm") and "grouped" not in fam and "moe" not in fam


def reachability_of(row: dict[str, Any]) -> tuple[str, str]:
    """``(label, code)``: can ``optimizable_ms`` be cashed by changing the kernel?

    ``optimizable_ms`` assumes the row reaches the measured bandwidth ceiling.  For some rows
    that assumption is physically false, and treating it as revenue is the mirror image of the
    earlier error (a threshold above the reachable ceiling killed a feasible plan):

    * ``受发射开销限制``: one call is shorter than the dispatch floor.  The criterion is physical:
      the payload is below a tenth of what the floor alone could stream (~2.6 MB), *and* the row
      does not demonstrably move data fast (measured bandwidth < 40 % of the ceiling).  The
      bandwidth ceiling is simply not the right denominator for such a call.
    * ``需改变批处理形态``: a dense GEMM at decode time.  One token per call means every call
      must read the whole weight matrix to produce a single vector, so the arithmetic intensity
      is ~1 FLOP/byte against a 274 FLOP/byte ridge: the ceiling is set by the batching shape,
      not by the kernel.  Reaching ~1360 GB/s needs more tokens per weight read.
    * ``可实施``: everything else -- the binding constraint is parallelism/dispatch overhead and
      the per-sample work does not grow with the batch, so a kernel change can approach the
      ceiling.
    """
    pc = per_call_bytes(row) or 0.0
    bw = row.get("bw_pct_1360_measured")
    small = pc < LAUNCH_SMALL_BYTES
    slow = bw is None or bw < LAUNCH_BW_EXEMPT_PCT
    if small and slow:
        return REACH_LAUNCH, "launch_overhead_bound"
    if is_dense_gemm(row) and not small and not slow:
        return REACH_BATCH, "requires_different_batching"
    return REACH_IMPL, "implementation_limited"


def bound_kind_of(row: dict[str, Any]) -> str:
    if row.get("na_reasons", {}).get("bw_pct") == "payload_below_reuse_law":
        return "latency_bound"
    mapping = {"带宽受限": "bandwidth_bound", "占用受限": "occupancy_bound",
               "算力受限": "compute_bound", "延迟受限(固定开销)": "latency_bound"}
    return mapping.get(str(row.get("bottleneck") or ""), "unknown")


def verdict_of(row: dict[str, Any], optimizable: float | None) -> str:
    """Exactly one verdict, chosen by the strongest blocker.

    Order: exposure first (a row that is not on the critical path cannot shorten the step no
    matter how good it gets -- that is the ``HcclLaunchAicpuKernel`` lesson), then "no metric at
    all", then "collective payload below the BDP", then the headroom test.
    """
    reasons = row.get("na_reasons", {})
    if float(row.get("exposed_ms_step") or 0.0) <= 0.0:
        return "not_on_critical_path"
    if not has_unit(row.get("task_types")) or reasons.get("bw_pct") == "no_bytes":
        return "metric_not_applicable"
    if reasons.get("bw_pct") == "payload_below_reuse_law":
        return "payload_too_small"
    if (row.get("reachability_code") != "implementation_limited"
            and optimizable is not None and optimizable >= OPTIMIZABLE_MIN_MS):
        return "not_reachable"
    if optimizable is not None and optimizable >= OPTIMIZABLE_MIN_MS:
        return "optimize"
    return "no_headroom"


def verdict_reasons(row: dict[str, Any], optimizable: float | None) -> list[str]:
    """Every applicable reason, so nothing is lost by collapsing to one verdict."""
    reasons = row.get("na_reasons", {})
    out: list[str] = []
    if float(row.get("exposed_ms_step") or 0.0) <= 0.0:
        out.append("not_on_critical_path")
    if not has_unit(row.get("task_types")) or reasons.get("bw_pct") == "no_bytes":
        out.append("metric_not_applicable")
    if reasons.get("bw_pct") == "payload_below_reuse_law":
        out.append("payload_too_small")
    if (row.get("reachability_code") != "implementation_limited"
            and optimizable is not None and optimizable >= OPTIMIZABLE_MIN_MS):
        out.append("not_reachable")
    out.append("optimize" if (optimizable is not None and optimizable >= OPTIMIZABLE_MIN_MS
                              and row.get("reachability_code") == "implementation_limited")
               else "no_headroom")
    return out


# --------------------------------------------------------------------------- #
# Explanation column -- a full sentence, never a bare code
# --------------------------------------------------------------------------- #
def _fmt_payload(b: float | None) -> str:
    if not b:
        return "无载荷记录"
    return f"{b/1e6:,.2f} MB" if b >= 1e6 else f"{b/1e3:,.1f} KB"


def explain_row(r: dict[str, Any], ctx: dict[str, Any]) -> str:
    """Build the ``explain`` sentence: what it does, why the number is that, why stop here."""
    tpot = ctx["tpot_ms"]
    compute = ctx["compute_ms"]
    excess = ctx["overlap_excess_ms"]
    budget = ctx["non_compute_budget_ms"]
    bdp = BANDWIDTH_DELAY_PRODUCT_BYTES
    tt = r.get("task_type", "")
    unit = UNIT_TEXT.get(tt, f"{tt} 任务")
    payload = _fmt_payload(r.get("payload_per_call_bytes"))
    mean_us = r.get("mean_us") or 0.0
    calls = float(r.get("calls_step") or 0.0)
    ms = float(r.get("ms_step") or 0.0)
    reasons = r.get("na_reasons", {})
    bwp = r.get("bw_pct")
    bwp1360 = r.get("bw_pct_1360")
    bottleneck = BOTTLENECK_TEXT.get(str(r.get("bottleneck") or ""), "未判定的瓶颈")
    verdict = r.get("verdict")

    family = str(r.get("family") or "")
    head = (f"该核 `{r['kernel']}` 每步调用 {calls:.2f} 次、单次均值 {mean_us:.1f} µs"
            f"（设备忙时 {ms:.4f} ms/步，归属 {r.get('stream')} 流），执行单元是{unit}，"
            f"属于{family}类；")

    # The *raw* measurement is always available for rows that have bytes; use it in the prose so
    # the sentence carries a real number instead of the gated marker.
    meas = r.get("bw_pct_1360_measured")
    if not has_unit(r.get("task_types")):
        what = ("任务描述符（task descriptor）" if "HCCL" in family
                else "元数据/索引（metadata）")
        body = (f"每次调用只写入/搬运 {payload} 的{what}，远低于集合通信的带宽时延积"
                f"（bandwidth-delay product, BDP = {bdp/1e6:.2f} MB），并且该任务类型"
                f"没有矩阵单元、向量单元与内存搬运引擎（MTE2），用 HBM 峰值带宽作分母"
                f"与它的工作没有物理关系。")
    elif meas is None:
        body = (f"这一行在本次采集里没有 bytes/步，拿不到载荷也就没有可优化的带宽分母；"
                f"它的设备忙时 {ms:.4f} ms/步 是测量值，但无法判断其中有多少是带宽、"
                f"有多少是固定开销。")
    elif isinstance(meas, (int, float)) and meas < UTIL_RELEVANT_PCT:
        body = (f"单次载荷 {payload}、达峰带宽只有 {meas:.2f}%（1.356 TB/s 实测上限作分母），"
                f"真正的绑定约束是{bottleneck}，提升 HBM 带宽不会改变这一行。")
    elif isinstance(meas, (int, float)):
        body = (f"单次载荷 {payload}、达峰带宽 {meas:.1f}%（1.356 TB/s 实测上限作分母；"
                f"1.22 TB/s 契约峰值下为 {bwp:.1f}%），瓶颈是{bottleneck}，"
                f"载荷、时间与带宽三者自洽。")
    else:
        body = (f"这一行的带宽分母不成立（{reasons.get('bw_pct') or 'unknown'}），"
                f"单次载荷 {payload}，不足以让带宽成为约束。")

    if verdict == "optimize":
        opt = r.get("optimizable_ms")
        tail = (f"**继续优化**：把达峰带宽从 {bwp1360:.1f}% 提到实测上限可回收 "
                f"{opt:.4f} ms/步（= 暴露时间 {r['exposed_ms_step']:.4f} ms x "
                f"(1 − {r['achievable_util']:.3f})），占墙钟 "
                f"{100*opt/tpot:.1f}%；它此刻在关键路径上，改它才能缩短一步。")
    elif verdict == "not_on_critical_path":
        tail = (f"它异步于 AI Core：计算流在 {tpot:.3f} ms 的一步里独占 {compute:.3f} ms"
                f"（{100*compute/tpot:.1f}%），三条流设备忙时相加超出一步 {excess:.3f} ms，"
                f"证明存在重叠，所以这一行**不在关键路径上**（off the critical path），"
                f"只共享 ≤{budget:.3f} ms 的未分配上界（未分配，不可逐行归因）；"
                f"继续优化它不会缩短一步，停在这里 —— 除非下一轮的时间轴（每核 start/end 偏移）"
                f"证明它有真实暴露。")
    elif verdict == "metric_not_applicable":
        tail = (f"没有可优化的分母（{reasons.get('bw_pct') or 'no metric'}）：停在这一步，"
                f"等下一轮采集补上 bytes/步 或核时间轴后重新评估，而不是现在硬算一个百分比。")
    elif verdict == "not_reachable" and r.get("reachability_code") == "requires_different_batching":
        opt = r.get("potential_ms_if_batched") or 0.0
        tail = (f"**不继续（不可兑现）**：解码时每次调用只处理 1 个 token，每个矩阵乘都必须"
                f"读完整权重矩阵（{payload}）只为产生一个向量，算术强度只有约 1 FLOP/byte，"
                f"远低于本机脊点 {RIDGE_FLOPS_PER_BYTE:.0f} FLOP/byte"
                f"（371.71 TFLOPS / 1.356 TB/s），所以它的可达带宽由这个形态决定，"
                f"而不是 1360 GB/s；要接近上限必须让更多 token 共享同一次权重读取"
                f"（连续批/更大 batch），那是调度与批处理形态的改动，不属于算子优化。"
                f"按带宽上界折算的潜在收益 {opt:.4f} ms/步记在 `potential_ms_if_batched` 里，"
                f"不进候选表。")
    elif verdict == "not_reachable" and r.get("reachability_code") == "launch_overhead_bound":
        xfer_us = (r.get("payload_per_call_bytes") or 0.0) / PEAK_BW_CEIL * 1e6
        share = r.get("launch_overhead_share_pct") or 0.0
        tail = (f"**不继续（不可兑现）**：单次 {mean_us:.2f} µs、每次只搬 {payload}，"
                f"即使跑满 1360 GB/s 也只值 {xfer_us:.2f} µs，低于本机 {LAUNCH_FLOOR_US:g} µs 的"
                f"graph 单节点发射地板（Event 空转间隔 {EVENT_GAP_US:g} µs），所以单次时间被固定的"
                f"发射/下发开销占据，用带宽上限作分母不适用（发射开销占比 "
                f"{share:.0f}%，原始比值 {r.get('launch_floor_ratio') or 0:.2f}x）；"
                f"停在这里：除非把这一族的调用次数合并下来（更少的核或更长的单次），"
                f"否则减少字节或提高带宽都不会改变一步的时长。")
    elif verdict == "payload_too_small":
        tail = (f"单次载荷低于带宽时延积（BDP），这一行是发射而不是传输；"
                f"停在载荷放大这一步，只有当单次载荷达到 {bdp/1e6:.2f} MB 以上时重新评估。")
    else:  # no_headroom
        opt = r.get("optimizable_ms")
        if isinstance(opt, (int, float)):
            tail = (f"**不继续**：可回收时间上限只有 {opt:.4f} ms/步，低于 "
                    f"{OPTIMIZABLE_MIN_MS:g} ms 的验收门槛（acceptance threshold），"
                    f"即使跑满实测上限也换不回来；停在这里，除非 {r.get('family', '')} 的"
                    f"调用次数或每次载荷的构成发生变化。")
        elif isinstance(meas, (int, float)):
            tail = (f"**不继续**：带宽不是这一行的约束（达峰带宽 {meas:.2f}% < "
                    f"{UTIL_RELEVANT_PCT:g}%），可回收时间为 0；停在这里，"
                    f"先解决它前面的发射/调度开销，再回头看带宽。")
        else:
            tail = (f"**不继续**：这一行没有可用的带宽分母（{reasons.get('bw_pct') or 'unknown'}），"
                    f"可回收时间无法计算；停在这里，等下一轮采集补齐 bytes/步 后再评估。")
    return head + body + tail


# --------------------------------------------------------------------------- #
# Device busy-time breakdown
# --------------------------------------------------------------------------- #
def build_ledger(rows: list[dict[str, Any]], tpot_ms: float) -> dict[str, Any]:
    """Three-stream device busy-time breakdown + the largest claim the sums can prove."""
    stream_ms = {s: 0.0 for s in STREAMS}
    stream_rows = {s: 0 for s in STREAMS}
    task_type_ms: dict[str, float] = {}
    for r in rows:
        s = r["stream"]
        stream_ms[s] += float(r.get("ms_step") or 0.0)
        stream_rows[s] += 1
        ts = r.get("task_types") or []
        n = max(1, len(ts))
        for t in ts:
            task_type_ms[t] = task_type_ms.get(t, 0.0) + float(r.get("ms_step") or 0.0) / n

    sigma = sum(stream_ms.values())
    compute = stream_ms["compute"]
    overlapped = sigma - compute
    compute_exposed = min(compute, tpot_ms)
    #: Two streams are never exposed at the same instant, so everything that is not compute can
    #: own at most the wall-clock time compute does not already own.
    non_compute_budget = max(0.0, tpot_ms - compute_exposed)
    return {
        "tpot_ms": tpot_ms,
        "sigma_ms": sigma,
        "stream_ms": dict(stream_ms),
        "stream_rows": dict(stream_rows),
        "task_type_ms": dict(sorted(task_type_ms.items(), key=lambda kv: -kv[1])),
        "overlap_coefficient": (sigma / tpot_ms) if tpot_ms else None,
        "overlap_excess_ms": sigma - tpot_ms,
        "compute_share_of_tpot": (compute / tpot_ms) if tpot_ms else None,
        "exposed_ms": {"compute": compute_exposed, "aicpu": 0.0, "comm": 0.0, "other": 0.0},
        "exposed_upper_bound_ms": {"compute": compute_exposed, "aicpu+comm": non_compute_budget},
        "non_compute_budget_ms": non_compute_budget,
        "overlapped_stream_ms": overlapped,
        "wall_unaccounted_ms": non_compute_budget,
        "provable": {
            "stream_ms": "各流逐行设备忙时求和（同一份表，不重新采集）",
            "sigma_ms": "三条流相加：这是设备忙时分解，不是墙钟分解",
            "overlap_coefficient": "Σ设备忙时 / TPOT",
            "overlap_excess_ms": "Σ − TPOT：可证明的“至少这么多忙时与别的忙时并行”",
            "compute_exposed_ms": "min(计算流设备忙时, TPOT)：计算流 ≤ TPOT 时全部落在墙钟内",
            "non_compute_budget_ms": "TPOT − 计算流设备忙时：AICPU + COMM 合计暴露时间的上界",
        },
        "unverified": {
            "who_exposed_the_overlap": (
                "哪条流/哪个核吃掉了重叠溢出量与这 0.954 ms —— 需要逐核 start/end 时间戳，"
                "本表不做逐行归因"
            ),
            "aicpu_exposed_ms": "只能给共享上界 ≤ non_compute_budget，不分配到行",
            "comm_exposed_ms": "同上",
            "per_row_exposed_non_compute": "异步流的逐行暴露时间不可证明，表里只出现上界",
        },
        "identity": (
            "exposed_aicpu+comm + idle = TPOT − compute_exposed = "
            f"{non_compute_budget:.4f} ms/步（左边两个都 ≥ 0，但谁也拿不到单独的证据）"
        ),
    }


# --------------------------------------------------------------------------- #
# Row annotation
# --------------------------------------------------------------------------- #
def annotate(
    rows: list[dict[str, Any]],
    tpot_ms: float,
    p90_by_kernel: dict[str, float] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Add the v3 columns to a copy of ``rows``; return ``(rows, ledger)``."""
    p90_by_kernel = p90_by_kernel or {}
    classified: list[dict[str, Any]] = []
    for i, item in enumerate(rows, 1):
        r = dict(item)
        tt = norm_task_types(r.get("task_types"))
        r["task_type"] = "+".join(tt) if tt else "unknown"
        r["task_types"] = tt
        r["stream"] = stream_of(tt)
        r["v2_rank"] = i
        classified.append(r)

    ledger = build_ledger(classified, tpot_ms)
    stream_ms = ledger["stream_ms"]
    compute = stream_ms["compute"]
    budget = ledger["non_compute_budget_ms"]

    out: list[dict[str, Any]] = []
    for src in classified:
        r = dict(src)
        s, tt = r["stream"], r["task_types"]
        ms = float(r.get("ms_step") or 0.0)
        calls = float(r.get("calls_step") or 0.0)
        r["stream_ms"] = stream_ms[s]

        # --- 1. exposed time ---------------------------------------------------------------
        if s == "compute":
            if compute <= tpot_ms:
                r["exposed_ms_step"] = ms
                r["exposed_state"] = "PROVABLE"
                r["exposed_display"] = f"{ms:.4f}"
                r["exposed_basis"] = (
                    f"计算流设备忙时 {compute:.4f} ≤ TPOT {tpot_ms:.4f}，整条流都在墙钟内；"
                    "同一流内核对不倒班，故逐行记满额"
                )
            else:
                r["exposed_ms_step"] = ms * (tpot_ms / compute) if compute else 0.0
                r["exposed_state"] = "UNVERIFIED"
                r["exposed_display"] = f"{r['exposed_ms_step']:.4f}"
                r["exposed_basis"] = (
                    f"计算流设备忙时 {compute:.4f} > TPOT {tpot_ms:.4f}：流级暴露时间 = TPOT"
                    "（可证明），逐行按比例摊分只是记账约定，谁真的在关键路径上需要时间戳"
                )
        else:
            r["exposed_ms_step"] = 0.0
            r["exposed_state"] = "UNVERIFIED"
            # The bound is shared by the whole asynchronous side and is NEVER allocated per row.
            r["exposed_display"] = f"≤{budget:.3f} ms（未分配，不可逐行归因）"
            r["exposed_bound_ms"] = budget
            r["exposed_basis"] = (
                f"{s} 流异步于计算流；暴露时间只有共享上界 non_compute_budget = "
                f"TPOT − 计算流 = {budget:.4f} ms，不分配到行"
            )
        r["exposed_pct"] = (100.0 * r["exposed_ms_step"] / tpot_ms) if tpot_ms else None
        exposed = float(r["exposed_ms_step"])

        # --- 2. applicability conditions ---------------------------------------------------
        r["payload_per_call_bytes"] = per_call_bytes(r)
        reasons: dict[str, str | None] = {}

        bwp, why = gate_bw(r, exposed)
        r["bw_pct_measured"] = bw_pct(r.get("bytes_step"), ms, PEAK_BW)
        r["bw_pct_1360_measured"] = bw_pct(r.get("bytes_step"), ms, PEAK_BW_CEIL)
        r["bw_pct"] = bwp if bwp is not None else "n/a"
        r["bw_pct_1360"] = (bw_pct(r.get("bytes_step"), ms, PEAK_BW_CEIL)
                            if bwp is not None else "n/a")
        reasons["bw_pct"] = why
        r["bw_basis"] = "dual-peak" if bwp is not None else "n/a"

        unit_why = gate_unit(r, exposed)
        if unit_why is not None:
            for col in ("cube_pct", "dma_pct", "vec_pct"):
                r[col] = "n/a"
                reasons[col] = unit_why
        else:
            for col in ("cube_pct", "dma_pct", "vec_pct"):
                r[col] = src.get(col)
                reasons[col] = None

        if unit_why is not None:
            r["flops_pct"] = "n/a"
            reasons["flops_pct"] = unit_why
        else:
            f = flops_pct(r.get("flops_step"), ms)
            r["flops_pct"] = f if f is not None else "n/a"
            reasons["flops_pct"] = None if f is not None else "no_flops_class"

        r["na_reasons"] = reasons
        na_cols = [c for c, w in reasons.items() if w]
        if reasons.get("bw_pct"):
            r["n/a_reason"] = reasons["bw_pct"]
        elif na_cols:
            r["n/a_reason"] = reasons[na_cols[0]]
        else:
            r["n/a_reason"] = None
        r["n/a_reason_detail"] = None if has_unit(tt) else NA_REASON_LEGACY
        r["bottleneck_cn"] = BOTTLENECK_TEXT.get(str(r.get("bottleneck") or ""), "未判定的瓶颈")

        # --- 3. tail ----------------------------------------------------------------------
        mean_us, p50_us = r.get("mean_us"), r.get("p50_us")
        if p50_us:
            r["mean_over_p50"] = (mean_us / p50_us) if mean_us else None
            r["tail_ms_step"] = ms - calls * p50_us / 1000.0
            r["tail_share_pct"] = (100.0 * r["tail_ms_step"] / ms) if ms else None
        else:
            r["mean_over_p50"] = r["tail_ms_step"] = r["tail_share_pct"] = None
        r["p90_us"] = p90_by_kernel.get(r["kernel"])
        r["max_us"] = r.get("max_us")

        # --- 4. optimizable time, verdict, continue/stop, explanation ---------------------
        opt, opt_why = compute_optimizable(r)
        r["optimizable_theoretical_ms"] = opt if opt is not None else "n/a"
        r["achievable_util"] = achievable_util(r)
        r["bound_kind"] = bound_kind_of(r)
        r["reachability"], r["reachability_code"] = reachability_of(r)
        mean_cell = float(r.get("mean_us") or 0.0)
        r["launch_floor_ratio"] = (LAUNCH_FLOOR_US / mean_cell) if mean_cell else None
        r["launch_overhead_share_pct"] = (
            100.0 * min(1.0, LAUNCH_FLOOR_US / mean_cell) if mean_cell else None)
        if r["reachability_code"] == "implementation_limited":
            r["optimizable_ms"] = opt if opt is not None else "n/a"
            r["optimizable_reason"] = opt_why
            r["potential_ms_if_batched"] = None
        else:
            # The bandwidth upper bound is kept, but as an explicitly unreachable potential.
            r["optimizable_ms"] = "n/a"
            r["optimizable_reason"] = r["reachability_code"]
            r["potential_ms_if_batched"] = (
                opt if r["reachability_code"] == "requires_different_batching" else None)
        r["verdict"] = verdict_of(r, opt)
        r["verdict_reasons"] = verdict_reasons(r, opt)
        r["continue_optimizing"] = "是" if r["verdict"] == "optimize" else "否"
        r["explain"] = explain_row(r, {
            "tpot_ms": tpot_ms,
            "compute_ms": compute,
            "overlap_excess_ms": ledger["overlap_excess_ms"],
            "non_compute_budget_ms": budget,
        })
        out.append(r)

    # --- 5. order by exposed time, not by device busy time --------------------------------
    out.sort(key=lambda r: -float(r.get("exposed_ms_step") or 0.0))  # stable: ties keep v2 order
    return out, ledger


def tail_rows(rows: Iterable[dict[str, Any]],
              ratio_min: float = TAIL_RATIO_MIN) -> list[dict[str, Any]]:
    sel = [r for r in rows
           if (r.get("mean_over_p50") or 0.0) >= ratio_min
           and (r.get("tail_ms_step") or 0.0) > 0.0]
    return sorted(sel, key=lambda r: -(r["tail_ms_step"] or 0.0))


def optimize_candidates(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """ONLY rows with ``verdict == "optimize"``; nothing else may enter the candidate list."""
    sel = [r for r in rows if r.get("verdict") == "optimize"]
    return sorted(sel, key=lambda r: -(r.get("optimizable_ms") or 0.0))


# --------------------------------------------------------------------------- #
# Side rows (lm_head floor test) -- derived, never part of the 81-row breakdown
# --------------------------------------------------------------------------- #
def lm_head_side_row(derived: dict[str, Any], tpot_ms: float) -> dict[str, Any] | None:
    """The ``lm_head`` floor test as a table row, on both bandwidth denominators."""
    lm = (derived or {}).get("lm_head")
    if not lm:
        return None
    ms = float(lm["ms_step"])
    b = float(lm["bytes_step"])
    util = min(1.0, float(bw_pct(b, ms, PEAK_BW_CEIL)) / 100.0)
    opt = ms * (1.0 - util)
    row = {
        "kernel": "lm_head",
        "owner": "derived",
        "family": "lm_head 地板测试（floor test）",
        "in_ledger": False,
        "task_type": "AI_CORE",
        "task_types": ["AI_CORE"],
        "stream": "compute",
        "v2_rank": None,
        "calls_step": 1.0,
        "ms_step": ms,
        "share_pct": (100.0 * ms / tpot_ms) if tpot_ms else None,
        "bytes_step": b,
        "payload_per_call_bytes": b,
        "bw_pct": bw_pct(b, ms, PEAK_BW),
        "bw_pct_1360": bw_pct(b, ms, PEAK_BW_CEIL),
        "bw_pct_measured": bw_pct(b, ms, PEAK_BW),
        "bw_pct_1360_measured": bw_pct(b, ms, PEAK_BW_CEIL),
        "bw_basis": "dual-peak",
        "exposed_ms_step": ms,
        "exposed_state": "PROVABLE",
        "exposed_display": f"{ms:.4f}",
        "exposed_basis": "每步一次的稠密矩阵乘，落在计算流内；不参与 81 行的设备忙时分解",
        "exposed_pct": (100.0 * ms / tpot_ms) if tpot_ms else None,
        "cube_pct": None,
        "dma_pct": None,
        "vec_pct": None,
        "flops_pct": "n/a",
        "na_reasons": {"bw_pct": None, "cube_pct": None, "dma_pct": None, "vec_pct": None,
                       "flops_pct": "no_flops_class"},
        "n/a_reason": None,
        "source": "derive.py: [1,2048] x [124160,2048] bf16，每步一次，派生值（无 trace shape）",
        "derived_pct_of_1.22": lm.get("pct_of_1.22"),
        "derived_pct_of_1.356": lm.get("pct_of_1.356"),
        "GBps": lm.get("GBps"),
        "bound_kind": "bandwidth_bound",
        "bottleneck_cn": BOUND_KIND_TEXT["bandwidth_bound"],
        "achievable_util": util,
        "optimizable_ms": opt,
        "optimizable_reason": None,
        "optimizable_theoretical_ms": opt,
        "reachability": REACH_IMPL,
        "reachability_code": "implementation_limited",
        "potential_ms_if_batched": None,
        "launch_floor_ratio": LAUNCH_FLOOR_US / (ms * 1e3),
        "launch_overhead_share_pct": 100.0 * min(1.0, LAUNCH_FLOOR_US / (ms * 1e3)),
        "verdict": "optimize" if opt >= OPTIMIZABLE_MIN_MS else "no_headroom",
    }
    row["verdict_reasons"] = [row["verdict"]]
    row["continue_optimizing"] = "是" if row["verdict"] == "optimize" else "否"
    row["explain"] = (
        f"该核 `lm_head` 每步调用 1 次、单次 {ms*1e3:.1f} µs，执行在 AI Core 的矩阵单元（cube）上，"
        f"是词表投影矩阵乘（124160 x 2048 bf16）；单次载荷 {b/1e6:,.1f} MB，"
        f"达峰带宽 {row['bw_pct_1360']:.1f}%（1.356 TB/s 实测上限作分母），"
        f"1.22 TB/s 契约峰值下则是 {row['bw_pct']:.1f}%，超过 100% 说明契约峰值不是这台机器"
        f"可达的读上限。它不在 81 行的设备忙时分解里，只作双分母的旁证。")
    row["bw_pct_1360_error"] = (
        None if lm.get("pct_of_1.356") is None
        else row["bw_pct_1360"] - float(lm["pct_of_1.356"]))
    row["bw_pct_error"] = (
        None if lm.get("pct_of_1.22") is None else row["bw_pct"] - float(lm["pct_of_1.22"]))
    return row


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def fmt(x: Any, nd: int = 1, empty: str = "未记录（not recorded）") -> str:
    if x is None or isinstance(x, str):
        return empty if x is None else str(x)
    return f"{x:,.{nd}f}"


def fmt_signed(x: Any, nd: int = 4, empty: str = "未记录（not recorded）") -> str:
    if x is None or isinstance(x, str):
        return empty if x is None else str(x)
    if abs(float(x)) < 10 ** (-nd) / 2:
        return f"{0.0:,.{nd}f}"
    return f"{x:,.{nd}f}"


def upgrade(
    payload: dict[str, Any],
    tpot_ms: float | None = None,
    p90_by_kernel: dict[str, float] | None = None,
    derived: dict[str, Any] | None = None,
    from_path: str = "",
) -> dict[str, Any]:
    """Turn a v2 payload into a v3 payload (same rows, extra columns, extra sections)."""
    meta = dict(payload.get("meta") or {})
    tpot = float(tpot_ms if tpot_ms is not None else meta.get("unprofiled_tpot_ms") or 0.0)
    if not tpot:
        raise SystemExit("no TPOT: pass --tpot-ms or ensure meta.unprofiled_tpot_ms exists")
    rows, ledger = annotate(payload.get("rows") or [], tpot, p90_by_kernel)
    sides = [s for s in [lm_head_side_row(derived or {}, tpot)] if s]

    tails = tail_rows(rows)
    cands = optimize_candidates(rows)
    verdict_counts: dict[str, int] = {}
    for r in rows:
        verdict_counts[r["verdict"]] = verdict_counts.get(r["verdict"], 0) + 1
    summary = dict(payload.get("summary") or {})
    summary.update({
        "streams": ledger,
        "rows": len(rows),
        "sorted_by": "exposed_ms_step",
        "verdict_counts": verdict_counts,
        "continue_yes": sum(1 for r in rows if r["continue_optimizing"] == "是"),
        "optimize_candidates": [
            {"kernel": r["kernel"], "exposed_ms_step": r["exposed_ms_step"],
             "achievable_util": r["achievable_util"], "optimizable_ms": r["optimizable_ms"]}
            for r in cands
        ],
        "optimizable_ms_sum": sum(r["optimizable_ms"] for r in cands),
        "tail_rows": [
            {"kernel": r["kernel"], "mean_over_p50": r["mean_over_p50"],
             "tail_ms_step": r["tail_ms_step"], "tail_share_pct": r["tail_share_pct"]}
            for r in tails
        ],
        "reachability_counts": {lab: sum(1 for r in rows if r["reachability"] == lab)
                                for lab in REACHABILITY},
        "not_reachable": [
            {"kernel": r["kernel"], "reachability": r["reachability"],
             "optimizable_theoretical_ms": r["optimizable_theoretical_ms"],
             "potential_ms_if_batched": r.get("potential_ms_if_batched"),
             "launch_overhead_share_pct": r.get("launch_overhead_share_pct")}
            for r in rows if r["verdict"] == "not_reachable"
        ],
        "optimizable_ms_sum_if_all_reachable": sum(
            r["optimizable_theoretical_ms"] for r in rows
            if isinstance(r["optimizable_theoretical_ms"], float)
            and r["optimizable_theoretical_ms"] >= OPTIMIZABLE_MIN_MS),
        "tail_ms_step_sum": sum(r["tail_ms_step"] for r in tails),
        "tail_share_of_tpot_pct": 100.0 * sum(r["tail_ms_step"] for r in tails) / tpot,
        "side_rows": [r["kernel"] for r in sides],
    })
    meta_v3 = {
        **meta,
        "version": "v3",
        "tool": "tools/perf_table_semantics.py",
        "producer_tool": meta.get("tool", ""),
        "supersedes": from_path or "table_v2.json",
        "read_declaration": READ_DECLARATION,
        "tpot_ms": tpot,
        "sorted_by": "exposed_ms_step",
        "peaks": {"bw_tbps_contract": PEAK_BW_TBPS, "bw_tbps_ceiling": PEAK_BW_CEIL_TBPS,
                  "tflops": PEAK_TFLOPS},
        "bandwidth_delay_product": {
            "fixed_us": COLLECTIVE_FIXED_US, "achievable_GBps": COLLECTIVE_BW_GBPS,
            "payload_bytes": BANDWIDTH_DELAY_PRODUCT_BYTES,
        },
        "optimizable_min_ms": OPTIMIZABLE_MIN_MS,
        "util_relevant_pct": UTIL_RELEVANT_PCT,
        "na_reasons_enum": list(NA_REASONS),
        "verdicts_enum": list(VERDICTS),
        "reachability_enum": list(REACHABILITY),
        "launch_floor_us": LAUNCH_FLOOR_US,
        "event_gap_us": EVENT_GAP_US,
        "ridge_flops_per_byte": RIDGE_FLOPS_PER_BYTE,
        "launch_small_bytes": LAUNCH_SMALL_BYTES,
        "tail_ratio_min": TAIL_RATIO_MIN,
        "columns": COLUMNS,
        "next_capture": {
            "why": "逐行暴露时间与“那 3.421 ms 溢出归谁”都需要核时间轴；本表不给猜测值",
            "fields": ["每个核在一步内的 start/end 偏移（kernel start/end offset）",
                       "每步全部核区间的并集（per-step kernel union interval）",
                       "每条流的并集区间（per-stream union interval）"],
            "gives": ["idle = TPOT − union", "overlap = Σ设备忙时 − union",
                      "exposed_row = 该行区间 − 其它流区间（可测量，不再是默认 0）"],
        },
        "note": ("v3 只加列，不改 v2 的设备忙时、bytes/步、FLOPs/步 与族归属；"
                 "v2 保留作 P5 对照"),
    }
    return {"meta": meta_v3, "rows": rows, "side_rows": sides,
            "summary": summary, "columns": COLUMNS}


def render_md(payload: dict[str, Any]) -> str:
    meta = payload["meta"]
    rows = payload["rows"]
    sides = payload.get("side_rows") or []
    led = payload["summary"]["streams"]
    tpot = led["tpot_ms"]
    budget = led["non_compute_budget_ms"]
    md: list[str] = []
    add = md.append

    add(f"# monitor_r2 核性能表 v3（{meta.get('stamp', '')}）")
    add("")
    add(f"> **读法声明**：{READ_DECLARATION}。")
    add("> ")
    add("> **排序键 = 暴露时间（exposed time）降序**，不是设备忙时。设备忙时（device busy time）"
        "含与其他流的重叠，只作对照；`v2 序号` 保留 P5 对照。")
    add("> ")
    add(f"> **利用率只在适用条件（applicability conditions）全部成立时才给数**：① 该任务类型有该单元；"
        f"② 该行在关键路径上（暴露时间 > 0）；③ 载荷达到可见量级（集合通信 ≥ "
        f"{BANDWIDTH_DELAY_PRODUCT_BYTES/1e6:.2f} MB/次，其它任务类型 ≥ {UTIL_RELEVANT_PCT:g}% 可达利用率）。"
        "缺一条即不输出可排序的百分比，并在紧邻的“说明（为什么没有优化空间）”列用整句写清原因 —— "
        "0.02% 不是“利用率差”，而是“这个百分比对这一行不成立”。")
    add("> ")
    add(f"> 本表 {len(rows)} 行与 `table.md`/`table_v2.md` 是**同一批数**：设备忙时、`bytes/步`、"
        "`FLOPs/步`、族归属一个都没改；分母 = 同 session 未 profile 的 "
        f"**{tpot:.3f} ms/步**。")
    add("")

    # ---- 1. same busy-time breakdown -----------------------------------------------------
    add("## 1. 三条流的设备忙时分解（device busy-time breakdown）")
    add("")
    add("| 流（stream） | 任务类型（task types） | 行数 | 设备忙时（device busy time）ms/步 | "
        "占 Σ | 暴露时间（exposed time）ms/步 | 关键路径状态（critical-path status） |")
    add("|---|---|---:|---:|---:|---|---|")
    labels = {
        "compute": "AI_CORE + AI_VECTOR_CORE + MIX_AIC + MIX_AIV",
        "aicpu": "AI_CPU",
        "comm": "COMMUNICATION",
        "other": "其它（other）",
    }
    for s in STREAMS:
        n = led["stream_rows"].get(s, 0)
        if not n and s == "other":
            continue
        state = "可证明（PROVABLE）" if s == "compute" else "仅共享上界（UNVERIFIED）"
        shown = (f"{led['exposed_ms']['compute']:.4f}" if s == "compute"
                 else f"≤{budget:.3f}（未分配，不可逐行归因）")
        add(f"| **{s}** | {labels[s]} | {n} | {led['stream_ms'][s]:.4f} | "
            f"{100*led['stream_ms'][s]/led['sigma_ms']:.1f}% | {shown} | {state} |")
    add(f"| **Σ** | 三条流 | {len(rows)} | **{led['sigma_ms']:.4f}** | 100.0% | "
        f"{led['exposed_ms']['compute']:.4f} + ≤{budget:.3f} | 见各行（per row） |")
    add(f"| **TPOT（墙钟分母）** | 同 session 22 个未 profile 请求 | 不适用（not applicable） | "
        f"**{tpot:.4f}** | 100.0% | {tpot:.4f} | 可证明（PROVABLE） |")
    add("")
    add(f"- **重叠系数（overlap coefficient）Σ/TPOT = {led['overlap_coefficient']:.3f}**："
        f"{led['sigma_ms']:.4f} / {tpot:.4f}。>1 只说明设备忙时比墙钟长，不说明表算错。")
    add(f"- **计算流占墙钟 {100*led['compute_share_of_tpot']:.1f}%**"
        f"（{led['stream_ms']['compute']:.4f} / {tpot:.4f}）。")
    add(f"- **重叠溢出量（overlap excess）= Σ − TPOT = {led['overlap_excess_ms']:.4f}**：可证明的"
        "“至少这么多忙时与别的忙时并行”，属于整个分解，**不属于任何一行**。")
    add(f"- **异步流暴露上界 non_compute_budget = TPOT − 计算流 = {budget:.4f}**：AICPU + COMM "
        f"**合计**暴露时间的上界；所有异步行只印 `≤{budget:.3f} ms（未分配，不可逐行归因）`，"
        f"**不把 {budget:.3f} 分配到行**。")
    add(f"- 恒等式：`exposed_aicpu+comm + idle = {budget:.4f}`。")
    add("")
    add("按任务类型（task type）展开的设备忙时：")
    add("")
    add("| 任务类型（task type） | 设备忙时（device busy time）ms/步 | 占 Σ（share of Σ） |")
    add("|---|---:|---:|")
    for t, v in led["task_type_ms"].items():
        add(f"| `{t}` | {v:.4f} | {100*v/led['sigma_ms']:.1f}% |")
    add("")

    # ---- 2. provable vs not attributable -------------------------------------------------
    add("## 2. 证明边界：可证明的与不可逐行归因的")
    add("")
    add("| 物理量（quantity） | 值（value） | 状态（status） | 依据（basis） |")
    add("|---|---:|---|---|")
    add(f"| 各流设备忙时 | 计算流 {led['stream_ms']['compute']:.4f} / AICPU "
        f"{led['stream_ms']['aicpu']:.4f} / COMM {led['stream_ms']['comm']:.4f} | 可证明 | "
        "逐行设备忙时求和 |")
    add(f"| Σ 设备忙时 | {led['sigma_ms']:.4f} | 可证明 | 三条流相加 |")
    add(f"| TPOT 墙钟 | {tpot:.4f} | 可证明 | 同 session 22 个未 profile 请求 |")
    add(f"| 重叠系数 | {led['overlap_coefficient']:.3f} | 可证明 | Σ / TPOT |")
    add(f"| 重叠溢出量 | {led['overlap_excess_ms']:.4f} | 可证明 | Σ − TPOT（下界性质）|")
    add(f"| 计算流暴露时间 | {led['exposed_ms']['compute']:.4f} | 可证明 | min(计算流忙时, TPOT)，"
        "计算流 ≤ TPOT 则全部落在墙钟内 |")
    add(f"| **异步流暴露上界** | **{budget:.4f}** | 可证明 | TPOT − 计算流忙时 |")
    add(f"| AICPU / COMM 逐行暴露时间 | **≤{budget:.3f}（未分配）** | **不可逐行归因** | "
        "只给上界；逐行需要核时间轴 |")
    add(f"| 谁吃掉那 {led['overlap_excess_ms']:.4f} 的重叠溢出 | 无逐行归因（not attributable） | "
        "**不可逐行归因** | 需要逐核 start/end 偏移；**本表不按猜测分配** |")
    add("")
    add("计算流行记满额（该流整体在墙钟内，同一流内核对不倒班）；异步流行只印共享上界。"
        "未来若某次采集计算流忙时 > TPOT，流级暴露时间仍是 TPOT（可证明），逐行按比例摊分会被"
        "显式标成不可逐行归因，不会退回“看起来精确的猜测”。")
    add("")

    # ---- 3. table A: decision ------------------------------------------------------------
    add("## 3. 表 A：判决表（排序键 = 暴露时间降序）")
    add("")
    add("| # | v2 序号（v2 rank） | 核名（kernel） | 归属（owner） | 任务类型（task type） | "
        "流（stream） | 暴露时间（exposed time）ms/步 | 设备忙时（device busy time）ms/步 | "
        "占墙钟（share of wall clock）% | 可达利用率（achievable utilization）% | "
        "可回收时间（optimizable time）ms/步 | 可达性（reachability） | 判决（verdict） | "
        "是否继续优化 | 根因与理由 |")
    add("|---:|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|---|")
    for i, r in enumerate(rows, 1):
        util = r.get("achievable_util")
        util_txt = "无可达利用率（见根因与理由）" if util is None else f"{100*util:.1f}%"
        opt = r.get("optimizable_ms")
        if isinstance(opt, str):
            opt_txt = ("不可兑现（见根因与理由）"
                       if r["reachability_code"] != "implementation_limited"
                       else "不可计算（见根因与理由）")
        else:
            opt_txt = f"{opt:.4f}"
        add(f"| {i} | {r.get('v2_rank')} | `{r['kernel']}` | {r['owner']} | {r['task_type']} | "
            f"{r['stream']} | {r['exposed_display']} | {r['ms_step']:.4f} | "
            f"{r.get('share_pct') or 0:.2f}% | {util_txt} | {opt_txt} | {r['reachability']} | "
            f"**{r['verdict']}** | **{r['continue_optimizing']}** | {r['explain']} |")
    add("")
    add(f"`是否继续优化` 只取 **是 / 否**：`是` 的集合恒等于 `可回收时间 ≥ "
        f"{OPTIMIZABLE_MIN_MS:g} ms/步` 的集合，并且**恒为 `可达性 = 可实施` 的子集**（自检钉住）。"
        "`根因与理由` 是整句：这一行在做什么、数字为什么是现在这个值、以及为什么停止优化或"
        "什么条件下重新值得做。")
    add("")
    add(f"`可达性` 三值：**{REACH_IMPL}**（只缺实现，约束是并行度/调度开销，且每个样本的工作量"
        f"不随批大小变化）；**{REACH_BATCH}**（上限只在更多 token 共享同一次权重读取时才可达，"
        f"不是核实现问题）；**{REACH_LAUNCH}**（单次时间被 {LAUNCH_FLOOR_US:g} µs 的 graph "
        f"单节点发射地板 / {EVENT_GAP_US:g} µs 的 Event 空转间隔占据，带宽上限作分母不适用）。"
        "`可回收时间` 只有 `可实施` 行才有数 —— 这是**假设该行能达到实测带宽上限时的上界**，"
        "不是收益承诺。")
    add("")

    # ---- 4. table B: tail ----------------------------------------------------------------
    add("## 4. 表 B：长尾（均值与中位数的背离）")
    add("")
    add("| # | 核名（kernel） | 流（stream） | 每步调用次数（calls/step） | "
        "设备忙时（device busy time）ms/步 | 均值与中位数之比（mean/p50） | "
        "长尾时间（tail time）ms/步 | 长尾占比（tail share）% | 中位单次（p50）µs | "
        "90 分位单次（p90）µs | 最大单次（max）µs |")
    add("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for i, r in enumerate(rows, 1):
        add(f"| {i} | `{r['kernel']}` | {r['stream']} | {r['calls_step']:.2f} | "
            f"{r['ms_step']:.4f} | {fmt(r.get('mean_over_p50'), 2)} | "
            f"{fmt_signed(r.get('tail_ms_step'), 4)} | {fmt(r.get('tail_share_pct'), 1)} | "
            f"{fmt(r.get('p50_us'), 2)} | {fmt(r.get('p90_us'), 1)} | {fmt(r.get('max_us'), 1)} |")
    add("")
    add("长尾时间出现**负值**说明中位调用比均值更贵（分布多峰/左偏），该行不是长尾主导；"
        "公式不截断，负值原样保留。")
    add("")

    # ---- 5. table C: utilization under the applicability conditions ----------------------
    add("## 5. 表 C：利用率（适用条件全部成立之后才给数）")
    add("")
    add("| # | 核名（kernel） | 每次调用载荷（payload per call） | "
        "达峰带宽（% of 1.22 TB/s 契约峰值） | 达峰带宽（% of 1.356 TB/s 实测上限） | "
        "矩阵单元占用率（cube）% | 内存搬运引擎占用率（MTE2）% | 向量单元占用率（vector）% | "
        "浮点算力利用率（FLOPs % of peak） | 适用性判定（n/a_reason） | "
        "说明（为什么没有优化空间） |")
    add("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for i, r in enumerate(rows, 1):
        pc = r.get("payload_per_call_bytes")
        pcs = "无载荷记录（no payload）" if not pc else _fmt_payload(pc)
        na = r.get("n/a_reason") or "无（全部适用）"
        add(f"| {i} | `{r['kernel']}` | {pcs} | {fmt(r.get('bw_pct'), 2)} | "
            f"{fmt(r.get('bw_pct_1360'), 2)} | {fmt(r.get('cube_pct'), 1)} | "
            f"{fmt(r.get('dma_pct'), 1)} | {fmt(r.get('vec_pct'), 1)} | "
            f"{fmt(r.get('flops_pct'), 1)} | {na} | {r['explain']} |")
    add("")
    add(f"- 机器可读的原因枚举（enum）：`no_such_unit` / `not_on_critical_path` / "
        f"`payload_below_reuse_law`（单次载荷 < {BANDWIDTH_DELAY_PRODUCT_BYTES/1e6:.2f} MB）/ "
        "`not_bandwidth_bound` / `no_bytes` / `no_flops_class`；逐列原因在 JSON 的 `na_reasons`，"
        "每一行都配了整句说明，不存在“只有一格 n/a 没有解释”的情况。")
    add(f"- 带宽时延积（bandwidth-delay product, BDP）：{COLLECTIVE_FIXED_US} µs 固定开销 x "
        f"{COLLECTIVE_BW_GBPS:g} GB/s = **{BANDWIDTH_DELAY_PRODUCT_BYTES/1e6:.2f} MB/次**；"
        f"低于它的集合通信行按发射延迟处理。非集合通信行的等价条件是可达到峰带宽 ≥ "
        f"{UTIL_RELEVANT_PCT:g}%（否则由延迟或算力主导，`1 − 利用率` 不是可提升空间）。"
        "原始测量值保留在 JSON 的 `bw_pct_measured` 里，只供审计、不参与排序。")
    add("- 为什么两个分母都要有：`lm_head` 在 1.22 TB/s 下读出 110.9%（物理上不可能），在 "
        "1.356 TB/s 下读出 99.8%，所以 **1.22 TB/s 不是这台机器可达的读上限**；"
        "可达利用率统一用 1.356 TB/s 作分母。")
    add("")

    # ---- 6. optimize candidates ----------------------------------------------------------
    cands = optimize_candidates(rows)
    add("## 6. 优化候选（只有 `判决 = optimize` 的行，按可回收时间降序）")
    add("")
    if cands:
        add("| 核名（kernel） | 流（stream） | 暴露时间 ms/步 | 可达利用率% | 可回收时间 ms/步 | "
            "占墙钟% | 瓶颈 | 根因与理由 |")
        add("|---|---|---:|---:|---:|---:|---|---|")
        for r in cands:
            add(f"| `{r['kernel']}` | {r['stream']} | {r['exposed_ms_step']:.4f} | "
                f"{100*r['achievable_util']:.1f}% | {r['optimizable_ms']:.4f} | "
                f"{100*r['optimizable_ms']/tpot:.1f}% | {r['bottleneck_cn']} | {r['explain']} |")
        tot = sum(r["optimizable_ms"] for r in cands)
        add("")
        add(f"- 合计 **{tot:.4f} ms/步 = 墙钟的 {100*tot/tpot:.1f}%**，**只统计 `可达性 = 可实施` "
            "的行**。这是“全部跑到实测上限”的带宽上界，不是承诺；行内可达利用率就是它的放大系数。")
        allsum = payload["summary"]["optimizable_ms_sum_if_all_reachable"]
        add(f"- 对照：若把 `需改变批处理形态` 与 `受发射开销限制` 的行也算进来，上界是 "
            f"**{allsum:.4f} ms/步 = 墙钟的 {100*allsum/tpot:.1f}%** —— 但那部分不是算子能兑现的，"
            "所以不进候选。")
        add(f"- 验收标准（acceptance criteria）：`是否继续优化 = 是` 的集合与 `可回收时间 ≥ "
            f"{OPTIMIZABLE_MIN_MS:g} ms/步` 的集合**必须完全一致**，且必须是 `可达性 = 可实施` 的"
            "子集（自检钉住）；`判决 ≠ optimize` 的行**不得**出现在本节。")
    else:
        add("- 无（没有任何行同时满足适用条件、可达性与 ≥ 0.05 ms/步 的可回收时间）。")
    add("")

    # ---- 6b. unreachable upper bounds (for contrast, never candidates) --------------------
    unreachable = [r for r in rows if r["verdict"] == "not_reachable"]
    if unreachable:
        add("### 6.1 不可兑现的上界（对照，不算收益）")
        add("")
        add("| 核名（kernel） | 可达性（reachability） | 暴露时间 ms/步 | "
            "实测达峰带宽% | 可回收时间上界 ms/步 | 每次调用载荷 | 发射开销占比% | 停在这里的理由 |")
        add("|---|---|---:|---:|---:|---:|---:|---|")
        for r in sorted(unreachable, key=lambda x: -(x["optimizable_theoretical_ms"]
                                                     if isinstance(x["optimizable_theoretical_ms"], float)
                                                     else 0.0)):
            bound = r["optimizable_theoretical_ms"]
            bound_txt = f"{bound:.4f}" if isinstance(bound, float) else "n/a"
            pc = r.get("payload_per_call_bytes")
            add(f"| `{r['kernel']}` | {r['reachability']} | {r['exposed_ms_step']:.4f} | "
                f"{fmt(r.get('bw_pct_1360_measured'), 1)} | {bound_txt} | "
                f"{_fmt_payload(pc)} | {fmt(r.get('launch_overhead_share_pct'), 0)} | "
                f"{r['explain']} |")
        add("")
        add("这三类里，`需改变批处理形态` 的放大项记在 `potential_ms_if_batched`（要改调度/批处理），"
            f"`受发射开销限制` 的放大项不成立（单次时间由 {LAUNCH_FLOOR_US:g} µs 的固定开销主导）。"
            "两者都保留数字供对照，但**不是收益**。")
        add("")

    # ---- 7. side rows --------------------------------------------------------------------
    if sides:
        add("## 7. 旁证行（派生值，不计入 81 行的设备忙时分解）")
        add("")
        add("| 核名（kernel） | 来源 | 设备忙时 ms/步 | bytes/步 | 达峰带宽 % of 1.22 | "
            "达峰带宽 % of 1.356 | 可回收时间 ms/步 | 说明 |")
        add("|---|---|---:|---:|---:|---:|---:|---|")
        for r in sides:
            add(f"| `{r['kernel']}` | {r.get('source', '')} | {r['ms_step']:.4f} | "
                f"{r['bytes_step']/1e6:,.1f} MB | {fmt(r.get('bw_pct'), 1)} | "
                f"{fmt(r.get('bw_pct_1360'), 1)} | {fmt(r.get('optimizable_ms'), 4)} | "
                f"{r['explain']} |")
        add("")

    # ---- 8. column measurement basis -----------------------------------------------------
    add("## 8. 列的测量基准（measurement basis）")
    add("")
    add("| 列（column） | 测量基准（measurement basis） |")
    add("|---|---|")
    for k, v in COLUMNS.items():
        add(f"| `{k}` | {v} |")
    add("")

    # ---- 9. delta + next capture ---------------------------------------------------------
    add("## 9. 与 v2 的差别、以及下次采集要加什么")
    add("")
    add("1. 新增任务类型 / 流 / 设备忙时 / 暴露时间 / 关键路径状态：把设备忙时分解与墙钟分解分开。")
    add(f"2. 新增三条流的设备忙时分解与重叠溢出量：总溢出量写清楚，逐行归因标为不可逐行归因，"
        f"异步行只印 ≤{budget:.3f} ms（未分配）。")
    add("3. 利用率加**适用条件（applicability conditions）**：缺一条即不输出可排序的百分比，"
        "并在紧邻列用整句说明为什么没有优化空间。")
    add("4. **排序键改成暴露时间**，设备忙时降为对照列；v2 序号留在 `v2 序号（v2 rank）`。")
    add("5. 新增可回收时间（optimizable time）与判决（verdict）、“是否继续优化”、“根因与理由”。")
    add("6. 新增 1.356 TB/s 实测上限分母，与 1.22 TB/s 契约峰值并列。")
    add("7. 新增均值与中位数之比、长尾时间、长尾占比、90 分位与最大值。")
    add("")
    add("**下次采集要加什么**：逐行暴露时间与“那 3.421 ms 重叠溢出归谁”都需要**核时间轴**。"
        "要采的原字段：每个核在一步内的 start/end 偏移（或每步全部核区间的并集、每条流的并集区间）。"
        "有了它：")
    add("")
    add("- `idle = TPOT − union`、`overlap = Σ设备忙时 − union` 直接可算，不需要默认值；")
    add("- `exposed_row = 该行区间 − 其它流区间` 变成**测量值**，异步行的 `≤0.954 ms` 上界"
        "随之收紧或证实；")
    add("- 现在这张表就能把“可证明的”与“不可逐行归因的”分栏，而不是靠猜一个分配。")
    add("")
    return "\n".join(md) + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_p90(path: Path | None) -> dict[str, float]:
    if not path or not path.is_file():
        return {}
    data = json.loads(path.read_text())
    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data
    out: dict[str, float] = {}
    for r in rows:
        if r.get("p90_us") is not None:
            out[r["kernel"]] = float(r["p90_us"])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2-json", required=True, help="table_v2.json (or any v2-shaped payload)")
    ap.add_argument("--kt-json", help="kt_pooled_*.json, supplies p90_us")
    ap.add_argument("--derived-json", help="derived.json, supplies the lm_head side row")
    ap.add_argument("--tpot-ms", type=float, default=None,
                    help="wall clock per step; defaults to meta.unprofiled_tpot_ms")
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md")
    args = ap.parse_args()

    payload = json.loads(Path(args.v2_json).read_text())
    derived = json.loads(Path(args.derived_json).read_text()) if args.derived_json else None
    out = upgrade(payload, tpot_ms=args.tpot_ms, p90_by_kernel=load_p90(
        Path(args.kt_json) if args.kt_json else None), derived=derived,
        from_path=str(args.v2_json))
    Path(args.out_json).write_text(json.dumps(out, indent=1) + "\n")
    if args.out_md:
        Path(args.out_md).write_text(render_md(out))
    led = out["summary"]["streams"]
    print(json.dumps({
        "sigma_ms": led["sigma_ms"], "tpot_ms": led["tpot_ms"],
        "stream_ms": led["stream_ms"], "overlap_coefficient": led["overlap_coefficient"],
        "overlap_excess_ms": led["overlap_excess_ms"],
        "non_compute_budget_ms": led["non_compute_budget_ms"],
        "verdict_counts": out["summary"]["verdict_counts"],
        "continue_yes": out["summary"]["continue_yes"],
        "optimize_candidates": [r["kernel"] for r in optimize_candidates(out["rows"])],
        "tail_rows": [r["kernel"] for r in tail_rows(out["rows"])],
    }, indent=1, ensure_ascii=False))
    print(f"wrote {args.out_json}" + (f" and {args.out_md}" if args.out_md else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
