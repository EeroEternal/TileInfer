#!/usr/bin/env python3
"""Split one rank's wall-clock idle into prefill vs decode, and say what a graph can fix.

    python tools/idle_split.py --trace .work/qwen4/profile/raw/1210_085155 --json out.json

The report this replaces said only "19.75% of the wall has no kernel running".  On a mixed
prefill+decode payload that number is an average over two phases with different physics, and
"can graph replay remove it" cannot be answered from a single scalar.  So this tool answers
three questions with the same union definition ``tools/kernel_table.py`` uses:

1. which phase is the idle in -- by *operator composition*, not by guessing from the clock:
   every kernel row whose ``Input Shapes`` carries a token dimension is classified
   prefill (T large) / decode (T small), the timeline is cut into 1 ms bins, each bin is
   labelled by the marker types that overlap it, and the union of *all* kernel intervals
   (marker or not) clipped to the bin gives the idle in that bin.  Bin-level idle sums back
   to the trace-level idle exactly, so the phase table reconciles with the 19.75%.
2. where each gap sits -- for every gap (a maximal interval of the union sweep with no
   kernel) the tool records the kernel that ends at its left edge, the kernel that starts at
   its right edge, and which non-kernel tasks (EVENT WAIT / NOTIFY WAIT / MEMCPY_ASYNC /
   SDMA / UBDMA / MODEL_* from ``task_time_slice_*.csv``) fall inside it.
3. what graph replay can cover -- a gap is bucketed by adjacency and content:
   ``comm_bound`` (hcom/HCCL or AICPU task on either edge or inside), ``replay_bubble``
   (device kernel on both edges, nothing inside, gap at launch scale), ``host_stall``
   (device kernel on both edges but the gap is milliseconds -- the host is holding the
   device), ``replay_ambiguous`` (the middle).  Only ``replay_bubble`` is what a graph
   replay compactly removes; the tool prints that ceiling and, separately, the ceiling of
   the strictly literal rule ("device on both edges, no sync inside") so the two are not
   confused.

Units and denominators, never mixed:

* ``墙壁`` / wall = ``max(start+dur) - min(start)`` over the rank's kernel rows.
* ``union`` = ``|∪[start, start+dur)|``.  **Endpoint-touching intervals do NOT count as
  overlapping** (``a < last_end`` merges, ``a == last_end`` does not), same as
  ``.work/qwen4/design/raw/r68_idle.py``; this is why the sweep leaves 1.6e5 sub-µs gaps.
* ``idle%`` always names its denominator in the output (that phase's wall share).

Only one rank is read (``--rank``, default 0).  Two ranks are two devices doing the same
work; summing them double counts.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import glob
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]

#: Operator families whose first/second shape dim is the *token* dimension, and which dim.
#: ``(regex, dim, what that dim is)``.  Matched with ``re.search`` in order; ``EXCLUDE`` wins
#: first so ``...LightningIndexerV2Metadata`` (a metadata op whose dim0 is the batch count)
#: is not mistaken for the real K/V indexer.
MARKERS: Tuple[Tuple[str, int, str], ...] = (
    (r"^aclnnTextGatedResidual_", 1, "T = dim1 of [1,T,H]"),
    (r"^aclnnMatmul_", 0, "T = dim0 of [T,K]"),
    (r"^aclnnMm_", 0, "T = dim0 of [T,K]"),
    (r"^aclnnGroupedMatmulV5_", 0, "T*topk = dim0 of [T*topk,K]"),
    (r"^aclnnGenericBlockSparseAttention_Generic", 0, "T = dim0 of [T,heads,head_dim]"),
    (r"^SwiGlu$", 0, "T*topk = dim0"),
    (r"^CausalConv1d$", 0, "T = dim0"),
    (r"^aclnnRecurrentGatedDeltaRule_", 1, "T = dim1 of [1,T,H]"),
    (r"^aclnnLightningIndexerV2$", 0, "T = dim0 of [T,h,d]"),
)
EXCLUDE: Tuple[str, ...] = (r"Metadata", r"_kernel$", r"^aclnnLightningIndexerV2Metadata")

#: Task types that are a real device kernel (what a graph replay can contain).
DEVICE_TYPES = ("AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV")
#: Communication on this platform is an AICPU task with an ``hcom_``/``Hccl`` name.
COMM_PREFIX = ("hcom_", "Hccl")

#: Non-kernel tasks that mean "someone is waiting", used only for attribution, never added
#: to the union (the union is kernels only, by definition).
WAIT_TYPES = ("EVENT WAIT", "NOTIFY WAIT", "NOTIFY_WAIT_SQE")
COPY_TYPES = ("MEMCPY_ASYNC", "SDMA_SQE", "UBDMA")
NOISE_TYPES = ("EVENT RECORD", "EVENT RESET", "NOTIFY RECORD", "NOTIFY_RECORD_SQE",
               "PLACE_HOLDER_SQE")
MODEL_TYPES = ("MODEL_EXECUTE", "MODEL_WAIT_COMPLETE")


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------
def find_csv(trace: Path, rank: int, pattern: str) -> List[Path]:
    """All files matching ``pattern`` under the rank's ``mindstudio_profiler_output``."""
    hits = sorted(trace.glob(f"*rank{rank}_*/PROF_*/mindstudio_profiler_output/{pattern}"))
    if not hits:  # also accept a directory that *is* the profiler output
        hits = sorted(trace.glob(f"**/*rank{rank}_*/**/{pattern}"))
    return hits


def _reader(path: Path):
    fh = open(path, newline="", encoding="utf-8", errors="replace")
    rdr = csv.reader(fh)
    head = next(rdr)
    return fh, rdr, {name: i for i, name in enumerate(head)}


class Kernel:
    __slots__ = ("start", "dur", "name", "ttype", "stream")

    def __init__(self, start: float, dur: float, name: str, ttype: str, stream: str):
        self.start = start
        self.dur = dur
        self.name = name
        self.ttype = ttype
        self.stream = stream


def load_kernels(path: Path) -> List[Kernel]:
    fh, rdr, col = _reader(path)
    out: List[Kernel] = []
    i_s, i_d = col["Task Start Time(us)"], col["Task Duration(us)"]
    i_n, i_t = col["Op Name"], col["Task Type"]
    i_st = col["Stream ID"] if "Stream ID" in col else None
    try:
        for row in rdr:
            try:
                out.append(Kernel(float(row[i_s]), float(row[i_d]), row[i_n], row[i_t],
                                  row[i_st] if i_st is not None else ""))
            except (ValueError, IndexError):
                continue
    finally:
        fh.close()
    out.sort(key=lambda k: (k.start, k.dur))
    return out


def load_tasks(paths: Sequence[Path]) -> List[Tuple[float, float, str]]:
    """``(start, stop, task_type)`` for every row of ``task_time_slice_*.csv``."""
    out: List[Tuple[float, float, str]] = []
    for p in paths:
        fh, rdr, col = _reader(p)
        i_a, i_b = col["task_start(us)"], col["task_stop(us)"]
        i_t = col["kernel_type"]
        try:
            for row in rdr:
                try:
                    out.append((float(row[i_a]), float(row[i_b]), row[i_t]))
                except (ValueError, IndexError):
                    continue
        finally:
            fh.close()
    out.sort()
    return out


# --------------------------------------------------------------------------------------
# phase discrimination
# --------------------------------------------------------------------------------------
def marker_dim(name: str) -> Optional[Tuple[int, str]]:
    for pat in EXCLUDE:
        if re.search(pat, name):
            return None
    for pat, dim, what in MARKERS:
        if re.search(pat, name):
            return dim, what
    return None


def token_dim(shapes: str, dim: int) -> Optional[int]:
    """Parse ``dim``-th integer of the first input's shape string, or ``None``.

    The CSV writes shapes as ``"2560,8,256;..."`` -- tensors separated by ``;``, dims by
    ```,` -- with a leading quote and sometimes a pointer address in a dim slot.  Anything
    unparseable returns ``None`` and the row simply does not vote on the phase.
    """
    if not shapes or shapes.strip().upper() in ("N/A", "NA", ""):
        return None
    first = shapes.split(";")[0].strip().strip('"')
    parts = [p.strip() for p in first.split(",")]
    if len(parts) <= dim:
        return None
    try:
        val = int(parts[dim])
    except ValueError:
        return None
    return val if 0 < val < 2_000_000 else None


# --------------------------------------------------------------------------------------
# union sweep (endpoint-touching is NOT overlap, same as r68_idle.py)
# --------------------------------------------------------------------------------------
def union_sweep(intervals: Iterable[Tuple[float, float]]) -> List[List[float]]:
    out: List[List[float]] = []
    for a, b in sorted(intervals):
        if out and a < out[-1][1]:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return out


class Coverage:
    """``|union ∩ [lo,hi)|`` and idle, via bisect over the merged intervals."""

    def __init__(self, merged: Sequence[Sequence[float]]):
        self.m = merged
        self.starts = [m[0] for m in merged]

    def covered(self, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        i = max(0, bisect.bisect_right(self.starts, lo) - 1)
        tot = 0.0
        while i < len(self.m) and self.m[i][0] < hi:
            a, b = self.m[i]
            tot += max(0.0, min(b, hi) - max(a, lo))
            i += 1
        return tot

    def idle(self, lo: float, hi: float) -> float:
        return (hi - lo) - self.covered(lo, hi)


# --------------------------------------------------------------------------------------
# gap classification
# --------------------------------------------------------------------------------------
def classify_gap(gap: float, prev: Sequence[Tuple[str, str, float]],
                 nxt: Sequence[Tuple[str, str, float]],
                 inner: Sequence[Tuple[float, float, str]],
                 bubble_us: float, stall_ms: float) -> Tuple[str, str, str]:
    """Return ``(bucket, adjacency, evidence)`` for one gap.

    ``bucket`` is the graph-replay verdict; ``adjacency`` is what the two edges are;
    ``evidence`` is the strongest non-kernel task found inside the gap (``none`` when the
    gap is empty, which is itself the evidence for a host stall).
    """
    pnames = [p[0] for p in prev] + [n[0] for n in nxt]
    ptypes = [p[1] for p in prev] + [n[1] for n in nxt]
    comm = any(t == "COMMUNICATION" for t in ptypes) or \
        any(nm.startswith(COMM_PREFIX) for nm in pnames)
    aicpu = any(t == "AI_CPU" for t in ptypes)
    dev = bool(prev) and bool(nxt) and all(t in DEVICE_TYPES for t in ptypes)

    inner_types = collections.Counter(t for _, _, t in inner)
    waits = [b - a for a, b, t in inner if t in WAIT_TYPES]
    long_wait = max(waits) if waits else 0.0
    has_comm_inner = any(t in ("COMMUNICATION", "AI_CPU") for t in inner_types)
    has_copy = any(t in COPY_TYPES for t in inner_types)
    has_model = any(t in MODEL_TYPES for t in inner_types)
    real_inner = [t for t in inner_types if t not in NOISE_TYPES]

    if has_comm_inner:
        comm = True
    if comm:
        return "comm_bound", "comm", "inner-comm" if has_comm_inner else "edge-comm"
    if aicpu:
        return "aicpu_bound", "aicpu", "edge-aicpu"
    if not dev:
        return "other", "other", "edge-not-device"
    # device kernel on both edges from here on
    if has_model:
        return "host_stall", "device", "inner-model"
    if gap / 1000.0 >= stall_ms:
        return "host_stall", "device", "long-empty" if not real_inner else "long-" + real_inner[0]
    if gap <= bubble_us and long_wait < 20.0:
        # A copy (SDMA/UBDMA/MEMCPY) inside a launch-scale gap is part of the graph's DAG
        # and does not stop a replay from closing the gap, so it is allowed here.
        return "replay_bubble", "device", ("empty" if not real_inner else "inner-copy")
    if long_wait >= 20.0:
        return "replay_ambiguous", "device", "inner-wait"
    if has_copy:
        return "replay_ambiguous", "device", "inner-copy"
    return "replay_ambiguous", "device", "empty" if not real_inner else real_inner[0]


# --------------------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------------------
def analyse(trace: Path, rank: int, bin_ms: float, t_thresh: int, bubble_us: float,
            stall_ms: float, want_slice: bool, top: int = 20) -> dict:
    csvs = find_csv(trace, rank, "op_summary_*.csv")
    if not csvs:
        raise SystemExit(f"[csv] no op_summary_*.csv for rank{rank} under {trace}")
    csv_path = csvs[0]

    kernels = load_kernels(csv_path)
    if not kernels:
        raise SystemExit(f"[csv] {csv_path} has no kernel rows")
    t0 = kernels[0].start
    t1 = max(k.start + k.dur for k in kernels)
    wall = t1 - t0

    # ---- marker votes -----------------------------------------------------------------
    # Shapes are only needed for the marker families, so the CSV is streamed a second time
    # instead of keeping 688k shape strings next to the kernels (that costs ~1 GB).
    marks: List[Tuple[float, float, str, int]] = []  # (start, dur, 'P'|'D', T)
    per_family = collections.defaultdict(collections.Counter)
    fh, rdr, col = _reader(csv_path)
    i_s, i_d = col["Task Start Time(us)"], col["Task Duration(us)"]
    i_n = col["Op Name"]
    i_sh = col["Input Shapes"]
    try:
        for row in rdr:
            nm = row[i_n]
            md = marker_dim(nm)
            if md is None:
                continue
            dim, _ = md
            T = token_dim(row[i_sh], dim)
            if T is None:
                continue
            per_family[nm][T] += 1
            if T > t_thresh:
                marks.append((float(row[i_s]), float(row[i_d]), "P", T))
            else:
                marks.append((float(row[i_s]), float(row[i_d]), "D", T))
    finally:
        fh.close()
    marks.sort()

    # ---- 1ms bins -> phase partition --------------------------------------------------
    bin_us = bin_ms * 1000.0
    nbins = int(wall // bin_us) + 1
    votes_p = [0] * nbins
    votes_d = [0] * nbins
    for s, d, cls, _ in marks:
        i0 = int((s - t0) // bin_us)
        i1 = int((s + d - t0) // bin_us)
        for i in range(max(0, i0), min(i1 + 1, nbins)):
            if cls == "P":
                votes_p[i] += 1
            else:
                votes_d[i] += 1
    raw_class: List[Optional[str]] = []
    for i in range(nbins):
        if votes_p[i] and votes_d[i]:
            raw_class.append("MIX")
        elif votes_p[i]:
            raw_class.append("P")
        elif votes_d[i]:
            raw_class.append("D")
        else:
            raw_class.append(None)
    filled = 0
    classes = list(raw_class)
    for i in range(nbins):
        if classes[i] is None:
            filled += 1
            for step in range(1, nbins):
                if i - step >= 0 and classes[i - step]:
                    classes[i] = classes[i - step]
                    break
                if i + step < nbins and classes[i + step]:
                    classes[i] = classes[i + step]
                    break

    # ---- union & per-bin idle ---------------------------------------------------------
    merged = union_sweep((k.start, k.start + k.dur) for k in kernels)
    cov = Coverage(merged)
    total_idle = wall - sum(b - a for a, b in merged)

    # ---- step windows (MODEL_EXECUTE -> MODEL_WAIT_COMPLETE) --------------------------
    # Loaded before the phase table because the first MODEL_EXECUTE splits the trace into a
    # warm-up/capture region and the steady loop, and the two have different idle physics.
    slice_paths = find_csv(trace, rank, "task_time_slice_*.csv") if want_slice else []
    tasks = load_tasks(slice_paths) if slice_paths else []
    task_starts = [x[0] for x in tasks]
    invocations: List[Tuple[float, float]] = []
    if tasks:
        pending: Optional[float] = None
        for a, b, t in tasks:
            if t == "MODEL_EXECUTE":
                pending = a
            elif t == "MODEL_WAIT_COMPLETE" and pending is not None:
                invocations.append((pending, b))
                pending = None
    first_exec = invocations[0][0] if invocations else None

    per_class = collections.defaultdict(lambda: {"wall": 0.0, "covered": 0.0, "idle": 0.0})
    per_region = collections.defaultdict(lambda: {"wall": 0.0, "covered": 0.0, "idle": 0.0})
    for i in range(nbins):
        lo = t0 + i * bin_us
        hi = min(lo + bin_us, t1)
        if hi <= lo:
            continue
        c = classes[i] or "NONE"
        cw = cov.covered(lo, hi)
        per_class[c]["wall"] += hi - lo
        per_class[c]["covered"] += cw
        per_class[c]["idle"] += (hi - lo) - cw
        region = "warmup" if (first_exec is not None and hi <= first_exec) else "steady"
        per_region[f"{region}|{c}"]["wall"] += hi - lo
        per_region[f"{region}|{c}"]["covered"] += cw
        per_region[f"{region}|{c}"]["idle"] += (hi - lo) - cw

    steps_cov = None
    interior_idle = None
    if invocations:
        steps_cov = [cov.covered(a, b) / (b - a) for a, b in invocations if b > a]
        union_iv = union_sweep(invocations)
        interior_idle = sum(cov.idle(a, b) for a, b in union_iv)
    else:
        union_iv = []

    # ---- gaps -------------------------------------------------------------------------
    ends_at: Dict[int, List[Tuple[str, str, float]]] = collections.defaultdict(list)
    starts_at: Dict[int, List[Tuple[str, str, float]]] = collections.defaultdict(list)
    for k in kernels:
        ends_at[round(k.start + k.dur, 3)].append((k.name, k.ttype, k.dur, k.stream))
        starts_at[round(k.start, 3)].append((k.name, k.ttype, k.dur, k.stream))

    def inner_tasks(lo: float, hi: float) -> List[Tuple[float, float, str]]:
        if not tasks:
            return []
        j = bisect.bisect_left(task_starts, lo)
        out = []
        while j < len(tasks) and tasks[j][0] < hi:
            a, b, t = tasks[j]
            if b > lo and t not in DEVICE_TYPES:
                out.append((a, b, t))
            j += 1
        return out

    gaps = []
    for i in range(len(merged) - 1):
        g = merged[i + 1][0] - merged[i][1]
        if g <= 0:
            continue
        a, b = merged[i][1], merged[i + 1][0]
        prev = ends_at.get(round(a, 3), [])
        nxt = starts_at.get(round(b, 3), [])
        inner = inner_tasks(a, b)
        bucket, adjacency, evidence = classify_gap(g, prev, nxt, inner, bubble_us, stall_ms)
        mid = (a + b) / 2.0
        cls = classes[min(int((mid - t0) // bin_us), nbins - 1)] or "NONE"
        gaps.append({
            "us": g, "at_ms": (a - t0) / 1000.0, "phase": cls,
            "prev": [(n, t, d, st) for n, t, d, st in prev][:3],
            "next": [(n, t, d, st) for n, t, d, st in nxt][:3],
            "inner": sorted(((b - a), t) for a, b, t in inner
                            if t not in NOISE_TYPES)[-3:],
            "bucket": bucket, "adjacency": adjacency, "evidence": evidence,
        })

    # ---- aggregation ------------------------------------------------------------------
    by_bucket = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    bucket_evidence = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for g in gaps:
        by_bucket[g["bucket"]]["n"] += 1
        by_bucket[g["bucket"]]["us"] += g["us"]
        key = f"{g['bucket']}|{g['evidence']}"
        bucket_evidence[key]["n"] += 1
        bucket_evidence[key]["us"] += g["us"]

    by_adj = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for g in gaps:
        by_adj[g["adjacency"]]["n"] += 1
        by_adj[g["adjacency"]]["us"] += g["us"]

    size_edges = [(20, "<=20us"), (100, "20-100us"), (500, "100-500us"),
                  (2000, "0.5-2ms"), (5000, "2-5ms"), (10 ** 12, ">5ms")]

    def size_bucket(us: float) -> str:
        for edge, label in size_edges:
            if us <= edge:
                return label
        return ">5ms"

    by_bucket_stream = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for g in gaps:
        st = g["prev"][0][3] if g["prev"] else "?"
        by_bucket_stream[f"{g['bucket']}|{st}"]["n"] += 1
        by_bucket_stream[f"{g['bucket']}|{st}"]["us"] += g["us"]

    by_size_phase = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for g in gaps:
        by_size_phase[(g["phase"], size_bucket(g["us"]))]["n"] += 1
        by_size_phase[(g["phase"], size_bucket(g["us"]))]["us"] += g["us"]

    by_size_adj = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for g in gaps:
        by_size_adj[(g["adjacency"], size_bucket(g["us"]))]["n"] += 1
        by_size_adj[(g["adjacency"], size_bucket(g["us"]))]["us"] += g["us"]

    # per-phase kernel census (self-check: do the two classes look like different physics?)
    phase_kernels = collections.defaultdict(lambda: {"n": 0, "us": 0.0})
    for k in kernels:
        c = classes[min(int((k.start - t0) // bin_us), nbins - 1)] or "NONE"
        phase_kernels[c]["n"] += 1
        phase_kernels[c]["us"] += k.dur

    gbsa_p = sum(sum(n for T, n in c.items() if T > t_thresh)
                 for nm, c in per_family.items()
                 if "GenericBlockSparseAttention_Generic" in nm)
    steps_self_check = {
        "prefill_chunks": gbsa_p,
        "decode_steps": len(invocations),
    }
    for cls, key in (("P", "prefill_chunks"), ("D", "decode_steps")):
        n = steps_self_check[key]
        if not n or cls not in per_class or cls not in phase_kernels:
            continue
        pk = phase_kernels[cls]
        steps_self_check[f"{cls}_kernels_per_unit"] = pk["n"] / n
        steps_self_check[f"{cls}_sum_dur_ms_per_unit"] = pk["us"] / n / 1000.0
        steps_self_check[f"{cls}_wall_ms_per_unit"] = per_class[cls]["wall"] / n / 1000.0
        steps_self_check[f"{cls}_idle_ms_per_unit"] = per_class[cls]["idle"] / n / 1000.0

    # ---- per-stream census -------------------------------------------------------------
    # Two physical facts make this worth printing: (a) some streams never overlap each other
    # at all, so they are serialized phases rather than concurrent work; (b) the idle sits on
    # one specific stream, which is what turns "idle" into "host dispatch cost of that chain".
    by_stream = collections.defaultdict(list)
    for k in kernels:
        by_stream[k.stream].append((k.start, k.start + k.dur))
    stream_stats = {}
    for st, iv in by_stream.items():
        u = union_sweep(iv)
        stream_stats[st] = {
            "n": len(iv),
            "union_us": sum(b - a for a, b in u),
            "sum_dur_us": sum(b - a for a, b in iv),
            "overlap_us": sum(b - a for a, b in iv) - sum(b - a for a, b in u),
            "top": [nm for nm, _ in collections.Counter(
                k.name for k in kernels if k.stream == st).most_common(3)],
        }

    # ---- how the replay ceiling moves with the "launch scale" you are willing to believe
    curve = []
    for thresh in (10, 20, 50, 100, 200, 500, 1000):
        n = 0
        us = 0.0
        for g in gaps:
            if g["bucket"] in ("replay_bubble", "replay_ambiguous") and g["us"] <= thresh:
                n += 1
                us += g["us"]
        curve.append({"thresh_us": thresh, "n": n, "us": us})

    # the ambiguous bucket is dominated by chains of 1-3 us vector/integer kernels; a graph
    # replay needs static shapes, and those ops are the dynamic-shape ones, so the share of
    # the bucket made of tiny-kernel adjacency matters for the verdict.
    amb_us = 0.0
    amb_tiny_us = 0.0
    for g in gaps:
        if g["bucket"] != "replay_ambiguous":
            continue
        amb_us += g["us"]
        pdd = [x[2] for x in g["prev"]]
        ndd = [x[2] for x in g["next"]]
        if pdd and ndd and max(max(pdd), max(ndd)) < 10.0:
            amb_tiny_us += g["us"]

    top_gaps = {}
    for cls in ("P", "D", "MIX"):
        sel = sorted((g for g in gaps if g["phase"] == cls), key=lambda g: -g["us"])
        top_gaps[cls] = sel[:top]
    top_gaps["AMBIGUOUS"] = sorted((g for g in gaps if g["bucket"] == "replay_ambiguous"),
                                  key=lambda g: -g["us"])[:top]

    return {
        "trace": str(trace), "rank": rank, "csv": str(csv_path),
        "slice_csvs": [str(p) for p in slice_paths],
        "t0": t0, "t1": t1, "wall_us": wall, "rows": len(kernels),
        "union_us": sum(b - a for a, b in merged), "idle_us": total_idle,
        "idle_frac": total_idle / wall,
        "markers": {
            "threshold": t_thresh,
            "families": {nm: dict(sorted(c.items())) for nm, c in per_family.items()},
            "n_p": sum(1 for m in marks if m[2] == "P"),
            "n_d": sum(1 for m in marks if m[2] == "D"),
            "values_p": sorted({m[3] for m in marks if m[2] == "P"}),
            "values_d": sorted({m[3] for m in marks if m[2] == "D"}),
        },
        "bins": {
            "width_us": bin_us, "n": nbins, "filled_from_neighbour": filled,
            "counts": dict(collections.Counter(c or "NONE" for c in raw_class)),
        },
        "phases": {c: dict(v) for c, v in per_class.items()},
        "regions": {k: dict(v) for k, v in per_region.items()},
        "first_exec": (first_exec - t0) if first_exec else None,
        "phase_kernels": {c: dict(v) for c, v in phase_kernels.items()},
        "invocations": {
            "n": len(invocations),
            "union_us": sum(b - a for a, b in union_iv) if union_iv else 0.0,
            "interior_idle_us": interior_idle,
            "coverage_mean": (sum(steps_cov) / len(steps_cov)) if steps_cov else None,
            "coverage_p10": (sorted(steps_cov)[max(0, len(steps_cov) // 10)]
                             if steps_cov else None),
        },
        "streams": stream_stats,
        "replay_curve": curve,
        "self_check": steps_self_check,
        "ambiguous_tiny_us": amb_tiny_us,
        "ambiguous_us": amb_us,
        "gaps": {
            "n": len(gaps),
            "by_bucket": {k: dict(v) for k, v in by_bucket.items()},
            "by_bucket_evidence": {k: dict(v) for k, v in bucket_evidence.items()},
            "by_bucket_stream": {k: dict(v) for k, v in by_bucket_stream.items()},
            "by_adjacency": {k: dict(v) for k, v in by_adj.items()},
            "by_size_adjacency": {f"{k[0]}|{k[1]}": dict(v) for k, v in by_size_adj.items()},
            "by_size_phase": {f"{k[0]}|{k[1]}": dict(v) for k, v in by_size_phase.items()},
            "top": {c: v for c, v in top_gaps.items()},
        },
        "params": {"bin_ms": bin_ms, "bubble_us": bubble_us, "stall_ms": stall_ms,
                   "t_thresh": t_thresh, "top": top},
    }


# --------------------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------------------
def fmt_ms(us: float) -> str:
    return f"{us / 1000.0:.1f}"


def render(data: dict) -> str:
    L: List[str] = []
    wall, idle = data["wall_us"], data["idle_us"]
    p = data["params"]
    L.append(f"[csv]    {data['csv']}")
    L.append(f"[rows]   {data['rows']} kernel rows, rank {data['rank']} only "
             f"(two ranks are two devices; summing them double counts)")
    L.append(f"[wall]   {fmt_ms(wall)} ms  = last kernel end - first kernel start")
    L.append(f"[union]  {fmt_ms(data['union_us'])} ms  (endpoint-touching does NOT merge)")
    L.append(f"[idle]   1 - union/wall = {data['idle_frac'] * 100:.2f}%  "
             f"({fmt_ms(idle)} ms of {fmt_ms(wall)} ms)")
    L.append(f"[slice]  {len(data['slice_csvs'])} task_time_slice csv (gap content)"
             if data["slice_csvs"] else
             "[slice]  n/a -- no task_time_slice_*.csv: gap content unknown")

    mk = data["markers"]
    L.append("")
    L.append(f"[discriminator] token dim of Input Shapes; P if T > {mk['threshold']}, else D. "
             f"Votes: P={mk['n_p']} D={mk['n_d']} kernel rows")
    for nm, hist in sorted(mk["families"].items(), key=lambda kv: -sum(kv[1].values())):
        vals = ", ".join(f"{v}x{n}" for v, n in sorted(hist.items(), key=lambda kv: -kv[1])[:6])
        L.append(f"           {nm[:56]:56s} {vals}")
    L.append(f"           T in D = {mk['values_d']}   T in P = {mk['values_p']}")
    lo_d = max(mk["values_d"]) if mk["values_d"] else None
    hi_p = min(mk["values_p"]) if mk["values_p"] else None
    gap_ok = lo_d is not None and hi_p is not None and lo_d < hi_p and \
        not [v for v in mk["values_p"] if v <= lo_d]
    L.append(f"           empty band between the classes: ({lo_d}, {hi_p}) -> "
             f"{'clean' if gap_ok else 'NOT clean: threshold sits inside a populated range'}")

    L.append("")
    b = data["bins"]
    L.append(f"[bins]   {b['width_us'] / 1000.0:g} ms bins, {b['n']} bins, "
             f"{b['filled_from_neighbour']} empty bins filled from the nearest labelled "
             f"neighbour; raw classes={b['counts']}")
    L.append("")
    L.append(f"{'phase':6s}{'wall_ms':>10s}{'cover_ms':>10s}{'idle_ms':>10s}"
             f"{'idle%ofphase':>14s}{'share_of_idle':>15s}{'kernels':>9s}{'sum_dur_ms':>12s}")
    for c in ("P", "D", "MIX", "NONE"):
        if c not in data["phases"]:
            continue
        ph = data["phases"][c]
        pk = data["phase_kernels"].get(c, {"n": 0, "us": 0.0})
        L.append(f"{c:6s}{fmt_ms(ph['wall']):>10s}{fmt_ms(ph['covered']):>10s}"
                 f"{fmt_ms(ph['idle']):>10s}{ph['idle'] / ph['wall'] * 100:13.2f}%"
                 f"{ph['idle'] / idle * 100:14.1f}%{pk['n']:9d}{fmt_ms(pk['us']):>12s}")
    L.append(f"  check: sum(idle over bins) = "
             f"{fmt_ms(sum(v['idle'] for v in data['phases'].values()))} ms vs trace idle "
             f"{fmt_ms(idle)} ms; P+MIX wall = "
             f"{fmt_ms(data['phases'].get('P', {'wall': 0})['wall'] + data['phases'].get('MIX', {'wall': 0})['wall'])}"
             " ms, D+MIX wall = "
             f"{fmt_ms(data['phases'].get('D', {'wall': 0})['wall'] + data['phases'].get('MIX', {'wall': 0})['wall'])} ms")

    if data["regions"] and data["first_exec"] is not None:
        L.append("")
        L.append(f"[regions] first MODEL_EXECUTE at {fmt_ms(data['first_exec'])} ms; "
                 "before it the trace is warm-up/capture, after it the steady loop")
        L.append(f"{'region|phase':16s}{'wall_ms':>10s}{'idle_ms':>10s}{'idle%':>9s}"
                 f"{'share_of_idle':>15s}")
        for k in sorted(data["regions"]):
            v = data["regions"][k]
            L.append(f"{k:16s}{fmt_ms(v['wall']):>10s}{fmt_ms(v['idle']):>10s}"
                     f"{v['idle'] / v['wall'] * 100:8.2f}%{v['idle'] / idle * 100:14.1f}%")

    inv = data["invocations"]
    L.append("")
    if inv["n"]:
        L.append(f"[steps]  {inv['n']} MODEL_EXECUTE->MODEL_WAIT_COMPLETE windows, union "
                 f"{fmt_ms(inv['union_us'])} ms of {fmt_ms(wall)} ms wall; coverage inside "
                 f"= {inv['coverage_mean'] * 100:.2f}% mean / {inv['coverage_p10'] * 100:.2f}%"
                 f" p10; idle inside = {fmt_ms(inv['interior_idle_us'])} ms "
                 f"({inv['interior_idle_us'] / idle * 100:.1f}% of all idle)")
    else:
        L.append("[steps]  n/a -- no MODEL_EXECUTE rows in task_time_slice_*.csv")

    sc = data["self_check"]
    if sc.get("prefill_chunks") and sc.get("decode_steps"):
        L.append("")
        L.append("[selfcheck] the two classes must look like different physics, not like a "
                 "binning artefact")
        L.append(f"          prefill: {sc['prefill_chunks']} forwards (1 GBSA call per forward), "
                 f"{sc['P_kernels_per_unit']:.0f} kernels/forward, "
                 f"sum dur {sc['P_sum_dur_ms_per_unit']:.2f} ms/forward, "
                 f"wall {sc['P_wall_ms_per_unit']:.2f} ms/forward, "
                 f"idle {sc['P_idle_ms_per_unit']:.2f} ms/forward")
        L.append(f"          decode : {sc['decode_steps']} MODEL_EXECUTE steps, "
                 f"{sc['D_kernels_per_unit']:.0f} kernels/step, "
                 f"sum dur {sc['D_sum_dur_ms_per_unit']:.2f} ms/step, "
                 f"wall {sc['D_wall_ms_per_unit']:.2f} ms/step, "
                 f"idle {sc['D_idle_ms_per_unit']:.2f} ms/step")

    if data["streams"]:
        L.append("")
        L.append("[streams] per-stream kernel union; overlapping streams are the ones whose "
                 "union sums above the trace union")
        L.append(f"          {'stream':8s}{'kernels':>9s}{'union_ms':>10s}{'sumdur_ms':>11s}"
                 f"{'%ofunion':>9s}  top kernels")
        tot_u = data["union_us"]
        for st, v in sorted(data["streams"].items(), key=lambda kv: -kv[1]["union_us"])[:6]:
            L.append(f"          {st:8s}{v['n']:9d}{fmt_ms(v['union_us']):>10s}"
                     f"{fmt_ms(v['sum_dur_us']):>11s}{v['union_us'] / tot_u * 100:8.1f}%  "
                     + ", ".join(n[:30] for n in v["top"]))
        L.append("          (%wall is this stream's union / *trace* union, not / wall; the "
                 "trace union is the denominator that is never double counted)")

    L.append("")
    L.append("[gaps]   verdict buckets; denominator = trace idle "
             f"({fmt_ms(idle)} ms)")
    meanings = {
        "replay_bubble": f"device kernel both edges, nothing but copies inside, gap <= {p['bubble_us']:g}us",
        "replay_ambiguous": f"device kernel both edges, gap {p['bubble_us']:g}us..{p['stall_ms']:g}ms",
        "host_stall": f"device kernel both edges, gap >= {p['stall_ms']:g}ms or a MODEL_* task inside",
        "comm_bound": "hcom/HCCL/COMMUNICATION on an edge or inside",
        "aicpu_bound": "AI_CPU on an edge",
        "other": "edge is not a device kernel",
    }
    L.append(f"{'bucket':18s}{'n':>9s}{'ms':>10s}{'%idle':>8s}  meaning")
    for bk in ("replay_bubble", "replay_ambiguous", "host_stall", "comm_bound",
               "aicpu_bound", "other"):
        v = data["gaps"]["by_bucket"].get(bk)
        if not v:
            continue
        L.append(f"{bk:18s}{v['n']:9d}{fmt_ms(v['us']):>10s}"
                 f"{v['us'] / idle * 100:7.1f}%  {meanings[bk]}")
    bs = data["gaps"]["by_bucket_stream"]
    for bk in ("replay_bubble", "replay_ambiguous", "host_stall"):
        rows = [(k.split("|")[1], v) for k, v in bs.items() if k.startswith(bk + "|")]
        if rows:
            rows.sort(key=lambda kv: -kv[1]["us"])
            L.append(f"           {bk:16s} by prev-kernel stream: " + ", ".join(
                f"s={st}:{fmt_ms(v['us'])}ms/{v['n']}" for st, v in rows[:4]))
    ev = data["gaps"]["by_bucket_evidence"]
    L.append("           evidence inside host_stall: " + ", ".join(
        f"{k.split('|')[1]}={fmt_ms(v['us'])}ms/{v['n']}"
        for k, v in sorted(ev.items(), key=lambda kv: -kv[1]["us"])
        if k.startswith("host_stall")) or "n/a")

    L.append("")
    L.append("[gaps]   adjacency x gap size (ms); denominator = trace idle")
    labels = [s for s in ("<=20us", "20-100us", "100-500us", "0.5-2ms", "2-5ms", ">5ms")]
    L.append(f"{'adjacency':10s}" + "".join(f"{s:>11s}" for s in labels))
    for adj in ("device", "comm", "aicpu", "other"):
        cells = []
        for s in labels:
            v = data["gaps"]["by_size_adjacency"].get(f"{adj}|{s}")
            cells.append(f"{fmt_ms(v['us']):>11s}" if v else f"{'n/a':>11s}")
        if any(c.strip() != "n/a" for c in cells):
            L.append(f"{adj:10s}" + "".join(cells))

    L.append("")
    L.append("[gaps]   phase x gap size (ms); denominator = that phase's idle")
    L.append(f"{'phase':6s}" + "".join(f"{s:>11s}" for s in labels) + f"{'idle_ms':>10s}")
    for ph in ("P", "D", "MIX"):
        cells = []
        for s in labels:
            v = data["gaps"]["by_size_phase"].get(f"{ph}|{s}")
            cells.append(f"{fmt_ms(v['us']):>11s}" if v else f"{'-':>11s}")
        tot = data["phases"].get(ph, {"idle": 0.0})["idle"]
        if any(c.strip() != "-" for c in cells):
            L.append(f"{ph:6s}" + "".join(cells) + f"{fmt_ms(tot):>10s}")

    for cls in ("P", "D", "AMBIGUOUS"):
        top = data["gaps"]["top"].get(cls) or []
        if not top:
            continue
        L.append("")
        L.append(f"[top{data['params'].get('top', 20)}] {cls} gaps, largest first "
                 f"(prev/next = the kernels that bound the gap; dur in us)")
        L.append(f"{'#':>3} {'gap_ms':>8} {'at_ms':>9} {'bucket':16s} "
                 f"{'prev kernel (type,dur_us)':47s}{'next kernel (type,dur_us)':47s}inner")
        for i, g in enumerate(top[:int(data["params"].get("top", 20))], 1):
            pv = g["prev"][0] if g["prev"] else ("-", "-", 0.0, "?")
            nx = g["next"][0] if g["next"] else ("-", "-", 0.0, "?")
            pv_s = f"{pv[0][:30]} ({pv[1][:11]},{pv[2]:.1f})"
            nx_s = f"{nx[0][:30]} ({nx[1][:11]},{nx[2]:.1f})"
            inner = ",".join(f"{t}x{d:.0f}us" for d, t in g["inner"])[:34] or "-"
            L.append(f"{i:3d} {g['us'] / 1000.0:8.2f} {g['at_ms']:9.1f} {g['bucket']:16s} "
                     f"{pv_s:47s}{nx_s:47s}{inner}")

    pb = data["gaps"]["by_bucket"].get("replay_bubble", {"us": 0.0, "n": 0})
    amb = data["gaps"]["by_bucket"].get("replay_ambiguous", {"us": 0.0, "n": 0})
    hs = data["gaps"]["by_bucket"].get("host_stall", {"us": 0.0, "n": 0})
    cb = data["gaps"]["by_bucket"].get("comm_bound", {"us": 0.0, "n": 0})
    ab = data["gaps"]["by_bucket"].get("aicpu_bound", {"us": 0.0, "n": 0})
    literal = sum(v["us"] for k, v in data["gaps"]["by_bucket"].items()
                  if k in ("replay_bubble", "replay_ambiguous", "host_stall"))
    L.append("")
    L.append("[verdict] how much of the idle can a graph (ACL graph / replay) take out")
    L.append(f"          literal rule (device kernel both edges, no sync/comm inside):  "
             f"{fmt_ms(literal)} ms = {literal / wall * 100:5.2f}% of wall, "
             f"{literal / idle * 100:5.1f}% of idle")
    L.append(f"          launch-scale (<= {p['bubble_us']:g}us, empty but for copies):     "
             f"{fmt_ms(pb['us'])} ms = {pb['us'] / wall * 100:5.2f}% of wall, "
             f"{pb['us'] / idle * 100:5.1f}% of idle")
    L.append(f"          ambiguous    ({p['bubble_us']:g}us..{p['stall_ms']:g}ms, device edges):     "
             f"{fmt_ms(amb['us'])} ms = {amb['us'] / wall * 100:5.2f}% of wall, "
             f"{amb['us'] / idle * 100:5.1f}% of idle")
    L.append(f"          host stall   (>= {p['stall_ms']:g}ms, device edges):            "
             f"{fmt_ms(hs['us'])} ms = {hs['us'] / wall * 100:5.2f}% of wall, "
             f"{hs['us'] / idle * 100:5.1f}% of idle")
    L.append(f"          comm wait    (hcom/HCCL/AICPU adjacent):         "
             f"{fmt_ms(cb['us'] + ab['us'])} ms = {(cb['us'] + ab['us']) / wall * 100:5.2f}% "
             f"of wall, {(cb['us'] + ab['us']) / idle * 100:5.1f}% of idle")
    L.append("")
    L.append("[curve]  replay ceiling vs the gap length you still call 'launch scale' "
             "(device edges only, no comm/AI_CPU/MODEL_* inside)")
    L.append(f"          {'<=us':>8}{'gaps':>10}{'ms':>10}{'%idle':>8}{'%wall':>8}")
    for row in data["replay_curve"]:
        L.append(f"          {row['thresh_us']:8g}{row['n']:10d}{fmt_ms(row['us']):>10s}"
                 f"{row['us'] / idle * 100:7.1f}%{row['us'] / wall * 100:7.2f}%")
    L.append(f"          of the {fmt_ms(data['ambiguous_us'])} ms 'ambiguous' bucket, "
             f"{fmt_ms(data['ambiguous_tiny_us'])} ms "
             f"({data['ambiguous_tiny_us'] / max(data['ambiguous_us'], 1e-9) * 100:.0f}%) sits "
             "between two kernels that are themselves < 10 us")
    return "\n".join(L)

def render_md(data: dict) -> str:
    """Markdown tables only; the note wraps them with judgement."""
    L: List[str] = []
    wall, idle = data["wall_us"], data["idle_us"]
    L.append("### 相位划分（1 ms bin，按算子形状投票）\n")
    L.append("| 相位 | 墙钟 ms | 覆盖 ms | 空转 ms | 空转 / 该相位墙钟 | 占总空转 | kernel 数 | Σdur ms |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for c in ("P", "D", "MIX"):
        if c not in data["phases"]:
            continue
        ph = data["phases"][c]
        pk = data["phase_kernels"].get(c, {"n": 0, "us": 0.0})
        L.append(f"| {c} | {fmt_ms(ph['wall'])} | {fmt_ms(ph['covered'])} | "
                 f"{fmt_ms(ph['idle'])} | {ph['idle'] / ph['wall'] * 100:.2f}% | "
                 f"{ph['idle'] / idle * 100:.1f}% | {pk['n']} | {fmt_ms(pk['us'])} |")
    L.append("")
    L.append("### 空隙判定桶\n")
    L.append("| 桶 | 个数 | ms | 占总空转 | 定义 |")
    L.append("|---|---:|---:|---:|---|")
    for b, meaning in (("replay_bubble", "两侧 device kernel、内部无任务、≤阈值"),
                       ("replay_ambiguous", "两侧 device kernel、超过 launch 尺度"),
                       ("host_stall", "两侧 device kernel、≥stall 阈值（主机按住设备）"),
                       ("comm_bound", "边缘/内部有 hcom/HCCL/COMMUNICATION"),
                       ("aicpu_bound", "边缘是 AI_CPU")):
        v = data["gaps"]["by_bucket"].get(b)
        if v:
            L.append(f"| {b} | {v['n']} | {fmt_ms(v['us'])} | "
                     f"{v['us'] / idle * 100:.1f}% | {meaning} |")
    if data["regions"] and data["first_exec"] is not None:
        L.append("")
        L.append("### warm-up / steady 拆分（以第一个 MODEL_EXECUTE 为界）\n")
        L.append("| 区域\|相位 | 墙钟 ms | 空转 ms | 空转% | 占总空转 |")
        L.append("|---|---:|---:|---:|---:|")
        for k in sorted(data["regions"]):
            v = data["regions"][k]
            L.append(f"| {k} | {fmt_ms(v['wall'])} | {fmt_ms(v['idle'])} | "
                     f"{v['idle'] / v['wall'] * 100:.2f}% | {v['idle'] / idle * 100:.1f}% |")
    L.append("")
    L.append("### 相位 × 空隙大小（ms）\n")
    labels0 = ["<=20us", "20-100us", "100-500us", "0.5-2ms", "2-5ms", ">5ms"]
    L.append("| 相位 | " + " | ".join(labels0) + " | 空转合计 |")
    L.append("|---|" + "---:|" * (len(labels0) + 1))
    for ph in ("P", "D", "MIX"):
        cells = []
        for s2 in labels0:
            v = data["gaps"]["by_size_phase"].get(f"{ph}|{s2}")
            cells.append(fmt_ms(v["us"]) if v else "-")
        if any(c != "-" for c in cells):
            L.append(f"| {ph} | " + " | ".join(cells) +
                     f" | {fmt_ms(data['phases'][ph]['idle'])} |")
    if data["streams"]:
        L.append("")
        L.append("### 每 stream 的 kernel 并集（%ofunion 的分母是 trace 并集，不是墙钟）\n")
        L.append("| stream | kernel 数 | 并集 ms | Σdur ms | %ofunion | 主要 kernel |")
        L.append("|---|---:|---:|---:|---:|---|")
        for st, v in sorted(data["streams"].items(), key=lambda kv: -kv[1]["union_us"])[:6]:
            L.append(f"| {st} | {v['n']} | {fmt_ms(v['union_us'])} | "
                     f"{fmt_ms(v['sum_dur_us'])} | "
                     f"{v['union_us'] / data['union_us'] * 100:.1f}% | "
                     + ", ".join(n[:28] for n in v["top"]) + " |")
    L.append("")
    L.append("### 邻接 × 空隙大小（ms）\n")
    labels = ["<=20us", "20-100us", "100-500us", "0.5-2ms", "2-5ms", ">5ms"]
    L.append("| 邻接 | " + " | ".join(labels) + " |")
    L.append("|---|" + "---:|" * len(labels))
    for adj in ("device", "comm", "aicpu", "other"):
        cells = []
        for s in labels:
            v = data["gaps"]["by_size_adjacency"].get(f"{adj}|{s}")
            cells.append(fmt_ms(v["us"]) if v else "n/a")
        if any(c != "n/a" for c in cells):
            L.append(f"| {adj} | " + " | ".join(cells) + " |")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", required=True, help="capture root (contains rank*/.../PROF_*)")
    ap.add_argument("--rank", type=int, default=0, help="rank whose CSV to read (default 0)")
    ap.add_argument("--bin-ms", type=float, default=1.0, help="phase-bin width (default 1 ms)")
    ap.add_argument("--t-thresh", type=int, default=64,
                    help="prefill if token dim > this (default 64: bs=8 x topk=8)")
    ap.add_argument("--bubble-us", type=float, default=20.0,
                    help="largest gap still called launch-scale (default 20 us)")
    ap.add_argument("--stall-ms", type=float, default=5.0,
                    help="smallest gap called a host stall (default 5 ms)")
    ap.add_argument("--no-slice", action="store_true",
                    help="do not read task_time_slice (gap content becomes n/a)")
    ap.add_argument("--top", type=int, default=20, help="rows in the gap tables")
    ap.add_argument("--json", default=None, help="write the full analysis here")
    ap.add_argument("--md", default=None, help="write markdown tables here")
    args = ap.parse_args(argv)

    data = analyse(Path(args.trace), args.rank, args.bin_ms, args.t_thresh,
                   args.bubble_us, args.stall_ms, not args.no_slice, args.top)
    print(render(data))
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(data, indent=1, ensure_ascii=False))
        print(f"[json]   {args.json}")
    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.md).write_text(render_md(data))
        print(f"[md]     {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
