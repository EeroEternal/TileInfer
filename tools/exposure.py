#!/usr/bin/env python3
"""Exposure calculator: occupancy vs. exposure for **one rank** of an Ascend msprof export.

Why this file exists
--------------------
"Occupancy" (``dur`` summed over tasks) is what a profiler hands you; "exposure" is what you
could actually win back if that operator did not run.  This tool turns the second one into a
number that can be recomputed from a trace, per rank, and prints the ledger the reports cite.

Definitions (implemented literally, see ``EXPOSURE.md`` §1)
-----------------------------------------------------------
For one operator instance ``k`` (one launch = one task on one stream):

* ``occupancy_k`` = the profiler's task duration ``dur_k``.
* ``covered_k``   = length of ``[start_k, end_k)`` during which at least one *other* task is
  running (any stream, any family, clipped to the step window).  Overlap is strict set
  overlap; touching endpoints do not cover.
* ``slack_k``     = ``covered_k`` - the amount of its occupancy that is absorbed by work that
  is already running elsewhere, i.e. the part of its occupancy that can be pushed out of the
  step's critical path without removing anything.
* ``exposed_k``   = ``min(occupancy_k, max(0, occupancy_k - slack_k))`` = ``uncovered_k``.
  This is the only definition that satisfies both required limits: fully overlapped =>
  exposed 0, fully serial => exposed = occupancy.
* ``hidden_k``    = ``occupancy_k - exposed_k`` = ``covered_k``.
* ``bubble_k``    = ``start_k - end(prev task on the same stream)``, i.e. the stream was free
  but this kernel had not started yet.  It is charged to the launch that produced ``k``
  (launch-bound attribution); the part of the bubble covered by other streams' tasks is
  ``bubble_hidden``, the part inside device idle is ``bubble_exposed``.

Step level::

    wall = busy + idle                      (busy = union of all task intervals)
    busy = sum(exposed) + double            (double = time covered by >=2 tasks)
    => sum(exposed) = wall - idle - double

so ``sum(exposed)`` is *not* ``wall - idle``; the difference is exactly the double-covered
time.  The tool prints all four quantities so the identity can be checked.

Step windows
------------
This export flavour names every collective ``hcom_<Coll>_AicpuKernel_<P>_<b>_<c>`` where
``c`` is the replay index (= step) and ``b`` the op's index inside the step (same convention
as ``.work/qwen4/design/R54_COMM_STALL_VERDICT.md`` §1).  We cut a step at the first
collective of each ``c`` and keep only ``c`` values whose collective count is the modal one
(decode steps); all other ``c`` (graph capture / prefill) are dropped.  When the trace has no
such names we fall back to ``r49_analyze.period_cut`` (same name-period search), and say so in
``meta.step_cut``.

Parsing reuses the established口径 (``.work/qwen4/design/raw/r49_load.py`` /
``r49_analyze.py``): this export has no ``kernel_details.csv``; ``op_summary_slice_*.csv`` is
the superset (same task rows + shapes + pipe counters), and the ASCEND_PROFILER_OUTPUT
flavour ships ``kernel_details.csv`` with the same fields under different headers.  Both are
read; ``family()`` is copied verbatim from ``r49_analyze.py``.  ``communication.json`` /
``communication_statistic.csv`` only aggregate the collective ops that are already rows of the
task table, so exposure never needs them.

Host side: ``msprof_*.db`` carries ``CANN_API`` (host dispatch: ``startNs``/``endNs``) and
``TASK``.  ``TASK.connectionId`` is a *capture-time* id that the graph replays reuse, so it is
**not** a per-launch link; we therefore match host dispatches to device tasks 1:1 by family
name in time order and report the coverage of that match.  When the db is absent we report
that the launch ledger is missing instead of inventing one.

Usage
-----
    python tools/exposure.py --trace <rank-export-dir-or-parent> --rank 0 --json out.json
    python tools/exposure.py --npz .work/qwen4/design/raw/R49_cache_ours.npz --json out.json
    python tools/exposure.py --selftest

Discipline: one rank per invocation, never a kernel sum across ranks; no card, no server, no
product code (read-only tool).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPS = 1e-9

# ---------------------------------------------------------------- family aggregation
# verbatim from .work/qwen4/design/raw/r49_analyze.py:142-160 (same口径 both groups)
HCOM_RE = re.compile(r"^hcom_([A-Za-z]+)")
TAILNUM_RE = re.compile(r"(_\d+)+$")
# hcom_<Coll>_AicpuKernel_<P>_<b>_<c>  -> step index c, in-step index b
HCOM_BC_RE = re.compile(r"^hcom_[A-Za-z]+_AicpuKernel_\d+_(\d+)_(\d+)$")


def family(name: str) -> str:
    """``hcom_X_...`` -> ``hcom_X``; ``aclnnOp_Impl_Kernel`` -> ``aclnnOp``; else strip ``_<n>``."""
    m = HCOM_RE.match(name)
    if m:
        return "hcom_" + m.group(1)
    if name.startswith("aclnn") and "_" in name:
        return name.split("_")[0]
    return TAILNUM_RE.sub("", name)


# ------------------------------------------------------------------------ containers
@dataclass
class Tasks:
    """One row per device task of ONE rank, microseconds, device clock."""

    start: np.ndarray
    dur: np.ndarray
    stream: np.ndarray
    task_id: np.ndarray
    name_id: np.ndarray
    names: list
    type_id: np.ndarray
    types: list
    wait: np.ndarray | None = None
    source: str = ""
    shape_id: np.ndarray | None = None      # row -> index into ``shapes`` (-1 = no shape)
    ratios: np.ndarray | None = None        # (n, 4) measured cube_util/mac/mte2/vec ratios
    shapes: list | None = None              # [(in_shapes, out_shapes, dtypes)] as exported

    def __len__(self) -> int:
        return int(self.start.size)


@dataclass
class HostAPI:
    """Host-side dispatch events (CANN_API), microseconds, same clock as the tasks."""

    start: np.ndarray
    end: np.ndarray
    names: list
    source: str = ""


# -------------------------------------------------------------------------- discovery
def _rank_root(trace: Path, rank: int) -> Path:
    """Return the directory that holds this rank's profiler output."""
    if (trace / "ASCEND_PROFILER_OUTPUT").is_dir() or list(trace.glob("PROF_*")):
        return trace
    hits = [p for p in sorted(trace.iterdir()) if p.is_dir() and f"rank{rank}_" in p.name]
    if not hits:
        hits = [p for p in sorted(trace.iterdir()) if p.is_dir() and f"device{rank}" in p.name]
    if not hits:
        raise SystemExit(f"[exposure] no rank{rank} directory under {trace}")
    return hits[0]


_COL_ALIASES = {
    "stream": ("Stream ID", "stream_id", "Stream Id"),
    "name": ("Op Name", "Name", "kernel_name"),
    "type": ("Task Type", "Type", "kernel_type"),
    "start": ("Task Start Time(us)", "Start Time(us)", "task_start(us)"),
    "dur": ("Task Duration(us)", "Duration(us)", "task_time(us)"),
    "wait": ("Task Wait Time(us)", "Wait Time(us)"),
    "id": ("Task ID", "task_id"),
    "in_shapes": ("Input Shapes", "input_shapes"),
    "out_shapes": ("Output Shapes", "output_shapes"),
    "dtype": ("Input Data Types", "input_data_types", "dtype"),
    "util": ("cube_utilization(%)", "cube_utilization"),
    "mac": ("aic_mac_ratio",),
    "mte2": ("aic_mte2_ratio", "aiv_mte2_ratio"),
    "vec": ("aiv_vec_ratio",),
}


def _pick_header(header: list, cols: tuple) -> int:
    norm = [h.strip() for h in header]
    for c in cols:
        if c in norm:
            return norm.index(c)
    return -1


def load_tasks(trace: Path, rank: int) -> Tasks:
    """Read this rank's task rows.  Prefers the ASCEND_PROFILER_OUTPUT/kernel_details.csv
    flavour, else the text export's op_summary_slice_*.csv (same rows, superset of columns)."""
    root = _rank_root(Path(trace), rank)
    files = sorted(glob.glob(str(root / "**" / "kernel_details.csv"), recursive=True))
    flavour = "kernel_details.csv"
    if not files:
        files = sorted(glob.glob(str(root / "**" / "op_summary_slice_*.csv"), recursive=True))
        flavour = "op_summary_slice_*.csv"
    if not files:
        raise SystemExit(f"[exposure] no kernel_details.csv / op_summary_slice_*.csv under {root}")

    starts, durs, streams, ids, waits = [], [], [], [], []
    shape_ids, util, macs, mte2s, vecs = [], [], [], [], []
    shapes: list = []
    shape_map: dict[tuple, int] = {}
    nid, tid = [], []
    names, types = [], []
    name_map: dict[str, int] = {}
    type_map: dict[str, int] = {}
    for path in files:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            rd = csv.reader(fh)
            header = next(rd)
            ix = {k: _pick_header(header, v) for k, v in _COL_ALIASES.items()}
            if min(ix["stream"], ix["name"], ix["start"], ix["dur"]) < 0:
                raise SystemExit(f"[exposure] unexpected header in {path}: {header[:8]}")
            for row in rd:
                if not row:
                    continue
                try:
                    st_v = float(row[ix["start"]])
                    du_v = float(row[ix["dur"]])
                except (TypeError, ValueError):
                    continue          # model/placeholder rows carry N/A timestamps
                if du_v < 0 or st_v <= 0:
                    continue
                try:
                    sm_v = int(float(row[ix["stream"]]))
                except (TypeError, ValueError):
                    sm_v = -1         # COMMUNICATION rows: stream is not exported here
                nm = row[ix["name"]].strip() or "N/A"
                ni = name_map.get(nm)
                if ni is None:
                    ni = len(names)
                    name_map[nm] = ni
                    names.append(nm)
                ty = row[ix["type"]].strip() if ix["type"] >= 0 else "?"
                ti = type_map.get(ty)
                if ti is None:
                    ti = len(types)
                    type_map[ty] = ti
                    types.append(ty)
                starts.append(st_v)
                durs.append(du_v)
                streams.append(sm_v)
                try:
                    ids.append(int(float(row[ix["id"]])) if ix["id"] >= 0 else -1)
                except (TypeError, ValueError):
                    ids.append(-1)
                try:
                    waits.append(float(row[ix["wait"]]) if ix["wait"] >= 0 else 0.0)
                except (TypeError, ValueError):
                    waits.append(0.0)
                nid.append(ni)
                tid.append(ti)
                shp = None
                if ix.get("in_shapes", -1) >= 0:
                    shp = (row[ix["in_shapes"]].strip(),
                           row[ix["out_shapes"]].strip() if ix.get("out_shapes", -1) >= 0 else "",
                           row[ix["dtype"]].strip() if ix.get("dtype", -1) >= 0 else "")
                if shp is None or shp == ("N/A", "N/A", "N/A"):
                    shape_ids.append(-1)
                else:
                    si = shape_map.get(shp)
                    if si is None:
                        si = len(shapes)
                        shape_map[shp] = si
                        shapes.append(shp)
                    shape_ids.append(si)
                vals = []
                for key in ("util", "mac", "mte2", "vec"):
                    j = ix.get(key, -1)
                    try:
                        vals.append(float(row[j]) if j >= 0 else np.nan)
                    except (TypeError, ValueError):
                        vals.append(np.nan)
                util.append(vals[0])
                macs.append(vals[1])
                mte2s.append(vals[2])
                vecs.append(vals[3])

    order = np.argsort(np.asarray(starts, dtype=np.float64), kind="stable")
    return Tasks(
        start=np.asarray(starts, dtype=np.float64)[order],
        dur=np.asarray(durs, dtype=np.float64)[order],
        stream=np.asarray(streams, dtype=np.int64)[order],
        task_id=np.asarray(ids, dtype=np.int64)[order],
        name_id=np.asarray(nid, dtype=np.int32)[order],
        names=names,
        type_id=np.asarray(tid, dtype=np.int32)[order],
        types=types,
        wait=np.asarray(waits, dtype=np.float64)[order],
        source=f"{flavour} under {root.name}",
        shape_id=np.asarray(shape_ids, dtype=np.int32)[order],
        ratios=np.stack([np.asarray(util), np.asarray(macs),
                         np.asarray(mte2s), np.asarray(vecs)], axis=1)[order]
        if util else None,
        shapes=shapes,
    )


def _find_db(trace: Path, rank: int) -> Path | None:
    root = _rank_root(Path(trace), rank)
    dbs = sorted(glob.glob(str(root / "**" / "msprof_*.db"), recursive=True))
    return Path(dbs[0]) if dbs else None


def fill_streams(t: Tasks, db: Path | None) -> dict:
    """Fill stream ids the CSV does not carry (COMMUNICATION rows export ``N/A``).

    ``TASK.startNs`` is unique in the db, so the join is exact by construction; we match the
    nearest start within 1 µs and report the coverage.  Without a db the rows keep stream
    ``-1`` (one synthetic comm stream) and the returned info says so.
    """
    missing = np.flatnonzero(t.stream < 0)
    info = {"missing_stream_rows": int(missing.size), "filled_from_db": 0, "db": None}
    if missing.size == 0:
        return info
    if db is None:
        t.stream[t.stream < 0] = -1000 - t.type_id[t.stream < 0]
        info["fallback"] = "synthetic per-type stream (-1000-type)"
        return info
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        n = int(con.execute("select count(*) from TASK").fetchone()[0])
        ns = np.empty(n, dtype=np.int64)
        sid = np.empty(n, dtype=np.int64)
        for k, row in enumerate(con.execute("select startNs, streamId from TASK order by startNs")):
            ns[k] = row[0]
            sid[k] = row[1]
    finally:
        con.close()
    q = np.rint(t.start[missing] * 1e3).astype(np.int64)
    j = np.searchsorted(ns, q)
    j = np.clip(j, 1, len(ns) - 1)
    left = np.abs(ns[j - 1] - q)
    right = np.abs(ns[j] - q)
    take = np.where(right <= left, j, j - 1)
    dist = np.minimum(left, right)
    ok = dist <= 1000                       # <= 1 us
    t.stream[missing[ok]] = sid[take[ok]]
    info["filled_from_db"] = int(ok.sum())
    info["db"] = db.name
    for k in np.flatnonzero(~ok):
        t.stream[missing[k]] = -1000 - int(t.type_id[missing[k]])
    info["fallback"] = "synthetic per-type stream for unmatched rows"
    return info


def load_npz(path: Path) -> Tasks:
    """Load a ``R49_cache_*.npz`` (start/dur/stream/name_id/type_id/names/types)."""
    z = np.load(path, allow_pickle=True)
    names = [str(x) for x in z["names"]]
    types = [str(x) for x in z["types"]]
    t = Tasks(
        start=np.asarray(z["start"], dtype=np.float64),
        dur=np.asarray(z["dur"], dtype=np.float64),
        stream=np.asarray(z["stream"], dtype=np.int64),
        task_id=np.asarray(z["op_id"], dtype=np.int64) if "op_id" in z else np.full(len(z["start"]), -1),
        name_id=np.asarray(z["name_id"], dtype=np.int32),
        names=names,
        type_id=np.asarray(z["type_id"], dtype=np.int32),
        types=types,
        wait=np.asarray(z["wait"], dtype=np.float64) if "wait" in z else None,
        source=f"npz {path.name}",
    )
    return t


def load_host(trace: Path, rank: int) -> HostAPI | None:
    """Read host dispatch events from ``msprof_*.db`` (CANN_API).  None when unavailable."""
    root = _rank_root(Path(trace), rank)
    dbs = sorted(glob.glob(str(root / "**" / "msprof_*.db"), recursive=True))
    if not dbs:
        return None
    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro", uri=True)
    try:
        rows = con.execute(
            "select a.startNs, a.endNs, s.value from CANN_API a "
            "join STRING_IDS s on s.id = a.name"
        ).fetchall()
    except sqlite3.Error:
        return None
    finally:
        con.close()
    if not rows:
        return None
    rows.sort(key=lambda r: r[1])
    return HostAPI(
        start=np.asarray([r[0] for r in rows], dtype=np.float64) / 1e3,
        end=np.asarray([r[1] for r in rows], dtype=np.float64) / 1e3,
        names=[str(r[2]) for r in rows],
        source=Path(dbs[0]).name,
    )


# ------------------------------------------------------------------------ step cutting
def _period_cut(name_id: np.ndarray) -> tuple[list[tuple[float, float]], dict]:
    """r49_analyze.period_cut, index windows (same algorithm, kept byte-for-byte)."""
    n = len(name_id)
    lo, hi = 200, min(4000, n // 4)
    probe = list(range(0, n - hi, max(1, (n - hi) // 600)))[:600]
    best = (0.0, None)
    for P in range(lo, hi):
        hit = int((name_id[np.asarray(probe)] == name_id[np.asarray(probe) + P]).sum())
        sc = hit / len(probe) if probe else 0.0
        if sc > best[0]:
            best = (sc, P)
    P = best[1]
    if not P or best[0] < 0.5:
        raise SystemExit("[exposure] no clear step period")
    m = (name_id[:-P] == name_id[P:]).astype(np.int8)
    pref = np.concatenate([[0], np.cumsum(m)])
    need = int(0.90 * P)
    starts, i = [], 0
    while i + P <= len(m):
        if pref[i + P] - pref[i] >= need:
            starts.append(i)
            i += P
        else:
            i += 1
    info = {"method": "period_cut", "period_tasks": int(P), "match": round(best[0], 3),
            "n_steps": len(starts)}
    return [(int(s), int(s + P)) for s in starts], info


def cut_steps(t: Tasks, min_steps: int = 5, method: str = "auto") -> tuple[list[tuple[float, float]], dict, np.ndarray]:
    """Return step windows ``[(lo, hi)]`` in µs plus the step id of every task.

    Preferred cut: the ``c`` index inside ``hcom_*_AicpuKernel_<P>_<b>_<c>`` names.  A step
    starts at its first collective; only ``c`` values with the modal collective count keep
    (decode); capture/prefill replays are dropped.  Fallback: r49 period_cut (windows are task
    index ranges -> converted to time windows; step id by index).
    """
    names = t.names
    if method == "period":
        return _period_windows(t)
    bc = []
    for nm in names:
        m = HCOM_BC_RE.match(nm)
        bc.append((-1, -1) if not m else (int(m.group(1)), int(m.group(2))))
    bc = np.asarray(bc, dtype=np.int64)
    step_of_name = bc[:, 1]
    b_of_name = bc[:, 0]
    step = step_of_name[t.name_id]
    has = step >= 0
    # drop names whose hcom pattern has no ``c`` (e.g. bare hcom_... names)
    hidx = np.flatnonzero(has)
    if hidx.size >= max(8, 2 * min_steps):
        cs = step[hidx]
        cnt = Counter(cs.tolist())
        # the decode replay is the *modal count* (e.g. 81 collectives/step); capture replays
        # have a different count and are dropped
        per_step = Counter(cnt.values()).most_common(1)[0][0]
        if per_step >= 8:
            keep_c = sorted(c for c, k in cnt.items() if k == per_step)
            if len(keep_c) >= min_steps:
                first = {}
                for i in hidx:
                    c = int(step[i])
                    if c not in keep_c:
                        continue
                    if c not in first or t.start[i] < t.start[first[c]]:
                        first[c] = int(i)
                marks = [(c, float(t.start[first[c]])) for c in keep_c]
                marks.sort()
                windows = []
                for (c0, t0), (c1, t1) in zip(marks, marks[1:]):
                    if t1 - t0 > 1.0:
                        windows.append((t0, t1))
                ids = np.full(len(t), -1, dtype=np.int64)
                for k, (c0, t0), in enumerate(marks[:-1]):
                    ids[(step == c0)] = k
                # a replay range can contain a multi-hundred-ms stall (host hiccup / exit of a
                # capture); such a window is not a step and would swamp every per-step mean.
                L = np.asarray([h - l for l, h in windows], dtype=np.float64)
                if windows:
                    med = float(np.median(L))
                    lim = max(3.0 * med, 50e3)
                    keep = [(l, h) for (l, h) in windows if (h - l) <= lim]
                    dropped = len(windows) - len(keep)
                    windows = keep
                else:
                    dropped = 0
                info = {
                    "method": "hcom-c-index",
                    "long_windows_dropped": dropped,
                    "wall_median_ms": round(med / 1e3, 3) if windows else None,
                    "collectives_per_step": per_step,
                    "n_steps": len(windows),
                    "steps_dropped": [c for c in sorted(cnt) if c not in keep_c],
                    "c_range": [int(min(keep_c)), int(max(keep_c))],
                }
                return windows, info, ids

    return _period_windows(t)


def _period_windows(t: Tasks):
    """r49-style index windows converted to time windows (fallback / --cut period)."""
    if len(t) < 400:
        lo = float(t.start.min())
        hi = float((t.start + t.dur).max())
        return [(lo, hi)], {"method": "single-window", "n_steps": 1}, np.zeros(len(t), dtype=np.int64)
    idx_windows, info = _period_cut(t.name_id)
    st = t.start
    windows = []
    ids = np.full(len(t), -1, dtype=np.int64)
    for k, (i0, i1) in enumerate(idx_windows):
        lo = float(st[i0])
        hi = float(st[i1]) if i1 < len(st) else float((st[-1] + t.dur[-1]))
        windows.append((lo, hi))
        ids[i0:i1] = k
    info["method"] = "period_cut"
    return windows, info, ids


# ------------------------------------------------------------------------ the maths
def coverage(s: np.ndarray, e: np.ndarray):
    """Union coverage on a merged timeline.

    Returns ``(covered, busy, xs, pref_all, pref_double)``:

    * ``covered[i]`` = length of task ``i``'s interval covered by at least one *other* task
      (``cnt >= 2`` on that elementary segment; touching endpoints have zero measure).
    * ``busy`` = length of the union of all intervals.
    * ``pref_all`` / ``pref_double`` = prefix sums of segment length weighted by
      ``cnt > 0`` / ``cnt >= 2`` over the sorted breakpoints ``xs`` -> lets callers query the
      covered length of an arbitrary interval (used for the launch bubbles).
    """
    xs = np.unique(np.concatenate([s, e]))
    li = np.searchsorted(xs, s)
    hi = np.searchsorted(xs, e)
    d = np.zeros(xs.size)
    np.add.at(d, li, 1.0)
    np.add.at(d, hi, -1.0)
    cnt = np.cumsum(d)[:-1]
    lens = np.diff(xs)
    busy = float(lens[cnt > 0.0].sum())
    pref_all = np.concatenate([[0.0], np.cumsum(lens * (cnt > 0.0))])
    pref_dbl = np.concatenate([[0.0], np.cumsum(lens * (cnt >= 2.0))])
    covered = pref_dbl[hi] - pref_dbl[li]
    return covered, busy, xs, pref_all, pref_dbl


def _interval_cover(xs: np.ndarray, pref: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    li = np.searchsorted(xs, lo)
    hi_i = np.searchsorted(xs, hi)
    return pref[hi_i] - pref[li]


def stream_prev_end(t: Tasks) -> np.ndarray:
    """End of the previous task on the same stream (NaN when this is the stream's first)."""
    n = len(t)
    end = t.start + t.dur
    out = np.full(n, np.nan)
    order = np.lexsort((t.start, t.stream))
    prev_stream = np.concatenate([[-1], t.stream[order][:-1]])
    prev_end = np.concatenate([[np.nan], end[order][:-1]])
    same = prev_stream == t.stream[order]
    vals = np.where(same, prev_end, np.nan)
    out[order] = vals
    return out


# ------------------------------------------------------------------------ host ledger
def _is_launch_api(name: str) -> bool:
    """Host rows that hand work to the device (as opposed to tiling/stream queries)."""
    n = name
    return n.startswith("aclnn") or n.endswith("_Tiling") or n in ("launch", "aclrtLaunchKernelWithHostArgs")


def host_ledger(t: Tasks, api: HostAPI) -> dict:
    """Host-side launch ledger, per dispatch family, computed without any task<->API join.

    The export gives host dispatch timestamps (``CANN_API``) but no reliable per-launch link:
    ``TASK.connectionId`` is a capture-time id that every graph replay reuses, ``CANN_API``
    has no stream column, and ``task_time`` does not carry the collective rows at all.  So we
    measure what *is* well defined for each host dispatch ``d`` (its end time):

    * ``empty``  = the device had no task in flight at ``d``.  Only then is the dispatch's
      latency on the critical path; a dispatch into a busy device is covered by queued work.
    * ``lat``    = next device kernel start after ``d`` minus ``d`` (>=0).  For an empty-queue
      dispatch this is the true launch delay of that operator family.

    Returns {"families": [...], "empty_queue_frac": ..., "host_throughput_us": ...}.
    """
    order = np.argsort(t.start, kind="stable")
    st = t.start[order]
    pmax = np.maximum.accumulate((t.start + t.dur)[order])
    end = api.end
    keep = np.asarray([_is_launch_api(n) for n in api.names], dtype=bool)
    if not keep.any():
        return {"families": [], "empty_queue_frac": 0.0, "dispatch_rows": 0}
    end = end[keep]
    fam = np.asarray([family(n) for n, k in zip(api.names, keep) if k], dtype=object)
    j = np.searchsorted(st, end, side="right")
    busy = (j > 0) & (np.where(j > 0, pmax[np.maximum(j - 1, 0)], -np.inf) > end)
    nxt = np.where(j < st.size, st[np.minimum(j, st.size - 1)], np.nan)
    lat = np.maximum(0.0, nxt - end)
    empty = ~busy
    rows = []
    for f in np.unique(fam):
        m = fam == f
        e = empty[m]
        la = lat[m]
        le = la[e]
        rows.append({
            "api_family": str(f),
            "dispatches": int(m.sum()),
            "empty_queue": int(e.sum()),
            "empty_queue_frac": float(e.mean()) if m.any() else 0.0,
            "lat_next_start_mean_us": float(np.nanmean(la)) if m.any() else None,
            "lat_empty_mean_us": float(np.nanmean(le)) if le.size else None,
            "lat_empty_p50_us": float(np.nanpercentile(le, 50)) if le.size else None,
            "dispatch_cost_us": float(np.mean((api.end - api.start)[keep][m])),
        })
    rows.sort(key=lambda r: -r["dispatches"])
    span = float(end.max() - end.min()) if end.size else 0.0
    return {
        "source": api.source,
        "method": "per-dispatch: device idle at dispatch (empty queue) + next kernel start",
        "dispatch_rows": int(keep.sum()),
        "empty_queue_frac": float(empty.mean()) if empty.size else 0.0,
        "host_throughput_us": span / max(1, end.size - 1),
        "families": rows,
    }


# ------------------------------------------------------------------------ roofline
# Fixed 口径 (do not tune per run): dense bf16 peak of one Ascend 950PR die and the
# cold-measured HBM bandwidth of this card.  Everything below is derived from these two
# numbers plus the shapes that the trace itself exports.
P_PEAK_TFLOPS = 371.71
HBM_GBPS = 1220.0

MODEL = {
    "batch": 8,          # decode tokens/step  (measured: SwiGlu 8x512, Matmul 8x2048)
    "hidden": 2048,
    "moe_inter": 512,
    "experts": 256,
    "top_k": 8,
    "head_dim": 256,
    "vocab": 248320,
    "layers": 40,
    "hc_dim": 8192,      # HC.mix residual width (4 streams x 2048)
    "hc_rank": 256,      # HC.mix low-rank bottleneck
    "tp": 2,
}

# families whose per-element arithmetic is documented; value = FLOPs per element
_VEC_FLOPS_PER_ELEM = {
    "SwiGlu": 4.0,              # silu(x)*gate: exp/div/mul/mul
    "aclnnMul": 1.0,
    "aclnnAdd": 1.0,
    "aclnnSub": 1.0,
    "aclnnInplaceCopy": 1.0,    # cast / copy
    "aclnnInplaceZero": 0.0,
    "aclnnInplaceFillScalar": 0.0,
    "l2norm_fwd_kernel2": 5.0,  # 2 mul + 1 add + 1 rsqrt + 1 mul
    "fused_gdn_gating_kernel": 12.0,
    "CausalConv1d": 6.0,        # 3-tap conv: 3 mul + 3 add
    "_combine_final_kernel": 4.0,
    "_decode_init": 1.0,
    "_decode_finalize": 1.0,
    "_hc_stats_kernel": 4.0,
}
# table-lookup families: the first input is the whole table, only the gathered rows are read
_GATHER_FAMS = {
    "aclnnEmbedding": "gather rows of the embedding table",
    "aclnnIndex": "index_select",
    "aclnnSearchSorted": "binary search over a sorted table",
    "_prepare_rope_positions_kernel": "gather rope table rows",
}
# families whose exported shapes are N/A: element count taken as [batch, hidden]
_ASSUMED_ELEMS = {
    "l2norm_fwd_kernel2": (8, 128),
    "fused_gdn_gating_kernel": (8, 256),
    "CausalConv1d": (8, 4096),
    "_hc_stats_kernel": (8, 8192),
    "_combine_final_kernel": (8, 8192),
    "_decode_init": (8, 8192),
    "_decode_finalize": (8, 2048),
}
# cannot be derived from the exported shapes without the kernel source -> reported as n/a
_UNMODELED = {
    "aclnnGenericBlockSparseAttention": "block-sparse MLA: 导出形状只有块表，KV 实际读取量未知",
    "LightningIndexerV2": "稀疏索引器: KV 采样比例未知，按全量算会超 HBM 5x",
    "aclnnLightningIndexerV2Metadata": "元数据 kernel，无张量运算",
    "HcclLaunchAicpuKernel": "HCCL 发射代理：只下发 SDMA 描述符，无算术；时间在等 AICORE 队列",
    "aclnnRecurrentGatedDeltaRule": "线性注意力递推，形状含状态张量，算术量需 kernel 源码",
}


def _parse_shape(text: str):
    """'8,2048;512,2048' -> [[8, 2048], [512, 2048]]; None if unparsable."""
    out = []
    for part in (text or "").split(";"):
        part = part.strip().strip('"')
        if not part or part.upper() == "N/A":
            continue
        try:
            out.append([int(x) for x in part.split(",") if x.strip() not in ("", "N/A")])
        except ValueError:
            return None
    return out or None


def _elem_bytes(dt: str) -> float:
    for tok in (dt or "").replace(";", ",").split(","):
        t = tok.strip().upper()
        if not t or t == "N/A":
            continue
        if "BF16" in t or "FLOAT16" in t or "FP16" in t:
            return 2.0
        if t.startswith("FLOAT") or t.startswith("FP32") or "INT32" in t:
            return 4.0
        if "INT64" in t or "UINT64" in t or "DOUBLE" in t:
            return 8.0
        if "INT8" in t or "UINT8" in t:
            return 1.0
    return 2.0


def _prod(xs) -> float:
    n = 1.0
    for v in xs:
        n *= float(v)
    return n


def _op_cost(fam: str, in_s: str, out_s: str, dt: str):
    """(flops, bytes) for one task row, or (None, None) when it cannot be derived.

    Formulas (also listed in R79_MONITOR_TABLE.md §2):
      matmul          flops = 2*M*N*K,        bytes = (M*K + K*N + M*N)*eb
      grouped matmul  flops = 2*M*N*K,        bytes = (M*K + E_hit*K*N + M*N)*eb, E_hit = min(E, M)
      hc down/up      as matmul with [T,8192]x[8192,256] / [T,256]x[256,8192], T = batch
      allreduce       flops = 0,              bytes = 2*(N-1)/N * tokens*hidden*eb   (ring, N = TP)
      element-wise    flops = c*elems,        bytes = (elems_in + elems_out)*eb
    """
    eb = _elem_bytes(dt)
    ins = _parse_shape(in_s)
    outs = _parse_shape(out_s)

    if fam.startswith("hcom_"):
        size = MODEL["batch"] * MODEL["hidden"] * eb
        n = MODEL["tp"]
        return 0.0, 2.0 * (n - 1) / n * size
    if fam.startswith("aclnnGroupedMatmul") or fam.startswith("GroupedMatmul"):
        if not ins or len(ins) < 2 or len(ins[0]) < 2 or len(ins[1]) < 3:
            return None, None
        m, k = ins[0][0], ins[0][1]
        e, n = ins[1][-3], ins[1][-1]
        # routed MoE: ``m`` rows are already (token, expert) pairs.  The number of *distinct*
        # experts hit is a property of this step's routing, not of the shape.  Use the
        # smallest self-consistent value (one slice per top-k slot); the upper bound
        # min(E, m) would imply >100% of HBM and is therefore excluded (see R79 §2.3).
        e_hit = float(min(e, MODEL["top_k"]))
        return 2.0 * m * n * k, (m * k + e_hit * k * n + m * n) * eb
    if (fam.startswith("aclnnMatmul") or fam.startswith("aclnnMm")
            or fam.startswith("MatMulV3") or fam.startswith("aclnnMatMul")):
        if not ins or len(ins) < 2 or len(ins[0]) < 2 or len(ins[1]) < 2:
            return None, None
        (m, k), (n, _k) = ins[0][-2:], ins[1][-2:]
        return 2.0 * m * n * k, (m * k + k * n + m * n) * eb
    if fam in ("_hc_down_dot_kernel", "_hc_up_dot_kernel"):
        t = MODEL["batch"]
        if fam.startswith("_hc_down"):
            m, k, n = t, MODEL["hc_dim"], MODEL["hc_rank"]
        else:
            m, k, n = t, MODEL["hc_rank"], MODEL["hc_dim"]
        return 2.0 * m * n * k, (m * k + k * n + m * n) * eb
    if fam in _UNMODELED:
        return None, None
    if fam in _GATHER_FAMS:
        # only the gathered rows are read: (output + index) elements, not the whole table
        out_e = _prod(outs[0]) if outs else 0.0
        idx_e = min((_prod(i) for i in ins), default=0.0) if ins else 0.0
        return 0.0, (out_e + idx_e) * eb
    if fam.startswith("aclnnApplyTopKTopP"):
        # sort/top-p: no arithmetic FLOPs, but the full-vocab logits + two index tensors move
        if not ins:
            return None, None
        elems = _prod(ins[0])
        outs_e = sum(_prod(o) for o in outs) if outs else 0.0
        return 0.0, (elems + outs_e) * _elem_bytes(dt or "FLOAT")

    coeff = _VEC_FLOPS_PER_ELEM.get(fam)
    if coeff is None:
        # unregistered family with exported shapes: count it as element-wise, 1 FLOP/element
        # (a lower bound on its arithmetic; bytes are exact for a read+write pass)
        if not outs:
            return None, None
        coeff = 1.0
    if outs:
        elems_out = _prod(outs[0])
    else:
        elems_out = _prod(_ASSUMED_ELEMS.get(fam, (MODEL["batch"], MODEL["hidden"])))
    elems_in = _prod(ins[0]) if ins else elems_out
    return coeff * elems_out, (elems_in + elems_out) * eb


def judge_bottleneck(p_peak, hbm, mac, mte2, vec, fam: str) -> str:
    """cube / dma / vec / latency, measured ratios first, roofline distance second."""
    if fam.startswith("hcom_"):
        return "latency(peer)"
    if "HcclLaunch" in fam:
        return "latency(launch)"
    if mte2 is not None and not np.isnan(mte2) and mte2 >= 0.5:
        return "dma"
    if mac is not None and not np.isnan(mac) and mac >= 0.5:
        return "cube"
    if p_peak is not None and p_peak >= 30.0:
        return "cube"
    if hbm is not None and hbm >= 50.0:
        return "dma"
    if vec is not None and not np.isnan(vec) and vec >= 0.35:
        return "vec"
    return "latency"


def _roof_util(p_peak, hbm):
    """single-number utilization = the closer of the two roofs (percent)."""
    vals = [v for v in (p_peak, hbm) if v is not None and not np.isnan(v)]
    return max(vals) if vals else None


def headroom(exposed_ms, util_pct, target_pct: float):
    """exposed * (1 - util/target), clamped at 0; None when utilization is unknown."""
    if exposed_ms is None or util_pct is None or np.isnan(util_pct):
        return None
    u = util_pct / 100.0
    return max(0.0, exposed_ms * (1.0 - u / (target_pct / 100.0)))


def headroom_kind(bottleneck: str, exposed_ms: float, util_pct, per_call_us: float,
                  hbm_pct=None, p_peak=None) -> str:
    """real = on the critical path with a roofline lever; fake = cannot be bought back."""
    if exposed_ms <= 0:
        return "none"
    if bottleneck.startswith("latency(peer"):
        return "fake-peer"          # peer wait, not traffic: deleting the op does not remove it
    if bottleneck.startswith("latency(launch"):
        return "fake-latency"       # descriptor push, covered by the compute stream
    if util_pct is None:
        return "unmodeled"
    if per_call_us is not None and per_call_us < 5.0 and util_pct < 1.0:
        return "fake-latency"       # launch/dependency bound, no utilization lever
    if bottleneck == "dma" or (hbm_pct is not None and hbm_pct >= 20.0):
        return "real-bw"
    if bottleneck == "cube" or (p_peak is not None and p_peak >= 5.0):
        return "real-cube"
    if bottleneck == "vec":
        return "partial-vec"
    return "fake-latency"


def _cost_arrays(t: Tasks) -> dict:
    """Per-row FLOPs / bytes, memoised over (name, shape) pairs."""
    n = len(t)
    flops = np.full(n, np.nan)
    nbytes = np.full(n, np.nan)
    sid = t.shape_id if t.shape_id is not None else np.full(n, -1, dtype=np.int64)
    key = np.stack([t.name_id.astype(np.int64), sid.astype(np.int64)], axis=1)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    cf = np.full(uniq.shape[0], np.nan)
    cb = np.full(uniq.shape[0], np.nan)
    for u in range(uniq.shape[0]):
        ni, si = int(uniq[u, 0]), int(uniq[u, 1])
        # shape-less rows (collectives, the HC dots, the N/A vector kernels) are still modelled
        # from MODEL; only the matmul-like families need an exported shape.
        in_s, out_s, dt = (t.shapes[si] if (si >= 0 and t.shapes) else ("", "", ""))
        f, b = _op_cost(family(t.names[ni]), in_s, out_s, dt)
        if f is not None:
            cf[u] = f
        if b is not None:
            cb[u] = b
    flops = cf[inv]
    nbytes = cb[inv]
    return {"flops": flops, "bytes": nbytes}


# ------------------------------------------------------------------------ analysis
def analyze(
    t: Tasks,
    windows: list[tuple[float, float]],
    step_ids: np.ndarray | None = None,
    host: HostAPI | None = None,
    evidence_family: str | None = None,
    max_steps: int = 0,
) -> dict:
    """Per-task exposure / hidden / bubble, per-family totals, per-step ledger."""
    n = len(t)
    end = t.start + t.dur
    fam_names = [family(nm) for nm in t.names]
    fam_ids = {f: i for i, f in enumerate(sorted(set(fam_names)))}
    task_fam = np.asarray([fam_ids[fam_names[ni]] for ni in t.name_id], dtype=np.int32)
    fam_list = [None] * len(fam_ids)
    for f, i in fam_ids.items():
        fam_list[i] = f
    nfam = len(fam_list)

    prev_end = stream_prev_end(t)

    if max_steps:
        windows = windows[:max_steps]

    cost = _cost_arrays(t)
    row_flops = cost["flops"]
    row_bytes = cost["bytes"]
    ratio = t.ratios
    # 0 calls | 1 occ | 2 exposed | 3 hidden | 4 bubble | 5 bubble_in_idle | 6 wait | 7 lb
    # 8 flops | 9 bytes | 10 n_flops | 11 n_bytes | 12..19 ratio sums+counts (util/mac/mte2/vec)
    acc = np.zeros((nfam, 20))
    step_rows = []
    ev = None
    if evidence_family:
        ev = {"family": evidence_family, "streams": defaultdict(lambda: {"us": 0.0, "tasks": 0.0}),
              "occ_us": 0.0, "n": 0.0, "steps": 0}

    for wi, (lo, hi) in enumerate(windows):
        sel = np.flatnonzero((end > lo) & (t.start < hi))
        if sel.size == 0:
            continue
        s = np.maximum(t.start[sel], lo)
        e = np.minimum(end[sel], hi)
        keep = (e - s) > EPS
        sel, s, e = sel[keep], s[keep], e[keep]
        if sel.size == 0:
            continue
        occ = e - s
        covered, busy, xs, pref_all, pref_dbl = coverage(s, e)
        exposed = np.maximum(0.0, occ - covered)
        hidden = occ - exposed

        # launch bubbles: stream was free from `b0` until this task actually started
        pe = prev_end[sel]
        b0 = np.maximum(np.where(np.isnan(pe), lo, pe), lo)
        bub = np.maximum(0.0, s - b0)
        bub_exp = bub - _interval_cover(xs, pref_all, b0, s)
        bub_hid = bub - bub_exp

        # guaranteed (unconditional) lower bound on the removal benefit: delete k, leave every
        # other task where it is.  The makespan can only shrink if k is the unique last-ending
        # task, and then by exactly its lead over the runner-up.  No dependency edge needed.
        T = float(e.max())
        if e.size > 1:
            second = float(np.partition(e, -2)[-2])
            uniq = (int((e == T).sum()) == 1)
        else:
            second, uniq = 0.0, True
        lb = np.where((e == T) & uniq, T - second, 0.0)
        exposed_lb = np.minimum(occ, np.maximum(0.0, lb))

        fam = task_fam[sel]
        np.add.at(acc[:, 0], fam, 1.0)
        np.add.at(acc[:, 1], fam, occ)
        np.add.at(acc[:, 2], fam, exposed)
        np.add.at(acc[:, 3], fam, hidden)
        np.add.at(acc[:, 4], fam, bub)
        np.add.at(acc[:, 5], fam, bub_exp)
        np.add.at(acc[:, 7], fam, exposed_lb)
        if t.wait is not None:
            np.add.at(acc[:, 6], fam, t.wait[sel])
        fl = row_flops[sel]
        by = row_bytes[sel]
        ok_f = np.isfinite(fl)
        ok_b = np.isfinite(by)
        if ok_f.any():
            np.add.at(acc[:, 8], fam[ok_f], fl[ok_f])
            np.add.at(acc[:, 10], fam[ok_f], 1.0)
        if ok_b.any():
            np.add.at(acc[:, 9], fam[ok_b], by[ok_b])
            np.add.at(acc[:, 11], fam[ok_b], 1.0)
        if ratio is not None:
            for j in range(4):
                rv = ratio[sel, j]
                ok_r = np.isfinite(rv)
                if ok_r.any():
                    np.add.at(acc[:, 12 + 2 * j], fam[ok_r], rv[ok_r])
                    np.add.at(acc[:, 13 + 2 * j], fam[ok_r], 1.0)

        wall = hi - lo
        idle = max(0.0, wall - busy)
        step_rows.append({
            "step": wi,
            "lo_us": float(lo), "hi_us": float(hi),
            "wall_us": float(wall), "busy_us": float(busy), "idle_us": float(idle),
            "sum_occ_us": float(occ.sum()), "sum_exposed_us": float(exposed.sum()),
            "sum_hidden_us": float(hidden.sum()),
            "double_us": float(busy - exposed.sum()),
            "sum_exposed_lb_us": float(exposed_lb.sum()),
            "sum_bubble_us": float(bub.sum()),
            "sum_bubble_exposed_us": float(bub_exp.sum()),
            "n_tasks": int(sel.size),
        })

        if ev is not None:
            tf = fam_ids.get(evidence_family)
            if tf is not None:
                tm = fam == tf
                if tm.any():
                    om = ~tm
                    if om.any():
                        o_s, o_e = s[om], e[om]
                        o_stream = t.stream[sel][om]
                        ov = (np.minimum(e[tm][:, None], o_e[None, :])
                              - np.maximum(s[tm][:, None], o_s[None, :]))
                        pos = ov > EPS
                        per_task = np.where(pos, ov, 0.0).sum(axis=1)
                        ev["occ_us"] += float(occ[tm].sum())
                        ev["n"] += float(tm.sum())
                        for stv in np.unique(o_stream):
                            m2 = o_stream == stv
                            ev["streams"][int(stv)]["us"] += float(np.where(pos[:, m2], ov[:, m2], 0.0).sum())
                            ev["streams"][int(stv)]["tasks"] += float(pos[:, m2].sum())
                    ev["steps"] += 1

    n_steps = max(1, len(step_rows))
    families = []
    for i, f in enumerate(fam_list):
        calls, occ, exposed, hidden, bub, bub_exp, wait = acc[i, :7]
        occ_ms = occ / 1e3 / n_steps
        exp_ms = exposed / 1e3 / n_steps
        flops = acc[i, 8] / n_steps if acc[i, 10] > 0 else None
        nbytes = acc[i, 9] / n_steps if acc[i, 11] > 0 else None
        ratios = {}
        for j, key in enumerate(("util", "mac", "mte2", "vec")):
            cnt = acc[i, 13 + 2 * j]
            ratios[key] = float(acc[i, 12 + 2 * j] / cnt) if cnt > 0 else None
        tflops = (flops / (occ_ms * 1e-3) / 1e12) if (flops is not None and occ_ms > 0) else None
        p_peak = (tflops / P_PEAK_TFLOPS * 100.0) if tflops is not None else None
        gbs = (nbytes / (occ_ms * 1e-3) / 1e9) if (nbytes is not None and occ_ms > 0) else None
        hbm = (gbs / HBM_GBPS * 100.0) if gbs is not None else None
        per_call = (occ / calls) if calls > 0 else None
        boot = judge_bottleneck(p_peak, hbm, ratios["mac"], ratios["mte2"], ratios["vec"], f)
        util = _roof_util(p_peak, hbm)
        families.append({
            "family": f,
            "calls_per_step": calls / n_steps,
            "occ_ms": occ_ms,
            "exposed_ms": exp_ms,
            "hidden_ms": hidden / 1e3 / n_steps,
            "bubble_ms": bub / 1e3 / n_steps,
            "bubble_exposed_ms": bub_exp / 1e3 / n_steps,
            "exposed_lb_ms": acc[i, 7] / 1e3 / n_steps,
            "wait_ms": wait / 1e3 / n_steps if t.wait is not None else None,
            "e_over_o": (exposed / occ) if occ > 0 else 0.0,
            # --- R79 roofline columns
            "per_call_us": per_call,
            "flops_per_step": flops,
            "tflops": tflops,
            "p_peak_pct": p_peak,
            "bytes_per_step": nbytes,
            "gbs": gbs,
            "hbm_pct": hbm,
            "hbm_pct_upper": hbm * (min(float(MODEL["experts"]),
                                         MODEL["batch"] * MODEL["top_k"]) / MODEL["top_k"])
            if (f.startswith("aclnnGrouped") and hbm is not None) else None,
            "bottleneck": boot,
            "util_pct": util,
            "headroom_50_ms": headroom(exp_ms, util, 50.0),
            "headroom_80_ms": headroom(exp_ms, util, 80.0),
            "headroom_kind": headroom_kind(boot, exp_ms, util, per_call, hbm, p_peak),
            "cube_util_pct": ratios["util"],
            "mac_ratio": ratios["mac"],
            "mte2_ratio": ratios["mte2"],
            "vec_ratio": ratios["vec"],
            "modelled_frac": (acc[i, 11] / calls) if calls > 0 else 0.0,
        })
    families.sort(key=lambda r: -r["exposed_ms"])

    def _sum(key):
        return float(sum(r[key] for r in step_rows))

    summary = {
        "steps": len(step_rows),
        "wall_ms": _sum("wall_us") / 1e3 / n_steps,
        "busy_ms": _sum("busy_us") / 1e3 / n_steps,
        "idle_ms": _sum("idle_us") / 1e3 / n_steps,
        "sum_occ_ms": _sum("sum_occ_us") / 1e3 / n_steps,
        "sum_exposed_ms": _sum("sum_exposed_us") / 1e3 / n_steps,
        "sum_hidden_ms": _sum("sum_hidden_us") / 1e3 / n_steps,
        "double_ms": _sum("double_us") / 1e3 / n_steps,
        "sum_exposed_lb_ms": _sum("sum_exposed_lb_us") / 1e3 / n_steps,
        "sum_bubble_stream_ms": _sum("sum_bubble_us") / 1e3 / n_steps,
        "sum_bubble_stream_idle_ms": _sum("sum_bubble_exposed_us") / 1e3 / n_steps,
        "tasks_per_step": sum(r["n_tasks"] for r in step_rows) / n_steps,
        "closure_busy_idle": abs((_sum("busy_us") + _sum("idle_us")) - _sum("wall_us"))
        / max(1.0, _sum("wall_us")),
        "closure_exposed": abs((_sum("sum_exposed_us") + _sum("double_us")) - _sum("busy_us"))
        / max(1.0, _sum("busy_us")),
    }

    host_out = host_ledger(t, host) if host is not None else None

    if ev is not None:
        streams = [{"stream": k, "overlap_us_per_step": v["us"] / max(1, ev["steps"]),
                    "task_overlaps_per_step": v["tasks"] / max(1, ev["steps"])}
                   for k, v in ev["streams"].items()]
        streams.sort(key=lambda d: -d["overlap_us_per_step"])
        ev_out = {"family": ev["family"], "occ_us_per_step": ev["occ_us"] / max(1, ev["steps"]),
                  "instances_per_step": ev["n"] / max(1, ev["steps"]),
                  "streams": streams, "steps": ev["steps"]}
    else:
        ev_out = None

    return {"families": families, "summary": summary, "steps": step_rows,
            "host": host_out, "evidence": ev_out}


# ------------------------------------------------------------------------- selftest
def _make(rows) -> Tasks:
    """rows: [(name, stream, start, dur, type)] -> Tasks (test helper)."""
    names, types = [], []
    nid, tid = [], []
    nmap, tmap = {}, {}
    st, du, sm = [], [], []
    for nm, stream, start, dur, ty in rows:
        if nm not in nmap:
            nmap[nm] = len(nmap)
            names.append(nm)
        if ty not in tmap:
            tmap[ty] = len(tmap)
            types.append(ty)
        nid.append(nmap[nm])
        tid.append(tmap[ty])
        st.append(float(start))
        du.append(float(dur))
        sm.append(int(stream))
    o = np.argsort(np.asarray(st), kind="stable")
    return Tasks(start=np.asarray(st)[o], dur=np.asarray(du)[o], stream=np.asarray(sm)[o],
                 task_id=np.arange(len(st)), name_id=np.asarray(nid, dtype=np.int32)[o],
                 names=names, type_id=np.asarray(tid, dtype=np.int32)[o], types=types)


def selftest(verbose: bool = True) -> int:
    """Three-task scenarios: full overlap => exposed 0; full serial => exposed = occupancy."""
    fails = []

    def check(label, got, want, tol=1e-6):
        ok = abs(got - want) <= tol
        if verbose:
            print(f"  [{'ok' if ok else 'FAIL'}] {label}: got {got:.6g}, want {want:.6g}")
        if not ok:
            fails.append(label)

    if verbose:
        print("selftest A: 3 tasks, full overlap + full serial")
    # T1 [0,10) s0 and T2 [0,10) s1 fully overlap; T3 [10,20) s0 is serial after T1
    ta = _make([("A", 0, 0.0, 10.0, "AI_CORE"),
                ("B", 1, 0.0, 10.0, "AI_CORE"),
                ("C", 0, 10.0, 10.0, "AI_CORE")])
    ra = analyze(ta, [(0.0, 20.0)])
    fam = {r["family"]: r for r in ra["families"]}
    s = ra["summary"]
    check("A occupancy", fam["A"]["occ_ms"] * 1e3, 10.0)
    check("A exposed (full overlap)", fam["A"]["exposed_ms"] * 1e3, 0.0)
    check("A hidden", fam["A"]["hidden_ms"] * 1e3, 10.0)
    check("B exposed (full overlap)", fam["B"]["exposed_ms"] * 1e3, 0.0)
    check("C exposed (full serial => = occupancy)", fam["C"]["exposed_ms"] * 1e3, 10.0)
    check("C bubble (serialised, no gap)", fam["C"]["bubble_ms"] * 1e3, 0.0)
    check("busy", s["busy_ms"] * 1e3, 20.0)
    check("idle", s["idle_ms"] * 1e3, 0.0)
    check("wall", s["wall_ms"] * 1e3, 20.0)
    check("sum exposed + double = busy", s["sum_exposed_ms"] + s["double_ms"], s["busy_ms"])

    if verbose:
        print("selftest B: 3 tasks, partial overlap (exposed = uncovered part)")
    # P1 [0,10) s0, P2 [6,16) s1, P3 [20,25) s0 (serial, after a 4 us stream gap)
    tb = _make([("P1", 0, 0.0, 10.0, "AI_VECTOR_CORE"),
                ("P2", 1, 6.0, 10.0, "AI_VECTOR_CORE"),
                ("P3", 0, 20.0, 5.0, "AI_VECTOR_CORE")])
    rb = analyze(tb, [(0.0, 25.0)])
    fb = {r["family"]: r for r in rb["families"]}
    check("P1 exposed (10-6)", fb["P1"]["exposed_ms"] * 1e3, 6.0)
    check("P1 hidden (6)", fb["P1"]["hidden_ms"] * 1e3, 4.0)
    check("P2 exposed (its uncovered tail 10..16)", fb["P2"]["exposed_ms"] * 1e3, 6.0)
    check("P2 hidden (6..10 overlap)", fb["P2"]["hidden_ms"] * 1e3, 4.0)
    check("P3 exposed (= occupancy)", fb["P3"]["exposed_ms"] * 1e3, 5.0)
    check("P3 bubble (stream free 10..20)", fb["P3"]["bubble_ms"] * 1e3, 10.0)
    check("P3 bubble hidden (P2 covers 10..16)", fb["P3"]["bubble_ms"] * 1e3
          - fb["P3"]["bubble_exposed_ms"] * 1e3, 6.0)
    check("P3 bubble exposed (device idle 16..20)", fb["P3"]["bubble_exposed_ms"] * 1e3, 4.0)

    if verbose:
        print("selftest C: family() aggregation")
    for raw, want in (("hcom_allReduce_AicpuKernel_503_12_7", "hcom_allReduce"),
                      ("aclnnMatmul_MatMulV3Common_MatMulV3", "aclnnMatmul"),
                      ("_hc_down_dot_kernel", "_hc_down_dot_kernel"),
                      ("MatMulV3_ND_ND_ND_4", "MatMulV3_ND_ND_ND")):
        got = family(raw)
        if verbose:
            print(f"  [{'ok' if got == want else 'FAIL'}] family({raw!r}) = {got!r}")
        if got != want:
            fails.append(f"family({raw})")

    if verbose:
        print("selftest:", "PASS" if not fails else f"FAIL {fails}")
    return 0 if not fails else 1


# ------------------------------------------------------------------------------ CLI
def _fmt_table(rows, top=20):
    hdr = (f"{'family':<34}{'calls':>7}{'occ ms':>9}{'exposed':>9}{'hidden':>9}"
           f"{'E/O':>7}{'bubble':>9}")
    out = [hdr, "-" * len(hdr)]
    for r in rows[:top]:
        out.append(f"{r['family'][:33]:<34}{r['calls_per_step']:>7.1f}{r['occ_ms']:>9.3f}"
                   f"{r['exposed_ms']:>9.3f}{r['hidden_ms']:>9.3f}{r['e_over_o']:>7.3f}"
                   f"{r['bubble_ms']:>9.3f}")
    return "\n".join(out)


def _fmt_roof(rows, top=None):
    """R79 monitoring table: exposure + FLOPs/bytes roofline + headroom."""
    hdr = (f"{'family':<33}{'/step':>7}{'occ ms':>8}{'exposed':>8}{'E/O':>6}"
           f"{'GFLOP':>8}{'TF':>7}{'%Pk':>6}{'MB':>8}{'GB/s':>7}{'%HBM':>6}"
           f"{'bottleneck':>12}{'hr50':>7}{'hr80':>7}  kind")
    out = [hdr, "-" * (len(hdr) + 10)]
    for r in (rows if top is None else rows[:top]):
        def f(v, w, p):
            return (f"{v:>{w}.{p}f}" if v is not None and not np.isnan(v) else " " * (w - 2) + "- ")
        out.append(f"{r['family'][:32]:<33}{r['calls_per_step']:>7.1f}{r['occ_ms']:>8.3f}"
                   f"{r['exposed_ms']:>8.3f}{r['e_over_o']:>6.3f}"
                   f"{f(r['flops_per_step'] / 1e9 if r['flops_per_step'] else None, 8, 2)}"
                   f"{f(r['tflops'], 7, 2)}"
                   f"{f(r['p_peak_pct'], 6, 2)}"
                   f"{f(r['bytes_per_step'] / 2**20 if r['bytes_per_step'] else None, 8, 2)}"
                   f"{f(r['gbs'], 7, 1)}"
                   f"{f(r['hbm_pct'], 6, 1)}"
                   f"{r['bottleneck']:>12}"
                   f"{(f(r['headroom_50_ms'], 7, 3) if not r['headroom_kind'].startswith('fake') else '      —')}"
                   f"{(f(r['headroom_80_ms'], 7, 3) if not r['headroom_kind'].startswith('fake') else '      —')}"
                   f"  {r['headroom_kind']}")
    return "\n".join(out)


def print_tables(res: dict, top: int = 18, min_exposed_ms: float = 0.2) -> None:
    """The three monitoring tables: A by exposure, B by occupancy, C by low utilization."""
    fams = res["families"]
    print("\n=== A. 按 exposed 降序（改哪个最值钱）===")
    print(_fmt_roof(fams, top))
    print("\n=== B. 按占用降序（对照 占用≠收益）===")
    print(_fmt_roof(sorted(fams, key=lambda r: -r["occ_ms"]), top))
    c = [r for r in fams if r["exposed_ms"] >= min_exposed_ms]
    c.sort(key=lambda r: (r["p_peak_pct"] is None,
                          r["p_peak_pct"] if r["p_peak_pct"] is not None else 1e9,
                          -r["exposed_ms"]))
    print(f"\n=== C. 按 %P_peak 升序，exposed >= {min_exposed_ms} ms/step（占用大、利用率低）===")
    print(_fmt_roof(c))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="occupancy/exposure ledger for one rank")
    ap.add_argument("--trace", help="rank export dir, or a parent holding <...>rankN_<pid>_<ts>_ascend_pt")
    ap.add_argument("--rank", type=int, default=0, choices=(0, 1))
    ap.add_argument("--npz", help="optional R49-style cache (start/dur/stream/name_id/names)")
    ap.add_argument("--json", dest="json_out", help="write every number here")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--no-host", action="store_true")
    ap.add_argument("--table", action="store_true",
                    help="print the R79 monitoring tables A/B/C (exposure + roofline)")
    ap.add_argument("--cut", choices=("auto", "period"), default="auto",
                    help="step windows: auto (collective c-index, r49 period as fallback) or period")
    ap.add_argument("--evidence", default="HcclLaunchAicpuKernel",
                    help="family whose co-running streams are broken down ('' to disable)")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    if not args.trace and not args.npz:
        ap.error("--trace or --npz is required")

    trace = Path(args.trace) if args.trace else None
    stream_fill = None
    if args.npz:
        t = load_npz(Path(args.npz))
    else:
        t = load_tasks(trace, args.rank)
        stream_fill = fill_streams(t, _find_db(trace, args.rank))

    windows, step_info, step_ids = cut_steps(t, method=args.cut)
    host = None if args.no_host or trace is None else load_host(trace, args.rank)
    res = analyze(t, windows, step_ids, host=host,
                  evidence_family=(args.evidence or None), max_steps=args.max_steps)

    meta = {
        "trace": str(trace) if trace else None,
        "rank": args.rank,
        "source": t.source,
        "n_tasks": len(t),
        "step_cut": step_info,
        "host": (host.source if host is not None else None),
        "stream_fill": stream_fill,
        "note": "one rank only; never sum kernels across ranks",
    }
    payload = {"meta": meta, **res}

    print(f"source : {t.source}")
    print(f"tasks  : {len(t)}  rank={args.rank}  step_cut={step_info.get('method')}  "
          f"steps={res['summary']['steps']}")
    s = res["summary"]
    print(f"wall   : {s['wall_ms']:.3f} ms/step = busy {s['busy_ms']:.3f} + idle {s['idle_ms']:.3f}"
          f"   (closure {s['closure_busy_idle']*100:.3f}%)")
    print(f"occ    : Σoccupancy {s['sum_occ_ms']:.3f} ms/step; "
          f"Σexposed {s['sum_exposed_ms']:.3f} + double {s['double_ms']:.3f} = busy "
          f"(closure {s['closure_exposed']*100:.3f}%)")
    print(f"bounds : guaranteed lower bound Σexposed_lb {s['sum_exposed_lb_ms']:.3f} ms/step "
          f"(the headline is the substitution upper bound)")
    print(f"bubble : per-stream Σbubble {s['sum_bubble_stream_ms']:.3f} ms/step "
          f"(not device time: streams overlap), device-idle part "
          f"{s['sum_bubble_stream_idle_ms']:.3f} ms/step")
    print(_fmt_table(res["families"], args.top))
    if res["evidence"]:
        e = res["evidence"]
        print(f"\n{ e['family'] }: {e['instances_per_step']:.1f} instances/step, "
              f"occupancy {e['occ_us_per_step']:.1f} us/step; co-running streams:")
        for r in e["streams"][:6]:
            print(f"   stream {r['stream']:>6}: overlap {r['overlap_us_per_step']:8.1f} us/step, "
                  f"{r['task_overlaps_per_step']:7.2f} task-overlaps/step")
    if res["host"]:
        h = res["host"]
        print(f"\nhost ledger: {h['dispatch_rows']} dispatches, "
              f"empty-queue {h['empty_queue_frac']*100:.1f}%, "
              f"host interval {h['host_throughput_us']:.1f} us/dispatch")
        for r in h["families"][:8]:
            p50 = r["lat_empty_p50_us"]
            p50_s = f"{p50:8.1f}" if p50 is not None else "     n/a"
            print(f"   {r['api_family'][:30]:<31} n={r['dispatches']:>7} "
                  f"empty={r['empty_queue_frac']*100:5.1f}% "
                  f"lat_empty p50={p50_s} us cost={r['dispatch_cost_us']:6.1f} us")
    else:
        print("\nhost ledger: none (no msprof_*.db with CANN_API) - launch delay not computable")

    if args.table:
        print_tables(res, top=args.top or 18)

    if args.json_out:
        Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=1, ensure_ascii=False)
        print(f"\nwrote {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
