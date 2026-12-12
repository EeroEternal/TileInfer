#!/usr/bin/env python3
"""E0: does ``aclnnGroupedMatmulV5`` time scale with the *group count* (not bytes)?

===============================================================================
WHAT THIS MEASURES, AND THE CRITERIA -- FIXED BEFORE THE RUN
===============================================================================
One projection only (gate_up), decode weight geometry ``[G, 2048, 512]`` bf16,
x = ``[rows, 2048]``, and **all rows live in group 0**; every other group is
empty (``group_list = [rows, 0, ..., 0]``, ``group_list_type=1`` = counts, the
vLLM call).  Sweep ``G = 32/64/128/256`` for ``rows = 8`` (decode) and ``64``
(this window's dominant shape).  Fit ``t(G) = p + s*G`` by least squares.

Criteria, from ``docs/design/moe_overhead.md`` §3.2/E0 (do not tune after):

  HOLDS     s in [0.07, 0.11] us/group AND p in [2.0, 5.0] us
            -> "scalar time is  ~G" is confirmed; direction 2 (drop G to E_hit)
               keeps its 1.30 ms/step upper bound.
  SLOPE-0   s < 0.02 us/group  (the doc's ``t(32) ~ 20 us`` shape)
            -> the mechanism is wrong; direction 2 is dead, fall back to 1c
               (G=128, 0.45 ms/step).
  PARTIAL   anything else: record the measured s, the CI and the actual
            t(256)-t(32) delta, which is the number direction 2 can bank.

The confound the criteria warn about: ``t(256)`` and ``t(32)`` differ in *total
weight bytes* (512 MiB vs 64 MiB) as well as in group count.  Two extra arms
separate them:

  CONTROL-K   G=256, weight fixed, only the first ``k`` groups non-empty,
              k in {1, 8}.  If time is flat in k, the per-group charge is not
              about the non-empty groups (bytes are hidden under scalar).
  CONTROL-V   G=32/64/128 taken as a dim-0 *view* of the same 512 MiB [256]
              buffer.  Same group count as the sweep, same allocation as G=256:
              if the view matches the freshly-allocated arm, the sweep's slope
              is a group-count effect, not a weight-residency effect.

Timing
------
``loop_us``  -- one event pair around ``batch`` back-to-back calls, best of
                ``rounds``; device busy time, comparable to the trace's 27.2 us.
                This is the primary number used for the fit.
``p50/p95``  -- ``--dist-batch B`` puts one event pair around B calls and divides
                by B, 200 samples.  **Do not use B=1 here**: ``Event.record()``
                costs ~10-20 us of *host* time on this stack, so a per-call pair
                measures the host gap as well and comes out ~30 us whatever G is
                (measured; that artefact is kept in the first run's JSON).  B=16
                amortises it and p50 lands within 0.25 us of ``loop_us``.
                Both are fitted separately; ``p50 - loop_us`` shows the residual.

Usage
-----
    .work/qwen4/venv/bin/python tools/moe_group_scaling.py --selftest   # no NPU
    .work/qwen4/venv/bin/python tools/device_lane.py --cards 1 --wait-min 30 --poll-sec 3 -- \
        bash /tmp/mm_gs_run.sh tools/moe_group_scaling.py --dist-batch 16 --iters 200 \
           --json .work/moe_e0/moe_e0_batched.json

G2 (``docs/topics/moe.md`` §3–§5; original ``docs/design/moe_round2_20261211.md`` §3/§7, 已归档)
-------------------------------------------------
Every run also emits a ``g2`` block: the same fitted ``s`` turned into the pre-registered G2 bound
``2*(256-C)*s - 8*(1-hit)*5.13 - 2`` per layer, times 40, at ``--g2-c`` (default 32) and
``--g2-hit`` (default the measured 0.7459).  That is the half of the G2 experiment that needs no
cache and no second arm - it decides whether the bound is 0.90 or 1.28 ms/step **before** any slot
table exists.  (0.737 / 0.89 / 1.26 were the values before the 2026-12-11 ``LayerSlotCache.plan``
correction, which stopped a call from evicting its own pending hits; see ``docs/topics/moe.md`` §4.)
``--recompute-g2 <run.json>`` re-emits the block from a saved run (CPU only).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ------------------------------------------------------------------ geometry
HIDDEN = 2048   # gate_up K
GU_N = 512      # gate_up N (gate 256 | up 256)
DTYPE = "bfloat16"
GROUPS = (32, 64, 128, 256)
ROWS = (8, 64)
NONEMPTY_CONTROL = (1, 8)   # CONTROL-K, at G=256


# ------------------------------------------------------------------ criteria (fixed)
S_LO, S_HI = 0.07, 0.11      # us/group
P_LO, P_HI = 2.0, 5.0        # us
S_SLOPE_ZERO = 0.02          # us/group -> "slope == 0" / mechanism dead
#: t(0.975, df=2) for the 4-point fits; df=1 if a fit loses a point.
TCRIT = {1: 12.706204736174703, 2: 4.302652729911275, 3: 3.182446305284263}


def gmm(torch_npu, x, weight, group_list, group_list_type: int = 1):
    """The exact call shape from vllm-ascend ``routed_experts.py:231/294``."""
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        bias=None,
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
    )[0]


# ------------------------------------------------------------------ stats helpers
def quantile(xs: Sequence[float], q: float) -> float:
    ordered = sorted(xs)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def summarise(xs: Sequence[float]) -> Dict[str, float]:
    return {
        "n": len(xs),
        "p50_us": round(quantile(xs, 0.50), 3),
        "p95_us": round(quantile(xs, 0.95), 3),
        "mean_us": round(statistics.fmean(xs), 3),
        "min_us": round(min(xs), 3),
        "max_us": round(max(xs), 3),
        "std_us": round(statistics.pstdev(xs), 3) if len(xs) > 1 else 0.0,
    }


def fit_linear(gs: Sequence[float], ts: Sequence[float]) -> Dict[str, Any]:
    """OLS ``t = p + s*g`` with a 95% CI on both coefficients (Student t)."""
    n = len(gs)
    if n < 3:
        raise ValueError(f"need >=3 points for a CI, got {n}")
    mg, mt = statistics.fmean(gs), statistics.fmean(ts)
    sxx = sum((g - mg) ** 2 for g in gs)
    sxy = sum((g - mg) * (t - mt) for g, t in zip(gs, ts))
    s = sxy / sxx
    p = mt - s * mg
    resid = [t - (p + s * g) for g, t in zip(gs, ts)]
    ssr = sum(r * r for r in resid)
    sst = sum((t - mt) ** 2 for t in ts)
    dof = n - 2
    sigma2 = ssr / dof if dof > 0 else float("inf")
    se_s = math.sqrt(sigma2 / sxx)
    se_p = math.sqrt(sigma2 * (1.0 / n + mg * mg / sxx))
    tc = TCRIT.get(dof, 2.0)
    return {
        "p_us": round(p, 3),
        "s_us_per_group": round(s, 5),
        "p_ci95": [round(p - tc * se_p, 3), round(p + tc * se_p, 3)],
        "s_ci95": [round(s - tc * se_s, 5), round(s + tc * se_s, 5)],
        "se_p": round(se_p, 3),
        "se_s": round(se_s, 5),
        "r2": round(1.0 - ssr / sst, 5) if sst > 0 else 1.0,
        "residuals_us": [round(r, 3) for r in resid],
        "n_points": n,
        "t_at_G256_pred_us": round(p + s * 256, 3),
        "delta_256_32_pred_us": round(s * (256 - 32), 3),
    }


def judge(fit: Dict[str, Any], t32: float) -> Dict[str, Any]:
    """Apply the fixed E0 criteria.  ``t32`` is only echoed for the slope-0 arm."""
    s, p = fit["s_us_per_group"], fit["p_us"]
    if s < S_SLOPE_ZERO:
        band = "SLOPE-0"
        why = (f"s={s:.4f} us/group < {S_SLOPE_ZERO}: time is flat in G; "
               f"direction 2's mechanism is wrong -> fall back to 1c (G=128, 0.45 ms/step)")
    elif S_LO <= s <= S_HI and P_LO <= p <= P_HI:
        band = "HOLDS"
        why = (f"s={s:.4f} in [{S_LO},{S_HI}] and p={p:.2f} in [{P_LO},{P_HI}]: "
               "scalar time ~ G is confirmed; direction 2 (G -> E_hit) keeps 1.30 ms/step")
    elif S_LO <= s <= S_HI:
        band = "PARTIAL"
        why = (f"s={s:.4f} is in band but p={p:.2f} is outside [{P_LO},{P_HI}]: "
               "slope confirmed, fixed part differs from the 3 us prologue model")
    else:
        band = "PARTIAL"
        why = (f"s={s:.4f} outside [{S_LO},{S_HI}]: use the measured delta "
               f"{fit['delta_256_32_pred_us']:.2f} us/call at G 256->32 as the bankable number")
    return {
        "band": band,
        "why": why,
        "t32_us": round(t32, 3),
        "predicted_t32_from_fit_us": round(p + s * 32, 3),
        "gate_up_only_ms_per_step_if_G256": round(40 * 256 * s / 1000.0, 3),
        "both_proj_ms_per_step_if_G256": round(40 * 256 * (s + 0.078) / 1000.0, 3),
        "note_ms": ("both_proj assumes down's s=0.078 us from the existing trace "
                    "calibration (this probe measures gate_up only)"),
    }


# ------------------------------------------------------------------ G2: consume the measured s
# From docs/topics/moe.md §3–§5 (original docs/design/moe_round2_20261211.md §3/§7, 已归档; fixed before the run; do not tune here):
#   net/layer = 2*(256-C)*s - 8*(1-hit)*5.13 us - 2 us      (s from *this* run's fit)
G2_EXPERTS = 256
G2_TOP_K = 8
G2_LAYERS = 40
G2_MISS_US = 5.13          # 6 MiB / 1.227 TB/s: read 3 + write 3, per miss
G2_PROLOGUE_US = 2.0       # the two GMM prologues the cache does not remove
G2_HIT_C32 = 0.7459        # measured LRU hit at C=32, prompt a (96 tokens x 40 layers); was 0.737
                           # before the 2026-12-11 LRU-order fix (docs/topics/moe.md §4, P5 keeps it)
G2_GATE_LAND, G2_GATE_CLOSE = 0.45, 0.05


def g2_block(
    fit: Dict[str, Any],
    capacity: int = 32,
    hit: float = G2_HIT_C32,
    layers: int = G2_LAYERS,
    miss_us: float = G2_MISS_US,
    prologue_us: float = G2_PROLOGUE_US,
) -> Dict[str, Any]:
    """Turn one measured ``t(G) = p + s*G`` fit into G2's per-layer and per-step numbers.

    This is the half of the G2 experiment that needs no cache and no second arm: the *bound* is
    linear in ``s``, so a real sweep of group counts decides whether it is 0.89 or 1.26 ms/step
    (C=32) **before** any slot table exists.  ``s`` here is measured on the gate_up projection
    only; ``scan_256_both_us`` charges the down projection the same slope, which is the
    conservative reading (the trace's own calibration puts down at 0.078 us/group, lower).

    Everything is a *model* number: ``model_only`` is in the payload so a reader cannot mistake it
    for a measurement of G2.
    """
    s = float(fit["s_us_per_group"])
    lo, hi = (max(0.0, float(v)) for v in fit.get("s_ci95", (s, s)))

    def net_us(per_group: float) -> float:
        raw = (
            2.0 * (G2_EXPERTS - capacity) * per_group
            - G2_TOP_K * (1.0 - float(hit)) * miss_us
            - prologue_us
        )
        return max(0.0, raw)

    bound_us = net_us(s)
    bound_ms = layers * bound_us / 1000.0
    if bound_ms >= G2_GATE_LAND:
        band = f"bound >= {G2_GATE_LAND} ms/step -> the pre-registered GO arm is worth running"
    elif bound_ms >= G2_GATE_CLOSE:
        band = (f"bound in [{G2_GATE_CLOSE},{G2_GATE_LAND}] ms/step -> land only if the graph A/B "
                "also proves bitwise")
    else:
        band = f"bound < {G2_GATE_CLOSE} ms/step -> close the route at this s"
    return {
        "model_only": True,
        "capacity": capacity,
        "hit": hit,
        "layers": layers,
        "s_us_per_group": round(s, 5),
        "s_ci95": [round(lo, 5), round(hi, 5)],
        "scan_256_gate_up_us": round(G2_EXPERTS * s, 3),
        "scan_256_both_us": round(2.0 * G2_EXPERTS * s, 3),
        "scan_256_both_ms_per_step": round(layers * 2.0 * G2_EXPERTS * s / 1000.0, 3),
        "cached_scan_both_us": round(2.0 * (G2_EXPERTS - capacity) * s, 3),
        "miss_traffic_us": round(G2_TOP_K * (1.0 - hit) * miss_us, 3),
        "bound_us_per_layer": round(bound_us, 3),
        "bound_ms_per_step": round(bound_ms, 3),
        "bound_ms_per_step_ci": [
            round(layers * net_us(lo) / 1000.0, 3),
            round(layers * net_us(hi) / 1000.0, 3),
        ],
        "prereg_band_if_bound_holds": band,
        "note": ("s is the measured gate_up slope; both projections are charged the same s "
                 "(conservative). The bound is a model until the V/C graph A/B runs."),
    }


# ------------------------------------------------------------------ measurement
def measure_config(
    torch,
    torch_npu,
    rows: int,
    weight,
    counts: Sequence[int],
    iters: int = 200,
    batch: int = 50,
    rounds: int = 5,
    chunk: int = 50,
    dist_batch: int = 0,
) -> Dict[str, Any]:
    """One cell: event distribution + device-busy loop time + host rate + a truth check.

    ``dist_batch == 0`` puts one event pair around each call.  That is the literal
    reading of "200 device-event samples", but on this stack ``Event.record()`` costs
    ~10-20 us of *host* time, so the host becomes the bottleneck and the measured
    interval includes the gap between ``start.record()`` and the kernel arriving at the
    device (measured: p50 ~30 us even where the kernel is 9.6 us).  ``dist_batch = B``
    wraps B calls in one pair and divides by B: same device events, host overhead
    amortised by B, so the sample is a real per-call device time (mean over B calls).
    ``host_enqueue_us`` is enqueue-only wall time; if it exceeds ``loop_us`` the batch
    arm is still host-limited and the cell says so.
    """
    dev = weight.device
    n_groups = int(weight.shape[0])
    gl = torch.zeros((n_groups,), dtype=torch.int64, device=dev)
    gl[: len(counts)] = torch.tensor(list(counts), dtype=torch.int64, device=dev)
    x = torch.empty((rows, HIDDEN), dtype=getattr(torch, DTYPE), device=dev).normal_()

    fn: Callable[[], Any] = lambda: gmm(torch_npu, x, weight, gl, 1)

    def sync() -> None:
        torch.npu.synchronize()  # torch_npu has no synchronize(); Event too is on torch.npu

    for _ in range(20):  # warmup: first call includes the op's lazy init
        fn()
    sync()

    samples: List[float] = []
    done = 0
    span = max(1, int(dist_batch))
    while done < iters:
        n = min(chunk, iters - done)
        pairs = [(torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
                 for _ in range(n)]
        for start, end in pairs:
            start.record()
            for _ in range(span):
                fn()
            end.record()
        sync()
        samples.extend(float(s.elapsed_time(e) * 1000.0 / span) for s, e in pairs)
        done += n

    # Host-side enqueue rate: how much of the per-call interval is Python/launch cost.
    host_iters = 200
    t0 = time.perf_counter()
    for _ in range(host_iters):
        fn()
    host_enqueue_us = (time.perf_counter() - t0) * 1e6 / host_iters
    sync()

    loop_us = float("inf")
    for _ in range(rounds):
        start, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
        start.record()
        for _ in range(batch):
            fn()
        end.record()
        sync()
        loop_us = min(loop_us, float(start.elapsed_time(end) * 1000.0 / batch))

    # Truth check: group g's output rows must be x[rows_of_g] @ weight[g], in order.
    out = fn()
    offset, ref = 0, []
    for e, c in enumerate(counts):
        if c:
            ref.append(torch.matmul(x[offset:offset + c], weight[e]))
            offset += c
    ref_t = torch.cat(ref, dim=0) if ref else out.new_zeros(out.shape)
    max_abs = float((out.float() - ref_t.float()).abs().max().item())
    bitwise = bool(out.shape == ref_t.shape and torch.equal(out, ref_t))

    stats = summarise(samples)
    stats["loop_us"] = round(loop_us, 3)
    stats["dist_batch"] = span
    stats["host_enqueue_us"] = round(host_enqueue_us, 3)
    stats["dist_host_limited"] = bool(host_enqueue_us > loop_us)
    stats["p50_minus_loop_us"] = round(stats["p50_us"] - loop_us, 3)
    stats["bitwise_vs_mm"] = bitwise
    stats["max_abs_diff_vs_mm"] = max_abs
    stats["rows_effective"] = int(gl.sum().item())
    return stats


def build_weight(torch, dev: str, groups: int):
    return torch.empty((groups, HIDDEN, GU_N), dtype=getattr(torch, DTYPE),
                       device=dev).normal_(0.0, 0.02)


def host_state(torch_npu_lane: Optional[str]) -> Dict[str, Any]:
    """Lane cards, foreign NPU processes, loadavg -- so a contaminated run is visible."""
    try:
        smi = subprocess.run(["npu-smi", "info"], capture_output=True, text=True,
                             check=False, timeout=20).stdout
    except Exception as exc:  # keep the run alive; the field saying why is the value
        smi = f"npu-smi failed: {type(exc).__name__}: {exc}"
    load = os.getloadavg() if hasattr(os, "getloadavg") else (math.nan,) * 3
    lane = [int(v) for v in (torch_npu_lane or "").split(",") if v.strip().isdigit()]
    foreign: List[str] = []
    in_proc = False
    for line in smi.splitlines():
        if "Process id" in line:
            in_proc = True
            continue
        if not in_proc:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 2 and cells[0].isdigit() and cells[1].isdigit():
            try:
                card, pid = int(cells[0]), int(cells[1])
            except ValueError:
                continue
            if pid == os.getpid():
                continue  # our own context, not a contaminant
            if not lane or card in lane:
                foreign.append(f"card{card}:pid{pid}:{cells[2] if len(cells) > 2 else '?'}")
    return {
        "lane_cards": lane or None,
        "nproc": os.cpu_count(),
        "loadavg": [round(v, 2) for v in load],
        "foreign_npu_processes_on_lane_cards": foreign,
        "host_contended": bool(foreign),
        "npu_smi": smi.strip().splitlines()[:24],
        "captured": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ------------------------------------------------------------------ orchestration
def run_sweep(torch, torch_npu, args) -> Dict[str, Any]:
    dev = "npu:0"
    groups_list = [int(v) for v in args.groups.split(",") if v.strip()]
    rows_list = [int(v) for v in args.rows.split(",") if v.strip()]
    gmax = max(groups_list)
    view_groups = [g for g in groups_list if g != gmax]
    cells: List[Dict[str, Any]] = []
    fits: Dict[str, Any] = {}

    def cell(arm: str, rows: int, groups: int, counts: Sequence[int], weight,
             alloc_groups: int, label: str = "") -> Dict[str, Any]:
        t0 = time.time()
        stats = measure_config(torch, torch_npu, rows, weight, counts,
                               iters=args.iters, batch=args.batch, rounds=args.rounds,
                               dist_batch=args.dist_batch)
        rec = {"arm": arm, "label": label, "rows": rows, "groups": groups,
               "alloc_groups": alloc_groups, "nonempty_groups": sum(1 for c in counts if c),
               "counts_head": list(counts[:8]), "wall_s": round(time.time() - t0, 2), **stats}
        cells.append(rec)
        print(f"  {arm:10s} rows={rows:<3d} G={groups:<3d} alloc={alloc_groups:<3d} "
              f"k={rec['nonempty_groups']:<3d} loop={stats['loop_us']:8.2f} "
              f"p50={stats['p50_us']:8.2f} p95={stats['p95_us']:8.2f} "
              f"bitwise={stats['bitwise_vs_mm']}", flush=True)
        return rec

    def one_nonempty(rows: int, groups: int) -> List[int]:
        return [rows] + [0] * (groups - 1)

    # ---- arm A: G sweep, fresh weight [G,2048,512], all rows in group 0
    print("-- arm A: fresh weight [G,2048,512], only group 0 non-empty", flush=True)
    for rows in rows_list:
        for groups in groups_list:
            w = build_weight(torch, dev, groups)
            cell("sweep", rows, groups, one_nonempty(rows, groups), w, groups)
    if hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()

    # ---- arm B: CONTROL-K, G=256 fixed weight, k=1 vs k=8 non-empty groups
    print(f"-- arm B: CONTROL-K, G={gmax} weight fixed, k non-empty groups", flush=True)
    w256 = build_weight(torch, dev, gmax)
    control_k: Dict[int, Dict[int, Dict[str, Any]]] = {}
    for rows in rows_list:
        for k in NONEMPTY_CONTROL:
            base, rem = divmod(rows, k)
            counts = [base + (1 if i < rem else 0) for i in range(k)] + [0] * (gmax - k)
            rec = cell("control_k", rows, gmax, counts, w256, gmax, label=f"k={k}")
            control_k.setdefault(rows, {})[k] = rec

    # ---- arm C: CONTROL-V, G as a view of the 512 MiB [256] buffer
    print(f"-- arm C: CONTROL-V, G = dim-0 view of the same [{gmax}] buffer", flush=True)
    for rows in rows_list:
        for groups in view_groups:
            view = w256[:groups]
            cell("control_view", rows, groups, one_nonempty(rows, groups), view, gmax)
    del w256
    if hasattr(torch.npu, "empty_cache"):
        torch.npu.empty_cache()

    # ---- fit per rows, on loop_us (primary) and p50 (secondary)
    for rows in rows_list:
        pts = [c for c in cells if c["arm"] == "sweep" and c["rows"] == rows]
        pts.sort(key=lambda c: c["groups"])
        gs = [float(c["groups"]) for c in pts]
        for key in ("loop_us", "p50_us"):
            fit = fit_linear(gs, [float(c[key]) for c in pts])
            fit["basis"] = key
            fit["rows"] = rows
            fits[f"rows{rows}_{key}"] = fit
            print(f"  fit rows={rows} {key:8s} p={fit['p_us']:6.2f} us "
                  f"[{fit['p_ci95'][0]:6.2f},{fit['p_ci95'][1]:6.2f}] "
                  f"s={fit['s_us_per_group']:.4f} us/g "
                  f"[{fit['s_ci95'][0]:.4f},{fit['s_ci95'][1]:.4f}] R2={fit['r2']:.4f}",
                  flush=True)

    gmin = min(groups_list)
    verdicts = {f"rows{r}": judge(fits[f"rows{r}_loop_us"],
                                  next(c["loop_us"] for c in cells
                                       if c["arm"] == "sweep" and c["rows"] == r
                                       and c["groups"] == gmin))
                for r in rows_list}

    control = {}
    for rows, by_k in control_k.items():
        t1 = by_k[1]["loop_us"]
        t8 = by_k[8]["loop_us"]
        p1 = by_k[1]["p50_us"]
        p8 = by_k[8]["p50_us"]
        delta = t8 - t1
        control[f"rows{rows}"] = {
            "k1_loop_us": t1, "k8_loop_us": t8,
            "delta_us": round(delta, 3),
            "delta_frac_of_k1": round(delta / t1, 4),
            "k1_p50_us": p1, "k8_p50_us": p8,
            "p50_delta_us": round(p8 - p1, 3),
            "flat_in_nonempty": bool(abs(delta) / t1 < 0.15),
            "reading": ("time flat in non-empty group count at fixed total G: the per-group "
                        "charge is paid for ALL G groups, empty included -- direction 2's premise"
                        if abs(delta) / t1 < 0.15 else
                        "time moves with non-empty group count: bytes are NOT hidden; "
                        "the empty-group charge is not the whole story"),
        }

    views = {}
    for rows in rows_list:
        fresh = {c["groups"]: c for c in cells if c["arm"] == "sweep" and c["rows"] == rows}
        for groups in view_groups:
            v = next(c for c in cells if c["arm"] == "control_view"
                     and c["rows"] == rows and c["groups"] == groups)
            f = fresh[groups]
            views[f"rows{rows}_G{groups}"] = {
                "fresh_loop_us": f["loop_us"], "view_loop_us": v["loop_us"],
                "delta_us": round(v["loop_us"] - f["loop_us"], 3),
                "delta_frac": round((v["loop_us"] - f["loop_us"]) / f["loop_us"], 4),
                "same_alloc_256_and_same_groups": bool(
                    abs(v["loop_us"] - f["loop_us"]) / f["loop_us"] < 0.10),
            }

    # ---- G2: what this run's measured s implies (the half that needs no cache)
    g2 = {}
    for rows in rows_list:
        fit = fits.get(f"rows{rows}_loop_us")
        if fit:
            g2[f"rows{rows}_C{args.g2_c}"] = g2_block(
                fit, capacity=args.g2_c, hit=args.g2_hit, layers=args.g2_layers)

    return {"cells": cells, "fits": fits, "verdicts": verdicts,
            "control_k": control, "control_view": views, "g2": g2}


def recompute_g2(path: str, args) -> Dict[str, Any]:
    """Re-emit the G2 block from a saved run's JSON.  No NPU: this is how s is *consumed* later."""
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    out: Dict[str, Any] = {}
    for key, fit in (payload.get("fits") or {}).items():
        if not isinstance(fit, dict) or fit.get("basis") != "loop_us":
            continue
        out[key] = g2_block(fit, capacity=args.g2_c, hit=args.g2_hit, layers=args.g2_layers)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default="", help="write every measurement here")
    ap.add_argument("--iters", type=int, default=200, help="per-call event samples per cell")
    ap.add_argument("--batch", type=int, default=50, help="calls per loop_us round")
    ap.add_argument("--rounds", type=int, default=5, help="loop_us rounds, best is kept")
    ap.add_argument("--dist-batch", type=int, default=0,
                    help="calls per event pair for the p50/p95 arm (0 = one pair per call; "
                         "16 amortises the ~20 us host cost of Event.record)")
    ap.add_argument("--groups", default=",".join(str(g) for g in GROUPS),
                    help="comma separated group counts")
    ap.add_argument("--rows", default=",".join(str(r) for r in ROWS),
                    help="comma separated activation row counts")
    ap.add_argument("--g2-c", type=int, default=32,
                    help="G2 slot capacity to price (primary arm 32, fallback 17)")
    ap.add_argument("--g2-hit", type=float, default=G2_HIT_C32,
                    help="per-layer LRU hit rate to price; default is the measured C=32 value")
    ap.add_argument("--g2-layers", type=int, default=G2_LAYERS,
                    help="layers per step (Qwen4-35B-A3B: 40)")
    ap.add_argument("--recompute-g2", default="",
                    help="re-emit the G2 block from a saved --json run, no NPU")
    ap.add_argument("--selftest", action="store_true", help="fit + judge arithmetic, no NPU")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.recompute_g2:
        block = recompute_g2(args.recompute_g2, args)
        print(json.dumps(block, ensure_ascii=False, indent=2))
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump({"g2": block, "argv": sys.argv}, fh, ensure_ascii=False, indent=2)
            print(f"wrote {args.json}")
        return 0

    import torch  # noqa: PLC0415
    import torch_npu  # noqa: F401,PLC0415

    if not torch.npu.is_available():
        print("no NPU visible; source run_env_cannimage.sh first", file=sys.stderr)
        return 2
    torch.npu.set_device("npu:0")
    print(f"torch {torch.__version__} torch_npu {torch_npu.__version__} device npu:0")

    before = host_state(os.environ.get("TILEINFER_LANE_CARDS"))
    payload: Dict[str, Any] = {
        "meta": {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "host": platform.node(),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "dtype": DTYPE,
            "geometry": {"weight": "[G,2048,512]", "x": "[rows,2048]",
                         "groups": [int(v) for v in args.groups.split(",") if v.strip()],
                         "rows": [int(v) for v in args.rows.split(",") if v.strip()],
                         "group_list_type": 1, "split_item": 2, "group_type": 0},
            "criteria": {"s_us_per_group": [S_LO, S_HI], "p_us": [P_LO, P_HI],
                         "slope_zero_below": S_SLOPE_ZERO},
            "argv": sys.argv,
            "host_before": before,
        },
    }
    print("-- host before:", json.dumps({k: before[k] for k in
          ("lane_cards", "loadavg", "nproc", "foreign_npu_processes_on_lane_cards",
           "host_contended")}, ensure_ascii=False), flush=True)

    payload.update(run_sweep(torch, torch_npu, args))
    after = host_state(os.environ.get("TILEINFER_LANE_CARDS"))
    payload["meta"]["host_after"] = after

    print("\n== verdict ==")
    print(json.dumps(payload["verdicts"], ensure_ascii=False, indent=2))
    print("\n== CONTROL-K (total G fixed, non-empty groups vary) ==")
    print(json.dumps(payload["control_k"], ensure_ascii=False, indent=2))
    print("\n== CONTROL-V (same G, 512 MiB allocation vs fresh) ==")
    print(json.dumps(payload["control_view"], ensure_ascii=False, indent=2))
    print(f"\n== G2 (what the measured s implies; C={args.g2_c}, hit={args.g2_hit}) ==")
    print(json.dumps(payload["g2"], ensure_ascii=False, indent=2))
    print(f"\nHOST_CONTENDED={'yes' if before['host_contended'] else 'no'} "
          f"loadavg={before['loadavg']} nproc={before['nproc']}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"wrote {args.json}")
    return 0


def selftest() -> int:
    """Check the fit and the fixed bands on synthetic data; no device needed."""
    failures = 0

    def check(name: str, got, want) -> None:
        nonlocal failures
        ok = got == want
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} {name}: got={got} want={want}")

    gs = [32.0, 64.0, 128.0, 256.0]
    # exactly the doc's model: p=3.0, s=0.095
    fit = fit_linear(gs, [3.0 + 0.095 * g for g in gs])
    check("exact_fit_p", round(fit["p_us"], 3), 3.0)
    check("exact_fit_s", round(fit["s_us_per_group"], 5), 0.095)
    check("band_holds", judge(fit, 6.04)["band"], "HOLDS")
    # flat in G -> slope-0
    flat = fit_linear(gs, [20.0, 20.1, 19.9, 20.05])
    check("band_slope0", judge(flat, 20.0)["band"], "SLOPE-0")
    # good slope, bad intercept
    off = fit_linear(gs, [12.0 + 0.095 * g for g in gs])
    check("band_partial_p", judge(off, 15.04)["band"], "PARTIAL")
    # steep but wrong band
    steep = fit_linear(gs, [3.0 + 0.2 * g for g in gs])
    check("band_partial_s", judge(steep, 9.4)["band"], "PARTIAL")

    # ---- G2 arithmetic: reproduce the pre-registered claim block (moe2.g2_bound) exactly.
    # s=0.090 us/group, C=32, hit=0.7459 -> 27.9 us/layer -> 1.12 ms/step; s=78/99 -> 0.90/1.28.
    # (pre-2026-12-11 values, kept as the P5 record: hit=0.737 -> 27.5 us -> 1.10; 0.89/1.26.)
    db = g2_block({"s_us_per_group": 0.090, "s_ci95": [0.085, 0.095]})
    check("g2_bound_us_per_layer", round(db["bound_us_per_layer"], 1), 27.9)
    check("g2_bound_ms_per_step", round(db["bound_ms_per_step"], 2), 1.12)
    check("g2_scan_both_us", db["scan_256_both_us"], 46.08)
    for ns, want in ((0.078, 0.90), (0.099, 1.28)):
        got = g2_block({"s_us_per_group": ns})["bound_ms_per_step"]
        check(f"g2_bound_ms_s{int(ns * 1000)}", round(got, 2), want)
    # the fallback capacity: C=17 at hit=0.5862 (the doc's worst-case 6 MiB reading) -> 0.73/1.13
    # (was hit=0.567 -> 0.70/1.10 before the LRU-order fix.)
    check("g2_bound_ms_C17_s78", round(g2_block(
        {"s_us_per_group": 0.078}, capacity=17, hit=0.5862)["bound_ms_per_step"], 2), 0.73)
    check("g2_bound_ms_C17_s99", round(g2_block(
        {"s_us_per_group": 0.099}, capacity=17, hit=0.5862)["bound_ms_per_step"], 2), 1.13)
    # a slope-0 run must close the route, not report a negative bound
    flat_block = g2_block({"s_us_per_group": 0.0, "s_ci95": [-0.001, 0.001]})
    check("g2_slope0_floor", flat_block["bound_ms_per_step"], 0.0)
    check("g2_slope0_band",
          flat_block["prereg_band_if_bound_holds"].startswith("bound < 0.05"), True)
    print(f"selftest {'FAILED' if failures else 'passed'} ({failures} failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
