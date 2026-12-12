#!/usr/bin/env python3
"""R80 — shape sensitivity of one rank's decode step (read-only, CPU only).

Question it answers: *is an operator slow because it is shared between two callers with
different shapes (so it needs a shape transform), or because the slow shape simply does more
work?*  Every call of a family is grouped by the shape the trace exported, then per group:

    calls/step, per-call p50/p90, share of the family's exposure, the share of the family's
    per-call variance explained by the shape grouping (between-group / total, plain ANOVA),
    and a *penalty budget*: sum of max(0, d_call - d_of_the_fastest_shape) together with the
    part of that penalty that lands inside the call's exposed interval.

``penalty_exposed`` is the theoretical ceiling for "write a dedicated kernel for the slow
shape".  It is an upper bound twice over: exposed is the substitution bound from R76, and the
penalty also contains the legitimate extra work of the bigger shape (that is why the report
also prints GB/s and %P_peak per group: a slow shape that also runs at a higher GB/s is doing
more work, not paying a transform).

Usage:
    python3 tools/shape_sensitivity.py --trace <dir> --rank 0 --json out.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import exposure as ex  # noqa: E402

DEDICATED_KERNEL_BUDGET_US = 150.0     # 判定规则（写死）：每条慢形状 ≥150 µs/步 才值得单写
KEY_STRIDE = 200003                    # > max(shape_id) so (family, shape) stays unique
_BYTES_UNCERTAIN = {"aclnnGroupedMatmulV5"}   # E_hit per step is not in the export (R79 §4.2)
_STUB = re.compile(r"^\d+;1;1;\d+$")   # aclrtlaunch(blockDim, 1, 1, stream) argument triple


def _desc(shapes, sid) -> str:
    """Short printable descriptor of one exported shape pair."""
    if sid is None or sid < 0 or not shapes:
        return "N/A"
    in_s, out_s, _dt = shapes[sid]
    a = (in_s or "").replace('"', "").strip()
    b = (out_s or "").replace('"', "").strip()
    txt = f"{a} -> {b}"
    return txt if len(txt) <= 58 else txt[:55] + "..."


def _is_stub(shapes, sid) -> bool:
    """True when the exported "input shape" is really the aclrtlaunch argument triple."""
    if sid is None or sid < 0 or not shapes:
        return False
    return bool(_STUB.match((shapes[sid][0] or "").replace('"', "").strip()))


def _dims(shapes, sid):
    """The input dims that identify the work of a call (all ints, in order)."""
    if sid is None or sid < 0 or not shapes:
        return []
    in_s = shapes[sid][0]
    return [int(x) for x in in_s.replace('"', "").replace(";", ",").split(",") if x.strip().isdigit()]


def analyse(t: ex.Tasks, windows, top_n: int = 10, min_calls: int = 20) -> dict:
    n = len(t)
    end = t.start + t.dur
    fam_names = [ex.family(nm) for nm in t.names]
    fmap = {f: i for i, f in enumerate(sorted(set(fam_names)))}
    fam_list = [None] * len(fmap)
    for f, i in fmap.items():
        fam_list[i] = f
    fam_id = np.asarray([fmap[f] for f in fam_names], dtype=np.int64)[t.name_id]

    sid = t.shape_id if t.shape_id is not None else np.full(n, -1, dtype=np.int32)
    sid = np.asarray(sid, dtype=np.int64)
    key = fam_id * KEY_STRIDE + (sid + 1)
    ukey, k_idx = np.unique(key, return_inverse=True)

    lo0 = windows[0][0]
    hi1 = windows[-1][1]
    dec = (t.start >= lo0) & (t.start < hi1)
    pre = t.start < lo0

    # per-call exposed, window-clipped, exactly the R76 definition
    exp_task = np.zeros(n)
    for lo, hi in windows:
        sel = np.flatnonzero((end > lo) & (t.start < hi))
        if sel.size == 0:
            continue
        s = np.maximum(t.start[sel], lo)
        e = np.minimum(end[sel], hi)
        keep = (e - s) > ex.EPS
        sel, s, e = sel[keep], s[keep], e[keep]
        if sel.size == 0:
            continue
        covered, _busy, _xs, _pa, _pd = ex.coverage(s, e)
        np.add.at(exp_task, sel, np.maximum(0.0, (e - s) - covered))

    n_steps = max(1, len(windows))
    stub_calls = defaultdict(int)
    order = np.argsort(k_idx, kind="stable")
    bounds = np.flatnonzero(np.diff(k_idx[order])) + 1
    groups = []
    for g, rows in enumerate(np.split(order, bounds)):
        _g, rows = g, rows
        if rows.size == 0:
            continue
        u = int(ukey[g])
        fi, si = divmod(u, KEY_STRIDE)
        si -= 1
        m_dec = dec[rows]
        if int(m_dec.sum()) < min_calls:
            continue
        if _is_stub(t.shapes, si):
            stub_calls[fam_list[fi]] += int(m_dec.sum())
            continue
        d_dec = t.dur[rows][m_dec]
        d_pre = t.dur[rows][pre[rows]]
        groups.append({
            "family": fam_list[fi],
            "shape_id": si,
            "desc": _desc(t.shapes, si),
            "dims": _dims(t.shapes, si),
            "calls": int(d_dec.size),
            "calls_per_step": d_dec.size / n_steps,
            "p50_us": float(np.percentile(d_dec, 50)),
            "p90_us": float(np.percentile(d_dec, 90)),
            "mean_us": float(d_dec.mean()),
            "sum_us": float(d_dec.sum()),
            "sumsq_us": float((d_dec ** 2).sum()),
            "exposed_us": float(exp_task[rows][m_dec].sum()),
            "prefill_calls": int(d_pre.size),
            "prefill_p50_us": float(np.percentile(d_pre, 50)) if d_pre.size else None,
            "_rows": rows,
        })

    by_fam = {}
    for g in groups:
        by_fam.setdefault(g["family"], []).append(g)

    # roofline per group first: is the slow shape also doing more work?
    for g in groups:
        in_s, out_s, dt = (t.shapes[g["shape_id"]]
                           if (t.shapes and g["shape_id"] >= 0) else ("", "", ""))
        fl, by = ex._op_cost(g["family"], in_s, out_s, dt)
        ms = g["mean_us"] / 1e3
        g["flops_per_call"] = fl
        g["bytes_per_call"] = by
        g["gbs"] = (by / (ms * 1e-3) / 1e9) if (by is not None and ms > 0) else None
        g["p_peak_pct"] = ((fl / (ms * 1e-3) / 1e12) / ex.P_PEAK_TFLOPS * 100.0
                           if (fl is not None and ms > 0) else None)

    for fam, gs in by_fam.items():
        n_tot = sum(g["calls"] for g in gs)
        s_tot = sum(g["sum_us"] for g in gs)
        ss_raw = sum(g["sumsq_us"] for g in gs)
        m_tot = s_tot / n_tot
        ss_total = max(0.0, ss_raw - n_tot * m_tot ** 2)
        ss_between = max(0.0, sum(g["calls"] * (g["mean_us"] - m_tot) ** 2 for g in gs))
        exp_tot = sum(g["exposed_us"] for g in gs)
        base = min(gs, key=lambda g: g["p50_us"])
        b = base["p50_us"]
        # efficiency metric: bandwidth if every group has bytes, else compute, else time
        # target efficiency: best GB/s actually achieved by a substantial shape of this
        # family, capped at the HBM roof (a group that "exceeds" it only read from cache,
        # so using it as the target would penalise every honest shape).
        big = [g for g in gs if g["p50_us"] >= 5.0
               and (g["bytes_per_call"] or 0) >= 0.5 * 2 ** 20]
        have_bw = big and all(g["gbs"] is not None for g in big)
        have_pk = big and all(g["p_peak_pct"] is not None for g in big)
        if have_bw and len(gs) > 1:
            eff_best = min(max(g["gbs"] for g in big), ex.HBM_GBPS)
            metric = "GB/s" if eff_best >= 100.0 else "time"
        elif have_pk and len(gs) > 1:
            eff_best = max(g["p_peak_pct"] for g in big)
            metric = "TFLOPS" if eff_best >= 1.0 else "time"
        else:
            metric, eff_best = "time", None
        for g in gs:
            rows = g.pop("_rows")
            d = t.dur[rows][dec[rows]]
            x = exp_task[rows][dec[rows]]
            over = np.zeros_like(d) if g is base else np.maximum(0.0, d - b)
            frac = np.where(d > 0, x / d, 0.0)
            g["penalty_us"] = float(over.sum())
            g["penalty_exposed_us"] = float((over * frac).sum())
            # efficiency-normalised penalty: if this shape ran at the family's best
            # achievable GB/s (or %P_peak), how much would be saved?
            if metric == "GB/s" and g["bytes_per_call"]:
                ideal = g["bytes_per_call"] / (eff_best * 1e9) * 1e6
                ov_eff = np.maximum(0.0, d - ideal)
            elif metric == "TFLOPS" and g["flops_per_call"] and eff_best:
                ideal = g["flops_per_call"] / (eff_best / 100.0 * ex.P_PEAK_TFLOPS * 1e12) * 1e6
                ov_eff = np.maximum(0.0, d - ideal)
            else:
                ov_eff = over.copy()
            # sub-5us calls are launch-overhead bound: no bandwidth/compute lever to buy back
            ov_eff = np.where(d < 5.0, 0.0, ov_eff)
            g["penalty_eff_us"] = float(ov_eff.sum())
            g["penalty_eff_exposed_us"] = float((ov_eff * frac).sum())
            g["penalty_eff_per_step"] = g["penalty_eff_us"] / n_steps
            g["penalty_exposed_per_step"] = g["penalty_exposed_us"] / n_steps
            g["eff_metric"] = metric
            g["eff_best"] = eff_best
            by = g["bytes_per_call"]
            g["kind"] = ("bw" if (by and by >= 2 ** 20 and (g["gbs"] or 0) > 0)
                         else "compute" if (g["p_peak_pct"] or 0) >= 5.0 else "latency")
            # a byte-model we cannot trust (E_hit for MoE) or a latency-bound shape has no
            # "run it at the family's best GB/s" lever, so it cannot be called verified
            g["verified"] = bool(g["kind"] != "latency"
                                 and g["family"] not in _BYTES_UNCERTAIN)
            g["var_share_of_family"] = (g["calls"] * (g["mean_us"] - m_tot) ** 2 / ss_total
                                        if ss_total > 0 else 0.0)
            g["exposed_share_of_family"] = g["exposed_us"] / exp_tot if exp_tot > 0 else 0.0
            g["fast_shape"] = base["desc"]
            g["slowdown_vs_fast"] = (g["p50_us"] / b) if b > 0 else None
            g["family_var_explained"] = ss_between / ss_total if ss_total > 0 else 0.0
            g["family_groups"] = len(gs)
            g["family_calls_per_step"] = n_tot / n_steps

    layer_split = []
    for fam, gs in by_fam.items():
        g30 = [g for g in gs if 25.0 <= g["calls_per_step"] <= 35.0]
        g10 = [g for g in gs if 8.0 <= g["calls_per_step"] <= 12.0]
        if len(g30) >= 1 and len(g10) >= 1 and fam not in _BYTES_UNCERTAIN:
            a = max(g30, key=lambda g: g["calls_per_step"])
            b = max(g10, key=lambda g: g["calls_per_step"])
            layer_split.append({
                "family": fam,
                "gdn_like": {"desc": a["desc"], "calls_per_step": a["calls_per_step"],
                             "p50_us": a["p50_us"], "gbs": a["gbs"],
                             "p_peak_pct": a["p_peak_pct"], "bytes_per_call": a["bytes_per_call"]},
                "qsa_like": {"desc": b["desc"], "calls_per_step": b["calls_per_step"],
                             "p50_us": b["p50_us"], "gbs": b["gbs"],
                             "p_peak_pct": b["p_peak_pct"], "bytes_per_call": b["bytes_per_call"]},
                "inferred_by": "calls/step matches the 30 GDN / 10 QSA layer counts "
                               "(the export has no layer_type field)",
            })
    layer_split.sort(key=lambda r: -max(r["gdn_like"]["p50_us"] * r["gdn_like"]["calls_per_step"],
                                        r["qsa_like"]["p50_us"] * r["qsa_like"]["calls_per_step"]))
    ranked = sorted(groups, key=lambda g: -g["penalty_eff_exposed_us"])
    wall_us = sum(hi - lo for lo, hi in windows)
    total_pen = sum(g["penalty_us"] for g in groups)
    total_pen_exp = sum(g["penalty_exposed_us"] for g in groups)
    total_eff = sum(g["penalty_eff_us"] for g in groups)
    total_eff_exp = sum(g["penalty_eff_exposed_us"] for g in groups)
    shared = [f for f, gs in by_fam.items()
              if sum(g["prefill_calls"] for g in gs) > 0 and len(gs) >= 1]
    fam_rows = []
    for fam, gs in by_fam.items():
        fam_rows.append({
            "family": fam,
            "groups": len(gs),
            "calls_per_step": sum(g["calls_per_step"] for g in gs),
            "var_explained": gs[0]["family_var_explained"],
            "penalty_us_per_step": sum(g["penalty_us"] for g in gs) / n_steps,
            "penalty_exposed_us_per_step": sum(g["penalty_exposed_us"]
                                               for g in gs) / n_steps,
            "penalty_eff_us_per_step": sum(g["penalty_eff_us"] for g in gs) / n_steps,
            "penalty_eff_exposed_us_per_step": sum(g["penalty_eff_exposed_us"]
                                                   for g in gs) / n_steps,
            "exposed_ms_per_step": sum(g["exposed_us"] for g in gs) / 1e3 / n_steps,
            "slowest_groups": sorted(gs, key=lambda g: -g["p50_us"])[:3],
        })
    fam_rows.sort(key=lambda r: -r["penalty_eff_exposed_us_per_step"])
    return {
        "steps": len(windows),
        "decode_calls": int(dec.sum()),
        "prefill_calls": int(pre.sum()),
        "families": len(by_fam),
        "families_multi_shape": sum(1 for gs in by_fam.values() if len(gs) > 1),
        "groups": groups,
        "ranked": ranked[:top_n],
        "family_rows": fam_rows,
        "shared_across_stages": sorted(shared, key=lambda f: -sum(
            g["exposed_us"] for g in by_fam[f]))[:15],
        "wall_us": wall_us,
        "sum_penalty_us": total_pen,
        "sum_penalty_exposed_us": total_pen_exp,
        "sum_penalty_eff_us": total_eff,
        "sum_penalty_eff_exposed_us": total_eff_exp,
        "penalty_eff_share_of_wall": total_eff_exp / wall_us if wall_us else None,
        "stub_calls": dict(sorted(stub_calls.items(), key=lambda kv: -kv[1])),
        "layer_split": layer_split[:8],
        "verified_penalty_exposed_us": sum(g["penalty_eff_exposed_us"] for g in groups
                                           if g["verified"]) / n_steps,
        "penalty_share_of_wall": total_pen_exp / wall_us if wall_us else None,
        "budget_us": DEDICATED_KERNEL_BUDGET_US,
        "worth_dedicated": [{"family": g["family"], "desc": g["desc"],
                             "calls_per_step": g["calls_per_step"],
                             "p50_us": g["p50_us"],
                             "penalty_exposed_us_per_step": g["penalty_exposed_per_step"],
                             "penalty_eff_exposed_us_per_step": g["penalty_eff_exposed_us"] / n_steps,
                             "eff_metric": g["eff_metric"], "gbs": g["gbs"],
                             "p_peak_pct": g["p_peak_pct"]}
                            for g in ranked
                            if g["penalty_eff_exposed_us"] / n_steps >= DEDICATED_KERNEL_BUDGET_US],
    }


def _fmt_rows(gs, key="penalty_exposed_per_step", n=10):
    hdr = (f"{'family':<31}{'calls/step':>11}{'p50 us':>8}{'fast us':>8}{'x':>6}"
           f"{'pen_raw':>9}{'pen_exp':>9}{'pen_eff':>9}{'eff_exp':>9}{'GB/s':>8}{'%Pk':>7}  shape")
    out = [hdr, "-" * (len(hdr) + 20)]
    for g in gs[:n]:
        fast = g["p50_us"] / (g["slowdown_vs_fast"] or 1.0)
        gbs = f"{g['gbs']:8.1f}" if g["gbs"] is not None else "       -"
        pk = f"{g['p_peak_pct']:7.2f}" if g["p_peak_pct"] is not None else "      -"
        out.append(f"{g['family'][:30]:<31}{g['calls_per_step']:>11.1f}{g['p50_us']:>8.1f}"
                   f"{fast:>8.1f}{(g['slowdown_vs_fast'] or 1):>6.2f}"
                   f"{g['penalty_us'] / max(1, g['calls'] / g['calls_per_step']):>9.1f}"
                   f"{g['penalty_exposed_per_step']:>9.1f}"
                   f"{g['penalty_eff_us'] / max(1, g['calls'] / g['calls_per_step']):>9.1f}"
                   f"{g['penalty_eff_exposed_us'] / max(1, g['calls'] / g['calls_per_step']):>9.1f}"
                   f"{gbs}{pk}  {g['desc'][:40]}")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="R80 shape-sensitivity analysis (one rank)")
    ap.add_argument("--trace", required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--json", default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--min-calls", type=int, default=20)
    ap.add_argument("--cut", choices=("auto", "period"), default="auto")
    args = ap.parse_args(argv)

    trace = Path(args.trace)
    t = ex.load_tasks(trace, args.rank)
    fill = ex.fill_streams(t, ex._find_db(trace, args.rank))
    windows, info, _ids = ex.cut_steps(t, method=args.cut)
    res = analyse(t, windows, top_n=args.top, min_calls=args.min_calls)
    payload = {"meta": {"trace": str(trace), "rank": args.rank, "source": t.source,
                        "step_cut": info, "stream_fill": fill,
                        "note": "one rank only; penalty_exposed is an upper bound"},
               **res}

    s = res
    print(f"rank {args.rank}: {s['steps']} decode steps, {s['decode_calls']} decode calls, "
          f"{s['families']} families ({s['families_multi_shape']} with >1 shape)")
    print(f"penalty budget (literal, baseline = fastest shape): "
          f"Σ {s['sum_penalty_us'] / 1e3 / s['steps']:.3f} ms/step, exposed part "
          f"{s['sum_penalty_exposed_us'] / 1e3 / s['steps']:.3f} ms/step "
          f"({(s['penalty_share_of_wall'] or 0) * 100:.1f}% of decode wall)")
    print(f"penalty at equal efficiency (same shape running at the family's best GB/s/%P): "
          f"Σ {s['sum_penalty_eff_us'] / 1e3 / s['steps']:.3f} ms/step, exposed part "
          f"{s['sum_penalty_eff_exposed_us'] / 1e3 / s['steps']:.3f} ms/step "
          f"({(s['penalty_eff_share_of_wall'] or 0) * 100:.1f}% of decode wall)")
    print("\n--- top by penalty_exposed (slow shape of each family) ---")
    print(_fmt_rows([g for g in res["ranked"]], n=args.top))
    print("\n--- per family: does the shape grouping explain the per-call variance? ---")
    hdr = (f"{'family':<31}{'groups':>7}{'calls/step':>11}{'var_expl':>10}"
           f"{'pen_exp/step':>13}{'eff_exp/step':>13}")
    print(hdr)
    print("-" * len(hdr))
    for r in res["family_rows"][:16]:
        print(f"{r['family'][:30]:<31}{r['groups']:>7}{r['calls_per_step']:>11.1f}"
              f"{r['var_explained'] * 100:>9.1f}%{r['penalty_exposed_us_per_step']:>13.1f}"
              f"{r['penalty_eff_exposed_us_per_step']:>13.1f}")
    print("\n--- shared across prefill/decode ---")
    for f in res["shared_across_stages"][:10]:
        gs = [g for g in res["groups"] if g["family"] == f]
        pc = sum(g["prefill_calls"] for g in gs)
        pp = [g["prefill_p50_us"] for g in gs if g["prefill_p50_us"]]
        dp50 = min(g["p50_us"] for g in gs)
        print(f"   {f[:30]:<31} prefill calls {pc:>6}  prefill p50 "
              f"{min(pp) if pp else 0:8.1f} us  decode p50(fast) {dp50:8.1f} us  "
              f"shapes {len(gs)}")
    print("\n--- GDN-like (30 layers) vs QSA-like (10 layers) groups, inferred by calls/step ---")
    for r in res["layer_split"][:6]:
        a, b = r["gdn_like"], r["qsa_like"]
        print(f"   {r['family'][:26]:<27} 30x: {a['calls_per_step']:5.1f} calls "
              f"p50 {a['p50_us']:6.1f} us {(a['gbs'] or 0):6.0f} GB/s | 10x: "
              f"{b['calls_per_step']:5.1f} calls p50 {b['p50_us']:6.1f} us "
              f"{(b['gbs'] or 0):6.0f} GB/s  {a['desc'][:26]} vs {b['desc'][:26]}")
    print(f"\nworth a dedicated kernel (eff-exposed penalty ≥ {s['budget_us']:.0f} us/step): "
          f"{len(s['worth_dedicated'])}")
    for g in s["worth_dedicated"]:
        print(f"   {g['family'][:32]:<33} {g['penalty_eff_exposed_us_per_step']:8.1f} us/step "
              f"[literal {g['penalty_exposed_us_per_step']:.1f}] "
              f"({g['calls_per_step']:.1f} calls/step, p50 {g['p50_us']:.1f} us) {g['desc'][:34]}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        slim = dict(payload)
        slim["groups"] = [{k: v for k, v in g.items() if not k.startswith("_")}
                          for g in res["groups"]]
        slim["family_rows"] = [{k: v for k, v in r.items() if k != "slowest_groups"}
                               | {"slowest": [{kk: vv for kk, vv in g.items()
                                               if kk != "_rows"}
                                              for g in r["slowest_groups"]]}
                               for r in res["family_rows"]]
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(slim, fh, indent=1, ensure_ascii=False)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
