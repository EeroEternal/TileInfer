#!/usr/bin/env python3
"""Judge the reader-side SHM no-spin A/B (``TILEINFER_QWEN4_SHM_NO_SPIN`` 0 vs 1).

The criteria are fixed before the numbers exist (``docs/notes/host-stall-investigation.md``
§5.5): E1 at c=1 and c=8 on ISL64/OSL64 must improve TPOT by >= 5% to be *confirmed*, 2-5% is
*partial*, below 2% is *dead* and E3 is not judged.  The arms are interleaved ON/OFF/ON/OFF, so
the judge averages the two ON and the two OFF segments and **voids the window** when the two ON
segments disagree by more than 5% (that much drift means the host moved under us, not the fix).

    python tools/shm_nospin_judge.py --raw .work/qwen4/design/raw/shm_nospin --stamp 20261210_1200

File name shape (per segment, one server start per segment)::

    e1_c{1,8}_arm{0,1,mid}_r{rep}_{stamp}.json      bench_sweep output
    cpu_e1_c{1,8}_arm{0,1,mid}_r{rep}_{stamp}.json  main-thread CPU sample

Exit code 0 when a verdict was produced (whatever it is), 1 when the inputs are incomplete.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

CONFIRM_PCT = 5.0
PARTIAL_PCT = 2.0
E3_REGRESS_PCT = 2.0
ON_SPREAD_MAX_PCT = 5.0

NAME = re.compile(r"^e1_c(?P<conc>\d+)_arm(?P<arm>mid|\d+)_r(?P<rep>\d+)_(?P<stamp>.+)\.json$")


def load_segments(raw: str, stamp: str, reps: set[int] | None = None) -> dict:
    """{(arm, conc): {rep: row}} from the bench files, plus the CPU sample and loadavg."""
    out: dict = {}
    for path in glob.glob(os.path.join(raw, f"e1_c*_arm*_r*_{stamp}.json")):
        name = os.path.basename(path)
        m = NAME.match(name)
        if not m or name.startswith("cpu_"):
            continue
        try:
            levels = json.load(open(path)).get("levels") or []
            row = levels[0]
        except Exception as exc:  # noqa: BLE001 - a broken file must not hide the others
            print(f"  ! unreadable {name}: {exc}")
            continue
        if not row.get("tpot_p50_ms") or not row.get("ok"):
            print(f"  ! {name}: ok={row.get('ok')} tpot={row.get('tpot_p50_ms')}")
            continue
        cpu_path = os.path.join(raw, f"cpu_e1_c{m['conc']}_arm{m['arm']}_r{m['rep']}_{stamp}.json")
        cpu = {}
        try:
            cpu = json.load(open(cpu_path))
        except Exception:  # noqa: BLE001 - CPU is evidence, not a gate
            pass
        if reps is not None and int(m["rep"]) not in reps:
            continue
        out.setdefault((m["arm"], int(m["conc"])), {})[int(m["rep"])] = {
            "tpot": row["tpot_p50_ms"],
            "tpot_p90": row.get("tpot_p90_ms"),
            "ttft": row.get("ttft_p50_ms"),
            "tok_s": row.get("out_tokens_per_s"),
            "ok": row.get("ok"),
            "requests": row.get("requests"),
            "cores": cpu.get("cores"),
            "loadavg": f"{cpu.get('loadavg_before')}->{cpu.get('loadavg_after')}",
        }
    return out


def mean(rows: dict, key: str):
    vals = [r[key] for r in rows.values() if r.get(key) is not None]
    return statistics.fmean(vals) if vals else None


def per_segment(rows: dict) -> str:
    parts = []
    for rep in sorted(rows):
        r = rows[rep]
        parts.append(
            f"r{rep}: tpot {r['tpot']:.2f} ttft {r['ttft']} tok/s {r['tok_s']} "
            f"({r['ok']}/{r['requests']}) cores {r['cores']} load {r['loadavg']}"
        )
    return " | ".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=".work/qwen4/design/raw/shm_nospin")
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--reps", default="", help="comma list of reps to judge (default: all)")
    args = ap.parse_args()

    reps = {int(r) for r in args.reps.split(",") if r.strip()} if args.reps else None
    seg = load_segments(args.raw, args.stamp, reps)
    levels = sorted({c for _, c in seg})
    missing = [f"arm{a} c{c}" for a in ("0", "1") for c in (1, 8) if (a, c) not in seg]
    if missing:
        print(f"MISSING: {', '.join(missing)} - no verdict")
        return 1

    verdict = {"stamp": args.stamp, "levels": {}, "mid": {}, "e3": {}, "verdict": None}
    print("E1 (ISL64/OSL64, 32 req)  TPOT p50 ms, mean over the two segments per arm")
    for c in levels:
        off, on = seg[("0", c)], seg[("1", c)]
        m_off, m_on = mean(off, "tpot"), mean(on, "tpot")
        impr = (m_off - m_on) / m_off * 100.0
        ons = [r["tpot"] for r in on.values()]
        spread = (max(ons) - min(ons)) / statistics.fmean(ons) * 100.0 if len(ons) > 1 else 0.0
        print(f"  c={c}: OFF {m_off:.2f} ({per_segment(off)})")
        print(f"        ON  {m_on:.2f} ({per_segment(on)})  improvement {impr:+.2f}%  "
              f"ON spread {spread:.2f}% (void if >{ON_SPREAD_MAX_PCT:.0f}%)")
        verdict["levels"][str(c)] = {
            "off_mean_tpot": round(m_off, 3),
            "on_mean_tpot": round(m_on, 3),
            "improvement_pct": round(impr, 2),
            "on_spread_pct": round(spread, 2),
            "off": off,
            "on": on,
        }

    spreads = [v["on_spread_pct"] for v in verdict["levels"].values()]
    improvements = [v["improvement_pct"] for v in verdict["levels"].values()]
    if any(s > ON_SPREAD_MAX_PCT for s in spreads):
        v = "WINDOW_INVALID"
        print(f"\nE1 verdict: WINDOW_INVALID - the two ON segments differ by {max(spreads):.2f}% "
              f"(> {ON_SPREAD_MAX_PCT:.0f}%); the host drifted, so nothing is attributed to the fix")
    elif all(i >= CONFIRM_PCT for i in improvements):
        v = "CONFIRMED"
        print(f"\nE1 verdict: CONFIRMED (>= {CONFIRM_PCT:.0f}% at every level)")
    elif all(i < PARTIAL_PCT for i in improvements):
        v = "DEAD"
        print(f"\nE1 verdict: DEAD (< {PARTIAL_PCT:.0f}% at every level): the mechanism is refuted "
              f"at this threshold; E2/E3 are not judged")
    else:
        v = "PARTIAL"
        print(f"\nE1 verdict: PARTIAL ({improvements}): between {PARTIAL_PCT:.0f}% and "
              f"{CONFIRM_PCT:.0f}% somewhere")
    verdict["verdict"] = v

    for c in levels:
        off, on, mid = seg.get(("0", c)), seg.get(("1", c)), seg.get(("mid", c))
        if not (off and on and mid):
            continue
        m_off, m_mid = mean(off, "tpot"), mean(mid, "tpot")
        verdict["mid"][str(c)] = {
            "mid_mean_tpot": round(m_mid, 3),
            "improvement_vs_off_pct": round((m_off - m_mid) / m_off * 100.0, 2),
            "mid": mid,
        }
        print(f"  mid (busy_loop_s=0.005) c={c}: {m_mid:.2f} ms "
              f"({verdict['mid'][str(c)]['improvement_vs_off_pct']:+.2f}% vs OFF)")

    # E3 only if it was measured; it is coverage, not the criterion.
    e3 = {}
    for path in glob.glob(os.path.join(args.raw, f"e3_c*_arm*_r*_{args.stamp}.json")):
        name = os.path.basename(path)
        m = re.match(r"^e3_c(\d+)_arm(mid|\d+)_r(\d+)_", name)
        if not m:
            continue
        try:
            row = json.load(open(path))["levels"][0]
        except Exception:  # noqa: BLE001
            continue
        e3.setdefault((m.group(2), int(m.group(1))), []).append(row["tpot_p50_ms"])
    for c in sorted({c for _, c in e3}):
        if ("0", c) in e3 and ("1", c) in e3:
            off, on = statistics.fmean(e3[("0", c)]), statistics.fmean(e3[("1", c)])
            delta = (off - on) / off * 100.0
            verdict["e3"][str(c)] = {"off": round(off, 2), "on": round(on, 2),
                                     "improvement_pct": round(delta, 2)}
            flag = "REGRESSION" if delta < -E3_REGRESS_PCT else "ok"
            print(f"E3 c={c}: OFF {off:.2f} -> ON {on:.2f} ({delta:+.2f}%) {flag}")

    out = args.out or os.path.join(args.raw, f"verdict_{args.stamp}.json")
    with open(out, "w") as fh:
        json.dump(verdict, fh, indent=1, ensure_ascii=False)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
