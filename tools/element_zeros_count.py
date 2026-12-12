#!/usr/bin/env python3
"""Count the dead zero-fill kernels - and their **device time** - in a profiled A/B window.

The element-waste arm removes two zero-fills per decode step: the GDN ``core_attn_out``
(``ZerosLike`` shape ``1,16,128``, 30 layers) and the QSA output (``1,8,256``, 10 layers).
The pre-registered falsifier is a kernel count: **42 -> 2** ``ZerosLike`` per step (the
remaining two are the unrelated ``1,1,512`` and scalar zeros).

Why the judgement is trace device time and not wall-clock TPOT: this host is shared, and a
neighbour starting or stopping a 60 GB model on another card moved the c=1 TPOT p50 by
0.043 ms in the A1 campaign - more than this arm's whole payload (0.077 ms).  The kernel
durations that msprof records are the **device-side footprint**; they are immune to host
jitter.  So both are reported, but the verdict reads the device numbers.

What this tool prints, per decode window:

* every ``ZerosLike`` shape with count/step and summed ``Task Duration(us)``/step;
* the **deleted-kernel device time**: the A-arm sum of the two payload shapes (the
  recoverable upper bound), and - in ``--compare`` - what actually disappeared;
* the **whole-window device time**: sum of ``Task Duration(us)`` over every kernel, and the
  A/B difference that says whether the launches that vanished also removed time.

The window rule is the one in ``.work/qwen4/profile_decode_only_1211/window_split2.py``:
rows are selected by ``Task Start Time(us)`` inside the steady generation span of each
measured burst, and steps = ``out_tokens - 1`` (the first token is prefill).

Usage
-----
    element_zeros_count.py --arm A --trace <capture-root> --client <client.json> \\
        --out-json .work/.../zeros_A.json
    element_zeros_count.py --arm B --trace <capture-root> --client <client.json> \\
        --out-json .work/.../zeros_B.json
    element_zeros_count.py --compare .work/.../zeros_A.json .work/.../zeros_B.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

#: The two shapes the arm deletes, and the one it must leave alone (plus the scalar zero).
GDN_SHAPE = "1,16,128"
QSA_SHAPE = "1,8,256"
PAYLOAD_SHAPES = (GDN_SHAPE, QSA_SHAPE)
#: A-arm expectation, from the archived trace (30 GDN layers + 10 QSA layers, +2 unrelated).
EXPECT = {
    "A": {GDN_SHAPE: 30.0, QSA_SHAPE: 10.0, "total": 42.0},
    # ``core_attn_out``/``output`` become ``torch.empty``/no-op: no ZerosLike at all, so the
    # two unrelated zeros are what is left.  (If the implementation instead kept one zero per
    # buffer, the total would be 4; the gate accepts what the trace shows and says which.)
    "B": {GDN_SHAPE: 0.0, QSA_SHAPE: 0.0, "total": 2.0},
}
TOL_SHAPE = 0.02
TOL_TOTAL = 0.05


# --------------------------------------------------------------------------- trace -> rows
def rank0_slices(trace: pathlib.Path) -> list[pathlib.Path]:
    """Every rank-0 ``op_summary`` slice, in order (msprof spills at 1,000,000 rows)."""
    cands = sorted(trace.glob("**/mindstudio_profiler_output/op_summary_*.csv"))
    paths = [c for c in cands if "rank0_" in str(c)]
    if not paths:
        raise SystemExit(f"no rank0 op_summary CSV under {trace} ({len(cands)} other slices)")
    paths.sort(key=lambda c: (0 if "slice_0" in c.name else 1, c.name))
    return paths


def load_rows(trace: pathlib.Path) -> tuple[list[dict], list[float | None]]:
    paths = rank0_slices(trace)
    fields = None
    rows: list[dict] = []
    for p in paths:
        with p.open(newline="") as fh:
            reader = csv.DictReader(fh)
            if fields is None:
                fields = reader.fieldnames
            elif reader.fieldnames != fields:
                raise SystemExit(f"slice header mismatch in {p}")
            rows.extend(reader)
    if not fields or "Task Start Time(us)" not in fields or "Task Duration(us)" not in fields:
        raise SystemExit(f"unexpected op_summary header: {fields}")
    starts: list[float | None] = []
    for r in rows:
        try:
            starts.append(float(r["Task Start Time(us)"]))
        except (TypeError, ValueError):
            starts.append(None)
    print(f"[csv] {len(paths)} rank0 slice(s), {len(rows)} rows", file=sys.stderr)
    return rows, starts


def decode_windows(client_path: pathlib.Path) -> list[dict]:
    cli = json.loads(client_path.read_text())
    out = []
    for w in cli["windows"]:
        us = w["epoch_us"]
        out.append({"index": int(w["index"]), "out_tokens": int(w["out_tokens"]),
                    "t0_us": float(us["first_max"]), "t1_us": float(us["end_min"])})
    if not out:
        raise SystemExit(f"client JSON {client_path} has no windows")
    return out


def _shape(raw: str) -> str:
    return raw.strip().strip('"').replace(";", ",").replace(" ", "")


def count_window(rows: list[dict], starts: list[float | None], t0: float, t1: float) -> dict:
    """Count and time every kernel whose *start* falls inside ``[t0, t1)``."""
    steps = None
    zeros: dict[str, dict[str, float]] = {}
    n_rows = 0
    dev_us = 0.0
    for r, s in zip(rows, starts):
        if s is None or not (t0 <= s < t1):
            continue
        dur = float(r["Task Duration(us)"])
        n_rows += 1
        dev_us += dur
        if "ZerosLike" in r.get("Op Name", ""):
            shape = _shape(r.get("Input Shapes", ""))
            slot = zeros.setdefault(shape, {"count": 0.0, "us": 0.0})
            slot["count"] += 1.0
            slot["us"] += dur
    return {"rows": n_rows, "device_us": dev_us, "zeros": zeros}


def report(arm: str, trace: pathlib.Path, client: pathlib.Path) -> dict:
    rows, starts = load_rows(trace)
    wins = decode_windows(client)
    out_windows = []
    for w in wins:
        steps = w["out_tokens"] - 1
        c = count_window(rows, starts, w["t0_us"], w["t1_us"])
        zeros = {}
        for shape, slot in c["zeros"].items():
            zeros[shape] = {"count": slot["count"], "per_step": slot["count"] / steps,
                            "us": slot["us"], "us_per_step": slot["us"] / steps}
        payload_us = sum(zeros.get(s, {}).get("us", 0.0) for s in PAYLOAD_SHAPES)
        total_count = sum(z["count"] for z in zeros.values())
        out_windows.append({
            "index": w["index"], "steps": steps,
            "span_us": w["t1_us"] - w["t0_us"],
            "rows": c["rows"],
            "zeros": zeros,
            "zeros_total": {"count": total_count, "per_step": total_count / steps},
            # the recoverable upper bound: device time of the kernels this arm deletes
            "deleted_us": payload_us, "deleted_us_per_step": payload_us / steps,
            "device_us_total": c["device_us"], "device_us_per_step": c["device_us"] / steps,
        })
    return {"arm": arm, "trace": str(trace), "client": str(client),
            "slices": [str(p) for p in rank0_slices(trace)], "windows": out_windows}


# --------------------------------------------------------------------------- gates
def gate(arm: str, windows: list[dict]) -> tuple[bool, str]:
    exp = EXPECT.get(arm)
    if exp is None:
        return True, f"arm {arm}: no expectation registered"
    ok = True
    lines = []
    for w in windows:
        z = w["zeros"]
        got = {s: z.get(s, {}).get("per_step", 0.0) for s in PAYLOAD_SHAPES}
        total = w["zeros_total"]["per_step"]
        w_ok = (all(abs(got[s] - exp[s]) <= TOL_SHAPE for s in PAYLOAD_SHAPES)
                and abs(total - exp["total"]) <= TOL_TOTAL)
        ok = ok and w_ok
        lines.append(
            f"w{w['index']}: {GDN_SHAPE}={got[GDN_SHAPE]:.2f} {QSA_SHAPE}={got[QSA_SHAPE]:.2f} "
            f"total={total:.2f} (expect {exp[GDN_SHAPE]:.0f}/{exp[QSA_SHAPE]:.0f}/{exp['total']:.0f})"
            f" -> {'PASS' if w_ok else 'FAIL'}")
    return ok, "\n".join(lines)


def print_report(rep: dict) -> None:
    arm = rep["arm"]
    print("=" * 100)
    print(f"arm {arm}   trace {rep['trace']}")
    for w in rep["windows"]:
        print(f"[w{w['index']}] {w['steps']} decode steps, {w['span_us'] / 1000:.1f} ms span, "
              f"{w['rows']} kernel rows, Σ device {w['device_us_per_step']:.1f} us/step")
        for shape, slot in sorted(w["zeros"].items(), key=lambda kv: -kv[1]["us"]):
            tag = "PAYLOAD" if shape in PAYLOAD_SHAPES else "        "
            print(f"  {tag} ZerosLike[{shape:10s}] {slot['count']:6.0f} rows "
                  f"= {slot['per_step']:6.2f}/step  dev {slot['us']:9.1f} us "
                  f"= {slot['us_per_step']:7.2f} us/step")
        print(f"  ZerosLike total = {w['zeros_total']['per_step']:.2f}/step; "
              f"deleted payload = {w['deleted_us_per_step']:.2f} us/step")
    ok, detail = gate(arm, rep["windows"])
    print(f"GATE {arm}: {'PASS' if ok else 'FAIL'}")
    for line in detail.splitlines():
        print("  " + line)


def compare(a: dict, b: dict) -> int:
    """A/B read-out: kernel counts (falsifier), device time (verdict), wall clock is elsewhere."""
    print("=" * 100)
    print("ZerosLike per decode step (kernel-count falsifier)")
    print(f"  {'shape':12s} {'A':>8s} {'B':>8s} {'A-B':>8s}")
    ok_count = True
    for shape in (GDN_SHAPE, QSA_SHAPE, "1,1,512", "1"):
        av = [w["zeros"].get(shape, {}).get("per_step", 0.0) for w in a["windows"]]
        bv = [w["zeros"].get(shape, {}).get("per_step", 0.0) for w in b["windows"]]
        am, bm = sum(av) / len(av), sum(bv) / len(bv)
        print(f"  {shape:12s} {am:8.2f} {bm:8.2f} {am - bm:8.2f}")
    ta = sum(w["zeros_total"]["per_step"] for w in a["windows"]) / len(a["windows"])
    tb = sum(w["zeros_total"]["per_step"] for w in b["windows"]) / len(b["windows"])
    print(f"  {'TOTAL':12s} {ta:8.2f} {tb:8.2f} {ta - tb:8.2f}")
    exp = EXPECT["A"]
    falsifier_ok = (abs(ta - exp["total"]) <= TOL_TOTAL and abs(tb - EXPECT["B"]["total"]) <= TOL_TOTAL)
    print(f"  falsifier (A={exp['total']:.0f}/step, B={EXPECT['B']['total']:.0f}/step): "
          f"{'PASS' if falsifier_ok else 'FAIL'}")

    print("-" * 100)
    deleted = sum(w["deleted_us_per_step"] for w in a["windows"]) / len(a["windows"])
    deleted_b = sum(w["deleted_us_per_step"] for w in b["windows"]) / len(b["windows"])
    dev_a = sum(w["device_us_per_step"] for w in a["windows"]) / len(a["windows"])
    dev_b = sum(w["device_us_per_step"] for w in b["windows"]) / len(b["windows"])
    print("trace device time (the judgement instrument)")
    print(f"  (1) deleted-kernel device time, A arm : {deleted:8.2f} us/step  "
          f"(B arm {deleted_b:.2f}; recoverable upper bound = A-B = {deleted - deleted_b:.2f})")
    print(f"  (2) Σ device time  A {dev_a:.1f}  B {dev_b:.1f}  Δ {dev_a - dev_b:.2f} us/step")
    print(f"  (3) wall-clock TPOT delta: not in the trace; reported separately (reference only)")

    # Which payload survived is what separates the two ways "not 42 -> 2" can happen: a GDN
    # count that never moved is the skip decision not reaching the graph (trace-time baking, or
    # an unbound patch); a GDN count that moved while QSA did not is the mirror image.  A verdict
    # that says "binding" without looking at which shape survived sends the reader to the wrong
    # place, so name the surviving payload.
    gdn_a = sum(w["zeros"].get(GDN_SHAPE, {}).get("per_step", 0.0) for w in a["windows"]) / len(a["windows"])
    gdn_b = sum(w["zeros"].get(GDN_SHAPE, {}).get("per_step", 0.0) for w in b["windows"]) / len(b["windows"])
    qsa_a = sum(w["zeros"].get(QSA_SHAPE, {}).get("per_step", 0.0) for w in a["windows"]) / len(a["windows"])
    qsa_b = sum(w["zeros"].get(QSA_SHAPE, {}).get("per_step", 0.0) for w in b["windows"]) / len(b["windows"])
    verdict = "STOP: kernel count is not 42 -> 2 (see which payload survived)"
    if not falsifier_ok:
        if qsa_a > 0.5 and qsa_b < 0.1 and gdn_b > gdn_a - 0.1:
            verdict = ("STOP: QSA half fired (10 -> 0) but the GDN payload is unchanged "
                       f"({gdn_a:.2f} -> {gdn_b:.2f}); the GDN skip decision never reached the "
                       "graph - check gdn_binding/probe, and whether the trace baked it")
        elif gdn_a > 0.5 and gdn_b < 0.1 and qsa_b > qsa_a - 0.1:
            verdict = "STOP: GDN half fired but the QSA payload is unchanged; check the QSA patch"
        elif gdn_b > gdn_a - 0.1 and qsa_b > qsa_a - 0.1:
            verdict = "STOP: neither payload moved; the arm never fired (binding or install)"
    if falsifier_ok:
        drop = dev_a - dev_b
        if drop >= 76.0:
            verdict = "MECHANISM HOLDS: 42->2 and device time dropped >= 76 us/step"
        elif drop < 40.0:
            verdict = "LAUNCH-ONLY: 42->2 but device time dropped < 40 us/step - stop"
        else:
            verdict = "AMBIGUOUS: 42->2 with a 40-76 us/step device-time drop - extend, do not accept"
    print("-" * 100)
    print("VERDICT:", verdict)
    return 0 if falsifier_ok else 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", choices=("A", "B"), help="which arm this trace is")
    ap.add_argument("--trace", help="capture root (contains rank0*/PROF_*)")
    ap.add_argument("--client", help="client JSON written by window_load2.py")
    ap.add_argument("--out-json", help="write the parsed numbers here")
    ap.add_argument("--compare", nargs=2, metavar=("A_JSON", "B_JSON"),
                    help="compare two --out-json reports")
    a = ap.parse_args()
    if a.compare:
        ra = json.loads(pathlib.Path(a.compare[0]).read_text())
        rb = json.loads(pathlib.Path(a.compare[1]).read_text())
        return compare(ra, rb)
    if not (a.arm and a.trace and a.client):
        ap.error("--arm/--trace/--client are required unless --compare is used")
    rep = report(a.arm, pathlib.Path(a.trace).resolve(), pathlib.Path(a.client).resolve())
    print_report(rep)
    if a.out_json:
        pathlib.Path(a.out_json).write_text(json.dumps(rep, indent=1) + "\n")
        print(f"[json] {a.out_json}")
    ok, _ = gate(a.arm, rep["windows"])
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
