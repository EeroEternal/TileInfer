#!/usr/bin/env python3
"""Judge an interleaved A/B from its JSONL, with the pre-registered statistics made explicit.

The failure this guards against is not "the optimizer did not work" -- it is "the measurement
moved for a reason unrelated to the change, and we called it a win".  In this session the same
baseline arm measured 14.364 ms and 20.576 ms eleven minutes apart (A/A = +6.2 ms), while the
effect under test is 0.2-0.9 ms.

Rules (pre-registered here, not tuned after seeing data; R74 audit -> R75 repair):

* Compare **paired within-session differences**, never absolute numbers from different windows.
  Pair *i* is (baseline_i, fused_i) from one device-lane window.
* **Exclude a whole pair** when either arm shows a device fault: other processes on our cards
  (``max_procs > own + allow_procs``), ambient load above the declared floor, a liveness state
  that does not match the switch it was started with, an arm that did not finish its requests,
  or an arm whose hot-path manifest does not prove the seam was hit (M5).  ``unknown`` liveness
  is **not** evidence of cleanliness: it invalidates the round (M1).
* A slow drift across the window is **not** grounds for invalidity: ABBA exists to cancel it,
  and the paired difference removes it while the mirror holds.  Drift is reported as a
  diagnostic.
* **PASS needs all of** (M2, M6):
    - ``pairs_used >= pairs_required`` (``MIN_PAIRS = 5``; the exact sign test at n=3 has
      minimum p = 0.125, so 0.05 is mathematically unreachable with three pairs),
    - every paired difference has the same sign (all negative),
    - the exact one-sided sign test p <= 0.05,
    - the paired median <= ``-effect_us`` **for both metrics**,
    - the two metrics agree in sign (both negative).
  The bootstrap interval is kept as a **descriptive** statistic only (R74 F7/F8: at n=1 it is
  ``[d, d]`` and at n=3 it is the sample min/max, i.e. a 75% interval labelled 95%) and is never
  consulted for the verdict.
* **Any pre-registered pair excluded** (contamination / liveness / incomplete / effectiveness)
  means the round cannot PASS: device faults give INVALID (the device, not the change, failed),
  window faults (arm non-stationarity, load mismatch) give at most INCONCLUSIVE (M2, M4).
* INVALID is reserved for device faults -- contamination, liveness, a missing pair, an arm that
  did not complete, a manifest that proves the code path did not run.  A weak but clean result is
  INCONCLUSIVE, never INVALID.

Why the primary metric is ``per_req_p50_ms`` and not ``tpot_p50_ms`` (M6): on this host the
baseline arm's 24 per-request medians form three clusters spanning 3.8 ms (15.9 / 17.7 / 14.1).
``tpot_p50`` is the pooled median over all ~3000 inter-token gaps, so it reports the **mode of a
mixture distribution**, and the weight of each cluster is set by how many gaps each wave
contributes -- i.e. by where the wave boundaries fell, which is exactly what host load moves.
A paired difference cancels common-mode shift, not a change of mixture weights.  Per-request
medians give every request one vote independent of its gap count, and the median over requests
is stable to one fast/slow request.  Both metrics are still computed and both must pass; if they
disagree the verdict is INCONCLUSIVE (never "pick the better one").

``--selftest`` runs the scenario matrix in ``_selftest`` so the gate itself is regression-tested
instead of trusted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics as st
import sys
from pathlib import Path

#: Pre-registered minimum number of usable pairs.  At n=3 the exact sign test's smallest
#: one-sided p is 2**-3 = 0.125, so a 0.05 claim is unreachable no matter the data.
MIN_PAIRS = 5

#: Pre-registered significance level (one-sided, improvement direction).
SIGN_ALPHA = 0.05

#: Pre-registered metrics: primary and co-metric.  Both must agree and both must pass.
PRIMARY_METRIC = "per_req_p50_ms"
CO_METRIC = "tpot_p50_ms"
_METRICS = (PRIMARY_METRIC, CO_METRIC)

#: Every arm must deliver the full request count (R74 F20 / M7).  "a few requests short" is not
#: a smaller sample of the same thing: the tail of the ramp is where the cold KV cache lives.
REQUESTS_OK = 24

DEFAULT_EFFECT_US = 900.0      # = the measured resolution floor on this host (M2)
DEFAULT_AA_MAX_US = 50.0       # no-gain band: a point estimate this close to zero is a FAIL
DEFAULT_LOAD_MATCH = 1.5       # load units (loadavg); arm-level mean load difference allowed
DEFAULT_ARM_SPREAD_US = 1500.0  # per-arm p90-p10 above this means the arm was not stationary


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_meta(jsonl: Path) -> dict:
    """Read the pre-registration written by the driver before the first arm (M6)."""
    meta = jsonl.with_suffix(".meta.json")
    if not meta.exists():
        return {}
    try:
        return json.loads(meta.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def _load_series(path: Path) -> list[float]:
    vals = []
    if not path.exists():
        return vals
    for line in path.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                vals.append(float(parts[2]))
            except ValueError:
                pass
    return vals


def _spearman(xs: list[float], ys: list[float]) -> float:
    """Rank correlation without scipy: Pearson on average ranks."""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    dx = sum((a - mx) ** 2 for a in rx) ** 0.5
    dy = sum((b - my) ** 2 for b in ry) ** 0.5
    return num / (dx * dy) if dx and dy else float("nan")


def _sign_test_p(n_neg: int, n: int) -> float:
    """Exact one-sided sign test: P(Bin(n, 1/2) >= n_neg)."""
    if n <= 0:
        return 1.0
    n_neg = max(0, min(int(n), int(n_neg)))
    tail = sum(math.comb(n, i) for i in range(n_neg, n + 1))
    return tail / float(2 ** n)


def _arm_load(r: dict, cfg: dict) -> float | None:
    """Arm-level mean ambient load: load series if available, else the row's own summary."""
    load_dir = cfg.get("load_dir")
    if load_dir:
        series = _load_series(Path(load_dir) / f"R60_load_{r['arm']}_{r['round']}.txt")
        if series:
            return sum(series) / len(series)
    for key in ("mean_load", "max_load"):
        val = r.get(key)
        if val is not None:
            return float(val)
    return None


def _device_gates(arm: str, r: dict, cfg: dict) -> list[str]:
    """Faults that mean *the device* failed -- INVALID for the round (R74 M1/M5/M7)."""
    bad: list[str] = []

    # M1: liveness must match the switch the arm was started with; unknown/conflict is a fault.
    qsa = str(r.get("qsa"))
    want = "installed" if qsa == "1" else "disabled"
    live = r.get("liveness")
    if live in (None, "unknown"):
        bad.append(f"liveness: {arm} liveness=unknown (absence of evidence is not evidence)")
    elif live == "conflict":
        bad.append(f"liveness: {arm} liveness=conflict (two states in one log)")
    elif live != want:
        bad.append(f"liveness: {arm} liveness={live} want={want}")

    # M7: an arm is 24/24 requests and a zero client exit; anything else is not a smaller sample.
    if r.get("requests_ok") is None:
        bad.append(f"requests_ok: {arm} missing")
    else:
        try:
            ok = int(r["requests_ok"])
        except (TypeError, ValueError):
            ok = -1
        if ok != REQUESTS_OK:
            bad.append(f"requests_ok: {arm} requests_ok={r['requests_ok']} != {REQUESTS_OK}")
    crc = r.get("client_rc")
    if crc not in (None, 0):
        bad.append(f"client_rc: {arm} client_rc={crc}")

    # Contamination: fail *closed* when the sampler produced no evidence (R74 F5).
    mp = r.get("max_procs")
    own = r.get("own_procs") or 0
    if mp is None:
        bad.append(f"contamination: {arm} max_procs missing (fail-closed)")
    else:
        try:
            if int(mp) > int(cfg["allow_procs"]) + int(own):
                bad.append(
                    f"contamination: {arm} max_procs={mp} > own={own}+{int(cfg['allow_procs'])}"
                )
        except (TypeError, ValueError):
            bad.append(f"contamination: {arm} max_procs={mp!r} unparsable")
    if cfg.get("allow_load"):
        ml = r.get("max_load")
        if ml is None:
            bad.append(f"contamination: {arm} max_load missing (fail-closed)")
        elif float(ml) > float(cfg["allow_load"]):
            bad.append(f"contamination: {arm} max_load={ml} > {cfg['allow_load']}")

    # M5: effectiveness gate.  ``environ`` proves a variable was set; the manifest proves the
    # seam was *hit*.  A fused arm must show calls > 0 and no fallbacks; a baseline must show 0.
    delta, fb, lines = (
        r.get("metadata_calls_delta"),
        r.get("manifest_fallbacks"),
        r.get("manifest_lines"),
    )
    if qsa == "1":
        if delta is None or fb is None or lines is None:
            bad.append(
                f"effectiveness: {arm} manifest absent (need manifest_lines/"
                f"metadata_calls_delta/manifest_fallbacks)"
            )
        else:
            if int(lines) <= 0:
                bad.append(f"effectiveness: {arm} manifest_lines=0 (MANIFEST=1 not wired?)")
            if int(delta) <= 0:
                bad.append(f"effectiveness: {arm} metadata_calls delta={delta}, want > 0")
            if int(fb) != 0:
                bad.append(f"effectiveness: {arm} fallbacks={fb}, want 0")
    else:
        if delta is None:
            bad.append(f"effectiveness: {arm} metadata_calls delta missing")
        elif int(delta) != 0:
            bad.append(f"effectiveness: {arm} metadata_calls={delta} on a disabled arm")
    return bad


def _window_gates(arm: str, r: dict, cfg: dict) -> list[str]:
    """Faults that mean the *window* was not stationary -- at most INCONCLUSIVE (M4)."""
    bad: list[str] = []
    p10, p90 = r.get("per_req_p10_ms"), r.get("per_req_p90_ms")
    if p10 is None or p90 is None:
        bad.append(f"arm_spread: {arm} p10/p90 missing (fail-closed)")
    else:
        spread = (float(p90) - float(p10)) * 1000.0
        if spread > float(cfg["arm_spread_us"]):
            bad.append(
                f"arm_spread: {arm} p90-p10={spread:.0f}us > "
                f"{float(cfg['arm_spread_us']):.0f}us"
            )
    return bad


def _bootstrap_median_ci(diffs: list[float], seed: int = 12345) -> tuple[float, float] | None:
    """Descriptive only (R74 F7/F8); never used for the verdict."""
    if not diffs:
        return None
    rs = random.Random(seed)
    boots = sorted(st.median([rs.choice(diffs) for _ in diffs]) for _ in range(4000))
    return boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]


def _with_defaults(cfg: dict) -> dict:
    """Fill the pre-registered defaults.  Both judges use the same numbers, on purpose."""
    cfg = dict(cfg)
    cfg.setdefault("allow_procs", 0)
    cfg.setdefault("allow_load", 0.0)
    cfg.setdefault("load_dir", None)
    cfg.setdefault("load_match_us", DEFAULT_LOAD_MATCH)
    cfg.setdefault("arm_spread_us", DEFAULT_ARM_SPREAD_US)
    cfg.setdefault("aa_max_us", DEFAULT_AA_MAX_US)
    cfg.setdefault("effect_us", DEFAULT_EFFECT_US)
    cfg.setdefault("min_pairs", MIN_PAIRS)
    return cfg


def _evaluate(rows: list[dict], cfg: dict) -> dict:
    """Arm-level A/B (B2): one (base, fuse) pair per round; see the module docstring."""
    cfg = _with_defaults(cfg)

    notes: list[str] = []
    by_round: dict[int, dict[str, dict]] = {}
    duplicates = 0
    for r in rows:
        slot = by_round.setdefault(r["round"], {})
        if r["arm"] in slot:
            duplicates += 1
        slot[r["arm"]] = r
    if duplicates:
        notes.append(f"{duplicates} duplicate (round, arm) row(s); last kept (append-only files)")

    diffs: dict[str, list[float]] = {m: [] for m in _METRICS}
    excluded: list[dict] = []
    for rnd in sorted(by_round):
        pair = by_round[rnd]
        if "base" not in pair or "fuse" not in pair:
            excluded.append(
                {
                    "round": rnd,
                    "severity": "device",
                    "gates": ["incomplete"],
                    "detail": f"incomplete ({sorted(pair)}), dropped",
                }
            )
            continue
        b, f = pair["base"], pair["fuse"]
        device: list[str] = []
        window: list[str] = []
        for arm, r in (("base", b), ("fuse", f)):
            device.extend(_device_gates(arm, r, cfg))
            window.extend(_window_gates(arm, r, cfg))

        # M4 arm-level load match.  Active when --load-dir or the explicit load gate is on.
        if cfg.get("load_dir") or cfg.get("load_gate"):
            lb, lf = _arm_load(b, cfg), _arm_load(f, cfg)
            if lb is None or lf is None:
                window.append("load_match: arm-level load missing (fail-closed)")
            elif abs(lb - lf) > float(cfg["load_match_us"]):
                window.append(
                    f"load_match: |base {lb:.2f} - fuse {lf:.2f}|={abs(lb - lf):.2f} > "
                    f"{float(cfg['load_match_us']):.2f} load"
                )

        missing = [m for m in _METRICS if b.get(m) is None or f.get(m) is None]
        if missing:
            device.append(f"metrics: missing {', '.join(missing)}")

        if device:
            excluded.append({"round": rnd, "severity": "device", "gates": device,
                             "detail": "; ".join(device)})
        elif window:
            excluded.append({"round": rnd, "severity": "window", "gates": window,
                             "detail": "; ".join(window)})
        else:
            for m in _METRICS:
                diffs[m].append((float(f[m]) - float(b[m])) * 1000.0)

    bases = [r[PRIMARY_METRIC] for r in rows
             if r.get("arm") == "base" and r.get(PRIMARY_METRIC) is not None]
    drift_us = None
    if len(bases) >= 2:
        drift_us = round((max(bases) - min(bases)) * 1000.0, 1)

    # Kept Spearman confound check (R74 §2.3 / F12).  It is computed on the **pair-level load
    # difference vs the pair-level metric difference**, not on arm-level load vs arm-level
    # metric: the latter is confounded with the treatment itself (a real -900 us effect with a
    # 0.09 load difference gives rho ~ -1 and would veto every honest run).  The arm-level form
    # is still reported as a diagnostic.  This is a *window* verdict, not a device fault.
    load_rho = None
    load_rho_arm_level = None
    load_arms = 0
    if cfg.get("load_dir") or cfg.get("load_gate"):
        loads, vals = [], []
        for r in rows:
            value = r.get(PRIMARY_METRIC)
            load = _arm_load(r, cfg)
            if value is not None and load is not None:
                loads.append(load)
                vals.append(float(value))
        load_arms = len(loads)
        if len(loads) >= 4:
            rho_arm = _spearman(loads, vals)
            load_rho_arm_level = None if rho_arm != rho_arm else round(rho_arm, 3)
        load_diffs, metric_diffs = [], []
        for rnd in sorted(by_round):
            pair = by_round[rnd]
            if "base" not in pair or "fuse" not in pair:
                continue
            b, f = pair["base"], pair["fuse"]
            if b.get(PRIMARY_METRIC) is None or f.get(PRIMARY_METRIC) is None:
                continue
            lb, lf = _arm_load(b, cfg), _arm_load(f, cfg)
            if lb is None or lf is None:
                continue
            load_diffs.append(lb - lf)
            metric_diffs.append((float(f[PRIMARY_METRIC]) - float(b[PRIMARY_METRIC])) * 1000.0)
        if len(load_diffs) >= 3:
            rho = _spearman(load_diffs, metric_diffs)
            load_rho = None if rho != rho else round(rho, 3)

    confounded = load_rho is not None and abs(load_rho) >= 0.7
    confounded_why = ""
    if confounded:
        confounded_why = (
            f"ambient load explains the metric spread (Spearman rho={load_rho:.2f} over "
            f"{load_arms} arms); the window is load-dominated, so a paired median from "
            f"it cannot distinguish the change from the host"
        )

    out = _decide(diffs, excluded, cfg, notes, confounded=confounded,
                  confounded_why=confounded_why)
    out["drift_us"] = drift_us
    if drift_us is not None:
        out["drift_note"] = "slow drift is cancelled by ABBA pairing; diagnostic only"
    out["load_rho"] = load_rho
    out["load_rho_arm_level"] = load_rho_arm_level
    if load_arms:
        out["load_arms"] = load_arms
    out["confounded"] = bool(confounded)
    return out


def _decide(diffs: dict[str, list[float]], excluded: list[dict], cfg: dict,
            notes: list[str], *, confounded: bool = False,
            confounded_why: str = "", unit: str = "round") -> dict:
    """The pre-registered verdict, shared by the arm A/B and the runtime-toggle A/B.

    Both judges must apply *the same* decision rule: MIN_PAIRS usable pairs, every paired
    difference same-signed, the exact one-sided sign test at 0.05, the paired median at or below
    ``-effect_us`` on BOTH metrics, and the two metrics agreeing in sign.  Only how a pair is
    *formed* (two service restarts vs two adjacent in-process blocks) and which gates are
    applicable differ.  Keeping the rule in one function is what stops the two modes from
    drifting apart after the next audit.
    """
    for e in excluded:
        tag = "device fault" if e["severity"] == "device" else "window"
        notes.append(f"{unit} {e['round']}: EXCLUDED ({tag}: {e['detail']})")

    pairs_used = len(diffs[PRIMARY_METRIC])
    pairs_required = int(cfg.get("pairs_required") or cfg["min_pairs"])
    out: dict = {
        "verdict": None,
        "metric_primary": PRIMARY_METRIC,
        "metric_co": CO_METRIC,
        "pairs_used": pairs_used,
        "pairs_required": pairs_required,
        "diffs_us": [round(d, 1) for d in diffs[PRIMARY_METRIC]],
        "notes": notes,
    }

    stats: dict[str, dict] = {}
    for m in _METRICS:
        ds = diffs[m]
        vals = [d for d in ds if d != 0.0]
        n = len(vals)
        neg = sum(1 for d in vals if d < 0)
        stats[m] = {
            "n": n,
            "neg": neg,
            "p": _sign_test_p(neg, n),
            "med": st.median(vals) if vals else None,
            "diffs": ds,
        }

    med_p, med_c = stats[PRIMARY_METRIC]["med"], stats[CO_METRIC]["med"]
    out.update(
        median_diff_us=None if med_p is None else round(med_p, 1),
        median_diff_us_co=None if med_c is None else round(med_c, 1),
        sign_test_p=round(stats[PRIMARY_METRIC]["p"], 5),
        sign_test_p_co=round(stats[CO_METRIC]["p"], 5),
        negative_pairs=f"{stats[PRIMARY_METRIC]['neg']}/{len(diffs[PRIMARY_METRIC])}",
        min_diff_us=round(min(diffs[PRIMARY_METRIC]), 1) if diffs[PRIMARY_METRIC] else None,
        max_diff_us=round(max(diffs[PRIMARY_METRIC]), 1) if diffs[PRIMARY_METRIC] else None,
    )
    ci = _bootstrap_median_ci(diffs[PRIMARY_METRIC])
    out["ci95_us"] = None if ci is None else [round(ci[0], 1), round(ci[1], 1)]
    out["ci95_note"] = "descriptive only (R74 F7/F8); the verdict uses the exact sign test"

    device_excl = [e for e in excluded if e["severity"] == "device"]
    window_excl = [e for e in excluded if e["severity"] == "window"]
    out["excluded_pairs"] = [e["round"] for e in excluded]
    out["excluded_gates"] = sorted({g.split(":")[0] for e in excluded for g in e["gates"]})

    def _passes(m: str) -> bool:
        s = stats[m]
        ds = diffs[m]
        return (
            len(ds) > 0
            and s["n"] == len(ds)
            and s["neg"] == len(ds)
            and s["p"] <= SIGN_ALPHA
            and s["med"] is not None
            and s["med"] <= -float(cfg["effect_us"])
        )

    both_pass = _passes(PRIMARY_METRIC) and _passes(CO_METRIC)
    same_sign = (
        med_p is not None and med_c is not None
        and med_p < 0 and med_c < 0 and (med_p > 0) == (med_c > 0)
    )
    # "both metrics same sign" is inside both_pass (all diffs negative); keep the explicit flag
    # in the report so a reader can see the pre-registered condition was checked.
    out["both_metrics_same_sign"] = bool(same_sign)

    if device_excl:
        gates = sorted({g.split(":")[0] for e in device_excl for g in e["gates"]})
        out["verdict"] = "INVALID"
        out["why"] = (
            f"{len(device_excl)} pre-registered pair(s) failed a device gate "
            f"({', '.join(gates)}); this is an instrument failure, not a weak result"
        )
    elif confounded:
        out["verdict"] = "INCONCLUSIVE"
        out["why"] = confounded_why or "ambient load dominates the window"
    elif window_excl:
        gates = sorted({g.split(":")[0] for e in window_excl for g in e["gates"]})
        out["verdict"] = "INCONCLUSIVE"
        out["why"] = (
            f"{len(window_excl)} pre-registered pair(s) excluded by a window gate "
            f"({', '.join(gates)}); {pairs_used}/{pairs_required} usable pairs, "
            f"MIN_PAIRS={MIN_PAIRS}"
        )
    elif pairs_used < pairs_required:
        out["verdict"] = "INCONCLUSIVE"
        out["why"] = (
            f"only {pairs_used}/{pairs_required} usable pairs; MIN_PAIRS={MIN_PAIRS} is "
            f"pre-registered (n=3 sign test minimum p=0.125, so 0.05 is unreachable)"
        )
    elif both_pass:
        out["verdict"] = "PASS"
        out["why"] = (
            f"exact sign test p={stats[PRIMARY_METRIC]['p']:.4f}/"
            f"{stats[CO_METRIC]['p']:.4f} over {pairs_used}/{pairs_used} same-sign pairs; "
            f"medians {med_p:.0f}/{med_c:.0f} us <= -{float(cfg['effect_us']):.0f} us "
            f"(primary {PRIMARY_METRIC} / co {CO_METRIC}), both metrics same sign"
        )
    elif med_p is not None and med_c is not None and med_p >= -float(cfg["aa_max_us"]) \
            and med_c >= -float(cfg["aa_max_us"]):
        out["verdict"] = "FAIL"
        out["why"] = (
            f"paired medians {med_p:.0f}/{med_c:.0f} us (primary {PRIMARY_METRIC} / "
            f"co {CO_METRIC}) sit inside the "
            f"+/-{float(cfg['aa_max_us']):.0f} us noise band: no gain to claim"
        )
    else:
        out["verdict"] = "INCONCLUSIVE"
        disagree = med_p is not None and med_c is not None and (med_p < 0) != (med_c < 0)
        out["why"] = (
            ("metrics disagree in sign: " if disagree else "")
            + f"paired medians {med_p}/{med_c} us "
            f"(primary {PRIMARY_METRIC} / co {CO_METRIC}), "
            f"sign p={stats[PRIMARY_METRIC]['p']:.4f}/{stats[CO_METRIC]['p']:.4f}: neither past "
            f"-{float(cfg['effect_us']):.0f} us nor clearly inside the noise band"
        )
    out["need_more"] = out["verdict"] != "PASS"
    return out


# --------------------------------------------------------------------------------------------
# runtime-toggle blocks (R77): the two arms are adjacent blocks inside ONE service process
# --------------------------------------------------------------------------------------------

#: The two states a block row may carry.  ``1``/``0`` are accepted as aliases because the
#: control file's own vocabulary is ``1|on`` / ``0|off``.
_TOGGLE_STATES = {"on": "on", "1": "on", "off": "off", "0": "off"}


def _normalise_block(raw, index: int = 0) -> dict:
    """Accept a dict row, or the 5-field positional form documented in R77.

    The driver writes one JSON object per block (it carries the p10/p90 and load needed by the
    gates).  The positional form ``[block_idx, state, per_req_p50_ms, tpot_p50_ms, load]`` is
    accepted because that is the minimum a hand-written log line carries -- but it has no
    p10/p90, so the pre-registered spread gate fails **closed** on it and the pair is excluded
    (INVALID, exactly as a missing sample in the arm-level judge).  It is a reader convenience,
    not a way to pass; the driver always writes the full object.
    """
    if isinstance(raw, dict):
        row = dict(raw)
    elif isinstance(raw, (list, tuple)) and len(raw) >= 5:
        row = {
            "block_idx": raw[0],
            "state": raw[1],
            "per_req_p50_ms": raw[2],
            "tpot_p50_ms": raw[3],
            "load": raw[4],
        }
    else:
        raise ValueError(f"block row is neither an object nor a 5-field list: {raw!r}")
    state = str(row.get("state", "")).strip().lower()
    row["state"] = _TOGGLE_STATES.get(state, "unknown")
    if row.get("block_idx") is None:
        row["block_idx"] = index
    return row


def _block_load(row: dict) -> float | None:
    for key in ("load", "mean_load", "max_load"):
        value = row.get(key)
        if value is None:
            continue
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return None


def _pair_blocks(rows: list[dict]) -> tuple[list[tuple[dict, dict]], list[dict]]:
    """Adjacent opposite-state blocks form a pair; duplicates leave the earlier one unpaired.

    ``on,off,on,off,...`` is the driver's shape.  The orientation is always ``on - off`` so the
    sign convention matches the arm A/B (negative = the fused path is faster), and it does not
    depend on which state the file happens to start with.
    """
    pairs: list[tuple[dict, dict]] = []
    unpaired: list[dict] = []
    pending: dict | None = None
    for row in rows:
        if row["state"] == "unknown":
            if pending is not None:
                unpaired.append(pending)
                pending = None
            unpaired.append(row)
            continue
        if pending is None:
            pending = row
            continue
        if pending["state"] == row["state"]:
            unpaired.append(pending)          # duplicated state: drop the older one
            pending = row
            continue
        on, off = (pending, row) if pending["state"] == "on" else (row, pending)
        pairs.append((on, off))
        pending = None
    if pending is not None:
        unpaired.append(pending)
    return pairs, unpaired


def _evaluate_toggle(blocks: list[dict], cfg: dict) -> dict:
    """Judge a runtime-toggle run: adjacent (on, off) blocks, paired *within* one process.

    Why this is a separate entry point and not just "the same judge with two rows per round":
    the gates that protect an arm-level A/B (liveness of a freshly started engine, a manifest
    delta per arm, 24/24 requests) do not exist inside one process -- there is one engine, one
    liveness line, one manifest.  The instrument's own liveness is the ``path_*_calls`` counter
    pair, checked by the driver.  What this judge must still do is the part that decides the
    science: pair adjacent blocks, exclude a pair whose two blocks saw different host load
    (``<= 1.5`` load units) or whose own p90-p10 exceeded ``1500 us``, then apply the
    pre-registered rule unchanged.
    """
    cfg = _with_defaults(cfg)
    notes: list[str] = []

    rows: list[dict] = []
    blocks_excluded: list = []
    for i, raw in enumerate(blocks):
        try:
            row = _normalise_block(raw, i)
        except (TypeError, ValueError, KeyError) as exc:
            notes.append(f"block {i}: EXCLUDED (unparsable: {exc})")
            blocks_excluded.append(i)
            continue
        rows.append(row)

    pairs, unpaired = _pair_blocks(rows)
    for row in unpaired:
        notes.append(
            f"block {row.get('block_idx')}: EXCLUDED (state={row['state']}, no adjacent "
            f"opposite-state block)"
        )
        blocks_excluded.append(row.get("block_idx"))

    diffs: dict[str, list[float]] = {m: [] for m in _METRICS}
    excluded: list[dict] = []
    blocks_used: list = []
    pairs_meta: list[dict] = []
    load_diffs: list[float] = []
    metric_diffs: list[float] = []
    for idx, (on, off) in enumerate(pairs, start=1):
        device: list[str] = []
        window: list[str] = []
        for row in (on, off):
            name = f"{row['state']}#{row.get('block_idx')}"
            missing = [m for m in _METRICS if row.get(m) is None]
            if missing:
                device.append(f"metrics: {name} missing {', '.join(missing)}")
            p10, p90 = row.get("per_req_p10_ms"), row.get("per_req_p90_ms")
            if p10 is None or p90 is None:
                device.append(f"spread: {name} p10/p90 missing (fail-closed)")
            else:
                spread = (float(p90) - float(p10)) * 1000.0
                if spread > float(cfg["arm_spread_us"]):
                    window.append(
                        f"spread: {name} p90-p10={spread:.0f}us > "
                        f"{float(cfg['arm_spread_us']):.0f}us"
                    )
        lo, lf = _block_load(on), _block_load(off)
        if lo is None or lf is None:
            window.append("load: block load missing (fail-closed)")
        elif abs(lo - lf) > float(cfg["load_match_us"]):
            window.append(
                f"load: |on {lo:.2f} - off {lf:.2f}|={abs(lo - lf):.2f} > "
                f"{float(cfg['load_match_us']):.2f} load"
            )

        if device:
            excluded.append({"round": idx, "severity": "device", "gates": device,
                             "detail": "; ".join(device)})
            blocks_excluded.extend([on.get("block_idx"), off.get("block_idx")])
        elif window:
            excluded.append({"round": idx, "severity": "window", "gates": window,
                             "detail": "; ".join(window)})
            blocks_excluded.extend([on.get("block_idx"), off.get("block_idx")])
        else:
            for m in _METRICS:
                diffs[m].append((float(on[m]) - float(off[m])) * 1000.0)
            blocks_used.extend([on.get("block_idx"), off.get("block_idx")])
            pairs_meta.append({"on": on.get("block_idx"), "off": off.get("block_idx")})
            if lo is not None and lf is not None:
                load_diffs.append(lo - lf)
                metric_diffs.append((float(on[PRIMARY_METRIC]) - float(off[PRIMARY_METRIC]))
                                    * 1000.0)

    out = _decide(diffs, excluded, cfg, notes, unit="pair")
    out["mode"] = "toggle-blocks"
    out["pairing"] = "adjacent opposite-state blocks; difference = on - off (fused - vendor)"
    out["pairs_seen"] = len(pairs)
    out["blocks_total"] = len(rows)
    out["blocks_used"] = len(blocks_used)
    out["blocks_excluded"] = [b for b in blocks_excluded if b is not None]
    out["pairs_meta"] = pairs_meta

    ons = [r[PRIMARY_METRIC] for r in rows
           if r.get("state") == "on" and r.get(PRIMARY_METRIC) is not None]
    out["drift_us"] = round((max(ons) - min(ons)) * 1000.0, 1) if len(ons) >= 2 else None
    if out["drift_us"] is not None:
        out["drift_note"] = "on-block drift; the adjacent paired difference cancels it (diagnostic)"

    # Diagnostic only, unlike the arm-level judge: with 5-6 pairs and a load difference already
    # bounded to <= 1.5 units by the load gate, the rho estimate is too noisy to veto a real
    # result.  It is printed so a reader can see whether load tracked the effect.
    out["load_rho"] = None
    if len(load_diffs) >= 3:
        rho = _spearman(load_diffs, metric_diffs)
        out["load_rho"] = None if rho != rho else round(rho, 3)
    out["confounded"] = False
    return out


def _estimate_power(cfg: dict) -> dict:
    """MC estimate of P(PASS | true effect = effect_us) for the pre-registered n and sigma.

    Model: iid pair differences ``-effect + N(0, sigma)``.  This is deliberately the simplest
    model that contains the two things that decide power here -- the sign test at small n and
    the ``median <= -effect`` threshold sitting exactly on the effect (R74 F9).  ``sigma``
    defaults to 1 ms: the arm-to-arm host-state offset measured on this box is 1-3 ms, and the
    baseline arm's own p10-p90 span was 3.8 ms, so 1 ms is the optimistic end.
    """
    sims = int(cfg.get("power_sims") or 20000)
    sigma = float(cfg.get("power_sigma_us") or 1000.0)
    n = int(cfg.get("min_pairs") or MIN_PAIRS)
    effect = float(cfg.get("effect_us") or DEFAULT_EFFECT_US)
    rng = random.Random(20261209)
    hits = 0
    for _ in range(sims):
        ds = [-effect + rng.gauss(0.0, sigma) for _ in range(n)]
        if (
            all(d != 0.0 for d in ds)
            and all(d < 0 for d in ds)
            and st.median(ds) <= -effect
            and _sign_test_p(n, n) <= SIGN_ALPHA
        ):
            hits += 1
    return {
        "power": round(hits / sims, 4) if sims else None,
        "sims": sims,
        "sigma_us": sigma,
        "n_pairs": n,
        "effect_us": effect,
        "model": "iid diffs = -effect + N(0,sigma); all-negative AND sign p<=0.05 AND median gate",
    }


# The noise shapes we actually met, plus the cases that decide whether a weak-but-real effect is
# called a win.  Scenario names carry the R74 defect ids so the repair report can point at them.
def _mk_arm(arm: str, qsa: int, rnd: int, ms: float) -> dict:
    return dict(
        arm=arm, qsa=str(qsa), round=rnd,
        per_req_p50_ms=ms, tpot_p50_ms=ms,
        per_req_p10_ms=ms - 0.05, per_req_p90_ms=ms + 0.05,
        requests_ok=REQUESTS_OK, client_rc=0,
        liveness="installed" if qsa else "disabled",
        own_procs=4, max_procs=4, max_load=1.0, mean_load=1.0,
        metadata_calls_delta=6000 if qsa else 0,
        manifest_fallbacks=0, manifest_lines=3 if qsa else 0,
    )


def _rows_for(diffs_us: list[float], co_diffs_us: list[float] | None = None,
              base_ms: float = 14.0) -> list[dict]:
    rows: list[dict] = []
    for i, d in enumerate(diffs_us):
        rnd = i + 1
        b = base_ms + 0.001 * i
        co = co_diffs_us[i] if co_diffs_us is not None else d
        base = _mk_arm("base", 0, rnd, b)
        fuse = _mk_arm("fuse", 1, rnd, b + d / 1000.0)
        fuse["tpot_p50_ms"] = b + co / 1000.0
        rows.extend((base, fuse))
    return rows


def _set(rows: list[dict], *, arm: str, rnd: int, **fields) -> None:
    for row in rows:
        if row["arm"] == arm and row["round"] == rnd:
            row.update(fields)
            return
    raise AssertionError(f"selftest: no row for {arm} r{rnd}")


def _scenario_cfg(**kw) -> dict:
    cfg = dict(
        effect_us=DEFAULT_EFFECT_US, aa_max_us=DEFAULT_AA_MAX_US, allow_procs=0,
        allow_load=0.0, load_dir=None, load_match_us=DEFAULT_LOAD_MATCH,
        arm_spread_us=DEFAULT_ARM_SPREAD_US, min_pairs=MIN_PAIRS, load_gate=False,
        power_sims=500, power_sigma_us=1000.0,
    )
    cfg.update(kw)
    return cfg


def _selftest() -> int:
    def seeded(seed: int, n: int, sigma: float, mean: float = 0.0) -> list[float]:
        rng = random.Random(seed)
        return [mean + sigma * rng.gauss(0, 1) for _ in range(n)]

    cases: list[tuple[str, list[dict], dict, str]] = []

    # M2(a): one pair is not evidence.  The old bootstrap turned [d] into [d,d] -> PASS.
    cases.append(("M2(a) n=1 real -3761us", _rows_for([-3761.4]), _scenario_cfg(),
                  "INCONCLUSIVE"))

    # M2(b): three negative pairs under a 1 ms null.  The old range-"CI" would call it a win;
    # the exact sign test cannot (p = 0.125).  min_pairs=3 isolates the sign test from MIN_PAIRS.
    b_diffs = seeded(10, 3, 1000.0)
    assert all(d < 0 for d in b_diffs), b_diffs
    cases.append(("M2(b) n=3 all-negative sigma=1ms", _rows_for(b_diffs),
                  _scenario_cfg(min_pairs=3, effect_us=200.0), "INCONCLUSIVE"))

    # M2(c): five negative pairs, true effect -900 us, sigma 100 us.
    c_diffs = seeded(5, 5, 100.0, mean=-900.0)
    assert all(d < 0 for d in c_diffs) and st.median(c_diffs) <= -900.0, c_diffs
    cases.append(("M2(c) 5 pairs -900us sigma=100us", _rows_for(c_diffs),
                  _scenario_cfg(), "PASS"))

    # M2(d): the honest pair is the one excluded; the leftovers are load artifacts.
    d_rows = _rows_for([120.0, -3761.4, -2900.0])
    _set(d_rows, arm="base", rnd=1, max_procs=14)
    cases.append(("M2(d) honest pair excluded, 2 artifacts", d_rows, _scenario_cfg(), "INVALID"))

    # M1: unknown liveness is an instrument failure, not a clean arm.
    unk = _rows_for([-900.0] * 5)
    _set(unk, arm="fuse", rnd=2, liveness="unknown")
    cases.append(("M1 unknown liveness", unk, _scenario_cfg(), "INVALID"))

    # M1: the neighbour-field mislabel (base recorded as installed) is a fault either way.
    mis = _rows_for([-900.0] * 5)
    _set(mis, arm="base", rnd=1, liveness="installed")
    cases.append(("M1 base mislabelled installed", mis, _scenario_cfg(), "INVALID"))

    # Legacy noise shapes: drift is a diagnostic, not invalidity.
    cases.append(("null + 2ms drift", _rows_for([30.0, 20.0, -10.0, 5.0, 15.0]),
                  _scenario_cfg(), "FAIL"))
    cases.append(("true -900us + 2ms drift", _rows_for([-900.0] * 5), _scenario_cfg(), "PASS"))
    cases.append(("true -150us (under 900us floor)", _rows_for([-150.0] * 5),
                  _scenario_cfg(), "INCONCLUSIVE"))

    # M4: a baseline arm that was itself non-stationary must not be a baseline.
    spread = _rows_for([-900.0] * 5)
    _set(spread, arm="base", rnd=1, per_req_p10_ms=14.056, per_req_p90_ms=17.841)
    cases.append(("M4 base arm spread 3785us", spread, _scenario_cfg(), "INCONCLUSIVE"))

    # M4: the pair whose two arms saw different host load is excluded.
    load = _rows_for([-900.0] * 5)
    for row in load:
        row["mean_load"] = 9.81 if row["arm"] == "base" else 6.19
    cases.append(("M4 load match 9.81 vs 6.19", load, _scenario_cfg(load_gate=True),
                  "INCONCLUSIVE"))

    # M4: the load difference inside a pair tracks the metric difference -> load-dominated window.
    rho_rows = _rows_for([-200.0, -100.0, 50.0, 80.0])
    for i, ldiff in enumerate([1.2, 0.8, -0.9, -1.3]):
        for row in rho_rows:
            if row["round"] == i + 1:
                row["mean_load"] = 6.0 + (ldiff if row["arm"] == "base" else 0.0)
    cases.append(("M4 pair load rho=-1", rho_rows, _scenario_cfg(load_gate=True),
                  "INCONCLUSIVE"))

    # M5: the seam never ran / fell back -> the fused arm is not the fused arm.
    no_calls = _rows_for([-900.0] * 5)
    _set(no_calls, arm="fuse", rnd=3, metadata_calls_delta=0)
    cases.append(("M5 fused arm metadata_calls=0", no_calls, _scenario_cfg(), "INVALID"))
    fb = _rows_for([-900.0] * 5)
    _set(fb, arm="fuse", rnd=3, manifest_fallbacks=2)
    cases.append(("M5 fused arm fallbacks=2", fb, _scenario_cfg(), "INVALID"))

    # M7: a short arm is not a smaller sample.
    short = _rows_for([-900.0] * 5)
    _set(short, arm="fuse", rnd=1, requests_ok=23)
    cases.append(("M7 requests_ok=23", short, _scenario_cfg(), "INVALID"))

    # M6: the co-metric disagrees -> no PASS, no metric shopping.
    flip = _rows_for([-900.0] * 5, co_diffs_us=[100.0] * 5)
    cases.append(("M6 co-metric opposite sign", flip, _scenario_cfg(), "INCONCLUSIVE"))

    bad = 0
    for name, rows, cfg, want in cases:
        got = _evaluate(rows, cfg)
        ok = got["verdict"] == want
        bad += 0 if ok else 1
        print(
            f"[{'ok ' if ok else 'BAD'}] {name:<38} want={want:<12} "
            f"got={got['verdict']:<12} pairs={got['pairs_used']}/{got['pairs_required']} "
            f"med={got.get('median_diff_us')} p={got.get('sign_test_p')}"
        )

    # ------------------------------------------------------------------ R77 toggle-block mode
    # The same pre-registered rule, but the pair is two adjacent blocks of ONE process.  These
    # scenarios pin the two gates the toggle adds (load match, per-block spread) and the
    # pairing itself (adjacency, orientation, dangling block), so the new mode cannot pass a
    # shape the arm-level judge would reject.
    def _toggle_block(idx: int, state: str, ms: float, load: float = 1.0) -> dict:
        return dict(
            block_idx=idx, state=state,
            per_req_p50_ms=ms, tpot_p50_ms=ms,
            per_req_p10_ms=ms - 0.05, per_req_p90_ms=ms + 0.05,
            requests_ok=REQUESTS_OK, load=load, mean_load=load, max_load=load,
        )

    def _toggle_rows(diffs_us: list[float], loads: list[tuple[float, float]] | None = None,
                     base_ms: float = 14.0, ctrl: list[float] | None = None) -> list[dict]:
        rows: list[dict] = []
        for i, d in enumerate(diffs_us):
            on_ms = base_ms + d / 1000.0
            lo, lf = loads[i] if loads is not None else (1.0, 1.0)
            on = _toggle_block(2 * i, "on", on_ms, lo)
            off = _toggle_block(2 * i + 1, "off", base_ms, lf)
            if ctrl is not None:
                on["tpot_p50_ms"] = base_ms + ctrl[i] / 1000.0
            rows.extend((on, off))
        return rows

    tcases: list[tuple[str, list[dict], dict, str]] = []
    tcases.append(("T1 six adjacent pairs -950us", _toggle_rows([-950.0] * 6),
                   _scenario_cfg(), "PASS"))
    tcases.append(("T2 four adjacent pairs -950us", _toggle_rows([-950.0] * 4),
                   _scenario_cfg(), "INCONCLUSIVE"))
    tcases.append(("T3 two pairs load-mismatched", _toggle_rows(
        [-950.0] * 6, loads=[(1.0, 1.0), (1.0, 4.0), (1.0, 1.0), (4.0, 1.0), (1.0, 1.0),
                             (1.0, 1.0)]), _scenario_cfg(), "INCONCLUSIVE"))
    tcases.append(("T4 six clean adjacent pairs", _toggle_rows([-950.0] * 6),
                   _scenario_cfg(), "PASS"))
    wide = _toggle_rows([-950.0] * 6)
    for row in wide:
        if row["block_idx"] in (0, 1):
            row["per_req_p10_ms"], row["per_req_p90_ms"] = 13.0, 16.785   # 3785 us
    # A window exclusion caps the round at INCONCLUSIVE even with five clean pairs left: that is
    # the arm-level pre-registration (M2/M4), and the toggle mode must not be a softer door.
    tcases.append(("T4b one wide pair caps at INCONCL", wide, _scenario_cfg(), "INCONCLUSIVE"))
    wide2 = _toggle_rows([-950.0] * 6)
    for row in wide2:
        if row["block_idx"] in (0, 1, 2, 3):
            row["per_req_p10_ms"], row["per_req_p90_ms"] = 13.0, 16.785
    tcases.append(("T4c two wide pairs -> 4 left", wide2, _scenario_cfg(), "INCONCLUSIVE"))
    tcases.append(("T5 co-metric opposite sign", _toggle_rows(
        [-950.0] * 6, ctrl=[100.0] * 6), _scenario_cfg(), "INCONCLUSIVE"))
    dangling = _toggle_rows([-950.0] * 5) + [_toggle_block(10, "on", 14.0)]
    tcases.append(("T6 dangling on block dropped", dangling, _scenario_cfg(), "PASS"))
    off_first = _toggle_rows([-950.0] * 5)
    tcases.append(("T7 file starts with off", off_first[1:] + [], _scenario_cfg(),
                   "INCONCLUSIVE"))
    # A file that starts with an off block still pairs, oriented on-off; five pairs are enough.
    off_first6 = _toggle_rows([-950.0] * 6)[1:] + [_toggle_block(12, "on", 13.05)]
    tcases.append(("T8 off-first still pairs", off_first6, _scenario_cfg(), "PASS"))

    tbad = 0
    for name, blocks, cfg, want in tcases:
        got = _evaluate_toggle(blocks, cfg)
        ok = got["verdict"] == want
        tbad += 0 if ok else 1
        print(
            f"[{'ok ' if ok else 'BAD'}] {name:<38} want={want:<12} "
            f"got={got['verdict']:<12} blocks={got['blocks_used']}/{got['blocks_total']} "
            f"pairs={got['pairs_used']}/{got['pairs_required']} "
            f"med={got.get('median_diff_us')} p={got.get('sign_test_p')}"
        )
    got_t6 = _evaluate_toggle(dangling, _scenario_cfg())
    extra_bad = 0
    if (got_t6["blocks_total"] != 11 or got_t6["pairs_seen"] != 5
            or 10 not in got_t6["blocks_excluded"]):
        extra_bad += 1
        print(f"[BAD] T6 bookkeeping: {got_t6['blocks_total']} blocks, "
              f"{got_t6['pairs_seen']} pairs, excluded={got_t6['blocks_excluded']}")
    if any(p["on"] > p["off"] for p in got_t6["pairs_meta"]):
        extra_bad += 1
        print(f"[BAD] T6 orientation: {got_t6['pairs_meta']}")
    got_t8 = _evaluate_toggle(off_first6, _scenario_cfg())
    if got_t8["pairs_seen"] != 6:
        extra_bad += 1
        print(f"[BAD] T8 off-first pairs: {got_t8['pairs_seen']}")
        print(f"[BAD] T8 pairs_meta: {got_t8['pairs_meta']}")

    bad += tbad + extra_bad
    print(
        f"toggle selftest: {'PASS' if (tbad + extra_bad) == 0 else f'{tbad + extra_bad} wrong'} "
        f"({len(tcases)} scenarios)"
    )
    print(f"selftest: {'PASS' if bad == 0 else f'{bad} scenario(s) wrong'} "
          f"({len(cases)} arm + {len(tcases)} toggle scenarios)")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", nargs="?")
    ap.add_argument("--effect-us", type=float, default=DEFAULT_EFFECT_US,
                    help=f"pre-registered effect to detect (default {DEFAULT_EFFECT_US:.0f})")
    ap.add_argument("--aa-max-us", type=float, default=DEFAULT_AA_MAX_US,
                    help="point estimates inside this band are a FAIL (no gain)")
    ap.add_argument("--allow-procs", type=int, default=0,
                    help="processes on our cards above own_procs that count as contamination")
    ap.add_argument("--allow-load", type=float, default=0.0,
                    help="max loadavg allowed (0 = off); the load-match gate is --load-dir")
    ap.add_argument("--load-dir", default=None,
                    help="dir with R60_load_<arm>_<round>.txt; enables load-match + rho checks")
    ap.add_argument("--load-match-us", type=float, default=DEFAULT_LOAD_MATCH,
                    help="max arm-mean load difference inside a pair (load units)")
    ap.add_argument("--arm-spread-us", type=float, default=DEFAULT_ARM_SPREAD_US,
                    help="per-arm p90-p10 above this invalidates the arm (microseconds)")
    ap.add_argument("--min-pairs", type=int, default=MIN_PAIRS,
                    help="pre-registered minimum usable pairs (default 5)")
    ap.add_argument("--pairs-required", type=int, default=None,
                    help="override; normally read from <jsonl>.meta.json pairs_planned")
    ap.add_argument("--toggle-blocks", action="store_true",
                    help="judge a run_toggle_ab.sh JSONL: one block per line, adjacent "
                         "(on,off) blocks pair; difference = on - off (fused - vendor)")
    ap.add_argument("--power-sims", type=int, default=20000)
    ap.add_argument("--power-sigma-us", type=float, default=None,
                    help="MC sigma for the power report; default 1000 us (arm A/B: two service "
                         "restarts) or 50 us with --toggle-blocks (one process, 20 s apart)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    if not args.jsonl:
        ap.error("jsonl is required unless --selftest")

    path = Path(args.jsonl)
    meta = _load_meta(path)
    effect = float(args.effect_us)
    pairs_required = max(int(args.min_pairs), int(args.pairs_required or 0))
    if meta:
        meta_effect = meta.get("effect_us")
        if meta_effect is not None:
            if abs(float(meta_effect) - effect) > 1e-9:
                print(
                    f"[pre-registration] meta effect_us={meta_effect} overrides argv "
                    f"{effect}; meta wins (M6)",
                    file=sys.stderr,
                )
            effect = float(meta_effect)
        planned = meta.get("pairs_planned")
        if planned is not None:
            pairs_required = max(pairs_required, int(planned))

    # The two modes live on different noise scales, so the power report must use the right one:
    # two service restarts are exposed to the ~1 ms host-state offset, while two blocks of the
    # same process 20 s apart are not (~50 us in the same window).  Using 1 ms for a toggle run
    # would print a pessimistic power for a measurement that does not have that noise.
    sigma = args.power_sigma_us
    if sigma is None:
        sigma = 50.0 if args.toggle_blocks else 1000.0

    cfg = dict(
        effect_us=effect,
        aa_max_us=args.aa_max_us,
        allow_procs=args.allow_procs,
        allow_load=args.allow_load,
        load_dir=args.load_dir,
        load_match_us=args.load_match_us,
        arm_spread_us=args.arm_spread_us,
        min_pairs=args.min_pairs,
        pairs_required=pairs_required,
        power_sims=args.power_sims,
        power_sigma_us=sigma,
        load_gate=bool(args.load_dir),
    )
    rows = _load(path)
    out = _evaluate_toggle(rows, cfg) if args.toggle_blocks else _evaluate(rows, cfg)
    out["pre_registered"] = {
        "mode": "toggle-blocks" if args.toggle_blocks else "arms",
        "metric_primary": PRIMARY_METRIC,
        "metric_co": CO_METRIC,
        "effect_us": effect,
        "pairs_required": pairs_required,
        "min_pairs": MIN_PAIRS,
        "sign_alpha": SIGN_ALPHA,
        "load_match_us": args.load_match_us,
        "arm_spread_us": args.arm_spread_us,
        "power_sigma_us": sigma,
        "meta": bool(meta),
    }
    out["power_at_effect_us"] = _estimate_power(cfg)
    if args.toggle_blocks:
        # The four numbers the R77 contract asks the judge to print, in one place: how many
        # blocks survived pairing, how many pairs the gates kept, the exact sign-test p, and the
        # power of this configuration at the pre-registered effect.
        out["summary"] = {
            "blocks_used": out.get("blocks_used"),
            "blocks_total": out.get("blocks_total"),
            "pairs_used": out.get("pairs_used"),
            "pairs_required": out.get("pairs_required"),
            "sign_p": out.get("sign_test_p"),
            "power": out.get("power_at_effect_us", {}).get("power"),
        }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
