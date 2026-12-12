#!/usr/bin/env python3
"""Mechanically verify a performance/accuracy measurement before it is allowed to be a result.

Why this exists
---------------
This project has produced five separate wrong statistics that each looked clean in
isolation, and every one of them was caught by hand and only after the fact:

* ``HcclLaunchAicpuKernel`` summed to 1392.5 ms because msprof writes one row per
  collective *twice* (real value 718.9 ms; the family went 31.66% -> 18.56%);
* a "pure vendor arm" actually served our kernels, because an empty ``TILEINFER_PLAN``
  makes ``start_qwen4.sh`` build the default combination itself;
* ``hc_mix`` was called "bitwise" while the comparison was *ours vs ours* (A/A rerun);
  against CANN it is not bitwise on any shape;
* single-launch numbers carried the 6.5-7 us kernel-launch floor;
* an itemised account was 30 us short of the total and still looked self-consistent.

Human review does not scale and does not repeat.  So the gates below are mechanical:
each one maps to a real incident, and a run that fails any of them is ``INVALID`` --
not "explained away and used anyway".

Usage
-----
    tools/verify_run.py RUN_DIR [RUN_DIR ...] [--pair V1:D1] [--min-requests 16]
    tools/verify_run.py --selftest

Exit status: 0 = every gate passed, 3 = at least one FAIL, 4 = the verifier itself
could not load its input (which is also a FAIL, never a pass).

The verifier is only trustworthy if it can fail, so ``--selftest`` builds a bad input
for every gate and asserts the gate fires.  A checker that never fires is not a
checker.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple

PASS, FAIL, WARN, NA = "PASS", "FAIL", "WARN", "N/A"

#: A pair of arms is comparable only when their *effective* signature differs.  This is
#: the check that the "vendor arm" is not secretly the ours arm again.
#:
#: The signature must contain **every** thing that can change the numbers.  An earlier
#: version keyed only on ``(plan_id, TILEINFER_V3)``, which silently merged two arms that
#: differed only in ``TILEINFER_QWEN4_HC_MIX_NARROW`` -- the exact experiment that measures
#: what bitwise correctness costs.  G4 then measured *drift + the quantity under test* and
#: failed the whole round.  That is the mirror image of G3: G3 stops two configs posing as
#: one comparison, this stops one comparison being read as two configs.
#: The shipping precision criterion (docs/development-rules.md 12.3).  Bitwise identity is
#: deliberately NOT required -- it was a self-imposed bar.  These are the numbers an
#: engine swap is normally judged by, and every arm must report all of them.
TOLERANCE_KEYS = ("max_abs_logprob", "mean_kl", "ppl_rel", "top1_agreement", "greedy_match_rate")
TOLERANCE_LIMITS = {
    "max_abs_logprob": 0.10,     # nats, on token positions both runs emitted
    "mean_kl": 1e-2,             # nats/token, vendor || ours
    "ppl_rel": 0.01,             # |ΔPPL| / PPL  <= 1%
    "top1_agreement": 0.995,     # same argmax token
    "greedy_match_rate": 0.95,   # whole-sequence greedy match over the prompt set
}

#: Only ``tools/code_fingerprint.sh`` may produce the fingerprint.  Two agents once hashed
#: "the same tree" with two different formulas and got different values, which would make G4
#: treat identical code as two treatments.
FINGERPRINT_ALGO = "canonical/v1"

SIGNATURE_ENV_KEYS = (
    "TILEINFER_V3",
    "TILEINFER_QWEN4_HC_MIX_NARROW",
    "TILEINFER_QWEN4_HC_MIX_MODE",
    "TILEINFER_QWEN4_HC_MIX_T_MAX",
    "TILEINFER_QWEN4_HC_MIX_T_MIN",
)

#: Prompt-length mismatch the workload gate tolerates, as a ratio of the medians.
ISL_RATIO_TOL = 0.10

#: ``Σ分项 / 总量`` must land in this band before an itemised account may be used for
#: attribution (docs/development-rules.md §12.1.1).
CLOSURE_BAND = (0.95, 1.05)


class LoadError(Exception):
    pass


Finding = Tuple[str, str, str, str]  # (gate, subject, status, message)


def _load(path: str) -> Dict[str, Any]:
    run_json = path
    if os.path.isdir(path):
        run_json = os.path.join(path, "RUN.json")
    try:
        with open(run_json, encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise LoadError(f"cannot read {run_json}: {exc}") from exc
    except ValueError as exc:
        raise LoadError(f"{run_json} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise LoadError(f"{run_json} must hold a JSON object")
    data.setdefault("_path", run_json)
    return data


def signature(arm: Dict[str, Any]) -> Tuple[Any, ...]:
    """The effective configuration: which plan ran, which switches were set, which code.

    ``plan_id`` decides *which* selections run; the env keys decide which arithmetic path
    each selection takes; the code fingerprint decides whether the two runs even executed
    the same binary logic.  Two arms may only be pooled as a repeat pair when all of these
    agree, otherwise the "noise floor" absorbs a real treatment effect.
    """
    env = arm.get("env") or {}
    parts: List[Any] = [arm.get("plan_id")]
    for key in SIGNATURE_ENV_KEYS:
        value = env.get(key)
        parts.append(str(value).strip().lower() if value is not None else None)
    parts.append(((arm.get("code") or {}).get("fingerprint")))
    return tuple(parts)


# --------------------------------------------------------------------------- gates


def gate_g1_provenance(arms: Dict[str, Dict[str, Any]]) -> List[Finding]:
    """G1: the run says who it is, where it ran, and when."""
    out: List[Finding] = []
    required = ("arm", "role", "served_model", "cards", "started_at", "ended_at")
    for name, arm in arms.items():
        missing = [key for key in required if arm.get(key) in (None, "", [])]
        if missing:
            out.append(("G1", name, FAIL, f"missing provenance fields: {', '.join(missing)}"))
            continue
        if arm["role"] not in ("vendor", "ours", "probe"):
            out.append(("G1", name, FAIL, f"unknown role {arm['role']!r}"))
            continue
        if arm["role"] == "ours" and not arm.get("plan_id"):
            out.append(("G1", name, FAIL,
                        "ours arm without plan_id: cannot say which plan served"))
            continue
        code = arm.get("code") or {}
        if not code.get("fingerprint"):
            out.append(("G1", name, FAIL,
                        "no code.fingerprint: cannot prove which code this arm ran "
                        "(the repository is edited by parallel work while arms run)"))
            continue
        if code.get("algo") != FINGERPRINT_ALGO:
            out.append(("G1", name, FAIL,
                        f"code.algo={code.get('algo')!r}, need {FINGERPRINT_ALGO!r}: two arms "
                        f"that hash the same tree with two formulas look like two different "
                        f"treatments to G4, so the comparison is not groupable"))
            continue
        out.append(("G1", name, PASS, f"role={arm['role']} cards={arm['cards']}"))
    return out


def gate_g2_arm_identity(arms: Dict[str, Dict[str, Any]]) -> List[Finding]:
    """G2: each arm carries *evidence* that the path it claims is the path that ran.

    The vendor arm needs ``TILEINFER_V3=0`` in the environment the engine processes
    actually received (read back from ``/proc/<pid>/environ``, not from the launcher's
    own environment) plus zero ``[tileinfer]`` log lines.  The ours arm needs a plan id
    and, when it claims ``hc_mix``, a non-zero dispatch count.
    """
    out: List[Finding] = []
    for name, arm in arms.items():
        role = arm.get("role")
        env = arm.get("env") or {}
        log = arm.get("log") or {}
        metrics = arm.get("metrics") or {}
        if role == "vendor":
            v3 = str(env.get("TILEINFER_V3", "")).strip().lower()
            if v3 not in {"0", "false", "off", "no"}:
                out.append(("G2", name, FAIL,
                            f"vendor arm without TILEINFER_V3=0 (got {env.get('TILEINFER_V3')!r}): "
                            f"the bridge installs and this arm serves our kernels"))
                continue
            if log.get("tileinfer_lines", 0):
                out.append(("G2", name, FAIL,
                            f"vendor arm emitted {log['tileinfer_lines']} [tileinfer] lines"))
                continue
            if log.get("bridge_active_markers", 0):
                out.append(("G2", name, FAIL, "vendor arm shows bridge-active metrics markers"))
                continue
            out.append(("G2", name, PASS, "TILEINFER_V3=0, no bridge output"))
        elif role == "ours":
            if not arm.get("plan_id"):
                out.append(("G2", name, FAIL, "ours arm without plan_id"))
                continue
            # An hc_mix arm is only real if *some* call reached our kernel.  Either
            # counter is acceptable, because they cover disjoint phases: ``ours_calls``
            # counts eager (non-captured) calls, mostly prefill, while
            # ``capture_ours_calls`` counts calls that went into an NPUGraph and are
            # replayed.  A decodell-only band legitimately has ours_calls == 0 and
            # capture_ours_calls > 0; requiring ``ours_calls`` alone would fail a
            # valid arm (2026-12-10, caught before it was used as a gate).
            _ours = metrics.get("hc_mix.ours_calls") or 0
            _cap = metrics.get("hc_mix.capture_ours_calls") or 0
            # ``hc_mix.inj_hint_rejected`` is not read here: the inj_hint feature it counted
            # was deleted on 2026-12-11, so the key no longer exists.  A ``.get(key) or 0``
            # read would fabricate a zero -- or, as written before, never print at all --
            # and imply a live fallback path that is gone.  A future feature that needs a
            # rejection counter should add it with its feature, not resurrect this key.
            if arm.get("expect_hc_mix") and not (_ours or _cap):
                out.append(("G2", name, FAIL,
                            f"ours arm claims hc_mix but neither ours_calls ({_ours}) nor "
                            f"capture_ours_calls ({_cap}) is non-zero "
                            "(the hook is installed, the kernel is not being called)"))
                continue
            out.append(("G2", name, PASS,
                        f"plan_id={arm['plan_id']}"
                        + (f" ours_calls={metrics.get('hc_mix.ours_calls')}"
                           if _ours else "")
                        + (f" capture_ours_calls={_cap}" if _cap else "")))
        else:
            out.append(("G2", name, NA, "probe arm: identity gate not applicable"))
    return out


def gate_g3_arms_differ(arms: Dict[str, Dict[str, Any]],
                        pairs: List[Tuple[str, str]]) -> List[Finding]:
    """G3: the two arms of every comparison must be *different configurations*.

    Unsetting ``TILEINFER_PLAN`` is not a vendor arm: ``start_qwen4.sh:68-84`` builds a
    plan of its own, byte-identical to the default combination.  Comparing those two is
    an A/A rerun wearing an A/B label, and it is how R99/R105/R108 were contaminated.
    """
    out: List[Finding] = []
    if not pairs:
        out.append(("G3", "-", FAIL, "no comparison pair given: nothing to verify"))
        return out
    for left, right in pairs:
        if left not in arms or right not in arms:
            out.append(("G3", f"{left}:{right}", FAIL, "arm not loaded"))
            continue
        sig_left, sig_right = signature(arms[left]), signature(arms[right])
        if sig_left == sig_right:
            out.append(("G3", f"{left}:{right}", FAIL,
                        f"identical effective signature {sig_left}: this is an A/A rerun, "
                        f"not an A/B arm (vendor arms need TILEINFER_V3=0)"))
        else:
            out.append(("G3", f"{left}:{right}", PASS,
                        f"{sig_left} vs {sig_right}"))
    return out


def gate_g4_noise_floor(arms: Dict[str, Dict[str, Any]],
                        tol_ms: float) -> List[Finding]:
    """G4: a repeat of the *same* arm must reproduce, otherwise nothing is attributable.

    Without a repeat pair the noise floor is ``UNPROVEN``: the comparison may still be
    reported, but only as a trend.
    """
    out: List[Finding] = []
    by_sig: Dict[Tuple[Any, Any], List[str]] = {}
    for name, arm in arms.items():
        # The primary measurement point is part of the key.  Two arms with the same
        # config but different primary concurrency/ISL are NOT a repeat pair: judging
        # them as one produced a 4.04 ms false FAIL on 2026-12-10 (V1/D1 primary=c16,
        # DH1 primary=c8).  A repeat must reproduce the same point, not just the config.
        workload = arm.get("workload") or {}
        point = (workload.get("primary_isl") or workload.get("prompt_tokens_median"),
                 workload.get("primary_concurrency") or workload.get("concurrency"))
        by_sig.setdefault(signature(arm) + (point,), []).append(name)
    repeats = {sig: names for sig, names in by_sig.items() if len(names) > 1}
    if not repeats:
        out.append(("G4", "-", WARN,
                    "no repeat of the same arm: noise floor UNPROVEN, report as trend only"))
        return out
    for sig, names in repeats.items():
        values = []
        for name in names:
            tpot = ((arms[name].get("timings") or {}).get("tpot_ms") or [])
            if tpot:
                values.append(statistics.median(tpot))
        if len(values) < 2:
            out.append(("G4", "+".join(names), WARN, "repeat pair lacks timings"))
            continue
        delta = max(values) - min(values)
        status = PASS if delta <= tol_ms else FAIL
        out.append(("G4", "+".join(names), status,
                    f"same-arm median TPOT spread {delta:.2f} ms (tol {tol_ms} ms)"))
    return out


def gate_g5_cross_implementation(arms: Dict[str, Dict[str, Any]],
                                 pairs: List[Tuple[str, str]]) -> List[Finding]:
    """G5: "bitwise" must be measured *across implementations*, and exactly.

    ``hc_mix`` was reported bitwise for months while the comparison was ours vs ours
    (an A/A rerun with one grid switch).  Against CANN it is not bitwise on any shape
    (T=1 already 68 ULP).  So a bitwise claim needs two different ``role`` values and
    ``max|Δlogprob|`` exactly 0.0 -- ``<= tol`` is a different, weaker claim.
    """
    out: List[Finding] = []
    for left, right in pairs:
        if left not in arms or right not in arms:
            out.append(("G5", f"{left}:{right}", FAIL, "arm not loaded"))
            continue
        cmp_left = arms[left].get("comparison") or {}
        cmp_right = arms[right].get("comparison") or {}
        claim = None
        for cmp in (cmp_left, cmp_right):
            if cmp.get("mode") or cmp.get("max_abs_delta") is not None:
                claim = cmp
                break
        if claim is None:
            out.append(("G5", f"{left}:{right}", NA,
                        "no numerical comparison recorded for this pair"))
            continue
        roles = {arms[left].get("role"), arms[right].get("role")}
        mode = str(claim.get("mode", "")).lower()
        delta = claim.get("max_abs_delta")
        if mode in ("bitwise", "exact", "逐位"):
            if len(roles) < 2 or "ours" in roles and "vendor" not in roles:
                out.append(("G5", f"{left}:{right}", FAIL,
                            f"bitwise claim between roles {sorted(roles)}: "
                            f"a bitwise judgement must be cross-implementation "
                            f"(vendor vs ours), never two runs of the same side"))
                continue
            if delta is None or float(delta) != 0.0:
                out.append(("G5", f"{left}:{right}", FAIL,
                            f"bitwise claim but max|Δ|={delta} (must be exactly 0.0)"))
                continue
            out.append(("G5", f"{left}:{right}", PASS, "cross-implementation, max|Δ|=0.0"))
            continue
        # Tolerance mode: the shipping criterion is not bitwise identity (that was a
        # self-imposed bar, never a requirement) but the industry numeric standard --
        # see docs/development-rules.md 12.3.  A tolerance claim is only accepted when the
        # arm states which criterion it measured and every one of them is inside the bound.
        if mode in ("tolerance", "numeric", "精度标准"):
            missing = [k for k in TOLERANCE_KEYS if k not in claim]
            if missing:
                out.append(("G5", f"{left}:{right}", FAIL,
                            f"tolerance claim missing {missing}; a numeric claim must "
                            f"state every criterion, not just the flattering one"))
                continue
            bad = []
            for key, limit in TOLERANCE_LIMITS.items():
                value = claim.get(key)
                if value is None:
                    continue
                if key in ("greedy_match_rate", "top1_agreement"):
                    if float(value) < limit:
                        bad.append(f"{key}={value} < {limit}")
                else:
                    if float(value) > limit:
                        bad.append(f"{key}={value} > {limit}")
            if bad:
                out.append(("G5", f"{left}:{right}", FAIL, "tolerance exceeded: " + "; ".join(bad)))
                continue
            out.append(("G5", f"{left}:{right}", PASS,
                        "industry numeric standard met: " + ", ".join(
                            f"{k}={claim[k]}" for k in TOLERANCE_KEYS if k in claim)))
            continue
        out.append(("G5", f"{left}:{right}", PASS,
                    f"mode={mode or 'unspecified'} max|Δ|={delta} (not a bitwise claim)"))
    return out


def gate_g6_workload(arms: Dict[str, Dict[str, Any]]) -> List[Finding]:
    """G6: the arms must have served the same workload, and prefill must not be skipped.

    Servers run with ``enable_prefix_caching=True``; reusing one prompt lets requests
    2..N skip prefill entirely, which silently deletes most of the work being measured.
    """
    out: List[Finding] = []
    medians: Dict[str, float] = {}
    for name, arm in arms.items():
        workload = arm.get("workload") or {}
        prompts = workload.get("prompt_tokens") or []
        completions = workload.get("completion_tokens") or []
        if not prompts:
            out.append(("G6", name, FAIL, "no prompt_tokens recorded (ISL unknown)"))
            continue
        if not workload.get("nonce_prefix"):
            out.append(("G6", name, FAIL,
                        "nonce_prefix is not true: prefix caching lets requests 2..N "
                        "skip prefill, so ISL/TTFT are not what they claim"))
            continue
        medians[name] = statistics.median(prompts)
        if completions and len(set(completions)) > 1:
            out.append(("G6", name, FAIL,
                        f"completion lengths differ within the arm ({sorted(set(completions))}): "
                        f"the arm is comparing different amounts of decode"))
            continue
        out.append(("G6", name, PASS, f"ISL median {medians[name]:.0f} tokens"))
    if len(medians) > 1:
        lo, hi = min(medians.values()), max(medians.values())
        ratio = (hi - lo) / hi if hi else 0.0
        status = PASS if ratio <= ISL_RATIO_TOL else FAIL
        out.append(("G6", "cross-arm", status,
                    f"ISL medians spread {ratio * 100:.1f}% (tol {ISL_RATIO_TOL * 100:.0f}%)"))
    return out


def gate_g7_sampling(arms: Dict[str, Dict[str, Any]], min_requests: int) -> List[Finding]:
    """G7: enough requests, none truncated, and the dispersion is reported."""
    out: List[Finding] = []
    for name, arm in arms.items():
        workload = arm.get("workload") or {}
        count = workload.get("n_requests", 0)
        expected = workload.get("expected_completion_tokens")
        completions = workload.get("completion_tokens") or []
        if count < min_requests:
            out.append(("G7", name, FAIL,
                        f"{count} requests, need >= {min_requests}"))
            continue
        if expected is not None and completions and any(c != expected for c in completions):
            out.append(("G7", name, FAIL,
                        f"completion_tokens not all {expected} ({sorted(set(completions))}): "
                        f"truncated or capped, decode time not comparable"))
            continue
        tpot = (arm.get("timings") or {}).get("tpot_ms") or []
        if len(tpot) < 2:
            out.append(("G7", name, FAIL, "fewer than 2 TPOT samples: dispersion unknown"))
            continue
        p50, p95 = statistics.median(tpot), sorted(tpot)[max(0, int(len(tpot) * 0.95) - 1)]
        p50_str = f"p50 {p50:.3f} ms p95 {p95:.3f} ms"
        spread = (p95 - p50) / p50 if p50 else 0.0
        if spread > 0.5:
            out.append(("G7", name, WARN,
                        f"{p50_str}, p95/p50 = {1 + spread:.2f}: heavy tail, host contention?"))
        else:
            out.append(("G7", name, PASS, f"{count} requests, {p50_str}"))
    return out


def gate_g8_closure(arms: Dict[str, Dict[str, Any]]) -> List[Finding]:
    """G8: an itemised account must close to the total, on the deduplicated口径.

    msprof emits two rows per collective with byte-identical ``(start, dur)``; summing
    them inflated the busiest kernel by 41% (1392.5 -> 718.9 ms).
    """
    out: List[Finding] = []
    for name, arm in arms.items():
        closure = arm.get("closure")
        if not closure:
            out.append(("G8", name, NA, "no itemised account supplied"))
            continue
        total = closure.get("total_ms")
        itemised = closure.get("itemised_ms")
        dup_ratio = closure.get("dup_ratio", 0.0) or 0.0
        if not total or itemised is None:
            out.append(("G8", name, FAIL, "closure lacks total_ms/itemised_ms"))
            continue
        ratio = float(itemised) / float(total)
        low, high = CLOSURE_BAND
        if not (low <= ratio <= high):
            out.append(("G8", name, FAIL,
                        f"Σitemised/Σtotal = {ratio:.3f} outside [{low}, {high}]"))
            continue
        if dup_ratio >= 0.10 and not closure.get("deduplicated"):
            out.append(("G8", name, FAIL,
                        f"dup_ratio {dup_ratio:.1%} >= 10% but the account is not deduplicated: "
                        f"run kernel_table.py --dedup"))
            continue
        out.append(("G8", name, PASS,
                    f"closure {ratio:.3f}, dup_ratio {dup_ratio:.1%}"
                    + (", deduplicated" if closure.get("deduplicated") else "")))
    return out


def gate_g9_contention(arms: Dict[str, Dict[str, Any]]) -> List[Finding]:
    """G9: a foreign process inside the window makes the whole run trend-only."""
    out: List[Finding] = []
    for name, arm in arms.items():
        host = arm.get("host") or {}
        foreign = host.get("foreign_procs_during") or []
        if foreign:
            out.append(("G9", name, WARN,
                        f"HOST_CONTENDED: {len(foreign)} foreign process(es) during the window "
                        f"({', '.join(str(f) for f in foreign[:3])}): trend only, not a result"))
        elif host.get("contended"):
            out.append(("G9", name, WARN, "arm self-reports contention: trend only"))
        else:
            out.append(("G9", name, PASS, "no foreign process recorded in the window"))
    return out


GATES = ("G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9")


def verify(arms: Dict[str, Dict[str, Any]], pairs: List[Tuple[str, str]],
           min_requests: int = 16, drift_tol_ms: float = 0.15) -> List[Finding]:
    findings: List[Finding] = []
    findings += gate_g1_provenance(arms)
    findings += gate_g2_arm_identity(arms)
    findings += gate_g3_arms_differ(arms, pairs)
    findings += gate_g4_noise_floor(arms, drift_tol_ms)
    findings += gate_g5_cross_implementation(arms, pairs)
    findings += gate_g6_workload(arms)
    findings += gate_g7_sampling(arms, min_requests)
    findings += gate_g8_closure(arms)
    findings += gate_g9_contention(arms)
    return findings


def report(findings: List[Finding], arms: Dict[str, Dict[str, Any]],
           pairs: List[Tuple[str, str]]) -> int:
    for gate in GATES:
        rows = [f for f in findings if f[0] == gate]
        if not rows:
            continue
        print(f"[{gate}]")
        for _, subject, status, message in rows:
            print(f"  {status:4s} {subject:<12s} {message}")
    failures = [f for f in findings if f[2] == FAIL]
    warnings = [f for f in findings if f[2] == WARN]
    print()
    if failures:
        print(f"VERDICT: INVALID -- {len(failures)} gate failure(s); this run is not a result")
        return 3
    if warnings:
        print(f"VERDICT: TREND ONLY -- {len(warnings)} warning(s); no gate failed, "
              f"but the run is not strong enough to be a result")
        return 0
    print("VERDICT: VALID -- all nine gates passed")
    if pairs:
        for left, right in pairs:
            tpot_left = (arms[left].get("timings") or {}).get("tpot_ms") or []
            tpot_right = (arms[right].get("timings") or {}).get("tpot_ms") or []
            if tpot_left and tpot_right:
                a, b = statistics.median(tpot_left), statistics.median(tpot_right)
                print(f"  {right} vs {left}: {b:.3f} vs {a:.3f} ms/step "
                      f"({(a - b) / a * 100:+.1f}%)")
    return 0


# --------------------------------------------------------------------------- selftest


def _good_arm(name: str, role: str) -> Dict[str, Any]:
    arm: Dict[str, Any] = {
        "arm": name, "role": role, "served_model": "qwen36", "cards": [1, 2],
        "started_at": "2026-12-10T19:00:00", "ended_at": "2026-12-10T19:10:00",
        "env": {}, "engine_pids": [1, 2], "log": {"tileinfer_lines": 0,
                                                 "bridge_active_markers": 0},
        "metrics": {}, "workload": {"n_requests": 32, "prompt_tokens": [4106] * 32,
                                    "completion_tokens": [128] * 32,
                                    "nonce_prefix": True,
                                    "expected_completion_tokens": 128},
        "timings": {"tpot_ms": [12.2] * 32},
        "host": {"foreign_procs_during": []},
    }
    arm["code"] = {"fingerprint": "fp-default", "git_head": "99beea9",
                   "algo": "canonical/v1"}
    if role == "vendor":
        arm["env"]["TILEINFER_V3"] = "0"
    else:
        arm["plan_id"] = "9126628fda14f7e5"
        arm["metrics"]["hc_mix.ours_calls"] = 20736
        arm["expect_hc_mix"] = True
    return arm


def selftest() -> int:
    """Build a bad input for every gate and assert that gate fires. A checker that
    never fires is not a checker, so this is the verifier's own verification."""
    cases: List[Tuple[str, str, Dict[str, Any], Dict[str, Any],
                      List[Tuple[str, str]], Tuple[str, str], str]] = []

    def case(tag, gate, mutate_v, mutate_d=None, pairs=(("V1", "D1"),), mutate_both=None):
        v = _good_arm("V1", "vendor")
        d = _good_arm("D1", "ours")
        v["comparison"] = {"mode": "bitwise", "max_abs_delta": 0.0}
        mutate_v(v)
        if mutate_d:
            mutate_d(d)
        if mutate_both:
            mutate_both(v, d)
        cases.append((tag, gate, v, d, list(pairs), (gate, FAIL), ""))

    # G1: ours arm without a plan id -> we cannot say what served.
    case("G1 no plan_id", "G1", lambda v: None, lambda d: d.pop("plan_id"))
    # G2: vendor arm with the bridge simply not set (the classic contamination).
    case("G2 no V3=0", "G2", lambda v: v["env"].pop("TILEINFER_V3"))
    # G2b: ours arm claims hc_mix but the kernel is never called.
    case("G2 hc_mix not called", "G2", lambda v: None,
         lambda d: d["metrics"].__setitem__("hc_mix.ours_calls", 0))
    # G3: "vendor" arm that is actually the default combination again.
    # The incident shape: the "vendor" arm silently got a plan (auto-built by
    # start_qwen4.sh) and never had the bridge disabled -> identical to ours.
    case("G3 identical arms", "G3",
         lambda v: (v.__setitem__("plan_id", "9126628fda14f7e5"),
                    v["env"].pop("TILEINFER_V3", None)))
    # G5: bitwise claim between two runs of ours.
    case("G5 A/A bitwise", "G5", lambda v: None,
         lambda d: d.__setitem__("comparison", {"mode": "bitwise", "max_abs_delta": 0.0}),
         mutate_both=lambda v, d: (v.__setitem__("role", "ours"),
                                   v.__setitem__("plan_id", "9126628fda14f7e5")))
    # G5b: bitwise word used with a non-zero delta.
    case("G5 delta != 0", "G5",
         lambda v: v.__setitem__("comparison", {"mode": "bitwise", "max_abs_delta": 1e-4}))
    # G6: prefix caching defeats the ISL claim.
    case("G6 no nonce", "G6", lambda v: v["workload"].__setitem__("nonce_prefix", False))
    # G6b: arms served different prompt lengths.
    case("G6 ISL mismatch", "G6", lambda v: None,
         lambda d: d["workload"].__setitem__("prompt_tokens", [2048] * 32))
    # G7: truncated decode.
    case("G7 truncated", "G7", lambda v: v["workload"].__setitem__(
        "completion_tokens", [128] * 31 + [64]))
    # G8: itemised account that does not close (the 31.66% incident).
    case("G8 unclosed", "G8", lambda v: v.__setitem__("closure", {
        "total_ms": 5141.5, "itemised_ms": 6736.0, "dup_ratio": 0.13, "deduplicated": False}))
    # G1b: no code fingerprint -> the arms may have run different code.
    case("G1 no fingerprint", "G1", lambda v: v.pop("code", None))
    # G1c: a home-made fingerprint formula -> not groupable with the canonical one.
    case("G1 foreign algo", "G1",
         lambda v: v["code"].__setitem__("algo", "path+content/v0"))

    # G5 tolerance: the shipping criterion is a numeric standard, not identity.
    def _tol_ok(v):
        v["comparison"] = {"mode": "tolerance", "max_abs_delta": 0.031,
                           "max_abs_logprob": 0.031, "mean_kl": 4.1e-3, "ppl_rel": 0.0021,
                           "top1_agreement": 0.998, "greedy_match_rate": 0.97}

    cases.append(("G5 tolerance pass", "NONE", _good_arm("V1", "vendor"),
                  dict(_good_arm("D1", "ours"),
                       comparison={"mode": "tolerance", "max_abs_delta": 0.031,
                                   "max_abs_logprob": 0.031, "mean_kl": 4.1e-3,
                                   "ppl_rel": 0.0021, "top1_agreement": 0.998,
                                   "greedy_match_rate": 0.97}),
                  [("V1", "D1")], ("NONE", "PASS"), ""))

    def _tol_bad(v):
        v["comparison"] = {"mode": "tolerance", "max_abs_delta": 1.82,
                           "max_abs_logprob": 1.82, "mean_kl": 4.1e-3, "ppl_rel": 0.0021,
                           "top1_agreement": 0.998, "greedy_match_rate": 0.97}

    case("G5 tolerance fail", "G5", _tol_bad)

    def _tol_missing(v):
        v["comparison"] = {"mode": "tolerance", "max_abs_logprob": 0.01}

    case("G5 tolerance thin", "G5", _tol_missing)

    # G5/G3 positive: a proper pair must NOT fire.
    ok_v, ok_d = _good_arm("V1", "vendor"), _good_arm("D1", "ours")
    ok_v["comparison"] = {"mode": "bitwise", "max_abs_delta": 0.0}
    cases.append(("no false positive", "NONE", ok_v, ok_d, [("V1", "D1")], ("NONE", PASS), ""))

    failures = 0
    for tag, gate, v, d, pairs, expect, _ in cases:
        arms = {"V1": v, "D1": d}
        findings = verify(arms, pairs, min_requests=16)
        fired = [(f[0], f[2]) for f in findings if f[2] == FAIL]
        if gate == "NONE":
            ok = not fired
        else:
            ok = any(code == gate for code, _ in fired)
        print(f"  {'PASS' if ok else 'FAIL'}  {tag:<24s} expected {expect[0]}, "
              f"fired {sorted({code for code, _ in fired}) or 'nothing'}")
        failures += 0 if ok else 1
    # G9/G4 only warn, so they are exercised separately.
    d = _good_arm("D1", "ours")
    d["host"]["foreign_procs_during"] = ["vllm-serve-4068099"]
    warn_only = verify({"V1": _good_arm("V1", "vendor"), "D1": d}, [("V1", "D1")])
    g9 = [f for f in warn_only if f[0] == "G9" and f[2] == WARN]
    print(f"  {'PASS' if g9 else 'FAIL'}  {'G9 contention':<24s} expected WARN, "
          f"fired {len(g9)}")
    failures += 0 if g9 else 1
    d2 = _good_arm("D1", "ours")
    d2["plan_id"] = "9126628fda14f7e5"
    alone = verify({"D1": d2}, [])
    g4 = [f for f in alone if f[0] == "G4" and f[2] == WARN]
    print(f"  {'PASS' if g4 else 'FAIL'}  {'G4 no repeat':<24s} expected WARN, "
          f"fired {len(g4)}")
    failures += 0 if g4 else 1

    # G4 regression: arms that differ only in TILEINFER_QWEN4_HC_MIX_NARROW are two
    # different treatments, not one repeat pair.  Keying the signature on
    # (plan_id, TILEINFER_V3) merged them and made G4 read the *quantity under test* as
    # noise, failing the round.  Here N1/N1b repeat (narrow=1, both 12.2 ms) while N0
    # differs (narrow=0, 9.29 ms): with the fix G4 pools only N1+N1b.
    n1, n1b, n0 = _good_arm("N1", "ours"), _good_arm("N1b", "ours"), _good_arm("N0", "ours")
    for arm in (n1, n1b, n0):
        arm["plan_id"] = "9126628fda14f7e5"
        arm["metrics"]["hc_mix.ours_calls"] = 20736
    n1["env"]["TILEINFER_QWEN4_HC_MIX_NARROW"] = "1"
    n1b["env"]["TILEINFER_QWEN4_HC_MIX_NARROW"] = "1"
    n0["env"]["TILEINFER_QWEN4_HC_MIX_NARROW"] = "0"
    n0["timings"]["tpot_ms"] = [9.29] * 32
    narrow_findings = verify({"N1": n1, "N1b": n1b, "N0": n0}, [("N1", "N0")])
    g4_fail = [f for f in narrow_findings if f[0] == "G4" and f[2] == FAIL]
    g4_pass = [f for f in narrow_findings if f[0] == "G4" and f[2] == PASS]
    ok = not g4_fail and bool(g4_pass)
    print(f"  {'PASS' if ok else 'FAIL'}  {'G4 narrow split':<24s} expected no FAIL "
          f"(narrow=0/1 are different treatments), fired {len(g4_fail)} FAIL")
    failures += 0 if ok else 1
    print()
    print(f"selftest: {len(cases) + 2 - failures}/{len(cases) + 2} passed")
    return 0 if failures == 0 else 1


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", help="RUN.json (or the directory holding it)")
    parser.add_argument("--pair", action="append", default=[],
                        metavar="LEFT:RIGHT", help="arms to compare, repeatable")
    parser.add_argument("--min-requests", type=int, default=16)
    parser.add_argument("--drift-tol-ms", type=float, default=0.15)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv[1:])

    if args.selftest:
        return selftest()
    if not args.runs:
        parser.print_usage(sys.stderr)
        print("verify_run: nothing to verify", file=sys.stderr)
        return 4

    arms: Dict[str, Dict[str, Any]] = {}
    for path in args.runs:
        try:
            arm = _load(path)
        except LoadError as exc:
            print(f"verify_run: {exc}", file=sys.stderr)
            return 4
        name = arm.get("arm") or os.path.basename(os.path.dirname(arm["_path"]))
        arms[str(name)] = arm

    pairs: List[Tuple[str, str]] = []
    for spec in args.pair:
        if ":" not in spec:
            print(f"verify_run: --pair wants LEFT:RIGHT, got {spec!r}", file=sys.stderr)
            return 4
        left, right = spec.split(":", 1)
        pairs.append((left, right))

    findings = verify(arms, pairs, args.min_requests, args.drift_tol_ms)
    return report(findings, arms, pairs)


if __name__ == "__main__":
    sys.exit(main(sys.argv))
