"""R75: regression tests for the step.prep.qsa measurement device (R74 audit M1-M7).

Device-free: plain numbers, fake log text, a fake ``r68_idle.py``.  Every test names the R74
defect it pins, so a future change to the judge that re-opens one of these holes fails here
instead of in a card-hour.

Run: ``pytest tests/test_ab_judge_r75.py -q``.
"""

from __future__ import annotations

import random
import subprocess
import sys
from pathlib import Path

import pytest

from tools import ab_analyze, liveness_probe, manifest_probe

ROOT = Path(__file__).resolve().parents[1]

# The real line from .work/qwen4/logs/r60_base_1.log:10 -- ``hc_mix=installed`` appears *before*
# ``step_prep=not-requested``, which is what the removed third regex branch matched (R74 F1).
BASE_LOG_LINE = (
    "[tileinfer] pid=399384 rank=-1 features hc_mix=installed(mode=auto; down_tiling=on) "
    "gbsa_compress=not-requested(disabled by TILEINFER_QWEN4_GBSA_COMPRESS) "
    "gbsa_store=not-requested(disabled by TILEINFER_QWEN4_GBSA_STORE) "
    "moe_down=not-requested(not installed) hc_combine=installed(ok) "
    "step_prep=not-requested(disabled by default: set TILEINFER_STEP_PREP_QSA=1 to opt in)\n"
)
FUSE_LOG_LINE = BASE_LOG_LINE.replace(
    "step_prep=not-requested(disabled by default: set TILEINFER_STEP_PREP_QSA=1 to opt in)",
    "step_prep=installed(metadata seam bound, gbsa seam bound)",
)
PARTIAL_LOG_LINE = (
    "[tileinfer] pid=1 rank=0 features hc_mix=installed(ok) "
    "step_prep=requested-but-not-installed(TILEINFER_STEP_PREP_QSA=1 but seam missing)\n"
)


def _cfg(**kw) -> dict:
    cfg = dict(
        effect_us=ab_analyze.DEFAULT_EFFECT_US,
        aa_max_us=ab_analyze.DEFAULT_AA_MAX_US,
        allow_procs=0,
        allow_load=0.0,
        load_dir=None,
        load_match_us=ab_analyze.DEFAULT_LOAD_MATCH,
        arm_spread_us=ab_analyze.DEFAULT_ARM_SPREAD_US,
        min_pairs=ab_analyze.MIN_PAIRS,
        load_gate=False,
        power_sims=200,
        power_sigma_us=1000.0,
    )
    cfg.update(kw)
    return cfg


def _arm(arm: str, qsa: int, rnd: int, ms: float) -> dict:
    return dict(
        arm=arm,
        qsa=str(qsa),
        round=rnd,
        per_req_p50_ms=ms,
        tpot_p50_ms=ms,
        per_req_p10_ms=ms - 0.05,
        per_req_p90_ms=ms + 0.05,
        requests_ok=ab_analyze.REQUESTS_OK,
        client_rc=0,
        liveness="installed" if qsa else "disabled",
        own_procs=4,
        max_procs=4,
        max_load=1.0,
        mean_load=1.0,
        metadata_calls_delta=6000 if qsa else 0,
        manifest_fallbacks=0,
        manifest_lines=3 if qsa else 0,
    )


def _rows_for_diffs(diffs_us, co_diffs_us=None, base_ms: float = 14.0) -> list[dict]:
    """One base/fuse pair per diff, each arm with a valid self-proof block."""
    rows: list[dict] = []
    for i, d in enumerate(diffs_us):
        rnd = i + 1
        b = base_ms + 0.001 * i  # tiny slow drift, cancelled by pairing
        co = co_diffs_us[i] if co_diffs_us is not None else d
        base = _arm("base", 0, rnd, b)
        fuse = _arm("fuse", 1, rnd, b + d / 1000.0)
        fuse["tpot_p50_ms"] = b + co / 1000.0
        rows.extend((base, fuse))
    return rows


def _set(rows, *, arm: str, rnd: int, **fields) -> None:
    for row in rows:
        if row["arm"] == arm and row["round"] == rnd:
            row.update(fields)
            return
    raise AssertionError(f"no row for {arm} r{rnd}")


def _judge(rows, **cfg) -> dict:
    return ab_analyze._evaluate(rows, _cfg(**cfg))


def _seeded_diffs(seed: int, n: int, sigma: float, mean: float = 0.0) -> list[float]:
    rng = random.Random(seed)
    return [mean + sigma * rng.gauss(0, 1) for _ in range(n)]


# ----------------------------------------------------------------------------------- M1 liveness
@pytest.mark.parametrize(
    "text,want",
    [
        (FUSE_LOG_LINE, "installed"),
        (BASE_LOG_LINE, "disabled"),
        (PARTIAL_LOG_LINE, "disabled"),
        ("", "unknown"),
        ("no feature line here\n", "unknown"),
        (BASE_LOG_LINE + FUSE_LOG_LINE, "conflict"),
    ],
)
def test_m1_exact_field_only(text, want):
    """M1: parse ``step_prep=<state>`` exactly; the neighbour field must not vote."""
    assert liveness_probe.probe_text(text) == want


def test_m1_neighbour_installed_is_not_installed():
    """M1 red case: the old three-branch regex made this baseline arm ``installed``."""
    assert "hc_mix=installed" in BASE_LOG_LINE
    assert liveness_probe.probe_text(BASE_LOG_LINE) == "disabled"


def test_m1_unknown_makes_round_invalid():
    """M1: unknown is not evidence of cleanliness -- the round is INVALID."""
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="fuse", rnd=2, liveness="unknown")
    out = _judge(rows)
    assert out["verdict"] == "INVALID"
    assert any("liveness" in n for n in out["notes"])


def test_m1_conflict_makes_round_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="base", rnd=3, liveness="conflict")
    out = _judge(rows)
    assert out["verdict"] == "INVALID"


def test_m1_real_log_liveness_if_present():
    """The real R60 baseline log must parse as ``disabled`` (skip outside this checkout)."""
    log = ROOT / ".work/qwen4/logs/r60_base_1.log"
    if not log.exists():
        pytest.skip("R60 logs are not part of the repo")
    assert liveness_probe.probe_log(log) == "disabled"
    fuse = ROOT / ".work/qwen4/logs/r60_fuse_1.log"
    assert liveness_probe.probe_log(fuse) == "installed"


# ----------------------------------------------------------------------------------- M2 strength
def test_m2a_single_pair_cannot_pass():
    out = _judge(_rows_for_diffs([-3761.4]))
    assert out["verdict"] != "PASS"
    assert out["verdict"] == "INCONCLUSIVE"
    assert out["need_more"] is True
    assert out["pairs_used"] == 1
    assert out["pairs_required"] == ab_analyze.MIN_PAIRS


def test_m2b_three_negative_pairs_sigma_1ms_cannot_pass():
    diffs = _seeded_diffs(seed=10, n=3, sigma=1000.0)  # fixed seed: all three are negative
    assert all(d < 0 for d in diffs)
    out = _judge(_rows_for_diffs(diffs), min_pairs=3, effect_us=200.0)
    assert out["verdict"] != "PASS"
    assert out["sign_test_p"] == pytest.approx(0.125)  # exact sign test: 2**-3


def test_m2c_five_pairs_true_900us_sigma_100us_pass():
    diffs = _seeded_diffs(seed=5, n=5, sigma=100.0, mean=-900.0)  # fixed seed: median < -900
    out = _judge(_rows_for_diffs(diffs))
    assert out["verdict"] == "PASS"
    assert out["pairs_used"] == 5
    assert out["sign_test_p"] == pytest.approx(0.03125)  # 2**-5
    assert out["median_diff_us"] <= -900.0


def test_m2d_spliced_honest_pair_excluded_rest_are_load_artifacts():
    """M2(d): dropping the honest pair must not leave a PASS made of the remaining artifacts."""
    rows = _rows_for_diffs([120.0, -3761.4, -2900.0])
    _set(rows, arm="base", rnd=1, max_procs=14, own_procs=4)  # round 1 (honest) contaminated
    out = _judge(rows)
    assert out["verdict"] != "PASS"
    assert out["verdict"] == "INVALID"
    assert out["pairs_used"] == 2


# ------------------------------------------------------------------------------- M3 budget tool
def test_m3_budget_report_help_exits_zero():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "tools/budget_report.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0
    assert "--trace" in proc.stdout
    assert "AttributeError" not in proc.stderr


def test_m3_budget_report_skip_cache_has_no_attribute_error():
    """M3: the old entry died on ``r68_idle.main`` before doing anything (rc=1)."""
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/budget_report.py"),
            "--trace",
            str(ROOT / ".work/tmp/r75_fake_trace"),
            "--group",
            "ours",
            "--skip-cache",
        ],
        capture_output=True,
        text=True,
        timeout=600,
    )
    combined = proc.stdout + proc.stderr
    assert "has no attribute 'main'" not in combined
    assert "AttributeError" not in combined


def test_m3_budget_report_delegates_returncode(monkeypatch, tmp_path):
    """M3: entry must be an executable script whose rc is propagated verbatim."""
    fake = tmp_path / "r68_idle.py"
    fake.write_text("import sys\nprint('fake idle ran')\nsys.exit(7)\n")
    from tools import budget_report

    monkeypatch.setattr(budget_report, "RAW", tmp_path)
    rc = budget_report.main(["--trace", str(tmp_path), "--skip-cache"])
    assert rc == 7


# ---------------------------------------------------------------------------------- M4 gates
def test_m4_arm_spread_invalidates_pair():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="base", rnd=1, per_req_p10_ms=14.056, per_req_p90_ms=17.841)  # 3785 us
    out = _judge(rows)
    assert out["verdict"] == "INCONCLUSIVE"
    assert out["pairs_used"] == 4
    assert any("arm_spread" in n and "base" in n for n in out["notes"])


def test_m4_tight_arm_spread_is_kept():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="fuse", rnd=1, per_req_p10_ms=11.826, per_req_p90_ms=11.951)  # 126 us
    out = _judge(rows)
    assert out["verdict"] == "PASS"
    assert out["pairs_used"] == 5


def test_m4_load_match_excludes_pair():
    rows = _rows_for_diffs([-900.0] * 5)
    for row in rows:
        row["mean_load"] = 9.81 if row["arm"] == "base" else 6.19
    out = _judge(rows, load_gate=True)
    assert out["verdict"] == "INCONCLUSIVE"
    assert out["pairs_used"] == 0
    assert any("load_match" in n and "3.62" in n for n in out["notes"])


def test_m4_small_load_difference_is_kept():
    rows = _rows_for_diffs([-900.0] * 5)
    for row in rows:
        row["mean_load"] = 6.10 if row["arm"] == "base" else 6.19
    out = _judge(rows, load_gate=True)
    assert out["verdict"] == "PASS"


def test_m4_load_rho_confound_is_inconclusive():
    """Kept Spearman gate: pair-level load difference explains the pair-level metric difference.

    It must be pair-level: arm-level load vs arm-level metric is confounded with the treatment
    itself (R74 F12) -- a real -900 us effect with a 0.09 load difference gives rho ~ -1.
    """
    rows = _rows_for_diffs([-200.0, -100.0, 50.0, 80.0])
    for i, load_diff in enumerate([1.2, 0.8, -0.9, -1.3]):
        for row in rows:
            if row["round"] == i + 1:
                row["mean_load"] = 6.0 + (load_diff if row["arm"] == "base" else 0.0)
    out = _judge(rows, min_pairs=3, load_gate=True)
    assert out["load_rho"] is not None
    assert abs(out["load_rho"]) >= 0.7
    assert out["verdict"] == "INCONCLUSIVE"
    assert "load" in out["why"]


# ---------------------------------------------------------------------------- M5 effectiveness
def test_m5_missing_effectiveness_evidence_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    for key in ("metadata_calls_delta", "manifest_fallbacks", "manifest_lines"):
        rows[1].pop(key)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"
    assert any("effectiveness" in n or "manifest" in n for n in out["notes"])


def test_m5_fused_arm_with_zero_calls_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="fuse", rnd=2, metadata_calls_delta=0)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"


def test_m5_fused_arm_with_fallbacks_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="fuse", rnd=3, manifest_fallbacks=2)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"


def test_m5_disabled_arm_with_calls_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="base", rnd=1, metadata_calls_delta=6000)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"


def test_manifest_probe_parses_lines():
    text = (
        'TILEINFER_STEP_PREP_MANIFEST {"kind": "periodic", "counters": '
        '{"metadata_calls": 100, "metadata_fallback_gate": 0}, "state": {}}\n'
        'TILEINFER_STEP_PREP_MANIFEST {"kind": "exit", "counters": '
        '{"metadata_calls": 6000, "metadata_fallback_gate": 2}, "state": {}}\n'
    )
    got = manifest_probe.probe_text(text)
    assert got["lines"] == 2
    assert got["metadata_calls"] == 6000
    assert got["fallbacks"] == 2
    empty = manifest_probe.probe_text("nothing\n")
    assert empty == {"lines": 0, "metadata_calls": 0, "metadata_calls_min": 0, "fallbacks": 0}


# ------------------------------------------------------------------------ M6 dual metric gate
def test_m6_co_metric_opposite_sign_blocks_pass():
    rows = _rows_for_diffs([-900.0] * 5, co_diffs_us=[100.0] * 5)
    out = _judge(rows)
    assert out["verdict"] == "INCONCLUSIVE"
    assert out["median_diff_us"] <= -900.0
    assert out["median_diff_us_co"] > 0
    assert any("metric" in n or "co" in n.lower() for n in out["notes"]) or "metric" in out["why"]


def test_m6_primary_metric_is_per_request():
    assert ab_analyze.PRIMARY_METRIC == "per_req_p50_ms"
    assert ab_analyze.CO_METRIC == "tpot_p50_ms"
    rows = _rows_for_diffs([-900.0] * 5)
    out = _judge(rows)
    assert out["metric_primary"] == "per_req_p50_ms"
    assert out["metric_co"] == "tpot_p50_ms"


# ----------------------------------------------------------------------------- M7 completeness
def test_m7_short_arm_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="fuse", rnd=1, requests_ok=23)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"
    assert any("requests_ok" in n for n in out["notes"])


def test_m7_client_rc_is_invalid():
    rows = _rows_for_diffs([-900.0] * 5)
    _set(rows, arm="base", rnd=2, client_rc=1)
    out = _judge(rows)
    assert out["verdict"] == "INVALID"


# ------------------------------------------------------------------------- report contract
def test_report_prints_required_fields():
    rows = _rows_for_diffs([-1000.0, -950.0, -900.0, -870.0, -930.0])
    out = _judge(rows)
    for key in (
        "verdict",
        "pairs_used",
        "pairs_required",
        "median_diff_us",
        "median_diff_us_co",
        "sign_test_p",
        "sign_test_p_co",
        "load_rho",
        "drift_us",
        "notes",
    ):
        assert key in out, key


def test_selftest_scenarios_all_green(capsys):
    assert ab_analyze._selftest() == 0
    text = capsys.readouterr().out
    for name in ("M2(a)", "M2(b)", "M2(c)", "M2(d)", "M1 unknown"):
        assert name in text
    assert "scenario(s) wrong" not in text


def test_power_report_uses_mc():
    cfg = _cfg(power_sims=4000, power_sigma_us=1.0)
    got = ab_analyze._estimate_power(cfg)
    assert 0.0 <= got["power"] <= 1.0
    assert got["n_pairs"] == ab_analyze.MIN_PAIRS
    assert got["sims"] == 4000
    # Even nearly noise-free, power at "true effect == effect" is ~50%: the PASS rule requires
    # median <= -effect, and the median of five draws around -effect is above it half the time
    # (R74 F9: the threshold sits ON the effect).  The report must say so instead of hiding it.
    assert 0.35 < got["power"] < 0.65
    # At the arm-to-arm sigma this host actually shows (1 ms), 5 pairs are badly underpowered.
    assert ab_analyze._estimate_power(_cfg(power_sims=4000, power_sigma_us=1000.0))["power"] < 0.3
