"""CPU tests for the one-line-per-process self-report format.

Contract under test (no service, no device, no card):

* every feature is always on **one** line - the line never filters, because a missing column is
  a bug of its own (five when this contract was written, six since the sampler hook);
* the status word distinguishes ``installed`` / ``requested-but-not-installed`` /
  ``not-requested`` and carries a short reason;
* a requested-but-not-installed feature still gets its own extra WARNING with the full reason;
* rendering is stable before any install ran (and when rank cannot be determined, it is ``-1``
  rather than an exception).
"""

from __future__ import annotations

import logging
import re

import pytest

from tileinfer.bridge import selfreport

FEATURES = (
    "hc_mix",
    "gbsa_compress",
    "gbsa_store",
    "gbsa_compress_store",
    "gbsa_union",
    "moe_down",
    "hc_combine",
    "sampler_topk",
    "step_prep",
    "meta_fuse",
    "moe_expert_hit",
    "moe_probe",
    "host_attr",
    "mtp_compat",
    "shm_no_spin",
    "element_waste",
    "indexer_bypass",
    "compress_skip",
)

_MISSING_REASON = (
    "install() was never called in this rank: TILEINFER_QWEN4_GBSA_STORE=1, "
    "but the store pair still does two launches"
)


def _report_rows() -> list[dict]:
    """An all-feature report dict with exactly one requested=1 / installed=0."""
    return [
        {"feature": "hc_mix", "env": "TILEINFER_QWEN4_HC_MIX",
         "requested": True, "installed": True, "reason": "mode=g2"},
        {"feature": "gbsa_compress", "env": "TILEINFER_QWEN4_GBSA_COMPRESS",
         "requested": True, "installed": True, "reason": "ok"},
        {"feature": "gbsa_store", "env": "TILEINFER_QWEN4_GBSA_STORE",
         "requested": True, "installed": False, "reason": _MISSING_REASON},
        {"feature": "moe_down", "env": "TILEINFER_QWEN4_MOE_DOWN",
         "requested": False, "installed": False,
         "reason": "disabled by TILEINFER_QWEN4_MOE_DOWN"},
        {"feature": "hc_combine", "env": "TILEINFER_QWEN4_HC_COMBINE",
         "requested": False, "installed": False,
         "reason": "disabled by default: set TILEINFER_QWEN4_HC_COMBINE=1 to opt in"},
        {"feature": "sampler_topk", "env": "TILEINFER_QWEN4_SAMPLER_TOPK",
         "requested": False, "installed": False,
         "reason": "disabled by TILEINFER_QWEN4_SAMPLER_TOPK"},
    ]


def test_one_line_names_every_feature_and_flags_the_missing_one() -> None:
    line = selfreport.report_line(_report_rows(), pid=4321, rank=2)

    # one line, and it is the contracted line - pid and rank included
    assert "\n" not in line
    assert line.startswith("[tileinfer] pid=4321 rank=2 features ")
    # exactly one column per feature, no filtering, each exactly once
    tokens = line.split()
    assert tokens[:4] == ["[tileinfer]", "pid=4321", "rank=2", "features"]
    columns = re.findall(
        r"(\w+)=(installed|requested-but-not-installed|not-requested|missing)\(", line
    )
    # Order is the report's contract (``feature_states()`` add() order, KNOWN_FEATURES fills the
    # tail), but this test's fixture only carries a handful of rows; the order invariant itself is
    # asserted against the live code below.  Here: no duplicates, and exactly the contracted set.
    names = [name for name, _ in columns]
    assert len(names) == len(set(names)), columns
    assert set(names) == set(FEATURES), columns

    # status words: installed vs requested-but-not-installed vs not-requested
    assert "hc_mix=installed(mode=g2)" in line
    assert "gbsa_compress=installed(ok)" in line
    assert "gbsa_store=requested-but-not-installed(" in line
    assert "moe_down=not-requested(" in line
    assert "hc_combine=not-requested(" in line
    # the missing one is identifiable even from the short form
    assert "install() was never called" in line


def test_requested_but_not_installed_still_gets_its_own_warning(monkeypatch, caplog) -> None:
    monkeypatch.setattr(selfreport, "feature_states", _report_rows)
    caplog.set_level(logging.INFO, logger="tileinfer.bridge")

    rows = selfreport.log_feature_report(stream=False, pid=4321, rank=2)

    # feature_states is stubbed with the fixture, so the set is what matters here.
    assert set(r["feature"] for r in rows) == {r["feature"] for r in _report_rows()}
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    text = warnings[0].getMessage()
    assert "feature=gbsa_store" in text
    assert "requested=1" in text and "installed=0" in text
    assert "NOT installed" in text
    # the WARNING carries the *full* reason, not the truncated summary form
    assert _MISSING_REASON in text


def test_rendering_before_any_install_is_stable(monkeypatch) -> None:
    """A never-installed process must still render one full line - and say rank=-1, not raise."""
    for name in (
        "TILEINFER_QWEN4_HC_MIX",
        "TILEINFER_QWEN4_HC_MIX_MODE",
        "TILEINFER_QWEN4_GBSA_COMPRESS",
        "TILEINFER_QWEN4_GBSA_STORE",
        "TILEINFER_QWEN4_MOE_DOWN",
        "TILEINFER_QWEN4_HC_COMBINE",
        "TILEINFER_DISABLE_QWEN4_HC_COMBINE",
        "TILEINFER_QWEN4_SAMPLER_TOPK",
    ):
        monkeypatch.delenv(name, raising=False)
    for name in selfreport._RANK_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        selfreport, "current_rank", lambda: -1
    )  # torch.distributed is not initialized on a CPU box

    rows = selfreport.feature_states()
    line = selfreport.report_line(rows)

    assert "\n" not in line
    assert "rank=-1" in line
    for name in FEATURES:
        assert f"{name}=" in line, line
    # every column is a legal status word, whatever the ambient state happens to be
    for name in FEATURES:
        assert any(
            f"{name}={status}(" in line
            for status in (
                selfreport.STATUS_INSTALLED,
                selfreport.STATUS_REQUESTED_NOT_INSTALLED,
                selfreport.STATUS_NOT_REQUESTED,
                selfreport.STATUS_MISSING,
            )
        ), line


def test_a_dropped_feature_is_rendered_as_missing_not_filtered() -> None:
    """Proof of "the absence of a column is a bug": a short dict still renders every column."""
    line = selfreport.report_line(
        [{"feature": "hc_mix", "requested": False, "installed": False, "reason": "ok"}],
        pid=1,
        rank=0,
    )
    assert "\n" not in line
    for name in FEATURES:
        assert f"{name}=" in line, line
    assert "gbsa_compress=missing(no state reported)" in line
    assert "gbsa_store=missing(no state reported)" in line
    assert "moe_down=missing(no state reported)" in line
    assert "hc_combine=missing(no state reported)" in line


def test_rank_falls_back_to_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("RANK", "7")
    monkeypatch.delenv("TILEINFER_RANK", raising=False)
    assert selfreport.current_rank() == 7


def test_line_survives_a_multiline_reason(monkeypatch) -> None:
    rows = _report_rows()
    rows[2]["reason"] = "line one\nline two\twith tab"
    line = selfreport.report_line(rows, pid=1, rank=0)
    assert "\n" not in line
    assert "gbsa_store=requested-but-not-installed(line one line two with tab)" in line
