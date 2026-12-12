"""Wiring tests: an env switch that is on must either work or say so.

The failure these tests exist for: three env-gated features shipped, two had no install path in
a normal service run.  Nothing crashed, tokens came out, and the log said nothing - so "the
switch is on" and "the switch is ignored" looked the same.  Every assertion below is about that
difference being observable.
"""

from __future__ import annotations

import logging

import pytest

from tileinfer.bridge import compat_hooks, selfreport


@pytest.fixture(autouse=True)
def _stub_vendor_sig_adapter(monkeypatch):
    """Keep this CPU unit test off the vendor package.

    ``qwen4_cann_sig`` is always-on (no enable switch), so the real bring-up pass would
    ``import cann_ops_transformer``/``torch_npu`` here: a ~40 s side effect that has nothing to
    do with the wiring under test.  Its own suite covers the installer.
    """
    from tileinfer.bridge import qwen4_cann_sig

    monkeypatch.setattr(
        qwen4_cann_sig, "install",
        lambda: {"installed": False, "reason": "stubbed in bridge unit tests"},
    )


@pytest.fixture(autouse=True)
def _clean_hooks():
    compat_hooks.reset_compat_hooks()
    yield
    compat_hooks.reset_compat_hooks()


def test_every_env_gated_feature_is_in_the_bringup_pass() -> None:
    """A hook that no plan selects is dead unless the pass calls it: keep the list explicit."""
    assert set(compat_hooks.BRINGUP_HOOKS) == {
        "qwen4_cann_sig",
        "qwen4_hc_combine",
        "qwen4_moe_down",
        # The ``[G,2]`` sparse group list is one operand of the existing vendor call: no plan
        # selects it, so the env switch plus this pass is the only install path
        # (``.work/qwen4/gscan/PROBE_RESULT.md``).
        "qwen4_gmm_kv",
        "qwen4_moe_init",
        "qwen4_moe_finalize",
        "qwen4_gbsa_compress",
        "qwen4_gbsa_store",
        "qwen4_sampler_topk",
        "qwen4_gbsa_union",
        "qwen4_gbsa_compress_store",
        # R57/R72: ``step.prep.qsa`` is env-gated and has no plan selection, so the bring-up
        # pass is its only install path.  It was added to ``BRINGUP_HOOKS`` without this list
        # being updated; the assertion is the reminder, not a suggestion.
        "qwen4_step_prep",
        # Read-only per-step host timeline: instrumentation, no plan selects it and nothing
        # imports it unless TILEINFER_STEP_TIMELINE is set, but its enablement IS just the env
        # var, so the bring-up pass is again the only install path.
        "qwen4_step_timeline",
        # The meta fuse is the *other* owner of the QSA metadata arithmetic (A0: move it after
        # the per-step dedup lookup).  It has no plan selection either, and seam 2 of
        # ``step.prep.qsa`` touches the same code, so its only install path is this pass.
        "qwen4_meta_fuse",
        # ``E_hit`` census: env-gated, measurement-only, and it *must* be reachable without a
        # plan selection - a routing census that only the census arm can install is useless.
        "moe_expert_hit",
        # The entry-point probe is the diagnostic that answered "installed but never entered";
        # it must be reachable in a normal service run, like the census it explains.
        "moe_probe",
        # The host-attribution probe: the eager segment is host-bound (83.8% busy) and the
        # step-prep fusion bought only 238 us, so the ranking must be obtainable in a normal
        # service run - a diagnostic only a special plan can install is not a diagnostic.
        "host_attr",
        # The reader-side SHM no-spin fix: env-gated like the rest, and its only install path
        # is this pass (the default Qwen4 plan is all-vendor and selects no seam at all).
        "qwen4_shm_no_spin",
        # The dead-zero A/B arm: env-gated, off by default, and its only install path is this
        # pass too.  An arm that a plan selection cannot reach is not an arm, so it must be here
        # or the switch silently does nothing in every service run.
        "qwen4_element_waste",
        # P1/P3 of the round-3 platform plan: default-off launch eliminations whose enablement
        # is the env var, so this pass is their only install path.
        "qwen4_indexer_bypass",
        "qwen4_compress_skip",
    }
    for name in compat_hooks.BRINGUP_HOOKS:
        assert name in compat_hooks.HOOKS, f"{name} is not declared"


def test_the_bringup_pass_actually_calls_the_hooks(monkeypatch) -> None:
    """A registry nobody iterates is the bug: prove the pass reaches ``install_compat_hook``."""
    called: list[str] = []

    def fake_install(name: str):
        called.append(name)

        class _R:
            ok = True
            installed = ["fake"]
            detail = "ok"
            extra = {"disabled": False, "result": {"installed": True, "reason": "ok"}}

        return _R()

    monkeypatch.setattr(compat_hooks, "install_compat_hook", fake_install)
    report = compat_hooks.install_bringup_hooks()
    assert called == list(compat_hooks.BRINGUP_HOOKS)
    assert all(v["installed"] for v in report.values()), report


def test_a_disabled_feature_is_reported_as_not_installed(monkeypatch) -> None:
    """``{"installed": False}`` from an installer must not be read as success."""
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_DOWN", raising=False)
    report = compat_hooks.install_bringup_hooks()
    assert report["qwen4_moe_down"]["installed"] is False
    assert report["qwen4_moe_down"]["disabled"] is True
    assert "disabled by TILEINFER_QWEN4_MOE_DOWN" in report["qwen4_moe_down"]["reason"]


def test_switch_on_without_an_install_is_a_warning(monkeypatch, caplog) -> None:
    """The accident: ``=1`` but nothing installed.  The log must say so, at WARNING."""
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_DOWN", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_GBSA_COMPRESS", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_GBSA_STORE", "1")
    # make sure nothing was installed in this process
    compat_hooks.reset_compat_hooks()
    caplog.set_level(logging.INFO, logger="tileinfer.bridge")
    rows = selfreport.log_feature_report(stream=False)
    by_name = {r["feature"]: r for r in rows}
    assert by_name["moe_down"]["requested"] is True
    assert by_name["moe_down"]["installed"] is False

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    text = "\n".join(r.getMessage() for r in warnings)
    assert "feature=moe_down" in text, text
    assert "requested=1" in text and "installed=0" in text
    assert "NOT installed" in text
    # and the reason must be the feature's own, not a generic message
    assert "TILEINFER_QWEN4_MOE_DOWN" in text


def test_the_report_is_one_line_per_process_with_every_feature(monkeypatch) -> None:
    """The absence of a column is itself a bug: every feature reports on one line, always.

    One line per process, never de-duplicated across ranks: collapsing them once hid the real
    "this rank never installed" bug.  ``pid``/``rank`` belong on the line for the same reason.
    ``step_prep`` is the sixth since R72 (``grep step.prep`` matched nothing in either B2 arm);
    ``moe_expert_hit`` is the seventh (the per-step ``E_hit`` census behind the MoE headroom);
    ``moe_probe`` is the eighth (which class owns the MoE call, counted without a sync);
    ``host_attr`` is the ninth (which host function owns the eager segment's 5.42 ms);
    ``meta_fuse`` is the tenth (the QSA per-step dedup hit counter of the A0 seam);
    ``mtp_compat`` is the eleventh (the Qwen4 MTP draft-config shim; on by default, so
    "wrapped but never fired" must not look like "never installed" on the MTP arm); and
    ``shm_no_spin`` is the twelfth (the reader-side SHM spin window, whose only symptom is TPOT);
    and ``element_waste`` is the thirteenth (the two dead zero-fills, on by default since the
    landing gate, which must still name itself when it is explicitly turned off).
    """
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_DOWN", raising=False)
    monkeypatch.delenv("TILEINFER_STEP_PREP_QSA", raising=False)
    monkeypatch.delenv("TILEINFER_MOE_EXPERT_HIT", raising=False)
    monkeypatch.delenv("TILEINFER_MOE_PROBE", raising=False)
    monkeypatch.delenv("TILEINFER_HOST_ATTR", raising=False)
    monkeypatch.delenv("TILEINFER_QWEN4_META_FUSE", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MTP_COMPAT", raising=False)
    monkeypatch.delenv("TILEINFER_QWEN4_SHM_NO_SPIN", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN", raising=False)
    monkeypatch.setenv("TILEINFER_QWEN4_ELEMENT_WASTE", "0")   # default is on; keep this row off
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE", raising=False)
    rows = selfreport.log_feature_report(stream=False)
    assert [r["feature"] for r in rows] == [
        "hc_mix", "gbsa_compress", "gbsa_store", "gbsa_compress_store", "gbsa_union",
        "moe_down", "hc_combine", "sampler_topk", "step_prep",
        "meta_fuse", "moe_expert_hit", "moe_probe", "host_attr", "mtp_compat", "shm_no_spin",
        "element_waste", "indexer_bypass", "compress_skip",
    ]
    line = selfreport.report_line(rows, pid=1234, rank=3)
    assert "\n" not in line
    assert line.startswith("[tileinfer] pid=1234 rank=3 features ")
    for name in ("hc_mix", "gbsa_compress", "gbsa_store", "moe_down", "hc_combine",
                 "step_prep", "meta_fuse", "moe_expert_hit", "moe_probe", "host_attr",
                 "mtp_compat", "shm_no_spin", "element_waste"):
        assert f"{name}=" in line, line


def test_the_real_install_path_runs_the_bringup_pass_and_the_report() -> None:
    """No plan selection required: the pass and the self-report are wired into ``apply_plan``.

    This is the wiring contract the campaign smoke test caught - the default Qwen4 plan is
    all-vendor (``impl_table`` is not even an access point), so an env switch that only a plan
    selection can turn on can never turn on.  Asserting on the source is deliberate: a behavioural
    test here would need a live vLLM, and the thing that broke was the *call*, not its result.
    """
    import inspect

    from tileinfer.bridge import install as bridge_install

    source = inspect.getsource(bridge_install.apply_plan)
    # The call must still be there *and* must now carry the plan-derived region claims: a
    # pass that runs without them installs a hook that a selected region already owns (B-F2).
    assert "install_bringup_hooks(claims=_region_claims(plan))" in source
    assert "log_feature_report()" in source
    # the bring-up pass must run *after* the plan's own seams, so a plan selection still wins
    assert source.index("seams.install_all(plan)") < source.index("install_bringup_hooks(")


def test_the_gbsa_reason_is_a_global_not_a_silent_local() -> None:
    """``_LAST_REASON = "ok"`` without a ``global`` statement becomes a local and is lost.

    That is exactly what happened: install() succeeded, the metrics block said
    ``installed: true, reason: "not attempted"`` and nobody noticed, because a wrong reason
    looks like a reason.  ``co_varnames`` lists locals, so this catches the missing
    declaration without needing a device.
    """
    from tileinfer.bridge import qwen4_gbsa

    assert "_LAST_REASON" not in qwen4_gbsa.install.__code__.co_varnames
    qwen4_gbsa._report({"installed": True, "reason": "ok"})
    assert qwen4_gbsa.metrics()["reason"] == "ok"
