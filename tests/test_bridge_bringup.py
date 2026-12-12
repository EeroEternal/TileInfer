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
        "qwen4_moe_init",
        "qwen4_moe_finalize",
        "qwen4_gbsa_compress",
        "qwen4_gbsa_store",
        "qwen4_gbsa_compress_store",
        "qwen4_gbsa_union",
        "qwen4_sampler_topk",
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
    """The absence of a column is itself a bug: all features report on one line, always.

    One line per process, never de-duplicated across ranks: collapsing them once hid the real
    "this rank never installed" bug.  ``pid``/``rank`` belong on the line for the same reason.
    """
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_DOWN", raising=False)
    rows = selfreport.log_feature_report(stream=False)
    assert [r["feature"] for r in rows] == [
        "hc_mix",
        "gbsa_compress",
        "gbsa_store",
        "gbsa_compress_store",
        "gbsa_union",
        "moe_down",
        "hc_combine",
        "sampler_topk",
    ]
    line = selfreport.report_line(rows, pid=1234, rank=3)
    assert "\n" not in line
    assert line.startswith("[tileinfer] pid=1234 rank=3 features ")
    for name in ("hc_mix", "gbsa_compress", "gbsa_store", "gbsa_compress_store",
                 "gbsa_union", "moe_down", "hc_combine", "sampler_topk"):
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
    assert "install_bringup_hooks()" in source
    assert "log_feature_report()" in source
    # the bring-up pass must run *after* the plan's own seams, so a plan selection still wins
    assert source.index("seams.install_all(plan)") < source.index("install_bringup_hooks()")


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
