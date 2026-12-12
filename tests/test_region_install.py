"""Install-time honesty for a region plan.

Two rules, both from the review and both fail-closed:

* a row with ``covered_by`` set is a **record, not an implementation** - its binder must never
  run (review R2, "double replacement").  The owner's binder runs exactly once;
* a region whose ``impl_table`` install fails must **raise** out of startup, not return
  ``False`` and let the process serve the vendor layer while the plan says otherwise (R3).  An
  operator-level failure keeps the old behaviour - the vendor path for *that operator* is
  correct - and the contrast is asserted here so the rule cannot creep.

CPU-only: the provider table is stubbed through ``tileinfer.providers.find_provider`` and the
binders are fake modules in ``sys.modules``, so nothing here imports vLLM.
"""

from __future__ import annotations

import pathlib
import sys
import types
from types import SimpleNamespace
from typing import Any, List

import pytest

from tileinfer.bridge import compat_hooks, impl_table
from tileinfer.bridge import install as bridge_install
from tileinfer.contracts.capabilities import (
    REGION_CAPABILITIES,
    REGION_HOOKS,
    InstallAction,
)
from tileinfer.contracts.plan import ModelRef, Plan, Selection, VersionTriangle

REGION = "qwen4_layer"
OWNER = "tileinfer.qwen4_layer"
BINDER = "tileinfer_test_region_binder"
FIXTURE = pathlib.Path(__file__).resolve().parent / "fixtures" / "qwen4_serve_plan.json"


def _spec(name: str, actor: str, *, region: str = "") -> SimpleNamespace:
    """The fields ``impl_table`` reads off a provider declaration."""
    return SimpleNamespace(
        name=name,
        install="impl_table",
        install_actions=(InstallAction("impl_bind", actor=f"{BINDER}:{actor}"),),
        install_actor="",
        region=region,
        status="candidate",
    )


def _binders(monkeypatch: pytest.MonkeyPatch, *, raising: bool = False) -> List[str]:
    """A fake binder module that records every call (and can explode on demand)."""
    calls: List[str] = []
    module = types.ModuleType(BINDER)

    def owner(report: Any) -> None:
        calls.append("owner")
        if raising:
            raise RuntimeError("region binder exploded")

    def covered(report: Any) -> None:
        calls.append("covered")

    def operator(report: Any) -> None:
        calls.append("operator")
        if raising:
            raise RuntimeError("operator binder exploded")

    module.owner = owner
    module.covered = covered
    module.operator = operator
    monkeypatch.setitem(sys.modules, BINDER, module)
    return calls


def _plan(*rows: Selection, access=("impl_table",), servable: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        selections=list(rows),
        access_points=list(access),
        servable=servable,
        plan_id="test-plan",
    )


def _row(capability: str, provider: str, *, source: str = "tileinfer",
         covered_by: str = "", impl: str = "impl") -> Selection:
    return Selection(
        capability=capability,
        provider=provider,
        impl=impl,
        reason="test",
        source=source,
        covered_by=covered_by,
    )


# ---------------------------------------------------------------------------------------------
# impl_table: a covered row is never installed
# ---------------------------------------------------------------------------------------------


def test_a_covered_selection_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review §5 case 7: the covered binder's call count is 0, the owner's is 1."""
    calls = _binders(monkeypatch)
    specs = {
        OWNER: _spec(OWNER, "owner", region=REGION),
        "tileinfer.qwen4_hc_mix": _spec("tileinfer.qwen4_hc_mix", "covered"),
    }
    monkeypatch.setattr("tileinfer.providers.find_provider", lambda name: specs.get(name))

    plan = _plan(
        _row("region.qwen4_layer", OWNER),
        _row("mix.hc", "tileinfer.qwen4_hc_mix", covered_by=OWNER),
        _row("moe.routed", "vllm_ascend.fused_moe", source="vendor", covered_by=OWNER),
    )
    report = impl_table.install(plan)

    assert report.ok is True, report.failed
    assert calls == ["owner"]
    assert any("mix.hc: covered by" in row for row in report.skipped), report.skipped
    assert "provider:" + OWNER in report.installed


def test_a_region_owner_that_is_also_covered_is_not_installed(monkeypatch) -> None:
    calls = _binders(monkeypatch)
    specs = {OWNER: _spec(OWNER, "owner", region=REGION)}
    monkeypatch.setattr("tileinfer.providers.find_provider", lambda name: specs.get(name))

    plan = _plan(_row("region.qwen4_layer", OWNER, covered_by="tileinfer.other_region"))
    report = impl_table.install(plan)

    assert calls == []
    assert report.ok is True
    assert any("covered by tileinfer.other_region" in row for row in report.skipped)


# ---------------------------------------------------------------------------------------------
# claims: derived from the plan, never from a process global
# ---------------------------------------------------------------------------------------------


def _region_plan(*, with_region: bool = True) -> Plan:
    rows = [
        _row("attention.full", "vllm_ascend.attention", source="vendor",
             impl="vllm_ascend.attention.attention_v1.AscendAttentionBackend"),
        _row("mix.hc", "tileinfer.qwen4_hc_mix", covered_by=OWNER if with_region else ""),
        _row("moe.routed", "vllm_ascend.fused_moe", source="vendor",
             impl="vllm_ascend.ops.fused_moe", covered_by=OWNER if with_region else ""),
    ]
    if with_region:
        rows.append(_row("region.qwen4_layer", OWNER, impl="tileinfer.bridge.models.qwen4.layer"))
    plan = Plan(
        model=ModelRef(
            name="Qwen4-35B-A3B",
            manifest="qwen4",
            arch="Qwen4MoeForConditionalGeneration",
        ),
        versions=VersionTriangle(
            vllm="0.34.0", vllm_ascend="0.34.0rc1", python="3.12.14", torch="2.10.0+cpu"
        ),
        selections=rows,
        access_points=["impl_table"],
        servable=True,
        parallel=("tp",),
    )
    plan.validate()
    return plan


def test_region_claims_are_derived_from_the_plan() -> None:
    claims = bridge_install._region_claims(_region_plan())
    # Every suppressed row claims its capability for the owner...
    assert claims["mix.hc"] == OWNER
    assert claims["moe.routed"] == OWNER
    # ... and the region's own hooks (the ones with no capability name) come from the closed
    # vocabulary, not from a hard-coded list in the bridge.
    for hook in REGION_HOOKS[REGION]:
        assert claims[hook] == OWNER
    assert "region.qwen4_layer" not in claims


def test_a_plan_without_a_region_claims_nothing() -> None:
    assert bridge_install._region_claims(_region_plan(with_region=False)) == {}
    assert bridge_install._region_claims(None) == {}


def test_the_bringup_pass_shadows_exactly_what_the_plan_claims(monkeypatch) -> None:
    """End to end (CPU): plan -> claims -> bring-up report, with the real hook registry."""
    from tileinfer.bridge import qwen4_cann_sig

    monkeypatch.setattr(
        qwen4_cann_sig, "install",
        lambda: {"installed": False, "reason": "stubbed: no vendor package here"},
    )
    compat_hooks.reset_compat_hooks()
    try:
        report = compat_hooks.install_bringup_hooks(
            claims=bridge_install._region_claims(_region_plan())
        )
    finally:
        compat_hooks.reset_compat_hooks()

    for hook in REGION_HOOKS[REGION]:
        assert report[hook]["installed"] is False
        assert report[hook]["shadowed_by"] == OWNER
    # A capability-backed hook is shadowed through its capability claim, and a region owns
    # *every* capability in ``REGION_CAPABILITIES`` - including ``step.prep.qsa`` and
    # ``moe.init``, which used to be asserted as *not* shadowed here.  That old expectation
    # encoded F1: claims were derived only from rows carrying ``covered_by``, and ``moe.init``
    # has no provider row anywhere, so its env-gated hook stayed installable inside a region
    # run - a second implementation of the same weight region.  Claiming the whole covered set
    # (row or no row) is what closes it.
    assert report["qwen4_step_prep"]["shadowed_by"] == OWNER
    assert report["qwen4_moe_init"]["shadowed_by"] == OWNER
    # Still no blanket "region means no hooks": an unrelated env-gated hook is untouched.
    assert "shadowed_by" not in report["qwen4_shm_no_spin"]


def _owner_only_plan() -> Plan:
    """A valid region plan whose only row is the anchor: no ``covered_by`` row at all."""
    plan = Plan(
        model=ModelRef(
            name="Qwen4-35B-A3B",
            manifest="qwen4",
            arch="Qwen4MoeForConditionalGeneration",
        ),
        versions=VersionTriangle(
            vllm="0.34.0", vllm_ascend="0.34.0rc1", python="3.12.14", torch="2.10.0+cpu"
        ),
        selections=[
            _row("region.qwen4_layer", OWNER, impl="tileinfer.bridge.models.qwen4.layer")
        ],
        access_points=["impl_table"],
        servable=True,
        parallel=("tp",),
    )
    plan.validate()
    return plan


def _record_hook_installs(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Record which bring-up hooks the pass actually tries to install (no vendor import)."""
    called: List[str] = []

    def fake_install(name: str) -> Any:
        called.append(name)
        return SimpleNamespace(ok=True, installed=True, detail="ok", extra={})

    monkeypatch.setattr(compat_hooks, "install_compat_hook", fake_install)
    return called


def test_an_owner_only_region_plan_claims_every_covered_capability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """F1 regression: the anchor row alone must claim all seven capabilities, row or no row.

    In the real region plan ``moe.init`` / ``moe.finalize`` / ``moe.down`` have no provider
    anywhere (there is no vendor implementation to suppress), so there is no ``covered_by``
    row to derive a claim from.  Deriving claims from rows only - the pre-fix behaviour - left
    their bring-up hooks installable while the region was selected, which is the silent double
    replacement this whole mechanism exists to prevent.  This plan has no covered rows at all,
    which is the strongest form of the case.
    """
    covered = {capability.value for capability in REGION_CAPABILITIES[REGION]}
    assert len(covered) == 7
    claims = bridge_install._region_claims(_owner_only_plan())

    for capability in covered:
        assert claims[capability] == OWNER, capability
    for hook in REGION_HOOKS[REGION]:
        assert claims[hook] == OWNER, hook
    # The anchor itself is not a claim: the region row is what installs, not something shadowed.
    assert "region.qwen4_layer" not in claims

    called = _record_hook_installs(monkeypatch)
    report = compat_hooks.install_bringup_hooks(claims=claims)
    covered_hooks = {
        name
        for name in compat_hooks.BRINGUP_HOOKS
        if compat_hooks.HOOKS[name].capability in covered
    } | set(REGION_HOOKS[REGION])
    assert covered_hooks, "no bring-up hook implements a region-covered capability"
    for name in covered_hooks:
        assert name not in called, name
        assert report[name]["installed"] is False, name
        assert report[name]["shadowed_by"] == OWNER, name
    # Nothing else was shadowed: the pass still attempts every unrelated hook, in order.
    assert set(called) == set(compat_hooks.BRINGUP_HOOKS) - covered_hooks


def test_an_operator_level_plan_still_installs_every_bringup_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counter-test: with no region the bring-up pass is unchanged, hook for hook and in order.

    The F1 fix must not turn "a plan exists" into "hooks are shadowed"; only a region row may
    contribute claims.
    """
    called = _record_hook_installs(monkeypatch)
    claims = bridge_install._region_claims(_region_plan(with_region=False))
    assert claims == {}

    report = compat_hooks.install_bringup_hooks(claims=claims)
    assert called == list(compat_hooks.BRINGUP_HOOKS)
    assert set(report) == set(compat_hooks.BRINGUP_HOOKS)
    assert all("shadowed_by" not in row for row in report.values())


# ---------------------------------------------------------------------------------------------
# G4: a failed region install refuses to start
# ---------------------------------------------------------------------------------------------


def _no_bringup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep ``apply_plan`` off the env-gated hooks and the one-line report (CPU test)."""
    monkeypatch.setattr(compat_hooks, "install_bringup_hooks", lambda **kwargs: {})
    from tileinfer.bridge import selfreport

    monkeypatch.setattr(selfreport, "log_feature_report", lambda **kwargs: [])


def test_region_provider_failure_refuses_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """G4: the region's installer raises -> ``apply_plan`` raises, it does not return ``False``.

    The failure the review found (``install.py:230-235``): the binder raised, the report said
    ``failed``, ``apply_plan`` returned ``False``, the plugin entry ignored it and the process
    served the vendor layer under a plan that said "ours".
    """
    _binders(monkeypatch, raising=True)
    monkeypatch.setattr(
        "tileinfer.providers.find_provider",
        lambda name: _spec(name, "owner", region=REGION) if name == OWNER else None,
    )
    monkeypatch.setattr(bridge_install, "_gate", lambda *a, **k: None)
    _no_bringup(monkeypatch)

    with pytest.raises(bridge_install.RegionInstallError) as excinfo:
        bridge_install.apply_plan(_region_plan(), source="test", axes=("tp",))
    message = str(excinfo.value)
    assert OWNER in message and "refusing to start" in message
    assert "region binder exploded" in message


def test_an_operator_failure_still_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """The contrast: an operator-level failure is *not* escalated to a startup refusal.

    Its vendor path is correct, which is the documented behaviour and the reason the region
    rule had to be explicit instead of "any failure raises".
    """
    _binders(monkeypatch, raising=True)
    monkeypatch.setattr(
        "tileinfer.providers.find_provider",
        lambda name: _spec(name, "operator"),
    )
    monkeypatch.setattr(bridge_install, "_gate", lambda *a, **k: None)
    _no_bringup(monkeypatch)

    plan = Plan(
        model=ModelRef(name="Qwen4-35B-A3B", manifest="qwen4", arch="Qwen4MoeForConditionalGeneration"),
        versions=VersionTriangle(
            vllm="0.34.0", vllm_ascend="0.34.0rc1", python="3.12.14", torch="2.10.0+cpu"
        ),
        selections=[_row("moe.routed", "tileinfer.fake_operator")],
        access_points=["impl_table"],
        servable=True,
        parallel=("tp",),
    )
    plan.validate()
    assert bridge_install.apply_plan(plan, source="test", axes=("tp",)) is False


def test_install_reraises_a_region_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """``install()`` must not swallow the refusal: the entry point is where it must surface."""
    # A real plan file: ``_load_plan`` must get past "no plan" for ``apply_plan`` to be
    # reached, and ``apply_plan`` is the thing that fails here.
    monkeypatch.setenv(bridge_install.PLAN_ENV, str(FIXTURE))
    monkeypatch.setattr(bridge_install, "_INSTALLED", False)
    _no_bringup(monkeypatch)
    from tileinfer.bridge import qwen4_mtp_compat

    monkeypatch.setattr(qwen4_mtp_compat, "install", lambda: {"installed": False, "reason": "stub"})
    monkeypatch.setattr(
        bridge_install,
        "apply_plan",
        lambda *a, **k: (_ for _ in ()).throw(bridge_install.RegionInstallError("region boom")),
    )

    with pytest.raises(bridge_install.RegionInstallError, match="region boom"):
        bridge_install.install()
    assert bridge_install.status()["skipped"] == "region install failed (refusing to start)"


# ---------------------------------------------------------------------------------------------
# Review §5 case 12: the off path installs nothing and imports no region module
# ---------------------------------------------------------------------------------------------


def test_v3_zero_installs_nothing_and_loads_no_region_module(monkeypatch) -> None:
    monkeypatch.setenv(bridge_install.DISABLE_ENV, "0")
    monkeypatch.setattr(bridge_install, "_INSTALLED", False)
    before = {name for name in sys.modules if name.startswith("tileinfer.bridge.models.qwen4")}

    assert bridge_install.install() is False
    status = bridge_install.status()
    assert status["installed"] is False
    assert bridge_install.DISABLE_ENV in str(status["skipped"])
    after = {name for name in sys.modules if name.startswith("tileinfer.bridge.models.qwen4")}
    assert after == before
