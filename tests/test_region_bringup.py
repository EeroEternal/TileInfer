"""Region claims in the bring-up pass: shadow a hook instead of installing it twice.

The bring-up pass is the only install path for env-gated hooks (the default Qwen4 plan is
all-vendor), which is why it exists at all - and for exactly the same reason it is the path that
would double-install a seam a region already owns (review B-F2).  A claim is derived from the
plan (``bridge/install.py::_region_claims``) and passed in; a claimed hook is reported with
``{"installed": False, "shadowed_by": <owner>}`` and its installer is never called.

CPU-only: ``install_compat_hook`` is stubbed, so no vendor package is imported.
"""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import pytest

from tileinfer.bridge import compat_hooks
from tileinfer.contracts.capabilities import REGION_CAPABILITIES, REGION_HOOKS

REGION = "qwen4_layer"
OWNER = "tileinfer.qwen4_layer"


class _Result:
    def __init__(self, name: str) -> None:
        self.name = name
        self.ok = True
        self.installed = ["fake"]
        self.skipped: List[str] = []
        self.failed: Dict[str, str] = {}
        self.detail = "ok"
        self.extra: Dict[str, Any] = {
            "disabled": False,
            "result": {"installed": True, "reason": "ok"},
        }


@pytest.fixture()
def installed(monkeypatch: pytest.MonkeyPatch) -> List[str]:
    """Record every hook the pass actually tries to install."""
    called: List[str] = []

    def fake_install(name: str) -> Any:
        called.append(name)
        return _Result(name)

    monkeypatch.setattr(compat_hooks, "install_compat_hook", fake_install)
    return called


def test_a_claimed_hook_name_is_recorded_and_never_installed(installed: List[str]) -> None:
    report = compat_hooks.install_bringup_hooks(claims={"qwen4_cann_sig": OWNER})

    assert "qwen4_cann_sig" not in installed
    row = report["qwen4_cann_sig"]
    assert row["installed"] is False
    assert row["shadowed_by"] == OWNER
    # Shadowing is a decision, not a failure: an ``ok=False`` row would be reported as an error
    # and would make a correct region start look broken.
    assert row["ok"] is True
    assert "shadowed by region owner" in row["reason"]
    # Every other hook still runs exactly once.
    assert installed == [name for name in compat_hooks.BRINGUP_HOOKS if name != "qwen4_cann_sig"]


def test_a_claimed_capability_shadows_the_hook_that_implements_it(installed: List[str]) -> None:
    """The capability key is what keeps ``REGION_HOOKS`` from listing capability-backed hooks.

    ``qwen4_step_prep`` implements ``step.prep.qsa`` and is on by default; a region that owns
    ``step.prep.qsa`` must shadow it through that capability, otherwise the region and the
    bring-up hook install the same two seams and the later uninstall restores half of each.
    """
    assert compat_hooks.HOOKS["qwen4_step_prep"].capability == "step.prep.qsa"
    report = compat_hooks.install_bringup_hooks(claims={"step.prep.qsa": OWNER})

    assert "qwen4_step_prep" not in installed
    assert report["qwen4_step_prep"]["shadowed_by"] == OWNER
    assert report["qwen4_step_prep"]["installed"] is False


def test_the_region_hook_list_is_shadowed_by_name(installed: List[str]) -> None:
    """The four hooks with no capability name are shadowed through ``REGION_HOOKS``."""
    claims = {hook: OWNER for hook in REGION_HOOKS[REGION]}
    report = compat_hooks.install_bringup_hooks(claims=claims)

    for hook in REGION_HOOKS[REGION]:
        assert report[hook] == {
            "ok": True,
            "installed": False,
            "disabled": False,
            "shadowed_by": OWNER,
            "reason": f"shadowed by region owner {OWNER}",
        }
        assert hook not in installed


def test_no_claims_leaves_the_pass_byte_for_byte_identical(installed: List[str]) -> None:
    """Default off: nothing is shadowed, every hook is attempted, in the declared order."""
    report = compat_hooks.install_bringup_hooks()

    assert installed == list(compat_hooks.BRINGUP_HOOKS)
    assert all("shadowed_by" not in row for row in report.values())
    assert set(report) == set(compat_hooks.BRINGUP_HOOKS)


def test_a_claim_for_something_else_changes_nothing(installed: List[str]) -> None:
    report = compat_hooks.install_bringup_hooks(
        claims={"some.other.capability": OWNER, "some_other_hook": OWNER}
    )

    assert installed == list(compat_hooks.BRINGUP_HOOKS)
    assert all("shadowed_by" not in row for row in report.values())


def test_every_capability_a_region_covers_has_its_hook_claimable(monkeypatch) -> None:
    """Drift guard: a covered capability whose hook is on by default must be shadowable.

    ``step.prep.qsa`` is the one that is on by default (R103); the others are opt-in.  The test
    asserts the *mechanism*: for every bring-up hook that implements a covered capability, a
    claim keyed by that capability shadows it.
    """
    called: List[str] = []

    def fake_install(name: str) -> Any:
        called.append(name)
        return _Result(name)

    monkeypatch.setattr(compat_hooks, "install_compat_hook", fake_install)
    # The covered set comes from the closed table, never from the hook registry.
    covered = {cap.value for caps in REGION_CAPABILITIES.values() for cap in caps}
    shadowed = 0
    for name in compat_hooks.BRINGUP_HOOKS:
        hook = compat_hooks.HOOKS[name]
        if not hook.capability or hook.capability not in covered:
            continue
        called.clear()
        report = compat_hooks.install_bringup_hooks(claims={hook.capability: OWNER})
        assert name not in called
        assert report[name]["shadowed_by"] == OWNER
        shadowed += 1
    assert shadowed >= 1, "no bring-up hook implements a region-covered capability"


def test_the_shadow_row_does_not_look_like_a_disabled_feature(installed: List[str]) -> None:
    """``disabled`` is False: the env switch is on, the *region* owns the seam."""
    sys.modules.pop("tileinfer.bridge.qwen4_moe_down", None)
    report = compat_hooks.install_bringup_hooks(claims={"qwen4_moe_down": OWNER})

    assert report["qwen4_moe_down"]["installed"] is False
    assert report["qwen4_moe_down"]["disabled"] is False
    assert "qwen4_moe_down" not in installed
    # Shadowed before the installer is resolved: the hook module is not even imported.
    assert "tileinfer.bridge.qwen4_moe_down" not in sys.modules
