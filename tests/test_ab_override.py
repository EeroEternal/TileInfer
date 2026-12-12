"""The guarded A/B control channel (``providers/ab_override``): CPU contract tests.

What this channel is for: every pre-registered experiment in
``docs/topics/open_experiments.md`` alternates its arms **inside one process**
(between-session drift is larger than the effect), but the switches that select the arms are
resolved once.  ``C0`` alone was quoted at 44 cold starts x ~3.5 min = ~154 min, i.e. the whole
window, just to run 11 rounds of A2 vs A0.  ``ab_override`` makes the arm a per-call lookup
without touching the default.

There is no device here, so this file pins what can be wrong **silently**:

* **the guard** -- without ``TILEINFER_AB_OVERRIDE=1`` mutation raises and ``arm`` is ``None``;
  taking the guard away from a live arm makes it inert again, and ``arm`` never reads the
  environment when nothing is armed (the served hot path pays one global bool);
* **the allowlist** -- the three per-call switches are wired and *actually consumed*, every
  capture-time switch is refused (it must never change mid-process), and a typo is refused
  rather than silently measuring A against A;
* **the per-call lookup** -- an override set after the switch was already resolved is seen on
  the very next call, and ``clear_arms`` restores the env-derived value exactly;
* **the audit tag** -- exactly one ``[ab] name=value`` INFO line per round, emitted from the
  *consumption* side: ``set_arm`` alone logs nothing, so a dump without the tag proves the arm
  was ignored (runbook §7's silent no-op);
* **byte-identical defaults** -- every wired switch is resolved in subprocesses with and without
  this module imported (guard on and off, seven env values each) and the values are compared
  byte for byte, which is the proof that the default path did not move;
* **the end-to-end arm flip** -- ``hc_combine.serve`` launches (unfolded), then folds, then
  launches again, in the *same process*, driven only by the arm.

The device half (that the folded kernel's own duration did not grow, ``torch.equal`` on the
device, capture/replay) stays in the pre-registered experiment; a recorded NPUGraph replays the
arm it was captured with, which is why the protocol captures one graph per arm.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import subprocess
import sys
import textwrap
import threading

import pytest
import torch

from tileinfer.providers import ab_override as ab
from tileinfer.providers.capability import hc_combine
from tileinfer.providers.capability import hc_mix as mix_kernel

ROOT = pathlib.Path(__file__).resolve().parents[1]

FOLD = "TILEINFER_QWEN4_HC_COMBINE_FOLD"
PROGRAMS = "TILEINFER_HC_PROGRAMS"
T1 = "TILEINFER_QWEN4_HC_T1_SPLITK"

_ENV_VARS = (ab.GUARD_ENV, FOLD, PROGRAMS, T1)

HC, H, D = hc_combine.HC, hc_combine.H, hc_combine.D
EPS = 1e-6


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    ab.reset_for_tests()
    hc_combine.reset_for_tests()
    mix_kernel.reset_counters()
    yield
    ab.reset_for_tests()
    hc_combine.reset_for_tests()
    mix_kernel.reset_counters()


@pytest.fixture
def armed(monkeypatch):
    """The measurement harness's only privilege: ``TILEINFER_AB_OVERRIDE=1``."""
    monkeypatch.setenv(ab.GUARD_ENV, "1")
    return ab


def _tags(caplog) -> list:
    """Every INFO record that carries the consumption tag."""
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith(ab.TAG + " ")]


# --------------------------------------------------------------------------- #
# 1. the hard guard
# --------------------------------------------------------------------------- #
def test_set_arm_is_refused_without_the_env_guard() -> None:
    """The default state of the world: no guard, no mutation, no arm."""
    with pytest.raises(RuntimeError) as excinfo:
        ab.set_arm(FOLD, "1")
    assert ab.GUARD_ENV in str(excinfo.value)
    assert ab.arm(FOLD) is None
    assert ab.snapshot() == {}
    assert hc_combine.fold_mode() == "off", "a refused arm must not have moved the switch"


def test_set_arm_is_accepted_with_the_env_guard(armed) -> None:
    armed.set_arm(FOLD, "1")
    assert armed.arm(FOLD) == "1"
    assert armed.snapshot() == {FOLD: "1"}
    assert hc_combine.fold_enabled() is True


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " 1 "])
def test_every_documented_guard_spelling_enables_mutation(monkeypatch, value) -> None:
    monkeypatch.setenv(ab.GUARD_ENV, value)
    ab.set_arm(FOLD, "1")
    assert ab.arm(FOLD) == "1"


@pytest.mark.parametrize("value", ["", "0", "false", "no", "2", "please"])
def test_no_other_guard_value_enables_mutation(monkeypatch, value) -> None:
    monkeypatch.setenv(ab.GUARD_ENV, value)
    with pytest.raises(RuntimeError):
        ab.set_arm(FOLD, "1")
    assert ab.arm(FOLD) is None


def test_taking_the_guard_away_makes_a_live_arm_inert(armed, monkeypatch) -> None:
    """A process cannot keep an override after the guard is gone, even with the table populated."""
    armed.set_arm(FOLD, "1")
    assert hc_combine.fold_enabled() is True
    monkeypatch.delenv(ab.GUARD_ENV)
    assert armed.arm(FOLD) is None
    assert hc_combine.fold_mode() == "off"


def test_arm_does_not_read_the_environment_when_nothing_is_armed(monkeypatch) -> None:
    """Production pays one global ``bool``, not an ``os.environ`` lookup (the N3 rule)."""

    class _Spy(dict):
        reads = 0

        def get(self, key, default=None):
            type(self).reads += 1
            return super().get(key, default)

    spy = _Spy(os.environ)
    monkeypatch.setattr(ab.os, "environ", spy)
    assert ab.arm(FOLD) is None
    assert spy.reads == 0


# --------------------------------------------------------------------------- #
# 2. the allowlist: wired, or explicitly capture-time only
# --------------------------------------------------------------------------- #
def test_an_unknown_switch_name_is_refused(armed) -> None:
    """A typo must not create a silent no-op arm (that is how A/A gets measured as A/B)."""
    with pytest.raises(ValueError) as excinfo:
        armed.set_arm("TILEINFER_QWEN4_HC_COMBINE_FOLDD", "1")
    assert "not a wired per-call switch" in str(excinfo.value)
    assert armed.snapshot() == {}


@pytest.mark.parametrize("name", sorted(ab.CAPTURE_TIME_ONLY))
def test_capture_time_only_switches_are_refused(armed, name) -> None:
    with pytest.raises(ValueError) as excinfo:
        armed.set_arm(name, "1")
    assert "capture-time only" in str(excinfo.value)
    assert armed.snapshot() == {}, "a refused name must not enter the table"


@pytest.mark.parametrize("name", sorted(ab.CAPTURE_TIME_ONLY))
def test_capture_time_only_switches_are_also_ignored_by_arm(armed, name) -> None:
    """Belt and braces: even if something smuggled a value in, the reader ignores it."""
    assert armed.is_capture_time_only(name) is True
    assert armed.arm(name) is None


@pytest.mark.parametrize("value", [1, None, b"1", 1.0])
def test_a_non_string_value_is_refused(armed, value) -> None:
    with pytest.raises(TypeError):
        armed.set_arm(FOLD, value)


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_value_is_refused(armed, value) -> None:
    with pytest.raises(ValueError):
        armed.set_arm(FOLD, value)


def test_the_registry_matches_the_switch_that_consumes_it(armed) -> None:
    """``PER_CALL`` is load-bearing: every entry must actually move its own switch.

    This is the anti-drift pin.  Adding a name to the registry without wiring the resolver, or
    renaming a switch in the provider, fails here instead of producing a run whose arms are all
    A0.
    """
    assert set(ab.PER_CALL) == {FOLD, PROGRAMS, T1}
    armed.set_arm(FOLD, "1")
    assert hc_combine.fold_enabled() is True
    armed.set_arm(PROGRAMS, "16")
    assert mix_kernel._resolve_num_programs(32) == 16
    armed.set_arm(T1, "down")
    assert mix_kernel._resolve_t1_arm() == mix_kernel.T1_SPLITK_DOWN
    assert all(ab.PER_CALL[n].strip() for n in ab.PER_CALL), "each entry needs its reason"


# --------------------------------------------------------------------------- #
# 3. per-call lookup and the env fallback
# --------------------------------------------------------------------------- #
def test_a_switch_resolved_before_the_arm_still_sees_it_on_the_next_call(armed) -> None:
    """The whole point: ``fold_mode`` was already resolved (and cached) before the arm existed."""
    assert hc_combine.fold_mode() == "off"
    assert hc_combine._FOLD_MODE == "off", "the env value is cached, as before"
    armed.set_arm(FOLD, "1")
    assert hc_combine.fold_mode() == "on"
    assert hc_combine.fold_enabled() is True


def test_clear_arms_restores_the_env_behaviour_exactly(armed, monkeypatch) -> None:
    """With ``..._FOLD=1`` in the environment, an off arm must win and clearing must restore on."""
    monkeypatch.setenv(FOLD, "1")
    hc_combine.reset_for_tests()
    assert hc_combine.fold_mode() == "on"
    armed.set_arm(FOLD, "0")
    assert hc_combine.fold_mode() == "off"
    armed.clear_arms()
    assert hc_combine.fold_mode() == "on"
    assert armed.arm(FOLD) is None


def test_clear_arms_is_idempotent_and_allowed_without_the_guard() -> None:
    ab.clear_arms()
    ab.clear_arms()
    assert ab.snapshot() == {}
    with pytest.raises(RuntimeError):
        ab.set_arm(FOLD, "1")
    assert ab.arm(FOLD) is None


def test_hc_programs_is_resolved_per_call(armed, monkeypatch) -> None:
    """The A3 arm (16 vs 32 blocks) inside one process; the env value still wins when unarmed."""
    assert mix_kernel._resolve_num_programs(32) == 32
    monkeypatch.setenv(PROGRAMS, "24")
    assert mix_kernel._ENV_NUM_PROGRAMS is None, "frozen at import; the env change is not seen"
    armed.set_arm(PROGRAMS, "16")
    assert mix_kernel._resolve_num_programs(24) == 16
    armed.clear_arms()
    assert mix_kernel._resolve_num_programs(24) == 24, "back to the caller's argument"


def test_t1_splitk_path_selector_is_resolved_per_call(armed) -> None:
    assert mix_kernel._resolve_t1_arm() == 0
    for word, bits in (("down", 1), ("up", 2), ("1", 3), ("off", 0)):
        armed.set_arm(T1, word)
        assert mix_kernel._resolve_t1_arm() == bits
    armed.clear_arms()
    assert mix_kernel._resolve_t1_arm() == 0


def test_a_bad_arm_value_falls_back_to_the_frozen_value_and_is_counted(armed) -> None:
    """A typo in an arm table must not silently become A0, and must be visible in the dump."""
    armed.set_arm(T1, "split-k")
    assert mix_kernel._resolve_t1_arm() == 0, "frozen env value (the incumbent)"
    assert mix_kernel.metrics()["t1_splitk_bad_override"] == 1
    armed.set_arm(PROGRAMS, "sixteen")
    assert mix_kernel._resolve_num_programs(32) == 32
    assert mix_kernel.metrics()["programs_bad_override"] == 1


def test_a_bad_fold_arm_falls_back_to_the_frozen_value(armed, monkeypatch) -> None:
    monkeypatch.setenv(FOLD, "1")
    hc_combine.reset_for_tests()
    armed.set_arm(FOLD, "yes-please")
    assert hc_combine.fold_mode() == "on", "the frozen env value, not a silent flip"
    assert hc_combine.metrics()["fold_bad_mode"] == 1


# --------------------------------------------------------------------------- #
# 4. the audit tag
# --------------------------------------------------------------------------- #
def test_the_tag_is_logged_once_per_round(armed, caplog) -> None:
    armed.set_arm(FOLD, "1")
    with caplog.at_level(logging.INFO, logger="tileinfer.providers.ab_override"):
        for _ in range(81):  # one decode step, plus the graph capture
            assert hc_combine.fold_enabled() is True
    tags = _tags(caplog)
    assert tags == ["[ab] TILEINFER_QWEN4_HC_COMBINE_FOLD=1"]


def test_the_tag_appears_again_in_the_next_round(armed, caplog) -> None:
    with caplog.at_level(logging.INFO, logger="tileinfer.providers.ab_override"):
        armed.set_arm(FOLD, "1")
        assert hc_combine.fold_enabled() is True
        armed.set_arm(FOLD, "0")
        assert hc_combine.fold_enabled() is False
    assert _tags(caplog) == [
        "[ab] TILEINFER_QWEN4_HC_COMBINE_FOLD=1",
        "[ab] TILEINFER_QWEN4_HC_COMBINE_FOLD=0",
    ]


def test_the_tag_is_not_emitted_without_an_arm(caplog) -> None:
    with caplog.at_level(logging.INFO, logger="tileinfer.providers.ab_override"):
        for _ in range(5):
            hc_combine.fold_mode()
        mix_kernel._resolve_t1_arm()
    assert _tags(caplog) == []


def test_set_arm_alone_logs_no_consumption_tag(armed, caplog) -> None:
    """A dump that only shows ``set_arm`` calls has *no* tag: the arm was never consumed."""
    with caplog.at_level(logging.INFO, logger="tileinfer.providers.ab_override"):
        armed.set_arm(T1, "down")
        armed.set_arm(PROGRAMS, "16")
    assert _tags(caplog) == []
    with caplog.at_level(logging.INFO, logger="tileinfer.providers.ab_override"):
        mix_kernel._resolve_t1_arm()
    assert len(_tags(caplog)) == 1


# --------------------------------------------------------------------------- #
# 5. thread-safety (two arms, two threads, one lock)
# --------------------------------------------------------------------------- #
def test_two_threads_flipping_separate_arms(armed) -> None:
    errors: list = []
    seen: list = []

    def worker(name: str, values: list) -> None:
        try:
            for value in values:
                armed.set_arm(name, value)
                got = armed.arm(name)
                if got != value:
                    errors.append(f"{name}: expected {value!r}, read {got!r}")
                seen.append(got)
        except BaseException as exc:  # noqa: BLE001 - surfaced through ``errors``
            errors.append(exc)

    threads = [
        threading.Thread(target=worker, args=(FOLD, ["1", "0"] * 40)),
        threading.Thread(target=worker, args=(PROGRAMS, ["16", "32"] * 40)),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert not errors, errors[:3]
    assert len(seen) == 160
    assert set(armed.snapshot()) == {FOLD, PROGRAMS}, "both arms survived the other's writes"


def test_the_snapshot_is_a_copy(armed) -> None:
    armed.set_arm(FOLD, "1")
    snap = armed.snapshot()
    snap.clear()
    assert armed.arm(FOLD) == "1"


# --------------------------------------------------------------------------- #
# 6. end to end: the fold flips inside one process
# --------------------------------------------------------------------------- #
def _tensors(rows: int = 1):
    gen = torch.Generator().manual_seed(11)
    return (
        torch.randn((rows, D), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, H), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, HC), dtype=torch.bfloat16, generator=gen),
    )


def _ready(monkeypatch):
    """A ``serve`` that reaches the kernel on CPU, recording each standalone launch."""
    seen = {"launch": 0}

    def fake_launch(residual, block_output, injection, p, out=None):
        seen["launch"] += 1
        return out if out is not None else residual.new_empty(residual.shape)

    monkeypatch.setattr(hc_combine, "launch", fake_launch)
    monkeypatch.setattr(hc_combine, "available", lambda: (True, "ok"))
    monkeypatch.setattr(hc_combine, "_on_npu", lambda t: True)
    monkeypatch.setattr(hc_combine, "_is_capturing", lambda: False)
    hc_combine.configure("ours")
    hc_combine.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    hc_combine._PROBED = True
    hc_combine._CAPTURE_SAFE = True
    hc_combine.set_fold_for_tests("off")
    return seen


def test_hc_combine_serve_takes_the_folded_branch_when_the_arm_is_set(armed, monkeypatch) -> None:
    """The required end-to-end case: unfolded first, folded after the arm, unfolded after clear.

    No restart, no re-import: the only thing that changes is ``ab_override.arm``, which is what
    the 154-minute protocol could not do (runbook §9 item 5).
    """
    seen = _ready(monkeypatch)

    hc_combine.serve(*_tensors(), HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 1, "round A0: the standalone combine launched"
    assert hc_combine.pending() is None

    armed.set_arm(FOLD, "1")
    out = hc_combine.serve(*_tensors(), HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 1, "round A2: the launch disappeared"
    assert hc_combine.pending() is not None and hc_combine.pending()["out"] is out
    assert hc_combine.metrics()["fold_calls"] == 1
    hc_combine.clear_pending()

    armed.clear_arms()
    hc_combine.serve(*_tensors(), HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 2, "round A0 again: the arm is gone and the launch is back"
    assert hc_combine.pending() is None


def test_the_fold_switch_is_not_overridable_at_t_other_than_one(armed, monkeypatch) -> None:
    """The band is structural: an arm cannot widen it (``fold_rejected_band`` still counts)."""
    seen = _ready(monkeypatch)
    armed.set_arm(FOLD, "1")
    hc_combine.serve(*_tensors(8), HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 1
    assert hc_combine.metrics()["fold_rejected_band"] == 1


# --------------------------------------------------------------------------- #
# 7. byte-identical defaults, proved in subprocesses
# --------------------------------------------------------------------------- #
#: Resolves every wired switch over a matrix of environment values and prints JSON.  ``argv[1]``
#: is ``with`` (import ``ab_override``) or ``without`` (do not); the guard block is computed with
#: ``TILEINFER_AB_OVERRIDE=1`` and **no arm set**, which must be indistinguishable from unset.
_PROBE = textwrap.dedent(
    """
    import json, os, sys

    with_override = sys.argv[1] == "with"
    if with_override:
        from tileinfer.providers import ab_override as ab  # noqa: F401

    from tileinfer.providers.capability import hc_combine
    from tileinfer.providers.capability import hc_mix

    CASES = [None, "", "0", "1", "16", "on", "true", "down", "bogus"]
    NAMES = {
        "fold": "TILEINFER_QWEN4_HC_COMBINE_FOLD",
        "programs": "TILEINFER_HC_PROGRAMS",
        "t1": "TILEINFER_QWEN4_HC_T1_SPLITK",
    }


    def block():
        out = {}
        for key, name in NAMES.items():
            values = {}
            for case in CASES:
                if case is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = case
                hc_combine.reset_for_tests()          # re-resolve the lazy fold cache
                hc_mix.reset_counters()
                values[repr(case)] = {
                    "fold_mode": hc_combine.fold_mode(),
                    "fold_enabled": hc_combine.fold_enabled(),
                    "fold_metrics": hc_combine.metrics()["fold"]["mode"],
                    "env_programs": hc_mix._env_programs(),
                    "env_t1": hc_mix._env_t1_splitk(),
                    "num_programs": hc_mix._resolve_num_programs(32),
                    "t1_arm": hc_mix._resolve_t1_arm(),
                }
            out[key] = values
        return out


    plain = block()
    os.environ["TILEINFER_AB_OVERRIDE"] = "1"       # guard on, but no arm is ever set
    guarded = block()
    print(json.dumps({"plain": plain, "guarded": guarded}, sort_keys=True))
    """
)


def _probe(which: str) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TILEINFER_")}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE, which],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=300, check=False,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def test_default_resolution_is_byte_identical_with_and_without_the_module() -> None:
    """The proof that importing ``ab_override`` cannot move a default: same bytes, both ways.

    Seven env values x three switches, resolved in a process that imported the module and in one
    that did not; then a second block with the guard **on** and no arm set.  All four must agree
    exactly -- that is "byte-identical", not "close enough".
    """
    without = _probe("without")
    with_ = _probe("with")
    assert with_["plain"] == without["plain"]
    assert with_["guarded"] == without["plain"], "guard on with no arm must be a no-op"
    assert without["guarded"] == without["plain"]
    # and the matrix is not vacuous: the env really does move the resolved values
    folds = without["plain"]["fold"]
    assert folds["'1'"]["fold_mode"] == "on" and folds["'0'"]["fold_mode"] == "off"
    assert folds["'bogus'"]["fold_mode"] == "off"
    assert folds["'bogus'"]["fold_metrics"] == "off"
    assert without["plain"]["programs"]["'16'"]["env_programs"] == 16
    assert without["plain"]["programs"]["'16'"]["num_programs"] == 32
    assert without["plain"]["t1"]["'down'"]["env_t1"] == 1
    assert without["plain"]["t1"]["'down'"]["t1_arm"] == 0


def test_the_module_is_inert_in_a_process_with_no_guard() -> None:
    """A production process: import it, ask for an arm, get ``None`` -- and the defaults hold."""
    script = textwrap.dedent(
        """
        from tileinfer.providers import ab_override as ab
        assert ab.arm("TILEINFER_QWEN4_HC_COMBINE_FOLD") is None
        assert ab.snapshot() == {}
        try:
            ab.set_arm("TILEINFER_QWEN4_HC_COMBINE_FOLD", "1")
        except RuntimeError:
            pass
        else:
            raise SystemExit("set_arm succeeded without the guard")
        from tileinfer.providers.capability import hc_combine
        assert hc_combine.fold_mode() == "off"
        print("inert")
        """
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("TILEINFER_")}
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=300, check=False)
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip() == "inert"
