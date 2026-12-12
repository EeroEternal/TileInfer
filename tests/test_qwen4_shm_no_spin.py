"""CPU tests for the reader-side SHM no-spin hook (``TILEINFER_QWEN4_SHM_NO_SPIN``).

The failure this hook exists for is invisible from outside: a worker whose RPC read busy-polls
in ``SpinCondition.wait`` holds the GIL for the whole inter-step gap, starving the same
process's async-output thread.  Nothing crashes, no token changes - only TPOT.  So the tests
here are about the *mechanism* being observable and reversible:

* default off leaves the vendor object untouched (no attribute written, no counter moving);
* on, a **reader** is constructed with ``busy_loop_s=0`` and a **writer** keeps the vendor
  path (it never calls ``wait()``; its ``busy_loop_s`` is already 0 at ``:188``);
* the branch ``wait()`` takes is the whole point, so it is asserted directly against the real
  vendor class (skipped when vLLM is not importable): the reader spins at the vendor default
  and polls - releasing the GIL - once the wrap is installed;
* a wrap that cannot be installed (missing class, moved signature, import failure) is
  fail-open: reported as ``installed=False``, and the vendor class is left exactly as it was;
* every env switch that can change the outcome is listed and pinned, including the rollback
  arm winning over the enable switch and ``TILEINFER_V3=0`` skipping the whole pass.
"""

from __future__ import annotations

import importlib
import sys
import types

import pytest

from tileinfer.bridge import compat_hooks, selfreport
from tileinfer.bridge import qwen4_shm_no_spin as hook

MODULE = hook.MODULE


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """No ambient switch, and the vendor ``__init__`` restored after every test."""
    monkeypatch.delenv(hook.ENV, raising=False)
    monkeypatch.delenv(hook.DISABLE_ENV, raising=False)
    monkeypatch.delenv(hook.BRIDGE_ENV, raising=False)
    monkeypatch.delenv(hook.SPINLOOP_ENV, raising=False)
    hook.reset_for_tests()
    yield
    hook.reset_for_tests()


# --------------------------------------------------------------------------- #
# a stand-in vendor module: the hook must work without vLLM installed
# --------------------------------------------------------------------------- #
class _StubSpinCondition:
    """Records the arguments the wrapper handed to the vendor constructor."""

    def __init__(self, is_reader, context, notify_address, busy_loop_s=1):
        self.is_reader = bool(is_reader)
        self.busy_loop_s = busy_loop_s
        self.kwargs = {"busy_loop_s": busy_loop_s}


def _stub_module(monkeypatch, cls=None, spinloop_ext=False):
    mod = types.ModuleType(MODULE)
    mod.SpinCondition = cls or _StubSpinCondition
    mod.SPINLOOP_EXT_ENABLED = spinloop_ext
    monkeypatch.setitem(sys.modules, MODULE, mod)
    return mod


def _reader(cls, **kwargs):
    return cls(True, object(), "ipc:///tmp/tileinfer-test-unused", **kwargs)


def _writer(cls, **kwargs):
    return cls(False, object(), "ipc:///tmp/tileinfer-test-unused", **kwargs)


# --------------------------------------------------------------------------- #
# 1. default off: no patch at all
# --------------------------------------------------------------------------- #
def test_default_off_installs_nothing_and_leaves_the_vendor_class_alone(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    original = mod.SpinCondition.__init__

    state = hook.install()

    assert state["installed"] is False
    assert mod.SpinCondition.__init__ is original, "default-off must not even wrap"
    assert "disabled by default" in state["reason"]
    # and the object still carries the vendor default
    assert _reader(mod.SpinCondition).busy_loop_s == 1


def test_zero_is_off_too_so_the_baseline_arm_is_the_vendor_path(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    original = mod.SpinCondition.__init__
    for raw in ("0", "0.0", "false", "off", "", "nonsense", "-1", "nan"):
        monkeypatch.setenv(hook.ENV, raw)
        state = hook.install()
        assert state["installed"] is False, raw
        assert mod.SpinCondition.__init__ is original, raw


# --------------------------------------------------------------------------- #
# 2. on: readers get busy_loop_s=0, writers are not touched
# --------------------------------------------------------------------------- #
def test_enabled_injects_zero_for_readers_only(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")

    state = hook.install()
    assert state["installed"] is True
    assert state["busy_loop_s"] == 0.0

    reader = _reader(mod.SpinCondition)
    writer = _writer(mod.SpinCondition)

    assert reader.busy_loop_s == 0.0, "the reader must not spin for the vendor's 1 s"
    assert writer.busy_loop_s == 1, "writer behaviour must be unchanged"
    state = hook.state()
    assert state["readers"] == 1 and state["writers"] == 1
    assert state["busy_loop_s_seen"] == 0.0


def test_explicit_busy_loop_s_from_the_caller_wins(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")
    hook.install()

    assert _reader(mod.SpinCondition, busy_loop_s=0.25).busy_loop_s == 0.25
    positional = mod.SpinCondition(True, object(), "ipc:///tmp/x", 0.5)
    assert positional.busy_loop_s == 0.5


def test_a_float_value_sets_the_window(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "0.0002")
    assert hook.install()["busy_loop_s"] == pytest.approx(0.0002)
    assert _reader(mod.SpinCondition).busy_loop_s == pytest.approx(0.0002)


def test_a_value_above_the_vendor_default_is_clamped(monkeypatch) -> None:
    """A larger window can only make the stall worse, so it is not a supported setting."""
    monkeypatch.setenv(hook.ENV, "30")
    assert hook.install()["busy_loop_s"] == 1.0


def test_install_is_idempotent(monkeypatch) -> None:
    """Two install passes (install() + apply_plan()) must not stack wrappers."""
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")
    hook.install()
    wrapped = mod.SpinCondition.__init__

    second = hook.install()

    assert second["installed"] is True
    assert mod.SpinCondition.__init__ is wrapped
    assert _reader(mod.SpinCondition).busy_loop_s == 0.0


# --------------------------------------------------------------------------- #
# 3. fail-open: a wrap that cannot be installed never blocks a start
# --------------------------------------------------------------------------- #
def test_fail_open_when_the_vendor_module_is_missing(monkeypatch, caplog) -> None:
    monkeypatch.setitem(sys.modules, MODULE, None)  # import -> ImportError
    monkeypatch.setenv(hook.ENV, "1")

    state = hook.install()  # must not raise

    assert state["installed"] is False
    assert "not installed" in state["reason"]
    assert "vendor busy_loop_s=1 kept" in state["reason"]
    assert any("not installed" in r.getMessage() for r in caplog.records)


def test_fail_open_when_the_signature_moved(monkeypatch) -> None:
    """A renamed parameter means the injection cannot be proven, so nothing is patched."""

    class _Renamed:
        def __init__(self, is_reader, context, notify_address, spin_s=1):
            self.busy_loop_s = spin_s

    mod = _stub_module(monkeypatch, cls=_Renamed)
    original = mod.SpinCondition.__init__
    monkeypatch.setenv(hook.ENV, "1")

    state = hook.install()

    assert state["installed"] is False
    assert "no is_reader/busy_loop_s" in state["reason"]
    assert mod.SpinCondition.__init__ is original


def test_fail_open_when_the_class_is_gone(monkeypatch) -> None:
    mod = types.ModuleType(MODULE)
    mod.SPINLOOP_EXT_ENABLED = False
    monkeypatch.setitem(sys.modules, MODULE, mod)
    monkeypatch.setenv(hook.ENV, "1")

    state = hook.install()

    assert state["installed"] is False
    assert "SpinCondition" in state["reason"]


def test_the_wrapper_never_breaks_a_construction_that_raises(monkeypatch) -> None:
    class _Boom:
        def __init__(self, is_reader, context, notify_address, busy_loop_s=1):
            raise RuntimeError("vendor failure")

    mod = _stub_module(monkeypatch, cls=_Boom)
    monkeypatch.setenv(hook.ENV, "1")
    hook.install()

    with pytest.raises(RuntimeError, match="vendor failure"):
        _reader(mod.SpinCondition)
    # a failed construction must not be counted as a wrapped reader
    assert hook.state()["readers"] == 0


# --------------------------------------------------------------------------- #
# 4. the switches that can change the outcome, and which one wins
# --------------------------------------------------------------------------- #
def test_every_switch_that_can_change_the_outcome_is_declared() -> None:
    assert hook.SWITCHES == (
        "TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN",
        "TILEINFER_V3",
        "TILEINFER_QWEN4_SHM_NO_SPIN",
        "VLLM_USE_SPINLOOP_EXT",
    )
    assert set(hook.SWITCHES) == set(hook.state()["switches"])


def test_the_rollback_arm_wins_over_the_enable_switch(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    original = mod.SpinCondition.__init__
    monkeypatch.setenv(hook.ENV, "1")
    monkeypatch.setenv(hook.DISABLE_ENV, "1")

    state = hook.install()

    assert state["installed"] is False
    assert "rollback" in state["reason"]
    assert mod.SpinCondition.__init__ is original


def test_bridge_master_switch_skips_the_bringup_pass(monkeypatch) -> None:
    """``TILEINFER_V3=0`` returns before any hook: the hook must then say "not installed"."""
    from tileinfer.bridge import install as install_mod

    monkeypatch.setenv(hook.ENV, "1")
    monkeypatch.setenv(hook.BRIDGE_ENV, "0")
    monkeypatch.setattr(install_mod, "_INSTALLED", False)

    assert install_mod.install() is False
    assert hook.state()["installed"] is False


def test_spinloop_ext_is_reported_not_touched(monkeypatch) -> None:
    """``VLLM_USE_SPINLOOP_EXT`` is the vendor's C spin; we must not disable or hide it."""
    _stub_module(monkeypatch, spinloop_ext=True)
    monkeypatch.setenv(hook.ENV, "1")
    monkeypatch.setenv(hook.SPINLOOP_ENV, "1")

    state = hook.install()

    assert state["installed"] is True
    assert state["spinloop_ext"] is True
    assert "still spins in C" in state["reason"]


# --------------------------------------------------------------------------- #
# 5. the registry + the one-line self-report
# --------------------------------------------------------------------------- #
def test_the_hook_is_declared_and_reachable_from_the_bringup_pass() -> None:
    assert "qwen4_shm_no_spin" in compat_hooks.HOOKS
    assert "qwen4_shm_no_spin" in compat_hooks.BRINGUP_HOOKS
    declared = compat_hooks.HOOKS["qwen4_shm_no_spin"]
    assert declared.disable_env == hook.DISABLE_ENV
    assert declared.installer == "tileinfer.bridge.qwen4_shm_no_spin:install"


def test_compat_hook_installer_reports_the_inner_state(monkeypatch) -> None:
    _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")
    compat_hooks.reset_compat_hooks()

    result = compat_hooks.install_compat_hook("qwen4_shm_no_spin")

    assert result.ok and result.installed
    inner = result.extra["result"]
    assert inner["installed"] is True


def test_selfreport_names_the_feature_and_the_self_proof(monkeypatch) -> None:
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")
    hook.install()
    assert _reader(mod.SpinCondition).busy_loop_s == 0.0

    rows = selfreport.feature_states()
    row = next(r for r in rows if r["feature"] == "shm_no_spin")

    assert row["installed"] is True
    assert row["requested"] is True
    assert "readers=1" in row["reason"]
    assert "busy_loop_s_seen=0.0" in row["reason"]


# --------------------------------------------------------------------------- #
# 6. against the real vendor class: default spins, installed polls
# --------------------------------------------------------------------------- #
def _real_module():
    try:
        return importlib.import_module(MODULE)
    except Exception:  # noqa: BLE001 - a CPU box without vLLM is a skip, not a failure
        pytest.skip("vllm is not importable")


def test_vendor_default_is_the_one_second_spin_window() -> None:
    """The root cause, pinned: the reader default really is 1 s (shm_broadcast.py:144)."""
    import inspect

    mod = _real_module()
    default = inspect.signature(mod.SpinCondition.__init__).parameters["busy_loop_s"].default
    assert default == 1


class _FakePoller:
    def __init__(self):
        self.calls = []

    def poll(self, timeout=None):
        self.calls.append(timeout)
        return {}


def test_wait_takes_the_spinning_branch_at_the_default_and_polls_when_installed(
    monkeypatch,
) -> None:
    """The mechanism itself: ``sched_yield`` loop -> blocking ``poll`` (releases the GIL)."""
    import zmq

    mod = _real_module()
    yields: list[float] = []
    monkeypatch.setattr(mod, "sched_yield", lambda: yields.append(1.0))

    context = zmq.Context()
    sockets = []
    try:
        # vendor default: a read microseconds ago is inside the 1 s window -> spin
        vendor = mod.SpinCondition(
            is_reader=True, context=context, notify_address="ipc:///tmp/tileinfer-test-notify"
        )
        sockets += [vendor.local_notify_socket, vendor.read_cancel_socket,
                    vendor.write_cancel_socket]
        assert vendor.busy_loop_s == 1
        vendor.poller = _FakePoller()
        vendor.wait(timeout_ms=5)
        assert yields == [1.0], "the vendor default must spin (this is the bug)"
        assert vendor.poller.calls == []

        # installed: the same reader polls instead of spinning
        hook.reset_for_tests()
        monkeypatch.setenv(hook.ENV, "1")
        assert hook.install()["installed"] is True
        reader = mod.SpinCondition(
            is_reader=True, context=context, notify_address="ipc:///tmp/tileinfer-test-notify"
        )
        sockets += [reader.local_notify_socket, reader.read_cancel_socket,
                    reader.write_cancel_socket]
        assert reader.busy_loop_s == 0.0
        reader.poller = _FakePoller()
        yields.clear()
        reader.wait(timeout_ms=5)
        assert yields == [], "busy_loop_s=0 must not spin"
        assert reader.poller.calls == [5], "the wait must go through the zmq poller"

        # and the writer is untouched: still 0 (forced by the vendor), never polled
        writer = mod.SpinCondition(
            is_reader=False, context=context, notify_address="ipc:///tmp/tileinfer-test-notify"
        )
        sockets.append(writer.local_notify_socket)
        assert writer.busy_loop_s == 0
        assert not hasattr(writer, "poller") or writer.poller is None
    finally:
        for socket in sockets:
            try:
                socket.close(linger=0)
            except Exception:  # noqa: BLE001 - cleanup only
                pass
        try:
            context.destroy(linger=0)
        except Exception:  # noqa: BLE001 - cleanup only
            pass


def test_the_first_reader_is_announced_on_stderr(monkeypatch, capsys) -> None:
    """The worker's only visible proof that the wrap was early enough: a reader was built."""
    mod = _stub_module(monkeypatch)
    monkeypatch.setenv(hook.ENV, "1")
    hook.install()

    _reader(mod.SpinCondition)
    _reader(mod.SpinCondition)  # announced once, not per construction

    err = capsys.readouterr().err
    assert err.count("shm_no_spin first reader busy_loop_s=0.0") == 1
    assert "pid=" in err
