"""The generic operator wrapper must cover both vLLM dispatch bases without naming a model."""

from __future__ import annotations

from tileinfer.observ import opprofile


class FakeCustomOp:
    def __init__(self) -> None:
        self.calls = 0

    def forward(self, value: int) -> int:
        self.calls += 1
        return value + 1


class FakePluggable:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, value: int) -> int:
        self.calls += 1
        return value + 2


def test_install_wraps_both_bases_and_is_idempotent(monkeypatch):
    monkeypatch.setattr(opprofile.phase, "enabled", lambda: True)
    monkeypatch.setattr(opprofile.phase, "device_enabled", lambda: False)

    assert opprofile._install_custom_op(FakeCustomOp) == "bound"
    assert opprofile._install_custom_op(FakeCustomOp) == "already"
    assert opprofile._install_pluggable(FakePluggable) == "bound"
    assert opprofile._install_pluggable(FakePluggable) == "already"

    assert FakeCustomOp().forward(1) == 2
    assert FakePluggable()(1) == 3


def test_install_requires_phase(monkeypatch):
    monkeypatch.setenv("TILEINFER_OP_TIMING", "1")
    monkeypatch.setattr(opprofile.phase, "enabled", lambda: False)
    monkeypatch.setattr(opprofile.phase, "device_enabled", lambda: False)
    result = opprofile.install()
    assert result["ok"] is False
    assert "phase" in result["failed"]


class FakeModuleBase:
    def __call__(self, value: int) -> int:
        return value + 3


def test_modules_wrapper_skips_custom_bases(monkeypatch):
    monkeypatch.setattr(opprofile.phase, "enabled", lambda: True)
    monkeypatch.setattr(opprofile.phase, "device_enabled", lambda: False)
    assert opprofile._install_modules(FakeModuleBase, FakeCustomOp, FakePluggable) == "bound"
    assert opprofile._install_modules(FakeModuleBase, FakeCustomOp, FakePluggable) == "already"
    assert FakeModuleBase()(1) == 4
    assert FakeCustomOp().forward(1) == 2
