"""The generic phase timer: host accounting, step counters, reset and JSON shape."""

from __future__ import annotations

import json

from tileinfer.observ import phase


def test_host_phase_and_step_counters_are_aggregated(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(phase, "_HOST_ON", True)
    monkeypatch.setattr(phase, "_DEVICE_ON", False)
    phase.reset()

    with phase.timed("unit.work"):
        pass
    with phase.phase("unit.host"):
        pass
    phase.count_step("decode")
    phase.count_step("decode")
    phase.count_step("prefill")

    snap = phase.report()
    assert snap["host"]["unit.work"]["calls"] == 1
    assert snap["host"]["unit.host"]["calls"] == 1
    assert snap["steps"] == {"decode": 2, "prefill": 1}
    assert snap["device"] == {}

    target = tmp_path / "phase.json"
    phase.configure(str(target))
    assert phase.dump(force=True) == str(target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["steps"]["decode"] == 2
    assert data["host"]["unit.work"]["total_ms"] >= 0.0


def test_reset_clears_the_window(monkeypatch) -> None:
    monkeypatch.setattr(phase, "_HOST_ON", True)
    monkeypatch.setattr(phase, "_DEVICE_ON", False)
    phase.reset()
    phase.record("unit.work", 0.01)
    phase.count_step("decode")
    phase.reset()

    snap = phase.report()
    assert snap["host"] == {}
    assert snap["steps"] == {"decode": 0, "prefill": 0}


def test_timed_fn_is_a_noop_when_disabled(monkeypatch) -> None:
    monkeypatch.setattr(phase, "_HOST_ON", False)
    monkeypatch.setattr(phase, "_DEVICE_ON", False)
    phase.reset()

    calls = []

    @phase.timed_fn("unit.disabled")
    def work(value):
        calls.append(value)
        return value + 1

    assert work(1) == 2
    assert calls == [1]
    assert phase.report()["host"] == {}
