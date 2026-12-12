"""Inertness and pass-through contract of the ``TILEINFER_EXEC_DECOMP`` probe.

The probe is measurement-only: with the env var unset it must not be imported by the bridge,
and with it armed it must return/raise exactly what the wrapped function does.
"""

from __future__ import annotations

import pytest

from tileinfer.bridge import exec_decomp


def _fake() -> type:
    """A fresh class per test: ``_wrap`` mutates the class and is idempotent."""

    class Fake:
        def __init__(self) -> None:
            self.calls = []

        def execute_model(self, x):
            self.calls.append(("exec", x))
            return self.prepare_inputs(x) + 1

        def prepare_inputs(self, x):
            self.calls.append(("prep", x))
            return x * 2

        def sample_tokens(self, x):
            self.calls.append(("sample", x))
            return x + 100

        def explode(self, x):
            raise RuntimeError("boom")

    return Fake


@pytest.fixture(autouse=True)
def _no_device(monkeypatch):
    monkeypatch.setattr(exec_decomp, "_dev_ok", False)
    monkeypatch.setattr(exec_decomp._tl, "cur", None, raising=False)


def test_unset_env_is_inert(monkeypatch):
    for name in (exec_decomp.ENV, exec_decomp.DISABLE_ENV):
        monkeypatch.delenv(name, raising=False)
    assert exec_decomp.requested() is False
    st = exec_decomp.install()
    assert st["installed"] is False
    assert st["bound"] == []
    assert st["path"] == ""
    assert "unset" in st["reason"]


def test_disable_wins(monkeypatch, tmp_path):
    monkeypatch.setenv(exec_decomp.ENV, str(tmp_path))
    monkeypatch.setenv(exec_decomp.DISABLE_ENV, "1")
    assert exec_decomp.requested() is False
    st = exec_decomp.install()
    assert st["installed"] is False and "DISABLE" in st["reason"].upper()


def test_wrap_returns_and_collects():
    records = []
    cls = _fake()
    assert exec_decomp._wrap(cls, "prepare_inputs", "prep", root=False, dev=False,
                             emit=records.append)
    assert exec_decomp._wrap(cls, "execute_model", "exec", root=True, dev=False,
                             emit=records.append)
    fake = cls()
    assert fake.execute_model(4) == 9
    assert fake.calls == [("exec", 4), ("prep", 4)]
    assert len(records) == 1
    rec = records[0]
    assert rec["root"] == "exec" and rec["wall"] > 0 and rec["cpu"] > 0
    assert "prep" in rec["seg"] and rec["seg"]["prep"][0] > 0
    assert rec["dev"] == {}  # device events off


def test_second_root_is_measured_separately():
    records = []
    cls = _fake()
    exec_decomp._wrap(cls, "execute_model", "exec", root=True, dev=False, emit=records.append)
    exec_decomp._wrap(cls, "sample_tokens", "sample", root=True, dev=False,
                      emit=records.append)
    fake = cls()
    fake.execute_model(1)
    fake.sample_tokens(1)
    assert [r["root"] for r in records] == ["exec", "sample"]


def test_orphan_child_is_unmeasured():
    records = []
    cls = _fake()
    exec_decomp._wrap(cls, "prepare_inputs", "prep", root=False, dev=False,
                      emit=records.append)
    assert cls().prepare_inputs(5) == 10       # outside a root: pass-through
    assert records == []


def test_exception_is_re_raised_and_recorded():
    records = []
    cls = _fake()
    exec_decomp._wrap(cls, "explode", "explode", root=True, dev=False, emit=records.append)
    with pytest.raises(RuntimeError, match="boom"):
        cls().explode(1)
    assert len(records) == 1 and records[0]["wall"] > 0
