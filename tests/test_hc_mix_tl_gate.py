"""CPU-only contract tests for the TileLang ``hc_mix`` gate (default OFF) and its bucket table.

No device: these pin the two properties that make the port safe to land before it is proven --

1. ``TILEINFER_QWEN4_HC_TL`` is **off by default** and an unparseable value keeps it off, so
   importing the module cannot change what the served path runs;
2. the compiled kernel is a function of a **band**, not of ``T`` (``cfg_for`` returns the same
   ``Cfg`` for every token count in a band), which is the whole compile-once claim.

The barrier-era invariants this file used to pin (``grid <= 28``, ``grid == nks == ncb``, one
fused kernel) are gone on purpose: the rewrite has no barrier, so nothing forces every phase into
28 blocks.  The per-phase grids are pinned in ``tests/test_hc_mix_tl_phases.py``; the numerics
need a device and live in ``/home/userlist/zxs/hc_mix_tl_validate.py`` (see
``docs/topics/hc_chain.md``).
"""

from __future__ import annotations

import ast
import importlib
import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "tileinfer" / "providers" / "capability" / "hc_mix.py"


def _reload_with(monkeypatch, value):
    """Re-read the env gate at import time, the way a process does."""
    monkeypatch.delenv("TILEINFER_QWEN4_HC_TL", raising=False)
    if value is not None:
        monkeypatch.setenv("TILEINFER_QWEN4_HC_TL", value)
    import tileinfer.providers.capability.hc_mix as m

    return importlib.reload(m)


@pytest.fixture(scope="module", autouse=True)
def _leave_the_gate_off_for_the_next_module():
    """Reload ``hc_mix`` with the gate unset when this module is done.

    ``_reload_with`` replaces the module's globals in place; the parametrised cases end on
    ``"01"`` (gate **on**), and ``test_gate_is_frozen_at_import`` reloads once more while its
    monkeypatched env still says ``"1"``.  Without this teardown every later test module sees a
    module-level ``_ENV_HC_TL == 1`` and ``hc_mix`` takes the TileLang dispatch -- which is how
    ``test_qwen4_hc_combine_fuse.py`` failed only when the whole suite ran together (2026-12-11
    14:4x).  It is a test-isolation leak, not a product defect; the fix belongs here, in the
    module that does the reloading.
    """
    yield
    os.environ.pop("TILEINFER_QWEN4_HC_TL", None)
    import tileinfer.providers.capability.hc_mix as m

    importlib.reload(m)
    assert m._ENV_HC_TL == 0


@pytest.mark.parametrize("value,expected", [
    (None, 0), ("", 0), ("0", 0), ("1", 1), ("2", 1),
    # int() tolerates surrounding whitespace, so " 1" is on; a word is not a number and any
    # unparseable value keeps the shipped default (off) instead of guessing.
    ("true", 0), ("on", 0), (" 1", 1), ("01", 1),
])
def test_gate_default_off(monkeypatch, value, expected):
    m = _reload_with(monkeypatch, value)
    assert m._ENV_HC_TL == expected, (
        f"TILEINFER_QWEN4_HC_TL={value!r} gave {m._ENV_HC_TL}, expected {expected}")


def test_gate_is_frozen_at_import(monkeypatch):
    m = _reload_with(monkeypatch, None)
    assert m._ENV_HC_TL == 0
    monkeypatch.setenv("TILEINFER_QWEN4_HC_TL", "1")
    assert m._ENV_HC_TL == 0, "the gate must not be re-read per call (graph capture)"
    importlib.reload(m)


def test_dispatch_is_behind_the_gate_and_the_min_t_carve_out():
    """``hc_mix`` must reach the TileLang dispatch only for ``_ENV_HC_TL`` **and** ``t >= MIN_T``.

    Two guards, one call: the env gate (default off) and the T=1 carve-out (the Triton vector
    path, whose reduction tree the dot-path port cannot reproduce).  Pinned structurally here
    and behaviourally by the two routing tests below.
    """
    tree = ast.parse(SRC.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "hc_mix")
    calls = [c for c in ast.walk(fn) if isinstance(c, ast.Call)
             and "_hc_mix_tl_dispatch" in ast.unparse(c)]
    assert len(calls) == 1, f"expected exactly one dispatch call, got {len(calls)}"
    guards = {ast.unparse(n.test) for n in ast.walk(fn) if isinstance(n, ast.If)
              and any(c is calls[0] for c in ast.walk(n))}
    assert "_ENV_HC_TL" in guards, f"the dispatch is not behind the env gate: {guards}"
    assert any("MIN_T" in g for g in guards), (
        f"the dispatch is not behind the T=1 carve-out: {guards}")
    assert any("_tl.MIN_T" in g or "MIN_T" in g for g in guards)


def test_bucket_table_is_t_independent():
    from tileinfer.providers.capability import hc_mix_tl as tl

    assert tl.cfg_for(1) == tl.cfg_for(16), "T<=16 must share one compiled kernel"
    assert tl.cfg_for(17) == tl.cfg_for(31), "17..31 share the bm=16 band"
    assert tl.cfg_for(32) == tl.cfg_for(127), "32..127 share the bm=32 split-K band"
    assert tl.cfg_for(128) == tl.cfg_for(1535), "128..1535 share the KS=1 band"
    assert tl.cfg_for(31) != tl.cfg_for(32) and tl.cfg_for(127) != tl.cfg_for(128)
    assert tl.cfg_for(8).bm == 16 and tl.cfg_for(64).bm == 32


def test_cfg_invariants_hold_for_every_band():
    from tileinfer.providers.capability import hc_mix_tl as tl

    for t in (1, 8, 16, 17, 64, 128, 640, 1024, 2688, 3840):
        cfg = tl.cfg_for(t)
        # the split-K width is the incumbent's, and its partials must tile D while keeping each
        # program inside one norm stream
        assert cfg.nks in (1, 8)
        assert tl.D % cfg.nks == 0
        kchunk = tl.D // cfg.nks
        assert kchunk % cfg.bk == 0
        assert kchunk % tl.H == 0 or tl.H % kchunk == 0
        assert cfg.bm % 16 == 0 and cfg.bt % 16 == 0 and cfg.bm % 2 == 0
        assert tl.H % cfg.cb == 0 and tl.RANK % tl.RC == 0
        assert cfg.l_blocks >= 1
        assert set(cfg.grids(t)) == set(cfg.names)


def test_cfg_rejects_nonsense():
    from tileinfer.providers.capability import hc_mix_tl as tl

    with pytest.raises(ValueError):
        tl.cfg_for(0)
    with pytest.raises(TypeError):
        tl.cfg_for(8, nq=8)          # the barrier-era knob is not part of the new table


def test_module_imports_without_a_device():
    from tileinfer.providers.capability import hc_mix_tl as tl

    assert isinstance(tl.available(), bool)
    assert isinstance(tl.unavailable_reason(), str)
    assert tl.HC == 4 and tl.H == 2048 and tl.RANK == 256 and tl.D == 8192

# --------------------------------------------------------------------------- T=1 dispatch
class _KernelLog:
    """Stand-in for a triton kernel: records ``(name, "grid")`` on subscript, ``(name, "call")``
    on invocation.  Enough to prove *which* arm ran without a device."""

    def __init__(self, log, name):
        self._log, self._name = log, name

    def __getitem__(self, grid):
        self._log.append((self._name, "grid"))

        def _call(*a, **k):
            self._log.append((self._name, "call"))

        return _call


def _arms(monkeypatch, log):
    import tileinfer.providers.capability.hc_mix as m

    monkeypatch.setattr(m, "_ENV_HC_TL", 1)
    monkeypatch.setattr(m, "_hc_mix_tl_dispatch",
                        lambda *a, **k: (log.append(("tilelang", "call")), (None, None))[1])
    monkeypatch.setattr(m, "_hc_down_kernel", _KernelLog(log, "triton_down"))
    monkeypatch.setattr(m, "_hc_up_kernel", _KernelLog(log, "triton_up"))
    return m


def _mix_kwargs(m, t):
    """CPU tensors with the production shapes/dtypes -- enough for the host-side routing."""
    import torch

    return dict(x=torch.zeros((t, m.D), dtype=torch.bfloat16),
                down=torch.zeros((m.RANK, m.D), dtype=torch.bfloat16),
                up=torch.zeros((m.D, m.RANK), dtype=torch.bfloat16),
                gamma=torch.zeros((m.D,), dtype=torch.float32),
                gate=torch.zeros((m.HC, m.D), dtype=torch.bfloat16))


def test_t1_never_enters_the_tilelang_dot_path(monkeypatch):
    """``T=1`` must stay on the Triton **vector** path even with the gate on.

    ``hc_mix_tl`` is a faithful port of the *dot* path (``if t >= 2``); the per-token vector
    path reduces the 8192-deep contraction with ``tl.sum`` instead of a cube MMA, so its bits
    cannot be reproduced by construction.  ``hc_mix_tl.MIN_T`` is that decision; this test is
    the enforcement.
    """
    from tileinfer.providers.capability import hc_mix_tl as tl

    assert tl.MIN_T == 2, "the T=1 carve-out is the contract, not an accident"
    log = []
    m = _arms(monkeypatch, log)
    m.hc_mix(**_mix_kwargs(m, 1))
    names = [n for n, _ in log]
    assert "tilelang" not in names, f"T=1 reached the TileLang carrier: {log}"
    assert "triton_down" in names and "triton_up" in names, f"vector path not taken: {log}"


def test_t2_and_up_go_to_the_tilelang_carrier(monkeypatch):
    log = []
    m = _arms(monkeypatch, log)
    for t in (2, 8, 16, 128):
        log.clear()
        m.hc_mix(**_mix_kwargs(m, t))
        assert log == [("tilelang", "call")], f"T={t} did not go straight to TileLang: {log}"


def test_min_t_is_exported_and_documented():
    from tileinfer.providers.capability import hc_mix_tl as tl

    assert isinstance(tl.MIN_T, int) and tl.MIN_T >= 1
    assert "MIN_T" in tl.__all__
    assert tl.__doc__ and "MIN_T" in tl.__doc__
