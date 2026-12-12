"""CPU dispatch contract for the **T=1 split-K arm** (``TILEINFER_QWEN4_HC_T1_SPLITK``).

These tests never launch a Triton kernel and never touch a device: they replace the five kernel
objects with recording stubs and pin *what the operator decides*, which is the part that can
regress silently (a wrong grid is a wrong occupancy, not a wrong answer).

Two things are proved here and nowhere else:

1. **The switch off is the incumbent, launch for launch.**  The expected tuples below were read
   off ``hc_mix.py`` at ``d98803ff`` (the revision *before* the switch existed) and are frozen in
   the test.  A change to ``pick_blocks``/``_dot_config``/the vector path that moves a grid, a
   ``constexpr`` or a flag without touching the switch fails here, which is the "byte-identical
   dispatch" half of the no-regression requirement (the numeric half is the ULP study,
   ``tools/hc_t1_splitk_ulp.py``).
2. **The switch on is the documented geometry.**  ``KS=64`` -> down grid 64 with ``HAS_GATE``
   False (the gate dot is in the stats kernel); ``n_cb=64`` -> up grid 64 with ``CB=32``; the
   reduce kernel exists only on the ``down`` bit; and a fold descriptor keeps the call on the
   vector path (counted, never silently dropped), because the split-K kernel has no prologue
   that could form the combined row.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import hc_mix as M

D, H, HC, RANK = M.D, M.H, M.HC, M.RANK


class _Kernel:
    """Records ``kernel[grid](*args, **kwargs)`` calls."""

    def __init__(self, name: str):
        self.name = name
        self.calls: list = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append({"kernel": self.name, "grid": tuple(grid), "args": args,
                               "kwargs": dict(kwargs)})
            return None

        return launch


@pytest.fixture()
def kernels(monkeypatch):
    """All five kernels the two T=1 paths can reach, as recorders."""
    names = ("_hc_down_kernel", "_hc_up_kernel", "_hc_stats_kernel", "_hc_down_dot_kernel",
             "_hc_up_dot_kernel", "_hc_up_dot_resident_kernel", "_hc_splitk_reduce_kernel")
    recs = {n: _Kernel(n) for n in names}
    for n, rec in recs.items():
        monkeypatch.setattr(M, n, rec)
    M.reset_counters()
    return recs


def _inputs(t=1, gate=True):
    torch.manual_seed(0)
    x = torch.randn((t, D), dtype=torch.bfloat16)
    down = torch.randn((RANK, D), dtype=torch.bfloat16)
    up = torch.randn((D, RANK), dtype=torch.bfloat16)
    gamma = torch.randn((D,), dtype=torch.float32)
    g = torch.randn((HC, D), dtype=torch.bfloat16) if gate else None
    return x, down, up, gamma, g


def _order(recs):
    """Launch order across kernels (the stub records are per kernel; merge by insertion is not
    possible, so the two-arm tests assert per kernel instead)."""
    return {n: [c["grid"] for c in r.calls] for n, r in recs.items() if r.calls}


# --------------------------------------------------------------------------- off = incumbent
def test_switch_off_t1_is_the_incumbent_launch_for_launch(kernels):
    """The frozen pre-change dispatch: down(n_out=32) then up(n_cb=32), nothing else."""
    x, down, up, gamma, gate = _inputs()
    out, inj = M.hc_mix(x, down, up, gamma, 1e-6, gate)

    assert tuple(out.shape) == (1, H) and tuple(inj.shape) == (1, HC)
    assert _order(kernels) == {"_hc_down_kernel": [(32,)], "_hc_up_kernel": [(32,)]}

    d = kernels["_hc_down_kernel"].calls[0]
    assert d["kwargs"] == {"n_out": 32, "BT": 1, "RB": 8, "BK": 2048, "HAS_GATE": True,
                           "NARROW": True, "EPS": 1e-6, "D_CONST": D, "HC_CONST": HC,
                           "H_CONST": H, "RANK_CONST": RANK, "FOLD": False,
                           "FOLD_INJECTION": False}
    u = kernels["_hc_up_kernel"].calls[0]
    assert u["kwargs"] == {"n_cb": 32, "BT": 1, "CB": 64, "D_CONST": D, "H_CONST": H,
                           "HC_CONST": HC, "RANK_CONST": RANK, "NARROW": True}
    assert d["args"][-1] == 1 and u["args"][-1] == 1          # T is the last positional
    assert M.metrics()["t1_splitk_calls"] == 0
    assert M.metrics()["t1_splitk_up_calls"] == 0


@pytest.mark.parametrize("t", [2, 16, 64, 128])
def test_switch_off_keeps_the_dot_path_unchanged(kernels, t):
    """``t >= 2`` must not see this change at all: same kernels, same grids, ``WRITE_XN`` False."""
    x, down, up, gamma, gate = _inputs(t=t)
    M.hc_mix(x, down, up, gamma, 1e-6, gate)

    assert "_hc_down_kernel" not in _order(kernels)
    assert "_hc_splitk_reduce_kernel" not in _order(kernels)
    bm, bk, ks, bt, cb, n_cb = M._dot_config(t)
    n_m = -(-t // bm)
    n_mb = -(-t // bt)
    n_stats = -(-t // (1 if (ks > 1 and gate is not None) else 8))   # bt_s in ``_launch_dot``
    assert _order(kernels) == {"_hc_stats_kernel": [(n_stats,)],
                              "_hc_down_dot_kernel": [(n_m * ks,)],
                              "_hc_up_dot_kernel": [(n_mb * n_cb,)]}
    st = kernels["_hc_stats_kernel"].calls[0]
    assert st["kwargs"]["WRITE_XN"] is False
    assert len(st["args"]) == 7            # x, gamma, gate, rstd, inj, xn(dummy), T


# --------------------------------------------------------------------------- on = the arm
def test_switch_all_is_stats_down_reduce_up(kernels, monkeypatch):
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", M.T1_SPLITK_DOWN | M.T1_SPLITK_UP)
    x, down, up, gamma, gate = _inputs()
    out, inj = M.hc_mix(x, down, up, gamma, 1e-6, gate)

    assert tuple(out.shape) == (1, H)
    peaks = _order(kernels)
    assert peaks == {"_hc_stats_kernel": [(1,)],
                     "_hc_down_dot_kernel": [(64,)],
                     "_hc_splitk_reduce_kernel": [(1,)],
                     "_hc_up_kernel": [(64,)]}

    st = kernels["_hc_stats_kernel"].calls[0]
    assert st["kwargs"]["WRITE_XN"] is True and st["kwargs"]["HAS_GATE"] is True
    assert st["kwargs"]["HAS_INJ"] is True and st["kwargs"]["BT_S"] == 1
    dn = kernels["_hc_down_dot_kernel"].calls[0]
    assert (dn["kwargs"]["KS"], dn["kwargs"]["BM"], dn["kwargs"]["BK"]) == (64, 16, 128)
    assert dn["kwargs"]["HAS_GATE"] is False        # the gate dot is the stats kernel's
    rd = kernels["_hc_splitk_reduce_kernel"].calls[0]
    assert (rd["kwargs"]["KS"], rd["kwargs"]["BT"]) == (64, 1)
    upc = kernels["_hc_up_kernel"].calls[0]
    assert (upc["kwargs"]["n_cb"], upc["kwargs"]["CB"]) == (64, 32)

    m = M.metrics()
    assert (m["t1_splitk_calls"], m["t1_splitk_up_calls"]) == (1, 1)
    assert m["stats_kernel_calls"] == 1
    assert m["down_launches"][-1] == {"rows": 1, "bm": 16, "blocks": 64, "tiered": False}


def test_switch_down_keeps_the_incumbent_up(kernels, monkeypatch):
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", M.T1_SPLITK_DOWN)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert kernels["_hc_up_kernel"].calls[0]["kwargs"]["n_cb"] == 32
    assert kernels["_hc_up_kernel"].calls[0]["grid"] == (32,)
    assert M.metrics()["t1_splitk_up_calls"] == 0


def test_switch_up_only_is_the_incumbent_down_with_64_channel_blocks(kernels, monkeypatch):
    """The bitwise half: no extra launch, no byte moved, only the up grid (32 -> 64)."""
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", M.T1_SPLITK_UP)
    x, down, up, gamma, gate = _inputs()
    M.hc_mix(x, down, up, gamma, 1e-6, gate)
    assert _order(kernels) == {"_hc_down_kernel": [(32,)], "_hc_up_kernel": [(64,)]}
    d = kernels["_hc_down_kernel"].calls[0]
    assert d["kwargs"]["n_out"] == 32 and d["kwargs"]["FOLD"] is False
    u = kernels["_hc_up_kernel"].calls[0]
    assert (u["kwargs"]["n_cb"], u["kwargs"]["CB"]) == (64, 32)
    assert M.metrics()["t1_splitk_calls"] == 0
    assert M.metrics()["t1_splitk_up_calls"] == 1


def test_a_fold_descriptor_pins_the_call_to_the_vector_path(kernels, monkeypatch):
    """The arms are exclusive: the split-K kernel cannot form the combined row, so the call stays
    on the vector path and is *counted* (never a silent double-count of the same bytes)."""
    monkeypatch.setattr(M, "_ENV_T1_SPLITK", M.T1_SPLITK_DOWN | M.T1_SPLITK_UP)
    x, down, up, gamma, gate = _inputs()
    fold = {"out": x,
            "residual": torch.randn((1, D), dtype=torch.bfloat16),
            "block_output": torch.randn((1, H), dtype=torch.bfloat16),
            "injection": torch.randn((1, HC), dtype=torch.bfloat16)}
    M.hc_mix(x, down, up, gamma, 1e-6, gate, fold=fold)

    peaks = _order(kernels)
    assert peaks == {"_hc_down_kernel": [(32,)], "_hc_up_kernel": [(32,)]}
    assert kernels["_hc_down_kernel"].calls[0]["kwargs"]["FOLD"] is True
    m = M.metrics()
    assert (m["t1_splitk_calls"], m["t1_splitk_up_calls"], m["t1_splitk_fold_passthrough"]) == (
        0, 0, 1)
    assert m["fold_fired"] == 1


# --------------------------------------------------------------------------- the switch
@pytest.mark.parametrize("raw,expected", [
    ("", 0), ("0", 0), ("off", 0), ("1", 3), ("on", 3), ("all", 3), ("both", 3),
    ("down", 1), ("ks", 1), ("up", 2), ("cb", 2), ("  UP  ", 2), ("nonsense", 0),
])
def test_switch_words(monkeypatch, raw, expected):
    monkeypatch.setenv(M._T1_SPLITK_OPT_IN, raw)
    assert M._env_t1_splitk() == expected


def test_switch_default_is_off(monkeypatch):
    monkeypatch.delenv(M._T1_SPLITK_OPT_IN, raising=False)
    assert M._env_t1_splitk() == 0
    assert M._ENV_T1_SPLITK == 0        # frozen at import; nothing reads the variable hot


def test_unknown_value_warns_instead_of_silently_measuring_a_against_a(monkeypatch, caplog):
    monkeypatch.setenv(M._T1_SPLITK_OPT_IN, "dwon")
    with caplog.at_level("WARNING"):
        assert M._env_t1_splitk() == 0
    assert any(M._T1_SPLITK_OPT_IN in r.getMessage() for r in caplog.records)


def test_geometry_constants_are_legal():
    """KS must divide D//BK exactly and the up split must divide H -- otherwise the kernel's
    static K loop silently drops columns (KS) or the CB tile covers half a stream (n_cb)."""
    assert M.D % M._T1_KS == 0 and (M.D // M._T1_KS) % M._T1_BK == 0
    assert M._T1_KS * M._T1_BK == M.D
    assert M.H % M._T1_UP_NCB == 0
    assert M._T1_BM == 16 and M._T1_BK == 128
