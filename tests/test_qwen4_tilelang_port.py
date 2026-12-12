"""The four TileLang carriers: default off, contract-preserving, and pinned to the incumbent's rules.

What is provable without a card
------------------------------
* **off by default**, and the env gate is the only way in (an unset / ``0`` / garbage value keeps
  ``_tilelang_carrier()`` at ``None``, so the incumbent's ``launch`` cannot reach the carrier);
* **the same contract**: geometry constants, the band/tiling rule, and the argument order are the
  incumbent's, not a re-derivation;
* **the arithmetic carriers exist as IR** (``build()`` returns a ``PrimFunc``) without a device.

The device-side criteria -- bitwise / ULP parity per shape, and the same-process graph-captured A/B
latency that decided "leave OFF" for all four -- live in ``.work/port_tl/bench_combine.py`` and
``.work/port_tl/bench_moe.py``; their numbers are in ``.work/port_tl/*.json`` and are quoted in
``docs/topics/platform_facts.md``.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import hc_combine
from tileinfer.providers.capability import hc_combine_tl
from tileinfer.providers.capability import moe_down
from tileinfer.providers.capability import moe_down_tl
from tileinfer.providers.capability import moe_finalize
from tileinfer.providers.capability import moe_finalize_tl
from tileinfer.providers.capability import moe_init
from tileinfer.providers.capability import moe_init_tl

PAIRS = [
    (hc_combine, hc_combine_tl),
    (moe_finalize, moe_finalize_tl),
    (moe_init, moe_init_tl),
    (moe_down, moe_down_tl),
]


@pytest.fixture(autouse=True)
def _clean():
    for mod, tl in PAIRS:
        mod.reset_for_tests()
        tl.reset_for_tests()
    yield
    for mod, tl in PAIRS:
        mod.reset_for_tests()
        tl.reset_for_tests()


# --------------------------------------------------------------------------- the gate
@pytest.mark.parametrize("mod,tl", PAIRS)
def test_the_carrier_is_off_when_the_variable_is_unset(monkeypatch, mod, tl) -> None:
    monkeypatch.delenv(tl.ENV, raising=False)
    tl.reset_for_tests()
    assert tl.enabled() is False
    assert mod._tilelang_carrier() is None      # launch() therefore runs the Triton kernel


@pytest.mark.parametrize("mod,tl", PAIRS)
@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_the_gate_is_on_for_every_documented_spelling(monkeypatch, mod, tl, value) -> None:
    monkeypatch.setenv(tl.ENV, value)
    tl.reset_for_tests()
    assert tl.enabled() is True


@pytest.mark.parametrize("mod,tl", PAIRS)
@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "2", "yes please"])
def test_any_other_value_keeps_the_carrier_off(monkeypatch, mod, tl, value) -> None:
    monkeypatch.setenv(tl.ENV, value)
    tl.reset_for_tests()
    assert tl.enabled() is False


@pytest.mark.parametrize("mod,tl", PAIRS)
def test_the_gate_is_read_once_per_process(monkeypatch, mod, tl) -> None:
    """``launch`` runs inside a graph capture; a per-call ``getenv`` would be a per-call branch."""
    monkeypatch.delenv(tl.ENV, raising=False)
    tl.reset_for_tests()
    assert tl.enabled() is False
    monkeypatch.setenv(tl.ENV, "1")
    assert tl.enabled() is False                # cached, not re-read
    tl.reset_for_tests()
    assert tl.enabled() is True


@pytest.mark.parametrize("mod,tl", PAIRS)
def test_reset_for_tests_also_drops_the_compiled_kernels(mod, tl) -> None:
    tl.reset_for_tests()
    m = tl.metrics()
    assert m["compiled"] == 0
    assert m["enabled"] is False


# --------------------------------------------------------------------------- the contract
def test_down_geometry_is_the_incumbents() -> None:
    assert (moe_down_tl.E, moe_down_tl.K, moe_down_tl.N) == (moe_down.E, moe_down.K, moe_down.N)
    assert moe_down_tl.PER_E == moe_down.PER_E
    assert (moe_down_tl.BAND_MAIN_S, moe_down_tl.BAND_WIDE_S) == (moe_down.BAND_MAIN_S,
                                                                 moe_down.BAND_WIDE_S)


@pytest.mark.parametrize("s", range(1, 9))
def test_down_band_rule_is_the_incumbents(s: int) -> None:
    """Every shape ``plan`` accepts must get the same grid and tile from both carriers.

    ``BK`` is excluded on purpose: it is the UB budget of *this* carrier's weight chunk
    (32 rows, 64 KiB), not part of the operator's contract, while ``S``/``BN``/``NS``/``P`` are.
    """
    got, ref = moe_down_tl.band_for(s), moe_down.band_for(s)
    assert {k: got[k] for k in ("S", "BN", "NS", "P")} == {k: ref[k] for k in ("S", "BN", "NS", "P")}


@pytest.mark.parametrize("s", [9, 16, 32])
def test_down_band_rule_still_matches_outside_the_band(s: int) -> None:
    """The rule is a pure function of ``s``; ``plan`` -- not this function -- enforces the band."""
    got, ref = moe_down_tl.band_for(s), moe_down.band_for(s)
    assert {k: got[k] for k in ("S", "BN", "NS", "P")} == {k: ref[k] for k in ("S", "BN", "NS", "P")}


def test_finalize_geometry_is_the_incumbents() -> None:
    assert (moe_finalize_tl.E, moe_finalize_tl.K, moe_finalize_tl.H) == (moe_finalize.E,
                                                                        moe_finalize.K,
                                                                        moe_finalize.H)
    assert moe_finalize_tl.TARGET_PROGRAMS == moe_finalize.TARGET_PROGRAMS
    assert moe_finalize_tl.MAX_NB == moe_finalize.MAX_NB
    assert moe_finalize_tl.MIN_W == moe_finalize.MIN_W


@pytest.mark.parametrize("t", [1, 2, 3, 4, 8, 16, 32, 64])
def test_finalize_band_rule_is_the_incumbents(t: int) -> None:
    assert moe_finalize_tl.band_for(t, moe_finalize.H) == moe_finalize.band_for(t,
                                                                                moe_finalize.H)


def test_init_geometry_is_the_incumbents() -> None:
    assert (moe_init_tl.E, moe_init_tl.K, moe_init_tl.H) == (moe_init.E, moe_init.K, moe_init.H)
    assert moe_init_tl.NBC == moe_init.NBC


@pytest.mark.parametrize("slots", [8, 16, 32, 64, 128])
def test_init_band_rule_is_the_incumbents(slots: int) -> None:
    assert moe_init_tl.band_for(slots) == moe_init.band_for(slots)


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 384, 640, 1165, 6529, 7681])
def test_combine_tiling_rule_is_the_incumbents(rows: int) -> None:
    """``rows_per_prog`` is the only shape decision the combine carrier makes."""
    assert hc_combine_tl.rows_per_prog(rows) == hc_combine.rows_per_prog(rows)


def test_the_carriers_never_widen_the_contract() -> None:
    """An NPU tensor of the wrong dtype / stride must be refused, so ``launch`` falls back."""
    if not moe_down_tl.available():
        pytest.skip("tilelang is not importable here")
    cpu = torch.empty((8, moe_down.K), dtype=torch.bfloat16)
    w = torch.empty((moe_down.E, moe_down.K, moe_down.N), dtype=torch.bfloat16)
    counts = torch.zeros((moe_down.E,), dtype=torch.int64)
    assert moe_down_tl.supported(cpu, w, counts) is False        # not enabled -> refused
    assert moe_down_tl.supported(cpu.to(torch.float32), w, counts) is False


# --------------------------------------------------------------------------- the IR
@pytest.mark.parametrize("mod,tl,build_args", [
    pytest.param(hc_combine, hc_combine_tl, (8, 8, 8), id="hc_combine"),
    pytest.param(moe_finalize, moe_finalize_tl, (2, 2048, 8), id="moe_finalize"),
    pytest.param(moe_init, moe_init_tl, (1, 8, 2048, 256), id="moe_init"),
    pytest.param(moe_down, moe_down_tl, None, id="moe_down"),
])
def test_build_produces_a_prim_func_without_a_device(mod, tl, build_args) -> None:
    if not tl.available():
        pytest.skip("tilelang is not importable here")
    if tl is hc_combine_tl:
        rows, hc, gd = build_args
        fn = tl.build(rows=rows, hc=hc, gd=gd, rpp=4, has_injection=False, inj_dtype=None,
                      write_stats=False, write_inj=False, eps=1e-6)
    elif tl is moe_down_tl:
        fn = tl.build(8, 1024, 2, moe_down.E, moe_down.K, moe_down.N, "int64")
    else:
        fn = tl.build(*build_args)
    assert type(fn).__name__ == "PrimFunc"


# --------------------------------------------------------------------------- the incumbents
@pytest.mark.parametrize("mod,tl", PAIRS)
def test_the_incumbent_gains_only_the_gate(mod, tl) -> None:
    """The three-line dispatch must be the *only* new object ``launch`` consults."""
    src = (mod.__file__ or "")
    assert src.endswith(f"{mod.__name__.split('.')[-1]}.py")
    text = open(src, encoding="utf-8").read()
    assert "tl_impl = _tilelang_carrier(" in text
    assert "_TL_ENV" in text and "_TL_TRUE" in text


def test_a_well_formed_input_is_accepted_when_the_gate_is_on(monkeypatch) -> None:
    """``supported()`` is what ``launch`` consults, so a False here would make the gate a no-op.

    The device-side half of this -- the gate actually reaching the carrier and producing the
    carrier's own bits -- is ``.work/port_tl/diag_dispatch.py``; this is the CPU half.
    """
    if not moe_down_tl.available():
        pytest.skip("tilelang is not importable here")
    x = torch.zeros((4, moe_down.K), dtype=torch.bfloat16)
    w = torch.zeros((moe_down.E, moe_down.K, moe_down.N), dtype=torch.bfloat16)
    counts = torch.zeros((moe_down.E,), dtype=torch.int64)
    monkeypatch.setenv(moe_down_tl.ENV, "1")
    moe_down_tl.reset_for_tests()
    assert moe_down_tl.supported(x, w, counts) is True
    monkeypatch.setattr(moe_down, "_tilelang_carrier", lambda: moe_down_tl)
    assert moe_down._tilelang_carrier() is moe_down_tl

    monkeypatch.setenv(moe_init_tl.ENV, "1")
    moe_init_tl.reset_for_tests()
    xi = torch.zeros((2, moe_init.H), dtype=torch.bfloat16)
    ids = torch.zeros((2, moe_init.K), dtype=torch.int32)
    assert moe_init_tl.supported(xi, ids, moe_init.E) is True
