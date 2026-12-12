"""Gate + contract tests for the flat-grid ``hc_combine`` TileLang carrier (CPU only).

Same style as ``tests/test_qwen4_tilelang_port.py`` and ``tests/test_moe_finalize_tl_grid.py``:
default off, every documented spelling, fail-closed on anything else, one cached read per process,
``tiles_for`` a pure integer rule inside the UB budget, ``supported()`` refusing shapes/dtypes it
cannot honour, and a ``PrimFunc`` out of ``build()`` without a device.

The device half -- ``torch.equal`` counts for every output at ``T = 1..7681`` and the four-arm
graph-captured latency -- lives in ``.work/port_tl/hc_combine_grid_bench.py``; its numbers are in
``.work/port_tl/hc_combine_grid.json`` and ``docs/topics/hc_chain.md``.
"""

import pytest
import torch

from tileinfer.providers.capability import hc_combine
from tileinfer.providers.capability import hc_combine_tl
from tileinfer.providers.capability import hc_combine_tl_grid as grid

HC, GD, D = grid.HC, grid.H, grid.D
SHAPES = [1, 2, 4, 8, 16, 640, 1165, 6529, 7681]


@pytest.fixture(autouse=True)
def _clean():
    grid.reset_for_tests()
    hc_combine.reset_for_tests()
    hc_combine_tl.reset_for_tests()
    yield
    grid.reset_for_tests()
    hc_combine.reset_for_tests()
    hc_combine_tl.reset_for_tests()


def _plan(rows, hc=HC, gd=GD, stats=False):
    p = {"T": rows, "D": hc * gd, "HC": hc, "GD": gd, "rpp": hc_combine.rows_per_prog(rows)}
    if stats:
        p["stats"] = {"rstd": torch.empty((rows, hc), dtype=torch.float32),
                      "stamp": torch.zeros((1,), dtype=torch.int32), "seq": 11, "eps": 1e-6}
    return p


def _tensors(rows, hc=HC, gd=GD, inject=True):
    res = torch.empty((rows, hc * gd), dtype=torch.bfloat16)
    blk = torch.empty((rows, gd), dtype=torch.bfloat16)
    inj = torch.empty((rows, hc), dtype=torch.bfloat16) if inject else None
    return res, blk, inj


# --------------------------------------------------------------------------- the gate
def test_on_when_the_variable_is_unset(monkeypatch) -> None:
    """Policy flip 2026-12-11: this carrier is the default for the shapes it wins."""
    monkeypatch.delenv(grid.ENV, raising=False)
    grid.reset_for_tests()
    assert grid.enabled() is True
    res, blk, inj = _tensors(2)
    assert grid.supported(res, blk, inj, _plan(2)) is True


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_on_for_every_documented_spelling(monkeypatch, value) -> None:
    monkeypatch.setenv(grid.ENV, value)
    grid.reset_for_tests()
    assert grid.enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", " Off "])
def test_an_explicit_false_is_the_module_kill_switch(monkeypatch, value) -> None:
    """The rollback spelling: only an explicit false turns the default-off back on... i.e. off."""
    monkeypatch.setenv(grid.ENV, value)
    grid.reset_for_tests()
    assert grid.enabled() is False
    res, blk, inj = _tensors(2)
    assert grid.supported(res, blk, inj, _plan(2)) is False     # -> the Triton kernel runs


@pytest.mark.parametrize("value", ["", "2", "yes please", "grid"])
def test_an_unparseable_value_keeps_the_default(monkeypatch, value) -> None:
    """This gate is a performance selector, not a kernel contract: garbage keeps the default."""
    monkeypatch.setenv(grid.ENV, value)
    grid.reset_for_tests()
    assert grid.enabled() is True


def test_the_gate_is_read_once_per_process(monkeypatch) -> None:
    monkeypatch.delenv(grid.ENV, raising=False)
    grid.reset_for_tests()
    assert grid.enabled() is True
    monkeypatch.setenv(grid.ENV, "0")
    assert grid.enabled() is True                 # cached, not re-read
    grid.reset_for_tests()
    assert grid.enabled() is False


def test_reset_for_tests_also_drops_the_compiled_kernels() -> None:
    grid.reset_for_tests()
    m = grid.metrics()
    assert m["compiled"] == 0
    assert m["enabled"] is True


def test_the_env_name_is_the_documented_one() -> None:
    assert grid.ENV == "TILEINFER_QWEN4_HC_COMBINE_TL_GRID"


# --------------------------------------------------------------------------- the contract
def test_geometry_is_the_incumbents() -> None:
    assert (grid.HC, grid.H, grid.D) == (hc_combine.HC, hc_combine.H, hc_combine.D)
    assert (grid.ROWS_PER_PROG_BIG, grid.ROWS_PER_PROG_SMALL, grid.RPP_BIG_AT) == (
        hc_combine.ROWS_PER_PROG_BIG, hc_combine.ROWS_PER_PROG_SMALL, hc_combine.RPP_BIG_AT)


def test_dtype_and_strides_come_from_the_incumbent_plan() -> None:
    res, blk, inj = _tensors(8)
    p = _plan(8)
    assert p["D"] == hc_combine.HC * hc_combine.H
    assert p["GD"] == hc_combine.H
    assert res.shape == (8, D) and blk.shape == (8, GD)


def test_the_carrier_does_not_use_the_incumbents_row_rule() -> None:
    """``rows_per_prog`` is the disease; the grid carrier must not consult it."""
    src = open(grid.__file__, encoding="utf-8").read()
    assert "rows_per_prog(" not in src
    assert "ROWS_PER_PROG_BIG = 4" in src          # documented, not imported


def test_the_incumbent_is_wired_to_this_carrier(monkeypatch) -> None:
    """Wiring pin, post-revert: the module is named, but only the A/B arm selects it.

    Before the 2026-12-11 flip this test asserted the opposite (an unwired experiment); the flip
    briefly inverted it; the same-day effectiveness review reverted the **default** and kept the
    module wired behind ``TILEINFER_QWEN4_HC_COMBINE_TL=1``.  Pinning both halves here keeps the
    wiring from rotting while making the default-off contract explicit.
    """
    src = open(hc_combine.__file__, encoding="utf-8").read()
    assert "hc_combine_tl_grid" in src
    assert grid.ENV not in src                     # the *carrier* gate stays out of the hot path
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    monkeypatch.delenv(hc_combine._TL_CARRIER_ENV, raising=False)
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "off"
    assert hc_combine._tilelang_carrier(_plan(8)) is None       # default: Triton, not grid
    assert hc_combine._tilelang_carrier(_plan(640)) is None     # default: outside the band
    monkeypatch.setenv(hc_combine._TL_ENV, "1")                  # the A/B arm
    hc_combine.reset_for_tests()
    assert hc_combine._tilelang_carrier(_plan(8)) is grid       # in the measured band
    assert hc_combine._tilelang_carrier(_plan(640)) is grid     # force ignores the band
    monkeypatch.setenv(hc_combine._TL_CARRIER_ENV, "legacy")
    hc_combine.reset_for_tests()
    assert hc_combine._tilelang_carrier(_plan(8)) is hc_combine_tl   # the old carrier, on request


# --------------------------------------------------------------------------- the tiling rule
@pytest.mark.parametrize("rows", SHAPES)
def test_plain_tiles_are_legal(rows) -> None:
    t = grid.tiles_for(rows, HC, GD)
    assert rows % t["BR"] == 0                       # no tail mask: the grid never overruns
    assert t["WB"] >= grid.MIN_WB and GD % t["WB"] == 0
    assert t["SP"] in (1, HC) and HC % t["SP"] == 0
    assert t["P"] == (rows // t["BR"]) * (HC // t["SP"]) * (GD // t["WB"])
    assert t["P"] >= 1


@pytest.mark.parametrize("rows", SHAPES)
def test_the_plain_rule_stays_inside_the_ub_budget(rows) -> None:
    t = grid.tiles_for(rows, HC, GD)
    assert grid._ub_bytes(t["BR"], t["SP"], t["WB"], HC, False, False) <= grid.UB_BUDGET


@pytest.mark.parametrize("rows", SHAPES)
def test_the_stats_rule_owns_whole_rows(rows) -> None:
    t = grid.tiles_for(rows, HC, GD, write_stats=True)
    assert (t["SP"], t["WB"]) == (HC, GD)            # rstd needs the whole GROUP_DIM per stream
    assert rows % t["BR"] == 0
    assert grid._ub_bytes(t["BR"], t["SP"], t["WB"], HC, True, False) <= grid.UB_BUDGET


def test_the_rule_is_pure_and_deterministic() -> None:
    for rows in SHAPES:
        assert grid.tiles_for(rows, HC, GD) == grid.tiles_for(rows, HC, GD)


@pytest.mark.parametrize("rows", [1, 2, 4, 8, 16])
def test_small_shapes_reach_the_measured_occupancy(rows) -> None:
    """The probe's best point for this family at T <= 16 was 16-32 programs, one wave."""
    assert grid.tiles_for(rows, HC, GD)["P"] >= 16


def test_the_thread_count_is_a_quarter_of_the_tile_width() -> None:
    assert grid.threads_for(512) == 128              # never fewer than 128 threads
    assert grid.threads_for(1024) == 256
    assert grid.threads_for(8192) == 2048
    assert grid.threads_for(1 << 20) == grid.MAX_THREADS


# --------------------------------------------------------------------------- supported()
@pytest.mark.parametrize("rows", SHAPES)
def test_a_well_formed_call_is_accepted_when_the_gate_is_on(monkeypatch, rows) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, inj = _tensors(rows)
    assert grid.supported(res, blk, inj, _plan(rows)) is True


@pytest.mark.parametrize("rows", [1, 4, 640])
def test_the_stats_plan_is_accepted(monkeypatch, rows) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, inj = _tensors(rows)
    assert grid.supported(res, blk, inj, _plan(rows, stats=True)) is True


def test_a_ragged_row_stride_is_refused(monkeypatch) -> None:
    """A TileLang tensor argument is dense; the incumbent handles ``stride(0) > D``."""
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    big = torch.empty((8, 2 * D), dtype=torch.bfloat16)
    ragged = big[:, :D]
    blk = torch.empty((8, GD), dtype=torch.bfloat16)
    inj = torch.empty((8, HC), dtype=torch.bfloat16)
    assert ragged.stride(0) == 2 * D
    assert grid.supported(ragged, blk, inj, _plan(8)) is False


def test_a_wrong_dtype_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, inj = _tensors(8)
    assert grid.supported(res.float(), blk, inj, _plan(8)) is False
    assert grid.supported(res, blk.float(), inj, _plan(8)) is False
    # an fp32 injection is legal (the incumbent accepts bf16 or fp32); fp64 is not
    assert grid.supported(res, blk, inj.to(torch.float32), _plan(8)) is True
    assert grid.supported(res, blk, inj.to(torch.float64), _plan(8)) is False


def test_a_wrong_injection_shape_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, _ = _tensors(8)
    assert grid.supported(res, blk, torch.empty((8, HC + 1), dtype=torch.bfloat16),
                          _plan(8)) is False


def test_a_plan_without_geometry_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, inj = _tensors(8)
    assert grid.supported(res, blk, inj, {}) is False
    assert grid.supported(res, blk, inj, {"T": 8, "D": D, "HC": HC, "GD": GD + 1}) is False


def test_an_unparseable_tile_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res, blk, inj = _tensors(8)
    for tiles in ({"BR": 3, "SP": 1, "WB": 512}, {"BR": 1, "SP": 2, "WB": 512},
                  {"BR": 1, "SP": HC, "WB": 96}, {"BR": 1, "SP": HC, "WB": GD + 1},
                  {"BR": 1, "SP": HC, "WB": GD, "TH": 1 << 20}):
        p = _plan(8)
        p["tiles"] = tiles
        assert grid.supported(res, blk, inj, p) is False, tiles


def test_a_tile_that_blows_the_ub_budget_is_refused(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    rows = 16
    res, blk, inj = _tensors(rows)
    p = _plan(rows)
    p["tiles"] = {"BR": 16, "SP": HC, "WB": GD}     # 16 rows x 8192 x 2 B x 2 = 512 KiB
    assert grid._ub_bytes(16, HC, GD, HC, False, False) > grid.UB_BUDGET
    assert grid.supported(res, blk, inj, p) is False


# --------------------------------------------------------------------------- the IR
@pytest.mark.parametrize("rows,tiles,flags", [
    pytest.param(8, {"BR": 1, "SP": 1, "WB": 512}, (False, False, False), id="plain-split"),
    pytest.param(8, {"BR": 1, "SP": HC, "WB": GD}, (True, False, False), id="plain-row"),
    pytest.param(8, {"BR": 2, "SP": HC, "WB": GD}, (True, False, False), id="plain-br2"),
    pytest.param(8, {"BR": 1, "SP": HC, "WB": GD}, (True, True, False), id="stats"),
])
def test_build_produces_a_prim_func_without_a_device(rows, tiles, flags) -> None:
    if not grid.available():
        pytest.skip("tilelang is not importable here")
    has_inj, write_stats, write_inj = flags
    fn = grid.build(rows, HC, GD, tiles, has_inj, "bfloat16", write_stats, write_inj, 1e-6)
    assert type(fn).__name__ == "PrimFunc"


def test_build_refuses_a_partial_row_tile_for_stats() -> None:
    if not grid.available():
        pytest.skip("tilelang is not importable here")
    with pytest.raises(ValueError):
        grid.build(8, HC, GD, {"BR": 1, "SP": 1, "WB": GD}, True, "bfloat16", True, False, 1e-6)
    with pytest.raises(ValueError):
        grid.build(8, HC, GD, {"BR": 1, "SP": HC, "WB": GD // 2}, True, "bfloat16", True, False,
                   1e-6)


def test_build_refuses_an_undivisible_row_block() -> None:
    if not grid.available():
        pytest.skip("tilelang is not importable here")
    with pytest.raises(ValueError):
        grid.build(5, HC, GD, {"BR": 2, "SP": HC, "WB": GD}, True, "bfloat16", False, False, 1e-6)


def test_an_empty_batch_is_returned_empty(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    res = torch.empty((0, D), dtype=torch.bfloat16)
    blk = torch.empty((0, GD), dtype=torch.bfloat16)
    p = {"T": 0, "D": D, "HC": HC, "GD": GD, "rpp": 2}
    assert grid.supported(res, blk, None, p) is False
    out = grid.launch(res, blk, None, p)
    assert tuple(out.shape) == (0, D)
