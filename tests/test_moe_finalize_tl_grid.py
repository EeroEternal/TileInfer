"""Gate + contract tests for the flat-grid ``moe_finalize`` TileLang carrier (CPU only).

Same style as ``tests/test_qwen4_tilelang_port.py``: default off, every documented spelling,
fail-closed on anything else, one cached read per process, ``supported()`` refusing shapes/dtypes
it cannot honour, and a ``PrimFunc`` out of ``build()`` without a device.

The device-side half -- bitwise parity over ``T = 1..1024`` and the three-arm graph-captured
latency -- lives in ``.work/port_tl/grid_parallel_bench.py``; its numbers are in
``.work/port_tl/grid_parallel.json`` and ``docs/topics/platform_facts.md``.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import moe_finalize
from tileinfer.providers.capability import moe_finalize_tl_grid as grid


@pytest.fixture(autouse=True)
def _clean():
    grid.reset_for_tests()
    yield
    grid.reset_for_tests()


# --------------------------------------------------------------------------- the gate
def test_on_when_the_variable_is_unset(monkeypatch) -> None:
    """Policy flip 2026-12-11: the flat-grid carrier is the default at the shapes it wins."""
    monkeypatch.delenv(grid.ENV, raising=False)
    grid.reset_for_tests()
    assert grid.enabled() is True
    cpu = torch.zeros((2 * moe_finalize.K, moe_finalize.H), dtype=torch.bfloat16)
    idx = torch.zeros((2 * moe_finalize.K,), dtype=torch.int32)
    pr = torch.zeros((2, moe_finalize.K), dtype=torch.bfloat16)
    assert grid.supported(cpu, idx, pr) is True


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "yes", "on", " On "])
def test_on_for_every_documented_spelling(monkeypatch, value) -> None:
    monkeypatch.setenv(grid.ENV, value)
    grid.reset_for_tests()
    assert grid.enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", " Off "])
def test_an_explicit_false_is_the_module_kill_switch(monkeypatch, value) -> None:
    monkeypatch.setenv(grid.ENV, value)
    grid.reset_for_tests()
    assert grid.enabled() is False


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


# --------------------------------------------------------------------------- the contract
def test_geometry_is_the_incumbents() -> None:
    assert (grid.E, grid.K, grid.H) == (moe_finalize.E, moe_finalize.K, moe_finalize.H)
    assert grid.TARGET_PROGRAMS == moe_finalize.TARGET_PROGRAMS
    assert grid.MAX_NB == moe_finalize.MAX_NB
    assert grid.MIN_W == moe_finalize.MIN_W


@pytest.mark.parametrize("t", [1, 2, 3, 4, 8, 16, 32, 64])
def test_band_rule_is_the_incumbents(t: int) -> None:
    assert grid.band_for(t, moe_finalize.H) == moe_finalize.band_for(t, moe_finalize.H)


def test_a_well_formed_input_is_accepted_when_the_gate_is_on(monkeypatch) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    t, k = 2, moe_finalize.K
    x = torch.zeros((t * k, moe_finalize.H), dtype=torch.bfloat16)
    idx = torch.zeros((t * k,), dtype=torch.int32)
    pr = torch.zeros((t, k), dtype=torch.bfloat16)
    assert grid.supported(x, idx, pr) is True


@pytest.mark.parametrize("mutation", [
    "fp16_x", "fp32_pr", "int64_idx", "row_count", "index_count", "odd_hidden",
    "small_hidden", "non_contiguous",
])
def test_supported_refuses_what_it_cannot_honour(monkeypatch, mutation) -> None:
    monkeypatch.setenv(grid.ENV, "1")
    grid.reset_for_tests()
    t, k = 2, moe_finalize.K
    x = torch.zeros((t * k, moe_finalize.H), dtype=torch.bfloat16)
    idx = torch.zeros((t * k,), dtype=torch.int32)
    pr = torch.zeros((t, k), dtype=torch.bfloat16)
    if mutation == "fp16_x":
        x = x.to(torch.float16)
    elif mutation == "fp32_pr":
        pr = pr.to(torch.float32)
    elif mutation == "int64_idx":
        idx = idx.to(torch.int64)
    elif mutation == "row_count":
        x = x[:-1]
    elif mutation == "index_count":
        idx = idx[:-1]
    elif mutation == "odd_hidden":
        x = torch.zeros((t * k, moe_finalize.H - 1), dtype=torch.bfloat16)
    elif mutation == "small_hidden":
        x = torch.zeros((t * k, 16), dtype=torch.bfloat16)
    elif mutation == "non_contiguous":
        x = torch.zeros((t * k, moe_finalize.H * 2), dtype=torch.bfloat16)[:, ::2]
    assert grid.supported(x, idx, pr) is False


# --------------------------------------------------------------------------- the IR
def test_build_produces_a_prim_func_without_a_device() -> None:
    if not grid.available():
        pytest.skip("tilelang is not importable here")
    fn = grid.build(2, moe_finalize.H, moe_finalize.K)
    assert type(fn).__name__ == "PrimFunc"


def test_block_rows_is_one() -> None:
    assert grid.BLOCK_ROWS == 1


@pytest.mark.parametrize("t,expect", [
    (1, (16, 128)), (2, (8, 256)), (4, (8, 256)), (8, (4, 512)),
    (16, (2, 1024)), (32, (1, 2048)), (64, (1, 2048)),
])
def test_grid_rule_is_the_measured_one(t: int, expect) -> None:
    """``P`` is 16 at T<=2 and 32 above; ``W >= 128``.  Measured, not derived from Triton."""
    p = grid.tiles_for(t, moe_finalize.H)
    assert (p["NB"], p["W"]) == expect
    assert p["P"] == t * p["NB"]
    assert p["W"] >= grid.GRID_MIN_W
