"""``hc_combine``: the TileLang grid carrier is **A/B-only (default OFF)** after the review.

History: policy flip 2026-12-11 (``docs/topics/step_ledger.md`` §6; original ``docs/notes/tl_default_on_20261211.md`` §1, 已归档), then the same-day
effectiveness review (§生效性复审 / ``docs/topics/step_ledger.md`` §6; original ``docs/notes/gate_effectiveness_20261211.md`` §4.1, 已归档) reverted
the default.  The measured win itself is real -- the flat-grid carrier is 0.62-0.76x Triton at
``T = 1, 2, 4, 8, 16`` with bitwise ``out`` (``docs/topics/hc_chain.md`` §9; original ``docs/design/hc_combine_grid_probe.md`` §7/§8, 已归档,
ledger #10) -- but the default predicate starts with ``if p.get("stats") is not None: return
False``, and the P7 stats channel (default-on) attaches ``stats`` to production calls.  The
shipping plain band was therefore an **empty set** (0 % at c=1/8/16).  Under
``docs/development-rules.md`` §0.3 that is dead code, not a default-on: the arm is kept as
``TILEINFER_QWEN4_HC_COMBINE_TL=1`` (force) with
``delete_when: the stats-variant TL is <=1.05x Triton (deadline 2026-12-18)``.

What each gate in this file pins
--------------------------------
* **T2 dispatch truth**: with no env var the Triton kernel serves every shape (the revert);
  the policy predicate is still true for the plain band, which is exactly why it needed the
  stats-channel explanation.  ``..._TL=1`` forces the grid carrier (the A/B arm), and
  ``..._TL=0`` restores the pre-change launch argument for argument.
* **P9 counters**: ``tl_calls`` moves on selection, ``tl_fired`` only after the carrier launch
  returned; both are published next to the ``tl.mode`` string.
* **T1 bitwise**: on a device, the TileLang ``out`` equals the Triton ``out``
  (``torch.equal``), per shape.  It is skipped on a CPU-only box; run it on the device lane with
  ``ASCEND_RT_VISIBLE_DEVICES=0 .work/qwen4/venv/bin/python -m pytest
  tests/test_tl_default_hc_combine.py -q``.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import hc_combine
from tileinfer.providers.capability import hc_combine_tl
from tileinfer.providers.capability import hc_combine_tl_grid as grid
from tileinfer.utils import is_npu_available

HC, GD, D = hc_combine.HC, hc_combine.H, hc_combine.D
WINNING = [1, 2, 4, 8, 16]
LOSING = [17, 64, 640, 1165, 6529, 7681]


@pytest.fixture(autouse=True)
def _clean():
    hc_combine.reset_for_tests()
    hc_combine_tl.reset_for_tests()
    grid.reset_for_tests()
    yield
    hc_combine.reset_for_tests()
    hc_combine_tl.reset_for_tests()
    grid.reset_for_tests()


def _plan(rows, stats=False):
    """The plan dict as ``serve`` builds it: no ``inj`` slot exists (deleted 2026-12-11)."""
    p = {"T": rows, "D": D, "HC": HC, "GD": GD, "rpp": hc_combine.rows_per_prog(rows),
         "grid": max(1, -(-rows // hc_combine.rows_per_prog(rows)))}
    if stats:
        p["stats"] = {"rstd": torch.empty((rows, HC), dtype=torch.float32),
                      "stamp": torch.zeros((1,), dtype=torch.int32), "seq": 7, "eps": 1e-6}
    return p


def _tensors(rows, inject=True):
    res = torch.zeros((rows, D), dtype=torch.bfloat16)
    blk = torch.zeros((rows, GD), dtype=torch.bfloat16)
    inj = torch.zeros((rows, HC), dtype=torch.bfloat16) if inject else None
    return res, blk, inj


class _TritonRecorder:
    """Stand-in for the ``@triton.jit`` kernel object: records ``kernel[grid](*a, **kw)``."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, launch_grid):
        def _call(*args, **kwargs):
            self.calls.append((launch_grid, args, kwargs))

        return _call


class _FakeCarrier:
    """A carrier module stand-in: records that it was consulted, and returns a marker tensor."""

    def __init__(self):
        self.supported_calls = 0
        self.launch_calls = 0

    def supported(self, residual, block_output, injection, p):
        self.supported_calls += 1
        return True

    def launch(self, residual, block_output, injection, p):
        self.launch_calls += 1
        return residual.new_zeros(residual.shape)


# --------------------------------------------------------------------------- T2: dispatch truth
@pytest.mark.parametrize("rows", WINNING)
def test_no_env_keeps_triton_for_the_plain_decode_band(monkeypatch, rows) -> None:
    """Default OFF: the predicate is still true, but nothing consults it without ``=1``.

    This is the revert.  The distinction matters: ``tilelang_wins`` being true is *not*
    evidence the arm is on -- the default policy is off, and the stats channel is why.
    """
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    monkeypatch.delenv(hc_combine._TL_CARRIER_ENV, raising=False)
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "off"
    assert hc_combine.TL_DEFAULT_ON is False
    assert hc_combine.tilelang_wins(_plan(rows)) is True
    assert hc_combine._tilelang_carrier(_plan(rows)) is None


@pytest.mark.parametrize("rows", LOSING)
def test_no_env_keeps_triton_outside_the_measured_band(monkeypatch, rows) -> None:
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "off"
    assert hc_combine.tilelang_wins(_plan(rows)) is False
    assert hc_combine._tilelang_carrier(_plan(rows)) is None


@pytest.mark.parametrize("rows", [2, 8, 16])
def test_no_env_keeps_triton_for_the_stats_variant(monkeypatch, rows) -> None:
    """``WRITE_STATS`` is a different decomposition and measured 1.47-2.09x.

    There is only one non-plain variant left: the stage-2b ``inj`` half was deleted on
    2026-12-11, so the plan's ``stats`` entry carries no inj/gamma/gate keys any more.
    """
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    hc_combine.reset_for_tests()
    assert hc_combine.tilelang_wins(_plan(rows, stats=True)) is False
    assert hc_combine._tilelang_carrier(_plan(rows, stats=True)) is None


def test_the_mode_is_read_once_per_process(monkeypatch) -> None:
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "off"
    monkeypatch.setenv(hc_combine._TL_ENV, "1")
    assert hc_combine.tl_mode() == "off"             # cached, not re-read
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "force"


def test_an_unparseable_value_is_off(monkeypatch) -> None:
    """Fail closed: a typo must not silently re-arm the A/B carrier."""
    monkeypatch.setenv(hc_combine._TL_ENV, "yes please")
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "off"


def test_force_selects_the_grid_carrier_and_legacy_is_still_reachable(monkeypatch) -> None:
    monkeypatch.setenv(hc_combine._TL_ENV, "1")
    hc_combine.reset_for_tests()
    assert hc_combine.tl_mode() == "force"
    assert hc_combine._tilelang_carrier(_plan(8, stats=True)) is grid   # forced, even with stats
    monkeypatch.setenv(hc_combine._TL_CARRIER_ENV, "legacy")
    hc_combine.reset_for_tests()
    assert hc_combine._tilelang_carrier(_plan(8)) is hc_combine_tl


def test_rollback_restores_the_triton_launch_argument_for_argument(monkeypatch) -> None:
    """``=0`` must reproduce the pre-change call: the recorded launch is the Triton one."""
    monkeypatch.setenv(hc_combine._TL_ENV, "0")
    hc_combine.reset_for_tests()
    rec = _TritonRecorder()
    monkeypatch.setattr(hc_combine, "_combine_final_kernel", rec)
    for rows in WINNING + LOSING:
        res, blk, inj = _tensors(rows)
        hc_combine.launch(res, blk, inj, _plan(rows))
    assert len(rec.calls) == len(WINNING + LOSING)
    launch_grid, args, kwargs = rec.calls[0]
    assert launch_grid == (1,)                       # T=1: one program, rpp=2
    # The pre-change positional list (inj-free tree): 6 pointers (residual, block, injection,
    # out, rstd, stamp) + rows, seq and the four strides.  The deleted stage-2b ``inj`` half
    # used to add inj_arg/gamma/gate here; it must not come back.
    assert len(args) == 12
    assert kwargs["GROUP_DIM"] == GD and kwargs["HC_COUNT"] == HC
    assert kwargs["HAS_INJECTION"] is True
    assert kwargs["WRITE_STATS"] is False and "WRITE_INJ" not in kwargs
    assert kwargs["ROWS_PER_PROG"] == hc_combine.ROWS_PER_PROG_SMALL
    assert kwargs["num_warps"] == hc_combine.NUM_WARPS


def test_the_opt_in_arm_calls_the_carrier_and_not_the_triton_kernel(monkeypatch) -> None:
    monkeypatch.setenv(hc_combine._TL_ENV, "1")
    hc_combine.reset_for_tests()
    fake = _FakeCarrier()
    rec = _TritonRecorder()
    monkeypatch.setattr(hc_combine, "_carrier", lambda name: fake)
    monkeypatch.setattr(hc_combine, "_combine_final_kernel", rec)
    res, blk, inj = _tensors(8)
    out = hc_combine.launch(res, blk, inj, _plan(8))
    assert fake.launch_calls == 1 and fake.supported_calls == 1
    assert rec.calls == []
    assert tuple(out.shape) == (8, D)


def test_the_counters_separate_selected_from_fired(monkeypatch) -> None:
    """P9: selection is not launch.  A carrier that declines must move only ``tl_calls``."""
    monkeypatch.setenv(hc_combine._TL_ENV, "1")
    hc_combine.reset_for_tests()

    class _Declines(_FakeCarrier):
        def supported(self, residual, block_output, injection, p):
            self.supported_calls += 1
            return False

    fake = _Declines()
    rec = _TritonRecorder()
    monkeypatch.setattr(hc_combine, "_carrier", lambda name: fake)
    monkeypatch.setattr(hc_combine, "_combine_final_kernel", rec)
    res, blk, inj = _tensors(8)
    hc_combine.launch(res, blk, inj, _plan(8))
    assert (hc_combine.metrics()["tl_calls"], hc_combine.metrics()["tl_fired"]) == (1, 0)
    assert len(rec.calls) == 1                       # the Triton arm actually served it

    working = _FakeCarrier()
    monkeypatch.setattr(hc_combine, "_carrier", lambda name: working)
    hc_combine.launch(res, blk, inj, _plan(8))
    assert (hc_combine.metrics()["tl_calls"], hc_combine.metrics()["tl_fired"]) == (2, 1)
    assert working.launch_calls == 1


def test_the_counters_are_published_next_to_the_mode(monkeypatch) -> None:
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    hc_combine.reset_for_tests()
    tl = hc_combine.metrics()["tl"]
    for key in ("mode", "switch", "win_max_t", "default_on", "tl_calls", "tl_fired"):
        assert key in tl, key
    assert tl["mode"] == "off" and tl["default_on"] is False
    assert tl["tl_calls"] == 0 and tl["tl_fired"] == 0


def test_a_default_off_call_never_even_imports_a_carrier(monkeypatch) -> None:
    """With the A/B arm off, neither the plain nor the stats shape may pay a carrier import."""
    monkeypatch.delenv(hc_combine._TL_ENV, raising=False)
    hc_combine.reset_for_tests()
    seen = []
    rec = _TritonRecorder()
    monkeypatch.setattr(hc_combine, "_carrier", lambda name: seen.append(name))
    monkeypatch.setattr(hc_combine, "_combine_final_kernel", rec)
    res, blk, inj = _tensors(8)
    hc_combine.launch(res, blk, inj, _plan(8))
    hc_combine.launch(res, blk, inj, _plan(8, stats=True))
    assert seen == []                                # no carrier import, no TileLang touch
    assert len(rec.calls) == 2
    assert rec.calls[1][2]["WRITE_STATS"] is True


def test_the_plan_keeps_its_shape_and_keys() -> None:
    """The flip is a kernel-language decision; the plan's geometry contract must not move."""
    res, blk, inj = _tensors(8)
    p = hc_combine.plan(res, blk, inj, HC)
    assert p is None or set(p) == {"T", "D", "HC", "GD", "rpp", "grid"}
    assert "tl" not in hc_combine.metrics()["band"]
    assert hc_combine.metrics()["tl"]["mode"] == "off"


# --------------------------------------------------------------------------- T1: device bitwise
def _npu_usable() -> bool:
    """``is_npu_available()`` is not enough on a box where torch_npu imports without a card."""
    if not is_npu_available():
        return False
    try:
        del_a = torch.zeros((1,), dtype=torch.float32, device="npu")  # noqa: F841
        return True
    except Exception:
        return False


_HAVE_NPU = _npu_usable()


@pytest.mark.npu
@pytest.mark.skipif(not _HAVE_NPU, reason="no Ascend NPU: the TileLang carrier cannot run")
@pytest.mark.parametrize("rows", WINNING)
def test_tilelang_out_equals_triton_bitwise(monkeypatch, rows) -> None:
    """``torch.equal`` on ``out`` at every winning shape, TileLang against the Triton carrier.

    Device check (there is no NPU on the unit-test box).  It is the T1 gate for this flip: the
    install-time probe also compares against the *vendor*, this one against the kernel the flip
    replaces.  Repro: ``ASCEND_RT_VISIBLE_DEVICES=0 .work/qwen4/venv/bin/python -m pytest
    tests/test_tl_default_hc_combine.py -q``.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    res = torch.randn((rows, D), dtype=torch.bfloat16, generator=gen).npu()
    blk = torch.randn((rows, GD), dtype=torch.bfloat16, generator=gen).npu()
    inj = torch.randn((rows, HC), dtype=torch.bfloat16, generator=gen).npu()
    p = hc_combine.plan(res, blk, inj, HC)
    assert p is not None
    monkeypatch.setenv(hc_combine._TL_ENV, "1")                  # the opt-in A/B arm
    hc_combine.reset_for_tests()
    tilelang_out = hc_combine.launch(res, blk, inj, dict(p))     # TileLang (A/B)
    monkeypatch.setenv(hc_combine._TL_ENV, "0")
    hc_combine.reset_for_tests()
    ref = hc_combine.launch(res, blk, inj, dict(p))              # rollback: Triton
    torch.npu.synchronize()
    n_diff = int((triton_out.view(torch.int16) != ref.view(torch.int16)).sum().item())
    assert n_diff == 0 and torch.equal(triton_out, ref), f"T={rows}: n_diff={n_diff}"
