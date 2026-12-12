"""``moe_finalize``: the TileLang flat-grid carrier is the **default at ``T == 2`` only**.

Policy flip 2026-12-11 (``docs/topics/step_ledger.md``), **restated** by the same-day
effectiveness review (§生效性复审): ``T == 2`` is the shape **c=2** lands on (the 51-rung
capture ladder is ``[1,2,4,8,16,24,...,512]``), so this flip fires on one rung -- about 1 % of
decode calls -- and **0 % at c=1/8/16**.  It is kept default-on because it is measured faster
(0.9705x) and bitwise, but the claim must say *where* it fires.

Measured evidence, and the sign convention matters (``docs/topics/platform_facts.md``
§4/§7 use ``+`` = *slower*): ``.work/ccg/width_flat.json``, 11 rounds x 100 graph replays with
the Triton arm pinned, gives ``over_triton`` = **0.9705 at T=2** (faster), 1.0185 at T=4,
1.0301 at T=8, 1.0879 at T=16 (slower).  ``T = 4/8/16`` stay on the Triton kernel as a
known-unfinished port (root cause, route and retirement gate in the note).

P9: ``tl_calls`` (selected) and ``tl_fired`` (launched) are pinned below so "flipped" and
"fired" can be told apart in a dump.  T1 (bitwise) is a device check below; T2 (dispatch truth)
runs on CPU by monkeypatching the carrier and the Triton kernel.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import moe_finalize
from tileinfer.providers.capability import moe_finalize_tl
from tileinfer.providers.capability import moe_finalize_tl_grid as grid
from tileinfer.utils import is_npu_available

K, H = moe_finalize.K, moe_finalize.H
WINNING = [2]
LOSING = [1, 4, 8, 16, 32, 64]


@pytest.fixture(autouse=True)
def _clean():
    moe_finalize.reset_for_tests()
    moe_finalize_tl.reset_for_tests()
    grid.reset_for_tests()
    yield
    moe_finalize.reset_for_tests()
    moe_finalize_tl.reset_for_tests()
    grid.reset_for_tests()


def _p(t: int):
    """The plan-shaped dict the policy reads (``launch`` gets it from :func:`moe_finalize.plan`)."""
    return {"K": K, **moe_finalize.band_for(t, H)}


def _tensors(t: int):
    x = torch.zeros((t * K, H), dtype=torch.bfloat16)
    idx = torch.zeros((t * K,), dtype=torch.int32)
    pr = torch.zeros((t, K), dtype=torch.bfloat16)
    return x, idx, pr


class _TritonRecorder:
    def __init__(self):
        self.calls = []

    def __getitem__(self, launch_grid):
        def _call(*args, **kwargs):
            self.calls.append((launch_grid, args, kwargs))

        return _call


class _FakeCarrier:
    def __init__(self):
        self.launch_calls = 0

    def supported(self, x, idx, pr):
        return True

    def launch(self, x, idx, pr):
        self.launch_calls += 1
        return torch.zeros((int(pr.shape[0]), int(x.shape[1])), dtype=torch.bfloat16)


# --------------------------------------------------------------------------- T2: dispatch truth
def test_no_env_selects_the_grid_carrier_at_the_winning_token_count(monkeypatch) -> None:
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    monkeypatch.delenv(moe_finalize._TL_CARRIER_ENV, raising=False)
    moe_finalize.reset_for_tests()
    assert moe_finalize.tl_mode() == "default"
    assert moe_finalize.tilelang_wins(_p(2)) is True
    assert moe_finalize._tilelang_carrier(_p(2)) is grid


@pytest.mark.parametrize("t", LOSING)
def test_no_env_keeps_triton_at_every_other_measured_shape(monkeypatch, t) -> None:
    """T=4/8/16 are 1.0185/1.0301/1.0879x Triton: slower, so they must not be defaulted on."""
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()
    assert moe_finalize.tilelang_wins(_p(t)) is False
    assert moe_finalize._tilelang_carrier(_p(t)) is None


def test_the_winning_set_is_exactly_the_measured_one() -> None:
    assert tuple(moe_finalize.TL_WIN_TOKENS) == (2,)


def test_rollback_restores_the_triton_launch_argument_for_argument(monkeypatch) -> None:
    monkeypatch.setenv(moe_finalize._TL_ENV, "0")
    moe_finalize.reset_for_tests()
    rec = _TritonRecorder()
    monkeypatch.setattr(moe_finalize, "_decode_finalize", rec)
    monkeypatch.setattr(moe_finalize, "plan", lambda *a: _p(2))
    x, idx, pr = _tensors(2)
    out = moe_finalize.launch(x, idx, pr)
    assert len(rec.calls) == 1
    launch_grid, args, kwargs = rec.calls[0]
    p = _p(2)
    assert launch_grid == (p["P"],)
    assert len(args) == 4                           # x, idx, probs, out -- the pre-change call
    assert kwargs == {"N": p["N"], "KK": p["K"], "NB": p["NB"], "W": p["W"]}
    assert tuple(out.shape) == (2, H)


def test_the_default_policy_calls_the_carrier_at_T2(monkeypatch) -> None:
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()
    fake, rec = _FakeCarrier(), _TritonRecorder()
    monkeypatch.setattr(moe_finalize, "_carrier", lambda name: fake)
    monkeypatch.setattr(moe_finalize, "_decode_finalize", rec)
    monkeypatch.setattr(moe_finalize, "plan", lambda *a: _p(2))
    x, idx, pr = _tensors(2)
    out = moe_finalize.launch(x, idx, pr)
    assert fake.launch_calls == 1 and rec.calls == []
    assert tuple(out.shape) == (2, H)


@pytest.mark.parametrize("t", [4, 8, 16])
def test_the_default_policy_never_touches_a_carrier_at_the_losing_shapes(monkeypatch, t) -> None:
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()
    seen = []
    rec = _TritonRecorder()
    monkeypatch.setattr(moe_finalize, "_carrier", lambda name: seen.append(name))
    monkeypatch.setattr(moe_finalize, "_decode_finalize", rec)
    monkeypatch.setattr(moe_finalize, "plan", lambda *a: _p(t))
    x, idx, pr = _tensors(t)
    moe_finalize.launch(x, idx, pr)
    assert seen == []                               # no TileLang import on the hot path
    assert len(rec.calls) == 1


def test_force_and_legacy_are_still_reachable(monkeypatch) -> None:
    monkeypatch.setenv(moe_finalize._TL_ENV, "1")
    moe_finalize.reset_for_tests()
    assert moe_finalize.tl_mode() == "force"
    assert moe_finalize._tilelang_carrier(_p(16)) is grid
    monkeypatch.setenv(moe_finalize._TL_CARRIER_ENV, "legacy")
    moe_finalize.reset_for_tests()
    assert moe_finalize._tilelang_carrier(_p(2)) is moe_finalize_tl


def test_the_mode_is_read_once_per_process(monkeypatch) -> None:
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()
    assert moe_finalize.tl_mode() == "default"
    monkeypatch.setenv(moe_finalize._TL_ENV, "0")
    assert moe_finalize.tl_mode() == "default"      # cached, not re-read
    moe_finalize.reset_for_tests()
    assert moe_finalize.tl_mode() == "off"


def test_the_band_rule_and_the_plan_contract_do_not_move() -> None:
    """The flip changes the kernel, not the capability: the Triton band is still ``t <= 16``."""
    for t in (1, 2, 4, 8, 16, 17, 64):
        assert moe_finalize.band_for(t, H) == grid.band_for(t, H)
    assert moe_finalize.metrics()["tl"]["mode"] == "default"
    assert moe_finalize.metrics()["band"]["band_t"] == moe_finalize.BAND_T


def test_the_counters_separate_selected_from_fired(monkeypatch) -> None:
    """P9: ``tl_calls`` moves on selection; ``tl_fired`` only after the carrier launched."""
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()

    class _Declines(_FakeCarrier):
        def supported(self, x, idx, pr):
            return False

    fake = _Declines()
    rec = _TritonRecorder()
    monkeypatch.setattr(moe_finalize, "_carrier", lambda name: fake)
    monkeypatch.setattr(moe_finalize, "_decode_finalize", rec)
    monkeypatch.setattr(moe_finalize, "plan", lambda *a: _p(2))
    x, idx, pr = _tensors(2)
    moe_finalize.launch(x, idx, pr)
    assert (moe_finalize.metrics()["tl_calls"], moe_finalize.metrics()["tl_fired"]) == (1, 0)
    assert len(rec.calls) == 1                       # Triton served the declined call

    working = _FakeCarrier()
    monkeypatch.setattr(moe_finalize, "_carrier", lambda name: working)
    moe_finalize.launch(x, idx, pr)
    assert (moe_finalize.metrics()["tl_calls"], moe_finalize.metrics()["tl_fired"]) == (2, 1)
    assert working.launch_calls == 1


def test_the_counters_are_published_next_to_the_mode(monkeypatch) -> None:
    monkeypatch.delenv(moe_finalize._TL_ENV, raising=False)
    moe_finalize.reset_for_tests()
    tl = moe_finalize.metrics()["tl"]
    for key in ("mode", "switch", "win_tokens", "tl_calls", "tl_fired"):
        assert key in tl, key
    assert tl["mode"] == "default"
    assert tl["win_tokens"] == [2]
    assert tl["tl_calls"] == 0 and tl["tl_fired"] == 0


# --------------------------------------------------------------------------- T1: device bitwise
def _npu_usable() -> bool:
    if not is_npu_available():
        return False
    try:
        del_a = torch.zeros((1,), dtype=torch.float32, device="npu")  # noqa: F841
        return True
    except Exception:
        return False


_HAVE_NPU = _npu_usable()


@pytest.mark.npu
@pytest.mark.skipif(not _HAVE_NPU, reason="no usable Ascend NPU: the TileLang carrier cannot run")
@pytest.mark.parametrize("t", [2, 4, 8, 16])
def test_tilelang_out_equals_triton_bitwise(monkeypatch, t) -> None:
    """``torch.equal`` on the finalize output, TileLang against the Triton carrier.

    Device check (T1 for this flip); T=2 is the flipped shape, 4/8/16 are measured here so the
    retirement gate in the note can reuse the same test.  Repro:
    ``ASCEND_RT_VISIBLE_DEVICES=0 .work/qwen4/venv/bin/python -m pytest
    tests/test_tl_default_moe_finalize.py -q``.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    x = torch.randn((t * K, H), dtype=torch.bfloat16, generator=gen).npu()
    idx = torch.randint(0, t * K, (t * K,), generator=gen, dtype=torch.int32).npu()
    pr = torch.rand((t, K), dtype=torch.float32, generator=gen).to(torch.bfloat16).npu()
    p = moe_finalize.plan(x, idx, pr)
    assert p is not None
    ref = torch.empty((t, H), dtype=torch.bfloat16, device=x.device)
    moe_finalize._decode_finalize[(p["P"],)](x, idx, pr, ref,
                                             N=p["N"], KK=p["K"], NB=p["NB"], W=p["W"])
    out = grid.launch(x, idx, pr)                   # the shape under test
    torch.npu.synchronize()
    n_diff = int((out.view(torch.int16) != ref.view(torch.int16)).sum().item())
    assert n_diff == 0, f"T={t}: n_diff={n_diff}"
