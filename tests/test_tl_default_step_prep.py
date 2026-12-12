"""``qwen4_step_prep``: the TileLang arm is the **default** for the shapes it wins.

Policy flip 2026-12-11 (``docs/topics/step_ledger.md``).  Measured evidence
(``.work/qwen4/tl_port/bench_stage_kernels.json``, ``ratio_tl_over_triton``, **> 1 = TileLang
slower**, 11 rounds x 100 graph replays):

============================  =================  =========
case                          ratio              verdict
============================  =================  =========
``visible.decode.rows16``     0.716              win (-28 %)
``visible.prefill.rows7681``  1.100              loss
``metadata.decode.16.cr4``    0.694              win (-31 %)
``metadata.prefill.7681``     0.699              win (-30 %)
============================  =================  =========

So: the visible/counts kernel defaults to TileLang **only in the decode band**
(``rows <= VISIBLE_TL_MAX_ROWS``), the metadata builder defaults to TileLang for every shape its
own contract accepts (``metadata_supported``), and ``TILEINFER_STEP_PREP_TL=0`` is the rollback.
``visible.prefill`` is a known-unfinished port: root cause, route and retirement gate are in the
residual-Triton table of the note.

T1 (bitwise) is a device check at the bottom; T2 (dispatch truth) runs on CPU by monkeypatching the
TileLang module and asserting which arm the *production* entry point selects.
"""

from __future__ import annotations

import types

import pytest
import torch

from tileinfer.providers.capability import qwen4_step_prep as step_prep
from tileinfer.utils import is_npu_available

WINNING_VISIBLE = [1, 8, 16, 64, 128]
LOSING_VISIBLE = [129, 512, 1024, 3840, 7681]


@pytest.fixture(autouse=True)
def _clean():
    step_prep._TL.update(module=None, error="", calls=0, tl_calls=0, fallbacks=0,
                         fallback_reason="")
    yield
    step_prep._TL.update(module=None, error="", calls=0, tl_calls=0, fallbacks=0,
                         fallback_reason="")


class _FakeModule:
    def __init__(self):
        self.metadata_calls = 0

    def metadata_supported(self, num_reqs, block_table, slot_mapping):
        return True, ""

    def build_qsa_metadata_tl(self, common_attn_metadata, *args, **kwargs):
        self.metadata_calls += 1
        return ("tl", num_reqs_of(common_attn_metadata))


def num_reqs_of(meta) -> int:
    return int(meta.query_start_loc.shape[0]) - 1


def _meta(num_reqs: int = 4, tokens: int = 16):
    qsl = torch.zeros((num_reqs + 1,), dtype=torch.int32)
    qsl[1:] = torch.arange(1, num_reqs + 1, dtype=torch.int32) * max(1, tokens // num_reqs)
    return types.SimpleNamespace(
        num_actual_tokens=tokens,
        query_start_loc=qsl,
        block_table_tensor=torch.zeros((num_reqs, 8), dtype=torch.int32),
        slot_mapping=torch.zeros((tokens,), dtype=torch.int64),
    )


def _buffers(tokens: int = 16):
    return tuple(torch.zeros((tokens,), dtype=d)
                 for d in (torch.int32, torch.int64, torch.int32, torch.int64))


def _arm(monkeypatch, meta, tl=None, module=None):
    monkeypatch.setattr(step_prep, "tl_module", lambda: module or _FakeModule())
    return step_prep._tl_metadata_arm(meta, *_buffers(), 128, 4, 0, None, 8, tl)


# --------------------------------------------------------------------------- the switch
def test_the_switch_defaults_on(monkeypatch) -> None:
    monkeypatch.delenv(step_prep.TL_ENV, raising=False)
    assert step_prep.tl_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "FALSE", "no", "off", " Off "])
def test_an_explicit_false_is_the_rollback(monkeypatch, value) -> None:
    monkeypatch.setenv(step_prep.TL_ENV, value)
    assert step_prep.tl_enabled() is False


@pytest.mark.parametrize("value", ["1", "true", "on", "", "2", "yes please"])
def test_everything_else_keeps_the_default(monkeypatch, value) -> None:
    monkeypatch.setenv(step_prep.TL_ENV, value)
    assert step_prep.tl_enabled() is True


def test_the_per_call_override_still_wins() -> None:
    """The A/B bench drives both arms through this argument, so it must stay authoritative."""
    assert step_prep.tl_enabled(False) is False
    assert step_prep.tl_enabled(True) is True


# --------------------------------------------------------------------------- the visible predicate
@pytest.mark.parametrize("rows", WINNING_VISIBLE)
def test_the_visible_band_is_the_decode_band(rows) -> None:
    assert step_prep.visible_tl_wins(rows) is True


@pytest.mark.parametrize("rows", LOSING_VISIBLE)
def test_the_visible_kernel_keeps_triton_in_prefill(rows) -> None:
    """``visible.prefill.rows7681`` is 1.100x Triton: the same kernel, a shape it loses on."""
    assert step_prep.visible_tl_wins(rows) is False


@pytest.mark.parametrize("rows", [0, -1, -7681])
def test_a_non_positive_row_count_is_never_a_win(rows) -> None:
    assert step_prep.visible_tl_wins(rows) is False


def test_the_visible_gate_is_wired_into_the_launch() -> None:
    """The predicate must be *in* the dispatch, not only a function next to it."""
    src = open(step_prep.__file__, encoding="utf-8").read()
    assert "if tl_enabled(tl) and visible_tl_wins(rows):" in src
    assert step_prep.VISIBLE_TL_MAX_ROWS == 128


# --------------------------------------------------------------------------- T2: dispatch truth
def test_no_env_sends_metadata_through_tilelang(monkeypatch) -> None:
    monkeypatch.delenv(step_prep.TL_ENV, raising=False)
    out = _arm(monkeypatch, _meta(4, 16))
    assert out == ("tl", 4)
    assert step_prep._TL["tl_calls"] == 1


@pytest.mark.parametrize("num_reqs,tokens", [(16, 16), (16, 7681), (8, 1032)])
def test_every_supported_metadata_shape_uses_tilelang(monkeypatch, num_reqs, tokens) -> None:
    monkeypatch.delenv(step_prep.TL_ENV, raising=False)
    assert _arm(monkeypatch, _meta(num_reqs, tokens))[0] == "tl"


def test_rollback_restores_the_triton_arm_exactly(monkeypatch) -> None:
    monkeypatch.setenv(step_prep.TL_ENV, "0")
    assert _arm(monkeypatch, _meta(4, 16)) is None       # the caller then runs its Triton kernel
    assert step_prep._TL["tl_calls"] == 0


def test_an_unsupported_metadata_shape_falls_back_to_triton(monkeypatch) -> None:
    class _Refuses(_FakeModule):
        def metadata_supported(self, num_reqs, block_table, slot_mapping):
            return False, "num_reqs exceeds the compiled request capacity"

    monkeypatch.delenv(step_prep.TL_ENV, raising=False)
    assert _arm(monkeypatch, _meta(4, 16), module=_Refuses()) is None
    assert "capacity" in step_prep._TL["fallback_reason"]


def test_a_raising_carrier_falls_back_and_never_loses_the_step(monkeypatch) -> None:
    class _Raises(_FakeModule):
        def build_qsa_metadata_tl(self, *a, **kw):
            raise RuntimeError("compile failed")

    monkeypatch.delenv(step_prep.TL_ENV, raising=False)
    assert _arm(monkeypatch, _meta(4, 16), module=_Raises()) is None
    assert "compile failed" in step_prep._TL["fallback_reason"]


def test_the_state_line_publishes_the_policy() -> None:
    st = step_prep.tl_state()
    assert st["switch"] == step_prep.TL_ENV
    assert st["enabled"] is True
    assert st["visible_max_rows"] == 128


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
@pytest.mark.skipif(not _HAVE_NPU, reason="no usable Ascend NPU: the TileLang arm cannot run")
@pytest.mark.parametrize("rows", [1, 8, 16, 64, 128])
def test_tilelang_visible_counts_equal_triton_bitwise(rows) -> None:
    """``torch.equal`` on both outputs, TileLang against the Triton kernel, decode band only.

    Device check (T1 for this flip).  Repro: ``ASCEND_RT_VISIBLE_DEVICES=0
    .work/qwen4/venv/bin/python -m pytest tests/test_tl_default_step_prep.py -q``.
    """
    gen = torch.Generator(device="cpu").manual_seed(20261211)
    num_reqs = 16
    t2r = torch.randint(0, num_reqs, (rows,), generator=gen, dtype=torch.int32).npu()
    pos = torch.randint(0, 32768, (rows,), generator=gen, dtype=torch.int64).npu()
    seq = torch.randint(1, 32768, (num_reqs,), generator=gen, dtype=torch.int32).npu()
    tl_vis, tl_cnt = step_prep.launch_visible_counts(t2r, pos, seq, rows, 512, 4, tl=True)
    tri_vis, tri_cnt = step_prep.launch_visible_counts(t2r, pos, seq, rows, 512, 4, tl=False)
    torch.npu.synchronize()
    assert torch.equal(tl_vis, tri_vis) and torch.equal(tl_cnt, tri_cnt)
