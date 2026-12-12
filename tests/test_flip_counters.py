"""P9 effectiveness counters: "flipped" vs "fired", on CPU, with no device.

The 2026-12-11 audit's second finding was that none of the three TileLang carriers exposed a
firing counter, so a default flip could be installed, claimed and still never run.  This file
pins the durable fix:

* ``hc_combine`` / ``moe_finalize`` providers: ``tl_calls`` (selected) and ``tl_fired``
  (launched) exist, move independently, and are exported next to the ``tl.mode`` string (their
  own tests in ``test_tl_default_*`` also exercise the dispatch);
* ``qwen4_step_prep``: a **synthetic call** moves both counters in plain Python -- no NPU is
  needed because the counters are bumped around the carrier call, not read from the device --
  and its observed ``rows`` histogram is populated;
* ``bridge/metrics.py``: the dump carries a ``step_prep`` block with ``calls`` / ``tl_calls`` /
  ``tl_fired`` / ``rows_min`` / ``rows_max`` / ``rows_hist`` (it had **no block at all** before).

Nothing here touches vLLM, vllm-ascend or a device.
"""

from __future__ import annotations

import types

import pytest
import torch

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_step_prep as bridge_step_prep
from tileinfer.providers.capability import qwen4_step_prep as step_prep


@pytest.fixture(autouse=True)
def _clean():
    step_prep._TL.update(module=None, error="", calls=0, tl_calls=0, tl_fired=0, fallbacks=0,
                         fallback_reason="", rows_min=None, rows_max=None, rows_hist={})
    yield
    step_prep._TL.update(module=None, error="", calls=0, tl_calls=0, tl_fired=0, fallbacks=0,
                         fallback_reason="", rows_min=None, rows_max=None, rows_hist={})
    metrics.record_step_prep(None)


def _meta(num_reqs: int, tokens: int = 16):
    qsl = torch.arange(num_reqs + 1, dtype=torch.int32)
    return types.SimpleNamespace(
        query_start_loc=qsl,
        query_start_loc_cpu=qsl,
        num_actual_tokens=tokens,
        block_table_tensor=torch.zeros((num_reqs, 1), dtype=torch.int32),
        slot_mapping=torch.zeros((tokens,), dtype=torch.int64),
        seq_lens=torch.ones((tokens,), dtype=torch.int32),
    )


class _FakeCarrier:
    """Stands in for ``qwen4_step_prep_tl``: both entry points return a marker."""

    def metadata_supported(self, num_reqs, block_table, slot_mapping):
        return True, ""

    def build_qsa_metadata_tl(self, common_attn_metadata, *args, **kwargs):
        return ("tl-meta", int(common_attn_metadata.query_start_loc.shape[0]) - 1)

    def launch_visible_counts_tl(self, *args, **kwargs):
        return ("tl-visible", "tl-counts")


class _SpyKernel:
    """The Triton kernel the rollback arm would call; must not be reached on the TL arm."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


class _NpuLike:
    """Only ``device.type`` is read before the fake carrier returns; no device op happens."""

    device = types.SimpleNamespace(type="npu")

    def numel(self):
        return 8


def test_a_synthetic_metadata_call_moves_tl_calls_and_tl_fired(monkeypatch) -> None:
    fake = _FakeCarrier()
    monkeypatch.setattr(step_prep, "tl_module", lambda: fake)
    spy = _SpyKernel()
    build = step_prep.make_build_qsa_metadata(spy)
    out = build(_meta(4), None, None, None, None, storage_block_size=128, compress_ratio=4)
    assert out == ("tl-meta", 4)
    assert spy.calls == []                             # no Triton launch

    st = step_prep.tl_state()
    assert st["calls"] == 1                            # the seam was entered
    assert st["tl_calls"] == 1                         # the TL path was selected
    assert st["tl_fired"] == 1                         # and the carrier call returned
    assert st["rows_min"] == 4 and st["rows_max"] == 4
    assert st["rows_hist"] == {"4": 1}


def test_two_metadata_calls_are_the_two_metadata_hits_of_a_step(monkeypatch) -> None:
    monkeypatch.setattr(step_prep, "tl_module", lambda: _FakeCarrier())
    build = step_prep.make_build_qsa_metadata(_SpyKernel())
    for _ in range(2):
        build(_meta(8), None, None, None, None, storage_block_size=128, compress_ratio=4)
    st = step_prep.tl_state()
    assert (st["calls"], st["tl_calls"], st["tl_fired"]) == (2, 2, 2)
    assert st["rows_hist"] == {"8": 2}


def test_the_visible_call_moves_the_same_counters(monkeypatch) -> None:
    monkeypatch.setattr(step_prep, "tl_module", lambda: _FakeCarrier())
    visible, counts = step_prep.launch_visible_counts(
        _NpuLike(), _NpuLike(), _NpuLike(), 8, 512, 4, out=("v", "c"))
    assert (visible, counts) == ("tl-visible", "tl-counts")
    st = step_prep.tl_state()
    assert (st["calls"], st["tl_calls"], st["tl_fired"]) == (1, 1, 1)
    assert st["rows_hist"] == {"8": 1}


def test_a_raising_carrier_is_selected_but_not_fired(monkeypatch) -> None:
    class _Raises(_FakeCarrier):
        def build_qsa_metadata_tl(self, *a, **kw):
            raise RuntimeError("compile failed")

    monkeypatch.setattr(step_prep, "tl_module", lambda: _Raises())
    # Call the arm directly: through ``make_build_qsa_metadata`` a ``None`` result would fall
    # through to the Triton metadata builder, which needs buffers this CPU test does not build.
    assert step_prep._tl_metadata_arm(
        _meta(4), None, None, None, None, 128, 4, 0, None, None, None) is None
    st = step_prep.tl_state()
    assert st["tl_calls"] == 1 and st["tl_fired"] == 0
    assert "compile failed" in st["fallback_reason"]


def test_the_metrics_dump_now_carries_the_step_prep_block() -> None:
    metrics.record_step_prep(bridge_step_prep.metrics)
    block = metrics.COUNTERS.snapshot()["step_prep"]
    for key in ("calls", "tl_calls", "tl_fired", "rows_min", "rows_max", "rows_hist",
                "tl", "health"):
        assert key in block, key
    for key in ("switch", "enabled", "tl_calls", "tl_fired", "rows_hist"):
        assert key in block["tl"], key
    assert block["tl_calls"] == block["tl"]["tl_calls"]
    assert block["tl_fired"] == block["tl"]["tl_fired"]


def test_the_dump_block_reports_the_observed_rows(monkeypatch) -> None:
    monkeypatch.setattr(step_prep, "tl_module", lambda: _FakeCarrier())
    build = step_prep.make_build_qsa_metadata(_SpyKernel())
    build(_meta(4), None, None, None, None, storage_block_size=128, compress_ratio=4)
    build(_meta(16), None, None, None, None, storage_block_size=128, compress_ratio=4)
    metrics.record_step_prep(bridge_step_prep.metrics)
    block = metrics.COUNTERS.snapshot()["step_prep"]
    assert block["calls"] == 2 and block["tl_fired"] == 2
    assert block["rows_min"] == 4 and block["rows_max"] == 16
    assert block["rows_hist"] == {"4": 1, "16": 1}
