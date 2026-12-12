"""P1 (``TILEINFER_QWEN4_INDEXER_BYPASS``) and P3 (``TILEINFER_QWEN4_COMPRESS_SKIP``).

What these tests are allowed to prove on a CPU box, and what they are not
-----------------------------------------------------------------------
Proved here: both gates' truth tables, their fail-closed branches (missing config, missing host
lengths, width mismatch, graph capture), the *arithmetic* of the replacement fill (the vendor
packing kernel transcribed), the equivalence "a full selection packs the same buffer the real
sparse selection packs" plus a counterexample showing that assertion can go red, the two
``metrics`` blocks, and that an off arm leaves the vendor call path byte-identical.

Not proved here: that the vendor kernel really emits ``0..n-1`` on a card.  That claim comes from
the CANN sources (``lightning_indexer_v2_fast_topk.h`` Arange + stable GT/EQ compaction;
``lightning_indexer_v2_fast_service_vector_arch35.h`` gather at ascending positions) and is
restated in the provider docstring; a device check needs the card this task must not touch.
"""

from __future__ import annotations

import hashlib
import importlib.abc
import importlib.machinery
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import types
from typing import Any, Dict, List

import pytest
import torch

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_indexer_bypass as bridge
from tileinfer.providers.capability import qwen4_indexer_bypass as P

ROOT = pathlib.Path(__file__).resolve().parents[1]
PINNED_PLAN_ID = "9126628fda14f7e5"
FIXTURE = ROOT / "tests" / "fixtures" / "qwen4_serve_plan.json"

TOPK = 2048
RATIO = 4
BLOCK_TOPK = TOPK // RATIO          # 512
WIDTH = P.selection_width(TOPK, RATIO)   # 2051


# ---------------------------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Every test starts from an uninstalled bridge with both switches unset."""
    for name in (
        P.ENV_ENABLE,
        P.ENV_COMPRESS_SKIP,
        P.ENV_DISABLE,
        P.ENV_DISABLE_COMPRESS,
        "TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(metrics, "_INDEXER_BYPASS_PROVIDER", None, raising=False)
    monkeypatch.setattr(metrics, "_COMPRESS_SKIP_PROVIDER", None, raising=False)
    bridge.reset_for_tests()
    metrics.reset()
    yield
    bridge.reset_for_tests()


def _v(rows: List[int]) -> torch.Tensor:
    return torch.tensor(rows, dtype=torch.int64)


class Step:
    """The host fields of one step's indexer metadata (only what the gates read)."""

    def __init__(
        self,
        *,
        positions: List[int],
        seq_lens: List[int],
        token_to_req: List[int],
        max_seq_len: int | None,
        num_prefills: int = 0,
        max_query_len: int | None = 1,
        query_lens: List[int] | None = None,
        exact: bool = True,
    ) -> None:
        self.logical_positions = _v(positions)
        self.seq_lens = _v(seq_lens)
        self.token_to_req = _v(token_to_req)
        self.max_seq_len = max_seq_len
        self.num_actual_tokens = len(positions)
        self.num_prefills = num_prefills
        self.max_query_len = max_query_len
        if query_lens is not None:
            bridge.attach_step_metadata(
                self, seq_lens_host=seq_lens, query_lens_host=query_lens, seq_lens_exact=exact
            )


def _decide(**kwargs) -> P.Decision:
    base: Dict[str, Any] = dict(
        enabled=True,
        site=P.SITE_CHAIN,
        rows=1,
        token_topk=TOPK,
        compress_ratio=RATIO,
        max_seq_len=1024,
        out_width=WIDTH,
    )
    base.update(kwargs)
    return P.decide_indexer_bypass(**base)


# ---------------------------------------------------------------------------------------------
# P1 truth table
# ---------------------------------------------------------------------------------------------
def test_p1_bypasses_exactly_at_the_budget_boundary() -> None:
    """``ceil(2048/4) == 512 == block_topk``: the selection has nothing left to drop."""
    decision = _decide(max_seq_len=TOPK)
    assert decision.ok and decision.reason == P.R_OK
    assert decision.budget == BLOCK_TOPK
    assert decision.bound == BLOCK_TOPK


def test_p1_does_not_bypass_one_token_past_the_budget() -> None:
    decision = _decide(max_seq_len=TOPK + 1)
    assert not decision.ok and decision.reason == P.R_OVER_BUDGET
    assert decision.bound == BLOCK_TOPK + 1


@pytest.mark.parametrize("length", [2049, 4096, 8192, 32768])
def test_p1_does_not_bypass_past_the_budget(length: int) -> None:
    assert not _decide(max_seq_len=length).ok


def test_p1_small_context_bypasses() -> None:
    """The shipped ISL/OSL (1024 + 128) is inside the budget by 4x."""
    assert _decide(max_seq_len=1152).ok


def test_p1_a_smaller_token_topk_disables_the_bypass() -> None:
    """``block_topk`` 512 -> 256 does not cover 1500 tokens any more."""
    decision = _decide(token_topk=1024, max_seq_len=1500, out_width=P.selection_width(1024, RATIO))
    assert not decision.ok and decision.reason == P.R_OVER_BUDGET
    assert decision.budget == 256


def test_p1_a_larger_compress_ratio_disables_the_bypass() -> None:
    """ratio 4 -> 16 keeps divisibility but shrinks the block budget to 128."""
    ratio = 16
    decision = _decide(compress_ratio=ratio, max_seq_len=4096,
                       out_width=P.selection_width(TOPK, ratio))
    assert not decision.ok and decision.reason == P.R_OVER_BUDGET
    assert decision.budget == TOPK // ratio


def test_p1_a_width_from_another_ratio_fails_closed() -> None:
    """The caller's buffer is sized by the *old* ratio: never write into it."""
    decision = _decide(compress_ratio=16, max_seq_len=64)
    assert not decision.ok and decision.reason == P.R_WIDTH_MISMATCH


def test_p1_switch_off_is_reported_as_switch_off() -> None:
    decision = _decide(enabled=False)
    assert not decision.ok and decision.reason == P.R_SWITCH_OFF


def test_p1_missing_max_seq_len_fails_closed() -> None:
    """No host bound means no decision: the docstring's "no D2H" rule forbids reading it back."""
    for value in (None, -1, "1024", 3.5, torch.tensor(1024)):
        assert _decide(max_seq_len=value).reason == P.R_NO_MAX_SEQ_LEN


def test_p1_zero_rows_fails_closed() -> None:
    assert _decide(rows=0).reason == P.R_BAD_ROWS


def test_p1_a_topk_that_does_not_divide_by_the_ratio_fails_closed() -> None:
    decision = _decide(token_topk=2050)
    assert not decision.ok and decision.reason == P.R_RATIO_NOT_DIVISIBLE


def test_p1_a_non_positive_ratio_fails_closed() -> None:
    assert _decide(compress_ratio=0).reason == P.R_BAD_COMPRESS_RATIO


def test_p1_an_unknown_site_fails_closed() -> None:
    assert _decide(site="elsewhere").reason == P.R_BAD_SITE


# ---------------------------------------------------------------------------------------------
# P1 under graph capture: the frozen-branch gate
# ---------------------------------------------------------------------------------------------
def test_p1_graph_frozen_without_a_model_bound_fails_closed() -> None:
    decision = _decide(graph_frozen=True, max_model_len=None)
    assert not decision.ok and decision.reason == P.R_GRAPH_NO_MODEL_BOUND


def test_p1_graph_frozen_on_the_shipped_context_fails_closed() -> None:
    """``max_model_len=32768``: a bypass captured now would be replayed at 32k.  This is the
    answer for the deployed configuration, and it must be a *refusal*, not a bypass."""
    decision = _decide(graph_frozen=True, max_model_len=32768)
    assert not decision.ok and decision.reason == P.R_MODEL_OVER_BUDGET


def test_p1_graph_frozen_with_a_model_that_fits_bypasses() -> None:
    """The one graph-invariant case: the model itself cannot leave the budget."""
    decision = _decide(graph_frozen=True, max_model_len=TOPK, max_seq_len=1024)
    assert decision.ok and decision.reason == P.R_OK


def test_p1_metadata_site_agrees_with_the_chain_site() -> None:
    """The two sites must answer alike: the metadata tensor is LI's argument.

    A step that skipped the metadata op but still launched LI would feed it a stale tensor; a
    step that skipped LI but still built the metadata op would waste 89 us.  Both are checked
    against the same argument tuples, including the frozen ones.
    """
    cases = [
        dict(max_seq_len=1024),
        dict(max_seq_len=2049),
        dict(max_seq_len=1024, graph_frozen=True, max_model_len=32768),
        dict(max_seq_len=1024, graph_frozen=True, max_model_len=2048),
        dict(enabled=False),
        dict(max_seq_len=None),
    ]
    for case in cases:
        chain = _decide(site=P.SITE_CHAIN, **case)
        meta = _decide(site=P.SITE_METADATA, **case)
        assert (chain.ok, chain.reason) == (meta.ok, meta.reason), case


# ---------------------------------------------------------------------------------------------
# The fill: vendor packing kernel arithmetic
# ---------------------------------------------------------------------------------------------
def test_pack_full_selection_matches_the_vendor_layout() -> None:
    """pos 6 / len 7: one complete group (0) plus the three residual tokens 4,5,6."""
    packed = P.full_selection_rows(
        positions=_v([6]), lengths=_v([7]), token_to_req=_v([0]),
        compress_ratio=RATIO, token_topk=TOPK,
    )
    assert packed.dtype == torch.int32
    assert tuple(packed.shape) == (1, WIDTH)
    row = packed[0].tolist()
    assert row[0] == 0, "one complete group, in the group columns"
    assert row[1:BLOCK_TOPK] == [-1] * (BLOCK_TOPK - 1)
    # The residual tokens live at columns block_topk .. block_topk + ratio - 2 (not right after
    # the groups): the vendor's OUTPUT_WIDTH is block_topk + compress_ratio - 1 for this reason.
    assert row[BLOCK_TOPK:BLOCK_TOPK + 3] == [4, 5, 6]
    assert row[BLOCK_TOPK + 3:] == [-1] * (WIDTH - BLOCK_TOPK - 3)


def test_pack_padded_row_is_all_minus_one() -> None:
    """A ``-1`` logical position writes nothing: exactly what the vendor kernel stores."""
    packed = P.full_selection_rows(
        positions=_v([-1]), lengths=_v([0]), token_to_req=_v([-1]),
        compress_ratio=RATIO, token_topk=TOPK,
    )
    assert packed[0].tolist() == [-1] * WIDTH


def test_pack_uses_the_request_length_not_the_position() -> None:
    """A padded/garbage position cannot invent groups: the request length clamps them."""
    packed = P.full_selection_rows(
        positions=_v([40]), lengths=_v([5]), token_to_req=_v([0]),
        compress_ratio=RATIO, token_topk=TOPK,
    )
    row = packed[0].tolist()
    assert row[0] == 0 and row[1] == -1, "the position cannot invent a second group"
    assert row[BLOCK_TOPK:BLOCK_TOPK + 3] == [-1, -1, -1], (
        "the tail of a 5-token request is not visible from position 40"
    )


def test_pack_maps_every_row_through_its_own_request() -> None:
    """Two rows of two requests: the request mapping decides the group count of each row."""
    packed = P.full_selection_rows(
        positions=_v([6, 10]), lengths=_v([7, 64]), token_to_req=_v([0, 1]),
        compress_ratio=RATIO, token_topk=TOPK,
    )
    first, second = packed[0].tolist(), packed[1].tolist()
    assert first[0] == 0 and first[1] == -1
    assert first[BLOCK_TOPK:BLOCK_TOPK + 3] == [4, 5, 6]
    # row 1: pos 10, len 64 -> 2 complete groups (0,1) and the residual tokens 8,9,10
    assert second[0:2] == [0, 1] and second[2] == -1
    assert second[BLOCK_TOPK:BLOCK_TOPK + 3] == [8, 9, 10]


def test_pack_rejects_a_selection_of_the_wrong_width() -> None:
    with pytest.raises(ValueError):
        P.pack_rows(
            positions=_v([6]), lengths=_v([7]), token_to_req=_v([0]),
            compress_ratio=RATIO, token_topk=TOPK,
            indices=torch.zeros((1, BLOCK_TOPK - 1), dtype=torch.int64),
        )


# ---------------------------------------------------------------------------------------------
# Equivalence: a full selection packs what the real sparse selection packs
# ---------------------------------------------------------------------------------------------
def _two_rows(candidates: int) -> Dict[str, torch.Tensor]:
    rows, ratio, topk = 2, RATIO, TOPK
    del topk
    positions = torch.tensor([ratio * (candidates - 1) + 2, ratio * 2 + 1], dtype=torch.int64)
    lengths = torch.tensor([ratio * candidates, ratio * 3], dtype=torch.int64)
    token_to_req = torch.tensor([0, 1], dtype=torch.int64)
    keys = torch.rand(rows, candidates, generator=torch.Generator().manual_seed(7))
    return {
        "positions": positions,
        "lengths": lengths,
        "token_to_req": token_to_req,
        "keys": keys,
    }


def test_a_full_selection_is_bitwise_the_sparse_selection() -> None:
    """The W-tier claim: when the candidate set fits in ``block_topk``, real top-k == identity.

    ``sparse_selection_rows`` runs the model of LI's selection (Arange seed, stable GT/EQ
    compaction) over random keys and packs it with the *vendor* packing arithmetic; the bypass
    arm packs the identity.  Equal int32 buffers, not "equal sets".
    """
    data = _two_rows(candidates=BLOCK_TOPK)
    real = P.sparse_selection_rows(
        keys=data["keys"], positions=data["positions"], lengths=data["lengths"],
        token_to_req=data["token_to_req"], compress_ratio=RATIO, token_topk=TOPK,
    )
    bypass = P.full_selection_rows(
        positions=data["positions"], lengths=data["lengths"],
        token_to_req=data["token_to_req"], compress_ratio=RATIO, token_topk=TOPK,
    )
    assert torch.equal(real, bypass)


def test_the_equivalence_assertion_can_go_red() -> None:
    """Counterexample, so the test above is not vacuous: one candidate too many and the real
    selection drops blocks the identity would keep."""
    data = _two_rows(candidates=BLOCK_TOPK + 4)
    real = P.sparse_selection_rows(
        keys=data["keys"], positions=data["positions"], lengths=data["lengths"],
        token_to_req=data["token_to_req"], compress_ratio=RATIO, token_topk=TOPK,
    )
    bypass = P.full_selection_rows(
        positions=data["positions"], lengths=data["lengths"],
        token_to_req=data["token_to_req"], compress_ratio=RATIO, token_topk=TOPK,
    )
    assert not torch.equal(real, bypass)
    assert bool((real[0, :BLOCK_TOPK] != bypass[0, :BLOCK_TOPK]).any()), (
        "the difference must be in the group columns, not in the residual tail"
    )


def test_the_sparse_model_keeps_the_ascending_order() -> None:
    """LI seeds ``Arange`` and compacts strictly-greater before equal positions, so a full
    selection is globally ascending -- the property GBSA's sparse-geometry code assumes."""
    keys = torch.rand(1, BLOCK_TOPK, generator=torch.Generator().manual_seed(11))
    ids = P.stable_ascending_topk(keys[0], BLOCK_TOPK)
    assert int(ids.numel()) == BLOCK_TOPK
    assert torch.equal(ids, torch.arange(BLOCK_TOPK))


# ---------------------------------------------------------------------------------------------
# P3 truth table
# ---------------------------------------------------------------------------------------------
def _compress(**kwargs) -> P.Decision:
    base: Dict[str, Any] = dict(
        enabled=True, rows=1, compress_ratio=RATIO, num_prefills=0, max_query_len=1,
        seq_lens_host=[1023], seq_lens_exact=True, query_lens_host=[1],
    )
    base.update(kwargs)
    return P.decide_compress_skip(**base)


def test_p3_skips_when_no_group_completes() -> None:
    decision = _compress(seq_lens_host=[1023])
    assert decision.ok and decision.reason == P.R_OK


@pytest.mark.parametrize("length", [4, 128, 1024, 1152])
def test_p3_does_not_skip_when_a_group_completes(length: int) -> None:
    decision = _compress(seq_lens_host=[length])
    assert not decision.ok and decision.reason == P.R_GROUP_COMPLETES


def test_p3_always_fails_closed_under_graph_capture() -> None:
    """'No group this step' advances on every replay: a frozen skip would stop compressing."""
    decision = _compress(graph_frozen=True)
    assert not decision.ok and decision.reason == P.R_GRAPH_FROZEN


def test_p3_prefill_rows_fail_closed() -> None:
    decision = _compress(num_prefills=1)
    assert not decision.ok and decision.reason == P.R_PREFILL_ROWS


def test_p3_multi_token_rows_fail_closed() -> None:
    decision = _compress(max_query_len=2, rows=2, query_lens_host=[2], seq_lens_host=[1023])
    assert not decision.ok and decision.reason == P.R_NOT_SINGLE_TOKEN


def test_p3_an_upper_bound_is_not_enough() -> None:
    """Under async spec decode the host length is optimistic and can hide a completed group."""
    decision = _compress(seq_lens_exact=False)
    assert not decision.ok and decision.reason == P.R_SEQ_LENS_NOT_EXACT


def test_p3_without_host_lengths_fails_closed() -> None:
    assert _compress(seq_lens_host=None).reason == P.R_NO_SEQ_LENS


def test_p3_ignores_requests_that_write_no_token() -> None:
    """Graph padding appends requests with zero query rows; their length cannot complete a
    group for this step because they produce no row at all."""
    decision = _compress(rows=1, seq_lens_host=[1023, 1024], query_lens_host=[1, 0])
    assert decision.ok and decision.reason == P.R_OK


def test_p3_a_row_count_that_disagrees_with_the_host_lens_fails_closed() -> None:
    decision = _compress(rows=3, seq_lens_host=[1023, 1023], query_lens_host=[1, 1])
    assert not decision.ok and decision.reason == P.R_ROWS_MISMATCH


def test_p3_switch_off_is_reported_as_switch_off() -> None:
    assert _compress(enabled=False).reason == P.R_SWITCH_OFF


def test_p3_no_work_outputs_are_the_bytes_the_kernel_would_write() -> None:
    pooled, first = P.zeros_outputs(4, 128, torch.bfloat16, torch.device("cpu"))
    assert tuple(pooled.shape) == (4, 1, 128) and pooled.dtype == torch.bfloat16
    assert tuple(first.shape) == (4, 3) and first.dtype == torch.int64
    assert float(pooled.abs().max()) == 0.0 and int(first.abs().max()) == 0


# ---------------------------------------------------------------------------------------------
# bridge: switches, install, counters
# ---------------------------------------------------------------------------------------------
class FakeVendor:
    """The four vendor symbols the bridge binds, with call counters."""

    def __init__(self) -> None:
        self.select_calls = 0
        self.compress_calls = 0
        self.prepare_calls = 0
        self.update_calls = 0
        self.build_calls = 0
        self.last_out: Any = None
        self.modules: Dict[str, types.ModuleType] = {}

    def install_into(self, monkeypatch: pytest.MonkeyPatch) -> None:
        vendor = self

        qsa = types.ModuleType("vllm_ascend.models.qwen4_exp.qsa")

        def select(query, cache, metadata, token_topk, compress_ratio, out=None):
            vendor.select_calls += 1
            vendor.last_out = out
            if out is not None:
                out.fill_(-7)
            return out

        def compress(raw_keys, raw_positions, state, block_table, token_to_req, qsl,
                     logical_positions, slots, ratio, rope_cache=None, **kwargs):
            vendor.compress_calls += 1
            return (torch.full((int(raw_keys.shape[0]), 1, int(raw_keys.shape[-1])), 5.0,
                               dtype=raw_keys.dtype),
                    torch.full((int(raw_keys.shape[0]), 3), 5, dtype=torch.int64))

        class AscendQSAIndexer:
            compress_ratio = RATIO

            def _update_and_compress(self, token_k, positions, raw_metadata, compressed):
                vendor.update_calls += 1
                return qsa.qsa_compress_groups_with_ratio(
                    token_k, positions, None, None, torch.zeros(int(token_k.shape[0]),
                                                               dtype=torch.int64),
                    None, None, None, self.compress_ratio,
                )

        qsa.qsa_select_paged_tokens_lightning_v2 = select
        qsa.qsa_compress_groups_with_ratio = compress
        qsa.AscendQSAIndexer = AscendQSAIndexer

        adapter = types.ModuleType("vllm_ascend.models.qwen4_exp.input_adapter")

        class Qwen4ExpPreparedInputAdapter:
            def _prepare_lightning(self, layer, metadata, *, prepared_this_step):
                vendor.prepare_calls += 1
                return "prepared"

        adapter.Qwen4ExpPreparedInputAdapter = Qwen4ExpPreparedInputAdapter

        indexer = types.ModuleType("vllm.models.qwen4_exp.common.qsa_indexer")

        class QSAIndexerMetadataBuilder:
            vllm_config = types.SimpleNamespace(speculative_config=None)

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                vendor.build_calls += 1
                built = Step(positions=[5], seq_lens=[6], token_to_req=[0], max_seq_len=6)
                bridge.stamp_step_metadata(
                    built, common_attn_metadata, speculative=False
                )
                return built

        indexer.QSAIndexerMetadataBuilder = QSAIndexerMetadataBuilder

        for name, module in (
            ("vllm_ascend.models.qwen4_exp.qsa", qsa),
            ("vllm_ascend.models.qwen4_exp.input_adapter", adapter),
            ("vllm.models.qwen4_exp.common.qsa_indexer", indexer),
        ):
            monkeypatch.setitem(sys.modules, name, module)
            self.modules[name] = module


def _fake_layer() -> Any:
    return types.SimpleNamespace(
        indexer=types.SimpleNamespace(token_topk=TOPK, compress_ratio=RATIO)
    )


def test_install_is_off_by_default_and_says_why() -> None:
    result = bridge.install()
    assert result["installed"] is False
    assert P.ENV_ENABLE in result["reason"] and "unset" in result["reason"]


def test_install_refuses_a_misspelled_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "yes-please")
    result = bridge.install()
    assert result["installed"] is False
    assert "not a switch" in result["reason"]


def test_install_fails_closed_without_the_vendor_symbols(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp.qsa",
                        types.ModuleType("vllm_ascend.models.qwen4_exp.qsa"))
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp.input_adapter",
                        types.ModuleType("vllm_ascend.models.qwen4_exp.input_adapter"))
    result = bridge.install()
    assert result["installed"] is False
    assert "no qsa_select_paged_tokens_lightning_v2" in result["reason"]


def test_p1_bypass_skips_the_vendor_chain_and_fills_the_buffer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The end-to-end claim: with the switch on and L inside the budget, LI+prepare+pack do not
    run and the buffer still holds the identity selection."""
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    assert bridge.install()["installed"] is True

    step = Step(positions=[6], seq_lens=[7], token_to_req=[0], max_seq_len=7)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16)
    out = torch.full((1, WIDTH), -99, dtype=torch.int32)
    qsa = vendor.modules["vllm_ascend.models.qwen4_exp.qsa"]
    got = qsa.qsa_select_paged_tokens_lightning_v2(query, None, step, TOPK, RATIO, out)

    assert got is out
    assert vendor.select_calls == 0, "the vendor chain must not launch at all"
    row = out[0].tolist()
    assert row[0] == 0 and row[1:BLOCK_TOPK] == [-1] * (BLOCK_TOPK - 1)
    assert row[BLOCK_TOPK:BLOCK_TOPK + 3] == [4, 5, 6]
    assert row[BLOCK_TOPK + 3:] == [-1] * (WIDTH - BLOCK_TOPK - 3)

    block = bridge.indexer_bypass_metrics()
    assert block["calls"] == 1 and block["bypassed"] == 1
    assert block["skipped_reason"] == P.R_OK and block["errors"] == 0


def test_p1_bypass_clears_rows_the_fill_does_not_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """A caller buffer wider than the live rows must be cleared, as the vendor's fill(-1) does."""
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    step = Step(positions=[6], seq_lens=[7], token_to_req=[0], max_seq_len=7)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16)
    out = torch.full((3, WIDTH), -99, dtype=torch.int32)
    vendor.modules["vllm_ascend.models.qwen4_exp.qsa"].qsa_select_paged_tokens_lightning_v2(
        query, None, step, TOPK, RATIO, out
    )
    assert out[0, 0].item() == 0
    assert out[1].tolist() == [-1] * WIDTH and out[2].tolist() == [-1] * WIDTH


def test_p1_falls_back_to_the_vendor_when_the_step_is_over_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    step = Step(positions=[4096], seq_lens=[4097], token_to_req=[0], max_seq_len=4097)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16)
    out = torch.zeros((1, WIDTH), dtype=torch.int32)
    vendor.modules["vllm_ascend.models.qwen4_exp.qsa"].qsa_select_paged_tokens_lightning_v2(
        query, None, step, TOPK, RATIO, out
    )
    assert vendor.select_calls == 1, "an over-budget step must run the vendor chain"
    block = bridge.indexer_bypass_metrics()
    assert block["bypassed"] == 0 and block["skipped_reason"] == P.R_OVER_BUDGET


def test_p1_on_a_graph_service_falls_back_on_a_decode_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The honest production answer: with ACL graphs the decode step is frozen, so the gate
    refuses and the vendor chain runs.  The counter must say ``max_model_len_over_budget``."""
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "1")
    monkeypatch.setattr(bridge, "max_model_len", lambda: 32768)
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    step = Step(positions=[6], seq_lens=[7], token_to_req=[0], max_seq_len=7)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16)
    out = torch.zeros((1, WIDTH), dtype=torch.int32)
    vendor.modules["vllm_ascend.models.qwen4_exp.qsa"].qsa_select_paged_tokens_lightning_v2(
        query, None, step, TOPK, RATIO, out
    )
    assert vendor.select_calls == 1
    assert bridge.indexer_bypass_metrics()["skipped_reason"] == P.R_MODEL_OVER_BUDGET


def test_p1_metadata_site_skips_the_metadata_op(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    adapter = vendor.modules["vllm_ascend.models.qwen4_exp.input_adapter"]
    step = Step(positions=[6], seq_lens=[7], token_to_req=[0], max_seq_len=7)
    got = adapter.Qwen4ExpPreparedInputAdapter()._prepare_lightning(
        _fake_layer(), step, prepared_this_step=set()
    )
    assert got is None and vendor.prepare_calls == 0
    assert bridge.indexer_bypass_metrics()["bypassed_metadata"] == 1


def test_p1_metadata_site_runs_the_op_for_a_long_context(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    adapter = vendor.modules["vllm_ascend.models.qwen4_exp.input_adapter"]
    step = Step(positions=[8192], seq_lens=[8193], token_to_req=[0], max_seq_len=8193)
    adapter.Qwen4ExpPreparedInputAdapter()._prepare_lightning(
        _fake_layer(), step, prepared_this_step=set()
    )
    assert vendor.prepare_calls == 1


def test_p3_skips_the_launch_and_returns_the_zeros(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_COMPRESS_SKIP, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    assert bridge.install_compress_skip()["installed"] is True
    qsa = vendor.modules["vllm_ascend.models.qwen4_exp.qsa"]
    step = Step(positions=[1022], seq_lens=[1023], token_to_req=[0], max_seq_len=1023,
                query_lens=[1])
    layer = qsa.AscendQSAIndexer()
    keys = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    result = layer._update_and_compress(keys, torch.zeros((1, 1, 3)), step, step)
    assert vendor.compress_calls == 0, "the compress launch must not happen"
    pooled, first = result
    assert float(pooled.abs().max()) == 0.0 and int(first.abs().max()) == 0
    block = bridge.compress_skip_metrics()
    assert block["calls"] == 1 and block["skipped"] == 1


def test_p3_runs_the_launch_when_a_group_completes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_COMPRESS_SKIP, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install_compress_skip()
    qsa = vendor.modules["vllm_ascend.models.qwen4_exp.qsa"]
    step = Step(positions=[1023], seq_lens=[1024], token_to_req=[0], max_seq_len=1024,
                query_lens=[1])
    layer = qsa.AscendQSAIndexer()
    keys = torch.zeros((1, 1, 8), dtype=torch.bfloat16)
    layer._update_and_compress(keys, torch.zeros((1, 1, 3)), step, step)
    assert vendor.compress_calls == 1
    assert bridge.compress_skip_metrics()["skipped_reason"] == P.R_GROUP_COMPLETES


def test_p3_on_a_graph_service_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_COMPRESS_SKIP, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "1")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install_compress_skip()
    qsa = vendor.modules["vllm_ascend.models.qwen4_exp.qsa"]
    step = Step(positions=[1022], seq_lens=[1023], token_to_req=[0], max_seq_len=1023,
                query_lens=[1])
    layer = qsa.AscendQSAIndexer()
    layer._update_and_compress(torch.zeros((1, 1, 8), dtype=torch.bfloat16),
                               torch.zeros((1, 1, 3)), step, step)
    assert vendor.compress_calls == 1
    assert bridge.compress_skip_metrics()["skipped_reason"] == P.R_GRAPH_FROZEN


def test_the_metadata_builder_stamps_the_host_mirrors(monkeypatch: pytest.MonkeyPatch) -> None:
    """P3's whole input is a host vector; without the stamp it must stay blind."""
    monkeypatch.setenv(P.ENV_COMPRESS_SKIP, "1")
    monkeypatch.setenv("TILEINFER_QWEN4_INDEXER_BYPASS_GRAPH", "0")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install_compress_skip()
    indexer = vendor.modules["vllm.models.qwen4_exp.common.qsa_indexer"]
    common = types.SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([1023]),
        query_start_loc_cpu=torch.tensor([0, 1]),
    )
    built = indexer.QSAIndexerMetadataBuilder().build(0, common)
    assert built._tileinfer_seq_lens_host == (1023,)
    assert built._tileinfer_query_lens_host == (1,)
    assert built._tileinfer_seq_lens_exact is True


def test_both_metrics_blocks_are_published(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(P.ENV_ENABLE, "1")
    monkeypatch.setenv(P.ENV_COMPRESS_SKIP, "1")
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    bridge.install()
    bridge.install_compress_skip()
    snapshot = metrics.COUNTERS.snapshot()
    assert set(snapshot["indexer_bypass"]) >= {"calls", "bypassed", "skipped_reason"}
    assert set(snapshot["compress_skip"]) >= {"calls", "skipped", "skipped_reason"}


def test_an_off_arm_publishes_no_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both switches off: the vendor path is untouched and the counters stay at zero."""
    vendor = FakeVendor()
    vendor.install_into(monkeypatch)
    qsa = vendor.modules["vllm_ascend.models.qwen4_exp.qsa"]
    original = qsa.qsa_select_paged_tokens_lightning_v2
    assert bridge.install()["installed"] is False
    assert bridge.install_compress_skip()["installed"] is False
    assert qsa.qsa_select_paged_tokens_lightning_v2 is original, "off must not rebind"
    step = Step(positions=[6], seq_lens=[7], token_to_req=[0], max_seq_len=7)
    query = torch.zeros((1, 8, 256), dtype=torch.bfloat16)
    out = torch.zeros((1, WIDTH), dtype=torch.int32)
    qsa.qsa_select_paged_tokens_lightning_v2(query, None, step, TOPK, RATIO, out)
    assert vendor.select_calls == 1
    assert bridge.indexer_bypass_metrics()["calls"] == 0
    assert bridge.compress_skip_metrics()["calls"] == 0


def test_the_plan_id_does_not_move() -> None:
    """Both modules are default-off bring-up hooks: the shipped plan must still hash the same."""
    pinned = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert pinned["plan_id"] == PINNED_PLAN_ID
    from tileinfer.contracts.plan import Plan

    assert Plan.from_dict(pinned).compute_id() == PINNED_PLAN_ID


# ---------------------------------------------------------------------------------------------
# bit identity: the off arm is the not-installed arm
# ---------------------------------------------------------------------------------------------
_SCRIPT = textwrap.dedent(
    """
    import hashlib, sys, types, torch

    BLOCK = "--block" in sys.argv

    if BLOCK:
        import importlib.abc, importlib.machinery

        class _Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "tileinfer.bridge.qwen4_indexer_bypass":
                    raise ImportError("blocked by the bit-identity harness")
                return None

        sys.meta_path.insert(0, _Block())

    qsa = types.ModuleType("vllm_ascend.models.qwen4_exp.qsa")

    def select(query, cache, metadata, token_topk, compress_ratio, out=None):
        # A stand-in for the vendor chain: deterministic in the inputs, writes the buffer.
        out.fill_(-1)
        out[:, 0] = metadata.logical_positions[0] % 97
        out[:, 1] = token_topk
        out[:, 2] = compress_ratio
        return out

    qsa.qsa_select_paged_tokens_lightning_v2 = select
    qsa.qsa_compress_groups_with_ratio = lambda *a, **k: None
    qsa.AscendQSAIndexer = type("AscendQSAIndexer", (), {})
    sys.modules["vllm_ascend.models.qwen4_exp.qsa"] = qsa
    sys.modules["vllm_ascend.models.qwen4_exp.input_adapter"] = types.ModuleType(
        "vllm_ascend.models.qwen4_exp.input_adapter")
    sys.modules["vllm.models.qwen4_exp.common.qsa_indexer"] = types.ModuleType(
        "vllm.models.qwen4_exp.common.qsa_indexer")

    import os
    os.environ.pop("TILEINFER_QWEN4_INDEXER_BYPASS", None)
    os.environ.pop("TILEINFER_QWEN4_COMPRESS_SKIP", None)

    if not BLOCK:
        from tileinfer.bridge import qwen4_indexer_bypass as bridge
        assert bridge.install()["installed"] is False
        assert bridge.install_compress_skip()["installed"] is False

    step = types.SimpleNamespace(
        logical_positions=torch.tensor([1086]), seq_lens=torch.tensor([1088]),
        token_to_req=torch.tensor([0]), max_seq_len=1088, num_actual_tokens=1,
        num_prefills=0, max_query_len=1,
    )
    out = torch.zeros((1, 2051), dtype=torch.int32)
    qsa.qsa_select_paged_tokens_lightning_v2(None, None, step, 2048, 4, out)
    print(hashlib.sha256(out.numpy().tobytes()).hexdigest())
    """
)


@pytest.mark.parametrize("switch", ["unset", "0"])
def test_switch_off_is_bit_identical_to_not_installed(switch: str) -> None:
    """The strong claim, as in ``test_moe_slot_cache``: the *process output* hashes the same
    whether the bridge is importable or blocked, with the switch unset or explicitly off."""
    script = ROOT / "tests" / f"_tmp_bit_identity_{switch}.py"
    try:
        script.write_text(_SCRIPT, encoding="utf-8")
        hashes = []
        for blocked in (False, True):
            argv = [sys.executable, str(script)]
            if blocked:
                argv.append("--block")
            # The blocked arm never imports the bridge, so it cannot read the switch at all: both
            # arms are "off".  The unblocked arm is additionally told "off" explicitly below.
            env = dict(os.environ)
            env["PYTHONPATH"] = str(ROOT)
            env["TILEINFER_QWEN4_INDEXER_BYPASS"] = "" if switch == "unset" else "0"
            env["TILEINFER_QWEN4_COMPRESS_SKIP"] = "" if switch == "unset" else "0"
            done = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=300)
            assert done.returncode == 0, done.stderr[-2000:]
            hashes.append(done.stdout.strip().splitlines()[-1])
        assert hashes[0] == hashes[1]
    finally:
        script.unlink(missing_ok=True)


def test_a_blocked_import_really_blocks() -> None:
    """Guards the harness above: the blocker must make the module unavailable, or the
    bit-identity test would compare two arms that are secretly the same arm."""
    class _Block(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "tileinfer.bridge.qwen4_indexer_bypass":
                raise ImportError("blocked")
            return None

    saved = sys.modules.pop("tileinfer.bridge.qwen4_indexer_bypass", None)
    finder = _Block()
    sys.meta_path.insert(0, finder)
    try:
        with pytest.raises(ImportError):
            importlib.import_module("tileinfer.bridge.qwen4_indexer_bypass")
    finally:
        sys.meta_path.remove(finder)
        if saved is not None:
            sys.modules["tileinfer.bridge.qwen4_indexer_bypass"] = saved
        assert importlib.machinery.PathFinder is not None
