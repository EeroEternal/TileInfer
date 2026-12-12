"""Prefill union raw-group path: CPU contract + on-device bitwise equivalence."""

from __future__ import annotations

import types

import pytest

from tileinfer.providers.capability import gbsa_union

torch = pytest.importorskip("torch")


def _plan(union_batches, decode_spans):
    return types.SimpleNamespace(
        union_batches=tuple(union_batches), decode_spans=tuple(decode_spans)
    )


def test_prefill_only_plan_requires_union_and_no_decode_spans():
    assert not gbsa_union.is_prefill_only_plan(None)
    assert not gbsa_union.is_prefill_only_plan(_plan([], []))
    assert gbsa_union.is_prefill_only_plan(_plan([1], []))
    assert not gbsa_union.is_prefill_only_plan(_plan([1], [(0, 1)]))
    assert not gbsa_union.is_prefill_only_plan(_plan([], [(0, 1)]))


def test_copy_raw_groups_leaves_tail_and_empty_rows_untouched():
    groups = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.int32)
    out = torch.full((2, 5), -7, dtype=torch.int32)
    rows, width = gbsa_union.copy_raw_groups(groups, out, 3)
    assert (rows, width) == (2, 3)
    assert torch.equal(out[:, :3], groups)
    assert torch.equal(out[:, 3:], torch.full((2, 2), -7, dtype=torch.int32))

    out2 = torch.full((2, 5), -9, dtype=torch.int32)
    rows, _ = gbsa_union.copy_raw_groups(groups, out2, 3, rows=1)
    assert rows == 1
    assert torch.equal(out2[:1, :3], groups[:1])
    assert torch.equal(out2[1:], torch.full((1, 5), -9, dtype=torch.int32))

    empty = torch.empty((0, 3), dtype=torch.int32)
    empty_out = torch.full((0, 5), -1, dtype=torch.int32)
    assert gbsa_union.copy_raw_groups(empty, empty_out, 3) == (0, 3)


def test_copy_raw_groups_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        gbsa_union.copy_raw_groups(torch.zeros((2, 4), dtype=torch.int32),
                                   torch.zeros((2, 5), dtype=torch.int32), 3)
    with pytest.raises(ValueError):
        gbsa_union.copy_raw_groups(torch.zeros((2, 3), dtype=torch.int32),
                                   torch.zeros((2, 2), dtype=torch.int32), 3)


def _device_ready():
    try:
        import torch_npu  # noqa: F401
        import vllm_ascend.vllm_ascend_C  # noqa: F401
    except Exception:
        return False
    try:
        return bool(torch.npu.is_available()) and hasattr(torch.ops._C_ascend, "qsa_union_inputs")
    except Exception:
        return False


DEVICE = "npu:0"
HEAD_DIM = 128
COMPRESS_RATIO = 4
TOKEN_TOPK = 2048
PAGE = 128


def _make_case(request_lengths):
    import vllm_ascend.models.qwen4_exp.lightning_indexer as li
    from vllm_ascend.models.qwen4_exp.attention_dispatch import build_qsa_union_group_row_map

    rows = sum(request_lengths)
    block_topk = TOKEN_TOPK // COMPRESS_RATIO
    packed_width = block_topk + COMPRESS_RATIO - 1
    requests = len(request_lengths)
    max_compressed = max(
        (length + COMPRESS_RATIO - 1) // COMPRESS_RATIO for length in request_lengths
    )
    nblk = max(8, (max_compressed + PAGE - 1) // PAGE + 1)

    torch.manual_seed(17 + rows)
    query = torch.randn(rows, 4, HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    cache = torch.randn(nblk, PAGE, 1, HEAD_DIM, dtype=torch.bfloat16, device=DEVICE)
    block_table = (
        torch.arange(nblk, dtype=torch.int32, device=DEVICE).reshape(1, -1).repeat(requests, 1)
    )

    token_to_req = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    logical_positions = torch.empty(rows, dtype=torch.int64, device=DEVICE)
    query_start_loc = [0]
    seq_lens = []
    for request, length in enumerate(request_lengths):
        start = query_start_loc[-1]
        token_to_req[start:start + length] = request
        logical_positions[start:start + length] = torch.arange(length, dtype=torch.int64)
        query_start_loc.append(start + length)
        seq_lens.append(length)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE)
    query_start_loc_t = torch.tensor(query_start_loc, dtype=torch.int32, device=DEVICE)

    metadata = types.SimpleNamespace(
        num_actual_tokens=rows,
        block_table=block_table,
        slot_mapping=torch.zeros(rows, dtype=torch.int64, device=DEVICE),
        token_to_req=token_to_req,
        logical_positions=logical_positions,
        query_start_loc=query_start_loc_t,
        seq_lens=seq_lens_t,
    )

    out = torch.full((rows, TOKEN_TOPK + COMPRESS_RATIO - 1), -7, dtype=torch.int32, device=DEVICE)
    captured = {}
    original_pack = li.pack_qsa_group_indices_npu

    def capture_pack(block_indices, *args, **kwargs):
        captured["groups"] = block_indices.detach().clone()
        return original_pack(block_indices, *args, **kwargs)

    li.pack_qsa_group_indices_npu = capture_pack
    try:
        selected = li.qsa_select_paged_tokens_lightning_v2(
            query, cache, metadata, TOKEN_TOPK, COMPRESS_RATIO, out,
        )
    finally:
        li.pack_qsa_group_indices_npu = original_pack

    visible = torch.minimum(
        torch.clamp(logical_positions + 1, min=0),
        seq_lens_t[metadata.token_to_req.clamp(min=0)],
    ).to(torch.int32)
    group_row_map = torch.tensor(
        build_qsa_union_group_row_map(tuple(query_start_loc)),
        dtype=torch.int32,
        device=DEVICE,
    )
    packed = selected[:, :packed_width].contiguous()

    raw = torch.full_like(packed, -1)
    raw[:, :block_topk].copy_(captured["groups"])
    return packed, raw, visible, group_row_map


def _union(compact, visible, group_row_map):
    return torch.ops._C_ascend.qsa_union_inputs(compact, visible, group_row_map)


@pytest.mark.skipif(not _device_ready(), reason="requires the Ascend 950 QSA runner")
@pytest.mark.parametrize(
    "request_lengths",
    [
        (3840,),
        (1024,),
        (480, 480, 480),
        (33, 32, 32),
        (256, 256, 256, 256),
    ],
)
def test_raw_groups_match_pack_before_union(request_lengths):
    packed, raw, visible, group_row_map = _make_case(request_lengths)
    expected = _union(packed, visible, group_row_map)
    actual = _union(raw, visible, group_row_map)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, rtol=0, atol=0, equal_nan=True)


def _fake_builder(layer, plan, compressed):
    builder = types.SimpleNamespace()
    builder.vllm_config = types.SimpleNamespace(
        compilation_config=types.SimpleNamespace(
            static_forward_context={"layer": layer},
        ),
    )
    main = types.SimpleNamespace(qsa_request_plan=plan)
    attn_metadata = {"layer": main, "compressed": compressed}
    return builder, main, attn_metadata


def test_bridge_arms_skip_only_for_prefill_only_steps():
    from tileinfer.bridge import qwen4_gbsa_union as bridge

    original = bridge._ORIG.get("prepare")
    bridge._ORIG["prepare"] = lambda self, *args: None
    try:
        indexer = types.SimpleNamespace(
            skip_topk=False,
            compressed_key_cache=types.SimpleNamespace(prefix="compressed"),
        )
        layer = types.SimpleNamespace(indexer=indexer)
        compressed = types.SimpleNamespace()
        builder, main, attn_metadata = _fake_builder(
            layer, _plan([1], []), compressed,
        )
        bridge._prepare_step_metadata(builder, attn_metadata, ["layer"], 8, set())
        assert compressed.qsa_skip_pack is True
        assert main.qsa_skip_pack is True

        indexer.skip_topk = True
        bridge._prepare_step_metadata(builder, attn_metadata, ["layer"], 8, set())
        assert compressed.qsa_skip_pack is False

        indexer.skip_topk = False
        builder, main, attn_metadata = _fake_builder(
            layer, _plan([1], [(0, 1)]), compressed,
        )
        bridge._prepare_step_metadata(builder, attn_metadata, ["layer"], 8, set())
        assert compressed.qsa_skip_pack is False
    finally:
        if original is None:
            bridge._ORIG.pop("prepare", None)
        else:
            bridge._ORIG["prepare"] = original


def test_bridge_arms_one_selection_and_resets():
    from tileinfer.bridge import qwen4_gbsa_union as bridge

    original = bridge._ORIG.get("forward")
    bridge._ORIG["forward"] = lambda self, *args: bridge.state()["skip"]
    try:
        compressed = types.SimpleNamespace(qsa_skip_pack=True)
        indexer = types.SimpleNamespace(
            skip_topk=False,
            _metadata=lambda: (object(), compressed),
        )
        assert bridge._indexer_forward(indexer) is True
        assert bridge.state()["skip"] is False

        indexer.skip_topk = True
        assert bridge._indexer_forward(indexer) is False

        indexer.skip_topk = False
        compressed.qsa_skip_pack = False
        assert bridge._indexer_forward(indexer) is False
    finally:
        bridge._STATE["skip"] = False
        if original is None:
            bridge._ORIG.pop("forward", None)
        else:
            bridge._ORIG["forward"] = original


def test_raw_pack_copies_when_armed_and_falls_back_otherwise():
    from tileinfer.bridge import qwen4_gbsa_union as bridge

    original = bridge._ORIG.get("pack")
    calls = []

    def vendor(*args, **kwargs):
        calls.append(args)
        return "vendor"

    bridge._ORIG["pack"] = vendor
    try:
        groups = torch.tensor([[1, 2, -1], [3, 4, 5]], dtype=torch.int32)
        out = torch.full((2, 5), -1, dtype=torch.int32)
        bridge._STATE["skip"] = True
        result = bridge._raw_pack(groups, None, None, None, 4, 12, out)
        assert result is out
        assert torch.equal(out[:, :3], groups)
        assert not calls

        bridge._STATE["skip"] = False
        assert bridge._raw_pack(groups, None, None, None, 4, 12, out) == "vendor"
        assert len(calls) == 1
    finally:
        bridge._STATE["skip"] = False
        if original is None:
            bridge._ORIG.pop("pack", None)
        else:
            bridge._ORIG["pack"] = original


def test_runtime_override_reads_debug_flag(tmp_path, monkeypatch):
    from tileinfer.bridge import qwen4_gbsa_union as bridge

    path = tmp_path / "union_flag"
    monkeypatch.setenv(bridge._RUNTIME_ENV, str(path))
    assert bridge._runtime_override() is None
    path.write_text("0")
    assert bridge._runtime_override() is False
    path.write_text("1")
    assert bridge._runtime_override() is True
    monkeypatch.delenv(bridge._RUNTIME_ENV)
    assert bridge._runtime_override() is None


def test_narrow_union_buffer_is_contiguous_and_reused():
    from tileinfer.bridge import qwen4_gbsa_union as bridge

    layer = types.SimpleNamespace(
        indexer=types.SimpleNamespace(token_topk=2048, compress_ratio=4, output_width=2051),
        topk_indices_buffer=torch.zeros(8, 2051, dtype=torch.int32),
        _tileinfer_union_narrow=True,
    )
    narrow = bridge._union_topk_view(layer, 8)
    assert narrow.shape == (8, 515)
    assert narrow.is_contiguous()
    assert narrow.contiguous() is narrow
    assert bridge._union_selected_width(layer, 8) == 515
    ptr = narrow.data_ptr()
    again = bridge._union_topk_view(layer, 8)
    assert again.data_ptr() == ptr and again.is_contiguous()

    layer._tileinfer_union_narrow = False
    full = bridge._union_topk_view(layer, 8)
    assert full.shape == (8, 2051)
    assert bridge._union_selected_width(layer, 8) == 2051

    layer._tileinfer_union_narrow = True
    grown = bridge._union_topk_view(layer, 16)
    assert grown.shape == (16, 515) and grown.is_contiguous()
