"""Single-op correctness for the fused compress + raw/rope ring store kernel."""

from __future__ import annotations

import inspect

import pytest

from tileinfer.providers.capability import gbsa_compress_store

torch = pytest.importorskip("torch")


def test_transform_source_adds_loop_barrier_and_store():
    src = (
        "@triton.jit\n"
        "def _compress_qsa_groups_kernel(\n"
        "    raw_keys_ptr,\n"
        "    num_rows,\n"
        "    num_compressor_state_blocks,\n"
        "    num_requests,\n"
        "    ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,\n"
        ") -> None:\n"
        "    row = tl.program_id(0)\n"
        "    dims = tl.arange(0, 16)\n"
        "    tl.store(raw_keys_ptr + row * 16 + dims, dims)\n"
    )
    out = gbsa_compress_store.transform_source(src)
    assert "def _compress_qsa_groups_store(" in out
    assert "raw_slots_ptr" in out and "raw_page_size" in out
    assert "for row in tl.range(program, num_rows, num_programs):" in out
    assert 'sync_block_all("all_vector", 0)' in out
    assert "STORE_RAW_POSITIONS" in out
    assert "tl.program_id(0)" not in out.split("num_programs = tl.num_programs(0)")[1]


def _device_ready():
    try:
        import torch_npu  # noqa: F401
        import vllm_ascend.vllm_ascend_C  # noqa: F401
        import vllm_ascend.ops.triton.qwen4_exp.qsa  # noqa: F401
    except Exception:
        return False
    try:
        return bool(torch.npu.is_available())
    except Exception:
        return False


DEVICE = "npu:0"
HEAD = 128
RATIO = 4
CAP = 4
PAGE = 128


def _case(lengths):
    rows = sum(lengths)
    requests = len(lengths)
    cblocks = 64
    torch.manual_seed(rows + len(lengths))
    keys = torch.randn(rows, 1, HEAD, dtype=torch.bfloat16, device=DEVICE)
    positions = torch.empty(rows, 1, 3, dtype=torch.int64, device=DEVICE)
    slots = torch.full((rows,), -1, dtype=torch.int32, device=DEVICE)
    starts = [0]
    for request, length in enumerate(lengths):
        start = starts[-1]
        end = start + length
        local = torch.arange(length, device=DEVICE)
        positions[start:end, 0, 0] = local
        positions[start:end, 0, 1] = local
        positions[start:end, 0, 2] = local
        take = min(CAP, length)
        rows_tail = torch.arange(end - take, end, device=DEVICE)
        slots[rows_tail] = (request * CAP + (rows_tail - start) % CAP).to(torch.int32)
        starts.append(end)
    qsl = torch.tensor(starts, dtype=torch.int32, device=DEVICE)
    token_to_req = torch.empty(rows, dtype=torch.int32, device=DEVICE)
    for request, length in enumerate(lengths):
        token_to_req[starts[request]:starts[request + 1]] = request
    ring = torch.randn(requests * 2, CAP, 1, HEAD, dtype=torch.bfloat16, device=DEVICE)
    rope = torch.randint(0, 1000, (requests * 2, CAP, 1, 3), dtype=torch.int64, device=DEVICE)
    block_table = torch.arange(requests, dtype=torch.int32, device=DEVICE).reshape(requests, 1)
    ccache = torch.randn(cblocks, PAGE, 1, HEAD, dtype=torch.bfloat16, device=DEVICE)
    cslots = torch.arange(rows, dtype=torch.int32, device=DEVICE) % (cblocks * PAGE)
    norm = torch.randn(HEAD, dtype=torch.bfloat16, device=DEVICE)
    rotary = torch.randn(1024, 64, dtype=torch.bfloat16, device=DEVICE)
    logical = positions[:, 0, 0].to(torch.int32)
    return {
        "keys": keys, "pos": positions, "slots": slots, "qsl": qsl,
        "t2r": token_to_req, "ring": ring, "rope": rope, "bt": block_table,
        "cc": ccache, "cslots": cslots, "norm": norm, "rot": rotary,
        "logical": logical,
    }


def _clone(case):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in case.items()}


@pytest.mark.skipif(not _device_ready(), reason="requires the Ascend 950 QSA runner")
@pytest.mark.parametrize(
    "lengths",
    [
        (480,) * 8,
        (3840,),
        (32,) * 120,
        (1,) * 32,
        (33, 32, 32),
        (513, 7),
    ],
)
def test_fused_matches_vendor_compress_then_store(lengths):
    import vllm_ascend.ops.triton.qwen4_exp.qsa as vendor

    source = inspect.getsource(
        getattr(vendor._compress_qsa_groups_kernel, "fn", vendor._compress_qsa_groups_kernel)
    )
    case = _case(lengths)
    expected = _clone(case)
    vendor.qsa_compress_groups_with_ratio(
        expected["keys"], expected["pos"], expected["ring"], expected["bt"],
        expected["t2r"], expected["qsl"], expected["logical"], expected["cslots"],
        RATIO, expected["rope"], norm_weight=expected["norm"],
        rotary_cache=expected["rot"], compressed_cache=expected["cc"], norm_eps=1e-6,
    )
    vendor.qsa_store_cache_rows(expected["ring"], expected["slots"], expected["keys"])
    vendor.qsa_store_cache_rows(expected["rope"], expected["slots"], expected["pos"])

    actual = _clone(case)
    gbsa_compress_store.launch(
        actual["keys"], actual["pos"], actual["ring"], actual["rope"], actual["bt"],
        actual["t2r"], actual["qsl"], actual["logical"], actual["cslots"],
        actual["norm"], actual["rot"], actual["cc"], actual["slots"],
        vendor_source=source, compress_ratio=RATIO,
    )
    for name in ("ring", "rope", "cc"):
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0, equal_nan=True)


def test_bridge_wrapper_uses_fused_path_and_records_rows(monkeypatch):
    import sys
    import types

    from tileinfer.bridge import qwen4_gbsa as bridge

    calls = []
    monkeypatch.setattr(bridge.gbsa_compress_store, "launch", lambda *a, **k: calls.append((a, k)))
    monkeypatch.setattr(bridge, "_CS_SOURCE", "fake-source")
    monkeypatch.setattr(bridge, "_CS_ORIG", lambda *a, **k: "vendor")
    qsa_mod = types.ModuleType("vllm.models.qwen4_exp.common.qsa_indexer")
    qsa_mod.canonical_qsa_rope_positions = lambda positions: positions
    monkeypatch.setitem(sys.modules, "vllm.models.qwen4_exp.common.qsa_indexer", qsa_mod)

    rows = 4
    self = types.SimpleNamespace(
        raw_key_cache=types.SimpleNamespace(key_cache=torch.zeros(rows, 1, 128),
                                            rope_position_cache=torch.zeros(rows, 1, 3)),
        compressed_key_cache=types.SimpleNamespace(kv_cache=torch.zeros(2, 2, 1, 128)),
        _fused_norm_rope_eligible=lambda *a: True,
        rotary_emb=types.SimpleNamespace(
            _match_cos_sin_cache_dtype=lambda x: x,
            mrope_section=[11, 11, 10],
        ),
        k_layernorm=types.SimpleNamespace(weight=torch.zeros(128), variance_epsilon=1e-6),
        compress_ratio=4,
    )
    raw = types.SimpleNamespace(
        pcp_context=None, num_actual_tokens=rows,
        block_table=torch.zeros(1, 2, dtype=torch.int32),
        token_to_req=torch.zeros(rows, dtype=torch.int32),
        query_start_loc=torch.tensor([0, rows], dtype=torch.int32),
        logical_positions=torch.arange(rows, dtype=torch.int32),
        slot_mapping=torch.tensor([-1, -1, 0, 1], dtype=torch.int32),
    )
    compressed = types.SimpleNamespace(slot_mapping=torch.zeros(rows, dtype=torch.int32))
    token_k = torch.zeros(rows, 1, 128)
    positions = torch.zeros(rows, 1, 3)
    before = bridge.compress_store_metrics()["fused_calls"]
    assert bridge._cs_update_and_compress(self, token_k, positions, raw, compressed) is None
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0].shape == (rows, 1, 128)
    assert kwargs["compress_ratio"] == 4
    assert kwargs["vendor_source"] == "fake-source"
    assert bridge.compress_store_metrics()["fused_calls"] == before + 1

    # non-fused path keeps the vendor method
    self._fused_norm_rope_eligible = lambda *a: False
    assert bridge._cs_update_and_compress(self, token_k, positions, raw, compressed) == "vendor"
    # PCP keeps the vendor method
    raw.pcp_context = object()
    assert bridge._cs_update_and_compress(self, token_k, positions, raw, compressed) == "vendor"
