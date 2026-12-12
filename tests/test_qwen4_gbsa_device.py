"""Device tests for the G2 provider: the graph replay must follow a *changed* query_start_loc.

These are the cases that the cache experiment got wrong, so they are standard tests now, not
one-off probes:

* t1  eager: a bare Triton kernel rewrites the same `query_start_loc` buffer, then G2 must
      produce the same bytes as the vendor wrapper on the new data.
* t2  graph: capture G2, then replay with a *different but valid* `query_start_loc`
      (written into the same buffer), and require the same bytes as an eager G2/vendor run on
      that new map.  A cached prefix fails here whenever capture hit the cache, because the
      prefix kernel never entered the graph.

Skipped when there is no NPU / no triton.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("triton")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

RAW = Path(__file__).resolve().parents[1] / ".work/qwen4/design/raw"
if not (RAW / "P2_B1_g2_bitwise.py").exists():
    pytest.skip("external G2 raw harness not present", allow_module_level=True)
sys.path.insert(0, str(RAW))

import P2_B1_g2_bitwise as H  # noqa: E402
from tileinfer.bridge import qwen4_gbsa  # noqa: E402

DEV = "npu:0"
RATIO, ROWS = 4, 3840


@pytest.fixture(scope="module", autouse=True)
def _npu_backend():
    """Probe the NPU backend for real, once per module, before any test spends time on it.

    Import success is not availability: on this box ``import torch_npu`` succeeds while the
    first device call raises ``aclInit, error code is 107002`` (the custom-op shared object
    wants ``GLIBCXX_3.4.29`` and the plain pytest process binds no context).  A guard that only
    imports would leave these two tests permanently red *and* would hide a real regression in an
    environment where the backend does work, so the probe does a tiny device call and skips on
    failure - no environment variable, nothing to forget to set.
    """
    try:
        value = torch.zeros(4, dtype=torch.float32, device=DEV) + 1.0
        torch.npu.synchronize()
        if float(value.sum().item()) != 4.0:
            pytest.skip("torch_npu backend returned a wrong tiny result; skipping device tests")
    except Exception as exc:  # noqa: BLE001 - any backend failure means "no device here"
        pytest.skip(f"torch_npu backend unavailable in this env: {type(exc).__name__}: "
                    f"{str(exc)[:200]}")


@pytest.fixture()
def installed(monkeypatch):
    monkeypatch.setenv("TILEINFER_QWEN4_GBSA_COMPRESS", "1")
    qwen4_gbsa.reset_for_tests()
    rep = qwen4_gbsa.install()
    assert rep["installed"] is True, rep
    yield
    qwen4_gbsa.reset_for_tests()


def _qsl(per_request: int):
    n = ROWS // per_request
    q = torch.tensor([i * per_request for i in range(n)] + [ROWS], dtype=torch.int32, device=DEV)
    return q


def _qsl_varying():
    """Same request *count* as `_qsl(480)` (so the buffer can be rewritten in place) but a
    different, still valid partition of the 3840 rows."""
    edges = [0, 512, 1024, 1536, 2048, 2560, 3072, 3328, 3840]
    return torch.tensor(edges, dtype=torch.int32, device=DEV)


def _inputs(qsl, seed=0):
    inp = H.build_inputs(ROWS, aligned_only=False, seed=seed, strided_raw=False)
    inp["query_start_loc"] = qsl
    inp["token_to_req"] = torch.searchsorted(
        qsl[1:].to(torch.int64), torch.arange(ROWS, device=DEV), right=True).to(torch.int32)
    inp["compressor_state_block_table"] = torch.zeros((qsl.numel() - 1, 1), dtype=torch.int32,
                                                     device=DEV)
    return inp


def _call_vendor(inp):
    from vllm_ascend.ops.triton.qwen4_exp import qsa as Q

    return Q.qsa_compress_groups_with_ratio(
        inp["raw_keys"], inp["raw_positions"], inp["compressor_state_cache"],
        inp["compressor_state_block_table"], inp["token_to_req"], inp["query_start_loc"],
        inp["logical_positions"], inp["compressed_slots"], RATIO, inp["rope_cache"],
        norm_weight=inp["norm_weight"], rotary_cache=inp["rotary_cache"],
        compressed_cache=inp["compressed_cache"], norm_eps=1e-6)


def _bits(t):
    return t.view(torch.int16).clone()


def run_t1():
    """t1: no host cache => a bare-kernel rewrite of qsl cannot leave a stale prefix."""
    import vllm_ascend.models.qwen4_exp.qsa as M

    inp = _inputs(_qsl(480))
    buf = inp["query_start_loc"]
    assert buf.numel() == _qsl_varying().numel()
    # a raw copy_ is the "bare kernel" case: the buffer identity does not change
    buf.copy_(_qsl_varying())
    inp["token_to_req"] = torch.searchsorted(
        buf[1:].to(torch.int64), torch.arange(ROWS, device=DEV), right=True).to(torch.int32)
    inp["compressor_state_block_table"] = torch.zeros((buf.numel() - 1, 1), dtype=torch.int32,
                                                     device=DEV)

    inp["compressed_cache"].view(torch.int16).fill_(0)
    _call_vendor(inp)
    torch.npu.synchronize()
    ref = _bits(inp["compressed_cache"])

    inp["compressed_cache"].view(torch.int16).fill_(0)
    M.qsa_compress_groups_with_ratio(
        inp["raw_keys"], inp["raw_positions"], inp["compressor_state_cache"],
        inp["compressor_state_block_table"], inp["token_to_req"], buf,
        inp["logical_positions"], inp["compressed_slots"], RATIO, inp["rope_cache"],
        norm_weight=inp["norm_weight"], rotary_cache=inp["rotary_cache"],
        compressed_cache=inp["compressed_cache"], norm_eps=1e-6)
    torch.npu.synchronize()
    assert torch.equal(ref, _bits(inp["compressed_cache"]))


def run_t2():
    """t2: replay after writing a different valid qsl must match an eager run on that map."""
    import vllm_ascend.models.qwen4_exp.qsa as M
    from torch_npu.npu.graphs import NPUGraph

    inp = _inputs(_qsl(480))
    buf = inp["query_start_loc"]

    def one():
        M.qsa_compress_groups_with_ratio(
            inp["raw_keys"], inp["raw_positions"], inp["compressor_state_cache"],
            inp["compressor_state_block_table"], inp["token_to_req"], buf,
            inp["logical_positions"], inp["compressed_slots"], RATIO, inp["rope_cache"],
            norm_weight=inp["norm_weight"], rotary_cache=inp["rotary_cache"],
            compressed_cache=inp["compressed_cache"], norm_eps=1e-6)

    one(); torch.npu.synchronize()                     # warm up outside capture
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        one()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    g = NPUGraph()
    with torch.npu.stream(stream):
        g.capture_begin()
        one()
        g.capture_end()
    torch.npu.synchronize()

    # New but valid map.  Everything must be written **in place**: a graph captures buffer
    # addresses, so reassigning `inp["token_to_req"]` would leave the graph reading the old one
    # and the test would fail for a reason that has nothing to do with the prefix.
    new = _qsl_varying()
    buf.copy_(new)
    inp["token_to_req"].copy_(torch.searchsorted(
        new[1:].to(torch.int64), torch.arange(ROWS, device=DEV), right=True).to(torch.int32))
    inp["compressor_state_block_table"].zero_()

    # eager reference on the new map (vendor wrapper, our wrapper uninstalled for this call)
    inp["compressed_cache"].view(torch.int16).fill_(0)
    _call_vendor(inp)
    torch.npu.synchronize()
    ref = _bits(inp["compressed_cache"])

    inp["compressed_cache"].view(torch.int16).fill_(0)
    g.replay()
    torch.npu.synchronize()
    assert torch.equal(ref, _bits(inp["compressed_cache"])), "graph replay kept a stale prefix"


# ---- pytest wrappers (the bodies live in run_t1/run_t2 so a plain script can call them too) ----


def test_eager_bare_kernel_rewrites_qsl(installed):
    run_t1()


def test_graph_replay_follows_changed_qsl(installed):
    run_t2()
