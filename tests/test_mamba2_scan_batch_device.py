"""Device checks for the multi-chunk batched Mamba2 scan.

The batched path is only a re-association of the same operators onto a leading batch axis,
so it must be **bit-identical** to the per-chunk path: these tests assert ``torch.equal``
(not ``allclose``) on both the output and the carried state.  They also pin the three
conditions that must fall back to the per-chunk path (unequal lengths, a z gate, and
``return_intermediate_states``), because a silent fallback that still produces the right
numbers is the whole safety story for turning the batch on.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability.state import mamba2

pytestmark = [
    pytest.mark.skipif(not torch.npu.is_available(), reason="no Ascend NPU available"),
    pytest.mark.skipif(not hasattr(torch, "npu"), reason="torch_npu not installed"),
]

H, P, N, G = 64, 64, 128, 8
DEV = torch.device("npu", 0)


def _inputs(total: int, seed: int = 0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn(total, H, P, generator=gen).bfloat16().to(DEV)
    dt = (torch.rand(total, H, generator=gen) * 0.05 + 0.002).to(DEV)
    A = -(torch.rand(H, generator=gen) * 1.5 + 0.1).to(DEV)
    B = (torch.randn(total, G, N, generator=gen) * 0.1).bfloat16().to(DEV)
    C = (torch.randn(total, G, N, generator=gen) * 0.1).bfloat16().to(DEV)
    D = (torch.randn(H, generator=gen) * 0.1).to(DEV)
    return x, dt, A, B, C, D


def _run(x, dt, A, B, C, D, bounds, chunk_size, *, z=None, init=None, intermediate=False):
    total = x.shape[0]
    nseq = len(bounds) - 1
    out = torch.empty_like(x)
    cu = torch.tensor(bounds, dtype=torch.int32, device=DEV)
    state = (
        torch.zeros((nseq, H, P, N), dtype=torch.float32, device=DEV)
        if init is None
        else init
    )
    ret = mamba2.mamba_chunk_scan_combined_varlen(
        x, dt, A, B, C, chunk_size, cu, None, None, None, out,
        D=D, z=z, initial_states=state, dt_softplus=True,
        dt_limit=(0.0, float("inf")), return_intermediate_states=intermediate,
    )
    torch.npu.synchronize()
    return out.clone(), ret.clone()


def _pair(monkeypatch, bounds, chunk_size, nc_env, *, total=None, z=None, init=None,
          intermediate=False, seed=0):
    """Run the same input with batching off and on; return both results and the batch widths."""
    total = bounds[-1] if total is None else total
    x, dt, A, B, C, D = _inputs(total, seed)
    # This file tests *batching*: the same operators moved onto a leading batch axis, which
    # stays bit-identical.  The decay fusion is a separate, deliberately non-bitwise change
    # (bf16 GEMM operands), so it is pinned off here to keep the two claims independent.
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "0")
    monkeypatch.setenv("TILEINFER_SCAN_BATCH", "0")
    ref = _run(x, dt, A, B, C, D, bounds, chunk_size, z=z, init=init, intermediate=intermediate)

    widths = []
    real = mamba2._chunks_output

    def spy(*a, **k):
        widths.append((a[-2], a[-1]))
        return real(*a, **k)

    monkeypatch.setattr(mamba2, "_chunks_output", spy)
    monkeypatch.setenv("TILEINFER_SCAN_BATCH", "1")
    monkeypatch.setenv("TILEINFER_SCAN_BATCH_NC", str(nc_env))
    got = _run(x, dt, A, B, C, D, bounds, chunk_size, z=z, init=init, intermediate=intermediate)
    monkeypatch.setattr(mamba2, "_chunks_output", real)
    monkeypatch.setenv("TILEINFER_SCAN_BATCH", "0")
    return ref, got, widths


def _assert_bit_identical(ref, got):
    for a, b in zip(ref, got):
        assert a.dtype == b.dtype
        assert a.shape == b.shape
        assert torch.isfinite(b.float()).all()
        assert torch.equal(a, b), f"not bit-identical: {(a.float() - b.float()).abs().max().item()}"


def test_batch_nc2_is_bit_identical(monkeypatch) -> None:
    ref, got, widths = _pair(monkeypatch, [0, 1024], 256, 2)
    _assert_bit_identical(ref, got)
    assert widths == [(2, 256), (2, 256)]


def test_batch_nc4_is_bit_identical(monkeypatch) -> None:
    ref, got, widths = _pair(monkeypatch, [0, 1024], 256, 4)
    _assert_bit_identical(ref, got)
    assert widths == [(4, 256)]


def test_mixed_lengths_fall_back_and_stay_identical(monkeypatch) -> None:
    """One call, two sequences: a 256/256 pair batches, the 224 tail and the seq break do not."""
    ref, got, widths = _pair(monkeypatch, [0, 512, 992], 256, 4, seed=3)
    _assert_bit_identical(ref, got)
    assert widths == [(2, 256)]


def test_z_gate_disables_batching(monkeypatch) -> None:
    total = 1024
    gen = torch.Generator(device="cpu").manual_seed(11)
    z = torch.randn(total, H, P, generator=gen).bfloat16().to(DEV)
    ref, got, widths = _pair(monkeypatch, [0, total], 256, 4, z=z, seed=5)
    _assert_bit_identical(ref, got)
    assert widths == []


def test_intermediate_states_disable_batching(monkeypatch) -> None:
    ref, got, widths = _pair(monkeypatch, [0, 1024], 256, 4, intermediate=True, seed=6)
    _assert_bit_identical(ref, got)
    assert widths == []
    assert ref[1].shape[0] == 4  # one record per logical chunk, batch must not merge them


def test_nonzero_initial_state(monkeypatch) -> None:
    gen = torch.Generator(device="cpu").manual_seed(99)
    init = (torch.randn(1, H, P, N, generator=gen) * 0.05).to(DEV)
    ref, got, widths = _pair(monkeypatch, [0, 1024], 256, 4, init=init, seed=7)
    _assert_bit_identical(ref, got)
    assert widths == [(4, 256)]


def test_two_sequences_are_not_merged(monkeypatch) -> None:
    """Equal-length chunks across a sequence boundary must stay separate: their state differs."""
    ref, got, widths = _pair(monkeypatch, [0, 512, 1024], 256, 4, seed=8)
    _assert_bit_identical(ref, got)
    assert widths == [(2, 256), (2, 256)]
