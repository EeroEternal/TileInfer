"""Device checks for the fused Mamba2 chunk scan.

The fused path is only enabled on Ascend with TileLang; CPU-only runs skip.
T=128 exercises the whole-chunk kernel (decay + both GEMMs + state + epilogue),
T=256 exercises the diagonal kernel plus the torch inter-chunk/state tail.
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability.state import scan_full
from tileinfer.providers.capability.state.mamba2 import mamba_chunk_scan_combined_varlen

pytestmark = [
    pytest.mark.skipif(not torch.npu.is_available(), reason="no Ascend NPU available"),
    pytest.mark.skipif(not hasattr(torch, "npu"), reason="torch_npu not installed"),
    pytest.mark.skipif(not scan_full.available(), reason="TileLang Ascend not available"),
]


def _inputs(total: int):
    gen = torch.Generator(device="cpu").manual_seed(11)
    dev = torch.device("npu", 0)
    heads, hdim, dstate, groups = 64, 64, 128, 8
    x = torch.randn(total, heads, hdim, generator=gen).to(dev).bfloat16()
    dt = (torch.rand(total, heads, generator=gen) * 0.05 + 0.001).to(dev)
    A = -(torch.rand(heads, generator=gen) * 1.5 + 0.1).to(dev)
    B = (torch.randn(total, groups, dstate, generator=gen) * 0.1).to(dev).bfloat16()
    C = (torch.randn(total, groups, dstate, generator=gen) * 0.1).to(dev).bfloat16()
    D = (torch.randn(heads, generator=gen) * 0.1).to(dev)
    z = torch.randn(total, heads, hdim, generator=gen).to(dev).bfloat16()
    return dev, x, dt, A, B, C, D, z


def _run(dev, x, dt, A, B, C, D, z, total: int, intermediate: bool):
    out = torch.empty_like(x)
    state = torch.zeros((1, 64, 64, 128), dtype=torch.float32, device=dev)
    ret = mamba_chunk_scan_combined_varlen(
        x, dt, A, B, C, 128,
        torch.tensor([0, total], dtype=torch.int32, device=dev),
        None, None, None, out,
        D=D, z=z, initial_states=state,
        dt_softplus=True, dt_limit=(0.0, float("inf")),
        return_intermediate_states=intermediate,
    )
    torch.npu.synchronize()
    return out.clone(), ret.clone() if intermediate else None


def test_full_scan_128_matches_torch(monkeypatch) -> None:
    dev, x, dt, A, B, C, D, z = _inputs(256)
    monkeypatch.setenv("TILEINFER_SCAN_FULL", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, z, 256, True)
    monkeypatch.setenv("TILEINFER_SCAN_FULL", "1")
    got, got_state = _run(dev, x, dt, A, B, C, D, z, 256, True)
    assert torch.isfinite(got.float()).all()
    assert (got.float() - ref.float()).abs().max().item() < 5e-2
    assert (got_state - ref_state).abs().max().item() < 1e-2


def test_full_scan_128_without_z(monkeypatch) -> None:
    """Nemotron's prefill calls z=None; the no-gate kernel variant must match."""
    dev, x, dt, A, B, C, D, _ = _inputs(256)
    monkeypatch.setenv("TILEINFER_SCAN_FULL", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, None, 256, True)
    monkeypatch.setenv("TILEINFER_SCAN_FULL", "1")
    got, got_state = _run(dev, x, dt, A, B, C, D, None, 256, True)
    assert torch.isfinite(got.float()).all()
    assert (got.float() - ref.float()).abs().max().item() < 5e-2
    assert (got_state - ref_state).abs().max().item() < 1e-2
