"""Device checks for the fused T=256 decay + diagonal-GEMM kernel.

The kernel is only enabled when ``TILEINFER_SCAN_DECAY_FUSED=1``; the reference is the
torch chain it replaces (flag off), so every comparison here is "fused vs the exact
arithmetic that ships today".

Acceptance, from the model contract:
* all-finite;
* ``max_abs(y) < 5e-2`` (hard gate) and ``< 1e-2`` (diagnostic line -- a larger value
  is a bug even though it passes the gate, because the baseline |y| is ~1.6e-2);
* ``state`` bitwise identical: this kernel does not touch the state path at all;
* two runs on the same input are bitwise identical (no atomics, fixed band order).
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability.state import scan_diag256
from tileinfer.providers.capability.state.mamba2 import mamba_chunk_scan_combined_varlen

def _DEVICE_SKIP(test):
    """Mark a device test: deselected by `-m "not npu"`, skipped without a card."""
    test = pytest.mark.npu(test)
    test = pytest.mark.skipif(not hasattr(torch, "npu"), reason="torch_npu not installed")(test)
    return pytest.mark.skipif(not torch.npu.is_available(), reason="no Ascend NPU available")(test)


def _inputs(total: int, seed: int = 11):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device("npu", 0)
    heads, hdim, dstate, groups = 64, 64, 128, 8
    # Scaled to the production magnitude: Nemotron's prefill |y| max is 1.562e-2, and the
    # 1e-2 diagnostic line below is only meaningful at that scale (at |y|~5 an absolute
    # 1e-2 is one bf16 ulp and says nothing).
    x = (torch.randn(total, heads, hdim, generator=gen) * 0.004).to(dev).bfloat16()
    dt = (torch.rand(total, heads, generator=gen) * 0.05 + 0.001).to(dev)
    A = -(torch.rand(heads, generator=gen) * 1.5 + 0.1).to(dev)
    B = (torch.randn(total, groups, dstate, generator=gen) * 0.1).to(dev).bfloat16()
    C = (torch.randn(total, groups, dstate, generator=gen) * 0.1).to(dev).bfloat16()
    D = (torch.randn(heads, generator=gen) * 0.1).to(dev)
    state = (torch.randn(1, heads, hdim, dstate, generator=gen) * 0.05).to(dev)
    return dev, x, dt, A, B, C, D, state


def _run(dev, x, dt, A, B, C, D, state, total: int, chunk: int = 256, z=None):
    out = torch.empty_like(x)
    ret = mamba_chunk_scan_combined_varlen(
        x, dt, A, B, C, chunk,
        torch.tensor([0, total], dtype=torch.int32, device=dev),
        None, None, None, out,
        D=D, z=z, initial_states=state.clone(),
        dt_softplus=True, dt_limit=(0.0, float("inf")),
        return_intermediate_states=False,
    )
    torch.npu.synchronize()
    return out.clone(), ret.clone()


def _count_fused(monkeypatch):
    calls = {"n": 0}
    orig = scan_diag256.fused_into

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(scan_diag256, "fused_into", wrapped)
    return calls


@_DEVICE_SKIP
def _force_single_seq_fusion(monkeypatch) -> None:
    """The decay fusion now skips a single sequence on purpose (it measured as a regression:
    +7.5 ms device at 4K, +22.4 at 1K).  These cases test the *kernel geometry*, so they
    lower the batch-width gate instead of changing the geometry."""
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_MIN_SEQS", "1")


def test_fused_scan_256_matches_torch(monkeypatch) -> None:
    """nc=4 (1024 tokens, 4 chunks of 256): the batched path must take the kernel."""
    total, chunk = 1024, 256
    dev, x, dt, A, B, C, D, state = _inputs(total)

    _force_single_seq_fusion(monkeypatch)
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)

    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    calls = _count_fused(monkeypatch)
    scan_diag256.STATS.update(fused=0, fallback_supported=0, fallback_exc=0, last_exc="")
    got, got_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)

    assert calls["n"] > 0, "the fused kernel never ran: geometry gate rejected nc=4/T=256"
    assert scan_diag256.STATS["fallback_exc"] == 0, scan_diag256.STATS["last_exc"]
    assert scan_diag256.STATS["fused"] > 0
    assert torch.isfinite(got.float()).all()
    diff = (got.float() - ref.float()).abs().max().item()
    assert diff < 5e-2, f"max_abs(y)={diff:.3e} over the 5e-2 contract gate"
    assert diff < 1e-2, f"max_abs(y)={diff:.3e} over the 1e-2 diagnostic line (bug, not noise)"
    assert ref.float().abs().max().item() > 0, "degenerate reference"
    assert torch.equal(got_state, ref_state), "state must stay bitwise identical (P0 does not touch it)"


@_DEVICE_SKIP
def test_fused_scan_256_nc2(monkeypatch) -> None:
    """nc=2 (512 tokens) is a real batcher output: tail pairs and short packs."""
    total, chunk = 512, 256
    dev, x, dt, A, B, C, D, state = _inputs(total, seed=13)

    _force_single_seq_fusion(monkeypatch)
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)

    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    calls = _count_fused(monkeypatch)
    scan_diag256.STATS.update(fused=0, fallback_supported=0, fallback_exc=0, last_exc="")
    got, got_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    again, _ = _run(dev, x, dt, A, B, C, D, state, total, chunk)

    assert calls["n"] > 0, "nc=2 did not take the fused path"
    assert scan_diag256.STATS["fallback_exc"] == 0, scan_diag256.STATS["last_exc"]
    assert torch.isfinite(got.float()).all()
    diff = (got.float() - ref.float()).abs().max().item()
    assert diff < 5e-2, f"max_abs(y)={diff:.3e}"
    assert diff < 1e-2, f"max_abs(y)={diff:.3e}"
    assert torch.equal(got, again), "nc=2 must be deterministic"
    assert torch.equal(got_state, ref_state)


@_DEVICE_SKIP
def test_fused_scan_256_deterministic(monkeypatch) -> None:
    total, chunk = 1024, 256
    dev, x, dt, A, B, C, D, state = _inputs(total, seed=5)
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    a, sa = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    b, sb = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    assert torch.equal(a, b)
    assert torch.equal(sa, sb)


@_DEVICE_SKIP
def test_fused_scan_256_matches_torch_with_z(monkeypatch) -> None:
    total, chunk = 1024, 256
    dev, x, dt, A, B, C, D, state = _inputs(total, seed=7)
    z = torch.randn_like(x)
    # z disables chunk batching (the gate needs the boundary), so this pins nc=1 -> torch.
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    calls = _count_fused(monkeypatch)
    got, _ = _run(dev, x, dt, A, B, C, D, state, total, chunk, z=z)
    assert calls["n"] == 0, "z must keep the serial per-chunk path"
    assert torch.isfinite(got.float()).all()


@_DEVICE_SKIP
def test_single_chunk_stays_on_torch(monkeypatch) -> None:
    """nc=1 is the regime the T=128 kernel died in: it must not take the fused path."""
    total, chunk = 256, 256
    dev, x, dt, A, B, C, D, state = _inputs(total, seed=3)
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    calls = _count_fused(monkeypatch)
    got, _ = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    assert calls["n"] == 0
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    assert torch.equal(got, ref)


def test_rejects_without_negative_A() -> None:
    """A = -exp(A_log) < 0 is a model invariant, declared explicitly, never probed."""
    g = torch.zeros(2, 8, 256, 256)
    da = torch.zeros(2, 64, 256)
    xdt = torch.zeros(2, 64, 256, 64).bfloat16()
    out = torch.zeros(2, 64, 256, 64)
    assert scan_diag256.supported(256, 64, 64, 8, g, da, xdt, out, True) is True
    assert scan_diag256.supported(256, 64, 64, 8, g, da, xdt, out, False) is False
    with pytest.raises(ValueError):
        scan_diag256.fused_into(g, da, xdt, out, assume_negative_A=False)


def test_band_guard(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_BM", "16")
    with pytest.raises(ValueError):
        scan_diag256.band()
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_BM", "32")
    assert scan_diag256.band() == 32

@_DEVICE_SKIP
def test_single_sequence_skips_fusion_by_default(monkeypatch) -> None:
    """Regression guard for the batch-width gate.

    A single sequence must stay on the torch path: the fused kernel measured *slower*
    there (+7.5 ms device at 4K, +22.4 at 1K, +14.0 at 2K, never positive), and only pays
    off with several sequences in flight (-242 ms at conc8 8K).  Bit-identity against the
    unfused reference must hold in either regime.
    """
    total, chunk = 1024, 256
    dev, x, dt, A, B, C, D, state = _inputs(total, seed=21)
    monkeypatch.delenv("TILEINFER_SCAN_DECAY_MIN_SEQS", raising=False)
    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "1")
    calls = _count_fused(monkeypatch)
    got, got_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    assert calls["n"] == 0, "nseq=1 must not take the fused kernel"

    monkeypatch.setenv("TILEINFER_SCAN_DECAY_FUSED", "0")
    ref, ref_state = _run(dev, x, dt, A, B, C, D, state, total, chunk)
    assert torch.equal(got, ref)
    assert torch.equal(got_state, ref_state)
