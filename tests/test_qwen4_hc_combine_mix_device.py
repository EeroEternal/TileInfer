"""Device tests for the fused **combine+mix** bridge (`qwen4_hc_combine_mix`).

The bridge collapses ``AscendTextGatedResidual.combine_and_mix`` into one opaque custom op by
reusing ``hc_combine.plan/launch`` (which already emits ``rstd``) and ``hc_mix.hc_mix(rstd=...)``.
Two acceptance facts, both device assertions:

1. **bitwise parity with the two-op path** -- ``combined`` and ``mixed``/``injection`` must be
   ``torch.equal`` to ``hc_combine.launch`` + ``hc_mix.hc_mix`` (same kernels, ``rstd`` handed
   over in-process instead of through the stamped channel);
2. **ULP parity with the engine-free reference** -- ``models/qwen4_hc.hc_mix_torch`` is the
   semantic standard; the distance is the bf16 narrowing the kernel is allowed to have.

Plus the two guards that make it shippable: ``install`` is fail-closed (env off -> not installed)
and the op is Dynamo-opaque (``torch.compile(fullgraph=True)`` compiles and equals eager).

Skipped on a box with no usable NPU; see ``test_qwen4_gbsa_device.py`` for the probe rationale.
"""

from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("triton")

from tileinfer.bridge import qwen4_hc_combine_mix as bridge  # noqa: E402
from tileinfer.models.qwen4_hc import hc_mix_torch  # noqa: E402
from tileinfer.providers.capability import hc_combine as combine_kernel  # noqa: E402
from tileinfer.providers.capability import hc_mix as mix_kernel  # noqa: E402

DEV = "npu:0"
HC, H, RANK, D = mix_kernel.HC, mix_kernel.H, mix_kernel.RANK, mix_kernel.D
EPS = 1e-6


@pytest.fixture(scope="module", autouse=True)
def _npu_backend():
    try:
        value = torch.zeros(4, dtype=torch.float32, device=DEV) + 1.0
        torch.npu.synchronize()
        if float(value.sum().item()) != 4.0:
            pytest.skip("torch_npu returned a wrong tiny result; skipping device tests")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torch_npu backend unavailable: {type(exc).__name__}: {str(exc)[:200]}")


@pytest.fixture(autouse=True)
def _clean():
    bridge.uninstall()
    yield
    bridge.uninstall()


def _tensors(t, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    wd = torch.randn(RANK, D, generator=g).to(DEV).to(torch.bfloat16) * 0.02
    wu = torch.randn(D, RANK, generator=g).to(DEV).to(torch.bfloat16) * 0.02
    wg = torch.randn(HC, D, generator=g).to(DEV).to(torch.bfloat16) * 0.02
    gamma = torch.randn(D, generator=g).to(DEV).to(torch.float32) * 0.1
    residual = torch.randn(t, D, generator=g).to(DEV).to(torch.bfloat16)
    block = torch.randn(t, H, generator=g).to(DEV).to(torch.bfloat16)
    inj = (2.0 * torch.sigmoid(torch.randn(t, HC, generator=g))).to(DEV).to(torch.bfloat16)
    return residual, block, inj, wd, wu, wg, gamma


def _rel(a, b):
    a = a.float(); b = b.float()
    d = float(b.pow(2).mean().sqrt())
    return 0.0 if d == 0 else float((a - b).pow(2).mean().sqrt() / d)


@pytest.mark.npu
@pytest.mark.parametrize("t", [1024, 3840])
def test_bitwise_equals_two_op_path(t):
    residual, block, inj, wd, wu, wg, gamma = _tensors(t)
    cf, mf, inf_ = bridge._run(residual, block, inj, wd, wu, gamma, wg, EPS)
    p = combine_kernel.plan(residual, block, inj, HC)
    assert p is not None
    c2 = combine_kernel.launch(residual, block, inj, p)
    m2, i2 = mix_kernel.hc_mix(c2, wd, wu, gamma, eps=EPS, gate=wg)
    assert torch.equal(cf, c2), "combined must be bitwise equal"
    assert torch.equal(mf, m2), "mixed must be bitwise equal"
    assert torch.equal(inf_, i2), "injection must be bitwise equal"


@pytest.mark.npu
@pytest.mark.parametrize("t", [1024, 3840])
def test_matches_engine_free_reference_ulp(t):
    residual, block, inj, wd, wu, wg, gamma = _tensors(t, seed=1)
    ref_comb = (residual.float().view(t, HC, H)
                + block.float().unsqueeze(1) * inj.float().unsqueeze(-1)).reshape(t, D).to(torch.bfloat16)
    mref, iref = hc_mix_torch(ref_comb, wd, wu, gamma, EPS, gate_w=wg, style="upstream")
    _cf, mf, inf_ = bridge._run(residual, block, inj, wd, wu, gamma, wg, EPS)
    assert _rel(mf, mref) < 1e-2
    assert float((inf_.float() - iref).abs().max()) < 2e-2


@pytest.mark.npu
def test_fallback_when_plan_rejects(monkeypatch):
    # fp32 residual -> hc_combine.plan refuses; _run must fall back to torch combine + hc_mix,
    # not raise.
    t = 1024
    residual, block, inj, wd, wu, wg, gamma = _tensors(t)
    residual = residual.float()
    cf, mf, inf_ = bridge._run(residual, block, inj, wd, wu, gamma, wg, EPS)
    assert cf.dtype is torch.float32 and mf.shape == (t, H) and inf_.shape == (t, HC)


@pytest.mark.npu
def test_compile_fullgraph_matches_eager():
    t = 1024
    residual, block, inj, wd, wu, wg, gamma = _tensors(t)

    def fn(r, b, i):
        return bridge.hc_combine_mix_op(r, b, i, wd, wu, gamma, wg, EPS)

    compiled = torch.compile(fn, backend="eager", fullgraph=True)
    a = compiled(residual, block, inj)
    e = fn(residual, block, inj)
    assert torch.equal(a[1], e[1]) and torch.equal(a[2], e[2])


@pytest.mark.npu
def test_install_is_fail_closed_and_reversible():
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.delenv("TILEINFER_QWEN4_HC_COMBINE_MIX", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_HC_COMBINE_MIX", raising=False)
    try:
        assert bridge.install().get("installed") is False
        monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_MIX", "1")
        from vllm_ascend.models.qwen4_exp import hc_fused
        orig = hc_fused.AscendTextGatedResidual.combine_and_mix
        assert bridge.install().get("installed") is True
        assert hc_fused.AscendTextGatedResidual.combine_and_mix.__name__ == "_wrapped"
        bridge.uninstall()
        assert hc_fused.AscendTextGatedResidual.combine_and_mix is orig
    finally:
        monkeypatch.undo()
