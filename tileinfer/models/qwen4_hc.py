"""Engine-free reference for Qwen4's Hyper-Connection entry mix (``HC.mix``).

This is the semantic standard the device kernel is checked against: plain torch, no vLLM, no
device-specific op.  It mirrors ``vllm/models/qwen4_exp/common/hyperconnection.py``
(``GatedResidual``) step for step, but with the *inference* shape the fused operator takes: a
flat ``[T, hc*H]`` activation, the low-rank down/up weights and the fp32 norm affine.

The operator this replaces is ``aclnn TextGatedResidual`` (``torch.ops.cann_ops_transformer.
text_gated_residual``), called from ``vllm_ascend/models/qwen4_exp/hc_fused.py``.

Pipeline (one call, ``hc = 4`` streams of width ``H = 2048``, rank ``R = 256``)::

    x        [T, hc*H]  bf16
    xn       [T, hc*H]  per-stream Gemma RMSNorm, fp32 math, stored bf16
    lr       [T, R]     xn @ down.T          (bf16 in, fp32 accumulate)
    lr'      [T, R]     silu(lr / hc)
    gate     [T, hc*H]  sigmoid(lr' @ up.T)
    mixed    [T, H]     sum_s gate[:, s*H:(s+1)*H] * xn[:, s*H:(s+1)*H] / hc
    inject   [T, hc]    2 * sigmoid((xn @ gate_w.T) / hc)     (optional)

``inject`` is a *weight*, not a logit: the consumer (``hc_combine`` /
``combine_final``) multiplies the block output by it before adding the residual, and the
upstream torch path applies the same ``2*sigmoid(x/hc)`` in ``combine()``.

Two accumulation styles are exposed because they differ by ~1 bf16 ulp and the device
operator has to be compared against the one it actually implements:

``style="upstream"``
    Every intermediate is narrowed to the activation dtype exactly where the upstream module
    does it (``F.linear`` output bf16, ``/hc`` bf16, ``silu`` bf16, ``sigmoid`` bf16, product
    bf16, ``mean`` in fp32 accumulation).  This is the reference for C2-style equivalence.

``style="fp32"``
    All of the above accumulated in fp32 and rounded once at the end.  It is the numeric
    upper bound: the distance between the two styles is the narrowing error the kernel is
    allowed to have.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = ["hc_mix_torch", "grouped_gemma_rmsnorm_torch", "HC_MIX_HC", "HC_MIX_RANK", "HC_MIX_H"]


HC_MIX_HC = 4
HC_MIX_H = 2048
HC_MIX_RANK = 256


def grouped_gemma_rmsnorm_torch(
    x: torch.Tensor, gamma: torch.Tensor, eps: float, hc: int = HC_MIX_HC
) -> torch.Tensor:
    """Per-stream Gemma RMSNorm over the last ``hc`` groups of ``x``.

    ``gamma`` is the checkpoint's ``hc_norm.weight`` (fp32, ``[hc*H]``); Gemma's affine is
    ``(1 + gamma)``.  The variance is computed in fp32 over each ``H``-wide stream, and the
    result is narrowed to ``x.dtype`` — the same boundary the reference Triton kernel in
    ``vllm_ascend/ops/triton/qwen4_exp/hc.py`` has (it stores an fp32 value, the destination
    tensor is bf16).
    """
    if x.ndim != 2:
        raise ValueError(f"expected [T, hc*H], got shape {tuple(x.shape)}")
    total = x.shape[-1]
    if total % hc:
        raise ValueError(f"{total} is not divisible by hc={hc}")
    width = total // hc
    xf = x.to(torch.float32).view(x.shape[0], hc, width)
    var = xf.square().mean(dim=-1, keepdim=True)
    xn = (xf * torch.rsqrt(var + float(eps))).view(x.shape[0], total)
    xn = xn * (1.0 + gamma.to(torch.float32))
    return xn.to(x.dtype)


def hc_mix_torch(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    gate_w: torch.Tensor | None = None,
    hc: int = HC_MIX_HC,
    style: str = "upstream",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference ``HC.mix``: ``(mixed [T,H], injection [T,hc] or None)``."""
    if style not in ("upstream", "fp32"):
        raise ValueError(f"unknown style {style!r}")
    xn = grouped_gemma_rmsnorm_torch(x, gamma, eps, hc)
    width = xn.shape[-1] // hc

    if style == "fp32":
        xf = xn.to(torch.float32)
        lowrank = F.linear(xf, down.to(torch.float32)) / hc
        lowrank = F.silu(lowrank)
        gate = torch.sigmoid(F.linear(lowrank, up.to(torch.float32)))
        mixed = (gate.view(-1, hc, width) * xf.view(-1, hc, width)).mean(dim=-2)
        injection = None
        if gate_w is not None:
            injection = 2.0 * torch.sigmoid(
                F.linear(xf, gate_w.to(torch.float32)) / hc
            )
        return mixed.to(x.dtype), injection

    # upstream: narrow at exactly the same points as common/hyperconnection.py
    lowrank = F.linear(xn, down) / hc
    lowrank = F.silu(lowrank)
    gate = torch.sigmoid(F.linear(lowrank, up))
    mixed = (gate.view(-1, hc, width) * xn.view(-1, hc, width)).mean(dim=-2)
    injection = None
    if gate_w is not None:
        injection = 2.0 * torch.sigmoid(F.linear(xn, gate_w) / hc)
    return mixed.to(x.dtype), (injection.to(x.dtype) if injection is not None else None)
