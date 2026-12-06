"""Fused gated RMSNorm for the NemotronH mamba mixer (B4).

``Mixer2RMSNormGated.forward_native`` (vLLM ``layers/mamba/mamba_mixer2.py``) runs the
gate and the grouped RMSNorm as five separate ops: ``silu``, ``mul``, ``pow``, ``mean``,
``rsqrt``, ``mul`` -- plus a cast before the final ``weight *``.  On this target the norm
core alone measures 76.4 us per call at T=2048/N=4096/group=512, against 42.3 us when the
grouped reduction is a single ``torch_npu.npu_rms_norm`` over the ``[..., groups,
group_size]`` view: 34.0 us per call, and the mixer norm runs once per mamba layer per
step, so it is ~14 ms per 4K conc8 run (414 calls).

What this is *not*
------------------
It is not bit-identical, and it cannot be: the eager path multiplies ``weight`` **after**
narrowing to bf16 (``self.weight * x.to(input_dtype)``, bf16 x bf16), while ``npu_rms_norm``
returns fp32 and the weight multiply therefore happens before the single narrowing.  The
two orders differ by at most one bf16 ulp per element.  The tolerance gate for accepting
this path is a relative error at or below 4.883e-4, which is the same band the other fused
paths are held to; a C2 logprob check is still required before this counts as accepted.

Only the single-rank, multi-group case is fused.  The ``n_groups == 1`` branch does a
tensor-parallel reduction and the general branch all-gathers, so both keep the vendor
implementation rather than growing a second copy of that logic here.
"""

import os
import sys

from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["enabled", "forward_gated", "install_gated_rmsnorm", "STATS"]

STATS: Dict[str, Any] = {"fused": 0, "fallback": 0, "last_exc": ""}

_ONES: Dict[int, Tuple[Any, torch.Tensor]] = {}


def enabled() -> bool:
    """``TILEINFER_GATED_RMSNORM_FUSED``, on by default once the C2 check is recorded."""
    raw = os.environ.get("TILEINFER_GATED_RMSNORM_FUSED", "1")
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def _ones(n: int, like: torch.Tensor) -> torch.Tensor:
    """Cached ``ones(n)`` for the gamma argument.

    ``npu_rms_norm`` rejects ``gamma=None`` (``Expected a proper Tensor ... 'gamma'``), so a
    real tensor is required.  It is a pure constant, so it is cached per size and kept alive
    by the module-level dict; the weakref identity check is what stops a recycled ``id``
    from returning a different (or freed) tensor.
    """
    key = n
    entry = _ONES.get(key)
    if entry is not None:
        ref, tensor = entry
        if ref() is tensor and tensor.device == like.device and tensor.dtype == torch.float32:
            return tensor
    tensor = torch.ones(n, dtype=torch.float32, device=like.device)
    import weakref

    _ONES[key] = (weakref.ref(tensor), tensor)
    return tensor


def forward_gated(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Drop-in replacement for ``Mixer2RMSNormGated.forward_native``.

    Falls back to the stored original on any geometry or runtime it does not cover, so a
    surprising model configuration degrades to the vendor math instead of raising.
    """
    original = getattr(type(self), "_tileinfer_gated_orig", None)
    try:
        if (
            not enabled()
            or original is None
            or self.tp_size != 1
            or not getattr(self, "use_rms_norm", False)
            or getattr(self, "n_groups", 1) <= 1
            or x.dim() < 2
            or x.shape[-1] % self.group_size
            or not x.is_contiguous()
            # The final ``weight * y.to(dtype)`` only stays a single bf16 multiply when the
            # weight is already in the activation dtype.  With an fp32 weight the product
            # promotes and the fused form measured 11.8 us *slower* per call, so that case
            # keeps the vendor body instead of eating a regression.
            or self.weight is None
            or self.weight.dtype != x.dtype
        ):
            STATS["fallback"] += 1
            return original(self, x, gate)

        import torch_npu  # noqa: F401 - imported here so CPU-only imports stay cheap

        input_dtype = x.dtype
        xg = x * torch.nn.functional.silu(gate.to(torch.float32))
        *prefix, hidden = xg.shape
        group_count = hidden // self.group_size
        grouped = xg.view(*prefix, group_count, self.group_size)
        normed, _ = torch_npu.npu_rms_norm(
            grouped, _ones(self.group_size, grouped), self.variance_epsilon
        )
        y = normed.view(*prefix, hidden)
        STATS["fused"] += 1
        return self.weight * y.to(input_dtype)
    except Exception as exc:  # noqa: BLE001 - never fail the layer over an optimisation
        STATS["fallback"] += 1
        STATS["last_exc"] = f"{type(exc).__name__}: {exc}"
        if original is None:
            raise
        return original(self, x, gate)


def install_gated_rmsnorm() -> bool:
    """Patch ``Mixer2RMSNormGated.forward_native`` in place (idempotent)."""
    try:
        from vllm.model_executor.layers.mamba.mamba_mixer2 import Mixer2RMSNormGated
    except Exception:  # noqa: BLE001 - non-Nemotron environments are fine
        return False
    if getattr(Mixer2RMSNormGated, "_tileinfer_gated_patched", False):
        return True
    Mixer2RMSNormGated._tileinfer_gated_orig = Mixer2RMSNormGated.forward_native
    Mixer2RMSNormGated.forward_native = forward_gated
    Mixer2RMSNormGated._tileinfer_gated_patched = True
    # Stamped at install so a log line proves which arm a run belonged to: a C2 A/B whose
    # two arms both silently took the vendor path would otherwise look identical and pass.
    print(
        f"[tileinfer] gated RMSNorm patch installed, fused={enabled()}",
        file=sys.stderr,
        flush=True,
    )
    return True
