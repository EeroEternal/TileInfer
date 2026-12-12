"""Qwen4 fused ``combine+mix`` bridge: one custom op for ``AscendTextGatedResidual.combine_and_mix``.

What it adds on top of the existing HC work
-------------------------------------------
The repo already ships the pieces separately: ``bridge/qwen4_hc_combine.py`` replaces
``.combine`` (and its Triton kernel already emits the per-(row,stream) ``rstd``), and
``bridge/qwen4_hc.py`` replaces ``.mix`` (which accepts an ``rstd`` hint and then skips its own
stats kernel).  Between them they hand ``rstd`` through a device-keyed static channel with a
stamp and a miss fallback.

This bridge collapses the pair into **one** op on ``combine_and_mix``: it calls the *same*
provider entry points (``hc_combine.plan/launch`` and ``hc_mix.hc_mix``) inside one invocation,
so ``rstd`` goes from combine to mix **in-process** -- no channel, no stamp validation, no miss
path, and one Python call / one custom op per boundary instead of two.  The kernels are not
duplicated; this is packaging, and it is expected to be bitwise identical to the channel path
(combine rounds once; ``rstd`` is the same ``rsqrt(ssq/H+eps)``; mix skips the same stats pass).

Fail-closed, prefill-only
-------------------------
* installed only when ``TILEINFER_QWEN4_HC_COMBINE_MIX=1``; default off;
* only for ``T >= TILEINFER_QWEN4_HC_COMBINE_MIX_MIN_T`` (default 1024), gate present, the
  module's ``_textgr_enabled`` true, on NPU, and never while a stream capture is active;
* the op body **never raises**: capture / plan miss / kernel error all fall back to a torch
  combine + ``hc_mix`` inside the op, so a graph never dies on this path;
* everything outside the band calls the saved original ``combine_and_mix``.

Layering: L5 (``bridge/``).  It imports the two L4 providers (torch/triton only) and, inside
``install()`` only, ``vllm-ascend``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

from ..providers.capability import hc_combine as _combine
from ..providers.capability import hc_mix as _mix

logger = logging.getLogger(__name__)

_TRUE = {"1", "true", "yes", "on"}
_ENV = "TILEINFER_QWEN4_HC_COMBINE_MIX"
_MIN_ENV = "TILEINFER_QWEN4_HC_COMBINE_MIX_MIN_T"
_OFF = "TILEINFER_DISABLE_QWEN4_HC_COMBINE_MIX"
DEFAULT_MIN_T = 1024

_CFG: Dict[str, Any] = {"enabled": False, "min_t": DEFAULT_MIN_T}
_STATS: Dict[str, Any] = {
    "kernel_fused": 0, "fused_calls": 0, "orig": 0, "fallback": 0, "plan_none": 0,
    "capture": 0, "last_exc": "", "plan_reasons": {},
}
#: opt-in: write ``_STATS`` to this file after every call so an external A/B can prove the
#: fused *kernel* actually ran (not just that the wrapper was "eligible").
_STATS_PATH = os.environ.get("TILEINFER_QWEN4_HC_COMBINE_MIX_STATS", "")


def _dump() -> None:
    if not _STATS_PATH:
        return
    try:
        with open(f"{_STATS_PATH}.{os.getpid()}", "w") as fh:
            json.dump(_STATS, fh)
    except Exception:  # noqa: BLE001
        pass
_ORIG = None
_PATCHED = False
_TARGET_CLS = None

# per-device rstd/stamp buffers; prefill is not captured, so growth here is safe and only the
# capture branch (which never allocates) is refused.
_SLOTS: Dict[Any, Dict[str, Any]] = {}


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def configure_from_env() -> Dict[str, Any]:
    """The only place that reads the environment; called from ``install()``."""
    try:
        min_t = int(os.environ.get(_MIN_ENV, DEFAULT_MIN_T))
    except ValueError:
        min_t = DEFAULT_MIN_T
    _CFG["min_t"] = min_t
    _CFG["enabled"] = (not _truthy(_OFF)) and _truthy(_ENV)
    return dict(_CFG)


def _capturing() -> bool:
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001
        return False


def _slot(device, t: int) -> Dict[str, Any]:
    s = _SLOTS.get(device)
    if s is None or int(s["rstd"].shape[0]) < t:
        s = {
            "rstd": torch.empty((t, _mix.HC), dtype=torch.float32, device=device),
            "stamp": torch.empty((1,), dtype=torch.int32, device=device),
            "seq": 0,
        }
        _SLOTS[device] = s
    return s


def _torch_combine(residual, block_output, injection):
    t, d = int(residual.shape[0]), int(residual.shape[1])
    hc = _mix.HC
    h = d // hc
    r = residual.to(torch.float32).view(t, hc, h)
    b = block_output.to(torch.float32).unsqueeze(1)
    if injection is not None:
        b = b * injection.to(torch.float32).unsqueeze(-1)
    return (r + b).reshape(t, d).to(residual.dtype)


def _why_plan_none(residual, block_output, injection) -> str:
    """Best-effort reason ``hc_combine.plan`` returned None (diagnostic only)."""
    if residual.ndim != 2:
        return "ndim"
    rows, dim = int(residual.shape[0]), int(residual.shape[1])
    if dim % _mix.HC:
        return "dim_mod_hc"
    if tuple(block_output.shape) != (rows, dim // _mix.HC):
        return "block_shape"
    if residual.dtype is not torch.bfloat16:
        return "res_dtype"
    if block_output.dtype is not residual.dtype:
        return "blk_dtype"
    if injection is not None:
        if tuple(injection.shape) != (rows, _mix.HC):
            return "inj_shape"
        if injection.dtype not in (torch.bfloat16, torch.float32):
            return "inj_dtype"
    return "other(tile/pow2/npu/stride)"


def _run(residual, block_output, injection, down, up, gamma, gate, eps):
    """Never raises: capture / plan miss / kernel error -> torch combine + ``hc_mix``."""
    t = int(residual.shape[0])
    try:
        if _capturing():
            _STATS["capture"] += 1
            comb = _torch_combine(residual, block_output, injection)
            mixed, inj = _mix.hc_mix(comb, down, up, gamma, eps=eps, gate=gate)
            _dump()
            return comb, mixed, inj
        p = _combine.plan(residual, block_output, injection, _mix.HC)
        if p is None or not _mix.stats_is_rstd_only(t, gate is not None):
            _STATS["plan_none"] += 1
            _k = _why_plan_none(residual, block_output, injection)
            _STATS["plan_reasons"][_k] = _STATS["plan_reasons"].get(_k, 0) + 1
            comb = _torch_combine(residual, block_output, injection)
            mixed, inj = _mix.hc_mix(comb, down, up, gamma, eps=eps, gate=gate)
            _dump()
            return comb, mixed, inj
        s = _slot(residual.device, t)
        s["seq"] += 1
        rstd = s["rstd"][:t]
        p2 = dict(p)
        p2["stats"] = {"rstd": rstd, "stamp": s["stamp"], "seq": s["seq"], "eps": float(eps)}
        comb = _combine.launch(residual, block_output, injection, p2)
        mixed, inj = _mix.hc_mix(comb, down, up, gamma, eps=float(eps), gate=gate, rstd=rstd)
        _STATS["kernel_fused"] += 1
        _dump()
        return comb, mixed, inj
    except Exception as exc:  # noqa: BLE001 - never let the op abort a graph
        _STATS["fallback"] += 1
        _STATS["last_exc"] = f"{type(exc).__name__}: {exc}"
        comb = _torch_combine(residual, block_output, injection)
        mixed, inj = _mix.hc_mix(comb, down, up, gamma, eps=eps, gate=gate)
        _dump()
        return comb, mixed, inj


@torch.library.custom_op("tileinfer::hc_combine_mix", mutates_args=())
def hc_combine_mix_op(
    residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor,
    down: torch.Tensor, up: torch.Tensor, gamma: torch.Tensor, gate: torch.Tensor, eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _run(residual, block_output, injection, down, up, gamma, gate, float(eps))


@hc_combine_mix_op.register_fake
def _(residual, block_output, injection, down, up, gamma, gate, eps):
    t, d = residual.shape[0], residual.shape[1]
    return (residual.new_empty((t, d)), residual.new_empty((t, d // _mix.HC)),
            injection.new_empty((t, injection.shape[1])))


def _wrapped(self, hidden_states, prev_block_output, prev_injection):
    gate = getattr(self, "_textgr_gate", None)
    t = hidden_states.shape[0] if hidden_states.dim() == 2 else 0
    eligible = (
        _CFG["enabled"]
        and prev_injection is not None
        and gate is not None
        and getattr(self, "_textgr_enabled", False)
        and hidden_states.dim() == 2
        and hidden_states.device.type == "npu"
        and t >= _CFG["min_t"]
    )
    if eligible:
        args = (
            hidden_states, prev_block_output, prev_injection, self._textgr_down,
            self._textgr_up, self._textgr_gamma, gate, float(self.config.rms_norm_eps),
        )
        if torch.compiler.is_compiling():
            return hc_combine_mix_op(*args)
        try:
            out = hc_combine_mix_op(*args)
            _STATS["fused_calls"] += 1
            _dump()
            return out
        except Exception as exc:  # noqa: BLE001 - eager fail-open
            _STATS["fallback"] += 1
            _STATS["last_exc"] = f"{type(exc).__name__}: {exc}"
    if not torch.compiler.is_compiling():
        _STATS["orig"] += 1
    return _ORIG(self, hidden_states, prev_block_output, prev_injection)


def install() -> Any:
    """Patch ``AscendTextGatedResidual.combine_and_mix``; ``False`` on any failure."""
    global _ORIG, _PATCHED, _TARGET_CLS
    configure_from_env()
    if not _CFG["enabled"]:
        logger.info("TileInfer HC combine+mix: disabled (set %s=1 to enable)", _ENV)
        return {"installed": False, "reason": f"disabled by default ({_ENV} not set)"}
    ok, reason = _combine.available()
    if not ok:
        logger.info("TileInfer HC combine+mix: combine unavailable (%s)", reason)
        return {"installed": False, "reason": f"hc_combine unavailable: {reason}"}
    try:
        from vllm_ascend.models.qwen4_exp import hc_fused
    except Exception as exc:  # noqa: BLE001
        logger.info("TileInfer HC combine+mix: cannot import hc_fused (%s: %s)",
                    type(exc).__name__, exc)
        return {"installed": False, "reason": f"import failed: {type(exc).__name__}: {exc}"}
    cls = getattr(hc_fused, "AscendTextGatedResidual", None)
    if cls is None or not hasattr(cls, "combine_and_mix"):
        return {"installed": False, "reason": "AscendTextGatedResidual.combine_and_mix missing"}
    if _PATCHED and cls is _TARGET_CLS:
        return {"installed": True, "reason": "already installed", "idempotent": True}
    _ORIG = cls.combine_and_mix
    _TARGET_CLS = cls
    cls.combine_and_mix = _wrapped
    _PATCHED = True
    logger.info("TileInfer HC combine+mix: installed (min_t=%d, one fused op)", _CFG["min_t"])
    return {"installed": True, "reason": f"patched combine_and_mix, min_t={_CFG['min_t']}"}


def uninstall() -> None:
    global _ORIG, _PATCHED
    if _TARGET_CLS is not None and _ORIG is not None:
        _TARGET_CLS.combine_and_mix = _ORIG
    _ORIG = None
    _PATCHED = False


def stats() -> Dict[str, Any]:
    return dict(_STATS)


__all__ = ["configure_from_env", "hc_combine_mix_op", "install", "stats", "uninstall"]
