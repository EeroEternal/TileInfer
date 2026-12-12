"""Qwen4 sampling bridge: partial top-k/top-p instead of the full-vocab sort.

The vendor sampler calls ``torch_npu.npu_top_k_top_p``, which sorts all 248,320
logits per row on every decode step.  At batch 24 this costs about 0.9 ms per
step, while only the first k candidates can survive top-k.  This bridge selects
``k_max + 128`` candidates with ``torch.topk`` and applies top-p over those
candidates.

Correctness constraints:

* float32, contiguous 2-D logits only;
* ``has_topp_only_rows`` must be false (every row has an active top-k);
* ``max(k) + 128 <= 1024`` and the host-side max top-k must be available;
* ties at the k-th boundary are preserved for tie groups up to 128 values;
* anything outside these conditions delegates to the saved vendor function.

The k-th boundary rule matches vLLM's reference implementation and the vendor
operator: values equal to the k-th one are kept, not only exactly k indices.
The tie order is made deterministic (descending original index in the
descending-value list) so equal-valued logits do not change the finite set.

The switch is read once at install time and is fail-closed:

``TILEINFER_QWEN4_SAMPLER_TOPK=1``
    install the partial selector.
``TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK=1``
    force the vendor path even if the opt-in variable is set.

The bridge imports no vLLM or torch_npu module at import time; a CPU-only test
box and a bare ``import tileinfer`` never touch the engine.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

import torch

_ENV = "TILEINFER_QWEN4_SAMPLER_TOPK"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK"

_TRUE = {"1", "true", "yes", "on"}
_EXTRA_TOPK = 128
_MAX_TOPK = 1024

_MAX_TOP_K: Optional[int] = None
_ENABLED = False
_INSTALLED = False
_REPORT: Dict[str, Any] = {}
_ORIG_APPLY: Any = None
_ORIG_TOPP: Any = None
_ORIG_GET: Any = None
_TARGET_MODULE: Any = None
_TARGET_TOPP: Any = None
_TARGET_STATES: Any = None
_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    "vendor_calls": 0,
    "fallback_no_k": 0,
    "fallback_shape": 0,
}


def configure_from_env() -> Dict[str, Any]:
    """Read the switch once; no trace-surface code reads ``os.environ``."""
    global _ENABLED
    disabled = (os.environ.get(_DISABLE_ENV) or "").strip().lower() in _TRUE
    requested = (os.environ.get(_ENV) or "").strip().lower() in _TRUE
    _ENABLED = bool(requested and not disabled)
    return {
        "enabled": _ENABLED,
        "requested": requested,
        "disabled_by": _DISABLE_ENV if disabled else "",
    }


def note_max_top_k(value: Optional[int]) -> None:
    """Record the host-side max top-k for the next sampler call."""
    global _MAX_TOP_K
    _MAX_TOP_K = value


def _take_max_top_k() -> Optional[int]:
    global _MAX_TOP_K
    value = _MAX_TOP_K
    _MAX_TOP_K = None
    return value


def partial_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor,
    p: Optional[torch.Tensor],
    k_max: int,
) -> Optional[torch.Tensor]:
    """Return a masked copy, or ``None`` when the vendor operator must run."""
    if logits.dim() != 2 or logits.dtype != torch.float32:
        return None
    if not logits.is_contiguous():
        return None
    if k.device != logits.device:
        return None
    if p is not None and (p.dtype != torch.float32 or p.device != logits.device):
        return None

    vocab = int(logits.shape[-1])
    if k_max <= 0 or k_max > _MAX_TOPK or k_max >= vocab:
        return None
    if logits.shape[0] < 8:
        return None

    candidate_k = k_max + _EXTRA_TOPK
    if candidate_k > _MAX_TOPK or candidate_k > vocab:
        return None

    values, indices = torch.topk(logits, candidate_k, dim=-1)
    # Equal values: descending original index in the descending-value order.
    # This is the tie order the reference/vendor path keeps after top-p.
    index_order = torch.argsort(indices.float(), dim=-1, descending=True)
    values = values.gather(1, index_order)
    indices = indices.gather(1, index_order)
    value_order = torch.argsort(values, dim=-1, descending=True, stable=True)
    values = values.gather(1, value_order)
    indices = indices.gather(1, value_order)

    k_values = k.to(torch.long)
    boundary_index = (k_values - 1).clamp_(0, candidate_k - 1)[:, None]
    threshold = values.gather(1, boundary_index)
    keep = values >= threshold

    if p is not None:
        masked = torch.where(keep, values, torch.full_like(values, float("-inf")))
        probs = torch.softmax(masked, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        keep = ((cumulative - probs) < p[:, None]) & keep
        keep[:, 0] = True

    out = torch.full_like(logits, float("-inf"))
    out.scatter_(
        1,
        indices,
        torch.where(keep, values, torch.full_like(values, float("-inf"))),
    )
    return out


def _apply_wrapper(
    logits: torch.Tensor,
    k: Optional[torch.Tensor],
    p: Optional[torch.Tensor],
    has_topp_only_rows: bool = True,
) -> torch.Tensor:
    if k is None or has_topp_only_rows:
        _COUNTERS["fallback_no_k"] += 1
        _COUNTERS["vendor_calls"] += 1
        return _ORIG_APPLY(  # type: ignore[misc]
            logits, k, p, has_topp_only_rows=has_topp_only_rows
        )

    k_max = _take_max_top_k()
    if k_max is None:
        _COUNTERS["fallback_no_k"] += 1
        _COUNTERS["vendor_calls"] += 1
        return _ORIG_APPLY(  # type: ignore[misc]
            logits, k, p, has_topp_only_rows=has_topp_only_rows
        )

    selected = partial_top_k_top_p(logits, k, p, k_max)
    if selected is None:
        _COUNTERS["fallback_shape"] += 1
        _COUNTERS["vendor_calls"] += 1
        return _ORIG_APPLY(  # type: ignore[misc]
            logits, k, p, has_topp_only_rows=has_topp_only_rows
        )
    _COUNTERS["ours_calls"] += 1
    return selected


def _get_top_k_top_p_wrapper(self: Any, expanded_idx_mapping: Any, idx_mapping_np: Any,
                             vocab_size: int):
    result = _ORIG_GET(  # type: ignore[misc]
        self, expanded_idx_mapping, idx_mapping_np, vocab_size
    )
    top_k = result[0]
    if top_k is None:
        note_max_top_k(None)
    else:
        try:
            note_max_top_k(int(self.top_k.np[idx_mapping_np].max()))
        except Exception:  # noqa: BLE001 - a missing host mirror must mean fallback
            note_max_top_k(None)
    return result


def _patch_targets() -> Dict[str, Any]:
    global _ORIG_APPLY, _ORIG_TOPP, _ORIG_GET, _TARGET_MODULE, _TARGET_TOPP, _TARGET_STATES
    import importlib

    module = importlib.import_module("vllm_ascend.worker.v2.sample.apply_top_k_top_p")
    topp = importlib.import_module("vllm.v1.sample.ops.topk_topp_sampler")
    states = importlib.import_module("vllm.v1.worker.gpu.sample.states")

    _TARGET_MODULE = module
    _TARGET_TOPP = topp
    _TARGET_STATES = states
    _ORIG_APPLY = module.apply_top_k_top_p
    _ORIG_TOPP = getattr(topp, "apply_top_k_top_p_triton", None)
    _ORIG_GET = states.SamplingStates.get_top_k_top_p

    module.apply_top_k_top_p = _apply_wrapper
    if hasattr(topp, "apply_top_k_top_p_triton"):
        topp.apply_top_k_top_p_triton = _apply_wrapper
    states.SamplingStates.get_top_k_top_p = _get_top_k_top_p_wrapper
    return {
        "target": "vllm_ascend.worker.v2.sample.apply_top_k_top_p",
        "topp_target": "vllm.v1.sample.ops.topk_topp_sampler.apply_top_k_top_p_triton",
        "states_target": "vllm.v1.worker.gpu.sample.states.SamplingStates.get_top_k_top_p",
    }


def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Idempotent install.  Unset/zero switch leaves the vendor path untouched."""
    global _ENABLED, _INSTALLED, _REPORT
    env = configure_from_env()
    if enabled is not None:
        _ENABLED = bool(enabled)
    if not _ENABLED:
        _REPORT = {"installed": False, "reason": f"disabled by {_ENV}", **env}
        return _REPORT
    if _INSTALLED:
        return dict(_REPORT, reason="already installed", idempotent=True)
    try:
        targets = _patch_targets()
    except Exception as exc:  # noqa: BLE001 - failed patch must leave the vendor intact
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return _REPORT
    _INSTALLED = True
    _REPORT = {
        "installed": True,
        "reason": "ok",
        **env,
        "enabled": _ENABLED,
        **targets,
        "extra_topk": _EXTRA_TOPK,
    }
    return _REPORT


def uninstall() -> bool:
    """Restore the saved call paths (test/rollback helper)."""
    global _INSTALLED, _ORIG_APPLY, _ORIG_TOPP, _ORIG_GET
    if not _INSTALLED:
        return False
    if _TARGET_MODULE is not None and _ORIG_APPLY is not None:
        _TARGET_MODULE.apply_top_k_top_p = _ORIG_APPLY
    if _TARGET_TOPP is not None and _ORIG_TOPP is not None:
        if hasattr(_TARGET_TOPP, "apply_top_k_top_p_triton"):
            _TARGET_TOPP.apply_top_k_top_p_triton = _ORIG_TOPP
    if _TARGET_STATES is not None and _ORIG_GET is not None:
        _TARGET_STATES.SamplingStates.get_top_k_top_p = _ORIG_GET
    _INSTALLED = False
    return True


def state() -> Dict[str, Any]:
    return {
        "installed": _INSTALLED,
        "enabled": _ENABLED,
        "reason": _REPORT.get("reason", ""),
        "extra_topk": _EXTRA_TOPK,
        "counters": dict(_COUNTERS),
    }


def metrics() -> Dict[str, Any]:
    return {"enabled": _ENABLED, "installed": _INSTALLED, "extra_topk": _EXTRA_TOPK,
            **dict(_COUNTERS)}


def reset_for_tests() -> None:
    """Test helper: restore any patched target, then forget process state."""
    global _MAX_TOP_K, _ENABLED, _INSTALLED, _REPORT, _ORIG_APPLY, _ORIG_TOPP, _ORIG_GET
    global _TARGET_MODULE, _TARGET_TOPP, _TARGET_STATES
    if _INSTALLED:
        try:
            uninstall()
        except Exception:  # noqa: BLE001 - a test reset must not hide the real state
            pass
    _MAX_TOP_K = None
    _ENABLED = False
    _INSTALLED = False
    _REPORT = {}
    _ORIG_APPLY = None
    _ORIG_TOPP = None
    _ORIG_GET = None
    _TARGET_MODULE = None
    _TARGET_TOPP = None
    _TARGET_STATES = None
    for key in _COUNTERS:
        _COUNTERS[key] = 0


__all__ = [
    "configure_from_env",
    "install",
    "metrics",
    "note_max_top_k",
    "partial_top_k_top_p",
    "reset_for_tests",
    "state",
    "uninstall",
]
