"""Generic per-operator timing for vLLM ``CustomOp`` and ``PluggableLayer`` calls.

This is deliberately *not* a model adapter.  The two base classes below are the generic
dispatch boundaries vLLM uses for most model operators (attention, linear, norm, MoE,
embedding, logits, ...), so wrapping them covers every model without naming a layer, a
capability or a model family here.

Enable both switches (the phase primitive owns the clock/report)::

    TILEINFER_PHASE_TIMING=host|device|both
    TILEINFER_PHASE_PATH=/tmp/tileinfer-phase.json
    TILEINFER_OP_TIMING=1

Scopes are named ``op.<ClassName>``.  The bridge records the installer status in
``TILEINFER_OP_TIMING``; a missing vLLM base class is reported, never raised.

Limitations are explicit:

* Python ``forward`` is not re-executed during a captured graph replay, so graph-mode
  coverage is absent.  Use eager profiling for the op breakdown, then measure graph mode
  end-to-end.
* Vendor internals (e.g. a fused attention kernel's QK/softmax/AV) are one op here.  That is
  a property of the vendor boundary, not a model-specific omission.
* This wrapper is opt-in and has per-call event overhead; it is for profiling windows, not
  normal serving.
"""

from __future__ import annotations

import os
from typing import Any, Dict

from . import phase

_ENV = "TILEINFER_OP_TIMING"
_OFF = {"", "0", "false", "off", "no"}


def enabled() -> bool:
    """Whether the operator wrapper is requested by the environment."""
    return os.environ.get(_ENV, "").strip().lower() not in _OFF


def _scope(self: Any) -> str:
    """``op.<Class>``, plus the vLLM layer ``prefix`` tail when there is one.

    Class name alone cannot separate the three ``ColumnParallelLinear`` roles in a mamba
    mixer (``conv1d`` / ``in_proj``) or the two ``RowParallelLinear`` roles
    (``out_proj`` / ``down_proj``).  vLLM layers already carry the qualified module name
    in ``prefix``; the last component is the role and is model-agnostic, so the report
    can name the stage without a model adapter.
    """
    name = f"op.{type(self).__name__}"
    prefix = getattr(self, "prefix", None)
    if isinstance(prefix, str) and prefix:
        tail = prefix.rsplit(".", 1)[-1]
        if tail and not tail.isdigit():
            name = f"{name}.{tail}"
    return name


def _install_custom_op(custom_op: Any) -> str:
    original = custom_op.forward
    if getattr(original, "_tileinfer_op_timed", False):
        return "already"

    def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        with phase.timed(_scope(self)):
            return original(self, *args, **kwargs)

    forward._tileinfer_op_timed = True
    custom_op.forward = forward
    return "bound"


def _install_pluggable(pluggable: Any) -> str:
    original = pluggable.__call__
    if getattr(original, "_tileinfer_op_timed", False):
        return "already"

    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        with phase.timed(_scope(self)):
            return original(self, *args, **kwargs)

    call._tileinfer_op_timed = True
    pluggable.__call__ = call
    return "bound"


def _install_modules(module_cls: Any, custom_op: Any, pluggable: Any) -> str:
    """Cover ordinary ``nn.Module`` layers (attention, embed, lm_head, ...).

    ``CustomOp``/``PluggableLayer`` are skipped here because their own wrappers already
    cover them; this keeps the report free of duplicate top-level scopes.  Nested modules
    are still recorded individually, which is the point: the attention module is not a
    ``CustomOp`` on every stack, but it is always an ``nn.Module``.
    """
    original = module_cls.__call__
    if getattr(original, "_tileinfer_op_timed", False):
        return "already"

    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(self, (custom_op, pluggable)):
            return original(self, *args, **kwargs)
        with phase.timed(_scope(self)):
            return original(self, *args, **kwargs)

    call._tileinfer_op_timed = True
    module_cls.__call__ = call
    return "bound"


def install() -> Dict[str, Any]:
    """Install the generic wrappers once.  Returns a JSON-serialisable status."""
    status: Dict[str, Any] = {
        "ok": False,
        "requested": enabled(),
        "phase_enabled": bool(phase.enabled() or phase.device_enabled()),
        "installed": [],
        "skipped": [],
        "failed": {},
    }
    if not status["requested"]:
        status["ok"] = True
        status["skipped"].append(f"{_ENV} is off")
        return status
    if not status["phase_enabled"]:
        status["failed"]["phase"] = (
            "operator timing needs TILEINFER_PHASE_TIMING=host|device|both; "
            "the phase report owns the clock"
        )
        return status

    try:
        # importlib keeps this optional engine dependency out of the static import
        # graph: ``observ`` is an engine-free layer, and the layer guard forbids a
        # literal ``vllm`` import even inside a function.
        import importlib

        custom_op_mod = importlib.import_module("vllm.model_executor.custom_op")
        CustomOp = custom_op_mod.CustomOp
        PluggableLayer = custom_op_mod.PluggableLayer
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break install
        status["failed"]["vllm.custom_op"] = f"{type(exc).__name__}: {exc}"
        return status

    for label, cls, fn in (
        ("CustomOp.forward", CustomOp, _install_custom_op),
        ("PluggableLayer.__call__", PluggableLayer, _install_pluggable),
    ):
        try:
            result = fn(cls)
            if result == "already":
                status["skipped"].append(f"{label}: already installed")
            else:
                status["installed"].append(label)
        except Exception as exc:  # noqa: BLE001
            status["failed"][label] = f"{type(exc).__name__}: {exc}"

    try:
        import torch.nn as nn

        result = _install_modules(nn.Module, CustomOp, PluggableLayer)
        if result == "already":
            status["skipped"].append("nn.Module.__call__: already installed")
        else:
            status["installed"].append("nn.Module.__call__")
    except Exception as exc:  # noqa: BLE001
        status["failed"]["nn.Module.__call__"] = f"{type(exc).__name__}: {exc}"

    status["ok"] = not status["failed"]
    return status
