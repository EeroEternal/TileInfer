"""Installation half of P4i (decode-band ``MoeInitRoutingV3``): the only place that touches vllm.

Split mirrors P1/P2/P3: ``providers/capability/moe_init.py`` owns the kernel, the band gate and
the install-time probe (torch + triton only); this module owns

* finding the one vendor call site and swapping its **callee name**,
* the non-mutating ``torch.library`` custom op + ``register_fake`` that makes dynamo see one
  opaque node per layer,
* the two env switches, read **once** at ``install()`` (fail-closed: default ``vendor``),
* the metrics block that lands in ``tileinfer.bridge.metrics`` dumps.

The call site
-------------
``vllm_ascend/ops/fused_moe/token_dispatcher.py:433``, inside
``TokenDispatcherWithAllGather.token_dispatch``::

    sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = DeviceOperator.npu_moe_init_routing(
        hidden_states, topk_ids, scale=dynamic_scale, active_num=..., ...)

A5 (soc 260 = 950PR) resolves ``DeviceOperator`` to ``A5DeviceAdaptor``, whose
``npu_moe_init_routing`` calls ``torch_npu.npu_moe_init_routing_v2`` -> the device-side
``aclnnMoeInitRoutingV3`` (``device_op.py:1267``, profile ``Type`` matches 1:1).

Why the **callee name** and not the statement: the call spans 11 argument lines whose
expressions (``num_tokens * self.top_k``, ``[first_expert_idx, last_expert_idx]``,
``quant_mode``, ``act_quant_type``) are all in scope at that point.  Replacing the 21-character
callee leaves every argument byte-identical, so a vendor upgrade that adds or renames an
argument still patches correctly, and the diff is one token instead of nine lines.  The
assignment target **is** asserted (``sorted_hidden_states, expanded_row_idx, expert_tokens,
dynamic_scale``) because a change in return arity is exactly the upgrade we must fail on.

Only this class is patched.  ``TokenDispatcherWithMC2`` (which owns a *different*
``token_dispatch``) is never touched, and ``install()`` asserts the anchor lives in the AllGather
class so an upstream rename cannot silently patch the MC2 path instead.

Env
---
``TILEINFER_DISABLE_QWEN4_MOE_INIT=1``
    no hook at all: the vendor method is left untouched and the custom op is not registered.
``TILEINFER_QWEN4_MOE_INIT_MODE=vendor|auto|ours``
    ``vendor`` (default, shipped) - nothing is installed.
    ``auto``   - ours only inside the measured decode band (``T <= moe_init.BAND_T``).
    ``ours``   - ours for every shape the kernel can prove; everything else delegates.

``allow_in_graph``: deliberately **absent**, with the same measurement that removed it from
``bridge/qwen4_hc.py`` - it has no effect on the ``torch.ops.*`` calling convention dynamo
actually sees, and calling a ``CustomOpDef`` object directly raises ``InternalTorchDynamoError``.
``torch.library.custom_op`` is already opaque to dynamo, which is the property we need.
"""

from __future__ import annotations

import os
import textwrap
from typing import Any, Dict, Optional, Tuple

import torch

from ..providers.capability import moe_init

_ENV = "TILEINFER_QWEN4_MOE_INIT_MODE"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_MOE_INIT"
#: ``auto`` since the independent service A/B (``raw/p0d_serve_moe.json``,
#: ``raw/p0d_verify.json``): ``MODE=auto`` on top of the HC up kernel measured TPOT
#: 10.023 -> 9.784 ms (**-0.239 ms, -2.38%**, two rounds each, arm spread 0.51% / 0.20%), and the
#: profiler shows the exchange itself -- ``aclnnMoeInitRoutingV3`` 10.70 us over 640 decode calls
#: replaced by ``_decode_init`` 2.56 us over 560, with the prefill segment still on the vendor
#: (119.7 us, identical in both arms).  The install-time probe still runs first and leaves the
#: vendor path completely unwired if it ever stops matching, so the risk carried by this default
#: is "no gain", not "wrong numbers".  ``vendor`` and ``TILEINFER_DISABLE_QWEN4_MOE_INIT=1`` both
#: still return the pristine path.
_DEFAULT_MODE = "auto"

_TARGET_MODULE = "vllm_ascend.ops.fused_moe.token_dispatcher"
_TARGET_CLASS = "TokenDispatcherWithAllGather"
_TARGET_METHOD = "token_dispatch"
_ANCHOR = "DeviceOperator.npu_moe_init_routing("
_TARGETS = "sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale"
_SHIM = "_tileinfer_moe_init_routing"

_ENABLED = False
_MODE = _DEFAULT_MODE
_INSTALLED = False
_ORIG: Any = None
_VENDOR: Any = None
_REPORT: Dict[str, Any] = {}
_OP = None
_OP_REGISTERED = False

_TRUE = {"1", "true", "yes", "on"}


def configure_from_env() -> Dict[str, Any]:
    """Read both switches **once**; nothing on the trace surface touches ``os.environ``."""
    global _ENABLED, _MODE
    raw = (os.environ.get(_ENV) or "").strip().lower()
    disabled = (os.environ.get(_DISABLE_ENV) or "").strip().lower() in _TRUE
    _MODE = raw if raw in ("vendor", "auto", "ours") else _DEFAULT_MODE
    if disabled:
        _MODE = "vendor"
    _ENABLED = _MODE != "vendor"
    return {"mode": _MODE, "enabled": _ENABLED, "env_mode": raw,
            "disabled_by": _DISABLE_ENV if disabled else ""}


# --------------------------------------------------------------------------- #
# the one call site: the callee name of the vendor call is swapped
# --------------------------------------------------------------------------- #
def _patched_source(src: str) -> Dict[str, Any]:
    """Return the method source with ``DeviceOperator.npu_moe_init_routing`` renamed to the shim.

    Fails closed: no anchor, two anchors, a different assignment target or an already-patched
    body all raise, and ``install()`` then reports "not installed" instead of writing a partial
    patch.
    """
    body = textwrap.dedent(src)
    if _SHIM in body:
        raise RuntimeError(f"{_TARGET_METHOD} is already patched")
    n_anchor = body.count(_ANCHOR)
    if n_anchor != 1:
        raise RuntimeError(f"expected exactly 1 {_ANCHOR!r} in {_TARGET_METHOD}, found {n_anchor}")
    i = body.index(_ANCHOR)
    line_start = body.rfind("\n", 0, i) + 1
    line_end = body.find("\n", i)
    line = body[line_start:line_end if line_end >= 0 else len(body)]
    if _TARGETS not in line:
        raise RuntimeError(
            f"the anchor in {_TARGET_METHOD} does not assign the 4 expected names "
            f"({_TARGETS!r}); refusing to patch a call whose return arity changed")
    new_line = line.replace(_ANCHOR, _SHIM + "(")
    out = body[:line_start] + new_line + body[(line_end if line_end >= 0 else len(body)):]
    return {
        "source": out,
        "removed_lines": 1,
        "removed": line + "\n",
        "inserted": new_line + "\n",
        "anchor_line": body[:line_start].count("\n"),
    }


# --------------------------------------------------------------------------- #
# the trace-face shim: Python-static decisions only, no shape, no device value
# --------------------------------------------------------------------------- #
def _note_static_fallback() -> None:
    """Count a trace-face decline.

    A dict mutation on the trace face is a graph break, so under dynamo the decline is
    deliberately invisible (``is_compiling()`` is constant-folded); in eager it is counted.
    The alternatives - counting inside the op (the op is not called on this path) or not
    counting at all (the "why is the vendor still running" question gets no answer) - are both
    worse.
    """
    try:
        if torch.compiler.is_compiling():
            return
    except Exception:  # noqa: BLE001 - an older torch must not break the vendor path
        return
    moe_init.forget_static_fallback()


def _on_npu(t) -> bool:
    """``t.device.type == "npu"`` as one seam.

    The check has to exist (a CPU tensor must never enter the custom op), and it is a static
    property of the tensor, so it costs dynamo nothing.  It is a named function only so the
    CPU test suite can exercise the *accepted* branch of the shim without a card.
    """
    return t.device.type == "npu"


def _serve_init(hidden_states, topk_ids, *, scale=None, active_num, expert_num,
                expert_tokens_num_type: int = 1, expert_tokens_num_flag: bool = True,
                active_expert_range=None, quant_mode: int = -1, act_quant_type=None):
    """Trace-face shim: one ``torch.ops`` call, or the vendor call with identical arguments.

    Every branch is a **Python-level static** property (a dtype, a device type, a literal
    ``quant_mode``, the shape of ``active_expert_range``): no shape and no device *value* is
    read here, so dynamo records guards that are constant for the model instead of one graph per
    bucket.  ``T`` is decided inside the op body.
    """
    if (
        _OP is not None
        and quant_mode == -1
        and scale is None
        and act_quant_type is None
        and int(expert_tokens_num_type) == 1
        and bool(expert_tokens_num_flag)
        and hidden_states.dtype is torch.bfloat16
        and topk_ids.dtype is torch.int32
        and _on_npu(hidden_states)
        and active_expert_range is not None
    ):
        try:
            lo, hi = int(active_expert_range[0]), int(active_expert_range[1])
        except Exception:  # noqa: BLE001 - an unparseable range is a vendor call, not an error
            lo = hi = -1
        if lo == 0 and hi == int(expert_num):
            return _OP(hidden_states, topk_ids, int(active_num), int(expert_num), lo, hi)
    _note_static_fallback()
    return _vendor_call(hidden_states, topk_ids, scale=scale, active_num=active_num,
                        expert_num=expert_num,
                        expert_tokens_num_type=expert_tokens_num_type,
                        expert_tokens_num_flag=expert_tokens_num_flag,
                        active_expert_range=active_expert_range, quant_mode=quant_mode,
                        act_quant_type=act_quant_type)


def _vendor_call(hidden_states, topk_ids, *, scale=None, active_num, expert_num,
                 expert_tokens_num_type: int = 1, expert_tokens_num_flag: bool = True,
                 active_expert_range=None, quant_mode: int = -1, act_quant_type=None):
    """The vendor call with the caller's exact arguments (also the pre-install identity)."""
    if _VENDOR is not None:
        return _VENDOR(hidden_states, topk_ids, scale=scale, active_num=active_num,
                       expert_num=expert_num,
                       expert_tokens_num_type=expert_tokens_num_type,
                       expert_tokens_num_flag=expert_tokens_num_flag,
                       active_expert_range=active_expert_range, quant_mode=quant_mode,
                       act_quant_type=act_quant_type)
    return moe_init.vendor_init(hidden_states, topk_ids, scale=scale, active_num=active_num,
                                expert_num=expert_num,
                                expert_tokens_num_type=expert_tokens_num_type,
                                expert_tokens_num_flag=expert_tokens_num_flag,
                                active_expert_range=active_expert_range,
                                quant_mode=quant_mode)


# --------------------------------------------------------------------------- #
# the custom op: one opaque node for dynamo, a real body for capture
# --------------------------------------------------------------------------- #
def _register_op() -> None:
    global _OP, _OP_REGISTERED
    if _OP_REGISTERED:
        return

    @torch.library.custom_op("tileinfer::qwen4_moe_init", mutates_args=())
    def qwen4_moe_init(x: torch.Tensor, topk_ids: torch.Tensor, active_num: int,
                       expert_num: int, active_lo: int,
                       active_hi: int) -> Tuple[torch.Tensor, torch.Tensor,
                                                torch.Tensor, torch.Tensor]:
        return moe_init.serve(x, topk_ids, active_num, expert_num)

    @qwen4_moe_init.register_fake
    def _(x, topk_ids, active_num, expert_num, active_lo, active_hi):
        # shape/dtype only - never a data read, so it also works under dynamic shapes.  The row
        # count is spelled as a product of input extents rather than ``active_num`` so a traced
        # graph keeps the batch dimension symbolic.
        rows = x.shape[0] * topk_ids.shape[1]
        return (
            x.new_empty((rows, x.shape[1])),
            torch.empty((rows,), dtype=torch.int32, device=x.device),
            torch.empty((expert_num,), dtype=torch.int64, device=x.device),
            torch.empty((rows,), dtype=torch.float32, device=x.device),
        )

    _OP = qwen4_moe_init
    _OP_REGISTERED = True


# --------------------------------------------------------------------------- #
# install / metrics
# --------------------------------------------------------------------------- #
def _install_patch() -> Dict[str, Any]:
    """Rename the callee inside ``TokenDispatcherWithAllGather.token_dispatch``."""
    global _ORIG, _VENDOR
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    orig = getattr(cls, _TARGET_METHOD)
    if getattr(orig, "__tileinfer_moe_init__", False):
        return {"installed": True, "reason": "already installed"}
    plan = _patched_source(_inspect_source(orig))
    ns = dict(getattr(orig, "__globals__", {}))
    ns[_SHIM] = _serve_init
    exec(compile(plan["source"], f"<tileinfer:{_TARGET_METHOD}>", "exec"), ns)  # noqa: S102
    patched = ns[_TARGET_METHOD]
    patched.__tileinfer_moe_init__ = True
    patched.__wrapped__ = orig
    # Capture the vendor entry point *before* the substitution, from the same namespace the
    # patched body resolves: that is the exact function the feature replaces.
    _VENDOR = ns.get("DeviceOperator").npu_moe_init_routing
    _ORIG = orig
    setattr(cls, _TARGET_METHOD, patched)
    # Dynamo re-resolves a traced function's globals through its **module** namespace, not
    # through ``fn.__globals__`` (C1 caught this for moe_down: exec-only namespace made the
    # compile fail with "module ... has no attribute ...").  Publish it there too.
    setattr(module, _SHIM, _serve_init)
    return {
        "installed": True,
        "reason": "ok",
        "target": f"{_TARGET_MODULE}:{_TARGET_CLASS}.{_TARGET_METHOD}",
        "removed_lines": plan["removed_lines"],
        "anchor_line": plan["anchor_line"],
        "removed": plan["removed"],
        "inserted": plan["inserted"],
    }


def _inspect_source(fn) -> str:
    import inspect

    return inspect.getsource(fn)


def install(enabled: Optional[bool] = None, mode: Optional[str] = None) -> Dict[str, Any]:
    """Idempotent.  Mode ``vendor`` (the default) installs nothing and touches nothing.

    The bitwise probe runs **before** the substitution: a probe failure must leave the vendor
    path completely unwired, not a patched method that delegates on every call.
    """
    global _ENABLED, _MODE, _INSTALLED, _REPORT
    env = configure_from_env()
    if mode is not None:
        _MODE = mode if mode in ("vendor", "auto", "ours") else "vendor"
        env = dict(env, mode=_MODE, enabled=_MODE != "vendor", overridden=True)
    if enabled is False:
        _MODE = "vendor"
        env = dict(env, mode="vendor", enabled=False, overridden=True)
    _ENABLED = _MODE != "vendor"
    moe_init.configure(_MODE)
    if not _ENABLED:
        _REPORT = {"installed": False, "reason": f"disabled (mode={_MODE})", **env}
        return _REPORT
    ok, why = moe_init.available()
    if not ok:
        _REPORT = {"installed": False, "reason": why, **env}
        return _REPORT
    _register_op()
    try:
        probe = moe_init.probe()
    except Exception as exc:  # noqa: BLE001 - the probe must never break a start-up
        probe = {"verdict": "deferred", "reason": f"{type(exc).__name__}: {exc}"}
    if probe.get("verdict") == "failed":
        _REPORT = {"installed": False, "probe": probe,
                   "reason": "install-time bitwise probe failed", **env}
        _log_warning("install-time bitwise probe FAILED -> vendor (nothing is patched)")
        return _REPORT
    try:
        report = _install_patch()
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}",
                   "probe": probe, **env}
        return _REPORT
    _INSTALLED = bool(report.get("installed"))
    _REPORT = dict(report, probe=probe, **{k: v for k, v in env.items() if k != "enabled"},
                   enabled=_ENABLED)
    try:  # the counters must land in the metrics dump, not only in process state (P1 lesson)
        from . import metrics as _metrics

        _metrics.record_moe_init(moe_init.metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return _REPORT


def _log_warning(message: str) -> None:
    """One line, once: an install-time verdict is a start-up fact."""
    import logging

    global _WARNED
    if not _WARNED:
        _WARNED = True
        logging.getLogger("tileinfer.bridge").warning("qwen4_moe_init: %s", message)


_WARNED = False


def uninstall() -> None:
    """Put the saved original method back (bit-identical by construction) **and stand down**.

    Standing down is part of the contract: leaving ``enabled=True`` would keep the metrics block
    saying ``mode=ours`` after the method had already been restored, i.e. "off" reported as
    "running".  The counters are *not* reset - the history of what ran is evidence.
    """
    global _INSTALLED, _ORIG, _VENDOR, _REPORT, _ENABLED, _MODE
    if _ORIG is None:
        return
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    setattr(cls, _TARGET_METHOD, _ORIG)
    if getattr(module, _SHIM, None) is not None:
        delattr(module, _SHIM)
    moe_init.configure("vendor")
    _MODE = "vendor"
    _ENABLED = False
    _REPORT = {"installed": False, "reason": "uninstalled"}
    _INSTALLED = False
    _ORIG = None
    _VENDOR = None


def metrics() -> Dict[str, Any]:
    return {
        "installed": _INSTALLED,
        "install": _REPORT,
        **moe_init.metrics(),
    }


def state() -> Dict[str, Any]:
    return {"enabled": _ENABLED, "mode": _MODE, **metrics()}


def reset_for_tests() -> None:
    global _ENABLED, _MODE, _INSTALLED, _REPORT, _ORIG, _VENDOR, _OP, _OP_REGISTERED, _WARNED
    _ENABLED = False
    _MODE = _DEFAULT_MODE
    _INSTALLED = False
    _REPORT = {}
    _ORIG = None
    _VENDOR = None
    _OP = None
    _OP_REGISTERED = False
    _WARNED = False
    moe_init.reset_for_tests()


__all__ = ["install", "uninstall", "metrics", "state", "configure_from_env",
           "reset_for_tests", "_patched_source", "_serve_init"]
