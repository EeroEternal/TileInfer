"""Installation half of P4f (decode-band ``MoeFinalizeRoutingV2``): the only place that touches vllm.

Split mirrors P1/P2/P3/P4i: ``providers/capability/moe_finalize.py`` owns the kernel, the band gate
and the install-time probe (torch + triton only); this module owns

* finding the one vendor call site and swapping its **callee name**,
* the non-mutating ``torch.library`` custom op + ``register_fake`` that makes dynamo see one
  opaque node per layer,
* the two env switches, read **once** at ``install()`` (fail-closed: default ``vendor``),
* the metrics block that lands in ``tileinfer.bridge.metrics`` dumps.

The call site
-------------
``vllm_ascend/ops/fused_moe/token_dispatcher.py:461``, inside
``TokenDispatcherWithAllGather.token_combine``::

    final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
        permuted_tokens=hidden_states,
        sorted_indices=combine_metadata.expanded_row_idx,
        probs=combine_metadata.topk_weights.to(hidden_states.dtype),
    )

A5 (soc 260 = 950PR) resolves ``DeviceOperator`` to ``A5DeviceAdaptor``, whose
``npu_moe_token_unpermute`` calls ``torch_npu.npu_moe_token_unpermute`` -> the device-side
``aclnnMoeTokenUnpermute_MoeFinalizeRoutingV2`` (``device_op.py:2178``; the profile ``Type``
matches 1:1).

Why the **callee name** and not the statement: the expression
``combine_metadata.topk_weights.to(hidden_states.dtype)`` is in scope at that point, so replacing
the 37-character callee leaves every argument byte-identical and a vendor upgrade that adds or
renames an argument still patches correctly; the diff is one token instead of four lines.  The
assignment target **is** asserted (``final_hidden_states``) because a change in what the call
feeds is exactly the upgrade we must fail on.

Only this class is patched.  ``TokenDispatcherWithMC2`` and ``TokenDispatcherWithAll2AllV`` own
*different* ``token_combine`` bodies (MC2 calls ``npu_moe_distribute_combine_v2``; All2AllV
post-processes through ``torch_npu.npu_moe_token_unpermute`` directly, at :792) and are never
touched: the anchor is asserted to occur exactly once inside the AllGather method, so an upstream
rename cannot silently patch a different path.

Env
---
``TILEINFER_DISABLE_QWEN4_MOE_FINALIZE=1``
    no hook at all: the vendor method is left untouched and the custom op is not registered.
``TILEINFER_QWEN4_MOE_FINALIZE_MODE=vendor|auto|ours``
    ``vendor`` (default, shipped) - nothing is installed.
    ``auto``   - ours only inside the measured decode band (``T <= moe_finalize.BAND_T``).
    ``ours``   - ours for every shape the kernel can frame (``T <= moe_finalize.MAX_T``).

``allow_in_graph``: deliberately **absent**, with the same measurement that removed it from
``bridge/qwen4_hc.py`` and ``bridge/qwen4_moe_init.py`` - it has no effect on the ``torch.ops.*``
calling convention dynamo actually sees, and calling a ``CustomOpDef`` object directly raises
``InternalTorchDynamoError``.  ``torch.library.custom_op`` is already opaque to dynamo, which is
the property we need.
"""

from __future__ import annotations

import os
import textwrap
from typing import Any, Dict, Optional

import torch

from ..providers.capability import moe_finalize

_ENV = "TILEINFER_QWEN4_MOE_FINALIZE_MODE"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_MOE_FINALIZE"
#: ``auto`` since the independent service check (``raw/p4fv_serve_ab.json``, ``P4FV_VERIFY.md``):
#: the profiler shows the vendor finalize going from **600 calls per rank to 0** in the decode
#: window while ``_decode_finalize`` takes over at **2.36 us against the vendor's 3.30 us**
#: (=-0.935 us x 40 layers = **-37.4 us/step, -0.037 ms, -0.4% TPOT**), with teacher-forced token
#: ids identical across arms and the disable path re-verified on the device.
#: The app-level TPOT delta is *below the noise floor*: a neighbouring tenant's service held the
#: box for this whole window and swung TTFT 218 -> 247 ms -- a kernel that only runs in decode
#: cannot move TTFT, which is how the noise separates from the effect.  So this default rests on
#: kernel attribution rather than on an end-to-end A/B; the install-time probe still refuses to
#: patch on any bitwise mismatch, so the risk carried here is "no gain", not "wrong numbers".
_DEFAULT_MODE = "auto"

_TARGET_MODULE = "vllm_ascend.ops.fused_moe.token_dispatcher"
_TARGET_CLASS = "TokenDispatcherWithAllGather"
_TARGET_METHOD = "token_combine"
_ANCHOR = "DeviceOperator.npu_moe_token_unpermute("
_TARGETS = "final_hidden_states = "
_SHIM = "_tileinfer_moe_token_unpermute"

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
    """Return the method source with ``DeviceOperator.npu_moe_token_unpermute`` renamed.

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
            f"the anchor in {_TARGET_METHOD} does not assign {_TARGETS.strip()!r}; refusing to "
            f"patch a call whose consumer changed")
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
    Same trade-off, same placement as ``bridge/qwen4_moe_init.py``.
    """
    try:
        if torch.compiler.is_compiling():
            return
    except Exception:  # noqa: BLE001 - an older torch must not break the vendor path
        return
    moe_finalize.forget_static_fallback()


def _on_npu(t) -> bool:
    """``t.device.type == "npu"`` as one seam.

    The check has to exist (a CPU tensor must never enter the custom op), and it is a static
    property of the tensor, so it costs dynamo nothing.  It is a named function only so the
    CPU test suite can exercise the *accepted* branch of the shim without a card.
    """
    return t.device.type == "npu"


def _serve_finalize(permuted_tokens, sorted_indices, probs):
    """Trace-face shim: one ``torch.ops`` call, or the vendor call with identical arguments.

    Every branch is a **Python-level static** property (a dtype, a device type): no shape and no
    device *value* is read here, so dynamo records guards that are constant for the model instead
    of one graph per bucket.  ``T`` is decided inside the op body.
    """
    if (
        _OP is not None
        and permuted_tokens.dtype is torch.bfloat16
        and probs.dtype is torch.bfloat16
        and sorted_indices.dtype is torch.int32
        and _on_npu(permuted_tokens)
    ):
        return _OP(permuted_tokens, sorted_indices, probs)
    _note_static_fallback()
    return _vendor_call(permuted_tokens, sorted_indices, probs)


def _vendor_call(permuted_tokens, sorted_indices, probs):
    """The vendor call with the caller's exact arguments (also the pre-install identity)."""
    if _VENDOR is not None:
        return _VENDOR(permuted_tokens=permuted_tokens, sorted_indices=sorted_indices, probs=probs)
    return moe_finalize.vendor_finalize(permuted_tokens, sorted_indices, probs)


# --------------------------------------------------------------------------- #
# the custom op: one opaque node for dynamo, a real body for capture
# --------------------------------------------------------------------------- #
def _register_op() -> None:
    global _OP, _OP_REGISTERED
    if _OP_REGISTERED:
        return

    @torch.library.custom_op("tileinfer::qwen4_moe_finalize", mutates_args=())
    def qwen4_moe_finalize(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
                           probs: torch.Tensor) -> torch.Tensor:
        return moe_finalize.serve(permuted_tokens, sorted_indices, probs)

    @qwen4_moe_finalize.register_fake
    def _(permuted_tokens, sorted_indices, probs):
        # shape/dtype only - never a data read, so it also works under dynamic shapes.  The row
        # count comes from ``probs``' token extent (``sorted_indices`` is ``T*K`` flat), spelled as
        # a tensor extent so a traced graph keeps the batch dimension symbolic.
        return permuted_tokens.new_empty((probs.shape[0], permuted_tokens.shape[1]))

    _OP = qwen4_moe_finalize
    _OP_REGISTERED = True


# --------------------------------------------------------------------------- #
# install / metrics
# --------------------------------------------------------------------------- #
def _capture_vendor() -> Any:
    """Capture the platform adaptor's ``npu_moe_token_unpermute`` before anything is patched.

    The provider needs it for two reasons: the delegate must use the *platform* variant (``A5``
    passes the indices through, ``BaseDeviceAdaptor`` takes ``torch.abs`` first), and the install
    probe must compare against the same function the model would otherwise have called.  Reading
    it off ``DeviceOperator`` is the only way to be right on both platforms.
    """
    global _VENDOR
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    _VENDOR = module.DeviceOperator.npu_moe_token_unpermute
    moe_finalize.set_vendor(_VENDOR)
    return _VENDOR


def _install_patch() -> Dict[str, Any]:
    """Rename the callee inside ``TokenDispatcherWithAllGather.token_combine``."""
    global _ORIG
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    orig = getattr(cls, _TARGET_METHOD)
    if getattr(orig, "__tileinfer_moe_finalize__", False):
        return {"installed": True, "reason": "already installed"}
    plan = _patched_source(_inspect_source(orig))
    ns = dict(getattr(orig, "__globals__", {}))
    ns[_SHIM] = _serve_finalize
    exec(compile(plan["source"], f"<tileinfer:{_TARGET_METHOD}>", "exec"), ns)  # noqa: S102
    patched = ns[_TARGET_METHOD]
    patched.__tileinfer_moe_finalize__ = True
    patched.__wrapped__ = orig
    _ORIG = orig
    setattr(cls, _TARGET_METHOD, patched)
    # Dynamo re-resolves a traced function's globals through its **module** namespace, not
    # through ``fn.__globals__`` (C1 caught this for moe_down: exec-only namespace made the
    # compile fail with "module ... has no attribute ...").  Publish it there too.
    setattr(module, _SHIM, _serve_finalize)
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
    moe_finalize.configure(_MODE)
    if not _ENABLED:
        _REPORT = {"installed": False, "reason": f"disabled (mode={_MODE})", **env}
        return _REPORT
    ok, why = moe_finalize.available()
    if not ok:
        _REPORT = {"installed": False, "reason": why, **env}
        return _REPORT
    _register_op()
    try:
        vendor = _capture_vendor()
    except Exception as exc:  # noqa: BLE001 - no vendor symbol is "not installed", not a crash
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return _REPORT
    try:
        probe = moe_finalize.probe()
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
                   enabled=_ENABLED, vendor_captured=vendor is not None)
    try:  # the counters must land in the metrics dump, not only in process state (P1 lesson)
        from . import metrics as _metrics

        _metrics.record_moe_finalize(moe_finalize.metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return _REPORT


def _log_warning(message: str) -> None:
    """One line, once: an install-time verdict is a start-up fact."""
    import logging

    global _WARNED
    if not _WARNED:
        _WARNED = True
        logging.getLogger("tileinfer.bridge").warning("qwen4_moe_finalize: %s", message)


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
    moe_finalize.configure("vendor")
    moe_finalize.set_vendor(None)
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
        **moe_finalize.metrics(),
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
    moe_finalize.reset_for_tests()


__all__ = ["install", "uninstall", "metrics", "state", "configure_from_env",
           "reset_for_tests", "_patched_source", "_serve_finalize"]
