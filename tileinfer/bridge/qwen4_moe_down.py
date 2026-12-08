"""Installation half of P3 (decode-band MoE ``down`` GMM): the only place that touches vllm.

Split mirrors P1/P2: ``providers/capability/moe_down.py`` owns the kernel, the band gate and the
probe (torch + triton only); this module owns

* reading the vendor method source and replacing **one statement** in it (P2's paradigm),
* the non-mutating ``torch.library`` custom op + ``register_fake`` that makes dynamo see one
  opaque node per layer,
* the env switch read **once** at ``install()`` (fail-closed: default off),
* the metrics block that lands in ``tileinfer.bridge.metrics`` dumps.

Scope (plan section 1): exactly one call, ``AscendUnquantizedFusedMoEMethod.apply_gmm2``'s
``torch_npu.npu_grouped_matmul`` (``routed_experts.py:294``).  ``apply_gmm1`` (gate_up) and the
``group_list`` producer (``npu_moe_init_routing``) are untouched; both keep their own vendor
operators and their own byte streams.

Why a source substitution and not a hand-written copy: the method's tail carries MoE-LoRA
plumbing that must stay byte-identical.  ``install()`` asserts the anchor occurs exactly once,
replaces the single statement and records the before/after diff in the install report, so a
vendor upgrade that moves the anchor fails loudly instead of silently patching the wrong call.
"""

from __future__ import annotations

import os
import textwrap
from typing import Any, Dict, Optional

import torch

from ..providers.capability import moe_down

_ENV = "TILEINFER_QWEN4_MOE_DOWN"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_MOE_DOWN"

_TARGET_MODULE = "vllm_ascend.ops.fused_moe.routed_experts"
_TARGET_CLASS = "AscendUnquantizedFusedMoEMethod"
_TARGET_METHOD = "apply_gmm2"
_ANCHOR = "torch_npu.npu_grouped_matmul("
_CALL = "_tileinfer_moe_down_gmm2(hidden_states, w2, w2_bias, mlp_compute_input)"

_ENABLED = False
_INSTALLED = False
_ORIG: Any = None
_REPORT: Dict[str, Any] = {}
_OP = None
_OP_REGISTERED = False

_TRUE = {"1", "true", "yes", "on"}


def configure_from_env() -> Dict[str, Any]:
    """Read the switch **once**; nothing on the trace surface touches ``os.environ``."""
    global _ENABLED
    raw = os.environ.get(_ENV)
    _ENABLED = (raw or "").strip().lower() in _TRUE
    disabled = (os.environ.get(_DISABLE_ENV) or "").strip().lower() in _TRUE
    if disabled:
        _ENABLED = False
    return {"enabled": _ENABLED, "disabled_by": _DISABLE_ENV if disabled else ""}


# --------------------------------------------------------------------------- #
# the one call site: statement-level substitution inside the vendor method
# --------------------------------------------------------------------------- #
def _patched_source(src: str) -> Dict[str, Any]:
    """Return the method source with its single ``npu_grouped_matmul`` statement replaced.

    Fails closed: anything unexpected (anchor missing, anchor repeated, ``)[0]`` not immediately
    after) raises, and ``install()`` reports "not installed" instead of writing a partial patch.
    """
    body = textwrap.dedent(src)
    n_anchor = body.count(_ANCHOR)
    if n_anchor != 1:
        raise RuntimeError(f"expected exactly 1 {_ANCHOR!r} in {_TARGET_METHOD}, found {n_anchor}")
    lines = body.splitlines(keepends=True)
    start = next(i for i, ln in enumerate(lines) if _ANCHOR in ln)
    # the call ends on the line that closes the argument list and subscripts the result: ``)[0]``
    end = None
    for j in range(start + 1, min(start + 20, len(lines))):
        if lines[j].strip() == ")[0]":
            end = j
            break
    if end is None:
        raise RuntimeError("could not find the terminating ')[0]' of the replaced statement")
    indent = lines[start][: len(lines[start]) - len(lines[start].lstrip())]
    new_body = (
        "".join(lines[:start])
        + f"{indent}hidden_states = {_CALL}\n"
        + "".join(lines[end + 1:])
    )
    removed = "".join(lines[start:end + 1])
    return {
        "source": new_body,
        "removed_lines": removed.count("\n"),
        "removed": removed,
        "inserted": f"{indent}hidden_states = {_CALL}\n",
        "anchor_line": start,
    }


def _serve_gmm2(x: torch.Tensor, w2: Any, w2_bias: Optional[torch.Tensor],
                mlp_compute_input) -> torch.Tensor:
    """Trace-face shim: one ``torch.ops`` call, or the vendor call with identical arguments.

    Every branch here is a **Python-level static** property (is the weight a list, is there a
    bias, which group_list type): none of them is a shape or a device value, so dynamo records
    guards that are constant for the model instead of one graph per bucket.
    """
    if (
        w2_bias is None
        and isinstance(w2, torch.Tensor)
        and int(mlp_compute_input.group_list_type) == 1
    ):
        return _OP(x, w2, mlp_compute_input.group_list)
    return moe_down.vendor_grouped_matmul(
        x, w2, mlp_compute_input.group_list, w2_bias,
        int(mlp_compute_input.group_list_type))


def _install_patch() -> Dict[str, Any]:
    """Replace ``AscendUnquantizedFusedMoEMethod.apply_gmm2`` with the substituted source."""
    global _ORIG
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    orig = getattr(cls, _TARGET_METHOD)
    if getattr(orig, "__tileinfer_moe_down__", False):
        return {"installed": True, "reason": "already installed"}
    plan = _patched_source(_inspect_source(orig))
    ns = dict(getattr(orig, "__globals__", {}))
    ns["_tileinfer_moe_down_gmm2"] = _serve_gmm2
    exec(compile(plan["source"], f"<tileinfer:{_TARGET_METHOD}>", "exec"), ns)  # noqa: S102
    patched = ns[_TARGET_METHOD]
    patched.__tileinfer_moe_down__ = True
    patched.__wrapped__ = orig
    _ORIG = orig
    setattr(cls, _TARGET_METHOD, patched)
    # Dynamo re-resolves a traced function's globals through its **module** namespace, not
    # through ``fn.__globals__`` (C1 caught this: the exec-only namespace made the compile fail
    # with "module ... has no attribute '_tileinfer_moe_down_gmm2'").  Publish it there too.
    setattr(module, "_tileinfer_moe_down_gmm2", _serve_gmm2)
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


# --------------------------------------------------------------------------- #
# the custom op: one opaque node for dynamo, a real body for capture
# --------------------------------------------------------------------------- #
def _register_op() -> None:
    global _OP, _OP_REGISTERED
    if _OP_REGISTERED:
        return

    @torch.library.custom_op("tileinfer::qwen4_moe_down", mutates_args=())
    def qwen4_moe_down(x: torch.Tensor, w: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        return moe_down.serve(x, w, counts)

    @qwen4_moe_down.register_fake
    def _(x, w, counts):
        # shape/dtype only - never a data read, so it works under dynamic shapes as well
        return torch.empty((x.shape[0], w.shape[2]), dtype=torch.bfloat16, device=x.device)

    _OP = qwen4_moe_down
    _OP_REGISTERED = True


# --------------------------------------------------------------------------- #
# install / metrics
# --------------------------------------------------------------------------- #
def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Idempotent.  Unset env => nothing is installed and the vendor method is untouched."""
    global _ENABLED, _INSTALLED, _REPORT
    env = configure_from_env()
    if enabled is not None:
        _ENABLED = bool(enabled)
    if not _ENABLED:
        _REPORT = {"installed": False, "reason": f"disabled by {_ENV}", **env}
        return _REPORT
    ok, why = moe_down.available()
    if not ok:
        _REPORT = {"installed": False, "reason": why, **env}
        return _REPORT
    moe_down.configure(True)
    _register_op()
    try:
        report = _install_patch()
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return _REPORT
    _INSTALLED = bool(report.get("installed"))
    _REPORT = dict(report, **{k: v for k, v in env.items() if k != "enabled"}, enabled=_ENABLED)
    try:  # the counters must land in the metrics dump, not only in process state (P1 lesson)
        from . import metrics as _metrics

        _metrics.record_moe_down(moe_down.metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return _REPORT


def uninstall() -> None:
    """Put the saved original method back (bit-identical by construction) **and stand down**.

    Standing down is part of the contract, not cosmetics: leaving ``enabled=True`` made the
    metrics block keep saying ``mode=ours`` after the method had already been restored, i.e.
    "off" reported as "running" (the exact thing a rollback must never do).  The counters are
    *not* reset - the history of what ran is evidence.
    """
    global _INSTALLED, _ORIG, _REPORT
    if _ORIG is None:
        return
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    setattr(cls, _TARGET_METHOD, _ORIG)
    if getattr(module, "_tileinfer_moe_down_gmm2", None) is not None:
        delattr(module, "_tileinfer_moe_down_gmm2")
    moe_down.configure(False)
    _REPORT = {"installed": False, "reason": "uninstalled"}
    _INSTALLED = False
    _ORIG = None


def metrics() -> Dict[str, Any]:
    return {
        "installed": _INSTALLED,
        "install": _REPORT,
        **moe_down.metrics(),
    }


def state() -> Dict[str, Any]:
    return {"enabled": _ENABLED, **metrics()}


def reset_for_tests() -> None:
    global _ENABLED, _INSTALLED, _REPORT, _ORIG, _OP, _OP_REGISTERED
    _ENABLED = False
    _INSTALLED = False
    _REPORT = {}
    _ORIG = None
    _OP = None
    _OP_REGISTERED = False
    moe_down.reset_for_tests()


__all__ = ["install", "uninstall", "metrics", "state", "configure_from_env",
           "reset_for_tests", "_patched_source"]
