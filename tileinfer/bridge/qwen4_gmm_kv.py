"""Installation half of the ``[G,2]`` sparse group list: the only place that touches vllm.

Two production statements call ``aclnnGroupedMatmulV5`` per layer --
``AscendUnquantizedFusedMoEMethod.apply_gmm1`` (gate_up, ``routed_experts.py:231``) and
``apply_gmm2`` (down, ``:294``).  Each gets **one token substituted**: the callee
``torch_npu.npu_grouped_matmul(`` becomes ``_tileinfer_gmm_kv(mlp_compute_input, ``; every keyword
argument, the ``)[0]`` subscript and the surrounding LoRA plumbing stay byte-identical.  The helper
prepends the layer's ``MoEMlpComputeInput`` so both projections of a layer can share one
``[G,2]`` construction (``providers/capability/moe_kv_grouplist.py``).

Switch: ``TILEINFER_QWEN4_GMM_KV_GROUPLIST`` (default **off**, read once; the ``...DISABLE...``
variable wins).  Off means **nothing is imported into the vendor module, nothing is registered and
the class keeps its original method objects**, so the pinned plan identity (``9126628fda14f7e5``)
cannot move: no code path of ``contracts.plan`` is touched at all.

Why a custom op and not a plain Python wrapper: the wrapper runs on the *trace* face too, where
building a tensor would either bake a constant into the graph or mutate a buffer at trace time.
``torch.library.custom_op`` keeps dynamo at one opaque node per call and runs the real body only
at eager/capture time -- the same paradigm as ``bridge/qwen4_moe_down.py``.
"""

from __future__ import annotations

import os
import textwrap
from typing import Any, Dict, Optional

import torch

from ..providers.capability import moe_kv_grouplist as kv_gl

_ENV = kv_gl.ENV
_DISABLE_ENV = kv_gl.ENV_DISABLE

_TARGET_MODULE = "vllm_ascend.ops.fused_moe.routed_experts"
_TARGET_CLASS = "AscendUnquantizedFusedMoEMethod"
_METHODS = ("apply_gmm1", "apply_gmm2")
_ANCHOR = "torch_npu.npu_grouped_matmul("
_REPLACEMENT = "_tileinfer_gmm_kv("

_TRUE = {"1", "true", "yes", "on"}

_ENABLED = False
_INSTALLED = False
_REPORT: Dict[str, Any] = {}
_ORIG: Dict[str, Any] = {}
_OP = None
_OP_REGISTERED = False

COUNTERS: Dict[str, Any] = {"calls": 0, "kv_calls": 0, "passthrough": {}, "shapes": {}}
_KV_TENSOR: Any = None  # the tensor handed to the vendor on the last KV call (identity evidence)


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
# the substitution
# --------------------------------------------------------------------------- #
def _patched_source(src: str) -> Dict[str, Any]:
    """Replace exactly one callee token in a method body.  Fails closed on anything unusual."""
    body = textwrap.dedent(src)
    n = body.count(_ANCHOR)
    if n != 1:
        raise RuntimeError(f"expected exactly 1 {_ANCHOR!r}, found {n}")
    patched = body.replace(_ANCHOR, _REPLACEMENT)
    return {
        "source": patched,
        "anchor_line": body[: body.index(_ANCHOR)].count("\n"),
        "inserted": _REPLACEMENT.strip(),
        "removed": _ANCHOR.strip(),
    }


def _inspect_source(fn) -> str:
    import inspect

    return inspect.getsource(fn)


# --------------------------------------------------------------------------- #
# trace face
# --------------------------------------------------------------------------- #
_VENDOR: Any = None


def _vendor(*args: Any, **kwargs: Any):
    global _VENDOR
    if _VENDOR is None:
        import torch_npu

        _VENDOR = torch_npu.npu_grouped_matmul
    return _VENDOR(*args, **kwargs)


def _serve(*args: Any, **kwargs: Any):
    """Trace-face entry: either the opaque KV op, or the vendor call with identical arguments."""
    gl = kwargs.get("group_list")
    x = kwargs.get("x")
    weight = kwargs.get("weight")
    bias = kwargs.get("bias")
    eligible = (
        gl is not None
        and isinstance(gl, torch.Tensor)
        and int(kwargs.get("group_list_type", 0)) == 1
        and int(kwargs.get("group_type", 0)) == 0
        and int(kwargs.get("split_item", 0)) == 2
        and isinstance(x, (list, tuple)) and len(x) == 1
        and isinstance(weight, (list, tuple)) and len(weight) == 1
        and (bias is None or (isinstance(bias, (list, tuple)) and len(bias) == 1))
    )
    if not eligible:
        _passthrough("shape")
        return _vendor(*args, **kwargs)
    try:
        rows = int(weight[0].shape[0])
        ok_counts = int(gl.numel()) == rows and int(gl.dim()) == 1
    except Exception:  # noqa: BLE001 - symbolic/odd metadata: never guess
        _passthrough("meta")
        return _vendor(*args, **kwargs)
    if not ok_counts:
        _passthrough("counts_len")
        return _vendor(*args, **kwargs)
    b = bias[0] if bias is not None else None
    return [_OP(x[0], weight[0], b, gl, int(kwargs.get("split_item", 2)),
                int(kwargs.get("group_type", 0)))]


def _passthrough(why: str) -> None:
    d = COUNTERS["passthrough"]
    d[why] = int(d.get(why, 0)) + 1


def _register_op() -> None:
    global _OP, _OP_REGISTERED
    if _OP_REGISTERED:
        return
    try:
        _OP = torch.ops.tileinfer.qwen4_gmm_kv
        _OP_REGISTERED = True
        return
    except Exception:  # noqa: BLE001 - not registered yet
        pass

    @torch.library.custom_op("tileinfer::qwen4_gmm_kv", mutates_args=())
    def qwen4_gmm_kv(x: torch.Tensor, w: torch.Tensor, bias: Optional[torch.Tensor],
                     counts: torch.Tensor, split_item: int, group_type: int) -> torch.Tensor:
        global _KV_TENSOR
        COUNTERS["calls"] = int(COUNTERS["calls"]) + 1
        kv = kv_gl.cached(counts, int(w.shape[0]))
        if kv is None:  # builder refused (capture-time alloc / device error): stay on counts
            _passthrough("builder")
            return _vendor(x=[x], weight=[w], bias=[bias] if bias is not None else None,
                           split_item=split_item, group_list_type=1, group_type=group_type,
                           group_list=counts)[0]
        COUNTERS["kv_calls"] = int(COUNTERS["kv_calls"]) + 1
        shape = (int(kv.shape[0]), int(kv.shape[1]))
        COUNTERS["shapes"][str(shape)] = int(COUNTERS["shapes"].get(str(shape), 0)) + 1
        _KV_TENSOR = kv
        return _vendor(x=[x], weight=[w], bias=[bias] if bias is not None else None,
                       split_item=split_item, group_list_type=2, group_type=group_type,
                       group_list=kv)[0]

    @qwen4_gmm_kv.register_fake
    def _(x, w, bias, counts, split_item, group_type):
        # shape/dtype only -- never a data read, so it also works under dynamic shapes
        return torch.empty((x.shape[0], w.shape[2]), dtype=x.dtype, device=x.device)

    _OP = qwen4_gmm_kv
    _OP_REGISTERED = True


# --------------------------------------------------------------------------- #
# install / metrics
# --------------------------------------------------------------------------- #
def _install_patch() -> Dict[str, Any]:
    """Substitute the callee token in every target method; report per method."""
    import importlib

    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    detail = {}
    patched = []
    for name in _METHODS:
        orig = getattr(cls, name)
        if getattr(orig, "__tileinfer_gmm_kv__", False):
            detail[name] = {"patched": True, "reason": "already installed"}
            patched.append(name)
            continue
        src = _inspect_source(orig)
        if _ANCHOR not in src:
            detail[name] = {"patched": False, "reason": "anchor missing (another bridge?)"}
            continue
        plan = _patched_source(src)
        ns = dict(getattr(orig, "__globals__", {}))
        ns["_tileinfer_gmm_kv"] = _serve
        exec(compile(plan["source"], f"<tileinfer:gmm_kv:{name}>", "exec"), ns)  # noqa: S102
        fn = ns[name]
        fn.__tileinfer_gmm_kv__ = True
        fn.__wrapped__ = orig
        _ORIG[name] = orig
        setattr(cls, name, fn)
        patched.append(name)
        detail[name] = {"patched": True, "reason": "ok", **{k: plan[k] for k in
                                                           ("anchor_line", "removed", "inserted")}}
    # Dynamo resolves a traced function's globals through its **module** namespace (C1 lesson).
    setattr(module, "_tileinfer_gmm_kv", _serve)
    return {"patched": patched, "methods": detail,
            "target": f"{_TARGET_MODULE}:{_TARGET_CLASS}"}


def install(enabled: Optional[bool] = None) -> Dict[str, Any]:
    """Idempotent.  Unset env => nothing is installed and the vendor methods are untouched."""
    global _ENABLED, _INSTALLED, _REPORT
    env = configure_from_env()
    if enabled is not None:
        _ENABLED = bool(enabled)
    if not _ENABLED:
        _REPORT = {"installed": False, "reason": f"disabled by {_ENV}", **env}
        return _REPORT
    kv_gl.configure(True)
    _register_op()
    try:
        report = _install_patch()
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        _REPORT = {"installed": False, "reason": f"{type(exc).__name__}: {exc}", **env}
        return _REPORT
    if not report.get("patched"):
        _REPORT = {"installed": False, "reason": "no method patched", **report, **env}
        return _REPORT
    _INSTALLED = True
    _REPORT = dict(report, installed=True, enabled=True,
                   **{k: v for k, v in env.items() if k != "enabled"})
    try:  # counters belong in the metrics dump, not only in process state (P1 lesson)
        from . import metrics as _metrics

        _metrics.record_gmm_kv(metrics)  # the callable: the dump evaluates it per snapshot
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    return _REPORT


def uninstall() -> None:
    """Restore the original method objects: nothing of this arm remains in the vendor module."""
    global _INSTALLED, _REPORT, _KV_TENSOR
    import importlib

    if not _ORIG:
        _INSTALLED = False
        _REPORT = {"installed": False, "reason": "nothing installed"}
        return
    module = importlib.import_module(_TARGET_MODULE)
    cls = getattr(module, _TARGET_CLASS)
    for name, fn in _ORIG.items():
        setattr(cls, name, fn)
    _ORIG.clear()
    if getattr(module, "_tileinfer_gmm_kv", None) is not None:
        try:
            delattr(module, "_tileinfer_gmm_kv")
        except Exception:  # noqa: BLE001
            pass
    kv_gl.configure(False)
    _KV_TENSOR = None
    _INSTALLED = False
    _REPORT = {"installed": False, "reason": "uninstalled"}


def gate(expect_calls: Optional[int] = None) -> Dict[str, Any]:
    """The counting gate: did the arm really cover the projections it claims?

    Two invariants, both **capture-invariant** (they hold whether the step ran eagerly or was
    replayed from an ACL graph, where the Python counters only move at capture time):

    * ``kv_calls == 2 * builds`` -- every construction serves exactly two GMMs, i.e. both
      projections of the layer went through the arm.  One build and one call would mean gmm2
      fell back (or was re-shaped by another bridge); three calls would mean a layer is billed
      twice.
    * every observed group list is ``[E, 2]`` -- a fallback to ``[E]`` (``group_list_type=1``)
      would not be counted here at all, it shows up as a missing call, so a shape of ``[E]``
      can only come from a bug in the builder.

    ``expect_calls`` additionally pins the absolute count when a window is known to be eager.
    A run that fails this is **invalid**, not fast: the failure mode it exists to catch is "the
    arm was not on and the number still looked good".
    """
    builds = int(kv_gl.metrics()["builds"])
    kv_calls = int(COUNTERS["kv_calls"])
    reuses = int(kv_gl.metrics()["reuses"])
    shapes = dict(COUNTERS["shapes"])
    problems = []
    if kv_calls <= 0 or builds <= 0:
        problems.append("no kv call")
    if kv_calls != 2 * builds:
        problems.append(f"kv_calls={kv_calls} != 2*builds={2 * builds} (one projection fell back?)")
    if reuses != builds:
        problems.append(f"reuses={reuses} != builds={builds} (sharing broken)")
    if set(shapes) != {f"({kv_gl.E_DEFAULT}, 2)"}:
        problems.append(f"shapes={shapes}")
    if any(int(v) for v in COUNTERS["passthrough"].values()):
        problems.append(f"passthrough={dict(COUNTERS['passthrough'])}")
    if expect_calls is not None and kv_calls != int(expect_calls):
        problems.append(f"kv_calls={kv_calls} != expected {expect_calls}")
    return {"ok": not problems, "problems": problems, "shapes": shapes,
            "kv_calls": kv_calls, "calls": int(COUNTERS["calls"]),
            "builds": builds, "reuses": reuses}


def metrics() -> Dict[str, Any]:
    return {
        "installed": _INSTALLED,
        "install": _REPORT,
        **{k: v for k, v in COUNTERS.items()},
        "builder": kv_gl.metrics(),
    }


def state() -> Dict[str, Any]:
    return {"enabled": _ENABLED, **metrics()}


def reset_for_tests() -> None:
    global _ENABLED, _INSTALLED, _REPORT, _OP, _OP_REGISTERED, _KV_TENSOR
    _ENABLED = False
    _INSTALLED = False
    _REPORT = {}
    _OP = None
    _OP_REGISTERED = False
    _KV_TENSOR = None
    COUNTERS.update({"calls": 0, "kv_calls": 0, "passthrough": {}, "shapes": {}})
    kv_gl.reset_for_tests()


__all__ = ["install", "uninstall", "gate", "metrics", "state", "configure_from_env",
           "reset_for_tests", "_patched_source", "_serve", "COUNTERS"]
