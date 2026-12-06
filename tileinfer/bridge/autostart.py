"""Automatic planning and early registration for a standard vLLM startup.

Why this module exists
----------------------
The bridge entry point (``vllm.general_plugins``) is called by vLLM with **no arguments**, at
several points: CLI parser construction, ``EngineArgs.__post_init__``, the ModelRegistry
inspection subprocess, ``EngineCore`` and every worker.  None of them names the model, so the
old flow guessed a declaration (``TILEINFER_MANIFEST``, default ``qwen3_6``) at plugin load
time - before ``vllm serve --model ...`` was even parsed.  That guess is the root of the
"plan for A, serve B" class of bugs.

This module moves the decision to the first point where the model is known and the model
config does not exist yet: ``EngineArgs.create_model_config()``.  Arming is cheap and
side-effect free; the work happens when that method is called:

    create_model_config()
        read <model>/config.json                 (no transformers, no engine import)
        match a declaration by arch/model_type   (unknown -> vendor path, do nothing)
        probe + decide                           (pure decision)
        required gap -> raise                    (fail closed, before any registration)
        write the full plan + export TILEINFER_PLAN
        register config/model/parser             (before ModelConfig is built)
        install the plan's seams

    create_engine_config()
        verify the final VllmConfig             (arch, parallel axes, context length)

Child processes (EngineCore, workers) inherit ``TILEINFER_PLAN`` and re-apply the same full
plan in ``install()``; the config gate re-checks it per process.  Ray actors do not inherit
the environment, so a Ray start that needs an adaptation is rejected until actor-level
propagation exists - that is an explicit scope boundary, not an oversight.

What is *not* verified here: requested vs resolved dtype/quant/KV dtype.  Turning those into
a gate needs the exact normalisation rules for every quantisation method; until then the
plan records them and the verification reports them as ``unknown`` rather than assuming.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
import time
import threading
from typing import Any, Dict, Optional, Tuple

from ..contracts.capabilities import parallel_supports
from ..contracts.plan import Plan
from ..manifests import manifest_for_checkpoint
from ..resolve.decide import POLICIES, decide
from ..resolve.probe import probe

logger = logging.getLogger("tileinfer.bridge")

PLAN_ENV = "TILEINFER_PLAN"
MANIFEST_ENV = "TILEINFER_MANIFEST"
POLICY_ENV = "TILEINFER_POLICY"

#: Capability rows that are not served by the vendor table but by a provider we install.
_VENDOR_SOURCE = "vendor"

_LOCK = threading.Lock()
_ARMED = False
_ACTIVE: Optional[Plan] = None
_APPLIED: Optional[str] = None


def active_plan() -> Optional[Plan]:
    """The plan this process decided on (or loaded from ``TILEINFER_PLAN``)."""
    return _ACTIVE


def reset() -> None:
    """Test hook: forget the active plan and the arming flag."""
    global _ARMED, _ACTIVE, _APPLIED
    with _LOCK:
        _ARMED = False
        _ACTIVE = None
        _APPLIED = None


def requires_layer(plan: Plan) -> bool:
    """Whether the plan asks TileInfer to install something load-bearing.

    A vendor-only plan (e.g. the Qwen control model) is still useful as a record, but it must
    not gate a startup: vLLM is already serving that model, and policing it would turn a
    diagnostic layer into a new failure source.
    """
    if plan.model_impl or plan.config_impl or plan.reasoning_parser_impl:
        return True
    return any(getattr(s, "source", _VENDOR_SOURCE) != _VENDOR_SOURCE for s in plan.selections)


def _policy() -> str:
    policy = (os.environ.get(POLICY_ENV) or "tileinfer_first").strip()
    if policy not in POLICIES:
        raise RuntimeError(
            f"TileInfer: unknown {POLICY_ENV}={policy!r}; known: {list(POLICIES)}"
        )
    return policy


def plan_path(plan: Plan) -> str:
    """A per-process file holding the *full* plan, so children load a plan, not an id."""
    root = os.environ.get("TILEINFER_PLAN_DIR") or tempfile.gettempdir()
    name = f"tileinfer-plan-{os.getpid()}-{plan.plan_id}.json"
    return os.path.join(root, name)


def _gap_message(manifest: Any, gaps: list) -> str:
    details = "; ".join(f"{g.capability}: {g.reason}" for g in gaps) or "unknown gap"
    return (
        f"TileInfer: {manifest.name} cannot be served on this machine: {details}. "
        "Nothing was registered; the vendor path was not modified."
    )


def plan_for_checkpoint(
    model: str,
    *,
    tp: int = 1,
    ep: int = 1,
    dp: int = 1,
    pp: int = 1,
) -> Tuple[Optional[Plan], Any, Optional[Dict[str, Any]]]:
    """``(plan, gap_report, manifest)`` for a checkpoint; ``(None, None, None)`` if unknown.

    Pure with respect to the process: no environment write, no registration.  ``activate``
    adds those steps.
    """
    manifest, config = manifest_for_checkpoint(model, os.environ.get(MANIFEST_ENV) or None)
    if manifest is None:
        return None, None, None, None
    env = probe(tp_size=tp, ep_size=ep, dp_size=dp, pp_size=pp)
    plan, report = decide(manifest, env, policy=_policy())
    return plan, report, manifest, env


def _write_and_export(plan: Plan) -> str:
    path = plan_path(plan)
    plan.write(path)
    os.environ[PLAN_ENV] = path
    return path


def activate(
    model: str,
    *,
    tp: int = 1,
    ep: int = 1,
    dp: int = 1,
    pp: int = 1,
    engine_args: Any = None,
) -> Optional[Plan]:
    """Decide for ``model`` and register whatever the plan requires, before ModelConfig.

    Raises only for a *declared* model whose required adaptation cannot be satisfied: that is
    the fail-closed contract.  An undeclared model is a no-op, so installing TileInfer never
    changes an unrelated startup.
    """
    global _ACTIVE, _APPLIED
    if _ACTIVE is not None:
        return _ACTIVE

    plan, report, manifest, env = plan_for_checkpoint(model, tp=tp, ep=ep, dp=dp, pp=pp)
    if plan is None:
        logger.info(
            "TileInfer: %r is not a declared model; vendor path unchanged", model
        )
        return None

    _ACTIVE = plan
    required = [g for g in report.gaps if g.required]
    if not report.servable and requires_layer(plan):
        raise RuntimeError(_gap_message(manifest, required))
    if not report.servable:
        logger.warning(
            "TileInfer: %s has gaps but needs no TileInfer adaptation; vendor path unchanged: %s",
            manifest.name,
            "; ".join(f"{g.capability}: {g.reason}" for g in required) or "none",
        )
        return plan
    if not requires_layer(plan):
        logger.info(
            "TileInfer: %s is served by the vendor path; no injection (plan %s)",
            manifest.name,
            plan.plan_id,
        )
        return plan

    if engine_args is not None:
        reason = unsupported_startup_reason(engine_args)
        if reason:
            raise RuntimeError(
                f"TileInfer: {manifest.name} needs a TileInfer adaptation, but this startup "
                f"mode is not supported: {reason}"
            )

    path = _write_and_export(plan)
    from .install import apply_plan

    if not apply_plan(plan, source=f"auto:{path}", axes=env.parallel_axes()):
        raise RuntimeError(
            f"TileInfer: plan {plan.plan_id} for {manifest.name} could not be applied; "
            "refusing to start with a partially installed adaptation"
        )
    _APPLIED = plan.plan_id
    return plan


def parallel_axes_from_vllm_config(config: Any) -> Tuple[str, ...]:
    """Sharding axes actually active in a ``VllmConfig`` (``("single",)`` if none)."""
    parallel = getattr(config, "parallel_config", None)
    if parallel is None:
        return ("single",)
    axes = []
    if int(getattr(parallel, "tensor_parallel_size", 1) or 1) > 1:
        axes.append("tp")
    if int(getattr(parallel, "pipeline_parallel_size", 1) or 1) > 1:
        axes.append("pp")
    if int(getattr(parallel, "data_parallel_size", 1) or 1) > 1:
        axes.append("dp")
    if bool(getattr(parallel, "enable_expert_parallel", False)):
        axes.append("ep")
    return tuple(axes) or ("single",)


def parallel_sizes_from_engine_args(engine_args: Any) -> Dict[str, int]:
    """Translate ``EngineArgs`` fields into the probe's size arguments."""
    tp = int(getattr(engine_args, "tensor_parallel_size", 1) or 1)
    dp = int(getattr(engine_args, "data_parallel_size", 1) or 1)
    ep = tp * dp if bool(getattr(engine_args, "enable_expert_parallel", False)) else 1
    return {
        "tp": tp,
        "ep": ep,
        "dp": dp,
        "pp": int(getattr(engine_args, "pipeline_parallel_size", 1) or 1),
    }


def verify_final_config(config: Any) -> None:
    """Re-check the decision against the final, normalised ``VllmConfig``.

    Only enforced for plans that install something: a vendor-only record must not reject a
    startup the vendor itself accepts.
    """
    plan = _ACTIVE
    if plan is None or not requires_layer(plan):
        return
    model_config = getattr(config, "model_config", None)
    archs = list(getattr(model_config, "architectures", None) or [])
    if archs and plan.model.arch not in archs:
        raise RuntimeError(
            "TileInfer plan/model mismatch: plan is for "
            f"{plan.model.arch!r} ({plan.model.name}), live config declares {archs!r}"
        )
    axes = parallel_axes_from_vllm_config(config)
    if not parallel_supports(plan.parallel, axes):
        raise RuntimeError(
            "TileInfer plan/parallel mismatch: plan was computed for "
            f"{list(plan.parallel)}, live config is {list(axes)}; rebuild the plan or "
            "change the parallel arguments"
        )
    support = plan.support or {}
    verified = support.get("max_context_verified")
    actual = getattr(model_config, "max_model_len", None)
    if isinstance(verified, int) and isinstance(actual, int) and actual > verified:
        raise RuntimeError(
            f"TileInfer: {plan.model.name} is verified up to {verified} tokens, "
            f"but the live config asks for {actual}; this range is not declared supported"
        )


def _warm_scan_decay() -> None:
    """Compile the fused decay kernels before the first request.

    vLLM's own ``profile_run`` does not reach the batched scan path, so without this the
    first request pays the JIT on the critical path: measured 2026-12-04, nc=4 -> nc=3 ->
    nc=2, +8.2 s with an empty TileLang cache and +0.34 s with a warm one.

    This runs at ``create_engine_config``: in-process, before any request, after the plan
    has been verified.  It must never block startup.  Whether the device is initialised
    this early is not guaranteed on every platform, so a failure here degrades to the old
    behaviour (JIT on the first request) instead of failing the server.
    """
    raw = os.environ.get("TILEINFER_SCAN_DECAY_WARMUP", "1").strip().lower()
    if raw in {"0", "false", "no", "off"}:
        return
    try:
        from ..providers.capability.state import scan_diag256

        if not scan_diag256.enabled():
            return  # fusion is off in this deployment: compiling would be pure startup cost
        start = time.perf_counter()
        count = scan_diag256.warmup()
        message = (
            f"TileInfer: scan_diag256 warmup compiled {count} kernels "
            f"in {time.perf_counter() - start:.1f} s"
        )
        logger.info(message)
        # Same reason as ``install.py``: this runs before vLLM installs its log handlers on
        # the API-server path, so the logger record can be dropped.  Start-up cost must be
        # visible to ops, so the stderr line is the contract.
        print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 - warmup must never block startup
        logger.warning("TileInfer: scan_diag256 warmup skipped (%s)", exc)

    # The fused epilogue compiles on the same critical path: without this the first
    # batched chunk pays ~1.4 s of JIT inside the serving step.
    try:
        from ..providers.capability.state import scan_epilogue

        if not scan_epilogue.enabled():
            return
        start = time.perf_counter()
        count = scan_epilogue.warmup()
        message = (
            f"TileInfer: scan_epilogue warmup compiled {count} kernels "
            f"in {time.perf_counter() - start:.1f} s"
        )
        logger.info(message)
        print(f"[tileinfer] {message}", file=sys.stderr, flush=True)
    except Exception as exc:  # noqa: BLE001 - warmup must never block startup
        logger.warning("TileInfer: scan_epilogue warmup skipped (%s)", exc)


def arm() -> Dict[str, Any]:
    """Wrap ``EngineArgs`` once per process.  Never raises: returns a status record."""
    global _ARMED
    with _LOCK:
        if _ARMED:
            return {"armed": True, "detail": "already armed"}
    try:
        from vllm.engine.arg_utils import EngineArgs
    except Exception as exc:  # noqa: BLE001 - not under vLLM (e.g. a CPU unit test)
        return {"armed": False, "detail": f"vllm unavailable: {type(exc).__name__}: {exc}"}

    original_model = EngineArgs.create_model_config
    original_engine = EngineArgs.create_engine_config
    if getattr(original_model, "_tileinfer_autostart", False):
        with _LOCK:
            _ARMED = True
        return {"armed": True, "detail": "already wrapped"}

    def create_model_config(self: Any) -> Any:
        plan = _ACTIVE
        if plan is not None:
            _verify_checkpoint_matches_plan(getattr(self, "model", ""), plan)
        else:
            activate(
                getattr(self, "model", ""),
                engine_args=self,
                **parallel_sizes_from_engine_args(self),
            )
        return original_model(self)

    def create_engine_config(self: Any, *args: Any, **kwargs: Any) -> Any:
        config = original_engine(self, *args, **kwargs)
        verify_final_config(config)
        _warm_scan_decay()
        return config

    create_model_config._tileinfer_autostart = True  # type: ignore[attr-defined]
    create_engine_config._tileinfer_autostart = True  # type: ignore[attr-defined]
    EngineArgs.create_model_config = create_model_config  # type: ignore[method-assign]
    EngineArgs.create_engine_config = create_engine_config  # type: ignore[method-assign]
    with _LOCK:
        _ARMED = True
    logger.info("TileInfer: autostart armed on EngineArgs.create_model_config")
    return {"armed": True, "detail": "wrapped EngineArgs"}


def unsupported_startup_reason(engine_args: Any) -> str:
    """A start-up mode this layer cannot own, or ``""``.

    Rejecting is limited to Ray actors and an independent draft model: Ray does not inherit
    ``TILEINFER_PLAN`` into its actors, so a required adaptation would silently miss the
    processes that run the model; a draft is a second checkpoint and this layer decides for
    one model per process.  Direct ``VllmConfig`` construction has no ``EngineArgs`` hook at
    all - it is documented as out of scope rather than silently half-supported.
    """
    backend = str(getattr(engine_args, "distributed_executor_backend", "") or "").lower()
    if backend == "ray":
        return (
            "Ray backend does not propagate TILEINFER_PLAN into actors, so a required "
            "adaptation would be missing where the model actually runs; use a local "
            "executor or an explicit TILEINFER_PLAN per actor once that is supported"
        )
    if getattr(engine_args, "speculative_config", None):
        return (
            "speculative decoding with a draft model needs a second decision; this layer "
            "decides for one checkpoint per process"
        )
    return ""


def _verify_checkpoint_matches_plan(model: str, plan: Plan) -> None:
    """A second, different checkpoint in one process must not reuse the first plan."""
    from ..manifests import read_checkpoint_config

    config = read_checkpoint_config(model)
    if config is None:
        return
    archs = [str(a) for a in (config.get("architectures") or [])]
    if archs and plan.model.arch not in archs:
        raise RuntimeError(
            "TileInfer: one process already decided a plan for "
            f"{plan.model.arch!r}, but is now asked to load {archs!r}; "
            "start a fresh process for a different model"
        )


__all__ = [
    "MANIFEST_ENV",
    "PLAN_ENV",
    "POLICY_ENV",
    "activate",
    "active_plan",
    "arm",
    "parallel_axes_from_vllm_config",
    "parallel_sizes_from_engine_args",
    "plan_for_checkpoint",
    "plan_path",
    "requires_layer",
    "unsupported_startup_reason",
    "reset",
    "verify_final_config",
]
