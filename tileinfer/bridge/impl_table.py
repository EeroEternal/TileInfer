"""Plan-driven operator table for v3 providers.

The plan is the only authority here.  A provider is installed **only** when the plan has a
non-vendor selection for it **and** the plan lists the ``impl_table`` access point.  There is
no global operator installer in this module: the v2 ``install_ops`` table is frozen and not
imported.

Mamba2 and the non-gated MoE adapter are the first two entries.  Their implementations live in
``tileinfer.providers`` (L4); this module is the L5 bridge that knows the vLLM names and how to
write them.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Callable, Dict, List, Sequence

from .results import InstallResult

logger = logging.getLogger("tileinfer.bridge.impl_table")

__all__ = ["install", "ImplReport"]


class ImplReport(InstallResult):
    """Provider-binder result; the common install-result type with a fixed name."""

    def __init__(self) -> None:
        super().__init__(name="impl_table")


# The vLLM 0.23 names.  The aliases are needed because the mixers import the names by value.
_MAMBA_PREFIX = "vllm.model_executor.layers.mamba"
_MAMBA2_TARGETS: Dict[str, Sequence[str]] = {
    "causal_conv1d_fn": (
        f"{_MAMBA_PREFIX}.ops.causal_conv1d.causal_conv1d_fn",
        f"{_MAMBA_PREFIX}.mamba_mixer2.causal_conv1d_fn",
    ),
    "causal_conv1d_update": (
        f"{_MAMBA_PREFIX}.ops.causal_conv1d.causal_conv1d_update",
        f"{_MAMBA_PREFIX}.mamba_mixer2.causal_conv1d_update",
    ),
    "mamba_chunk_scan_combined_varlen": (
        f"{_MAMBA_PREFIX}.ops.ssd_combined.mamba_chunk_scan_combined_varlen",
        f"{_MAMBA_PREFIX}.mamba_mixer2.mamba_chunk_scan_combined_varlen",
    ),
    "selective_state_update": (
        f"{_MAMBA_PREFIX}.ops.ssu_dispatch.selective_state_update",
        f"{_MAMBA_PREFIX}.mamba_mixer2.selective_state_update",
    ),
}


#: R57 ``step.prep.qsa``: two seams, not two operators.  The first is a **module global** that
#: the vendor itself swaps (``vllm_ascend/models/qwen4_exp/qsa.py:823``), the second a **class
#: attribute**; both are single Python entry points whose whole output is one integer chain, so
#: bit-exactness needs proving in one place per seam and the rollback granularity is "the whole
#: chain".  Listed here so the table names what the plan selects, and so a version that renames
#: either one fails visibly instead of silently keeping the vendor path.
_STEP_PREP_TARGETS: Dict[str, str] = {
    "build_qsa_metadata": "vllm.models.qwen4_exp.common.qsa_indexer:build_qsa_metadata",
    "prepare_gbsa": (
        "vllm_ascend.models.qwen4_exp.input_adapter:"
        "Qwen4ExpPreparedInputAdapter._prepare_gbsa"
    ),
}


def _install_step_prep(report: ImplReport) -> None:
    """Bind R57's two step-prep seams; the vendor path stays for any shape we do not cover."""
    from tileinfer.bridge import qwen4_step_prep

    state = qwen4_step_prep.install(report)
    report.extra["step_prep"] = state


def _install_spec_mtp(report: ImplReport) -> None:
    """Install the Qwen4 MTP compatibility shim for a plan that selects ``spec.mtp``.

    The capability's *decision* side is the ``speculative_config`` injection, and that happens
    in ``autostart`` because it must reach ``EngineArgs`` before vLLM builds
    ``SpeculativeConfig`` - a provider binder runs long after that.  What a binder can do, and
    what it must do, is make the configuration viable: without the draft-config rewrite and the
    padding-shard patch the injected ``method="mtp"`` rebuilds a second 40-layer Qwen4 and the
    server dies on the duplicate GDN layer name.  So a selection without this seam is a start
    that fails, which is exactly what ``report.failed`` should mean.

    It is idempotent with ``bridge.install``'s unconditional call (which exists so the legacy
    ``EXTRA_VLLM_ARGS="--speculative-config"`` arm keeps working); the difference is that a
    *plan-selected* capability is not allowed to proceed with the shim missing.
    """
    from tileinfer.bridge import qwen4_mtp_compat

    if not qwen4_mtp_compat.enabled():
        # The rollback arm is not a failure: the plan asked for the capability, the operator
        # asked for the rollback, and the vendor path runs.  Say so in the same vocabulary the
        # other switches use (``report.disabled``) so the self-report does not call it broken.
        report.disabled.append(f"spec.mtp ({qwen4_mtp_compat.DISABLE_ENV})")
        report.extra["spec_mtp"] = {"installed": False, "reason": "disabled by rollback switch"}
        return
    state = qwen4_mtp_compat.install()
    report.extra["spec_mtp"] = state
    if state.get("installed"):
        report.installed.append("spec.mtp:mtp_compat")
        return
    report.failed["spec.mtp:mtp_compat"] = str(state.get("reason") or "not installed")


def _resolve(path: str) -> tuple[Any, str]:
    module_path, _, name = path.rpartition(".")
    if not module_path:
        raise ImportError(f"{path!r} is not a module attribute path")
    module = importlib.import_module(module_path)
    return module, name


def _bind_attribute(path: str, impl: Callable[..., Any]) -> str:
    """Set one module attribute; idempotent when it is already ours."""
    owner, name = _resolve(path)
    current = getattr(owner, name, None)
    if current is impl:
        return "already"
    if current is None:
        raise AttributeError(f"{path} does not exist")
    setattr(owner, name, impl)
    return "bound"


def _install_mamba2(report: ImplReport) -> None:
    from tileinfer.providers.capability.state import mamba2

    _install_mamba2_ascend_spec_metadata(report)
    _install_mamba_state_zeroing(report)
    _install_gated_rmsnorm(report)
    for op, paths in _MAMBA2_TARGETS.items():
        impl = getattr(mamba2, op)
        bound = 0
        for path in paths:
            try:
                status = _bind_attribute(path, impl)
            except Exception as exc:  # noqa: BLE001 - a missing vLLM name is data, not a crash
                report.failed[f"{op}:{path}"] = f"{type(exc).__name__}: {exc}"
                continue
            bound += 1
            if status == "bound":
                report.installed.append(path)
        if bound == 0:
            report.failed[op] = "no vLLM target resolves (version/module drift)"


def _install_gated_rmsnorm(report: ImplReport) -> None:
    """Route the mixer's gated RMSNorm through one grouped ``npu_rms_norm``.

    The eager body is five ops and measures 76.4 us per call at T=2048; the grouped form is
    42.3 us.  One call per mamba layer per step makes this ~14 ms on a 4K conc8 run.  Not
    bit-identical by construction (the weight multiply moves before the bf16 narrowing), so
    it is held to the 4.883e-4 relative gate and stays behind ``TILEINFER_GATED_RMSNORM_FUSED``.
    """
    try:
        from tileinfer.bridge import nemotron_norm

        if nemotron_norm.install_gated_rmsnorm():
            report.installed.append("Mixer2RMSNormGated.forward_native")
        else:
            # Not a failure: the vendor module only exists on stacks that ship the mixer,
            # and a CPU-only test box legitimately has no Mamba2 layer to patch.
            report.extra["gated_rmsnorm"] = "Mixer2RMSNormGated not importable; skipped"
    except Exception as exc:  # noqa: BLE001 - a missing vendor module is data, not a crash
        report.extra["gated_rmsnorm"] = f"skipped: {type(exc).__name__}: {exc}"


def _install_mamba_state_zeroing(report: ImplReport) -> None:
    """Zero Mamba2 state caches after graph capture, before serving.

    Capture runs dummy forward passes through the Mamba2 layers; on this stack it leaves
    the conv/SSM caches non-zero.  A request whose prompt is one token is scheduled as a
    decode step, so it reads that cache before any prefill has written a valid state and
    the first decode replay can return NaN.  A two-token prompt runs prefill first and
    overwrites the cache, which is why the failure looked prompt-specific.  Zero once
    after capture; no request has written state yet, so this cannot discard real state.
    """
    try:
        import torch

        from tileinfer.bridge import compat

        NPUModelRunner = compat.require("NPUModelRunner")
    except Exception as exc:  # noqa: BLE001 - optional bridge hook
        report.skipped.append(f"mamba2:state_zeroing unavailable: {exc}")
        return
    if getattr(NPUModelRunner, "_tileinfer_mamba_state_zeroed", False):
        return

    def _zero(model: Any, where: str) -> None:
        try:
            count = 0
            for module in model.modules():
                cache = getattr(module, "kv_cache", None)
                if cache is None or not hasattr(module, "conv_weights"):
                    continue
                tensors = cache if isinstance(cache, (list, tuple)) else (cache,)
                for tensor in tensors:
                    if torch.is_tensor(tensor) and tensor.numel():
                        tensor.zero_()
                        count += 1
            logger.info("TileInfer: zeroed %d Mamba2 state tensor(s) %s", count, where)
        except Exception as exc:  # noqa: BLE001 - never break startup
            logger.warning("TileInfer: Mamba2 state zeroing failed: %s", exc)

    original_capture = NPUModelRunner.capture_model

    def capture_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        result = original_capture(self, *args, **kwargs)
        _zero(self.model, "after graph capture")
        return result

    NPUModelRunner.capture_model = capture_model
    NPUModelRunner._tileinfer_mamba_state_zeroed = True
    report.installed.append("mamba2:state_zeroing")


def _install_mamba2_ascend_spec_metadata(report: ImplReport) -> None:
    """Let vllm-ascend's V1 runner hand speculative metadata to the Mamba2 builder.

    The Ascend runner forwards ``num_accepted_tokens`` / ``num_decode_draft_tokens_cpu`` only
    when the builder is an instance of ``GDNAttentionMetadataBuilder``.  Mamba2 needs the same
    arguments: without them a 1+draft target verification batch is classified as a prefill and
    the SSM/conv state advances by both draft tokens instead of the accepted prefix.  Widening
    the runner's builder tuple is a bridge change; no vLLM or vllm-ascend source is edited.
    """
    try:
        from vllm.v1.attention.backends.mamba2_attn import (
            Mamba2AttentionMetadataBuilder as _mamba2_builder,
        )
    except Exception:
        return
    from tileinfer.bridge import compat

    _runner = compat.npu_runner_module()
    if _runner is None:
        return
    try:
        current = _runner.GDNAttentionMetadataBuilder
        builders = current if isinstance(current, tuple) else (current,)
        if _mamba2_builder not in builders:
            _runner.GDNAttentionMetadataBuilder = (*builders, _mamba2_builder)
        report.installed.append("mamba2:ascend_spec_metadata")
    except Exception as exc:  # noqa: BLE001 - report the bridge failure, never crash import
        report.failed["mamba2:ascend_spec_metadata"] = f"{type(exc).__name__}: {exc}"


def install(plan: Any, *, allow_unservable: bool = False) -> ImplReport:
    """Install the plan's non-vendor providers through the v3 ``impl_table`` seam.

    Rules, all fail-closed:
    * no non-vendor selection -> no-op (vendor table is kept);
    * a non-vendor selection without ``impl_table`` in ``plan.access_points`` -> failure;
    * an unknown provider -> failure, never guessed;
    * one provider failure does not hide the others, but the report is ``ok=False``.
    """
    report = ImplReport()
    non_vendor = [s for s in plan.selections if getattr(s, "source", "vendor") != "vendor"]
    if not non_vendor:
        report.skipped.append("no non-vendor selections (vendor table kept)")
        return report
    if "impl_table" not in list(plan.access_points):
        report.ok = False
        report.failed["plan"] = (
            "non-vendor selections require the impl_table access point; "
            f"plan has {list(plan.access_points)!r}"
        )
        return report
    if not bool(getattr(plan, "servable", True)) and not allow_unservable:
        # The decision already called this model unservable.  There is deliberately no
        # environment override: an env var is inherited by every child process and by any
        # unrelated job on the host, so it cannot be "only for one bring-up run".  An
        # internal tool that really wants a labelled bring-up calls this function with
        # ``allow_unservable=True`` in its own process.
        report.ok = False
        report.failed["plan"] = (
            "plan.servable=false; refusing non-vendor provider install "
            "(internal bring-up may pass allow_unservable=True explicitly)"
        )
        return report
    if allow_unservable:
        logger.warning(
            "TileInfer impl_table: installing a non-vendor provider for an unservable plan "
            "on an explicit internal bring-up call"
        )

    seen: set[str] = set()
    from tileinfer.providers import find_provider

    for selection in non_vendor:
        name = str(selection.provider)
        covered_by = str(getattr(selection, "covered_by", "") or "")
        if covered_by:
            # A covered row is a *record*, not an implementation: the region owner that the
            # plan selected writes those weights.  Installing both was the review's R2
            # ("double replacement") - the plan had the field, the installer never read it.
            report.skipped.append(
                f"{selection.capability}: covered by {covered_by}; not installed"
            )
            continue
        if name in seen:
            continue
        seen.add(name)
        spec = find_provider(name)
        if spec is None:
            report.ok = False
            report.failed[name] = "no v3 provider binder for unknown provider (refusing to guess)"
            continue

        actions = tuple(getattr(spec, "install_actions", ()) or ())
        if actions:
            before = len(report.failed)
            for action in actions:
                if action.kind == "model_call":
                    report.skipped.append(f"{name}: consumed inside model_impl")
                    continue
                if action.kind == "vendor_patch":
                    from .compat_hooks import install_compat_hook

                    result = install_compat_hook(action.hook)
                    if result.ok and result.get("disabled"):
                        # An explicit switch-off is not a failure.  Reporting it as one made
                        # the rollback arm (`TILEINFER_DISABLE_*`=1) look broken in the log
                        # while it was doing exactly what it was told.
                        report.disabled.append(f"{name}:{action.hook}")
                    elif result.ok:
                        report.installed.append(f"{name}:{action.hook}")
                    else:
                        report.failed[f"{name}:{action.hook}"] = result.detail or "hook failed"
                    continue
                if action.kind == "impl_bind":
                    try:
                        module_name, _, actor = action.actor.partition(":")
                        binder = getattr(importlib.import_module(module_name), actor)
                        binder(report)
                    except Exception as exc:  # noqa: BLE001
                        report.failed[f"{name}:{action.actor}"] = (
                            f"{type(exc).__name__}: {exc}"
                        )
                    continue
                report.failed[f"{name}:{action.kind}"] = "unknown install action"
            if len(report.failed) > before:
                report.ok = False
            else:
                report.installed.append(f"provider:{name}")
            continue

        # Legacy declaration path (install_actor / install=model_impl).  New providers
        # should use install_actions so this branch eventually disappears.
        if spec.install == "model_impl":
            report.skipped.append(f"{name}: consumed inside model_impl")
            continue
        binder = None
        if spec.install_actor:
            try:
                module_name, _, actor = spec.install_actor.partition(":")
                binder = getattr(importlib.import_module(module_name), actor)
            except Exception as exc:  # noqa: BLE001
                report.ok = False
                report.failed[name] = (
                    f"cannot resolve install_actor {spec.install_actor!r}: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue
        if binder is None:
            report.ok = False
            report.failed[name] = "no v3 provider binder (no install_actions declared)"
            continue
        before = len(report.failed)
        binder(report)
        if len(report.failed) > before:
            report.ok = False
        else:
            report.installed.append(f"provider:{name}")
    return report
