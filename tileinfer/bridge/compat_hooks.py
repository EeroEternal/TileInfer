"""Registry for temporary vendor compatibility hooks.

Hooks are not providers: they change an upstream code path that the vendor already owns
(platform guards, monkeypatches, global RoPE-buffer patches) or record a model-side numeric
fix that cannot be expressed as a provider.  They are the most likely place for a bring-up
patch to become permanent debt, so each one is declared with an owner, a disable switch and
a delete condition.

Convention:
    ``package.module:actor`` -> ``actor()``
The actor returns a bool or a mapping; ``False`` is a failed hook.
"""

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

from .results import InstallResult

_TRUE = {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class CompatHook:
    name: str
    kind: str
    target: str
    installer: str
    disable_env: str
    delete_when: str
    evidence: str
    idempotent: bool = True
    notes: str = ""


HOOKS: Dict[str, CompatHook] = {
    "lfm3_rope_global_buffer": CompatHook(
        name="lfm3_rope_global_buffer",
        kind="rope_patch",
        target="vllm_ascend.ops.rotary_embedding.update_cos_sin",
        installer="tileinfer.bridge.models.lfm3:_patch_ascend_rope",
        disable_env="TILEINFER_DISABLE_LFM3_ROPE_PATCH",
        delete_when="vllm-ascend supports per-layer rotary dimensions",
        evidence="docs/notes/lfm3-adaptation.md",
        notes="LFM3 has 64/128 rotary dims; the vendor keeps one global cos/sin buffer",
    ),
    "nemotron_non_gated_guard": CompatHook(
        name="nemotron_non_gated_guard",
        kind="platform_guard",
        target="vllm.model_executor.layers.fused_moe.layer.FusedMoE.__init__",
        installer="tileinfer.bridge.nemotron_moe:install_non_gated_guard",
        disable_env="TILEINFER_DISABLE_NEMOTRON_MOE_GUARD",
        delete_when="vLLM/Ascend accepts is_act_and_mul=False on the NPU platform",
        evidence="docs/notes/m5-nemotron-mamba2-ops.md",
    ),
    "nemotron_ascend_non_gated_experts": CompatHook(
        name="nemotron_ascend_non_gated_experts",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.AscendUnquantizedFusedMoEMethod.apply",
        installer="tileinfer.bridge.nemotron_moe:install_ascend_non_gated_experts",
        disable_env="TILEINFER_DISABLE_NEMOTRON_ASCEND_MOE",
        delete_when="vllm-ascend ships the non-gated relu2 expert MLP",
        evidence="docs/notes/m5-nemotron-mamba2-ops.md",
    ),
    "nemotron_gated_rmsnorm": CompatHook(
        name="nemotron_gated_rmsnorm",
        kind="monkeypatch",
        target="vllm.model_executor.layers.mamba.mamba_mixer2.Mixer2RMSNormGated.forward_native",
        installer="tileinfer.bridge.nemotron_norm:install_gated_rmsnorm",
        disable_env="TILEINFER_DISABLE_NEMOTRON_GATED_NORM",
        delete_when="vllm-ascend ships a grouped gated RMSNorm op (npu_rms_norm is not one)",
        evidence="docs/notes/m5-nemotron-mamba2-ops.md",
        notes=(
            "grouped norm as one npu_rms_norm over [..., groups, group_size]: 34.0 us/call "
            "cheaper at T=2048.  Not bit-identical (weight is applied before the narrowing "
            "instead of after); held to the 4.883e-4 relative gate pending a C2 check"
        ),
    ),
    "nemotron_shared_alias": CompatHook(
        name="nemotron_shared_alias",
        kind="monkeypatch",
        target="vllm.model_executor.models.nemotron_h.NemotronHMLP.gate_up_proj",
        installer="tileinfer.bridge.nemotron_moe:install_nemotron_shared_alias",
        disable_env="TILEINFER_DISABLE_NEMOTRON_SHARED_ALIAS",
        delete_when="Ascend shared-expert path accepts up_proj/down_proj without gate_up_proj",
        evidence="docs/notes/m5-nemotron-mamba2-ops.md",
    ),
    "qwen4_hc_mix": CompatHook(
        name="qwen4_hc_mix",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.hc_fused.AscendTextGatedResidual.mix",
        installer="tileinfer.bridge.qwen4_hc:install",
        disable_env="TILEINFER_DISABLE_QWEN4_HC_MIX",
        delete_when=(
            "vllm-ascend's TextGatedResidual reaches the same in-graph per-call cost at the "
            "same shapes"
        ),
        evidence=".work/qwen4/design/raw/P1_ulp_l1.json",
        notes=(
            "replaces the method with an opaque torch.library custom op so dynamo does not "
            "trace into the Triton launcher; capture-time dispatch falls back to the saved "
            "original until a real capture/replay probe says the custom op is capture-safe"
        ),
    ),
    "qwen4_hc_combine": CompatHook(
        name="qwen4_hc_combine",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.hc_fused.AscendTextGatedResidual.combine",
        installer="tileinfer.bridge.qwen4_hc_combine:install",
        disable_env="TILEINFER_DISABLE_QWEN4_HC_COMBINE",
        delete_when=(
            "vllm-ascend's hc combine kernel stops launching one program per "
            "(row, stream, 1024-wide tile)"
        ),
        evidence=".work/qwen4/design/P7_IMPL.md",
        notes=(
            "replaces the class method (which covers both hc_fused.py:96 and the MTP layer's "
            "mtp.py:228 call) with a non-mutating torch.library custom op that runs one Triton "
            "program per whole row (all HC streams).  Installed only after an install-time "
            "torch.equal probe over six cases (T=1/64/3840, injection=None, fp32 injection, "
            "strided) plus a capture/replay; a mismatch patches nothing.  Opt-in: "
            "TILEINFER_QWEN4_HC_COMBINE=1, default off.  Stage 2 (same installer) additionally "
            "publishes the per-(row,stream) rstd for HC.mix through a stamped static channel: "
            "TILEINFER_QWEN4_HC_COMBINE_FUSE=1, needs the stage-1 switch, "
            "TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE=1 reverts to stage 1 verbatim.  Default off"
        ),
    ),
    "qwen4_cann_sig": CompatHook(
        name="qwen4_cann_sig",
        kind="signature_compat",
        target=(
            "torch.ops.cann_ops_transformer.lightning_indexer_metadata"
            " (pybind binding behind cann_ops_transformer ... lightning_indexer.py:287)"
        ),
        installer="tileinfer.bridge.qwen4_cann_sig:install",
        disable_env="TILEINFER_DISABLE_CANN_SIG_ADAPTER",
        delete_when=(
            "the CANN image and .work/cann930 agree on lightning_indexer_metadata's arity, or "
            "the JIT extension cache is keyed by CANN version instead of op name"
        ),
        evidence=".work/qwen4/design/R3_CANNSIG.md",
        notes=(
            "the 9.3.0.P253 python wrapper appends _calculate_metadata_size(device) (17 "
            "positional args) to a binding compiled from the 9.3.0 source (16); the surplus "
            "trailing int is derived and the 16-parameter build hardcodes 1024, so dropping it "
            "is shape-identical (int32[1024]).  Schema-driven pad/trim, no IO on the call path"
        ),
    ),
    "qwen4_moe_down": CompatHook(
        name="qwen4_moe_down",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.routed_experts:"
               "AscendUnquantizedFusedMoEMethod.apply_gmm2",
        installer="tileinfer.bridge.qwen4_moe_down:install",
        disable_env="TILEINFER_DISABLE_QWEN4_MOE_DOWN",
        delete_when=(
            "the vendor grouped-matmul drops its decode floor for 8 active experts"
        ),
        evidence=".work/qwen4/design/P3_IMPL.md",
        notes=(
            "replaces one statement (the down GMM) in the vendor method with a non-mutating "
            "torch.library custom op; the band is a static S <= moe_down.BAND_MAIN_S and "
            "everything outside it delegates to the vendor inside the op body"
        ),
    ),
    "qwen4_moe_init": CompatHook(
        name="qwen4_moe_init",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.token_dispatcher:"
               "TokenDispatcherWithAllGather.token_dispatch",
        installer="tileinfer.bridge.qwen4_moe_init:install",
        disable_env="TILEINFER_DISABLE_QWEN4_MOE_INIT",
        delete_when=(
            "the vendor MoeInitRoutingV3 drops its fixed prologue at 8 slots"
        ),
        evidence=(
            ".work/qwen4/design/raw/p4i_selftest.json (bitwise 8/8, -81.5% at T=1); "
            "design: .work/qwen4/design/P4_ROUTING_DESIGN.md"
        ),
        notes=(
            "swaps only the callee name of the init-routing call (arguments byte-identical) for "
            "a non-mutating torch.library custom op; default mode is vendor (nothing patched) "
            "and TILEINFER_QWEN4_MOE_INIT_MODE=auto|ours arms it.  An install-time bitwise "
            "probe against the vendor runs before the substitution, so a mismatch leaves the "
            "vendor path completely unwired"
        ),
    ),
    "qwen4_moe_finalize": CompatHook(
        name="qwen4_moe_finalize",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.token_dispatcher:"
               "TokenDispatcherWithAllGather.token_combine",
        installer="tileinfer.bridge.qwen4_moe_finalize:install",
        disable_env="TILEINFER_DISABLE_QWEN4_MOE_FINALIZE",
        delete_when=(
            "the vendor MoeFinalizeRoutingV2 drops its fixed prologue at 8 slots"
        ),
        evidence=(
            ".work/qwen4/design/raw/p4f_selftest.json (bitwise, -45% at T=1 in the same "
            "harness); design: .work/qwen4/design/P4_ROUTING_DESIGN.md"
        ),
        notes=(
            "swaps only the callee name of the unpermute call (arguments byte-identical) for a "
            "non-mutating torch.library custom op; token-order gather, so one writer per output "
            "row and no atomics (triton-ascend has none).  fp32 accumulation must stay ascending "
            "k=0..7 - the install-time bitwise probe against the vendor runs before the "
            "substitution and refuses to patch on any mismatch.  Default mode is vendor"
        ),
    ),
    "qwen4_gbsa_compress": CompatHook(
        name="qwen4_gbsa_compress",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.qsa:<compress launcher>",
        installer="tileinfer.bridge.qwen4_gbsa:install",
        disable_env="TILEINFER_DISABLE_QWEN4_GBSA",
        delete_when=(
            "the vendor compress kernel stops launching one program per row"
        ),
        evidence=".work/qwen4/design/P2_IMPL.md",
        notes=(
            "items 2+3: a compressed-grid G2 compress (grid rows -> ceil(rows/ratio)+num_reqs, "
            "vendor body verbatim).  Without this hook the module has no caller at all; the "
            "catalog entry is a model_call action that impl_table skips by design"
        ),
    ),
    "qwen4_gbsa_store": CompatHook(
        name="qwen4_gbsa_store",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.qsa:<two store kernels>",
        installer="tileinfer.bridge.qwen4_gbsa:install_store",
        disable_env="TILEINFER_DISABLE_QWEN4_GBSA",
        delete_when="the vendor emits the store pair as one launch",
        evidence=".work/qwen4/design/P2_IMPL.md",
        notes="merges each 4->2 store pair into one launch",
    ),
    "qwen4_gbsa_compress_store": CompatHook(
        name="qwen4_gbsa_compress_store",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.qsa:AscendQSAIndexer._update_and_compress",
        installer="tileinfer.bridge.qwen4_gbsa:install_compress_store",
        disable_env="TILEINFER_DISABLE_QWEN4_GBSA",
        delete_when="the vendor emits compress + raw/rope ring stores as one launch",
        evidence="docs/notes/qwen4-sparse-attention.md",
        notes=(
            "persistent AIV grid runs the vendor compress body, syncs all vector cores, then "
            "writes the raw/rope ring rows; token_k/position_rows are the staging source. "
            "Only the fused norm/store path; PCP and non-fused keep the vendor sequence"
        ),
    ),
    "qwen4_gbsa_union": CompatHook(
        name="qwen4_gbsa_union",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.lightning_indexer:pack_qsa_group_indices_npu",
        installer="tileinfer.bridge.qwen4_gbsa_union:install",
        disable_env="TILEINFER_DISABLE_QWEN4_GBSA",
        delete_when="QsaUnionInputs accepts the raw indexer groups directly",
        evidence="docs/notes/qwen4-sparse-attention.md",
        notes=(
            "prefill-only: raw LightningIndexerV2 groups already carry -1 past the "
            "complete-group boundary; Union re-derives the tail from visible_lengths, "
            "so pack's first block_topk columns can be copied instead of packed. "
            "Mixed prefill/decode and MTP skip_topk keep the vendor pack"
        ),
    ),
    "qwen4_sampler_topk": CompatHook(
        name="qwen4_sampler_topk",
        kind="monkeypatch",
        target=(
            "vllm_ascend.worker.v2.sample.apply_top_k_top_p:"
            "apply_top_k_top_p"
        ),
        installer="tileinfer.bridge.qwen4_sampler:install",
        disable_env="TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK",
        delete_when=(
            "vllm-ascend stops sorting the full vocabulary for top-k/top-p"
        ),
        evidence="docs/notes/qwen4-sampler-topk.md",
        notes=(
            "opt-in via TILEINFER_QWEN4_SAMPLER_TOPK=1; partial top-k keeps the "
            "k-th boundary tie set (up to 128 equal values), otherwise delegates"
        ),
    ),
    "muse_v_contiguous": CompatHook(
        name="muse_v_contiguous",
        kind="model_side_numeric_fix",
        target="tileinfer.bridge.models.muse_glimmer:...value.contiguous()",
        installer="",
        disable_env="",
        delete_when="vllm-ascend sliding-window prefill accepts a strided value",
        evidence="docs/notes/muse-glimmer-v3-validation-20261117.md",
        notes="Model-side fix, not a runtime hook; recorded so the workaround is not forgotten.",
    ),
}

_INSTALLED: Dict[str, InstallResult] = {}


def list_compat_hooks() -> List[Dict[str, Any]]:
    return [
        {
            "name": hook.name,
            "kind": hook.kind,
            "target": hook.target,
            "installer": hook.installer,
            "disable_env": hook.disable_env,
            "delete_when": hook.delete_when,
            "evidence": hook.evidence,
            "idempotent": hook.idempotent,
            "notes": hook.notes,
        }
        for hook in sorted(HOOKS.values(), key=lambda item: item.name)
    ]


def install_compat_hook(name: str) -> InstallResult:
    """Install one declared hook and return the common install result."""
    hook = HOOKS.get(name)
    if hook is None:
        return InstallResult(name=name, ok=False, detail=f"unknown compat hook {name!r}")
    if hook.disable_env and os.environ.get(hook.disable_env, "").strip().lower() in _TRUE:
        return InstallResult(
            name=name,
            ok=True,
            detail=f"disabled by {hook.disable_env}",
            extra={"disabled": True},
        )
    if not hook.installer:
        return InstallResult(
            name=name,
            ok=True,
            detail="metadata-only hook (model-side numeric fix)",
            extra={"disabled": False},
        )
    if hook.idempotent and name in _INSTALLED:
        cached = _INSTALLED[name]
        return InstallResult(
            name=name,
            ok=cached.ok,
            installed=cached.installed,
            skipped=cached.skipped,
            failed=cached.failed,
            detail="already installed",
            extra=dict(cached.extra),
        )

    module_name, _, actor = hook.installer.partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        return InstallResult(
            name=name,
            ok=False,
            detail=f"cannot import {module_name!r}: {type(exc).__name__}: {exc}",
        )
    fn = getattr(module, actor, None)
    if not callable(fn):
        return InstallResult(
            name=name,
            ok=False,
            detail=f"{module_name!r} has no callable {actor!r}",
        )
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001
        return InstallResult(
            name=name,
            ok=False,
            detail=f"{hook.installer} raised {type(exc).__name__}: {exc}",
        )
    if value is False:
        return InstallResult(
            name=name,
            ok=False,
            detail=f"{hook.installer} returned False (target unavailable)",
        )
    result = InstallResult(
        name=name,
        ok=True,
        installed=[hook.installer],
        detail=f"installed {hook.installer}",
        extra={"disabled": False, "result": value if isinstance(value, Mapping) else None},
    )
    if hook.idempotent:
        _INSTALLED[name] = result
    return result


#: Features enabled by their own environment switch rather than by a plan selection.
#:
#: Why this list exists: a plan only carries selections for the capabilities a manifest
#: *requires*, and the default Qwen4 plan is all-vendor (``impl_table`` is not even an access
#: point).  An env switch like ``TILEINFER_QWEN4_MOE_DOWN=1`` therefore had no install path at
#: all in a normal service run - the operator set the flag, nothing happened, the service came
#: up healthy and nobody could tell.  These three hooks are bring-up patches: their enablement
#: *is* the env var, so they are installed by a bring-up pass regardless of the plan, and their
#: own ``install()`` stays fail-closed (missing vendor symbol, wrong env value -> not installed,
#: with a reason that the self-report prints).
BRINGUP_HOOKS: tuple[str, ...] = (
    "qwen4_cann_sig",
    "qwen4_hc_combine",
    "qwen4_moe_down",
    "qwen4_moe_init",
    "qwen4_moe_finalize",
    "qwen4_gbsa_compress",
    "qwen4_gbsa_store",
    "qwen4_gbsa_compress_store",
    "qwen4_gbsa_union",
    "qwen4_sampler_topk",
)


def install_bringup_hooks() -> Dict[str, Dict[str, Any]]:
    """Install the env-gated bring-up hooks.  Returns ``{hook: {ok, installed, reason}}``.

    Never raises and never fails the plan install: these are off-by-default optimisations, so
    a hook that could not be installed must leave the vendor path running.  The self-report
    (``tileinfer.bridge.selfreport``) turns "env asked for it but it is not installed" into a
    WARNING, which is the signal this pass exists to provide.
    """
    report: Dict[str, Dict[str, Any]] = {}
    for name in BRINGUP_HOOKS:
        try:
            result = install_compat_hook(name)
        except Exception as exc:  # noqa: BLE001 - the pass itself must not break startup
            report[name] = {"ok": False, "installed": False,
                            "reason": f"{type(exc).__name__}: {exc}"}
            continue
        extra = dict(getattr(result, "extra", {}) or {})
        inner = extra.get("result") if isinstance(extra.get("result"), Mapping) else None
        reason = str(
            (inner or {}).get("reason") or getattr(result, "detail", "") or ""
        )
        # A hook installer that returns a mapping speaks for itself (``install()`` in the
        # qwen4 modules reports ``{"installed": False, "reason": "disabled by ..."}``); a bare
        # bool/None installer is judged by ``InstallResult``.  Getting this backwards would
        # report a disabled feature as installed - the same class of lie as the missing caller.
        if inner is not None and "installed" in inner:
            installed = bool(inner["installed"])
        else:
            installed = bool(getattr(result, "installed", None)) and not extra.get("disabled")
        report[name] = {
            "ok": bool(getattr(result, "ok", False)),
            "installed": installed,
            "disabled": bool(extra.get("disabled")) or "disabled by" in reason,
            "reason": reason,
        }
    return report


def reset_compat_hooks() -> None:
    """Test helper: forget which hooks ran in this process."""
    _INSTALLED.clear()


__all__ = [
    "BRINGUP_HOOKS",
    "CompatHook",
    "HOOKS",
    "install_bringup_hooks",
    "install_compat_hook",
    "list_compat_hooks",
    "reset_compat_hooks",
]
