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
    #: The capability this hook implements, when it has one (``""`` = none).  A region that
    #: owns the capability shadows the hook without listing it twice: the claim is keyed by
    #: capability (``install_bringup_hooks(claims=...)``), and the hooks with *no* capability
    #: name are enumerated in ``contracts/capabilities.REGION_HOOKS`` instead.  Empty for
    #: every diagnostic, platform patch and signature adapter, which no region replaces.
    capability: str = ""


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
        evidence="docs/notes/m5-nemotron-mamba2-ops.json",
    ),
    "nemotron_ascend_non_gated_experts": CompatHook(
        name="nemotron_ascend_non_gated_experts",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.AscendUnquantizedFusedMoEMethod.apply",
        installer="tileinfer.bridge.nemotron_moe:install_ascend_non_gated_experts",
        disable_env="TILEINFER_DISABLE_NEMOTRON_ASCEND_MOE",
        delete_when="vllm-ascend ships the non-gated relu2 expert MLP",
        evidence="docs/notes/m5-nemotron-mamba2-ops.json",
    ),
    "nemotron_gated_rmsnorm": CompatHook(
        name="nemotron_gated_rmsnorm",
        kind="monkeypatch",
        target="vllm.model_executor.layers.mamba.mamba_mixer2.Mixer2RMSNormGated.forward_native",
        installer="tileinfer.bridge.nemotron_norm:install_gated_rmsnorm",
        disable_env="TILEINFER_DISABLE_NEMOTRON_GATED_NORM",
        delete_when="vllm-ascend ships a grouped gated RMSNorm op (npu_rms_norm is not one)",
        evidence="docs/notes/m5-nemotron-mamba2-ops.json",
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
        evidence="docs/notes/m5-nemotron-mamba2-ops.json",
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
        capability="hc.combine",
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
        capability="moe.down",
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
    # The ``[G,2]`` sparse group list: not a kernel and not a weight rewrite, one operand of the
    # *existing* vendor call (``groupListType=2``).  Two seams, so it patches both projections;
    # ``install()`` reports them per method and refuses when neither anchor is present.
    "qwen4_gmm_kv": CompatHook(
        name="qwen4_gmm_kv",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.routed_experts:"
               "AscendUnquantizedFusedMoEMethod.apply_gmm1+apply_gmm2",
        installer="tileinfer.bridge.qwen4_gmm_kv:install",
        # No region owns this seam yet: it changes one operand of the *existing* vendor call, so
        # the plan-level switch is its only install path.  A region that later claims
        # ``moe.group_list`` must register the capability first (the vocabulary is closed).
        capability="",
        disable_env="TILEINFER_DISABLE_QWEN4_GMM_KV_GROUPLIST",
        delete_when=(
            "the vendor grouped-matmul stops charging a per-group base-address setup for "
            "empty groups (V0 floor 15.47 us already equals the 8-expert data floor)"
        ),
        evidence=".work/qwen4/gscan/PROBE_RESULT.md",
        notes=(
            "probe 2026-12-12: the vendor accepts groupListType=2 only with dim0 == "
            "weight.shape[0] pairs ([G,2], empty groups size 0; a compact [A,2] is rejected by "
            "CheckGroupListCommonTensor), and then returns bitwise-identical results while the "
            "per-group setup drops from 256 slots to the data floor: -3.73 us/call (down), "
            "-8.65 us/call (gate_up) = 0.495 ms/step for 2x40 layers.  The [G,2] tensor is a "
            "persistent buffer with one in-place copy_ per layer (no host write, capture-safe)"
        ),
    ),
    "qwen4_moe_init": CompatHook(
        name="qwen4_moe_init",
        kind="monkeypatch",
        target="vllm_ascend.ops.fused_moe.token_dispatcher:"
               "TokenDispatcherWithAllGather.token_dispatch",
        installer="tileinfer.bridge.qwen4_moe_init:install",
        capability="moe.init",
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
        capability="moe.finalize",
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
    "qwen4_indexer_bypass": CompatHook(
        name="qwen4_indexer_bypass",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.qsa:qsa_select_paged_tokens_lightning_v2 + "
               "Qwen4ExpPreparedInputAdapter._prepare_lightning",
        installer="tileinfer.bridge.qwen4_indexer_bypass:install",
        disable_env="TILEINFER_DISABLE_QWEN4_INDEXER_BYPASS",
        delete_when=(
            "the vendor stops computing a full top-k when ceil(seq_len/compress_ratio) <= "
            "block_topk (then the whole chain is a provable identity and there is nothing to skip)"
        ),
        evidence="docs/design/round3_platform_20261211.md (P1) + its 实现记录 section",
        notes=(
            "P1: when the step's candidate group set fits inside block_topk the selection is "
            "0..n-1 in ascending order, so LI + prepare_qsa_lightning_v2_inputs + pack do not "
            "launch and the index buffer is filled from (position, length) alone.  Both sites "
            "are all-or-nothing (the metadata tensor is LI's argument) and both fail closed; a "
            "branch inside a captured ACL graph is frozen at capture, so the in-forward site "
            "only bypasses outside a capture unless max_model_len itself fits the budget"
        ),
    ),
    "qwen4_compress_skip": CompatHook(
        name="qwen4_compress_skip",
        kind="monkeypatch",
        target="vllm_ascend.models.qwen4_exp.qsa:qsa_compress_groups_with_ratio + "
               "AscendQSAIndexer._update_and_compress + QSAIndexerMetadataBuilder.build",
        installer="tileinfer.bridge.qwen4_indexer_bypass:install_compress_skip",
        disable_env="TILEINFER_DISABLE_QWEN4_COMPRESS_SKIP",
        delete_when=(
            "the vendor skips rows with an invalid compressed slot before launching (then the "
            "launch already costs nothing on a no-group step)"
        ),
        evidence="docs/design/round3_platform_20261211.md (P3) + its 实现记录 section",
        notes=(
            "P3: a step where every row's compressed slot is invalid completes no group, so the "
            "compress launch writes nothing and its two non-fused outputs are zeros.  The gate "
            "needs the *host* context lengths (seq_lens_cpu_upper_bound) and the phase counters, "
            "which only the metadata builder still has, so it is decided in "
            "_update_and_compress and published for the launcher one frame below.  Never fires "
            "under graph capture: 'no group this step' advances on every replay"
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
    "moe_expert_hit": CompatHook(
        name="moe_expert_hit",
        kind="instrumentation",
        target=(
            "vllm_ascend.ops.fused_moe.routed_experts:"
            "AscendUnquantizedFusedMoEMethod.apply (topk_ids)"
        ),
        installer="tileinfer.bridge.moe_expert_hit:install",
        disable_env="TILEINFER_DISABLE_MOE_EXPERT_HIT",
        delete_when=(
            "the vllm-ascend moe_comm_method result (``FusedExpertsResult.expert_tokens``) is "
            "exported per step for free, so E_hit no longer needs its own host sync"
        ),
        evidence="docs/notes/moe-expert-hit.md",
        notes=(
            "MEASUREMENT ONLY: wraps the vendor MoE entry, counts torch.unique(topk_ids) once per "
            "MoE call (one device->host sync per layer per step) and publishes the E_hit "
            "histogram / p50 / p90 / max through the metrics block, the self-report reason and "
            "the TILEINFER_MOE_EXPERT_HIT_MANIFEST line.  Skips while a stream is capturing "
            "(a sync inside an ACLGraph is illegal) and counts the skip.  Default off; when off "
            "no wrapper is installed at all.  Do not mix into an A/B: it perturbs the latency "
            "it measures"
        ),
    ),
    "moe_probe": CompatHook(
        name="moe_probe",
        kind="instrumentation",
        target=(
            "AscendUnquantizedFusedMoEMethod.apply / "
            "method_adapters:AscendFusedMoEMethod.apply / "
            "routed_experts:AscendRoutedExperts.forward_impl / "
            "upstream RoutedExperts.forward* (counts only)"
        ),
        installer="tileinfer.bridge.moe_probe:install",
        disable_env="TILEINFER_DISABLE_MOE_PROBE",
        delete_when=(
            "the class that owns the MoE call is stated in one place (or the E_hit probe hits "
            "on every build we run), so a four-target census is no longer needed"
        ),
        evidence="docs/notes/moe-expert-hit.md",
        notes=(
            "PROBE ONLY: counts entries into four candidate MoE entry points, records the first "
            "hit's type(self).__name__ / type(self.quant_method).__name__ / first three MRO "
            "names, and publishes them through the metrics block, the one-line self-report "
            "(moe_probe) and the TILEINFER_MOE_PROBE_MANIFEST line.  No tensor read, no "
            "torch.unique, no device sync, so it is legal under ACLGraph capture.  It exists "
            "because TILEINFER_MOE_EXPERT_HIT reported calls=0 in the TP workers: installed but "
            "never entered.  Default off; when off nothing is imported or patched"
        ),
    ),
    "qwen4_step_prep": CompatHook(
        name="qwen4_step_prep",
        kind="monkeypatch",
        target="vllm.models.qwen4_exp.common.qsa_indexer.build_qsa_metadata",
        installer="tileinfer.bridge.qwen4_step_prep:install",
        capability="step.prep.qsa",
        disable_env="TILEINFER_DISABLE_QWEN4_STEP_PREP",
        delete_when=(
            "vllm-ascend stops overriding qsa_indexer.build_qsa_metadata with the Torch "
            "fallback and _prepare_gbsa stops recomputing visible/counts once per layer"
        ),
        evidence=".work/qwen4/design/R57_STEP_PREP_IMPL.md",
        notes=(
            "R57 step.prep.qsa: two seams installed together (the module global above, and "
            "input_adapter.Qwen4ExpPreparedInputAdapter._prepare_gbsa) so the 219 per-step "
            "integer launches in 4 runs become 3.  Seam 1 is the upstream Triton kernel with "
            "the three PDL intrinsics removed by transform_source and re-jit, so it is bitwise "
            "by construction; seam 2 is one transcribed kernel for the 9x-repeated "
            "visible/counts block.  **On by default since R103** (B2 device judgement PASS: "
            "median -210 us/step, 6/6 same sign, p=0.0156, bitwise 51/51); "
            "TILEINFER_STEP_PREP_QSA=0 opts out, TILEINFER_DISABLE_QWEN4_STEP_PREP=1 is the "
            "rollback arm above.  Model-scoped by its covers: on a non-qwen4 declaration it is "
            "not applicable and says so quietly.  TILEINFER_STEP_PREP_MANIFEST=1 prints the "
            "per-seam call distribution at exit, which is how the 9/2 split is proved per run "
            "rather than assumed, and carries health.verdict (installed-without-calls = FAILED "
            "after NO_CALL_STEPS_MIN=100 decode steps with zero metadata calls)"
        ),
    ),
    "qwen4_meta_fuse": CompatHook(
        name="qwen4_meta_fuse",
        kind="monkeypatch",
        target=(
            "vllm_ascend.models.qwen4_exp.input_adapter:"
            "Qwen4ExpPreparedInputAdapter._prepare_lightning + ._prepare_gbsa"
        ),
        installer="tileinfer.bridge.qwen4_meta_fuse:install",
        disable_env="TILEINFER_DISABLE_QWEN4_META_FUSE",
        delete_when=(
            "vllm-ascend looks up its per-step metadata cache before building the integer "
            "chain (or the ten QSA layers stop sharing one signature), so the move has "
            "nothing left to dedupe"
        ),
        evidence="docs/notes/qwen4-meta-fuse.md",
        notes=(
            "Qwen4 meta fuse (A0): moves the integer-metadata arithmetic of _prepare_lightning "
            "and _prepare_gbsa to *after* the per-step dedup lookup, so the nine duplicate "
            "layers return before dispatching floor_divide/remainder/clamp_max/to/minimum "
            "(110 -> 11 launches per decode step).  Pure reordering: same expressions, same "
            "tensors, no new op/transfer/buffer, so bitwise equality holds by construction.  "
            "Anchored (not line-numbered) transform, fail-closed: drift binds nothing.  Mutually "
            "exclusive with TILEINFER_STEP_PREP_QSA seam 2 (same _prepare_gbsa block); both on "
            "= neither installs.  Default off: TILEINFER_QWEN4_META_FUSE=1 opts in; "
            "TILEINFER_DISABLE_QWEN4_META_FUSE=1 is the rollback arm and imports nothing.  "
            "Self-proof: installed / hits / dupes_skipped / installed_where in stderr, manifest, "
            "metrics and self-report; an install without hits>0 is reported as FAILED"
        ),
    ),
    "host_attr": CompatHook(
        name="host_attr",
        kind="instrumentation",
        target=(
            "vllm_ascend.worker.model_runner_v1:NPUModelRunner.execute_model (+ "
            "sample_tokens); the bridge's existing lazy per-step hook binds it at the first "
            "engine step"
        ),
        installer="tileinfer.bridge.host_attr:install",
        disable_env="TILEINFER_DISABLE_HOST_ATTR",
        delete_when=(
            "the host-busy share of the eager segment is attributed to named functions and "
            "the fixes have landed, so the question 'where does host time go' is answered"
        ),
        evidence="docs/notes/host-attr-probe.md",
        notes=(
            "PROBE ONLY: profiles 1 engine step out of TILEINFER_HOST_ATTR_EVERY (default 50) "
            "with cProfile, aggregates own time by (file, funcname) for frames from vllm / "
            "vllm-ascend / torch / tileinfer, and publishes the top 20 with file:line through "
            "the metrics block, the one-line self-report (host_attr) and the "
            "TILEINFER_HOST_ATTR_MANIFEST line.  No device sync, no torch_npu.synchronize, no "
            "tensor read.  cProfile costs ~1 us per Python call, so the output ranks functions "
            "and gives shares only - not absolute latency.  Default off; when off nothing is "
            "imported and no class is wrapped"
        ),
    ),
    "qwen4_step_timeline": CompatHook(
        name="qwen4_step_timeline",
        kind="instrumentation",
        target=(
            "per-step host timeline: EngineCore.step_with_batch_queue/_wait_for_output, "
            "Scheduler.schedule/update_from_output, WorkerProc._execute_worker_rpc, "
            "NPUModelRunner.execute_model/prepare_inputs/prepare_attn/sample_tokens, "
            "TargetDeviceMetadata.run_build, ModelAclGraphManager.run_fullgraph, "
            "AsyncOutput.get_output, ShmRingBuffer._wait_until_readable, slow Event.sync, gc"
        ),
        installer="tileinfer.bridge.qwen4_step_timeline:install",
        disable_env="TILEINFER_DISABLE_STEP_TIMELINE",
        delete_when=(
            "the step-boundary host cost is attributed and the fix has landed, so nobody "
            "needs the entry/exit log any more"
        ),
        evidence="docs/notes/step-boundary-host-cost.md",
        notes=(
            "PROBE ONLY: read-only enter/exit timestamps (perf_counter_ns + time_ns) around "
            "the functions that make up one decode step, in whichever process uses them, "
            "written to $TILEINFER_STEP_TIMELINE/step_timeline.<pid>.jsonl; Event.synchronize "
            "is recorded only when it exceeds 100 us and every gc pause is recorded.  No "
            "tensor read, no added device sync, no argument or attribute changed.  Default "
            "off: with TILEINFER_STEP_TIMELINE unset nothing is imported and no class is "
            "wrapped.  TILEINFER_DISABLE_STEP_TIMELINE=1 is the rollback arm.  state() reports "
            "the labels actually bound, so 'armed but bound nothing' cannot read as zero"
        ),
    ),
    "qwen4_shm_no_spin": CompatHook(
        name="qwen4_shm_no_spin",
        kind="method_wrap",
        target="vllm.distributed.device_communicators.shm_broadcast:SpinCondition.__init__",
        installer="tileinfer.bridge.qwen4_shm_no_spin:install",
        disable_env="TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN",
        delete_when=(
            "the SHM reader gets a small busy_loop_s (or a GIL-free wait) upstream, so a "
            "worker's RPC read no longer busy-polls for 1 s and starves the async-output "
            "thread of the same process"
        ),
        evidence="docs/notes/host-stall-investigation.md",
        notes=(
            "Reader side only: supplies busy_loop_s to SpinCondition when is_reader=True and "
            "the caller did not, so wait() takes the blocking poller.poll() branch (releases "
            "the GIL) instead of sched_yield() spinning through the vendor's 1 s window.  "
            "Writer side, SPINLOOP_EXT_ENABLED, the poller wiring and sched_yield() in "
            "acquire_write are untouched, so no arithmetic and no byte stream changes.  Cost "
            "when the RPC is already enqueued is zero: _wait_until_readable checks readability "
            "before it calls wait().  Default off: TILEINFER_QWEN4_SHM_NO_SPIN=1 opts in (a "
            "float sets the window, for experiments); TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN=1 is "
            "the rollback arm and wins.  TILEINFER_V3=0 skips the whole bridge; "
            "VLLM_USE_SPINLOOP_EXT=1 still holds the GIL in C for up to 0.1 s before wait() "
            "and is reported in the feature state"
        ),
    ),
    "qwen4_element_waste": CompatHook(
        name="qwen4_element_waste",
        kind="source_patch",
        target=(
            "vllm_ascend.attention.gdn:AscendGatedDeltaNetAttention._forward_core "
            "(prologue/early-return zero fill) and .forward "
            "(core_attn_out = torch.zeros -> shim) and "
            "vllm_ascend.models.qwen4_exp.qsa:AscendQSAImpl._dispatch_qsa "
            "(output.zero_() -> shim)"
        ),
        installer="tileinfer.bridge.qwen4_element_waste:install",
        disable_env="TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE",
        delete_when=(
            "delete_when: re-evaluate when that Python decision is moved into the whole-graph "
            "capture and the shape guard is dropped (then the zero can be baked with a capture-"
            "time num_actual_tokens; a padded graph replayed with a smaller actual would leave "
            "residual rows).  Detection: GDN ZerosLike back at 30/step, or gdn_tail_zeroed "
            "disagreeing with the real padding"
        ),
        evidence="docs/topics/step_ledger.md",
        notes=(
            "DEFAULT ON since the landing gate (step_ledger.md §5 落地记录); rollback "
            "TILEINFER_DISABLE_QWEN4_ELEMENT_WASTE=1 (wins over the enable var), and an explicit "
            "TILEINFER_QWEN4_ELEMENT_WASTE=0 also turns it off.  Removes the two zero-fills the "
            "per-call-site audit proved dead: 30 x aclnnInplaceZero [1,16,128] (GDN "
            "core-attention buffer) and 10 x aclnnInplaceZero [1,8,256] (QSA output).  GDN no "
            "longer decides at trace: forward allocates torch.empty and the split op's eager "
            "_forward_core zeroes every row the merge will not write (both early returns fill "
            "the whole buffer), so the decision sees live metadata.  Fail-closed: the empty "
            "allocation is gated on a proven _forward_core binding, else the vendor torch.zeros "
            "stays (gdn_zeros_kept / gdn_core_ok=false).  Device-time payload 76.10 us/step "
            "(40 kernels; A arm 40 x 1.90 us, raw/A_1211_204143 vs raw/B_1211_204743) = 0.0761 "
            "ms/step, device-time only: wall clock not measured (A/A noise 43 us, same order as "
            "the payload).  P7 fixed answers: 20/20 identical, delta acc 0.00 pp, "
            "content_sha256 b76a4536..."
        ),
    ),
    "qwen4_gbsa_compress_store": CompatHook(
        name="qwen4_gbsa_compress_store",
        capability="vllm_ascend.attention",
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
        capability="vllm_ascend.attention",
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
        capability="vllm_ascend.sample",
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
            #: ``""`` for a hook no region replaces; otherwise the capability whose claim
            #: shadows it (``contracts/capabilities.REGION_CAPABILITIES``).
            "capability": hook.capability,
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
    "qwen4_step_prep",
    "qwen4_meta_fuse",
    "qwen4_hc_combine",
    "qwen4_moe_down",
    "qwen4_gmm_kv",
    "qwen4_moe_init",
    "qwen4_moe_finalize",
    "qwen4_gbsa_compress",
    "qwen4_gbsa_store",
    "qwen4_gbsa_compress_store",
    "qwen4_gbsa_union",
    "moe_expert_hit",
    "moe_probe",
    "host_attr",
    # Read-only per-step host timeline (measurement only; enablement is the env var).
    "qwen4_step_timeline",
    # The GIL-starvation fix: its enablement is the env var, not a plan selection (the default
    # Qwen4 plan is all-vendor), so without this pass the switch would have no install path.
    "qwen4_shm_no_spin",
    # The two dead zero-fills of the c=1 decode step (A/B arm, default off).  Its enablement is
    # the env var, so without this pass the switch would have no install path at all.
    "qwen4_element_waste",
    # P1/P3 of the round-3 platform plan: both are default-off launch eliminations, so their
    # enablement is the env var and this pass is their only install path.
    "qwen4_indexer_bypass",
    "qwen4_compress_skip",
    "qwen4_sampler_topk",
)


def install_bringup_hooks(
    claims: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Install the env-gated bring-up hooks.  Returns ``{hook: {ok, installed, reason}}``.

    ``claims`` maps a *capability* or a *hook name* to the provider that owns it as part of a
    region (``bridge/install.py::_region_claims`` derives it from the plan; there is no
    process-level global, so two processes cannot disagree).  A claimed hook is **recorded but
    never installed**: its seam belongs to the region owner, and installing it as well is the
    double replacement the review called B-F2 - worse than a duplicate write, because the two
    installers overwrite the same attribute and the later ``uninstall`` restores a half-and-half
    seam.  The row says ``{"installed": False, "shadowed_by": <owner>}`` so a reader can tell
    "deliberately shadowed" from "asked for and broken".

    Never raises and never fails the plan install: these are off-by-default optimisations, so
    a hook that could not be installed must leave the vendor path running.  The self-report
    (``tileinfer.bridge.selfreport``) turns "env asked for it but it is not installed" into a
    WARNING, which is the signal this pass exists to provide.
    """
    claimed = dict(claims or {})
    report: Dict[str, Dict[str, Any]] = {}
    for name in BRINGUP_HOOKS:
        hook = HOOKS.get(name)
        owner = claimed.get(name) or (
            claimed.get(hook.capability) if hook is not None and hook.capability else ""
        )
        if owner:
            report[name] = {
                "ok": True,
                "installed": False,
                "disabled": False,
                "shadowed_by": str(owner),
                "reason": f"shadowed by region owner {owner}",
            }
            continue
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
