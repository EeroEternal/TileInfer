"""Vendor provider catalogue (data, not code).

vllm-ascend is the baseline on Ascend.  Its providers are recorded here with the same five
fields ours must carry, so the decision layer can compare them uniformly and so a gap report
can name the exact vendor implementation that is missing.

``measured_ratio`` is 1.0 by definition for the baseline: the A/B denominator is the vendor
implementation itself.  That is an identity, not a claim, and it is why a vendor provider is
allowed to be the default without a separate benchmark.
"""

from __future__ import annotations

from typing import Dict

from ..contracts.capabilities import Capability, ProviderSpec

#: The vendor platform owns sharding (TP/EP/DP/PP), so its implementations are declared
#: usable under every axis.  This is a statement about the platform, not a TileInfer claim:
#: when the vendor is selected, TileInfer installs nothing on the request path.
_VENDOR_PARALLEL = ("single", "tp", "ep", "dp", "pp")

VENDOR_PROVIDERS: Dict[Capability, ProviderSpec] = {
    Capability.ATTENTION_FULL: ProviderSpec(
        capability=Capability.ATTENTION_FULL,
        name="vllm_ascend.attention",
        impl="vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.ATTENTION_SLIDING: ProviderSpec(
        capability=Capability.ATTENTION_SLIDING,
        name="vllm_ascend.attention.swa",
        impl="vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence=(
            "baseline: the same Ascend attention backend serves the windowed layers "
            "(sparse_mode=4); stacks older than the cfb01b1c8 contiguity fix need the "
            "model-side value.contiguous() guard"
        ),
        delete_when="never - this is the baseline",
    ),
    Capability.ATTENTION_LINEAR: ProviderSpec(
        capability=Capability.ATTENTION_LINEAR,
        name="vllm_ascend.gdn",
        impl="vllm_ascend.ops.gdn_attn_builder.AscendGDNAttentionBackend",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.MOE_ROUTED: ProviderSpec(
        capability=Capability.MOE_ROUTED,
        name="vllm_ascend.fused_moe",
        impl="vllm_ascend.ops.fused_moe",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
        # vLLM/vllm-ascend's fused_moe handles gated experts only; Nemotron's relu2/no-mul
        # expert MLP is served by the OOT adapter, so for that model type the vendor does not
        # cover the capability and ``--policy vendor_first --allow-candidates`` must still be
        # able to select the candidate (tests/test_nemotron_offline.py::test_candidate_bringup_...).
        does_not_cover=({"model_type": "nemotron_h"},),
    ),
    Capability.NORM_RMS: ProviderSpec(
        capability=Capability.NORM_RMS,
        name="vllm_ascend.layernorm",
        impl="vllm_ascend.ops.layernorm",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.ROTARY: ProviderSpec(
        capability=Capability.ROTARY,
        name="vllm_ascend.rotary",
        impl="vllm_ascend.ops.rotary_embedding",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.SAMPLING_TOPK: ProviderSpec(
        capability=Capability.SAMPLING_TOPK,
        name="vllm_ascend.sample",
        impl="vllm_ascend.sample",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.STATE_LINEAR: ProviderSpec(
        capability=Capability.STATE_LINEAR,
        name="vllm_ascend.gdn_state",
        impl="vllm_ascend.ops.gdn",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        covers={"mixer": "gdn"},
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
    Capability.HC_MIX: ProviderSpec(
        capability=Capability.HC_MIX,
        name="vllm_ascend.text_gated_residual",
        impl="torch.ops.cann_ops_transformer.text_gated_residual",
        source="vendor",
        graphable=True,
        graph_safe=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence=(
            "baseline: 51 captured decode graphs / 12,500 decode hits / 0 fallbacks prove the "
            "operator is inside ACLGraph (design vllm034_task1.md §7)"
        ),
        delete_when="never - this is the baseline",
    ),
    Capability.HC_COMBINE: ProviderSpec(
        capability=Capability.HC_COMBINE,
        name="vllm_ascend.hc_combine_final",
        # Module path, not a ``"module:Class"`` locator: outside ``bridge/`` a locator string is
        # an engine import in disguise (``tests/test_layer_deps.py``), and the vendor class here
        # is reached by the bridge, never by a plan.
        impl="vllm_ascend.ops.triton.qwen4_exp.hc",
        source="vendor",
        graphable=True,
        graph_safe=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence=(
            "baseline: the operator is already inside ACLGraph (C3prof_B1 profile; the 124.26 us "
            "call there is the kernel this capability is about)"
        ),
        delete_when="never - this is the baseline",
    ),
    Capability.QUANT_VERIFY: ProviderSpec(
        capability=Capability.QUANT_VERIFY,
        name="vllm_ascend.quantization",
        impl="vllm_ascend.quantization",
        source="vendor",
        graphable=True,
        parallel=_VENDOR_PARALLEL,
        measured_ratio=1.0,
        evidence="baseline",
        delete_when="never - this is the baseline",
    ),
}

__all__ = ["VENDOR_PROVIDERS"]
