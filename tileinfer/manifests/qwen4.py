"""Qwen4-35B-A3B - the in-service declaration for the Qwen4 stack.

Numbers below are *model facts* from the checkpoint's ``config.json`` (40 layers = 30 GDN
linear-attention + 10 full-attention, 16 Q / 2 KV heads at head_dim 256, 256 experts top-8,
GDN 16 K / 32 V heads at 128/128, conv width 4, bf16, no quantization).  Qwen4 adds the
Hyper-Connection entry mix (``hc_count=4`` residual streams, ``hc_lowrank=256``) on top of the
Qwen3.6 skeleton; it is declared as ``mix.hc`` with both a vendor baseline and a TileInfer
candidate (``tileinfer.providers.candidates.QWEN4_HC_MIX``), so ``vendor_first`` and
``TILEINFER_DISABLE_QWEN4_HC_MIX`` both return to the vendor operator bit for bit.

The model implementation itself is the vendor's (``vllm_ascend/models/qwen4_exp``), so
``model_impl``/``config_impl`` stay empty: TileInfer decides, it does not re-implement the
architecture.  What this declaration buys today is the startup contract - a plan built from
this checkpoint, a version gate that refuses a mismatched stack, and the seams that prove the
vendor path was the one that ran.

``step.prep.qsa`` joined ``required_capabilities`` in R103.  A capability can only be *selected
by a plan* if the declaration requires it (``resolve.decide`` iterates the required list), and
this deployment does require it: every decode step runs the QSA integer metadata chain, whoever
serves it.  Both sides now have a declaration - the vendor baseline
(``vllm_ascend.qsa_step_prep``) and the validated replacement
(``tileinfer.qwen4_step_prep``, default since the B2 PASS) - so ``vendor_first`` still plans the
unchanged vendor arm and only ``tileinfer_first`` plans the fused one.

``spec.mtp`` is the first **optional** capability (``optional_capabilities``, not
``required_capabilities``): the checkpoint ships the MTP head (31 tensors / 1.599 GiB,
``text_config.mtp_num_hidden_layers = 1``), so the service *can* draft with it, but it does not
*need* to - speculative decoding buys TPOT at the cost of TTFT and 536 MB of HBM, and its
output is U class.  Declaring it optional keeps a normal plan servable and off, while
``tileinfer plan build --opt-in spec.mtp`` (or ``TILEINFER_OPT_IN=spec.mtp`` for the start
script's rebuild) is the one expressible way to turn it on.  ``support["mtp"]`` stays
``not_verified`` because the freshness of that support statement is per-release; the evidence
lives on the provider declaration (``providers/candidates.py:QWEN4_MTP``).
"""

from __future__ import annotations

from ..contracts.capabilities import Capability
from ..contracts.manifest import AttentionSpec, LinearSpec, ModelManifest, MoESpec

LAYER_TYPES = tuple(
    "full_attention" if index % 4 == 3 else "linear_attention" for index in range(40)
)

QWEN4 = ModelManifest(
    name="Qwen4-35B-A3B",
    manifest_id="qwen4",
    arch="Qwen4MoeForConditionalGeneration",
    model_type="qwen4_moe",
    num_layers=40,
    layer_types=LAYER_TYPES,
    attention=AttentionSpec(
        kind="full",
        num_heads=16,
        num_kv_heads=2,
        head_dim=256,
        output_gate=True,
        rope="mrope_interleaved",
        partial_rotary_factor=0.25,
    ),
    linear=LinearSpec(
        kind="gdn",
        num_k_heads=16,
        num_v_heads=32,
        head_k_dim=128,
        head_v_dim=128,
        conv_kernel_dim=4,
        state_dtype="float32",
    ),
    moe=MoESpec(
        num_experts=256,
        top_k=8,
        intermediate_size=512,
        shared_experts=1,
        shared_intermediate_size=512,
    ),
    quantization="none",
    kv={
        "hybrid": True,
        "full_attention_layers": 10,
        "linear_attention_layers": 30,
        "engine_block_size": 2048,
        "note": "vllm-ascend owns the pool; the page size is recorded so a mismatch is visible "
        "before it becomes a slow path",
    },
    required_capabilities=tuple(
        cap.value
        for cap in (
            Capability.ATTENTION_FULL,
            Capability.ATTENTION_LINEAR,
            Capability.MOE_ROUTED,
            Capability.NORM_RMS,
            Capability.ROTARY,
            Capability.SAMPLING_TOPK,
            Capability.STATE_LINEAR,
            Capability.QUANT_VERIFY,
            Capability.HC_MIX,
            Capability.STEP_PREP_QSA,
        )
    ),
    #: Off unless the plan asks for it by name (``--opt-in spec.mtp``).  Not in
    #: ``required_capabilities``: a plan without speculative decoding must stay servable.
    #:
    #: ``region.qwen4_layer`` is the second optional entry and it is the **region anchor**
    #: (``contracts/capabilities.REGION_CAPABILITIES``): opting into it hands the whole decoder
    #: layer (MoE routed/init/finalize/down + hc mix/combine + QSA step prep, plus the four
    #: env-gated hooks with no capability name) to one provider instead of the operator seams.
    #: It is listed here - not in ``required_capabilities`` - for two reasons: a plan without it
    #: must stay servable, and the only way in must be an explicit opt-in (a region may never be
    #: picked up by ``--allow-candidates``; ``ProviderSpec.validate`` refuses the ``model_type``
    #: cover that path keys on).  Declaring it changes no plan id: the anchor is excluded from
    #: the manifest fingerprint (``contracts/manifest.py::fingerprint``) because the *selection*
    #: is the decision, and the shipped plan keeps hashing to ``9126628fda14f7e5``.
    optional_capabilities=(
        Capability.SPEC_MTP.value,
        Capability.REGION_QWEN4_LAYER.value,
    ),
    benchmark={
        # Recorded through /v1/completions with the vendor path only (2026-12-07,
        # temperature=0).  The checkpoint ships no chat template, so the chat endpoint cannot
        # be used; the frozen sample is the completion form for that reason.
        "api": "completion",
        "prompt": "The capital of France is",
        "max_tokens": 16,
        "temperature": 0.0,
        "top_logprobs": 5,
        "first_token": " Paris",
        "top5": [
            [" Paris", -1.161765],
            [" known", -2.411765],
            [" ______", -2.724265],
            [" __", -2.724265],
            [" ___", -3.161765],
        ],
        "recorded_at": "2026-12-07T14:55:00+08:00",
        "recorded_on": "Ascend950PR, CANN 9.3.0.P253, vllm-ascend 0.34.0rc1",
    },
    support={
        "text": "partial",
        "vision": "not_verified",
        "mtp": "not_verified",
        "quant": ["bf16"],
        "max_context_verified": 32768,
        "notes": "declaration added for the vLLM 0.34 bring-up; C1/C2 numbers are recorded in "
        ".work/qwen4/design/vllm034_task1.md",
    },
    source="/home/models/Qwen4-35B-A3B/config.json; docs/notes/op-coverage-qwen36.md",
)

QWEN4.validate()

__all__ = ["QWEN4", "LAYER_TYPES"]
