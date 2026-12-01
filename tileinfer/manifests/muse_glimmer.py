"""MuseGlimmer-30B — the first *vendor-absent* declaration.

The checkpoint is a 52-layer dense decoder with iRoPE attention: layers 3, 7, 11, ... 51
(every fourth) attend to the whole history and carry no rotary embedding; the other 39 layers
slide over a 2048-token window and use RoPE.  Layer 52 has an output gate on the attention
result, QK-norm over head_dim, and an untied lm_head.

Why this manifest exists: vLLM 0.23 has no architecture for the model and vllm-ascend has no
adaptation, so the vendor cannot serve it.  The two things the vendor lacks are declared here
as *our* obligation (``model_impl``) plus the parser for the checkpoint's private ATEM channel
format (``reasoning_parser_impl``); everything else — attention (including the window), KV
management, worker, graphs — stays with the vendor.

Fact source: ``/home/models/Muse-Glimmer-30B/config.json`` (text_config) and the weight index;
verified on the device (see ``docs/notes/muse-glimmer-v3-validation-20261117.md``).  The C2 sample is not
captured yet, so this declaration drives deployment but not numeric acceptance.
"""

from __future__ import annotations

from ..contracts.capabilities import Capability
from ..contracts.manifest import AttentionSpec, ModelManifest

#: Layers 3, 7, 11, ... 51 are full attention (NoPE); everything else slides.
FULL_ATTENTION_LAYERS = tuple(range(3, 52, 4))
SLIDING_LAYERS = tuple(i for i in range(52) if i not in FULL_ATTENTION_LAYERS)
LAYER_TYPES = tuple(
    "full_attention" if i in FULL_ATTENTION_LAYERS else "sliding_attention" for i in range(52)
)

MUSE_GLIMMER = ModelManifest(
    name="MuseGlimmer-30B",
    manifest_id="muse_glimmer",
    arch="MuseGlimmerForConditionalGeneration",
    model_type="muse_glimmer",
    num_layers=52,
    layer_types=LAYER_TYPES,
    attention=AttentionSpec(
        kind="irope",
        num_heads=32,
        num_kv_heads=2,
        head_dim=128,
        output_gate=True,
        rope="irope",
        sliding_window=2048,
        rope_disabled_layers=FULL_ATTENTION_LAYERS,
    ),
    linear=None,
    moe=None,
    quantization="none",
    kv={
        "layout": "block_first_fused_nhd",
        "stride_order": [1, 0, 2, 3, 4],
        "block_dim": 0,
        "mixed_specs": True,
    },
    required_capabilities=(
        Capability.ATTENTION_FULL.value,
        Capability.ATTENTION_SLIDING.value,
        Capability.NORM_RMS.value,
        Capability.ROTARY.value,
        Capability.SAMPLING_TOPK.value,
    ),
    benchmark={
        "api": "completion",
        "prompt": "The capital of France is",
        "max_tokens": 1,
        "temperature": 0.0,
        "top_logprobs": 5,
        "first_token": " Paris",
        "top5": [
            [" Paris", -1.096611],
            [" a", -2.162277],
            [" one", -2.813581],
            [" the", -2.838582],
            [" also", -3.233084],
        ],
        "tolerance": {
            "top1_logprob": 0.001,
            "top5_max_logprob": 0.1,
            "token_set": "exact",
        },
        "tolerance_tp": {
            # C2 is declared for TP=2 only.  TP=4 was measured on 2026-12-01: token set
            # exact, top-1 diff 4.18e-3, which is outside this tolerance.  TP=4 is therefore
            # C1/C3 only until a wider, separately justified tolerance is recorded.
            "verified_tp": [2],
            "top1_logprob": 0.002,
            "top5_max_logprob": 0.1,
            "token_set": "exact",
        },
        "reference": "tools/muse/c2_oracle.py",
        "measured": "2026-11-17, Ascend950PR bf16 vs float32 reference; top1 diff 3.7e-5, top5 max 0.059",
        # Absolute C4 gate for this vendor-absent model (no independent vendor arm exists).
        # Measured with tools/muse/perf_probe.py; see the validation note §4/§4.2.
        "c4_gate": {
            "single_stream_tpot_ms": 100,
            "ttft_8k_s": 3.0,
            "eight_way_tok_s": 100,
            "cold_start_s": 120,
            "measured_tp1": {
                "tpot_ms": 40.4,
                "ttft_8k_s": 1.26,
                "eight_way_tok_s": 175.4,
                "cold_start_s": 38,
            },
            "measured_tp2": {
                "tpot_ms": 24.0,
                "ttft_8k_s": 0.62,
                "eight_way_tok_s": 279.4,
                "cold_start_s": 75.2,
            },
        },
    },
    model_impl="tileinfer.bridge.models.muse_glimmer",
    parallel=("single", "tp"),
    reasoning_parser="atem",
    reasoning_parser_impl="tileinfer.bridge.parsers.atem:AtemReasoningParser",
    support={
        "text": "verified",
        "vision": "not_implemented",
        "mtp": "not_implemented",
        "quant": ["bf16"],
        "tp": ["1", "2"],
        "max_context_verified": 131072,
    },
    hooks=("muse_v_contiguous",),
    source="docs/notes/muse-glimmer-v3-validation-20261117.md",
)
