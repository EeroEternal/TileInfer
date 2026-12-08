"""Route-O provider catalogue: declarations only, no engine imports.

``resolve`` reads this table only for a declaration that ships its own model
implementation: the provider is consumed *inside* that model, not installed through the
vLLM operator table.  Keeping it out of ``TILEINFER_PROVIDERS`` is deliberate - that table
is the global default set, and a model-scoped implementation must not become a default for
an unrelated model.
"""

from __future__ import annotations

from typing import Dict

from ..contracts.capabilities import Capability, InstallAction, ProviderSpec

ROUTE_O_PROVIDERS: Dict[str, ProviderSpec] = {
    "tileinfer.short_conv": ProviderSpec(
        capability=Capability.STATE_LINEAR,
        name="tileinfer.short_conv",
        impl="tileinfer.providers.capability.state.short_conv:ShortConvState",
        source="tileinfer",
        graphable=True,
        covers={
            "mixer": "short_conv",
            "model_type": "lfm3",
            "state_kernel": [7],
        },
        parallel=("single",),
        measured_ratio=None,
        evidence="docs/notes/lfm3-adaptation.md",
        delete_when="vllm-ascend gains a short-conv state layer usable by LFM3",
        notes="torch causal conv1d; kernel=7, bf16, depthwise-causal layout; consumed inside the LFM3 out-of-tree model",
        status="default",
        scope="model",
        install="model_impl",
        install_actions=(InstallAction("model_call"),),
        graph_safe=True,
        evidence_level="device-c3",
    ),
    "tileinfer.qwen4_gbsa": ProviderSpec(
        capability=Capability.ATTENTION_FULL,
        name="tileinfer.qwen4_gbsa",
        impl="tileinfer.bridge.qwen4_gbsa:install",
        source="tileinfer",
        graphable=True,
        covers={
            "model_type": "qwen4",
        },
        parallel=("single",),
        measured_ratio=None,
        evidence=".work/qwen4/design/P2_IMPL.md#37;P2_graph_qsl.json (replay follows a rewritten qsl)",
        delete_when="vllm-ascend stops launching the QSA compress kernel on a row-sized grid",
        notes=(
            "GBSA items 2+3: compressed-grid G2 compress (grid rows -> ceil(rows/ratio)+num_reqs, "
            "vendor body verbatim) and the 4->2 store merge; fused-only gate, default off, "
            "env TILEINFER_QWEN4_GBSA_COMPRESS / _STORE"
        ),
        status="candidate",
        scope="model",
        install="model_impl",
        install_actions=(InstallAction("model_call"),),
        graph_safe=True,
        evidence_level="device-c3",
    ),
}

__all__ = ["ROUTE_O_PROVIDERS"]
