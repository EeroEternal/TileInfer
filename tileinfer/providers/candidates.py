"""Candidate declarations: providers with evidence but no target real-weight C1/C2 yet.

Data only - the implementations live under ``capability/``.  A candidate is keyed by its
capability and constrained by ``covers`` (every key is a manifest fact the decision actually
matches); it is never a selectable default until its evidence is upgraded.

The entries here are **candidates**, not defaults.  They exist because vllm-ascend has
no Mamba2 SSD/state implementation and its non-gated relu2 expert MLP is rejected at the
target shape.  A candidate may be selected by a plan (for a bring-up run) but is not
registered in ``resolve.decide.TILEINFER_PROVIDERS`` until real-weight C1/C2 evidence exists.

The implementations are pure torch and import no engine symbol.  Installation is done by
``tileinfer.bridge.impl_table`` (L5), never by this package.
"""

from __future__ import annotations

from ..contracts.capabilities import Capability, InstallAction, ProviderSpec

MAMBA2_STATE = ProviderSpec(
    capability=Capability.STATE_LINEAR,
    name="tileinfer.mamba2_state",
    impl="tileinfer.providers.capability.state.mamba2",
    source="tileinfer",
    graphable=True,
    covers={"mixer": "mamba2"},
    measured_ratio=None,
    evidence="m5-nemotron-mamba2-ops",
    delete_when="vllm-ascend ships Mamba2 SSD/state at the target shapes",
    notes=(
        "candidate, not a default: target-geometry CPU reference and dummy launch "
        "mechanics pass; real-weight C1/C2 and C3 graph capture are still pending"
    ),
    status="candidate",
    scope="global",
    install="impl_table",
    install_actions=(InstallAction("impl_bind", actor="tileinfer.bridge.impl_table:_install_mamba2"),),
    graph_safe=True,
    evidence_level="device-c3",
)

NEMOTRON_MOE = ProviderSpec(
    capability=Capability.MOE_ROUTED,
    name="tileinfer.nemotron_moe",
    impl="tileinfer.providers.capability.moe",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "nemotron_h"},
    measured_ratio=None,
    evidence="m5-nemotron-mamba2-ops",
    delete_when=(
        "vllm-ascend supports a non-gated relu2 expert MLP at the target shape"
    ),
    notes=(
        "candidate, not a default: the torch fused_experts path and the Ascend non-gated "
        "hook are implemented and CPU-tested; target real-weight C2 is pending.  The "
        "non-gated relu2 MLP (is_act_and_mul=False) is a model-family fact, recorded here "
        "rather than as an unmatchable cover key."
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(
        InstallAction("vendor_patch", hook="nemotron_non_gated_guard"),
        InstallAction("vendor_patch", hook="nemotron_ascend_non_gated_experts"),
        InstallAction("vendor_patch", hook="nemotron_shared_alias"),
    ),
    graph_safe=True,
    evidence_level="device-c3",
)

CANDIDATES = (MAMBA2_STATE, NEMOTRON_MOE)
PROVIDERS_BY_NAME = {provider.name: provider for provider in CANDIDATES}

__all__ = ["MAMBA2_STATE", "NEMOTRON_MOE", "CANDIDATES", "PROVIDERS_BY_NAME"]
