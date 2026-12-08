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

QWEN4_HC_MIX = ProviderSpec(
    capability=Capability.HC_MIX,
    name="tileinfer.qwen4_hc_mix",
    impl="tileinfer.bridge.qwen4_hc",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence="p1-qwen4-hc-mix",
    delete_when=(
        "vllm-ascend's TextGatedResidual reaches the same in-graph per-call cost at T<=8 "
        "and T>=3840"
    ),
    notes=(
        "candidate, not a default: the fused Triton kernel passes L1/L2/D and the sweep band "
        "is T<=T_MAX or T>=T_MIN; C4 (end-to-end) is still pending.  ``TILEINFER_DISABLE_"
        "QWEN4_HC_MIX=1`` or ``--policy vendor_first`` returns to the vendor operator, which is "
        "the saved original method object, so the fallback is bit-identical by construction"
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(InstallAction("vendor_patch", hook="qwen4_hc_mix"),),
    graph_safe=False,
    parallel=("single", "tp"),
    evidence_level="cpu",
)

QWEN4_MOE_DOWN = ProviderSpec(
    capability=Capability.MOE_DOWN,
    name="tileinfer.qwen4_moe_down",
    impl="tileinfer.bridge.qwen4_moe_down",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence="p3-qwen4-moe-down",
    delete_when=(
        "the vendor grouped-matmul drops its ~15.5 us decode floor at 8 grouped experts"
    ),
    notes=(
        "decode band only: the Triton down GMM with in-kernel counts decode is 11.389 us/call "
        "against 18.460 for the vendor at S=8 (same-window), and everything above the band "
        "delegates to the vendor inside the op body.  The band itself is "
        "``moe_down.BAND_MAIN_S`` - not restated here, so it cannot drift.  "
        "``TILEINFER_QWEN4_MOE_DOWN=1`` enables it; without the "
        "switch the method object is never replaced, so the fallback is bit-identical by "
        "construction"
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(InstallAction("vendor_patch", hook="qwen4_moe_down"),),
    graph_safe=True,
    parallel=("single", "tp"),
    evidence_level="cpu",
)

QWEN4_HC_COMBINE = ProviderSpec(
    capability=Capability.HC_COMBINE,
    name="tileinfer.qwen4_hc_combine",
    impl="tileinfer.bridge.qwen4_hc_combine",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence="p7-qwen4-hc-combine",
    delete_when=(
        "vllm-ascend's hc combine kernel stops launching one program per (row, stream, 1024-wide "
        "tile)"
    ),
    notes=(
        "candidate, not a default, and **off even when selected**: the Triton kernel is bitwise "
        "equal to the vendor's (torch.equal on 31,457,280 elements, 6 cases) and takes the single "
        "kernel from 114.1-117.9 us to 78.5-82.4 us at T=3840 (0.68-0.72x; cold-L2 0.80x), but "
        "the service-level A/B and the independent check are still pending, so instantiating it "
        "requires an explicit TILEINFER_QWEN4_HC_COMBINE=1.  Everything outside the kernel's own "
        "shape gate delegates to the vendor inside the op body, and "
        "TILEINFER_DISABLE_QWEN4_HC_COMBINE=1 never imports the vendor module at all.  Numbers "
        "and evidence: .work/qwen4/design/P7_IMPL.md"
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(InstallAction("vendor_patch", hook="qwen4_hc_combine"),),
    graph_safe=True,
    parallel=("single", "tp"),
    evidence_level="device-c1",
)

CANDIDATES = (MAMBA2_STATE, NEMOTRON_MOE, QWEN4_HC_MIX, QWEN4_MOE_DOWN, QWEN4_HC_COMBINE)
PROVIDERS_BY_NAME = {provider.name: provider for provider in CANDIDATES}

__all__ = ["MAMBA2_STATE", "NEMOTRON_MOE", "QWEN4_HC_MIX", "QWEN4_MOE_DOWN",
           "QWEN4_HC_COMBINE", "CANDIDATES", "PROVIDERS_BY_NAME"]
