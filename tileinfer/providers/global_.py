"""Global default providers, keyed by provider name.

Keyed by name rather than capability because a capability can have more than one validated
replacement (for example one per model family or attention head dimension).  The decision
filters by capability + ``covers`` and breaks ties by ``priority`` then name.  Candidates and
route-O providers are model-scoped and must not become defaults for unrelated declarations.
The dict is kept mutable because tests and bring-up tools register a temporary default to
exercise the decision layer.

What is in here today: ``tileinfer.qwen4_step_prep`` only.  It was a candidate until R103 ran
the pre-registered B2 device judgement (``docs/optimization-registry.md`` §1 row 8, §5), which
is the C4 gate of ``docs/extending.md`` §3.0: same machine, same window, both arms deployable,
6 pairs, all six the same sign, median **-210 us per decode step**, sign test p=0.0156 against
the pre-registered 200 us gate.  The entry keeps the vendor baseline (``providers/vendor.py``,
``vllm_ascend.qsa_step_prep``) so ``--policy vendor_first`` is still the A/B arm.
"""

from __future__ import annotations

from typing import Dict

from ..contracts.capabilities import Capability, InstallAction, ProviderSpec

QWEN4_STEP_PREP = ProviderSpec(
    capability=Capability.STEP_PREP_QSA,
    name="tileinfer.qwen4_step_prep",
    impl="tileinfer.bridge.qwen4_step_prep",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence=(
        "r103-qwen4-step-prep: same-process alternating A/B, 12 blocks / 6 pairs, concurrency 1, "
        "per-pair diffs [-211,-218,-209,-228,-206,-200] us/step, median -210, 6/6 same sign, "
        "sign test p=0.0156 -> PASS vs the pre-registered 200 us gate; bitwise 51/51 "
        "torch.equal (12 int32 slot_mapping, 4 shrink dual-dtype) against the vendor arm; "
        "device self-proof path_fused_calls=25071, path_vendor_calls=23365, "
        "toggle_switches=11, metadata_fallback_gate=0"
    ),
    delete_when=(
        "vllm-ascend stops overriding qsa_indexer.build_qsa_metadata with the Torch fallback "
        "(qsa.py:823) and _prepare_gbsa stops recomputing visible/counts once per layer"
    ),
    notes=(
        "default since R103 (was candidate while the B2 judge was unrun).  The fused path is the "
        "upstream Triton kernel with its three PDL intrinsics removed by transform_source "
        "(bitwise by construction, so the W gate is torch.equal over five metadata tensors, not "
        "an ULP bound), plus one transcribed kernel for the 9x-repeated visible/counts block in "
        "_prepare_gbsa; 213 -> 3 host launches per decode step.  Two seams are installed together "
        "and counted apart (TILEINFER_STEP_PREP_MANIFEST=1).  Enable switch "
        "TILEINFER_STEP_PREP_QSA is **on when unset** (0/false/no/off opts out); "
        "TILEINFER_DISABLE_QWEN4_STEP_PREP=1 is the rollback arm and imports nothing.  "
        "Default-on is model-scoped: on a non-qwen4 declaration the seams report not-applicable "
        "instead of warning.  health() reports installed-without-calls (FAILED) when the seam is "
        "bound but no metadata call arrives after NO_CALL_STEPS_MIN decode steps.  Numbers and "
        "evidence: .work/qwen4/design/R57_STEP_PREP_IMPL.md (implementation), R71/R72 (verify + "
        "fix), R103 (B2 judgement)."
    ),
    status="default",
    scope="global",
    install="impl_table",
    install_actions=(
        InstallAction("impl_bind", actor="tileinfer.bridge.impl_table:_install_step_prep"),
    ),
    graph_safe=True,
    parallel=("single", "tp"),
    evidence_level="device-c4",
)

GLOBAL_PROVIDERS: Dict[str, ProviderSpec] = {
    QWEN4_STEP_PREP.name: QWEN4_STEP_PREP,
}

__all__ = ["GLOBAL_PROVIDERS", "QWEN4_STEP_PREP"]
