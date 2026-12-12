"""Candidate declarations: providers with evidence but no target real-weight C1/C2 yet.

Data only - the implementations live under ``capability/``.  A candidate is keyed by its
capability and constrained by ``covers`` (every key is a manifest fact the decision actually
matches); it is never a selectable default until its evidence is upgraded.

The entries here are **candidates**, not defaults.  They exist because vllm-ascend has
no Mamba2 SSD/state implementation and its non-gated relu2 expert MLP is rejected at the
target shape.  A candidate may be selected by a plan (for a bring-up run) but is not
registered in ``resolve.decide.TILEINFER_PROVIDERS`` until real-weight C1/C2 evidence exists.

One declaration has *graduated* out of this file: ``tileinfer.qwen4_step_prep`` moved to
``global_.py`` after R103's B2 device judgement passed (median -210 us/step, 6/6 same sign,
p=0.0156).  Nominating a candidate as a default is a data edit here plus a move, never a code
branch: ``status`` is what the decision reads.

``tileinfer.qwen4_mtp`` is a candidate of a different kind: its capability (``spec.mtp``) is
declared **optional** by the manifest, so neither the default policy nor ``--allow-candidates``
can select it.  The only way in is an explicit opt-in (``--opt-in spec.mtp`` /
``TILEINFER_OPT_IN``), which is why it can stay a candidate while still being selectable for a
normal (servable) plan.  ``status="candidate"`` is deliberate and permanent until the TTFT
budget question is answered; see its ``evidence``/``notes`` for the U-class numbers.

The implementations are pure torch and import no engine symbol.  Installation is done by
``tileinfer.bridge.impl_table`` (L5), never by this package.
"""

from __future__ import annotations

from typing import Sequence, Tuple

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
        "**Installed default-on at the bridge** (``_DEFAULT_ON = True``) even though the plan does not "
        "select it (status stays ``candidate``; the plan's ``plan_id`` must not move): the Triton "
        "kernel is bitwise equal to the "
        "vendor's (torch.equal on 31,457,280 elements, 6 cases) and takes the single kernel from "
        "114.1-117.9 us to 78.5-82.4 us at T=3840 (0.68-0.72x; cold-L2 0.80x), with the "
        "service-level A/B and the interleaved replication done.  ``TILEINFER_QWEN4_HC_COMBINE=0`` "
        "returns to the vendor path; everything outside the kernel's own shape gate delegates to "
        "the vendor inside the op body, and ``TILEINFER_DISABLE_QWEN4_HC_COMBINE=1`` never imports "
        "the vendor module at all.  Numbers and evidence: .work/qwen4/design/P7_IMPL.md, ledger #15"
    ),
    status="candidate",
    scope="global",
    install="vendor_hook",
    install_actions=(InstallAction("vendor_patch", hook="qwen4_hc_combine"),),
    graph_safe=True,
    parallel=("single", "tp"),
    evidence_level="device-c1",
)

QWEN4_META_FUSE = ProviderSpec(
    capability=Capability.STEP_PREP_QSA,
    name="tileinfer.qwen4_meta_fuse",
    impl="tileinfer.bridge.qwen4_meta_fuse",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence="docs/notes/qwen4-meta-fuse.md",
    delete_when=(
        "vllm-ascend looks up its per-step metadata cache before building the integer chain "
        "(_prepare_lightning / _prepare_gbsa), or the ten QSA layers stop sharing one signature"
    ),
    notes=(
        "candidate, not a default and **off even when declared**: A0 of the Qwen4 meta-fuse "
        "design moves the integer arithmetic of _prepare_lightning/_prepare_gbsa to *after* "
        "the existing per-step dedup lookup, so the nine layers that hit return before "
        "dispatching floor_divide/remainder/clamp_max/to/minimum (110 -> 11 launches per "
        "decode step).  Pure reordering on the same tensors: no new op, transfer or buffer, so "
        "the W gate is torch.equal on every output tensor of both methods.  Installation is the "
        "bring-up hook qwen4_meta_fuse (env TILEINFER_QWEN4_META_FUSE=1); "
        "TILEINFER_DISABLE_QWEN4_META_FUSE=1 never imports the vendor module.  Mutually "
        "exclusive with tileinfer.qwen4_step_prep seam 2, which owns the same _prepare_gbsa "
        "block.  Capability is step.prep.qsa rather than a new enum member: the closed-set pin "
        "(tests/test_v3_contracts.py) must not drift, and attention.full would turn this into a "
        "competitor of the attention provider in --allow-candidates bring-up plans, which is "
        "exactly the hazard the capability split exists to avoid.  Since R103 that neighbour is "
        "default-on, so arming this seam for an A/B needs TILEINFER_STEP_PREP_QSA=0 (or "
        "TILEINFER_DISABLE_QWEN4_STEP_PREP=1) in the same environment.  No device judgement yet "
        "(design docs/design/qwen4_meta_fuse.md §8 pending), hence status=candidate, "
        "evidence_level=cpu"
    ),
    status="candidate",
    scope="model",
    install="model_impl",
    graph_safe=True,
    parallel=("single", "tp"),
    evidence_level="cpu",
)

QWEN4_MTP = ProviderSpec(
    capability=Capability.SPEC_MTP,
    name="tileinfer.qwen4_mtp",
    impl="tileinfer.bridge.qwen4_mtp_compat",
    source="tileinfer",
    graphable=True,
    covers={"model_type": "qwen4_moe"},
    measured_ratio=None,
    evidence=(
        "docs/notes/mtp-trial.md + docs/notes/mtp-quality.md (same-window, TP=2, c=1, "
        "ISL 64 / OSL 64, 32 requests, method=mtp num_speculative_tokens=1, real weights): "
        "TPOT 10.29 -> 6.72 ms (-34.7%), output 92.8 -> 133.7 tok/s, acceptance 94-100%; "
        "cost TTFT 36 -> 51 ms at ISL 64 (+67% at ISL 2048) and HBM +536 MB (n=1); "
        "quality: fixed-corpus dPPL 0.0000% (10220 positions, same token sequence), paired "
        "decode-path dPPL ~0.29%, 7/8 prompts diverge from greedy only at near-ties "
        "(top1-top2 gap median 0.125 logprob) and reconverge within 17-56 tokens, while pure "
        "target itself diverges 11/16 on c=1 vs c=8"
    ),
    delete_when=(
        "vLLM's MTP draft selection accepts model_type=qwen4_moe (or the checkpoint ships as "
        "qwen4_exp) and vllm-ascend's AscendQwen4ExpMTP finalises its own padded shard, so "
        "bridge/qwen4_mtp_compat.py has nothing left to rewrite; the plan-driven "
        "speculative_config injection stays, it is the interface rather than the workaround"
    ),
    notes=(
        "**optional capability, U class, default off.**  It is declared under "
        "`spec.mtp` in `optional_capabilities`, never in `required_capabilities`: a normal "
        "plan is servable *without* speculative decoding, and the feature enters a plan only "
        "through an explicit `--opt-in spec.mtp` (or TILEINFER_OPT_IN=spec.mtp for the start "
        "script's rebuild), never through --allow-candidates.  When the plan selects it, "
        "`bridge.autostart` injects `speculative_config = {\"method\": \"mtp\", "
        "\"num_speculative_tokens\": 1}` into EngineArgs.create_model_config *before* "
        "`unsupported_startup_reason()` runs (the guard already admits method=mtp with no "
        "external draft, and that order must not regress); an operator's own "
        "--speculative-config is never overwritten.  n=1 is the measured arm; n=2 measured "
        "only 7.7% faster with +1812 MB HBM and 89% acceptance, so it is not the default.  "
        "U class rather than W: output is not bitwise (no torch.equal to hold), the gate is the "
        "quantified dPPL above plus a one-line rollback, TILEINFER_DISABLE_QWEN4_MTP_COMPAT=1, "
        "which is also honoured when the plan selects the capability (the injection is skipped "
        "and the vendor path runs).  status stays `candidate` even though TPOT evidence is "
        "strong, because the TTFT cost is real and the output is U class: promotion to "
        "`default` needs a decision about the TTFT budget, not more TPOT data"
    ),
    status="candidate",
    scope="global",
    install="impl_table",
    install_actions=(
        InstallAction("impl_bind", actor="tileinfer.bridge.impl_table:_install_spec_mtp"),
    ),
    graph_safe=False,
    parallel=("single", "tp"),
    evidence_level="device-c3",
    u_class=True,
)

CANDIDATES = (MAMBA2_STATE, NEMOTRON_MOE, QWEN4_HC_MIX, QWEN4_MOE_DOWN, QWEN4_HC_COMBINE,
              QWEN4_META_FUSE, QWEN4_MTP)
PROVIDERS_BY_NAME = {provider.name: provider for provider in CANDIDATES}


def region_candidates(providers: Sequence[ProviderSpec] = CANDIDATES) -> Tuple[ProviderSpec, ...]:
    """The declarations that own a whole region (``ProviderSpec.region`` non-empty)."""
    return tuple(p for p in providers if getattr(p, "region", ""))


def validate_region_candidates(providers: Sequence[ProviderSpec] = CANDIDATES) -> None:
    """A region declaration is candidate-only and can only enter a plan by explicit opt-in.

    ``ProviderSpec.validate`` already refuses a region candidate that carries a ``model_type``
    cover; this is the table-level half of the same rule and it is stated once here so a second
    check cannot drift from it.  Three requirements:

    * **No ``model_type`` cover.**  That is the key ``resolve.decide`` uses to let
      ``--allow-candidates`` override the vendor row, and ``start_qwen4.sh`` always passes that
      flag - so a region declared with it would be selected on every start and the shipped plan
      id would change without anyone opting in (review §2.3 / R1);
    * **``status="candidate"``.**  ``default`` would be selected by ``tileinfer_first`` with no
      opt-in at all;
    * **``delete_when`` is mandatory.**  A region is the largest thing this repository can take
      over; a declaration without the condition under which it disappears is permanent debt
      (``docs/development-rules.md`` §6).

    No region is declared today - the first one needs the model-path implementation, which is
    deliberately not part of this change - so the module-level call below is a no-op that still
    documents and enforces the shape the first declaration must have.
    """
    for provider in region_candidates(providers):
        if "model_type" in provider.covers:
            raise ValueError(
                f"region provider {provider.name!r} declares a model_type cover; a region may "
                "only be selected through an explicit opt-in (--opt-in / TILEINFER_OPT_IN), "
                "never by the --allow-candidates override path"
            )
        if provider.status != "candidate":
            raise ValueError(
                f"region provider {provider.name!r} must stay status='candidate' until its "
                f"evidence is promoted; got {provider.status!r}"
            )
        if not provider.delete_when:
            raise ValueError(
                f"region provider {provider.name!r} has no delete_when; a region without a "
                "retirement condition is permanent"
            )


validate_region_candidates()

__all__ = ["MAMBA2_STATE", "NEMOTRON_MOE", "QWEN4_HC_MIX", "QWEN4_MOE_DOWN",
           "QWEN4_HC_COMBINE", "QWEN4_META_FUSE", "QWEN4_MTP", "CANDIDATES",
           "PROVIDERS_BY_NAME", "region_candidates", "validate_region_candidates"]
