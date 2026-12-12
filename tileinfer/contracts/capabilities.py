"""The capability contracts, plus the Mamba2 sub-contract.

The ``Capability`` values stay closed (the decision layer and its tests depend on that); the
tenth, ``mix.hc``, is Qwen4's fused Hyper-Connection entry mix and carries both a vendor and a
TileInfer provider, and the fourteenth, ``hc.combine``, is the same model's final-injection
write-back (P7, opt-in, bitwise) (``docs/acceptance.md`` §5: a capability with only one provider and no
replacement is abstraction tax).  The sixteenth, ``spec.mtp``, is the first **optional**
capability: a manifest lists it in ``optional_capabilities`` rather than
``required_capabilities``, so a plan is servable without it and an explicit opt-in
(``tileinfer plan build --opt-in spec.mtp``) is what puts it in a plan.  ``Mamba2Contract`` is
a sub-contract selected through ``state.linear``; it is not a
ninth capability, so adding it does not change plan routing.

Why protocols and not base classes
----------------------------------
The decision layer only needs to know *what a capability looks like* so it can match a
manifest against the environment.  It must never need an implementation object, because it
runs at deploy time on a machine that may have no engine and no device.  ``typing.Protocol``
gives us that structural contract without an import edge from the contract to any provider.

The signatures below are the vocabulary.  A provider is allowed to add keyword arguments;
it is not allowed to change the meaning of the ones listed here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable


class Capability(str, Enum):
    """The closed set of capabilities a model declaration may require."""

    ATTENTION_FULL = "attention.full"
    ATTENTION_SLIDING = "attention.sliding"
    ATTENTION_LINEAR = "attention.linear"
    MOE_ROUTED = "moe.routed"
    NORM_RMS = "norm.rms"
    ROTARY = "rotary"
    SAMPLING_TOPK = "sampling.topk"
    STATE_LINEAR = "state.linear"
    QUANT_VERIFY = "quant.verify"
    #: Qwen4's Hyper-Connection entry mix, a single fused op (not a norm: ``norm.rms`` owns the
    #: grouped RMSNorm itself).  Added as a tenth capability because hanging the provider off a
    #: capability it does not implement would create a second selection for that capability and
    #: make ``--policy vendor_first`` switch an unrelated operator off with it.
    HC_MIX = "mix.hc"
    #: Qwen4's MoE **down** projection at decode, replaced per call (P3).  A separate capability
    #: for the same reason as ``HC_MIX``: hanging it off ``moe.routed`` would make
    #: ``--policy vendor_first`` switch the whole routed-MoE path off with it, and would give
    #: ``moe.routed`` two competing providers.
    MOE_DOWN = "moe.down"
    #: Qwen4's ``MoeInitRoutingV3`` at decode (P4i): the routed-token permutation that produces
    #: ``sorted_hidden_states`` / ``expanded_row_idx`` / ``expert_tokens_count``.  A separate
    #: capability for the same two reasons as ``MOE_DOWN`` -- hanging it off ``moe.routed`` would
    #: make ``--policy vendor_first`` switch the whole routed-MoE path off with it, and would give
    #: ``moe.routed`` a second competing provider -- and one more: ``init`` and the *finalize*
    #: half (next round) are independent (the grouped GEMM sits between them), so they must be
    #: installable and retirable one at a time.
    MOE_INIT = "moe.init"
    #: Qwen4's ``MoeFinalizeRoutingV2`` at decode (P4f): the gather-and-combine half that turns
    #: ``(T*K, H)`` expert rows back into ``(T, H)``.  A separate capability for the same reasons
    #: as ``MOE_INIT``, plus the one that matters most here: the grouped GEMM sits between the two
    #: halves, so ``init`` and ``finalize`` must be installable, measurable and retirable one at a
    #: time (``moe.init``'s bitwise claim does not say anything about the vendor's fp32 addition
    #: order in ``finalize``, which is the entire risk of this one).
    MOE_FINALIZE = "moe.finalize"
    #: Qwen4's ``HC.combine`` (P7): the *final* injection write-back
    #: ``out = residual + injection * block_output``, one elementwise blend over the whole
    #: ``[rows, HC*H]`` activation.  A separate capability for the same two reasons as ``HC_MIX``
    #: -- hanging it off ``mix.hc`` would make ``--policy vendor_first`` switch the entry mix off
    #: together with it, and would give ``mix.hc`` two competing providers -- plus one of its own:
    #: the two operators sit at different points of a layer (``combine`` folds the *previous*
    #: block's output in, ``mix`` produces the next one), so they must be installable, measurable
    #: and retirable one at a time.  Its acceptance criterion is ``torch.equal``, not an ULP
    #: bound, which is a different evidence class from ``mix.hc``'s L1/L2 gates.
    HC_COMBINE = "hc.combine"
    #: Qwen4's QSA **step-prep integer chain** (R57): the per-step, out-of-graph, pure-integer
    #: metadata that ``qsa_indexer.build_qsa_metadata`` and ``input_adapter._prepare_gbsa``
    #: produce -- 219 host launches per decode step in 4 runs, none of it attention arithmetic.
    #: A separate capability for the same two reasons as ``HC_MIX`` -- hanging it off
    #: ``attention.full`` would make ``--policy vendor_first`` switch an unrelated operator off
    #: with it, and would give ``attention.full`` two competing providers -- plus one of its own:
    #: this runs **once per step, outside the captured forward**, so it is the only capability
    #: whose cost is pure host dispatch and whose acceptance criterion is a per-step ``torch.equal``
    #: over five metadata tensors rather than anything on the critical path.
    STEP_PREP_QSA = "step.prep.qsa"
    #: Qwen4's **MTP speculative decoding** (``mtp.*``: 31 tensors / 1.599 GiB inside the served
    #: checkpoint).  A separate capability for the same reason as ``HC_MIX``, plus the one that
    #: decides its shape: it is the first **optional** capability.  Every other capability in
    #: this enum is *required* - a plan without it is unservable.  Speculative decoding is a
    #: performance feature with a real cost (TTFT 36 -> 51 ms at ISL 64; +67% at ISL 2048;
    #: HBM +536 MB) and a U-class output (not bitwise: 7/8 prompts diverge at near-ties of
    #: top1-top2 = 0.125, 7/7 reconverge within 17-56 tokens), so "the model does not need it"
    #: must not make a plan unservable, and "the operator wants it" must be expressible in the
    #: plan instead of an ``EXTRA_VLLM_ARGS`` string.  See ``ModelManifest.optional_capabilities``
    #: and ``resolve.decide``'s opt-in path.  It has no vendor baseline: vLLM 0.34 cannot build
    #: the draft for this checkpoint without the bridge shim (``bridge/qwen4_mtp_compat.py``),
    #: so this is the gap-fill origin, not the performance-replacement one.
    SPEC_MTP = "spec.mtp"
    #: **Region anchor** (see ``REGION_CAPABILITIES`` below): the row a plan carries when an
    #: operator selects Qwen4's whole decoder-layer path instead of the operator-level seams it
    #: contains.  A region is not an operator capability - it *owns* a set of them - and this
    #: member exists so "select the region" reuses the existing optional-capability mechanism
    #: (``optional_capabilities`` + ``--opt-in``) instead of inventing a second selection path.
    #: It is deliberately not one of the capabilities its region covers, so an owner row can
    #: never cover itself; ``ProviderSpec.validate`` rejects that shape.
    REGION_QWEN4_LAYER = "region.qwen4_layer"


#: Stable iteration order; used by the plan writer so two runs produce identical files.
CAPABILITIES: Tuple[Capability, ...] = (
    Capability.ATTENTION_FULL,
    Capability.ATTENTION_SLIDING,
    Capability.ATTENTION_LINEAR,
    Capability.MOE_ROUTED,
    Capability.NORM_RMS,
    Capability.ROTARY,
    Capability.SAMPLING_TOPK,
    Capability.STATE_LINEAR,
    Capability.QUANT_VERIFY,
    Capability.HC_MIX,
    Capability.MOE_DOWN,
    Capability.MOE_INIT,
    Capability.MOE_FINALIZE,
    Capability.HC_COMBINE,
    Capability.STEP_PREP_QSA,
    Capability.SPEC_MTP,
    Capability.REGION_QWEN4_LAYER,
)

#: Closed vocabulary for ``ProviderSpec.parallel``.  ``single`` means every parallel axis is
#: 1; ``tp``/``ep``/``dp``/``pp`` mean "correct when that axis is larger than 1".  A provider
#: that runs both single-card and under TP declares ``("single", "tp")``; one that has only
#: been validated single-card declares ``("single",)`` and is refused under any sharding.  This
#: is data, not a new access point: adding a parallel dimension must never grow the mechanism
#: budget.
PARALLEL_MODES: Tuple[str, ...] = ("single", "tp", "ep", "dp", "pp")


def normalize_parallel(axes: Sequence[str]) -> Tuple[str, ...]:
    """Validate and de-duplicate a parallel declaration (order preserved)."""
    values = tuple(dict.fromkeys(str(axis) for axis in axes))
    if not values:
        raise ValueError("parallel must name at least one mode")
    unknown = sorted(set(values) - set(PARALLEL_MODES))
    if unknown:
        raise ValueError(
            f"unknown parallel modes {unknown}; known: {list(PARALLEL_MODES)}"
        )
    return values


def parallel_supports(supported: Sequence[str], required: Sequence[str]) -> bool:
    """Whether ``supported`` covers every axis in ``required`` (empty means single-card)."""
    needed = set(required) or {"single"}
    return needed <= set(supported)


@runtime_checkable
class AttentionContract(Protocol):
    """Full attention over a paged KV cache (prefill and decode)."""

    def plan(self, metadata: Any, **kwargs: Any) -> Any:
        """Turn pure batch metadata into a plan; no device allocation happens here."""

    def run(self, plan: Any, *args: Any, **kwargs: Any) -> Any:
        """Execute a plan built by :meth:`plan` against the engine's KV cache."""


@runtime_checkable
class LinearAttentionContract(Protocol):
    """Linear attention (GDN): a chunked prefill form and a recurrent decode form."""

    def chunk(self, q: Any, k: Any, v: Any, g: Any, beta: Any, **kwargs: Any) -> Any:
        """Chunked (prefill) form; returns the layer output and the new state."""

    def recurrent(self, q: Any, k: Any, v: Any, g: Any, beta: Any, state: Any, **kwargs: Any) -> Any:
        """Single-step (decode) form; updates ``state`` in place."""


@runtime_checkable
class MoEContract(Protocol):
    """Routed experts: routing, permutation and the expert matmuls."""

    def routed(self, hidden_states: Any, router_logits: Any, **kwargs: Any) -> Any:
        """Return the routed-expert contribution for a batch of tokens."""


@runtime_checkable
class NormContract(Protocol):
    """RMSNorm, standalone and fused with the residual add."""

    def rms_norm(self, x: Any, weight: Any, eps: float, **kwargs: Any) -> Any:
        """Normalise ``x`` in place-free fashion and return the result."""


@runtime_checkable
class RotaryContract(Protocol):
    """Rotary position embedding, including the interleaved MRoPE variant."""

    def apply(self, positions: Any, q: Any, k: Any, **kwargs: Any) -> Any:
        """Rotate ``q``/``k`` at ``positions`` and return them in the engine's layout."""


@runtime_checkable
class StateContract(Protocol):
    """The recurrent state of a linear-attention layer (conv + ssm)."""

    def state_shape(self, spec: Any) -> Any:
        """Return the shapes the engine must allocate for this layer's state."""

    def update(self, state: Any, *args: Any, **kwargs: Any) -> Any:
        """Advance the state by one step and return it."""


@runtime_checkable
class Mamba2Contract(Protocol):
    """Mamba2 mixer compute, a sub-contract of ``state.linear``.

    Kept separate from :class:`LinearAttentionContract` (GDN's q/k/v/g/beta) because the
    two have different math and state shapes.  The decision layer still selects this through
    the existing ``state.linear`` capability; the provider's ``covers`` map declares
    ``{"mixer": "mamba2"}`` so a GDN implementation cannot be mistaken for it.
    """

    def forward(self, hidden_states: Any, mup_vector: Any | None = None) -> Any:
        """Run the conv/SSM/gated-norm/out-proj path for this mixer."""

    def state_shape(self, spec: Any) -> Any:
        """Return the shapes the engine must allocate for conv + SSM state."""


@runtime_checkable
class QuantConfigContract(Protocol):
    """What a provider must be able to answer about a checkpoint's quantization."""

    def verify(self, quant_config: Any) -> bool:
        """Return whether this provider can execute the given quantization scheme."""


# The quant contract is named ``QuantContract`` in the public surface; keep the protocol
# name readable in isolation while exporting the shorter alias.
QuantContract = QuantConfigContract


@dataclass(frozen=True)
class InstallAction:
    """One declared side effect of installing a provider."""

    kind: str  # impl_bind | vendor_patch | model_call
    actor: str = ""
    hook: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {"kind": self.kind, "actor": self.actor, "hook": self.hook}


#: Closed vocabulary for ``ProviderSpec.covers``.  Every key here is a fact the manifest
#: actually carries and every key is interpreted by the decision; there is no second class
#: of "evidence metadata" that a provider might mistake for a constraint.  A typo is rejected
#: at declaration time, and a fact the manifest does not carry fails the match closed.
#:
#: Shape/provider families use the same vocabulary so a performance replacement can be
#: constrained without hard-coding model names in the implementation.
ROUTING_COVER_KEYS = frozenset(
    {
        "mixer",
        "model_type",
        "head_dim",
        "num_heads",
        "num_kv_heads",
        "linear_head_k_dim",
        "linear_head_v_dim",
        "linear_num_v_heads",
        "state_kernel",
        "mamba_conv_kernel",
        "moe_num_experts",
        "moe_top_k",
    }
)
#: One vocabulary: anything accepted here must be matched by ``resolve.decide._covers``.
COVER_KEYS = ROUTING_COVER_KEYS


#: The region vocabulary: **the single data source** for "what a region takes over".
#:
#: A *region* is a coarse ownership unit: one provider re-implements a whole model path
#: segment (``docs/project-structure.md`` §2.1, ``docs/development-rules.md`` §0.1), so the
#: operator-level capabilities and env-gated hooks inside that segment must give way or the
#: same weights get two implementations ("double replacement").  Two facts per region:
#:
#: * ``REGION_CAPABILITIES``: the operator capabilities the region owns.  Every one of them
#:   must be recorded in a plan as a *suppressed* row (``Selection.covered_by`` set) - never
#:   renamed and never installed - because the plan is the only artefact the bridge reads
#:   (``tileinfer/contracts/plan.py::Plan.validate`` is where the mutual exclusion lives, so
#:   it applies to ``decide``, ``write`` and ``from_dict`` alike).
#: * ``REGION_HOOKS``: the compat hooks the region also shadows.  These are exactly the hooks
#:   that have **no capability name** of their own (signature adapters, gated metadata chains),
#:   so a ``Capability`` cannot express them; a hook that *does* have a capability is shadowed
#:   through ``CompatHook.capability`` + the capability claim instead of being listed twice.
#:
#: Both are closed: ``ProviderSpec.validate`` rejects an unknown region id at declaration time,
#: and the declaration is data, not a new installer or a second registry.
REGION_CAPABILITIES: Mapping[str, Tuple[Capability, ...]] = {
    # Qwen4's decoder layer: the routed-MoE block (routed + init/finalize/down), the
    # Hyper-Connection entry mix / final injection, and the QSA step-prep integer chain.
    # Exactly the seven capabilities ``.work``'s layer inventory found inside one layer; the
    # attention capabilities are *not* here because the layer delegates them (it owns the
    # block's arithmetic, not attention), so selecting the region must not switch them off.
    "qwen4_layer": (
        Capability.MOE_ROUTED,
        Capability.MOE_INIT,
        Capability.MOE_FINALIZE,
        Capability.MOE_DOWN,
        Capability.HC_MIX,
        Capability.HC_COMBINE,
        Capability.STEP_PREP_QSA,
    ),
}

#: Hooks a region shadows, by hook name.  Only hooks without a capability name appear here:
#: ``qwen4_meta_fuse`` (the other owner of the QSA metadata arithmetic), the two GBSA
#: compress/store patches (same integer chain, different call site) and ``qwen4_cann_sig``
#: (the signature adapter every call needs).  A hook that implements a capability is shadowed
#: through that capability's claim, so it must not be repeated here.
REGION_HOOKS: Mapping[str, Tuple[str, ...]] = {
    "qwen4_layer": (
        "qwen4_cann_sig",
        "qwen4_meta_fuse",
        "qwen4_gbsa_compress",
        "qwen4_gbsa_store",
    ),
}

#: Region id -> the capability the region's own plan row carries.  Kept separate from
#: ``REGION_CAPABILITIES`` because the anchor is an *identity* of the region (it is what a plan
#: selects) while the covered set is *policy*; ``Plan.validate`` reads the first to find the
#: second, and it is in this module because ``contracts/`` may not import ``providers/``.
REGION_CAPABILITY: Mapping[str, Capability] = {
    "qwen4_layer": Capability.REGION_QWEN4_LAYER,
}

#: Every anchor capability value; a provider that names one of these must declare ``region``.
REGION_ANCHORS: Tuple[str, ...] = tuple(cap.value for cap in REGION_CAPABILITY.values())


def region_for_capability(capability: str) -> str:
    """The region id whose *anchor* capability is ``capability``, or ``""``.

    ``""`` means "an operator capability": it can be covered by a region, but it is not one.
    A closed lookup, not a string heuristic, so a typo cannot select a region.
    """
    for region, anchor in REGION_CAPABILITY.items():
        if anchor.value == capability:
            return region
    return ""


def region_covered_capabilities(region: str) -> Tuple[Capability, ...]:
    """The operator capabilities a region owns (empty for an unknown id)."""
    return REGION_CAPABILITIES.get(region, ())


def region_shadowed_hooks(region: str) -> Tuple[str, ...]:
    """The hooks without a capability name that a region owns (empty for an unknown id)."""
    return REGION_HOOKS.get(region, ())


@dataclass(frozen=True)
class ProviderSpec:
    """A provider's declaration (L4).  Five fields are mandatory by project rule.

    A provider has two legitimate origins (``docs/extending.md`` §3.0): it fills a capability
    the vendor cannot serve, or it replaces a working vendor implementation with a faster one
    that passed the same-window end-to-end A/B gate.  The second kind is the performance goal
    and is preferred by the default ``tileinfer_first`` policy once it is ``default``; while
    it is still being measured it stays ``candidate`` and never enters a normal plan.

    ``covers`` is symbolic on purpose: a provider says which manifest facts it handles
    (``{"mixer": "mamba2", "head_dim": 128}``), never a concrete tensor.  Every key is both
    accepted and matched (``resolve.decide._covers``); a fact the manifest does not carry
    fails the match closed, so a shape-specific provider cannot leak into an unrelated model.
    ``measured_ratio``
    is the speed ratio against the arm this provider replaces - the vendor path, or the
    vendor's own fallback - and it only exists when that arm runs at all.  When the vendor
    cannot deploy the capability there is nothing to divide by: ``measured_ratio`` stays
    ``None`` and ``evidence`` carries the absolute numbers plus the reference-implementation
    agreement instead.  Evidence is mandatory either way; a provider without one is a
    candidate, never a default.

    ``source`` still accepts ``vendor`` because the same shape describes the vendor entries
    in the plan table (``providers/vendor.py``); those are *selections*, not providers in
    ``providers/``.
    """

    capability: Capability
    name: str
    impl: str
    source: str  # vendor | tileinfer | vendored | reference
    graphable: bool
    covers: Mapping[str, Any] = field(default_factory=dict)
    #: Facts under which this provider is known **not** to implement the capability, even
    #: though it advertises it.  Only the vendor baseline uses this (a replacement expresses
    #: its scope positively through ``covers``): ``vllm_ascend.fused_moe`` advertises
    #: ``moe.routed`` but has no non-gated relu2 expert MLP, so for a ``nemotron_h`` manifest
    #: the vendor does not actually cover the capability and a candidate may take its place
    #: even under ``--policy vendor_first``.  Empty means "covers everything it advertises".
    does_not_cover: Tuple[Mapping[str, Any], ...] = ()
    parallel: Tuple[str, ...] = ("single",)
    #: Deterministic tie-break when several global defaults for the same capability match.
    #: Higher wins; equal priorities fall back to the provider name.  Disjoint ``covers``
    #: normally make this irrelevant, but it keeps selection stable when two replacements
    #: overlap during a rollout.
    priority: int = 0
    measured_ratio: Optional[float] = None
    evidence: str = ""
    delete_when: str = ""
    notes: str = ""
    #: Selection lifecycle.  ``candidate`` may only enter a plan through an explicit
    #: bring-up (``allow_candidates``) and keeps the plan unservable; ``default`` is eligible
    #: for normal selection under either policy.
    status: str = "default"
    #: Where the declaration applies.  ``global`` is the aspect/state provider table;
    #: ``model`` only applies when the declaration ships a ``model_impl`` and consumes the
    #: provider inside that model (LFM3 short-conv).
    scope: str = "global"
    #: How the bridge installs it: an operator-table entry, a provider consumed by our model
    #: implementation, or a vendor hook (platform guard / monkeypatch).
    install: str = "impl_table"
    #: Optional legacy single binder.  Prefer ``install_actions`` for new providers.
    install_actor: str = ""
    #: Declared side effects.  A provider may bind an operator, install one or more vendor
    #: patches, and/or be consumed directly by the model implementation.
    install_actions: Tuple[InstallAction, ...] = ()
    #: Measured under ACL graph capture (replay, no host sync, no fallback), not merely
    #: "this implementation is graph-shaped".
    graph_safe: bool = False
    #: Machine-readable evidence maturity, independent of the free-form ``evidence`` path.
    evidence_level: str = "declared"
    #: **U class**: the implementation is a performance feature whose output is *not* bitwise
    #: equal to the baseline it replaces.  ``False`` (the default) is the W class: the admission
    #: gate is ``torch.equal``/ULP, and a difference is a defect.  A U-class provider is held to
    #: a *quantified* criterion instead (for ``spec.mtp``: ΔPPL 0.0000% on a fixed corpus,
    #: paired decode ΔPPL ~0.29%, divergence only at near-ties), and it may never be
    #: ``status="default"`` without that number in ``evidence``: "same text" is not available
    #: as a gate, so the operator has to be able to see the difference and roll back
    #: (``TILEINFER_DISABLE_QWEN4_MTP_COMPAT=1``).  This is data, not a new mechanism: the
    #: decision layer still only reads ``status``, and a U-class declaration with
    #: ``status="candidate"`` cannot enter a normal plan (``docs/accuracy.md`` §7, registry §1).
    u_class: bool = False
    #: Region this provider owns (``REGION_CAPABILITIES``), or ``""`` for an ordinary
    #: operator-level provider.  A non-empty value means "this provider takes over the whole
    #: segment": the covered capabilities must be recorded as suppressed rows and their
    #: operator providers/hooks must not be installed.  The covered set is **derived** from
    #: this id (never declared twice), and ``validate`` rejects an unknown id, a capability
    #: that belongs to the region it claims (self-reference), and a candidate that uses a
    #: ``model_type`` cover - the last one because that is the ``--allow-candidates`` override
    #: path, and a region may only ever be selected by an explicit opt-in.
    region: str = ""

    def __post_init__(self) -> None:
        # A provider declaration is static data.  Validate at construction so a typo fails
        # when the module is imported, not the first time a decision happens to touch it
        # (``validate`` was previously only called by hand, i.e. never - see status doc).
        self.validate()

    def validate(self) -> None:
        unknown_covers = sorted(set(self.covers) - COVER_KEYS)
        if unknown_covers:
            raise ValueError(
                f"provider {self.name!r} uses unknown cover keys {unknown_covers}; "
                f"allowed: {sorted(COVER_KEYS)} (routing: {sorted(ROUTING_COVER_KEYS)})"
            )
        if not self.name or not self.impl:
            raise ValueError("a provider needs a name and an importable implementation path")
        if self.source not in {"vendor", "tileinfer", "vendored", "reference"}:
            raise ValueError(f"unknown provider source {self.source!r}")
        if self.status not in {"default", "candidate"}:
            raise ValueError(f"unknown provider status {self.status!r}")
        if self.scope not in {"global", "model"}:
            raise ValueError(f"unknown provider scope {self.scope!r}")
        if not isinstance(self.priority, int):
            raise ValueError(f"provider {self.name!r} priority must be an int")
        if self.install not in {"impl_table", "model_impl", "vendor_hook"}:
            raise ValueError(f"unknown provider install mode {self.install!r}")
        for action in self.install_actions:
            if action.kind not in {"impl_bind", "vendor_patch", "model_call"}:
                raise ValueError(f"unknown install action {action.kind!r}")
        if self.evidence_level not in {
            "declared",
            "candidate",
            "cpu",
            "device-c1",
            "device-c2",
            "device-c3",
            "device-c4",
            "verified",
        }:
            raise ValueError(f"unknown provider evidence level {self.evidence_level!r}")
        normalize_parallel(self.parallel)
        if self.measured_ratio is not None and not self.evidence:
            raise ValueError(
                f"provider {self.name!r} declares a measured ratio without an evidence id"
            )
        if not self.evidence:
            raise ValueError(
                f"provider {self.name!r} has no evidence id; a ratio is optional (only when "
                "the replaced arm runs), evidence is not - without it this is a candidate, "
                "not a default"
            )
        self._validate_region()

    def _validate_region(self) -> None:
        """Reject the three region declarations that would double-replace silently.

        The covered set is *derived* from ``REGION_CAPABILITIES`` (single data source), so a
        provider cannot declare a different one; what is left to check is that the id exists,
        that the provider is not claiming a capability its own region owns (self-reference:
        the owner row would then be covered by itself), and that a candidate does not carry a
        ``model_type`` cover - that is the one key ``resolve.decide`` uses to auto-select a
        candidate under ``--allow-candidates``, and a region must only ever be opt-in
        (``docs/topics/decisions.md`` §1; original ``docs/design/model_path_layer_v2_review_20261211.md`` §2.3 / R1, 已归档).
        """
        if not self.region:
            if self.capability.value in REGION_ANCHORS:
                raise ValueError(
                    f"provider {self.name!r} declares the region anchor capability "
                    f"{self.capability.value!r} without region=; an anchor row must name the "
                    f"region it owns, otherwise a plan cannot tell what it covers"
                )
            return
        if self.region not in REGION_CAPABILITIES:
            raise ValueError(
                f"provider {self.name!r} names unknown region {self.region!r}; "
                f"known: {sorted(REGION_CAPABILITIES)}"
            )
        anchor = REGION_CAPABILITY[self.region]
        covered = {cap.value for cap in REGION_CAPABILITIES[self.region]}
        if self.capability is not anchor or self.capability.value in covered:
            raise ValueError(
                f"provider {self.name!r} declares region {self.region!r} but its capability "
                f"{self.capability.value!r} is one the region covers (self-reference); a "
                f"region owner must declare the region anchor {anchor.value!r} instead"
            )
        if self.status == "candidate" and "model_type" in self.covers:
            raise ValueError(
                f"region provider {self.name!r} must not cover model_type: that is the key "
                "resolve.decide uses to auto-select a candidate under --allow-candidates, "
                "and a region may only enter a plan through an explicit opt-in "
                "(--opt-in / TILEINFER_OPT_IN)"
            )

    def as_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "capability": self.capability.value,
            "name": self.name,
            "impl": self.impl,
            "source": self.source,
            "graphable": self.graphable,
            "covers": dict(self.covers),
            "parallel": list(self.parallel),
            "priority": self.priority,
            "measured_ratio": self.measured_ratio,
            "evidence": self.evidence,
            "delete_when": self.delete_when,
            "notes": self.notes,
            "status": self.status,
            "scope": self.scope,
            "install": self.install,
            "install_actor": self.install_actor,
            "install_actions": [action.as_dict() for action in self.install_actions],
            "graph_safe": self.graph_safe,
            "evidence_level": self.evidence_level,
            "u_class": bool(self.u_class),
        }
        # Omit the default so every existing declaration keeps its byte-identical shape
        # (doctor output and the provider audit are compared in tests).
        if self.region:
            data["region"] = self.region
        return data

