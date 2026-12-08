"""The decision: a pure function from (declaration, environment, policy) to artefacts.

It has no side effects, no clock, no device access and no imports of implementations.  Two
runs with the same inputs produce byte-identical plans - which is what makes a deployment
reproducible and a regression bisectable.

Policy
------
``tileinfer_first`` (default): if a TileInfer provider for the capability is selectable
(``status="default"``, covers this manifest, parallel-safe), use it even when the vendor also
advertises the capability.  This is the performance goal: a provider may replace a working
vendor implementation when its own end-to-end A/B evidence shows a win.  Only validated
providers can be ``default``; an implementation that is still being measured stays a
``candidate`` and never enters a normal plan.

``vendor_first``: keep the vendor implementation where it exists, and fall back to ours only
for a gap.  This is the A/B baseline arm and the escape hatch; it must keep working so the
replacement can always be compared against, and rolled back to, the vendor path.

A capability neither side supplies becomes a required gap.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..contracts.capabilities import Capability, parallel_supports
from ..contracts.gaps import Gap, GapReport
from ..contracts.manifest import ModelManifest
from ..contracts.plan import (
    ACCESS_POINTS,
    ModelRef,
    Plan,
    Selection,
    VersionTriangle,
)
from .probe import Environment
from ..providers.global_ import GLOBAL_PROVIDERS
from ..providers.registry import (
    candidate_providers,
    global_providers,
    route_providers,
    vendor_provider,
)

#: Deprecated alias for :data:`tileinfer.providers.global_.GLOBAL_PROVIDERS`.
#:
#: It is the *same dict object*, not a copy: the registry is the single source of truth, and a
#: bring-up tool that injects a temporary default here still changes what ``decide`` reads.
#: New code should use ``providers.registry`` instead of importing this table.
TILEINFER_PROVIDERS = GLOBAL_PROVIDERS


def _candidates(capability: Capability, manifest: ModelManifest) -> List:
    """Declared candidates that cover this manifest but are not allowed to be defaults.

    A candidate has implementation evidence but not target real-weight C1/C2.  It must appear
    in the gap report (so the gap is visibly implementable, not a blocker) without entering
    ``TILEINFER_PROVIDERS`` (which would make the plan claim support).
    """
    return [
        provider
        for provider in candidate_providers(capability)
        if provider.status == "candidate" and _covers(provider, manifest)
    ]


def _eligible_candidates(capability: Capability, manifest: ModelManifest, env: Environment) -> List:
    return [provider for provider in _candidates(capability, manifest) if _parallel_ok(provider, env)]


POLICIES = ("vendor_first", "tileinfer_first")


_MISSING = object()


def _manifest_facts(manifest: ModelManifest) -> Dict[str, Any]:
    """Facts a provider may use in ``covers``.  Keep this aligned with ``COVER_KEYS``.

    Every value is a scalar or a set-like (``mixer``).  A key that is absent from this map
    makes the provider fail closed: a shape-specific provider must never match a manifest
    that cannot prove the shape.
    """
    attention = manifest.attention
    facts: Dict[str, Any] = {
        "mixer": manifest.mixer_kinds,
        "model_type": manifest.model_type,
        "head_dim": attention.head_dim,
        "num_heads": attention.num_heads,
        "num_kv_heads": attention.num_kv_heads,
    }
    if manifest.linear is not None:
        facts["linear_head_k_dim"] = manifest.linear.head_k_dim
        facts["linear_head_v_dim"] = manifest.linear.head_v_dim
        facts["linear_num_v_heads"] = manifest.linear.num_v_heads
    if manifest.state is not None:
        facts["state_kernel"] = manifest.state.kernel
    if manifest.mamba is not None:
        facts["mamba_conv_kernel"] = manifest.mamba.conv_kernel
    if manifest.moe is not None:
        facts["moe_num_experts"] = manifest.moe.num_experts
        facts["moe_top_k"] = manifest.moe.top_k
    return facts


def _covers(provider, manifest: ModelManifest) -> bool:
    """Match a provider's symbolic ``covers`` against facts the manifest actually carries.

    ``state.linear`` is shared by GDN and Mamba2, so a vendor GDN provider must not be
    selected for a Mamba2 declaration.  Shape facts (head dims, expert counts, state kernel)
    are matched the same way; an unknown fact fails closed instead of silently widening the
    match.  Keys outside ``COVER_KEYS`` are rejected when the provider is validated.
    """
    if provider is None:
        return True
    return _covers_mapping(provider.covers, manifest)


def _covers_mapping(covers: Mapping[str, Any], manifest: ModelManifest) -> bool:
    """``_covers`` on a raw mapping (so vendor exceptions can be matched without a spec)."""
    facts = _manifest_facts(manifest)
    for key, wanted in covers.items():
        actual = facts.get(key, _MISSING)
        if actual is _MISSING or actual is None:
            return False
        if key == "mixer":
            if wanted not in actual:
                return False
        elif isinstance(wanted, (list, tuple, set, frozenset)):
            if actual not in wanted:
                return False
        elif actual != wanted:
            return False
    return True


def _pick_provider(providers, manifest: ModelManifest, env: Environment):
    """Best matching provider: model-scope first, then priority, then name.

    Model-scope wins because it is consumed inside a model that can only be used with that
    model's implementation; a global provider is the fallback for every other declaration.
    The remaining order is deterministic so two processes plan the same deployment.
    """
    matching = [
        provider
        for provider in providers
        if _covers(provider, manifest) and _parallel_ok(provider, env)
    ]
    matching.sort(
        key=lambda provider: (
            0 if provider.scope == "model" else 1,
            -provider.priority,
            provider.name,
        )
    )
    return matching[0] if matching else None


def _parallel_ok(provider, env: Environment) -> bool:
    """Whether a provider was declared safe for the environment's active sharding axes.

    A single-card-only provider (``parallel=("single",)``) is never selected under TP/EP/DP/PP.
    This is the fail-closed half of multi-card support: the layer refuses rather than running a
    provider on locally sharded tensors, where the failure mode is wrong numbers, not an
    exception.  The vendor declares every axis (its platform owns sharding).
    """
    if provider is None:
        return True
    return parallel_supports(provider.parallel, env.parallel_axes())


def vendor_covers(capability: Capability, manifest: ModelManifest) -> bool:
    """Whether the vendor baseline actually implements ``capability`` for this manifest.

    ``vendor_provider(capability) is not None`` only means *advertised*.  Some vendor entries
    advertise a capability whose model-specific variant they do not implement - ``fused_moe``
    advertises ``moe.routed`` but has no non-gated relu2 expert MLP, so Nemotron's MoE is not
    covered.  Those exceptions are declared on the vendor spec itself
    (``ProviderSpec.does_not_cover``) so the decision reads data instead of guessing from a
    provider name or a policy string.  Fail-closed: a manifest fact that cannot be read counts
    as *not* covered only when the exception asks for it (``_covers`` returns False).
    """
    vendor = vendor_provider(capability)
    if vendor is None:
        return False
    for exception in vendor.does_not_cover:
        if _covers_mapping(exception, manifest):
            return False
    return True


def _select(
    manifest: ModelManifest,
    env: Environment,
    policy: str,
    allow_candidates: bool = False,
) -> Tuple[List[Selection], List[Gap]]:
    selections: List[Selection] = []
    gaps: List[Gap] = []
    for cap_name in manifest.required_capabilities:
        capability = Capability(cap_name)
        vendor = vendor_provider(capability)
        # A capability can have several validated replacements; choose by covers, then by
        # the deterministic model-scope/priority/name order.  Route-O providers only exist
        # for declarations that ship a model_impl.
        pool = list(global_providers(capability))
        if manifest.model_impl:
            pool.extend(route_providers(capability))
        ours = _pick_provider(pool, manifest, env)
        if ours is not None and ours.scope == "model" and not manifest.model_impl:
            ours = None
        order = ("vendor", "tileinfer") if policy == "vendor_first" else ("tileinfer", "vendor")

        # ``vendor_first`` means "the vendor path" only where the vendor really implements the
        # capability; where it does not (Nemotron's non-gated MoE) a candidate may still take
        # over, which is the entire point of an explicit bring-up.
        vendor_is_usable = vendor_covers(capability, manifest)
        if allow_candidates and (policy != "vendor_first" or not vendor_is_usable):
            # A candidate with a model-type cover replaces the vendor even when the vendor
            # advertises the capability: the vendor's generic MoE does not cover Nemotron's
            # non-gated relu2 expert MLP.  This is bring-up only and still writes a required gap.
            # ``vendor_first`` still wins *where the vendor covers the capability*: that policy
            # promises the vendor path, and it is the arm every A/B (and every rollback) needs
            # to be one flag away.
            overrides = [
                provider
                for provider in _candidates(capability, manifest)
                if provider.covers.get("model_type") == manifest.model_type
                and _parallel_ok(provider, env)
            ]
            if overrides:
                candidate = overrides[0]
                selections.append(
                    Selection(
                        capability=capability.value,
                        provider=candidate.name,
                        impl=candidate.impl,
                        reason=(
                            f"explicit candidate bring-up; {candidate.name} targets "
                            f"model_type={manifest.model_type}"
                            + (
                                ""
                                if vendor is None
                                else "; the vendor advertises this capability but does not "
                                "implement this model's variant"
                                if not vendor_is_usable
                                else "; the vendor also covers this capability, so this "
                                "selection is the bring-up arm only"
                            )
                        ),
                        source="tileinfer",
                        graphable=candidate.graphable,
                    )
                )
                gaps.append(
                    Gap(
                        capability=capability.value,
                        required=True,
                        reason=(
                            "explicit candidate bring-up overrides the vendor selection for "
                            f"this model type; target real-weight C1/C2 pending for "
                            f"{candidate.name}"
                            + (
                                ""
                                if vendor is None
                                else " (the vendor covers this capability; this is the "
                                "bring-up arm only)"
                                if vendor_is_usable
                                else " (the vendor does not cover this model's variant)"
                            )
                        ),
                        candidates=[provider.name for provider in overrides],
                    )
                )
                continue

        chosen: Optional[Selection] = None
        for source in order:
            if (
                source == "vendor"
                and env.has_vendor
                and vendor is not None
                and _covers(vendor, manifest)
                and _parallel_ok(vendor, env)
            ):
                chosen = Selection(
                    capability=capability.value,
                    provider=vendor.name,
                    impl=vendor.impl,
                    reason=f"{policy}: vendor advertises the capability",
                    source="vendor",
                    graphable=vendor.graphable,
                )
                break
            if (
                source == "tileinfer"
                and ours is not None
                and _covers(ours, manifest)
                and _parallel_ok(ours, env)
            ):
                chosen = Selection(
                    capability=capability.value,
                    provider=ours.name,
                    impl=ours.impl,
                    reason=f"{policy}: selected our provider",
                    source="tileinfer",
                    graphable=ours.graphable,
                )
                break

        if chosen is not None:
            selections.append(chosen)
            continue
        if allow_candidates:
            candidates = _eligible_candidates(capability, manifest, env)
            if candidates:
                candidate = candidates[0]
                selections.append(
                    Selection(
                        capability=capability.value,
                        provider=candidate.name,
                        impl=candidate.impl,
                        reason=(
                            "explicit candidate bring-up; the plan is still servable=false "
                            "until real-weight C1/C2"
                        ),
                        source="tileinfer",
                        graphable=candidate.graphable,
                    )
                )
                gaps.append(
                    Gap(
                        capability=capability.value,
                        required=True,
                        reason=(
                            "candidate selected only for an explicit bring-up run; "
                            f"target real-weight C1/C2 pending for {candidate.name}"
                        ),
                        candidates=[provider.name for provider in candidates],
                    )
                )
                continue
        reason = (
            "vllm-ascend is not installed, so no vendor provider exists"
            if not env.has_vendor
            else "vllm-ascend is installed but does not advertise this capability"
        )
        all_candidates = _candidates(capability, manifest)
        candidates = _eligible_candidates(capability, manifest, env)
        if candidates:
            names = ", ".join(provider.name for provider in candidates)
            reason += f"; TileInfer candidate(s) implemented but not default until target C1/C2: {names}"
        elif all_candidates:
            blocked = ", ".join(provider.name for provider in all_candidates)
            reason += (
                f"; TileInfer candidate(s) exist but declare no support for "
                f"parallel={list(env.parallel_axes())}: {blocked}"
            )
        gaps.append(
            Gap(
                capability=capability.value,
                required=True,
                reason=reason,
                candidates=[provider.name for provider in candidates],
            )
        )
    return selections, gaps


def decide(
    manifest: ModelManifest,
    env: Environment,
    policy: str = "tileinfer_first",
    allow_candidates: bool = False,
) -> Tuple[Plan, GapReport]:
    """Compute the plan and the gap report from one declaration.

    ``allow_candidates`` is for an explicit bring-up run.  It selects declared candidates
    into the plan (so the v3 ``impl_table`` can install them) but keeps the gap required and
    ``Plan.servable`` false; the bridge still refuses unless its own bring-up override is set.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; known: {POLICIES}")
    selections, gaps = _select(manifest, env, policy, allow_candidates=allow_candidates)

    # Route-O models ship their own model class, so the layer owns their sharding
    # correctness.  A declaration that has only been validated single-card must not be
    # installed under TP/EP/DP/PP even when every capability provider is fine: the model
    # class itself would receive locally sharded tensors.  Vendor-served manifests leave
    # sharding to the vendor and are deliberately not gated here.
    model_parallel_reason = ""
    if manifest.model_impl and not parallel_supports(manifest.parallel, env.parallel_axes()):
        model_parallel_reason = (
            f"model implementation {manifest.model_impl} declares parallel="
            f"{list(manifest.parallel)} but the environment is {list(env.parallel_axes())}"
        )
        gaps.append(
            Gap(
                capability="model.parallel",
                required=True,
                reason=model_parallel_reason,
            )
        )

    # A declaration may name the exact sharding sizes it has evidence for.  ``parallel`` is
    # axis-level (``tp`` covers TP=2 and TP=4 alike), so this is the only place a model can say
    # "TP=2 yes, TP=4 no" without weakening the axis gate.  Only manifests that carry a
    # ``support.tp`` list are constrained.
    allowed_tp = manifest.support.get("tp")
    if allowed_tp is not None:
        allowed = {str(value) for value in allowed_tp}
        if str(env.tp_size) not in allowed:
            gaps.append(
                Gap(
                    capability="model.tp_size",
                    required=True,
                    reason=(
                        f"TP={env.tp_size} is not declared for {manifest.name}; "
                        f"the manifest covers TP in {sorted(allowed)}"
                    ),
                )
            )
    servable = not any(g.required for g in gaps)

    # Out-of-tree model: the declaration names the module that owns the missing upstream model.
    # It is a plan field, not a capability row: the capability rows still answer "who owns
    # each operator/layer".  The model_table seam registers it before vLLM reads the config.
    access = ["plugin_entry", "attn_select", "method_wrap", "graph_hook"]
    if manifest.model_impl:
        # The vendor has no architecture for this model: the layer must register it, which is
        # the model_table access point.  Parser registration rides along with it.
        access.append("model_table")
    if any(selection.source != "vendor" for selection in selections):
        access.append("impl_table")

    # The access points that are actually installed.  ``impl_table`` and ``model_table`` are
    # only listed when the decision selects something that needs them; an unused mechanism
    # in the budget would be noise, not capability.
    for name in access:
        assert name in ACCESS_POINTS

    mechanisms: List[str] = ["plugin_entry", "attn_select", "method_wrap", "graph_hook"]
    if manifest.config_impl:
        mechanisms.append("config_adapter")
    if manifest.model_impl:
        mechanisms.append("model_register")
    if manifest.reasoning_parser:
        mechanisms.append("parser_register")
    if manifest.hooks:
        mechanisms.append("vendor_patch")
    try:
        from ..providers import find_provider

        for selection in selections:
            if selection.source == "vendor":
                continue
            spec = find_provider(selection.provider)
            if spec is None:
                continue
            actions = tuple(getattr(spec, "install_actions", ()) or ())
            if actions:
                for action in actions:
                    if action.kind == "impl_bind":
                        mechanisms.append("impl_bind")
                    elif action.kind == "model_call":
                        mechanisms.append("model_call")
                    elif action.kind == "vendor_patch":
                        mechanisms.append("vendor_patch")
            elif spec.install == "impl_table":
                mechanisms.append("impl_bind")
            elif spec.install == "model_impl":
                mechanisms.append("model_call")
            elif spec.install == "vendor_hook":
                mechanisms.append("vendor_patch")
    except Exception:  # pragma: no cover - providers are optional during early bring-up
        pass
    mechanisms = list(dict.fromkeys(mechanisms))

    plan = Plan(
        model=ModelRef(
            name=manifest.name,
            manifest=manifest.manifest_id,
            arch=manifest.arch,
            fingerprint=manifest.fingerprint,
        ),
        versions=VersionTriangle(
            vllm=env.vllm or "missing",
            vllm_ascend=env.vllm_ascend or "missing",
            python=env.python,
            torch=env.torch or "",
        ),
        selections=selections,
        access_points=access,
        instrumentation={
            "graph_counters": True,
            "metrics_path": "/tmp/tileinfer-v3-metrics.json",
            "dump_every_decode_steps": 500,
        },
        fallback_policy="forbid",
        model_impl=manifest.model_impl,
        config_impl=manifest.config_impl,
        reasoning_parser=manifest.reasoning_parser,
        reasoning_parser_impl=manifest.reasoning_parser_impl,
        servable=servable,
        support=dict(manifest.support),
        parallel=env.parallel_axes(),
        mechanisms=tuple(mechanisms),
        hooks=tuple(manifest.hooks),
    )
    plan.validate()

    report = GapReport(
        model=manifest.name,
        manifest_id=manifest.manifest_id,
        servable=servable,
        gaps=gaps,
        notes=[
            f"policy={policy}",
            f"vendor={env.vllm_ascend or 'missing'}",
            f"device={env.device_type or 'unknown'}",
            f"parallel={list(env.parallel_axes())} "
            f"(tp={env.tp_size}, ep={env.ep_size}, dp={env.dp_size}, pp={env.pp_size})",
            f"model_parallel={list(manifest.parallel)}"
            + (f"; blocked: {model_parallel_reason}" if model_parallel_reason else ""),
            "the layer selects implementations; it does not own platform/worker/KV/graph",
            f"allow_candidates={bool(allow_candidates)}",
        ],
    )
    return plan, report
