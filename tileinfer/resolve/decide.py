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

Optional capabilities
---------------------
A manifest may also list ``optional_capabilities`` (currently only Qwen4's ``spec.mtp``).  The
decision never selects one on its own, not even with ``allow_candidates``: ``allow_candidates``
exists to bring up a *required* capability whose admission evidence is incomplete, and reusing
it here would turn "bring up the candidate" into "silently switch speculative decoding on",
which is exactly the ambiguity this mechanism removes.  An optional capability enters the plan
only when the caller asks for it by name (``--opt-in spec.mtp`` / ``TILEINFER_OPT_IN``).
Asking for something the declaration does not mark optional is an error, not a silent no-op:
a typo must not produce a plan that says "MTP is on" while the service runs the vendor path.

The selection itself is not a gap: a selected optional capability is a decision, so the plan
stays servable.  That is the point of the split.  Its provider may still be
``status="candidate"`` (the declaration is data; ``spec.mtp`` is a U-class feature whose TTFT
cost keeps it out of the default set), and the plan id changes with the selection, so two
plans that differ only in this decision can never be confused.

Regions
-------
A **region** (``contracts/capabilities.REGION_CAPABILITIES``) is the coarse form of the same
mechanism: one provider takes over a whole model path segment, so the operator capabilities and
env-gated hooks inside it must give way.  The anchor capability of a region is optional in the
declaration, so a region is selected exactly like ``spec.mtp`` - by an explicit opt-in, never by
``tileinfer_first`` and never by ``--allow-candidates`` (a region provider that carries the
``model_type`` cover that path keys on is rejected at declaration time).

After the selection, :func:`_apply_region_coverage` records what the region owns: existing rows
(including the vendor and the TileInfer operator rows) keep their provider name and gain
``covered_by``, and covered capabilities that had no row get a *suppressed* row naming the vendor
provider that would have served them, appended in ``CAPABILITIES`` order.  Nothing is deleted
and nothing is renamed - ``tools/check_start_plan.py`` and the plan-id audit both depend on the
row content staying recognisable - and with no region selected the list is returned unchanged.
The exclusion itself is enforced by ``Plan.validate`` (not here), because a worker process only
ever loads a plan file and never runs this function.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..contracts.capabilities import (
    CAPABILITIES,
    Capability,
    REGION_CAPABILITIES,
    parallel_supports,
    region_for_capability,
)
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

#: Environment variable a deployment uses to reproduce an opt-in decision in its children.
#: ``tileinfer plan build --opt-in`` is the primary interface; the variable exists because
#: ``autostart.activate`` recomputes the decision from the environment in the API-server
#: process (children load the plan file), so the two must be expressible the same way.
OPT_IN_ENV = "TILEINFER_OPT_IN"


def split_opt_in(raw: Optional[str]) -> Tuple[str, ...]:
    """Parse an opt-in list (``"spec.mtp"`` or ``"spec.mtp, mix.hc"``) deterministically."""
    if not raw:
        return ()
    return tuple(dict.fromkeys(part for part in raw.replace(",", " ").split() if part))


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
    opt_in: Sequence[str] = (),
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
        # ``ours is None``: a **validated default** is never displaced by an explicit candidate
        # bring-up.  ``allow_candidates`` exists to try a declaration that has no admission
        # evidence yet, not to demote one that has; two providers can share a capability (Qwen4's
        # step.prep.qsa has a default *and* an opt-in candidate), and without this the bring-up
        # flag would keep swapping the validated one out for whichever candidate sorts first --
        # in the start script, which always passes ``--allow-candidates``, that is every start.
        if allow_candidates and ours is None and (policy != "vendor_first" or not vendor_is_usable):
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

    # Opt-in (optional) capabilities: declared in ``manifest.optional_capabilities`` and
    # selected only when the caller names them.  Not a gap when absent: a plan without
    # speculative decoding is a valid deployment, which is the whole reason the capability is
    # optional rather than required.
    for cap_name in manifest.optional_capabilities:
        if cap_name not in opt_in:
            continue
        capability = Capability(cap_name)
        vendor = vendor_provider(capability)
        # An explicit request may select a *candidate*: the request is the bring-up.  Without
        # this a candidate optional capability could never be planned at all, and the
        # declaration's only reachable state would be "never selected".
        pool: List[Any] = list(global_providers(capability))
        if manifest.model_impl:
            pool.extend(route_providers(capability))
        pool.extend(candidate_providers(capability))
        ours = _pick_provider(pool, manifest, env)
        if ours is not None and ours.scope == "model" and not manifest.model_impl:
            ours = None
        # ``vendor_first`` still wins where the vendor really serves the capability (the A/B
        # baseline has to stay one flag away); where it does not - today there is no vendor
        # entry for ``spec.mtp`` at all - the opt-in selects ours, because otherwise an
        # explicit "I want this capability" would be silently ignored under a valid policy.
        order = ("vendor", "tileinfer") if policy == "vendor_first" else ("tileinfer", "vendor")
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
                    reason=f"{policy}: explicit opt-in, vendor baseline chosen",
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
                    reason=(
                        f"explicit opt-in: {ours.name} is a "
                        f"{ours.status} declaration for an optional capability; the plan is "
                        "servable because the operator asked for it, and "
                        f"u_class={bool(getattr(ours, 'u_class', False))} is recorded on the "
                        "declaration"
                    ),
                    source="tileinfer",
                    graphable=ours.graphable,
                )
                break
        if chosen is not None:
            selections.append(chosen)
            continue
        # Asking for a capability nothing implements is the operator's error, and it must be
        # loud: silently dropping it would produce a "plan says yes, service says no" start.
        gaps.append(
            Gap(
                capability=capability.value,
                required=True,
                reason=(
                    f"explicitly opted in ({OPT_IN_ENV} / --opt-in) but no provider covers "
                    f"this declaration under parallel={list(env.parallel_axes())}"
                ),
                candidates=[provider.name for provider in pool],
            )
        )
    return selections, gaps


def _apply_region_coverage(
    selections: List[Selection], policy: str
) -> List[Selection]:
    """Record what a selected region owns; never rename a provider.

    A region (``contracts/capabilities.REGION_CAPABILITIES``) is one row that takes over a
    whole path segment.  The operator capabilities inside it must be *recorded* as suppressed -
    not deleted, and not renamed to the owner:

    * an existing row keeps its provider and ``impl`` and gains ``covered_by=<owner>``.  Keeping
      the name is load-bearing (review R5): ``tools/check_start_plan.py`` requires
      ``mix.hc -> tileinfer.qwen4_hc_mix`` to be present and non-vendor, and rewriting it to
      the region owner makes the first region plan unstartable;
    * a covered capability with **no** row at all gets an appended suppressed row naming the
      vendor provider (the implementation that would have served it), in ``CAPABILITIES``
      order so two builds of one decision produce the same list (and the same content-addressed
      id);
    * a covered capability with no provider anywhere (``moe.init`` / ``moe.finalize`` are
      installed only by their env-gated bring-up hook) gets no row: there is nothing to
      suppress in the plan, and the hook claim is what shadows it (``bridge/compat_hooks``).

    The rows are ``vendor``-sourced when appended and unchanged otherwise, so this pass never
    adds an ``impl_table`` access point or a non-vendor selection on its own.
    """
    owners = [
        (owner, REGION_CAPABILITIES[region_for_capability(owner.capability)])
        for owner in selections
        if region_for_capability(owner.capability)
    ]
    if not owners:
        return selections
    rows = list(selections)
    index = {row.capability: position for position, row in enumerate(rows)}
    for owner, covered in owners:
        names = {capability.value for capability in covered}
        for capability in CAPABILITIES:
            if capability.value not in names:
                continue
            position = index.get(capability.value)
            if position is not None:
                row = rows[position]
                if row.provider != owner.provider and not row.covered_by:
                    rows[position] = replace(row, covered_by=owner.provider)
                continue
            vendor = vendor_provider(capability)
            if vendor is None:
                continue
            rows.append(
                Selection(
                    capability=capability.value,
                    provider=vendor.name,
                    impl=vendor.impl,
                    reason=(
                        f"{policy}: suppressed by region {region_for_capability(owner.capability)} "
                        f"({capability.value} is owned by {owner.provider})"
                    ),
                    source="vendor",
                    graphable=vendor.graphable,
                    covered_by=owner.provider,
                )
            )
            index[capability.value] = len(rows) - 1
    return rows


def decide(
    manifest: ModelManifest,
    env: Environment,
    policy: str = "tileinfer_first",
    allow_candidates: bool = False,
    opt_in: Sequence[str] = (),
) -> Tuple[Plan, GapReport]:
    """Compute the plan and the gap report from one declaration.

    ``allow_candidates`` is for an explicit bring-up run.  It selects declared candidates
    into the plan (so the v3 ``impl_table`` can install them) but keeps the gap required and
    ``Plan.servable`` false; the bridge still refuses unless its own bring-up override is set.

    ``opt_in`` names optional capabilities (``manifest.optional_capabilities``) the caller
    wants in the plan.  It is a separate parameter on purpose: ``allow_candidates`` must not be
    able to switch a performance feature on, and an opt-in request must not be able to demote
    a validated default.  An unknown name raises - a typo must fail at plan build time.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; known: {POLICIES}")
    requested = tuple(dict.fromkeys(str(name) for name in opt_in))
    unknown = sorted(set(requested) - set(manifest.optional_capabilities))
    if unknown:
        raise ValueError(
            f"unknown opt-in capabilities {unknown} for {manifest.name}; it declares "
            f"optional_capabilities={list(manifest.optional_capabilities)}"
        )
    selections, gaps = _select(
        manifest, env, policy, allow_candidates=allow_candidates, opt_in=requested
    )
    # A region row takes over a whole segment: record the rows it suppresses (coverage), so
    # ``Plan.validate`` can refuse "one capability, two implementations" and the installer can
    # skip them.  With no region selected this is the identity function - the off path stays
    # byte-for-byte what it was.
    selections = _apply_region_coverage(selections, policy)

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
            if selection.covered_by:
                # Suppressed by a region: the row is in the plan as a record, the installer
                # skips it, so it must not claim an ``impl_bind`` mechanism either.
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

    # Audit metadata only (the selection itself is in the plan id): a reader must be able to
    # tell "this plan carries an opt-in decision" from the plan file, and which capability it
    # was.  Instrumentation is excluded from ``compute_id``, so this cannot churn an id.
    #
    # ``policy`` and ``allow_candidates`` are recorded for the same reason on the *input*
    # side: ``autostart`` must be able to replay the decision a plan file records (it has no
    # env spelling for ``--allow-candidates``), and an operator reading the file has to see
    # which policy produced it.  They are audit metadata, not identity.
    instrumentation: Dict[str, Any] = {
        "graph_counters": True,
        "metrics_path": "/tmp/tileinfer-v3-metrics.json",
        "dump_every_decode_steps": 500,
        "policy": policy,
        "allow_candidates": bool(allow_candidates),
    }
    selected_opt_in = [s.capability for s in selections if s.capability in set(requested)]
    if selected_opt_in:
        instrumentation["opt_in"] = selected_opt_in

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
        instrumentation=instrumentation,        fallback_policy="forbid",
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
            f"optional={list(manifest.optional_capabilities)}",
            f"opt_in={list(selected_opt_in)}",
        ],
    )
    return plan, report
