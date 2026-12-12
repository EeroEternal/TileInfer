"""Region coverage in the plan: the contract, the decision, and the unchanged off path.

A *region* (``contracts/capabilities.REGION_CAPABILITIES``) is one provider taking over a whole
model path segment while the operator capabilities inside it must give way.  These tests pin the
three things that make that safe, in the order the review demanded them:

* the shipped default plan does not move (``9126628fda14f7e5``) and the no-region decision is
  byte-identical to the pre-change one (``tests/fixtures/qwen4_serve_plan.json`` is the frozen
  pre-change artefact, captured from the pristine tree);
* a covered row is *recorded*, never renamed, and can never be installed independently: the
  plan refuses "one capability, two implementations";
* the vocabulary is closed and derived (one ``REGION_CAPABILITIES`` table), and a region
  provider cannot sneak into the ``--allow-candidates`` override path.

Everything here is CPU-only: no engine, no device, no vendor import.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
from typing import Any, Dict, List

import pytest

from tileinfer.contracts.capabilities import (
    CAPABILITIES,
    REGION_ANCHORS,
    REGION_CAPABILITIES,
    REGION_CAPABILITY,
    REGION_HOOKS,
    Capability,
    InstallAction,
    ProviderSpec,
    region_for_capability,
)
from tileinfer.contracts.plan import ModelRef, Plan, Selection, VersionTriangle
from tileinfer.manifests import MANIFESTS
from tileinfer.manifests.qwen4 import QWEN4
from tileinfer.providers import registry
from tileinfer.providers.candidates import validate_region_candidates
from tileinfer.resolve.decide import decide
from tileinfer.resolve.probe import Environment

ROOT = pathlib.Path(__file__).resolve().parents[1]
#: The frozen **pre-change** decision: ``decide(QWEN4, tp=2, allow_candidates=True)`` on the
#: pristine tree.  It is the shipped ``.work/qwen4/design/raw/serve.plan.json`` identity, with
#: the ``instrumentation.bringup`` marker removed because ``autostart`` adds that, not ``decide``.
FIXTURE = ROOT / "tests" / "fixtures" / "qwen4_serve_plan.json"
PINNED_PLAN_ID = "9126628fda14f7e5"
REGION = "qwen4_layer"
ANCHOR = Capability.REGION_QWEN4_LAYER.value


def _env() -> Environment:
    """The environment the pinned plan was built for (vLLM 0.34, TP=2, vendor present)."""
    return Environment(
        vllm="0.34.0",
        vllm_ascend="0.34.0rc1",
        torch="2.10.0+cpu",
        python="3.12.14",
        device_type="A5",
        has_vendor=True,
        tp_size=2,
    )


def _region_provider(**overrides: Any) -> ProviderSpec:
    """A region declaration, deliberately implemented by nothing (this change ships no layer).

    Structurally it is exactly what the first real region must be: candidate, opt-in only,
    no ``model_type`` cover, a delete condition, and an ``impl_bind`` actor.
    """
    fields: Dict[str, Any] = dict(
        capability=Capability.REGION_QWEN4_LAYER,
        name="tileinfer.qwen4_layer",
        impl="tileinfer.bridge.models.qwen4.layer",
        source="tileinfer",
        graphable=False,
        evidence="design only: docs/topics/decisions.md",
        delete_when="vllm-ascend ships an equivalent whole-layer Qwen4 path",
        notes="region declaration used by tests; no implementation ships with it",
        status="candidate",
        install="impl_table",
        install_actions=(
            InstallAction(
                "impl_bind", actor="tileinfer.bridge.models.qwen4.layer:_install"
            ),
        ),
        parallel=("single", "tp"),
        evidence_level="cpu",
        region=REGION,
    )
    fields.update(overrides)
    return ProviderSpec(**fields)


@pytest.fixture()
def region(monkeypatch: pytest.MonkeyPatch) -> ProviderSpec:
    """Declare the region provider for one test (the registry is the single table)."""
    provider = _region_provider()
    monkeypatch.setattr(registry, "CANDIDATES", registry.CANDIDATES + (provider,))
    return provider


def _pinned() -> Dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# G1: the shipped plan id does not move, and the region plan moves for one reason only
# ---------------------------------------------------------------------------------------------


def test_the_pinned_plan_id_is_still_reproducible() -> None:
    """``9126628fda14f7e5`` is the id of the shipped plan *and* of a fresh decision.

    Two independent things are asserted because either alone is a weaker claim: the frozen file
    still hashes to the pinned id through the real read path (``Plan.from_dict`` ->
    ``compute_id``), and today's ``decide`` produces that same file.
    """
    pinned = _pinned()
    assert pinned["plan_id"] == PINNED_PLAN_ID
    assert Plan.from_dict(pinned).compute_id() == PINNED_PLAN_ID

    plan, report = decide(QWEN4, _env(), allow_candidates=True)
    assert plan.plan_id == PINNED_PLAN_ID
    # The bring-up arm is unservable by design (candidate evidence is pending); that is part of
    # the pinned identity, not a regression.
    assert plan.servable is False
    assert report.servable is False


def test_the_off_path_is_byte_identical_to_the_pre_change_decision() -> None:
    """G3: no region selected -> not one byte of the plan changes.

    ``created_at`` is the only clock read in a plan, so it is the only key compared away.  Every
    other key - including ``plan_id``, the selection list, the fingerprint and the access
    points - must match the frozen pre-change artefact exactly.
    """
    plan, _report = decide(QWEN4, _env(), allow_candidates=True)
    got = plan.as_dict()
    expected = _pinned()
    got.pop("created_at")
    expected.pop("created_at")
    assert got == expected


def test_declaring_a_region_provider_does_not_change_the_plan_id(region: ProviderSpec) -> None:
    """Declaring is not selecting: the ``--allow-candidates`` path must not see it (review R1).

    This is the failure the review found in v2 §2.3: a region declared as a candidate with a
    ``model_type`` cover was selected on every start, changing the pinned id.  The declaration
    here covers nothing, so the decision may not pick it up without an opt-in.
    """
    baseline, _ = decide(QWEN4, _env(), allow_candidates=True)
    assert baseline.plan_id == PINNED_PLAN_ID
    assert baseline.selection(ANCHOR) is None
    # The bring-up flag is the one that matters (``start_qwen4.sh`` always passes it), and the
    # normal build must stay region-free as well.
    plain, _ = decide(QWEN4, _env())
    assert plain.selection(ANCHOR) is None
    assert plain.plan_id != baseline.plan_id  # the two arms differ only in the bring-up rows


def test_opting_into_a_region_nobody_implements_is_a_loud_gap() -> None:
    """Opt-in without a declaration must fail visibly, not fall back to the vendor layer.

    This is the behaviour of the change as shipped: the manifest lists the anchor (so
    ``--opt-in region.qwen4_layer`` parses) and no region provider exists yet, so a plan that
    asks for one is *unservable* and says why.  A silent vendor plan here would be the exact
    "plan says region, service runs vendor" failure the whole mechanism exists to prevent.
    """
    plan, report = decide(QWEN4, _env(), opt_in=(ANCHOR,))
    assert plan.selection(ANCHOR) is None
    assert plan.servable is False
    assert report.servable is False
    gap = next(g for g in report.gaps if g.capability == ANCHOR)
    assert gap.required is True
    assert "opted in" in gap.reason


def test_a_region_selection_changes_only_the_selection_rows(region: ProviderSpec) -> None:
    """G1 second half: the new id differs because of the new rows, and nothing else.

    ``identity()`` is compared field by field, so a change in any other hashed field (model,
    versions, access points, servable, parallel) would be reported here instead of being hidden
    behind "the id changed".
    """
    baseline, _ = decide(QWEN4, _env(), allow_candidates=True)
    selected, _ = decide(
        QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,)
    )
    assert selected.plan_id != baseline.plan_id
    left, right = baseline.identity(), selected.identity()
    differing = [key for key in left if left[key] != right[key]]
    assert differing == ["selections"]

    added = [row for row in right["selections"] if row not in left["selections"]]
    assert added, "a region selection must add rows"
    assert any(row["capability"] == ANCHOR for row in added)
    # Every added row except the anchor is a *suppressed* row owned by the region.
    for row in added:
        if row["capability"] != ANCHOR:
            assert row["covered_by"] == "tileinfer.qwen4_layer"


def test_the_region_plan_keeps_the_pinned_operator_rows(region: ProviderSpec) -> None:
    """R5: a suppressed row keeps its provider name, so the start-content check still passes.

    ``tools/check_start_plan.py`` requires ``mix.hc -> tileinfer.qwen4_hc_mix`` to be present and
    non-vendor; rewriting the row to the region owner (the v2 design's step ③) made the first
    region plan unstartable.  The row is *annotated* instead.
    """
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    mix = plan.selection("mix.hc")
    assert mix is not None
    assert mix.provider == "tileinfer.qwen4_hc_mix"
    assert mix.source == "tileinfer"
    assert mix.covered_by == "tileinfer.qwen4_layer"

    spec = importlib.util.spec_from_file_location(
        "tileinfer_check_start_plan", ROOT / "tools" / "check_start_plan.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.check(plan.as_dict(), 10) == []


def test_suppressed_rows_are_appended_in_capability_order(region: ProviderSpec) -> None:
    """R7: the append order is fixed and two builds of one decision are identical."""
    first, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    second, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    assert [row.as_dict() for row in first.selections] == [
        row.as_dict() for row in second.selections
    ]
    assert first.plan_id == second.plan_id

    baseline = {row.capability for row in _default_rows()}
    positions = {capability.value: index for index, capability in enumerate(CAPABILITIES)}
    appended = [
        selection.capability
        for selection in first.selections
        if selection.covered_by and selection.capability not in baseline
    ]
    assert appended, "the region must suppress at least one capability that had no row"
    assert [positions[name] for name in appended] == sorted(positions[name] for name in appended)


def _default_rows() -> List[Selection]:
    plan, _ = decide(QWEN4, _env(), allow_candidates=True)
    return list(plan.selections)


def test_every_covered_capability_that_has_a_row_is_marked(region: ProviderSpec) -> None:
    """A region's covered set and the plan's records must agree, capability by capability."""
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    covered = {cap.value for cap in REGION_CAPABILITIES[REGION]}
    rows = {selection.capability: selection for selection in plan.selections}
    for capability in CAPABILITIES:
        if capability.value not in covered:
            continue
        row = rows.get(capability.value)
        if row is None:
            # No provider anywhere (``moe.init`` / ``moe.finalize`` / ``moe.down``): the plan has
            # nothing to suppress and the bring-up hook claim is what shadows them.
            continue
        assert row.covered_by == "tileinfer.qwen4_layer", row


# ---------------------------------------------------------------------------------------------
# G2: one capability, two implementations is refused by Plan.validate
# ---------------------------------------------------------------------------------------------


def test_plan_validate_rejects_region_plus_independent_selection(region: ProviderSpec) -> None:
    """G2: stripping the coverage record is exactly the "double replacement" plan."""
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    data["plan_id"] = ""
    for row in data["selections"]:
        if row["capability"] == "mix.hc":
            row.pop("covered_by")

    with pytest.raises(ValueError) as excinfo:
        Plan.from_dict(data)
    message = str(excinfo.value)
    assert "mix.hc" in message and "tileinfer.qwen4_hc_mix" in message
    assert "tileinfer.qwen4_layer" in message

    # ... and the recorded form (the one ``decide`` emits) is accepted, so the check is precise
    # rather than a blanket "region plans are invalid".
    accepted = plan.as_dict()
    accepted["plan_id"] = ""
    plan.validate()
    assert Plan.from_dict(accepted).plan_id == plan.plan_id


def test_plan_validate_rejects_dangling_covered_by(region: ProviderSpec) -> None:
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    data["plan_id"] = ""
    for row in data["selections"]:
        if row["capability"] == "mix.hc":
            row["covered_by"] = "tileinfer.not_in_this_plan"
    with pytest.raises(ValueError, match="not a provider in this plan"):
        Plan.from_dict(data)


def test_plan_validate_rejects_a_vendor_owner(region: ProviderSpec) -> None:
    """A vendor row cannot own a region: the vendor does not install our layer."""
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    data["plan_id"] = ""
    for row in data["selections"]:
        if row["capability"] == "mix.hc":
            row["covered_by"] = "vllm_ascend.fused_moe"
    with pytest.raises(ValueError, match="vendor provider"):
        Plan.from_dict(data)


def test_plan_validate_rejects_a_vendor_region_row() -> None:
    """F2: a lone vendor anchor row claimed a region, installed nothing, and ran the vendor path.

    The old check only fired when a *covered row pointed at* a vendor owner, so this hand-built
    plan passed ``validate()``, ``impl_table`` reported "no non-vendor selections" and
    ``_refuse_region_failure`` returned normally: the plan said "ours", the process served the
    vendor layer.  A vendor cannot serve our region whether or not anything references it, so
    the anchor row's own ``source`` is checked unconditionally.
    """
    plan = Plan(
        model=ModelRef(
            name="Qwen4-35B-A3B",
            manifest="qwen4",
            arch="Qwen4MoeForConditionalGeneration",
        ),
        versions=VersionTriangle(
            vllm="0.34.0", vllm_ascend="0.34.0rc1", python="3.12.14", torch="2.10.0+cpu"
        ),
        selections=[
            Selection(
                capability=ANCHOR,
                provider="vllm_ascend.region",
                impl="vllm_ascend.models.qwen4_exp.layer",
                reason="hand-built: the vendor claims the whole layer",
                source="vendor",
            )
        ],
        access_points=["impl_table"],
    )
    with pytest.raises(ValueError) as excinfo:
        plan.validate()
    message = str(excinfo.value)
    # The message names the row, the provider, and what would be acceptable instead.
    assert ANCHOR in message and "vllm_ascend.region" in message
    assert "must be served by a tileinfer provider" in message
    # The read path is the one a worker process takes, and it must reject it too.
    with pytest.raises(ValueError, match="must be served by a tileinfer provider"):
        Plan.from_dict(plan.as_dict())


def test_plan_validate_rejects_coverage_of_a_capability_the_region_does_not_own(
    region: ProviderSpec,
) -> None:
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    data["plan_id"] = ""
    for row in data["selections"]:
        if row["capability"] == "norm.rms":
            row["covered_by"] = "tileinfer.qwen4_layer"
    with pytest.raises(ValueError, match="does not cover it"):
        Plan.from_dict(data)


def test_a_covered_row_must_name_an_owner_that_exists(region: ProviderSpec) -> None:
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    data["plan_id"] = ""
    for row in data["selections"]:
        if row["capability"] == "mix.hc":
            row["covered_by"] = row["provider"]  # own provider name = self reference
    with pytest.raises(ValueError, match="covered by itself"):
        Plan.from_dict(data)


# ---------------------------------------------------------------------------------------------
# The row contract: empty means absent, unknown means rejected
# ---------------------------------------------------------------------------------------------


def test_covered_by_is_not_serialised_when_empty() -> None:
    """``covered_by=""`` must not reach the plan file: ``identity()`` hashes the whole row."""
    row = Selection(capability="moe.routed", provider="vllm_ascend.fused_moe",
                    impl="vllm_ascend.ops.fused_moe", reason="baseline")
    assert "covered_by" not in row.as_dict()
    assert Selection.from_dict(row.as_dict()) == row
    # A row that *is* covered keeps the key, and survives the round trip.
    covered = dataclasses.replace(row, covered_by="tileinfer.qwen4_layer")
    assert covered.as_dict()["covered_by"] == "tileinfer.qwen4_layer"
    assert Selection.from_dict(covered.as_dict()) == covered
    # Explicitly empty (an older writer, or a hand-edited file) is normalised to "absent".
    assert "covered_by" not in Selection.from_dict({**row.as_dict(), "covered_by": ""}).as_dict()


def test_the_whole_plan_round_trips_with_covered_rows(region: ProviderSpec) -> None:
    plan, _ = decide(QWEN4, _env(), allow_candidates=True, opt_in=(ANCHOR,))
    data = plan.as_dict()
    restored = Plan.from_dict(data)
    assert restored.as_dict() == data
    assert restored.plan_id == plan.plan_id


def test_selection_from_dict_rejects_unknown_keys() -> None:
    """The v2 design's own field name is now a hard error on read, not a silent drop.

    Before this change ``Selection.from_dict`` read six keys and ignored the rest, so a plan
    written by a newer writer lost ``covered_by`` (or any future field) without a word and the
    two rows were installed as two independent implementations (review R6 / C9).
    """
    row = Selection(
        capability="moe.routed",
        provider="vllm_ascend.fused_moe",
        impl="vllm_ascend.ops.fused_moe",
        reason="baseline",
    ).as_dict()
    for unknown in ("covers_capabilities", "region", "coveredby", "impl_table"):
        with pytest.raises(ValueError, match="unknown keys"):
            Selection.from_dict({**row, unknown: ["moe.routed"]})
    # The allowed set is exactly the dataclass surface.
    assert set(Selection.KEYS) == {field.name for field in dataclasses.fields(Selection)}


# ---------------------------------------------------------------------------------------------
# The vocabulary is closed, derived, and region providers cannot take the candidate shortcut
# ---------------------------------------------------------------------------------------------


def test_the_region_vocabulary_is_one_closed_table() -> None:
    assert set(REGION_CAPABILITIES) == set(REGION_HOOKS) == set(REGION_CAPABILITY)
    for region, anchor in REGION_CAPABILITY.items():
        assert anchor.value in REGION_ANCHORS
        assert region_for_capability(anchor.value) == region
        # The anchor is not one of the capabilities the region covers: an owner row can never
        # cover itself, which is what makes "one row per capability" stay true.
        assert anchor not in REGION_CAPABILITIES[region]
        assert REGION_HOOKS[region], "a region must state its capability-less hooks"
    # Capabilities that are not anchors have no region.
    assert region_for_capability("moe.routed") == ""
    assert region_for_capability("region.nope") == ""


def test_region_hooks_have_no_capability_name() -> None:
    """``REGION_HOOKS`` exists for the hooks a ``Capability`` cannot express.

    A hook that *does* implement a capability is shadowed through that capability's claim
    (``CompatHook.capability``), so listing it here as well would be a second source of truth
    and the two could drift.
    """
    from tileinfer.bridge import compat_hooks

    for region, hook_names in REGION_HOOKS.items():
        for name in hook_names:
            assert name in compat_hooks.HOOKS, f"{name} is not a declared compat hook"
            assert compat_hooks.HOOKS[name].capability == "", (
                f"{name} implements {compat_hooks.HOOKS[name].capability}; it is shadowed by "
                "the capability claim and must not be listed in REGION_HOOKS"
            )
    # And the reverse: every hook that does name a capability names one in the closed
    # vocabulary, so a typo cannot make a claim silently miss the hook it was meant to shadow.
    for name, hook in compat_hooks.HOOKS.items():
        if hook.capability:
            assert hook.capability in {cap.value for cap in CAPABILITIES}, name


def test_a_region_provider_must_not_cover_model_type() -> None:
    """Item #10: the ``--allow-candidates`` override keys on ``covers.model_type``."""
    with pytest.raises(ValueError, match="must not cover model_type"):
        _region_provider(covers={"model_type": "qwen4_moe"})
    # The table-level rule says the same thing, so a second check cannot drift from it.
    with pytest.raises(ValueError, match="must not cover model_type"):
        validate_region_candidates([_region_provider(covers={"model_type": "qwen4_moe"})])
    assert validate_region_candidates([_region_provider()]) is None


def test_a_region_provider_must_declare_the_anchor_capability() -> None:
    """Self-reference: an owner may not also be a covered capability of its own region."""
    with pytest.raises(ValueError, match="self-reference"):
        _region_provider(capability=Capability.MOE_ROUTED)


def test_an_unknown_region_is_rejected_at_declaration_time() -> None:
    with pytest.raises(ValueError, match="unknown region"):
        _region_provider(region="qwen4_whole_model")


def test_the_anchor_cannot_be_declared_without_a_region() -> None:
    with pytest.raises(ValueError, match="without region="):
        _region_provider(region="")


def test_a_region_candidate_must_keep_its_delete_condition() -> None:
    with pytest.raises(ValueError, match="delete_when"):
        validate_region_candidates([_region_provider(delete_when="")])
    with pytest.raises(ValueError, match="status='candidate'"):
        validate_region_candidates([_region_provider(status="default")])


# ---------------------------------------------------------------------------------------------
# Default-off at the declaration level
# ---------------------------------------------------------------------------------------------


def test_no_manifest_selects_a_region_by_default() -> None:
    anchors = set(REGION_ANCHORS)
    for manifest_id, manifest in MANIFESTS.items():
        assert not (set(manifest.required_capabilities) & anchors), manifest_id
    assert ANCHOR in QWEN4.optional_capabilities
    assert ANCHOR not in QWEN4.required_capabilities


def test_the_region_anchor_is_not_part_of_the_model_fingerprint() -> None:
    """Declaring the anchor must not churn the pinned id; a *selection* is what changes it.

    Without this exclusion, adding one string to ``optional_capabilities`` would change
    ``ModelManifest.fingerprint`` and therefore every plan id for the model - the "default off
    means the id does not move" rule (``docs/development-rules.md`` §0).  The exclusion is
    narrow: a non-anchor optional capability still counts.
    """
    from tileinfer.manifests import QWEN3_6

    only_mtp = dataclasses.replace(
        QWEN4, optional_capabilities=(Capability.SPEC_MTP.value,)
    )
    only_mtp.validate()
    assert only_mtp.fingerprint == QWEN4.fingerprint

    with_mtp = dataclasses.replace(
        QWEN3_6, optional_capabilities=(Capability.SPEC_MTP.value,)
    )
    with_mtp.validate()
    assert with_mtp.fingerprint != QWEN3_6.fingerprint


def test_engine_free_layers_never_import_the_bridge_model_tree() -> None:
    """Review §5 case 13: the region implementation is L5 and nothing above it may import it.

    Trivially true today (no ``bridge/models/qwen4`` ships with this change); the test exists so
    the first implementation cannot add the import edge without failing here.
    """
    import ast

    package = ROOT / "tileinfer"
    offenders: List[str] = []
    for entry in ("contracts", "manifests", "resolve", "providers"):
        for path in (package / entry).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                names: List[str] = []
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                for name in names:
                    if name == "tileinfer.bridge" or name.startswith("tileinfer.bridge."):
                        offenders.append(f"{path.relative_to(package)}:{node.lineno} {name}")
    assert offenders == []
