"""The plan file: the single artefact deployment hands to the bridge.

One decision, one file.  It records *which* implementation serves each capability, *why*,
which access points are allowed to be installed, and the version triangle it was computed
against.  The bridge refuses to inject when the live versions no longer match - the failure
mode of a version mismatch is wrong numbers, not a crash, so this must be a hard gate.

The format is JSON and is validated on both write and read.  Unknown keys are rejected on
read so a typo in a hand-edited plan cannot silently turn into "vendor default".
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, ClassVar, Dict, List, Mapping, Optional, Tuple

from .capabilities import (
    REGION_CAPABILITIES,
    normalize_parallel,
    region_for_capability,
)

SCHEMA_VERSION = 1

#: Actual injection actions a plan may record.  These are finer than ACCESS_POINTS:
#: config adapters and vendor patches have no access-point name of their own.
PLAN_MECHANISMS = {
    "plugin_entry",
    "config_adapter",
    "model_register",
    "parser_register",
    "impl_bind",
    "model_call",
    "vendor_patch",
    "attn_select",
    "method_wrap",
    "graph_hook",
}

#: The only mechanisms a plan may name.  This closed list is the real cap: a seventh name is
#: rejected on read, so a config file cannot invent a mechanism.  Six are defined today;
#: ``MAX_ACCESS_POINTS`` (8) is the *design* ceiling - reaching 7 or 8 means editing this
#: dict, adding the install/verify/uninstall probes for the new mechanism, and writing a
#: reviewed exception.  Deployment only ever selects a subset of what is listed here.
ACCESS_POINTS: Dict[str, str] = {
    "plugin_entry": "vllm.general_plugins entry point that calls the bridge installer",
    "impl_table": "implementation replacement table (operator/layer dispatch)",
    "model_table": "model replacement table (out-of-tree model)",
    "attn_select": "attention backend selection (wrap the platform hook)",
    "method_wrap": "method wrapping for ordinary functions/methods",
    "graph_hook": "capture-time hook: bucket check before, fallback count after",
}

MAX_ACCESS_POINTS = 8


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True)
class ModelRef:
    """The model a plan was computed for."""

    name: str
    manifest: str
    arch: str
    fingerprint: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "manifest": self.manifest,
            "arch": self.arch,
            "fingerprint": self.fingerprint,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ModelRef":
        return cls(
            name=str(data["name"]),
            manifest=str(data["manifest"]),
            arch=str(data["arch"]),
            fingerprint=str(data.get("fingerprint", "")),
        )


@dataclass(frozen=True)
class VersionTriangle:
    """The three versions a plan is valid for, plus the runtime version for diagnosis."""

    vllm: str
    vllm_ascend: str
    python: str
    torch: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "vllm": self.vllm,
            "vllm_ascend": self.vllm_ascend,
            "python": self.python,
            "torch": self.torch,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VersionTriangle":
        return cls(
            vllm=str(data["vllm"]),
            vllm_ascend=str(data["vllm_ascend"]),
            python=str(data["python"]),
            torch=str(data.get("torch", "")),
        )


@dataclass(frozen=True)
class Selection:
    """One row of the decision: capability -> provider."""

    capability: str
    provider: str
    impl: str
    reason: str
    source: str = "vendor"
    graphable: bool = True
    #: Provider that owns this row's capability as part of a **region** (see
    #: ``contracts/capabilities.REGION_CAPABILITIES``), or ``""`` when this row is an
    #: independent decision.  A covered row records which operator *would* have served the
    #: capability - the provider name is never rewritten, so an external content check on a
    #: row keeps matching (``tools/check_start_plan.py`` pins ``mix.hc ->
    #: tileinfer.qwen4_hc_mix``) - and the bridge must never install it
    #: (``bridge/impl_table.py::install`` skips it, the bring-up pass records it as shadowed).
    covered_by: str = ""

    #: Keys a serialised row may carry.  ``from_dict`` refuses anything else: a reader that
    #: silently drops a field turns "this device is claimed by a region" into "two independent
    #: implementations" without any error (the review's R6; ``Plan.from_dict`` already refuses
    #: unknown keys, a *row* did not).
    KEYS: ClassVar[Tuple[str, ...]] = (
        "capability",
        "provider",
        "impl",
        "reason",
        "source",
        "graphable",
        "covered_by",
    )

    def as_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "capability": self.capability,
            "provider": self.provider,
            "impl": self.impl,
            "reason": self.reason,
            "source": self.source,
            "graphable": self.graphable,
        }
        # **Empty means absent.**  ``Plan.identity`` hashes the whole row (minus ``reason``),
        # so writing ``covered_by=""`` would change every existing plan id; the shipped plan
        # must keep hashing to 9126628fda14f7e5 with no region selected.
        if self.covered_by:
            data["covered_by"] = self.covered_by
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Selection":
        unknown = sorted(set(data) - set(cls.KEYS))
        if unknown:
            raise ValueError(
                f"selection for capability {data.get('capability')!r} has unknown keys "
                f"{unknown}; allowed: {list(cls.KEYS)}"
            )
        return cls(
            capability=str(data["capability"]),
            provider=str(data["provider"]),
            impl=str(data["impl"]),
            reason=str(data["reason"]),
            source=str(data.get("source", "vendor")),
            graphable=bool(data.get("graphable", True)),
            covered_by=str(data.get("covered_by", "") or ""),
        )


@dataclass
class Plan:
    """The content-addressed deployment decision."""

    model: ModelRef
    versions: VersionTriangle
    selections: List[Selection] = field(default_factory=list)
    access_points: List[str] = field(default_factory=list)
    instrumentation: Dict[str, Any] = field(default_factory=dict)
    fallback_policy: str = "forbid"
    #: Model implementation and chat-format parser this plan asks the layer to inject
    #: (copied from the declaration).  Empty strings mean "the vendor serves the model and
    #: the output is plain text".
    model_impl: str = ""
    config_impl: str = ""
    reasoning_parser: str = ""
    reasoning_parser_impl: str = ""
    #: The decision's gap report verdict.  Stored in the plan so the bridge cannot install a
    #: provider for a model the decision already called unservable; older plan files that predate
    #: this field load as ``True`` for compatibility.
    servable: bool = True
    #: Verification-scope metadata copied from the declaration.  Deliberately excluded from
    #: ``compute_id``: recording that MTP failed does not change the deployment decision.
    support: Dict[str, Any] = field(default_factory=dict)
    #: Parallel axes this plan was computed for (``("single",)`` or a subset of
    #: ``("tp","ep","dp","pp")``).  Like the version triangle this is a gate: a plan built for
    #: single-card must not be injected into a sharded run, where a single-only provider would
    #: compute on locally sharded tensors and produce wrong numbers instead of an error.  Older
    #: plan files that predate this field load as ``("single",)``.
    parallel: Tuple[str, ...] = ("single",)
    #: Actual injection mechanisms, not only the coarse access-point budget.  Audit metadata:
    #: config adapters and vendor patches have no access-point name of their own.  Excluded
    #: from ``compute_id`` so adding an audit field does not invalidate a plan.
    mechanisms: Tuple[str, ...] = ()
    #: Compat-hook names requested by the declaration; audit metadata, like mechanisms.
    hooks: Tuple[str, ...] = ()
    plan_id: str = ""
    created_at: str = ""
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        # Normalise before the content-addressed id is computed, so two spellings of the
        # same parallel configuration cannot produce different plan ids.
        self.parallel = normalize_parallel(self.parallel)
        if not self.plan_id:
            self.plan_id = self.compute_id()
        if not self.created_at:
            self.created_at = _utc_now()

    def identity(self) -> Dict[str, Any]:
        """The deployment identity: exactly the fields :meth:`compute_id` hashes.

        Exposed so a caller can compare two plans **field by field** instead of only by hash:
        ``autostart`` has to tell an operator *which* capability diverged between a pinned
        plan file and a fresh decision, and "the ids differ" is not an actionable message.
        Keep this the single source of truth - ``compute_id`` must not duplicate it, or the
        comparison would silently stop covering a field the id does cover.
        """
        payload: Dict[str, Any] = {
            "schema_version": self.schema_version,
            "model": self.model.as_dict(),
            "versions": self.versions.as_dict(),
            # ``reason`` is prose for humans and includes the policy name.  It is audit
            # metadata, not deployment identity: two plans that install the same providers
            # must keep the same id when only the explanation (or the default policy) changed.
            "selections": [
                {key: value for key, value in s.as_dict().items() if key != "reason"}
                for s in self.selections
            ],
            "access_points": sorted(self.access_points),
            "fallback_policy": self.fallback_policy,
            "model_impl": self.model_impl,
            "reasoning_parser": self.reasoning_parser,
            "reasoning_parser_impl": self.reasoning_parser_impl,
            "servable": self.servable,
            "parallel": list(self.parallel),
        }
        if self.config_impl:
            payload["config_impl"] = self.config_impl
        return payload

    def compute_id(self) -> str:
        """Deterministic id: model + versions + selections, not a timestamp."""
        blob = json.dumps(self.identity(), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(blob).hexdigest()[:16]

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"plan schema_version={self.schema_version} is not {SCHEMA_VERSION}"
            )
        if not self.model.name or not self.model.manifest:
            raise ValueError("plan model needs a name and a manifest id")
        for key in ("vllm", "vllm_ascend", "python"):
            if not getattr(self.versions, key):
                raise ValueError(f"plan version triangle is missing {key!r}")
        unknown = [ap for ap in self.access_points if ap not in ACCESS_POINTS]
        if unknown:
            raise ValueError(
                f"plan names unknown access points {unknown}; allowed: {sorted(ACCESS_POINTS)}"
            )
        if len(self.access_points) > MAX_ACCESS_POINTS:
            raise ValueError(
                f"plan uses {len(self.access_points)} access points, budget is {MAX_ACCESS_POINTS}"
            )
        if len(set(self.access_points)) != len(self.access_points):
            raise ValueError("plan lists an access point twice")
        unknown_mechanisms = sorted(set(self.mechanisms) - PLAN_MECHANISMS)
        if unknown_mechanisms:
            raise ValueError(
                f"plan names unknown mechanisms {unknown_mechanisms}; "
                f"allowed: {sorted(PLAN_MECHANISMS)}"
            )
        if (
            any(s.source != "vendor" for s in self.selections)
            and "impl_table" not in self.access_points
        ):
            raise ValueError("non-vendor selections require the impl_table access point")
        seen = set()
        for selection in self.selections:
            if selection.capability in seen:
                raise ValueError(f"plan decides {selection.capability!r} twice")
            seen.add(selection.capability)
            if not selection.impl:
                raise ValueError(f"selection {selection.capability!r} has no implementation")
        if self.fallback_policy not in {"forbid", "count"}:
            raise ValueError("fallback_policy must be 'forbid' or 'count'")
        normalize_parallel(self.parallel)
        self._validate_regions()

    def _validate_regions(self) -> None:
        """Region mutual exclusion: the plan must record who owns what, exactly once.

        This is the plan invariant, and it lives here - not in ``resolve.decide`` - because the
        three writers (``decide``, ``write`` and ``from_dict``) all pass through it, while a
        worker process only ever loads a plan file (``bridge/install.py::_load_plan``).  A check
        that only ran inside the decision would be invisible to the process that installs.

        Five rules, each fail-closed:

        1. ``covered_by`` must name a provider that has a row **in this plan** - otherwise the
           suppressed row points at nothing and the capability silently belongs to whoever else
           installs it;
        2. that owner row must not be ``source="vendor"``: the vendor cannot own *our* region,
           and a plan that says so is asking for two implementations of the same weights;
        3. a covered row's capability must be one its owner's region actually covers - the field
           has a closed meaning (``REGION_CAPABILITIES``), not a free-form "someone else owns
           this";
        4. for every region row, every covered capability that also appears in the plan must be
           recorded with ``covered_by`` = the region's provider.  This is the "one capability,
           two implementations" rejection: a plan that selects the region *and* an operator
           provider for one of its capabilities, without saying the operator is suppressed, is
           ambiguous about which one writes the weights, so it is refused and both names are
           reported;
        5. a region row's own provider must not be ``source="vendor"``.  Rule 2 only fires when
           a *covered row points at* the vendor owner, so a hand-built plan with a lone vendor
           region row used to validate, install nothing (``impl_table`` sees "no non-vendor
           selections") and run the vendor path while the plan claimed the region - "the plan
           lies" (review R3).  A vendor cannot own our region whether or not anything points at
           it, so this is checked unconditionally.
        """
        rows = {selection.provider: selection for selection in self.selections}
        for selection in self.selections:
            owner_name = selection.covered_by
            if not owner_name:
                continue
            capability = selection.capability
            if owner_name == selection.provider:
                raise ValueError(
                    f"plan row {capability!r} is covered by itself ({owner_name!r})"
                )
            owner = rows.get(owner_name)
            if owner is None:
                raise ValueError(
                    f"plan row {capability!r} is covered by {owner_name!r}, which is not a "
                    f"provider in this plan; providers: {sorted(rows)}"
                )
            if owner.source == "vendor":
                raise ValueError(
                    f"plan row {capability!r} is covered by the vendor provider "
                    f"{owner_name!r}; a vendor baseline cannot own a region"
                )
            owner_region = region_for_capability(owner.capability)
            if not owner_region:
                raise ValueError(
                    f"plan row {capability!r} is covered by {owner_name!r}, which is not a "
                    f"region owner ({owner.capability!r}); covered_by only records region "
                    f"coverage"
                )
            if capability not in {cap.value for cap in REGION_CAPABILITIES[owner_region]}:
                raise ValueError(
                    f"plan row {capability!r} claims coverage by {owner_name!r}, but region "
                    f"{owner_region!r} does not cover it; it covers "
                    f"{[cap.value for cap in REGION_CAPABILITIES[owner_region]]}"
                )

        for owner in self.selections:
            region = region_for_capability(owner.capability)
            if not region:
                continue
            if owner.source == "vendor":
                raise ValueError(
                    f"region row {owner.capability!r} is served by the vendor provider "
                    f"{owner.provider!r}; region {region!r} must be served by a tileinfer "
                    f"provider, not by the vendor baseline it is meant to replace"
                )
            if owner.covered_by:
                raise ValueError(
                    f"region row {owner.capability!r} is itself covered by "
                    f"{owner.covered_by!r}; regions do not nest"
                )
            covered = {cap.value for cap in REGION_CAPABILITIES[region]}
            for other in self.selections:
                if other.capability not in covered or other.covered_by == owner.provider:
                    continue
                raise ValueError(
                    f"capability {other.capability!r} is covered by region {region!r} "
                    f"(owner {owner.provider!r}) but the plan also selects "
                    f"{other.provider!r} for it without recording the coverage; refusing two "
                    f"implementations of one capability"
                )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "plan_id": self.plan_id,
            "created_at": self.created_at,
            "model": self.model.as_dict(),
            "versions": self.versions.as_dict(),
            "selections": [s.as_dict() for s in self.selections],
            "access_points": list(self.access_points),
            "instrumentation": dict(self.instrumentation),
            "fallback_policy": self.fallback_policy,
            "model_impl": self.model_impl,
            "config_impl": self.config_impl,
            "reasoning_parser": self.reasoning_parser,
            "reasoning_parser_impl": self.reasoning_parser_impl,
            "servable": bool(self.servable),
            "support": dict(self.support),
            "parallel": list(self.parallel),
            "mechanisms": list(self.mechanisms),
            "hooks": list(self.hooks),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Plan":
        known = {
            "schema_version",
            "plan_id",
            "created_at",
            "model",
            "versions",
            "selections",
            "access_points",
            "instrumentation",
            "fallback_policy",
            "model_impl",
            "config_impl",
            "reasoning_parser",
            "reasoning_parser_impl",
            "servable",
            "support",
            "parallel",
            "mechanisms",
            "hooks",
        }
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"plan has unknown keys {unknown}")
        plan = cls(
            model=ModelRef.from_dict(data["model"]),
            versions=VersionTriangle.from_dict(data["versions"]),
            selections=[Selection.from_dict(s) for s in data.get("selections", [])],
            access_points=list(data.get("access_points", [])),
            instrumentation=dict(data.get("instrumentation", {})),
            fallback_policy=str(data.get("fallback_policy", "forbid")),
            model_impl=str(data.get("model_impl", "")),
            config_impl=str(data.get("config_impl", "")),
            reasoning_parser=str(data.get("reasoning_parser", "")),
            reasoning_parser_impl=str(data.get("reasoning_parser_impl", "")),
            servable=bool(data.get("servable", True)),
            support=dict(data.get("support", {})),
            parallel=tuple(data.get("parallel", ("single",))),
            mechanisms=tuple(data.get("mechanisms", ())),
            hooks=tuple(data.get("hooks", ())),
            plan_id=str(data.get("plan_id", "")),
            created_at=str(data.get("created_at", "")),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )
        plan.validate()
        return plan

    def write(self, path: str) -> None:
        self.validate()
        tmp = f"{path}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(self.as_dict(), fh, ensure_ascii=False, indent=2, sort_keys=False)
            fh.write("\n")
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "Plan":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    def selection(self, capability: str) -> Optional[Selection]:
        for item in self.selections:
            if item.capability == capability:
                return item
        return None

    def summary(self) -> str:
        counts: Dict[str, int] = {}
        for selection in self.selections:
            counts[selection.provider] = counts.get(selection.provider, 0) + 1
        providers = ", ".join(f"{name}={n}" for name, n in sorted(counts.items())) or "none"
        parallel = "+".join(self.parallel)
        return (
            f"plan={self.plan_id} model={self.model.name} "
            f"selections={len(self.selections)} ({providers}) "
            f"access_points={len(self.access_points)} fallback={self.fallback_policy} "
            f"parallel={parallel}"
        )
