"""One registry for every provider declaration.

Four tables still exist because they have different lifetimes (vendor data, global defaults,
route-O model-scoped declarations, candidates), but callers no longer need to know which one
to consult.  ``find_provider``/``providers_for`` return the same ``ProviderSpec`` regardless
of where it was declared, and ``origin`` makes the source explicit for audit and doctor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..contracts.capabilities import Capability, ProviderSpec
from .catalog import ROUTE_O_PROVIDERS
from .global_ import GLOBAL_PROVIDERS
from .candidates import CANDIDATES
from .vendor import VENDOR_PROVIDERS


@dataclass(frozen=True)
class ProviderRecord:
    spec: ProviderSpec
    origin: str
    selectable: bool

    @property
    def name(self) -> str:
        return self.spec.name


def records() -> Tuple[ProviderRecord, ...]:
    out: List[ProviderRecord] = []
    out.extend(
        ProviderRecord(spec=spec, origin="vendor", selectable=True)
        for spec in VENDOR_PROVIDERS.values()
    )
    out.extend(
        ProviderRecord(spec=spec, origin="global", selectable=spec.status == "default")
        for spec in GLOBAL_PROVIDERS.values()
    )
    out.extend(
        ProviderRecord(spec=spec, origin="route_o", selectable=spec.status == "default")
        for spec in ROUTE_O_PROVIDERS.values()
    )
    out.extend(
        ProviderRecord(spec=spec, origin="candidate", selectable=False)
        for spec in CANDIDATES
    )
    return tuple(out)


def provider_specs() -> Dict[str, ProviderSpec]:
    return {record.name: record.spec for record in records()}


def records_for(capability: Capability) -> Tuple[ProviderRecord, ...]:
    return tuple(record for record in records() if record.spec.capability is capability)


def providers_for(capability: Capability) -> Tuple[ProviderSpec, ...]:
    return tuple(record.spec for record in records_for(capability))


def find_provider(name: str) -> ProviderSpec | None:
    for record in records():
        if record.name == name:
            return record.spec
    return None


def _default(spec: ProviderSpec | None) -> ProviderSpec | None:
    return spec if spec is not None and spec.status == "default" else None


def global_providers(capability: Capability) -> Tuple[ProviderSpec, ...]:
    """Every selectable global default for a capability, in declaration order.

    A capability may need more than one replacement (one per model family or shape).  The
    caller filters by ``covers``/parallelism and applies the documented tie-break.
    """
    return tuple(
        spec
        for spec in GLOBAL_PROVIDERS.values()
        if spec.capability is capability and spec.status == "default"
    )


def global_provider(capability: Capability) -> ProviderSpec | None:
    """Compatibility helper: the highest-priority selectable global default.

    Callers that select for a concrete manifest must use :func:`global_providers` plus
    ``covers``; returning one entry here cannot know which model is being planned.
    """
    candidates = sorted(global_providers(capability), key=lambda spec: (-spec.priority, spec.name))
    return candidates[0] if candidates else None


def vendor_provider(capability: Capability) -> ProviderSpec | None:
    """The vendor baseline for a capability, if vllm-ascend advertises one."""
    return _default(VENDOR_PROVIDERS.get(capability))


def route_providers(capability: Capability) -> Tuple[ProviderSpec, ...]:
    """Selectable route-O providers; candidate route entries stay out of normal planning."""
    return tuple(
        record.spec
        for record in records_for(capability)
        if record.origin == "route_o" and record.selectable
    )


def candidate_providers(capability: Capability) -> Tuple[ProviderSpec, ...]:
    """Candidates are intentionally non-selectable; they feed gap/bring-up paths."""
    return tuple(
        record.spec
        for record in records_for(capability)
        if record.origin == "candidate" and record.spec.status == "candidate"
    )
