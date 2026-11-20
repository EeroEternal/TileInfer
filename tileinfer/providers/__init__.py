"""Implementation providers for operators the vendor cannot serve.

Qwen3.6 needs no provider: every capability it declares is served by vllm-ascend.  LFM3 is
the first model with a real gap - its short convolution state is not GDN - so
``state/short_conv.py`` exists and is declared as the out-of-tree model's own state provider.

A provider is written only when the vendor cannot use a capability at all, cannot run it
correctly, or cannot run it at the shape we need (``docs/extending.md`` §3.0).  Serving a
capability the vendor already serves is not a gap, and re-implementing it is the cost v2
already paid.

Providers here are implementations plus their five declarations (coverage, graphability,
parallelism, evidence, delete condition).  They import torch and the capability contracts,
never vLLM or vllm-ascend; installation belongs to ``tileinfer.bridge``.

The v2 operator tree was moved to ``legacy/v2/tileinfer/vllm/ops`` on 2026-11-16.  It is not
importable and has no compatibility shims in the installed package; v3 code must not reference
``tileinfer.vllm`` at all.
"""

from __future__ import annotations

import os

_RESEARCH_SRC = os.environ.get("TILEINFER_RESEARCH_SRC", "").strip()
if _RESEARCH_SRC:
    _overlay = os.path.join(_RESEARCH_SRC, "tileinfer", "providers")
    if os.path.isdir(_overlay) and _overlay not in __path__:  # type: ignore[name-defined]
        __path__.append(_overlay)  # type: ignore[name-defined]

from .catalog import ROUTE_O_PROVIDERS
from .global_ import GLOBAL_PROVIDERS
from .nemotron import CANDIDATES, MAMBA2_STATE, NEMOTRON_MOE
from .registry import (
    ProviderRecord,
    candidate_providers,
    find_provider,
    global_provider,
    provider_specs,
    providers_for,
    records,
    records_for,
    route_providers,
    vendor_provider,
)
from .vendor import VENDOR_PROVIDERS

#: Declared candidates, not defaults.  A candidate is selectable only through an explicit
#: bring-up (``allow_candidates``); see ``docs/extending.md`` §3.
CANDIDATE_PROVIDERS = CANDIDATES

#: Compatibility name for code that only needs a name -> declaration map.  Prefer
#: ``find_provider`` in new code.
PROVIDER_SPECS = provider_specs()

__all__ = [
    "VENDOR_PROVIDERS",
    "ROUTE_O_PROVIDERS",
    "GLOBAL_PROVIDERS",
    "CANDIDATE_PROVIDERS",
    "MAMBA2_STATE",
    "NEMOTRON_MOE",
    "PROVIDER_SPECS",
    "ProviderRecord",
    "find_provider",
    "providers_for",
    "provider_specs",
    "records",
    "records_for",
    "global_provider",
    "vendor_provider",
    "route_providers",
    "candidate_providers",
]
