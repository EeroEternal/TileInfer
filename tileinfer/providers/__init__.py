"""Implementation providers for operators the vendor cannot serve.

Qwen3.6 needs no provider: every capability it declares is served by vllm-ascend.  LFM3 is
the first model with a real gap - its short convolution state is not GDN - so
``capability/state/short_conv.py`` exists and is declared as the out-of-tree model's own state provider.

A provider is written only when the vendor cannot use a capability at all, cannot run it
correctly, or cannot run it at the shape we need (``docs/extending.md`` §3.0).  Serving a
capability the vendor already serves is not a gap, and re-implementing it is the cost v2
already paid.

Directory layout:

* ``capability/`` - model-agnostic implementations named after the capability they serve
  (``moe.py``, ``state/short_conv.py``);
* ``candidates.py`` - candidate declarations (data only, currently Nemotron's Mamba2/MoE);
* the other flat modules are the declarations (``vendor.py``, ``global_.py``, ``catalog.py``)
  and the registry (``registry.py``, ``flags.py``).

Model association is never a directory: it is the ``covers``/``scope`` fields plus the model
manifest.  A model that lacks a capability takes it from ``capability/``; there is no per-model
family lookup.

Providers are implementations plus their five declarations (coverage, graphability,
parallelism, evidence, delete condition).  They import torch and the capability contracts,
never vLLM or vllm-ascend; installation belongs to ``tileinfer.bridge``.

There are no re-export shims for the pre-split flat paths.  A plan written before the split
still loads (its locators are just strings) but must be regenerated before use, because its
``impl`` locators point at paths that no longer exist.

The v2 operator tree was moved to ``legacy/v2/tileinfer/vllm/ops`` on 2026-11-16.  That path
(``tileinfer.vllm``) has no shim; v3 code must not reference it.
"""

from __future__ import annotations

from .catalog import ROUTE_O_PROVIDERS
from .global_ import GLOBAL_PROVIDERS
from .candidates import CANDIDATES, MAMBA2_STATE, NEMOTRON_MOE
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
