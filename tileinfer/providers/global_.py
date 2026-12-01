"""Global default providers (currently empty), keyed by provider name.

Keyed by name rather than capability because a capability can have more than one validated
replacement (for example one per model family or attention head dimension).  The decision
filters by capability + ``covers`` and breaks ties by ``priority`` then name.  Candidates and
route-O providers are model-scoped and must not become defaults for unrelated declarations.
The dict is kept mutable because tests and bring-up tools register a temporary default to
exercise the decision layer.
"""

from __future__ import annotations

from typing import Dict

from ..contracts.capabilities import ProviderSpec

GLOBAL_PROVIDERS: Dict[str, ProviderSpec] = {}

__all__ = ["GLOBAL_PROVIDERS"]
