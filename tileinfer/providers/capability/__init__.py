"""Capability providers: implementations named after the capability they serve.

A module in this package is model-agnostic: ``moe`` implements the MoE routing/align/expert
semantics, ``state.short_conv`` implements a linear-state mixer.  Which model may use them is
declared in ``providers/catalog.py`` / ``providers/candidates.py``, not here.

Engine-free: torch and the capability contracts only; installation belongs to
``tileinfer.bridge``.
"""

from __future__ import annotations

__all__: list = []
