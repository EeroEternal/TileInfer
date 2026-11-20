"""Deprecated compatibility shim for the old vendor-table location.

The vendor catalogue moved to :mod:`tileinfer.providers.vendor` when provider lookup was
unified behind :mod:`tileinfer.providers.registry`.  Deploy scripts and bring-up tools that
still import ``tileinfer.resolve.vendor.VENDOR_PROVIDERS`` keep working; new code should call
``providers.registry.vendor_provider`` instead of reading the table directly.
"""

from __future__ import annotations

from ..providers.vendor import VENDOR_PROVIDERS

__all__ = ["VENDOR_PROVIDERS"]
