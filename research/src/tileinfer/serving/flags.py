"""Compatibility re-export: the A/B switch reader now lives in the production package.

The v3 provider path (``tileinfer.providers.capability.moe``) needs the switches, so the implementation
moved to :mod:`tileinfer.providers.flags`.  The old import path is kept for research scripts
and legacy A/B code, which are not packaged with the production wheel.
"""

from __future__ import annotations

from tileinfer.providers.flags import (  # noqa: F401
    FLAG_DIR,
    flag,
    set_switch,
    watch_enabled,
)

__all__ = ["FLAG_DIR", "flag", "watch_enabled", "set_switch"]
