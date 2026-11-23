"""Deprecated location: the MoE capability implementation moved to
:mod:`tileinfer.providers.capability.moe`.

Kept because the v2 shims under ``legacy/v2`` import this module path and plans written before
the provider scope split name it as the implementation locator.  New code imports the
capability path directly.
"""

from __future__ import annotations

from .capability import moe as _impl

__all__ = [name for name in dir(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
