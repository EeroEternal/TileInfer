"""Deprecated location: moved to :mod:`tileinfer.providers.capability.state.short_conv`."""

from __future__ import annotations

from ..capability.state import short_conv as _impl

__all__ = [name for name in dir(_impl) if not name.startswith("_")]


def __getattr__(name: str):
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return dir(_impl)
