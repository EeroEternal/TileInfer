"""Deprecated package: Nemotron providers moved to :mod:`tileinfer.providers.models.nemotron`."""

from __future__ import annotations

from ..models.nemotron import CANDIDATES, MAMBA2_STATE, NEMOTRON_MOE, PROVIDERS_BY_NAME
from . import mamba2

__all__ = [
    "MAMBA2_STATE",
    "NEMOTRON_MOE",
    "CANDIDATES",
    "PROVIDERS_BY_NAME",
    "mamba2",
]
