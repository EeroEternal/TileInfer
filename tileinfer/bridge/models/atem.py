"""Deprecated location: the ATEM parser moved to :mod:`tileinfer.bridge.parsers.atem`.

Kept as a re-export so plans and scripts written before the move keep working.  New code and
new plans should name ``tileinfer.bridge.parsers.atem:AtemReasoningParser``.
"""

from __future__ import annotations

from ..parsers.atem import (  # noqa: F401
    SELF,
    USER,
    AtemReasoningParser,
)

__all__ = ["SELF", "USER", "AtemReasoningParser"]
