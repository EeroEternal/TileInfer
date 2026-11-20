"""Reasoning-channel parsers for out-of-tree checkpoints.

A parser is a bridge-layer object: it is registered into vLLM's ``ReasoningParserManager`` and
implemented against vLLM's ``ReasoningParser`` interface, so it lives next to the rest of the
engine-facing code rather than under ``manifests/`` or ``providers/``.

The historical location ``tileinfer.bridge.models.atem`` remains importable through a
re-export shim; plans written before the move keep loading.
"""

from __future__ import annotations

__all__: list = []
