"""Checkpoint identity: which declaration a local checkpoint directory belongs to.

The startup path needs the model's own ``config.json`` *before* vLLM builds ``ModelConfig``
and before ``transformers`` knows a private ``model_type``.  Reading the JSON directly keeps
that step free of both: no transformers import, no engine import, no registration ordering
problem.  The lookup key order is architecture first, then ``model_type`` (including a nested
``text_config``), because the architecture is what vLLM resolves and the one string a
checkpoint always carries.

A checkpoint that matches nothing returns ``None``; that is a supported outcome ("not a
declared model"), not an error.  An explicit ``TILEINFER_MANIFEST`` override is honoured but
must name a known declaration - a typo raises instead of silently disabling adaptation.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

from .registry import MANIFESTS

CONFIG_NAME = "config.json"


def read_checkpoint_config(model: str) -> Optional[Dict[str, Any]]:
    """The raw ``config.json`` of a local checkpoint directory, or ``None``.

    A repo id (``org/model``) or a single file is not a local checkpoint: resolving it would
    require downloading, which must not happen inside a startup hook.  Those return ``None``
    and the caller stays on the vendor path until a local path is given.
    """
    if not model or not os.path.isdir(model):
        return None
    path = os.path.join(model, CONFIG_NAME)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def identity_keys(config: Dict[str, Any]) -> Tuple[str, ...]:
    """Lookup keys a config advertises, in priority order, de-duplicated."""
    keys = [str(arch) for arch in (config.get("architectures") or []) if arch]
    model_type = config.get("model_type")
    if model_type:
        keys.append(str(model_type))
    text = config.get("text_config")
    if isinstance(text, dict) and text.get("model_type"):
        keys.append(str(text["model_type"]))
    return tuple(dict.fromkeys(keys))


def manifest_for_config(
    config: Optional[Dict[str, Any]], override: Optional[str] = None
) -> Tuple[Optional[Any], str]:
    """``(manifest, matched_key)`` for a checkpoint config, or ``(None, "")``.

    Raises :class:`KeyError` only for a bad explicit override: that is a user error worth
    stopping for.  Implicit mismatches are not errors.
    """
    if override:
        return MANIFESTS[override], override
    if config is None:
        return None, ""
    for key in identity_keys(config):
        manifest = MANIFESTS.get(key)
        if manifest is not None:
            return manifest, key
    return None, ""


def manifest_for_checkpoint(
    model: str, override: Optional[str] = None
) -> Tuple[Optional[Any], Optional[Dict[str, Any]]]:
    """Convenience: read a local checkpoint and resolve its declaration."""
    config = read_checkpoint_config(model)
    manifest, _key = manifest_for_config(config, override)
    return manifest, config


__all__ = [
    "identity_keys",
    "manifest_for_checkpoint",
    "manifest_for_config",
    "read_checkpoint_config",
]
