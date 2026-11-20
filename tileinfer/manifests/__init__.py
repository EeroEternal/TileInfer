"""One declaration per model.

Adding a model is adding a module here and one registry line; it is never a change to the
decision layer.  The declaration says what the model needs; it never says who provides it.
"""

from __future__ import annotations

from .checkpoint import (
    identity_keys,
    manifest_for_checkpoint,
    manifest_for_config,
    read_checkpoint_config,
)
from .lfm3_1_7 import LAYER_TYPES as LFM3_LAYER_TYPES
from .lfm3_1_7 import LFM3_1_7
from .qwen3_6 import LAYER_TYPES, QWEN3_6
from .registry import MANIFESTS, find_manifest

__all__ = [
    "MANIFESTS",
    "QWEN3_6",
    "LFM3_1_7",
    "LAYER_TYPES",
    "LFM3_LAYER_TYPES",
    "find_manifest",
    "identity_keys",
    "manifest_for_checkpoint",
    "manifest_for_config",
    "read_checkpoint_config",
]
