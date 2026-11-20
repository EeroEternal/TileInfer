"""The light half of MuseGlimmer: checkpoint config + ``AutoConfig`` registration.

This module must stay importable without vLLM: the startup path registers the config shim
before ``ModelConfig`` is built, and doing that must not drag in the whole parameter tree
(which also makes a registration failure look like a model failure).
"""

from __future__ import annotations

from typing import Any, Dict

from transformers import PretrainedConfig

MODEL_TYPE = "muse_glimmer"
MODEL_ARCH = "MuseGlimmerForConditionalGeneration"
__all__ = ["MuseGlimmerHFConfig", "MODEL_ARCH", "MODEL_TYPE", "register_config"]


# =============================================================================================


def _text_config(config: Any) -> Any:
    """MuseGlimmer checkpoints may nest the text config under ``text_config``
    (multimodal ``MuseGlimmerConfig``) or expose it directly
    (``MuseGlimmerTextConfig``)."""
    return getattr(config, "text_config", config)


class MuseGlimmerHFConfig(PretrainedConfig):
    """Carries the checkpoint's keys verbatim, turning the nested blocks into configs.

    ``config.json`` declares ``model_type: muse_glimmer`` with ``text_config`` and
    ``vision_config`` blocks plus ``image_token_id`` / ``video_token_id``.  ``PretrainedConfig``
    would store the blocks as plain dicts and vLLM's ``get_text_config()`` then fails with
    "does not have `num_attention_heads`" — so the sub-blocks are promoted to config objects,
    which is what transformers does for real checkpoints.
    """

    model_type = MODEL_TYPE

    def __init__(self, **kwargs: Any) -> None:
        # Phase-1 scope: only ``text_config`` is promoted.  The vision block is left as a
        # raw dict because transformers 5.5.4's strict dataclass validation rejects its
        # layer_types (``window_attention``, a Muse-only value) while building a plain
        # ``PretrainedConfig``; the text-only model never reads ``vision_config``.
        # Phase 2 (vision) must provide a proper vision config class instead.
        sub = kwargs.get("text_config")
        if isinstance(sub, dict):
            kwargs["text_config"] = PretrainedConfig(**sub)
        kwargs.setdefault("architectures", [MODEL_ARCH])
        super().__init__(**kwargs)


def register_config() -> Dict[str, str]:
    """Idempotently teach ``AutoConfig`` the ``muse_glimmer`` name."""
    from transformers import AutoConfig

    existing = getattr(AutoConfig, "_mapping", {}).get(MODEL_TYPE)
    if existing is MuseGlimmerHFConfig:
        return {"config": "already registered", "model_type": MODEL_TYPE}
    AutoConfig.register(MODEL_TYPE, MuseGlimmerHFConfig, exist_ok=True)
    return {"config": "registered", "model_type": MODEL_TYPE}
