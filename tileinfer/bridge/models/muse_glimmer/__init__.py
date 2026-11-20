"""MuseGlimmer: light registration in front, parameter tree behind it.

``register_config`` and ``register_models`` live here and import nothing from vLLM at module
level; the class is registered by its stable path
``tileinfer.bridge.models.muse_glimmer:MuseGlimmerForConditionalGeneration`` and resolved
lazily through :func:`__getattr__`, so the start-up registration path never imports the
parameter tree.
"""

from __future__ import annotations

from typing import Any, Dict

from .config import MODEL_ARCH, MODEL_TYPE, MuseGlimmerHFConfig, register_config

__all__ = [
    "MODEL_ARCH",
    "MODEL_TYPE",
    "MuseGlimmerForConditionalGeneration",
    "MuseGlimmerHFConfig",
    "register_config",
    "register_models",
]


def register_models(registry: Any = None) -> Dict[str, object]:
    """Register the architecture by path; importing the model is deferred until resolution."""
    info: Dict[str, object] = {
        "arch": MODEL_ARCH,
        "class_path": f"tileinfer.bridge.models.muse_glimmer:{MODEL_ARCH}",
        "registered": False,
        "detail": "",
    }
    details = []
    try:
        details.append(str(register_config()))
    except Exception as exc:  # noqa: BLE001 - a plugin step must never abort the boot
        details.append(f"config registration raised {exc!r}")
    try:
        if registry is None:
            from vllm.model_executor.models.registry import ModelRegistry

            registry = ModelRegistry
        registry.register_model(MODEL_ARCH, f"tileinfer.bridge.models.muse_glimmer:{MODEL_ARCH}")
        info["registered"] = True
        details.append(f"registered {MODEL_ARCH} -> tileinfer.bridge.models.muse_glimmer")
    except Exception as exc:  # noqa: BLE001 - a plugin step must never abort the boot
        details.append(f"registration failed: {exc!r}")
    info["detail"] = "; ".join(details)
    return info


def __getattr__(name: str) -> Any:
    """Resolve the heavy model class lazily, keeping the old import path working."""
    if name == "MuseGlimmerForConditionalGeneration":
        from .runtime import MuseGlimmerForConditionalGeneration

        return MuseGlimmerForConditionalGeneration
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
