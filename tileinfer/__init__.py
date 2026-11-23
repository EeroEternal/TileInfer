"""TileInfer: 补齐 vllm-ascend 的模型支持，让尚未支持或支持不完整的模型在昇腾上跑起来。

The production surface is deliberately small: the version, the decision/plan API, and the
bridge entry point.  The research SDK (``BatchAttention``, attention backends, kernels,
DeepSeek-V4.1, the serving/A-B tools) ships as the separate ``tileinfer-research``
distribution.  Its historical import paths stay valid here when it is installed, but they are
resolved lazily: importing the production package must never import a kernel, the engine, or
the NPU runtime.
"""

from __future__ import annotations

import importlib
from typing import Any

from ._version import __version__

#: Historical names, kept importable but resolved on first access.  The production package
#: itself never scans ``research/`` or any other checkout: when the optional research
#: distribution is installed, its files land next to this one under the same ``tileinfer``
#: directory, and only an explicit attribute access reaches them.
_RESEARCH_EXPORTS = {
    "BatchAttention": ("tileinfer.attention", "BatchAttention"),
    "AttentionMode": ("tileinfer.metadata", "AttentionMode"),
    "PageTable": ("tileinfer.metadata", "PageTable"),
    "RaggedMetadata": ("tileinfer.metadata", "RaggedMetadata"),
    "AttentionPlan": ("tileinfer.plan", "AttentionPlan"),
    "TileSchedule": ("tileinfer.plan", "TileSchedule"),
    "WorkspaceManager": ("tileinfer.plan", "WorkspaceManager"),
    "have_tilelang": ("tileinfer.utils", "have_tilelang"),
    "is_npu_available": ("tileinfer.utils", "is_npu_available"),
    "resolve_device": ("tileinfer.utils", "resolve_device"),
}

__all__ = ["__version__", *_RESEARCH_EXPORTS]


def __getattr__(name: str) -> Any:
    target = _RESEARCH_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute = target
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:  # pragma: no cover - exercised by the no-research test
        raise ImportError(
            f"{name!r} needs the optional 'tileinfer-research' distribution or one of its "
            f"dependencies (pip install tileinfer-research); v3 serving does not need it: {exc}"
        ) from exc
    value = getattr(module, attribute)
    globals()[name] = value
    return value


def __dir__() -> list:
    return sorted(__all__)
