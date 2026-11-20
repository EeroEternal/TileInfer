"""TileInfer: 补齐 vllm-ascend 的模型支持，让尚未支持或支持不完整的模型在昇腾上跑起来。

The production surface is deliberately small: the version, the decision/plan API, and the
bridge entry point.  The research SDK (``BatchAttention``, attention backends, kernels,
DeepSeek-V4.1, the serving/A-B tools) ships as the separate ``tileinfer-research``
distribution.  Its historical import paths stay valid from here, but they are resolved
lazily: importing the production package must never import a kernel, the engine, or the NPU
runtime.
"""

from __future__ import annotations

import importlib
import os
from typing import Any

from ._version import __version__

#: A separately installed research wheel puts its files *inside* the same ``tileinfer``
#: directory, so no path work is needed.  A dev checkout is different: set
#: ``TILEINFER_RESEARCH_SRC=<repo>/research/src`` (the repo ``conftest.py`` does it for pytest)
#: and the overlay is appended explicitly.  Deliberately no ``extend_path``: scanning
#: ``sys.path`` would also pick up a stale second checkout of the package, which is a silent
#: mix of two versions.
_RESEARCH_SRC = os.environ.get("TILEINFER_RESEARCH_SRC", "").strip()
if _RESEARCH_SRC:
    _overlay = os.path.join(_RESEARCH_SRC, "tileinfer")
    if os.path.isdir(_overlay) and _overlay not in __path__:  # type: ignore[name-defined]
        __path__.append(_overlay)  # type: ignore[name-defined]

#: Historical names, kept importable but resolved on first access.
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
