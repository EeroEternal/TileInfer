"""Version-adaptive resolution of upstream symbols that moved between vLLM releases.

The bridge may only name an upstream import path once (``docs/development-rules.md`` §1:
only ``tileinfer/bridge/`` imports vLLM), and upstream moves symbols between releases.
Concentrating the *paths* here means a stack upgrade is a change to :data:`CANDIDATES`,
not a hunt through the bridge for every stale ``from vllm...`` line.

Contract:

* Every resolver returns the object (or ``None``) and **never raises**: a missing symbol is
  data the caller reports as a seam/detail string.  ``require_*`` raises with every path it
  tried, for callers that must fail closed.
* Nothing here imports vLLM at module import time.  The import happens on the first call,
  which is always inside the bridge's install path.
* The resolution is memoised per process, so wrapping twice is cheap and the recorded
  evidence (``resolution_report()``) is what actually ran.

Paths currently covered (vLLM 0.23 → 0.34, vllm-ascend 0.23 → 0.34):

============================  =======================================  ==============================
symbol                        old location                             new location
============================  =======================================  ==============================
``DeltaMessage``              vllm.entrypoints.openai.engine.protocol  vllm.entrypoints.generate.base.protocol
``GPUModelRunner``            vllm.v1.worker.gpu_model_runner           vllm.v1.worker.gpu.model_runner
``CudagraphDispatcher``       vllm.v1.cudagraph_dispatcher             *removed*; CudaGraphManager
``NPUModelRunner``            vllm_ascend.worker.model_runner_v1        vllm_ascend.worker.v2.model_runner
``select_experts``            vllm_ascend.ops.fused_moe.experts_selector  vllm_ascend.ops.fused_moe.experts_selector
                                                                       (added back in 0.34 as a
                                                                       re-export of routed_experts)
``AscendUnquantizedFusedMoEMethod``  vllm_ascend.ops.fused_moe.fused_moe  vllm_ascend.ops.fused_moe.routed_experts
``RoutedExperts`` / ``FusedMoE``  (upstream MoE containers, for the entry-point probe)
``NemotronHConfig``           vllm.transformers_utils.configs.nemotron_h  *removed* (transformers owns it)
============================  =======================================  ==============================
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, Iterable, Optional, Tuple

#: ``symbol -> (module, attr)`` candidates, most recent first.  The ``attr`` defaults to the
#: symbol name; a re-export moves under the same name unless a tuple says otherwise.
CANDIDATES: Dict[str, Tuple[Tuple[str, str], ...]] = {
    "DeltaMessage": (
        ("vllm.entrypoints.generate.base.protocol", "DeltaMessage"),
        ("vllm.entrypoints.openai.engine.protocol", "DeltaMessage"),
        ("vllm.entrypoints.openai.protocol", "DeltaMessage"),
    ),
    "GPUModelRunner": (
        ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
    ),
    "CudagraphDispatcher": (
        ("vllm.v1.cudagraph_dispatcher", "CudagraphDispatcher"),
    ),
    "CudaGraphManager": (
        ("vllm.v1.worker.gpu.cudagraph_utils", "ModelCudaGraphManager"),
        ("vllm.v1.worker.gpu.cudagraph_utils", "CudaGraphManager"),
    ),
    "NPUModelRunner": (
        ("vllm_ascend.worker.v2.model_runner", "NPUModelRunner"),
        ("vllm_ascend.worker.model_runner_v1", "NPUModelRunner"),
    ),
    "AscendUnquantizedFusedMoEMethod": (
        ("vllm_ascend.ops.fused_moe.routed_experts", "AscendUnquantizedFusedMoEMethod"),
        ("vllm_ascend.ops.fused_moe.fused_moe", "AscendUnquantizedFusedMoEMethod"),
    ),
    "select_experts": (
        ("vllm_ascend.ops.fused_moe.experts_selector", "select_experts"),
        ("vllm_ascend.ops.fused_moe.routed_experts", "select_experts"),
    ),
    "FusedExpertsResult": (
        ("vllm_ascend.ops.fused_moe.moe_comm_method", "FusedExpertsResult"),
    ),
    "NemotronHConfig": (
        ("vllm.transformers_utils.configs.nemotron_h", "NemotronHConfig"),
        ("transformers.models.nemotron_h.configuration_nemotron_h", "NemotronHConfig"),
    ),
    "RoutedExperts": (
        ("vllm.model_executor.layers.fused_moe.routed_experts", "RoutedExperts"),
        ("vllm.model_executor.layers.fused_moe", "RoutedExperts"),
    ),
    "FusedMoE": (
        ("vllm.model_executor.layers.fused_moe.layer", "FusedMoE"),
        ("vllm.model_executor.layers.fused_moe", "FusedMoE"),
    ),
    "UnquantizedFusedMoEMethod": (
        ("vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method",
         "UnquantizedFusedMoEMethod"),
    ),
}

#: Runner module names that may hold the live ``NPUModelRunner``, for the late hook that reads
#: ``sys.modules`` instead of importing (importing it during install cycles through ops).
NPU_RUNNER_MODULES: Tuple[str, ...] = (
    "vllm_ascend.worker.v2.model_runner",
    "vllm_ascend.worker.model_runner_v1",
)

_CACHE: Dict[str, Any] = {}
_TRIED: Dict[str, list] = {}


def _lookup(symbol: str) -> Tuple[Optional[Any], str]:
    """``(object, "module:attr")`` for the first importable candidate, or ``(None, detail)``."""
    tried = []
    for module, attr in CANDIDATES.get(symbol, ()):
        tried.append(f"{module}.{attr}")
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # ModuleNotFoundError, ImportError, and platform import errors
            tried[-1] += f" ({type(exc).__name__})"
            continue
        obj = getattr(mod, attr, None)
        if obj is not None:
            return obj, f"{module}.{attr}"
        tried[-1] += " (absent)"
    _TRIED[symbol] = tried
    return None, "; ".join(tried) or "no candidates"


def resolve(symbol: str) -> Optional[Any]:
    """The upstream object named ``symbol``, or ``None`` when this stack does not have it."""
    if symbol in _CACHE:
        return _CACHE[symbol]
    obj, where = _lookup(symbol)
    _CACHE[symbol] = obj
    _CACHE[f"{symbol}.__where__"] = where
    return obj


def where(symbol: str) -> str:
    """The ``module:attr`` that :func:`resolve` used (or the list of paths it tried)."""
    resolve(symbol)
    return _CACHE.get(f"{symbol}.__where__", "")


def require(symbol: str) -> Any:
    """Like :func:`resolve`, but raise with the paths tried — for fail-closed callers."""
    obj = resolve(symbol)
    if obj is None:
        raise ImportError(
            f"{symbol} is not available on this vLLM/vllm-ascend stack; tried {where(symbol)}"
        )
    return obj


def resolve_many(*symbols: str) -> Tuple[Any, ...]:
    """Resolve several symbols; ``None`` for each one that is missing."""
    return tuple(resolve(symbol) for symbol in symbols)


def cudagraph_dispatch() -> Tuple[Optional[type], str]:
    """``(class, api)`` for the object that decides "graph or eager" for one batch.

    ``api`` is ``"dispatcher"`` for the ≤0.2x ``CudagraphDispatcher`` (returns
    ``(mode, descriptor)``) and ``"manager"`` for the 0.34 ``CudaGraphManager`` (returns a
    single ``BatchExecutionDescriptor``).  The two are not interchangeable; the caller adapts.
    """
    cls = resolve("CudagraphDispatcher")
    if cls is not None:
        return cls, "dispatcher"
    cls = resolve("CudaGraphManager")
    if cls is not None:
        return cls, "manager"
    return None, ""

def npu_runner_module() -> Optional[Any]:
    """The vllm-ascend module that defines ``NPUModelRunner``, or ``None``.

    Some hooks patch a *module-level* symbol (the GDN metadata-builder tuple, the
    ``update_cos_sin`` helper) rather than the class, so they need the module object.
    """
    for name in NPU_RUNNER_MODULES:
        try:
            return importlib.import_module(name)
        except Exception:
            continue
    return None


def npu_runner_class() -> Optional[Any]:
    """The live ``NPUModelRunner`` class, from wherever this release keeps it."""
    return resolve("NPUModelRunner")


def resolution_report() -> Dict[str, str]:
    """``symbol -> used path (or tried paths)`` for everything resolved so far."""
    report = {}
    for symbol in CANDIDATES:
        if symbol in _CACHE:
            report[symbol] = str(_CACHE.get(f"{symbol}.__where__", ""))
    return report


def preload(symbols: Iterable[str] = ()) -> Dict[str, bool]:
    """Resolve (and record) a list of symbols; ``symbol -> available``."""
    return {symbol: resolve(symbol) is not None for symbol in symbols}


__all__ = [
    "CANDIDATES",
    "NPU_RUNNER_MODULES",
    "npu_runner_class",
    "npu_runner_module",
    "cudagraph_dispatch",
    "preload",
    "require",
    "resolution_report",
    "resolve",
    "resolve_many",
    "where",
]
