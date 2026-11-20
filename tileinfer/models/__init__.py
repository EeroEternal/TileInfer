"""Model implementations that are **not** vLLM-aware (L1-adjacent).

Each subpackage is one architecture, written against plain ``torch`` so it can be constructed,
loaded and unit-tested on a CPU box with no vLLM and no NPU:

* ``tileinfer.models.state_layout`` — state shape/alignment helpers used by providers.
* ``tileinfer.models.lfm3`` — the LFM3 checkpoint/config compatibility shim.

DeepSeek-V4.1-Flash (``tileinfer.models.dsv41``) is research, not production: it moved to the
``tileinfer-research`` distribution (``research/src/tileinfer/models/dsv41``).  The optional
portion is picked up through ``TILEINFER_RESEARCH_SRC`` below.

Hard rule (mirrors ``docs/plan-vllm-native-backend.md`` §2): nothing under ``tileinfer/models``
imports ``vllm``, ``torch_npu`` or ``vllm_ascend``.  The v3 engine adapter lives in
``tileinfer/bridge/models/<arch>.py`` and imports *this* package, never the other way round.
The v2 adapter is archived at ``legacy/v2/tileinfer/vllm/models/<arch>.py``.
"""

from __future__ import annotations

import os

_RESEARCH_SRC = os.environ.get("TILEINFER_RESEARCH_SRC", "").strip()
if _RESEARCH_SRC:
    _overlay = os.path.join(_RESEARCH_SRC, "tileinfer", "models")
    if os.path.isdir(_overlay) and _overlay not in __path__:  # type: ignore[name-defined]
        __path__.append(_overlay)  # type: ignore[name-defined]

__all__ = ["lfm3", "state_layout"]
