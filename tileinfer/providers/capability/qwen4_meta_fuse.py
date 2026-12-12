"""Qwen4 decode **meta fuse** (A0): the per-step dedup check moves ahead of the integer chain.

What it replaces
----------------
``vllm_ascend/models/qwen4_exp/input_adapter.py`` calls two preparation methods **once per QSA
layer** (10 layers per decode step, ``prepare_attention_metadata``).  Both methods carry a
per-step dedup cache -- ``prepared_this_step`` -- and both **compute first and look up second**:

* ``_prepare_lightning``: three integer launches (``floor_divide`` / ``remainder`` /
  ``clamp_max``) plus the ``common`` dict are built *before* ``prepared_this_step.get``;
* ``_prepare_gbsa``: the int64 cast, ``visible`` and ``counts`` (8 launches with the gather) are
  built *before* the same lookup.

Ten layers share one ``signature`` (the layer constants are one global config and both cache
objects are shared by prefix), so nine of those ten blocks are recomputations of a result that is
already in the dict.  The vendor's own allocation trace proves the dedup already hits
(``torch.zeros`` at ``input_adapter.py:369`` runs once per step while the method runs ten times).

A0 is the **pure move**: the cache lookup happens first, and the fused branch returns before a
single integer operator is dispatched -- ``110`` launches per step become ``11``, with no new
operator, no new transfer, no new buffer and **no numeric change** (the same integer expressions
run, on the same tensors, once instead of ten times).  See ``docs/design/qwen4_meta_fuse.md``
§5.1/§6 and ``docs/notes/qwen4-meta-fuse.md`` for the anchors and fail-closed conditions.

Layering
--------
This file is L4 (``providers/``) and stays engine-free: it imports nothing but ``torch`` (and
``numpy`` lazily, for the A1 reference transcription).  The vendor source text comes from
``tileinfer/bridge/qwen4_meta_fuse.py``, which also owns reading the source, the transform, the
class binding, the switches and the counters (same split as ``qwen4_step_prep.py``).

``gbsa_visible_counts_torch`` / ``gbsa_visible_counts_numpy`` are the transcriptions design §6.2
requires for the A1 arm (CPU numpy + one H2D).  A0 does not use them; they exist so the five
semantics that are easy to lose -- int64 promotion, ``clamp_min(0)`` in int64, negative-index
wraparound, floor division of a non-negative value, and narrowing after the minimum -- are
written down once and tested, instead of being re-derived by whoever runs A1.
"""

from __future__ import annotations

from typing import Any, Sequence, Tuple

import torch

#: Capability name.  The declaration lives in ``providers/candidates.py`` (``QWEN4_META_FUSE``).
NAME = "tileinfer.qwen4_meta_fuse"

#: Install switch: opt in.  Default off -- the device judgement (design §8) has not been run.
ENV_ENABLE = "TILEINFER_QWEN4_META_FUSE"
#: Rollback switch; takes precedence over ``ENV_ENABLE`` and never imports the vendor module.
ENV_DISABLE = "TILEINFER_DISABLE_QWEN4_META_FUSE"

#: The two vendor methods this capability binds, in the order the installer reports them.
TARGET_METHODS: Tuple[str, str] = ("_prepare_lightning", "_prepare_gbsa")

#: Integer launches the moved block performs per call, from design §3.1 (``110 = 10 x (3 + 8)``).
#: Counted, never timed: ``dupes_skipped`` is the number of launches a cache hit avoided.
LIGHTNING_OPS_PER_CALL = 3
GBSA_OPS_PER_CALL = 8

#: Design §6.2.  Kept as text so it can be copied into a manifest verbatim; a reader of the
#: manifest must not have to open this file to know which semantics the A1 transcription owes.
NUMERIC_CONTRACT: Tuple[str, ...] = (
    "torch.minimum(int64, int32) promotes to int64: both sides are cast to int64 before the "
    "compare",
    "positions.add(1).clamp_min(0) is evaluated in int64 (logical_positions is int64)",
    ("a negative request index wraps: seq_lens[-1] addresses the last request; never clip(idx, "
     "0, n-1)"),
    ("floor_divide rounds toward negative infinity; visible is clamped to >= 0 first, so numpy "
     "'//' is the same operator here"),
    "the narrowing point is the vendor's: minimum first (int64), then .to(torch.int32)",
)


def gbsa_visible_counts_torch(
    raw: Any,
    positions: torch.Tensor,
    rows: int,
    max_groups: int,
    ratio: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transcription of the vendor's ``visible``/``counts`` block (``_prepare_gbsa``).

    Byte-for-byte the same expressions, kept in one place so the A1 numpy arm has an oracle that
    is written in the same language as the code it replaces.  ``raw`` supplies ``token_to_req``
    and ``seq_lens`` exactly as the vendor method's argument does.
    """
    token_to_req = raw.token_to_req[:rows].to(torch.int64)
    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        raw.seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(ratio)
    counts = counts.clamp_max(int(max_groups))
    return visible, counts


def gbsa_visible_counts_numpy(
    token_to_req: Any,
    positions: Any,
    seq_lens: Any,
    rows: int,
    max_groups: int,
    ratio: int,
) -> Tuple[Any, Any]:
    """A1 reference: the same five lines on the host, with design §6.2's semantics explicit.

    ``token_to_req`` / ``positions`` / ``seq_lens`` are array-likes (numpy or a CPU tensor); the
    result is ``(visible int32, counts int32)`` in numpy.  ``numpy`` is imported lazily so a box
    without it can still import this module for the A0 seam.
    """
    import numpy as np

    idx = np.asarray(token_to_req)[: int(rows)].astype(np.int64, copy=False)
    pos = np.asarray(positions)[: int(rows)].astype(np.int64, copy=False)
    lens = np.asarray(seq_lens).astype(np.int64, copy=False)
    # (2)+(3): +1 and clamp in int64; ``lens[idx]`` keeps the negative-index wraparound because
    # numpy indexes from the end for negative integers -- clipping idx to 0 would be wrong.
    promoted = np.maximum(pos + np.int64(1), np.int64(0))
    # (1): both sides int64 before the compare, so the result is int64 rather than int32.
    visible64 = np.minimum(promoted, lens[idx])
    if visible64.size:
        if int(visible64.max()) > 2**31 - 1:  # pragma: no cover - not reachable at these shapes
            raise OverflowError("visible does not fit int32")
    # (5): narrow exactly where the vendor narrows, after the minimum.
    visible = visible64.astype(np.int32)
    # (4): non-negative dividend, so ``//`` is floor division like ``floor_divide``.
    counts = visible // np.int32(int(ratio))
    # ``clamp_max`` is ``min`` with a scalar; keep int32 like the vendor's chain.
    counts = np.minimum(counts, np.int32(int(max_groups)))
    return visible, counts


def launch_budget(layers: int) -> Tuple[int, int]:
    """``(before, after)`` integer launches per step for ``layers`` QSA layers.

    ``before = layers x (3 + 8)``; ``after`` is one of each block because nine of ten signatures
    are duplicates.  Returned as a pair so a test can pin ``110 -> 11`` without hard-coding it.
    """
    per_layer = LIGHTNING_OPS_PER_CALL + GBSA_OPS_PER_CALL
    return int(layers) * per_layer, per_layer


def numeric_contract_lines() -> Sequence[str]:
    """The contract as a list (manifest/JSON friendly).  Never raises."""
    return list(NUMERIC_CONTRACT)


__all__ = [
    "ENV_DISABLE",
    "ENV_ENABLE",
    "GBSA_OPS_PER_CALL",
    "LIGHTNING_OPS_PER_CALL",
    "NAME",
    "NUMERIC_CONTRACT",
    "TARGET_METHODS",
    "gbsa_visible_counts_numpy",
    "gbsa_visible_counts_torch",
    "launch_budget",
    "numeric_contract_lines",
]
