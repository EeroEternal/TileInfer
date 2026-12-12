"""Prefill Union raw-group path: drop the pack kernel without changing the op contract.

The native prefill path is::

    LightningIndexerV2 -> pack_qsa_group_indices_npu -> QsaUnionInputs

``pack`` writes the selected group IDs into the first ``block_topk`` columns of a
``[rows, block_topk + compress_ratio - 1]`` buffer, and the three trailing columns
hold the current incomplete-group token tail.  Prefill ``QsaUnionInputs`` only reads
the first ``block_topk`` columns: its kernel filters group IDs with
``group < visible_lengths // compress_ratio`` and re-derives the tail from
``visible_lengths`` itself.  The tail columns are a decode/MTP contract, not a
prefill one.

The indexer already leaves ``-1`` in every column at or past the row's complete
group count (verified on the 950PR: 3840-row prefill, 1,441,280 complete slots,
zero valid indices beyond them).  Union drops negative IDs, so copying the raw
indexer output into the first ``block_topk`` columns is bitwise equivalent to
running pack for prefill-only steps.  It also removes one launch and pack's
per-row scalar divisions.

This module is engine-free: it only decides when the substitution is legal and
performs the copy.  ``tileinfer.bridge.qwen4_gbsa_union`` owns the vendor patch,
the step gate and the evidence counters.
"""

from __future__ import annotations

from typing import Any, Tuple

import torch


def is_prefill_only_plan(plan: Any) -> bool:
    """True when this step sends every request through the Union prefill path.

    A mixed prefill/decode step keeps the vendor pack because its decode spans
    still need the three explicit tail columns.  ``None`` is the decode/capture
    sentinel.
    """
    if plan is None:
        return False
    if not getattr(plan, "union_batches", ()):
        return False
    return not getattr(plan, "decode_spans", ())


def copy_raw_groups(
    block_indices: torch.Tensor,
    out: torch.Tensor,
    block_topk: int,
    rows: int | None = None,
) -> Tuple[int, int]:
    """Copy raw indexer groups into the packed buffer's group columns.

    ``out`` is the caller's packed view (``[rows, block_topk + ratio - 1]``); its
    tail columns are intentionally left untouched because prefill Union never
    reads them.  Returns ``(rows, block_topk)`` for the caller's counters.
    """
    if block_indices.ndim != 2 or out.ndim != 2:
        raise ValueError("raw group fusion requires rank-2 group and output tensors")
    if block_topk <= 0:
        raise ValueError("block_topk must be positive")
    if block_indices.shape[1] != block_topk:
        raise ValueError(
            f"raw group width {block_indices.shape[1]} != block_topk {block_topk}"
        )
    if rows is None:
        rows = int(block_indices.shape[0])
    if rows < 0 or rows > block_indices.shape[0] or rows > out.shape[0]:
        raise ValueError("raw group row count exceeds the buffers")
    if out.shape[1] < block_topk:
        raise ValueError(
            f"packed buffer width {out.shape[1]} < block_topk {block_topk}"
        )
    if not rows:
        return 0, block_topk
    out[:rows, :block_topk].copy_(block_indices[:rows, :block_topk])
    return rows, block_topk


__all__ = ["is_prefill_only_plan", "copy_raw_groups"]
