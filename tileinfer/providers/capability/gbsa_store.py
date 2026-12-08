"""P2 ③: two `_store_qsa_rows_kernel` launches → one (M1: K/V, M2: raw/rope).

Design: `.work/qwen4/design/P2_GBSA_PLAN.md` §3.3.  Four launches per layer live in two model
modules, so 4→1 is structurally impossible without touching site-packages; 4→2 is not: the two
launches inside each module share one `slot_mapping` and one row count.

The merged kernel is a **pure copy** - no arithmetic, so the only correctness question is
"does segment B write exactly what the second launch wrote".  Both segments keep their own
`valid` predicate and their own `safe_slot` clamp (Triton-Ascend validates addresses before
applying the store mask, `QSA_KERN:94-98`), and program order stays row-ascending so a
duplicated slot still has the same winner.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

MERGED_KERNEL_SOURCE = '''
import triton
import triton.language as tl


def _store_rows_pair_kernel(
    cache_a_ptr, slots_a_ptr, rows_a_ptr,
    stride_a_block, stride_a_token, stride_a_dim, stride_a_row, stride_a_rdim,
    num_rows_a, num_blocks_a,
    cache_b_ptr, slots_b_ptr, rows_b_ptr,
    stride_b_block, stride_b_token, stride_b_dim, stride_b_row, stride_b_rdim,
    num_rows_b, num_blocks_b,
    WIDTH_A: tl.constexpr, BLOCK_A: tl.constexpr, PAGE_A: tl.constexpr, PAD_SLOT_ID_A: tl.constexpr,
    WIDTH_B: tl.constexpr, BLOCK_B: tl.constexpr, PAGE_B: tl.constexpr, PAD_SLOT_ID_B: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    # ---------------- segment A (the first launch of the pair) ----------------
    dims_a = tl.arange(0, BLOCK_A)
    slot_a = tl.load(slots_a_ptr + row, mask=row < num_rows_a, other=PAD_SLOT_ID_A)
    capacity_a = num_blocks_a * PAGE_A
    valid_a = (row < num_rows_a) & (slot_a >= 0) & (slot_a < capacity_a)
    safe_a = tl.minimum(tl.maximum(slot_a, 0), capacity_a - 1).to(tl.int64)
    values_a = tl.load(
        rows_a_ptr + row * stride_a_row + dims_a * stride_a_rdim,
        mask=valid_a & (dims_a < WIDTH_A), other=0,
    )
    tl.store(
        cache_a_ptr + safe_a // PAGE_A * stride_a_block
        + safe_a % PAGE_A * stride_a_token + dims_a * stride_a_dim,
        values_a,
        mask=valid_a & (dims_a < WIDTH_A),
    )
    # ---------------- segment B (the second launch) ----------------
    dims_b = tl.arange(0, BLOCK_B)
    slot_b = tl.load(slots_b_ptr + row, mask=row < num_rows_b, other=PAD_SLOT_ID_B)
    capacity_b = num_blocks_b * PAGE_B
    valid_b = (row < num_rows_b) & (slot_b >= 0) & (slot_b < capacity_b)
    safe_b = tl.minimum(tl.maximum(slot_b, 0), capacity_b - 1).to(tl.int64)
    values_b = tl.load(
        rows_b_ptr + row * stride_b_row + dims_b * stride_b_rdim,
        mask=valid_b & (dims_b < WIDTH_B), other=0,
    )
    tl.store(
        cache_b_ptr + safe_b // PAGE_B * stride_b_block
        + safe_b % PAGE_B * stride_b_token + dims_b * stride_b_dim,
        values_b,
        mask=valid_b & (dims_b < WIDTH_B),
    )
'''

_KERNEL = None
_BUILD_ERROR: Optional[str] = None


def paired_kernel():
    """``triton.jit`` needs the function to live in a real file, so the source is materialised."""
    global _KERNEL, _BUILD_ERROR
    if _KERNEL is None:
        import triton

        from . import _kernel_file

        try:
            # Process-private directory + unique file name.  A fixed ``/tmp/gbsa_store_pair.py``
            # raced across TP ranks: one rank rewrote the file between another rank's
            # ``exec_module`` and triton's ``inspect.getsource``, and that rank fell back to the
            # vendor store with "ValueError: @jit functions should be defined in a Python file".
            module = _kernel_file.load_module("gbsa_store_pair", MERGED_KERNEL_SOURCE)
        except Exception as exc:  # noqa: BLE001
            _BUILD_ERROR = f"{type(exc).__name__}: {exc}"
            raise
        # the file defines the plain function; decorating twice raises
        # "TypeError: ... got JITFunction", so jit it here exactly once
        _KERNEL = triton.jit(module._store_rows_pair_kernel)
    return _KERNEL


def available() -> Tuple[bool, str]:
    try:
        paired_kernel()
    except Exception as exc:  # noqa: BLE001
        return False, f"merged store kernel unavailable: {type(exc).__name__}: {exc}"
    return True, ""


def _normalise(cache, slot_mapping, rows):
    # Mirror `_store_qsa_cache_rows`/`qsa_store_cache_rows` exactly: a 3-D row tensor is
    # sliced to one head, and *both* of its strides go to the kernel.  The row tensor can be a
    # stride-0 broadcast (`canonical_qsa_rope_positions` returns (tokens, 1, 3) with strides
    # (1, 0, 0)), where reading with the cache's dim stride would walk memory instead of
    # broadcasting - that bug produced (p, p+1, p+2) instead of (p, p, p).
    if rows.ndim == 3:
        rows = rows[:, 0]
    slot_mapping = slot_mapping.reshape(-1)
    num_updates = min(slot_mapping.shape[0], rows.shape[0])
    return cache, slot_mapping[:num_updates], rows[:num_updates], num_updates


def store_rows_pair(cache_a, slot_mapping_a, rows_a, cache_b, slot_mapping_b, rows_b) -> None:
    """One launch writing what ``qsa_store_cache_rows(a)`` + ``qsa_store_cache_rows(b)`` wrote."""
    import triton

    cache_a, slots_a, rows_a, n_a = _normalise(cache_a, slot_mapping_a, rows_a)
    cache_b, slots_b, rows_b, n_b = _normalise(cache_b, slot_mapping_b, rows_b)
    num_rows = max(n_a, n_b)
    if not num_rows:
        return
    paired_kernel()[(num_rows,)](
        cache_a, slots_a, rows_a,
        cache_a.stride(0), cache_a.stride(1), cache_a.stride(3),
        rows_a.stride(0), rows_a.stride(1),
        n_a, cache_a.shape[0],
        cache_b, slots_b, rows_b,
        cache_b.stride(0), cache_b.stride(1), cache_b.stride(3),
        rows_b.stride(0), rows_b.stride(1),
        n_b, cache_b.shape[0],
        WIDTH_A=cache_a.shape[3], BLOCK_A=triton.next_power_of_2(cache_a.shape[3]),
        PAGE_A=cache_a.shape[1], PAD_SLOT_ID_A=-1,
        WIDTH_B=cache_b.shape[3], BLOCK_B=triton.next_power_of_2(cache_b.shape[3]),
        PAGE_B=cache_b.shape[1], PAD_SLOT_ID_B=-1,
        num_warps=4,
    )
