"""Fuse QSA compress with the raw-key / rope-position ring stores.

The vendor sequence is::

    qsa_compress_groups_with_ratio(...)   # reads the old ring, writes compressed cache
    qsa_store_cache_rows(raw_ring, ...)   # writes the new raw keys
    qsa_store_cache_rows(rope_ring, ...)  # writes the new rope positions

The ring writes must follow every compress reader: ``circular_qsa_slot_mapping`` leaves
``-1`` for all rows except each request's last ``capacity`` rows, so the store is small
but the vendor launches one program per row (4K prefill -> 3840 programs mostly masked).
Fusing requires a *global* ordering between the compress readers and the ring writers;
a normal Triton grid has more programs than AIV cores, so a grid-wide barrier is not
valid.  This provider launches a persistent kernel (grid = AIV core count), runs the
vendor compress body in a strided loop, synchronises all vector cores, then writes the
raw/rope ring rows.  The input ``token_k``/``position_rows`` buffers are the staging
source; the barrier is the staging boundary, so no extra copy is needed.

Only the fused-norm-store path (``compressed_cache`` present, BF16 head 128, rotary 64)
is supported; every other case keeps the vendor sequence.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

try:
    import triton
    import triton.language as tl

    _TRITON_MISSING = False
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_MISSING = True

_NATIVE_ANCHOR = "    row = tl.program_id(0)\n"
_SIGNATURE_ANCHOR = "    num_requests,\n"

_KERNEL = None
_KERNEL_KEY = None
_BUILD_ERROR: Optional[str] = None


def strip_decorators(src: str) -> str:
    lines = src.splitlines()
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    return "\n".join(lines) + "\n"


def transform_source(src: str) -> str:
    """Pure string transform (unit-testable on a CPU box)."""
    src = strip_decorators(src)
    if _NATIVE_ANCHOR not in src:
        raise RuntimeError("vendor kernel no longer starts with `row = tl.program_id(0)`")
    src = src.replace("def _compress_qsa_groups_kernel(", "def _compress_qsa_groups_store(")
    src = src.replace(_SIGNATURE_ANCHOR, _SIGNATURE_ANCHOR + "    raw_slots_ptr,\n    raw_num_slots,\n    raw_page_size,\n", 1)
    if src.count("STORE_RAW_POSITIONS") == 0:
        anchor = "    ROTARY_DIM: tl.constexpr = _FUSED_ROPE_DIM,"
        if anchor not in src:
            raise RuntimeError("vendor kernel lost the ROTARY_DIM default")
        src = src.replace(
            anchor,
            anchor + "\n    STORE_RAW_POSITIONS: tl.constexpr = True,",
        )
    idx = src.index(_NATIVE_ANCHOR)
    head = src[:idx]
    body = src[idx + len(_NATIVE_ANCHOR):]
    body = "\n".join(("    " + line) if line.strip() else line for line in body.splitlines()) + "\n"
    loop = (
        "    program = tl.program_id(0)\n"
        "    num_programs = tl.num_programs(0)\n"
        "    for row in tl.range(program, num_rows, num_programs):\n"
    )
    store = '''
    sync_block_all("all_vector", 0)
    sdims = tl.arange(0, BLOCK_D)
    pdims = tl.arange(0, 4)
    for row in tl.range(program, num_rows, num_programs):
        slot = tl.load(raw_slots_ptr + row, mask=row < num_rows, other=-1)
        valid = (row < num_rows) & (slot >= 0) & (slot < raw_num_slots)
        safe = tl.minimum(tl.maximum(slot, 0), raw_num_slots - 1).to(tl.int64)
        block = safe // raw_page_size
        token = safe % raw_page_size
        kvals = tl.load(
            raw_keys_ptr + row * stride_raw_row + sdims * stride_raw_dim,
            mask=valid & (sdims < HEAD_DIM), other=0.0,
        )
        tl.store(
            compressor_state_cache_ptr
            + block * stride_compressor_state_block
            + token * stride_compressor_state_token
            + sdims * stride_compressor_state_dim,
            kvals, mask=valid & (sdims < HEAD_DIM),
        )
        if STORE_RAW_POSITIONS:
            pvals = tl.load(
                raw_positions_ptr + row * stride_raw_positions_row
                + pdims * stride_raw_positions_dim,
                mask=valid & (pdims < 3), other=0,
            )
            tl.store(
                rope_cache_ptr + block * stride_rope_block
                + token * stride_rope_token + pdims * stride_rope_dim,
                pvals, mask=valid & (pdims < 3),
            )
'''
    body_start = src.index(_NATIVE_ANCHOR) + len(_NATIVE_ANCHOR)
    if "tl.program_id" in src[body_start:]:
        raise RuntimeError("the vendor body itself reads program_id: cannot relocate it")
    return head + loop + body + store


def build_kernel(vendor_source: str, rotary_dim: int, mrope_h: int, mrope_w: int):
    global _BUILD_ERROR
    import triton

    try:
        src = transform_source(vendor_source)
        header = (
            "import triton\n"
            "import triton.language as tl\n"
            "from triton.language.extra.cann.extension import sync_block_all\n\n"
            f"_FUSED_ROPE_DIM = {int(rotary_dim)}\n"
            f"_FUSED_MROPE_SECTIONS = (0, {int(mrope_h)}, {int(mrope_w)})\n\n"
        )
        from . import _kernel_file

        module = _kernel_file.load_module("p2_compress_store", header + src + "\n")
        return triton.jit(module._compress_qsa_groups_store)
    except Exception as exc:  # noqa: BLE001
        _BUILD_ERROR = f"{type(exc).__name__}: {exc}"
        raise


def kernel(vendor_source: str, rotary_dim: int, mrope_h: int, mrope_w: int):
    global _KERNEL, _KERNEL_KEY
    key = (len(vendor_source), int(rotary_dim), int(mrope_h), int(mrope_w))
    if _KERNEL is None or _KERNEL_KEY != key:
        _KERNEL = build_kernel(vendor_source, rotary_dim, mrope_h, mrope_w)
        _KERNEL_KEY = key
    return _KERNEL


def available(vendor_source: Optional[str] = None) -> Tuple[bool, str]:
    if _TRITON_MISSING:
        return False, "triton is unavailable"
    if vendor_source is None:
        return True, ""
    try:
        transform_source(vendor_source)
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""


def _aiv_count() -> int:
    return int(triton.runtime.driver.active.utils.get_aivector_core_num())


def launch(
    raw_keys: torch.Tensor,
    raw_positions: torch.Tensor,
    compressor_state_cache: torch.Tensor,
    rope_cache: Optional[torch.Tensor],
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    norm_weight: torch.Tensor,
    rotary_cache: torch.Tensor,
    compressed_cache: torch.Tensor,
    raw_slots: torch.Tensor,
    *,
    vendor_source: str,
    compress_ratio: int,
    norm_eps: float = 1e-6,
    mrope_h: int = 11,
    mrope_w: int = 10,
) -> None:
    rows = int(token_to_req.numel())
    if rows == 0:
        return
    if raw_keys.ndim != 3 or raw_keys.shape[1] != 1:
        raise ValueError("raw keys must be [rows, 1, head]")
    rot_rows = int(rotary_cache.shape[0])
    rope_arg = rope_cache if rope_cache is not None else compressor_state_cache
    k = kernel(vendor_source, rotary_cache.shape[1], mrope_h, mrope_w)
    k[(_aiv_count(),)](
        raw_keys, raw_positions, compressor_state_cache, rope_arg,
        compressor_state_block_table, token_to_req, query_start_loc,
        logical_positions, compressed_slots, raw_keys, raw_positions[:, 0],
        raw_keys.stride(0), raw_keys.stride(2),
        raw_positions.stride(0), raw_positions.stride(2),
        compressor_state_cache.stride(0), compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_arg.stride(0), rope_arg.stride(1), rope_arg.stride(3),
        compressor_state_block_table.stride(0),
        raw_keys.stride(0), raw_keys.stride(2),
        raw_positions.stride(0), raw_positions.stride(2),
        rows, compressor_state_cache.shape[0], int(query_start_loc.numel() - 1),
        raw_slots, compressor_state_cache.shape[0] * compressor_state_cache.shape[1],
        compressor_state_cache.shape[1],
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=int(compress_ratio),
        HEAD_DIM=raw_keys.shape[2],
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        LOAD_ROPE_POSITIONS=rope_cache is not None,
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache,
        ROTARY_CACHE_ROWS=rot_rows,
        ROTARY_CACHE_STRIDE=rotary_cache.stride(0),
        COMPRESSED_STRIDE_BLOCK=compressed_cache.stride(0),
        COMPRESSED_STRIDE_TOKEN=compressed_cache.stride(1),
        COMPRESSED_STRIDE_DIM=compressed_cache.stride(3),
        COMPRESSED_PAGE_SIZE=compressed_cache.shape[1],
        COMPRESSED_NUM_SLOTS=compressed_cache.shape[0] * compressed_cache.shape[1],
        NORM_EPS=float(norm_eps),
        FUSE_NORM_STORE=True,
        ROTARY_DIM=rotary_cache.shape[1],
        MROPE_SECTION_H=int(mrope_h),
        MROPE_SECTION_W=int(mrope_w),
        STORE_RAW_POSITIONS=rope_cache is not None,
        num_warps=4,
    )


__all__ = ["available", "build_kernel", "transform_source", "launch"]
