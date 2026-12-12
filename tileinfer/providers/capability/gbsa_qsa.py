"""G2 compress for Qwen4 QSA: the vendor kernel on a group-sized grid instead of a row-sized one.

What it replaces
----------------
the vendor's ``_compress_qsa_groups_kernel`` (vllm-ascend, Qwen4 QSA) launched with
``grid = rows`` (3840 for a 4k prefill), although only ``rows / COMPRESS_RATIO`` rows are live:
the cost is per *program*, so 3/4 of the programs do nothing but still pay dispatch
(preflight: 4 early-exit variants 0.99-1.00x; grid cut 2.77-3.07x).

What this module does
---------------------
It does **not** re-implement the body.  ``_vendor_source()`` reads the vendor kernel's own source,
``transform_source()`` replaces exactly one line (``row = tl.program_id(0)`` -> a locator) and
inserts one argument, and the result is re-``triton.jit``-ed.  The body therefore stays byte
identical, which is what makes the output bitwise equal by construction rather than by testing.

The locator is a 12-step binary search over the per-request ``ceil(L/ratio)`` group prefix, so the
per-program work stays O(log num_requests) instead of a scan over requests (design R2).

Layering: this file is L4 (``providers/``) and stays engine-free - torch and triton only, no vllm
and no vllm-ascend.  The vendor source text and its two MRoPE constants are passed in by
``tileinfer/bridge/qwen4_gbsa.py``, which also owns installation, the fused-only gate and the
counters (same split as P1's ``bridge/qwen4_hc.py``).
"""
from __future__ import annotations

import inspect
import os
from typing import Any, Dict, Optional, Tuple

import torch

try:  # triton-ascend and CUDA triton share the API surface used here
    import triton
    import triton.language as tl

    _TRITON_MISSING = False
except Exception:  # pragma: no cover - a CPU-only box has no triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_MISSING = True

G2_SEARCH_STEPS = 12          # 2**12 requests; one constexpr, no runtime `log2`
_NATIVE_ANCHOR = "    row = tl.program_id(0)\n"
_SIGNATURE_ANCHOR = "    num_rows,\n    num_compressor_state_blocks,\n    num_requests,\n"

_LOCATOR = '''    # ---------------- G2 locator (generated; the body below is the vendor body) ----------------
    program = tl.program_id(0)
    # group_prefix is the **inclusive** cumsum of ceil(L_r/RATIO): find the first request whose
    # running total exceeds `program`.  Searching on the inclusive value (not the exclusive one)
    # is what makes empty requests harmless: an empty request has P[i] == P[i-1] and can never be
    # the first index above `program`, so it cannot swallow a real group.
    if program >= tl.load(group_prefix_ptr + num_requests - 1):
        return
    lo = 0
    hi = num_requests - 1
    for _step in tl.static_range(0, G2_SEARCH_STEPS):
        if lo < hi:
            mid = (lo + hi) // 2
            if tl.load(group_prefix_ptr + mid) > program:
                hi = mid
            else:
                lo = mid + 1
    request_index = lo
    group_base = tl.load(group_prefix_ptr + request_index - 1, mask=request_index > 0, other=0)
    group_index = program - group_base
    query_row_start = tl.load(query_start_loc_ptr + request_index)
    query_row_end = tl.load(query_start_loc_ptr + request_index + 1)
    first_position = tl.load(logical_positions_ptr + query_row_start)
    phase = (COMPRESS_RATIO - 1 - first_position % COMPRESS_RATIO) % COMPRESS_RATIO
    row = query_row_start + phase + COMPRESS_RATIO * group_index
    if (row >= query_row_end) | (group_index < 0):
        return
    # ---------------------------------- vendor body from here ----------------------------------
'''

_BUILD_ERROR: Optional[str] = None

# --------------------------------------------------------------------------------------------
# the TileLang arm (``gbsa_qsa_tl``), **off by default**
# --------------------------------------------------------------------------------------------
#: One switch for both kernels here (the prefix and the compressor): they are the same seam.
#:
#: **Default OFF, and it stays off for now** (policy review 2026-12-11,
#: ``docs/topics/step_ledger.md``).  Both kernels lose every measured case:
#: ``prefix.16req`` 2.274x, ``g2.decode`` 1.433x, ``g2.prefill`` 1.382x Triton
#: (``.work/qwen4/tl_port/bench_stage_kernels.json``, 11 rounds x 100 graph replays), so there is
#: no shape to default on and wiring the loser would be a regression.
#:
#: This is **not** an acceptable end state.  The residual-Triton table in that note carries the
#: root cause (a cross-block phase dependency: the prefix cumsum must finish before the locator
#: reads it, and the locator is a per-program binary search -- ``docs/optimization-registry.md``
#: §2.7.3 rejects the flat-grid recipe here), the route (multi-kernel TileLang with a GM
#: intermediate between the two phases, or AscendC if TileLang cannot express phase 2 efficiently)
#: and the dated gate that retires the Triton kernel.  ``=1`` stays as the A/B arm of that rewrite.
TL_ENV = "TILEINFER_QWEN4_GBSA_TL"
_TRUE = ("1", "true", "yes", "on")

_TL: Dict[str, Any] = {
    "module": None,
    "error": "",
    "calls": 0,
    "tl_calls": 0,
    "fallbacks": 0,
    "fallback_reason": "",
}


def tl_enabled(tl: Optional[bool] = None) -> bool:
    """Is the TileLang arm selected for this call?  Default **off**, unparseable = off."""
    if tl is not None:
        return bool(tl)
    return os.environ.get(TL_ENV, "").strip().lower() in _TRUE


def tl_module():
    """The TileLang arm module, imported on first use; ``None`` (plus a reason) if unavailable."""
    if _TL["module"] is not None or _TL["error"]:
        return _TL["module"]
    try:
        from . import gbsa_qsa_tl as module

        ok, why = module.available()
        if not ok:
            _TL["error"] = why
            return None
        _TL["module"] = module
    except Exception as exc:  # noqa: BLE001 - fail closed, publish the reason
        _TL["error"] = f"{type(exc).__name__}: {exc}"
        return None
    return _TL["module"]


def tl_state() -> Dict[str, Any]:
    """Which arm ran, and why.  Read by the tests and by the ``tileinfer plan:`` line."""
    return {
        "switch": TL_ENV,
        "enabled": tl_enabled(),
        "module": None if _TL["module"] is None else _TL["module"].__name__,
        "error": _TL["error"],
        "calls": _TL["calls"],
        "tl_calls": _TL["tl_calls"],
        "fallbacks": _TL["fallbacks"],
        "fallback_reason": _TL["fallback_reason"],
    }


def strip_decorators(src: str) -> str:
    """`inspect.getsource` keeps the ``@triton.jit`` line; the generated file adds its own."""
    lines = src.splitlines()
    while lines and lines[0].lstrip().startswith("@"):
        lines.pop(0)
    return "\n".join(lines) + "\n"


def build_g2_kernel(vendor_source: str, rotary_dim: int, mrope_h: int, mrope_w: int):
    """Generate and JIT the G2 kernel.  Raises on any anchor miss (fail-closed).

    The vendor source and its two constants come from the caller (``bridge/``), so this module
    stays engine-free: no vllm / vllm-ascend import anywhere in ``providers/``.
    """
    global _BUILD_ERROR
    import triton

    try:
        src = transform_source(strip_decorators(vendor_source))
        header = (
            "import triton\n"
            "import triton.language as tl\n\n"
            f"_FUSED_ROPE_DIM = {int(rotary_dim)}\n"
            f"_FUSED_MROPE_SECTIONS = (0, {int(mrope_h)}, {int(mrope_w)})\n\n"
            f"G2_SEARCH_STEPS = tl.constexpr({G2_SEARCH_STEPS})\n\n"
        )
        # Same process-private staging as the store pair: a fixed /tmp path is rewritten by the
        # other TP rank while this one imports it, and triton then cannot find the source.
        from . import _kernel_file

        module = _kernel_file.load_module("p2_g2_compress", header + src + "\n")
        kernel = triton.jit(module._compress_qsa_groups_g2)
        return kernel
    except Exception as exc:  # noqa: BLE001
        _BUILD_ERROR = f"{type(exc).__name__}: {exc}"
        raise


def transform_source(src: str) -> str:
    """The whole modification, as a pure string function (so it is testable on a CPU box)."""
    if _NATIVE_ANCHOR not in src:
        raise RuntimeError("vendor kernel no longer starts with `row = tl.program_id(0)`")
    if _SIGNATURE_ANCHOR not in src:
        raise RuntimeError("vendor kernel signature anchor not found")
    src = src.replace("def _compress_qsa_groups_kernel(", "def _compress_qsa_groups_g2(")
    src = src.replace(_SIGNATURE_ANCHOR, _SIGNATURE_ANCHOR + "    group_prefix_ptr,\n")
    src = src.replace(_NATIVE_ANCHOR, _LOCATOR)
    if "tl.program_id(0)" in src.split("vendor body from here", 1)[1]:
        raise RuntimeError("the vendor body itself reads program_id: G2 cannot relocate it")
    return src


_KERNEL = None
_KERNEL_KEY = None


def g2_kernel(vendor_source: str, rotary_dim: int, mrope_h: int, mrope_w: int):
    global _KERNEL, _KERNEL_KEY
    key = (len(vendor_source), int(rotary_dim), int(mrope_h), int(mrope_w))
    if _KERNEL is None or _KERNEL_KEY != key:
        _KERNEL = build_g2_kernel(vendor_source, rotary_dim, mrope_h, mrope_w)
        _KERNEL_KEY = key
    return _KERNEL


def available(vendor_source: Optional[str] = None, rotary_dim: int = 0,
              mrope_h: int = 0, mrope_w: int = 0) -> Tuple[bool, str]:
    if vendor_source is None:
        return not _TRITON_MISSING, _BUILD_ERROR or ""
    try:
        g2_kernel(vendor_source, rotary_dim, mrope_h, mrope_w)
    except Exception as exc:  # noqa: BLE001
        return False, f"G2 kernel unavailable: {type(exc).__name__}: {exc}"
    return True, ""


if not _TRITON_MISSING:

    @triton.jit
    def _prefix_kernel(query_start_loc_ptr, out_ptr, ratio, num_requests, BLOCK: tl.constexpr):
        i = tl.arange(0, BLOCK)
        valid = i < num_requests
        start = tl.load(query_start_loc_ptr + i, mask=valid, other=0)
        end = tl.load(query_start_loc_ptr + i + 1, mask=valid, other=0)
        groups = tl.where(valid, (end - start + ratio - 1) // ratio, 0)
        tl.store(out_ptr + i, tl.cumsum(groups, axis=0), mask=valid)

else:  # pragma: no cover
    _prefix_kernel = None


PREFIX_BLOCK = 256
"""Requests per prefix launch.  Beyond this the torch path is used (see ``group_prefix``)."""

_PREFIX_TORCH_ONLY = False


def group_prefix(query_start_loc: torch.Tensor, ratio: int,
                 tl: Optional[bool] = None) -> torch.Tensor:
    """**Inclusive** cumsum of ``ceil(L_r / ratio)`` - the grid's own ordering, on device.

    Inclusive rather than exclusive so a zero-length request (``P[i] == P[i-1]``) can never be
    the first index above a program and swallow that program's row.

    One tiny Triton launch instead of the four torch ops the obvious version needs: on this box a
    single small-op dispatch costs ~15-20 us of *host* time, and the measurement in
    ``P2_timing_decomp.json`` showed the torch chain at ~61 us/call - three quarters of the
    locator's total overhead.  The kernel also removes three temporary allocations.
    """
    num_requests = query_start_loc.numel() - 1
    if tl_enabled(tl) and num_requests > 0 and num_requests <= PREFIX_BLOCK \
            and query_start_loc.device.type == "npu":
        module = tl_module()
        if module is not None:
            try:
                out = module.group_prefix_tl(query_start_loc, ratio)
            except Exception as exc:  # noqa: BLE001 - fail closed onto the Triton arm
                _TL["fallbacks"] += 1
                _TL["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            else:
                _TL["tl_calls"] += 1
                return out
        else:
            _TL["fallbacks"] += 1
            _TL["fallback_reason"] = f"tilelang arm unavailable: {_TL['error']}"
    if (_PREFIX_TORCH_ONLY or num_requests <= 0 or num_requests > PREFIX_BLOCK
            or query_start_loc.device.type != "npu"):   # CPU box: no triton backend
        lengths = (query_start_loc[1:] - query_start_loc[:-1]).to(torch.int64)
        groups = (lengths + (ratio - 1)) // ratio
        return torch.cumsum(groups, 0).to(torch.int32)
    out = torch.empty(num_requests, dtype=torch.int32, device=query_start_loc.device)
    _prefix_kernel[(1,)](query_start_loc, out, int(ratio), int(num_requests),
                         BLOCK=PREFIX_BLOCK, num_warps=1)
    return out


def launch_g2(
    raw_keys, raw_positions, compressor_state_cache, rope_cache,
    compressor_state_block_table, token_to_req, query_start_loc,
    logical_positions, compressed_slots, pooled, first_positions,
    norm_weight, rotary_cache, compressed_cache,
    rows: int, ratio: int, num_compressor_state_blocks: int, num_requests: int,
    vendor_source: str, mrope_h: int, mrope_w: int,
    norm_eps: float = 1e-6, rotary_rows: int = 0, tl: Optional[bool] = None,
) -> None:
    """Same launch as the vendor's fused specialization, with the G2 grid.

    The prefix is computed here, **on every call**, so the prefix kernel is always part of the
    same stream region as the launch that consumes it.  A host-side cache would be wrong twice
    over: a bare kernel that rewrites ``query_start_loc`` does not bump ``_version`` (stale hit),
    and a hit during capture keeps the prefix kernel out of the graph, so replay would keep the
    captured values.  Cost of recomputing: ~3 us per call.
    """
    _TL["calls"] += 1
    if tl_enabled(tl):
        module = tl_module()
        if module is not None:
            ok, why = module.supported(
                raw_keys, raw_positions, compressor_state_cache, rope_cache,
                compressor_state_block_table, token_to_req, query_start_loc,
                logical_positions, compressed_slots, norm_weight, rotary_cache,
                compressed_cache, ratio, num_requests, rotary_cache.shape[1],
                mrope_h, mrope_w)
            if ok:
                try:
                    module.launch_g2_tl(
                        raw_keys, raw_positions, compressor_state_cache, rope_cache,
                        compressor_state_block_table, token_to_req, query_start_loc,
                        logical_positions, compressed_slots, norm_weight, rotary_cache,
                        compressed_cache,
                        rows=rows, ratio=ratio,
                        num_compressor_state_blocks=num_compressor_state_blocks,
                        num_requests=num_requests, rotary_dim=rotary_cache.shape[1],
                        mrope_h=mrope_h, mrope_w=mrope_w, norm_eps=norm_eps,
                        rotary_rows=rotary_rows)
                except Exception as exc:  # noqa: BLE001 - fail closed onto the Triton arm
                    _TL["fallbacks"] += 1
                    _TL["fallback_reason"] = f"{type(exc).__name__}: {exc}"
                else:
                    _TL["tl_calls"] += 1
                    return
            else:
                _TL["fallbacks"] += 1
                _TL["fallback_reason"] = why
        else:
            _TL["fallbacks"] += 1
            _TL["fallback_reason"] = f"tilelang arm unavailable: {_TL['error']}"
    prefix = group_prefix(query_start_loc, ratio)
    grid = -(-rows // ratio) + num_requests
    g2_kernel(vendor_source, rotary_cache.shape[1], mrope_h, mrope_w)[(grid,)](
        raw_keys, raw_positions, compressor_state_cache, rope_cache,
        compressor_state_block_table, token_to_req, query_start_loc,
        logical_positions, compressed_slots, pooled, first_positions,
        raw_keys.stride(0), raw_keys.stride(2),
        raw_positions.stride(0), raw_positions.stride(2),
        compressor_state_cache.stride(0), compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0), rope_cache.stride(1), rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0), pooled.stride(2),
        first_positions.stride(0), first_positions.stride(1),
        rows, num_compressor_state_blocks, num_requests,
        prefix,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=ratio,
        HEAD_DIM=raw_keys.shape[2],
        BLOCK_D=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=True,
        norm_weight_ptr=norm_weight,
        rotary_cache_ptr=rotary_cache,
        compressed_cache_ptr=compressed_cache,
        ROTARY_CACHE_ROWS=rotary_rows or rotary_cache.shape[0],
        ROTARY_CACHE_STRIDE=rotary_cache.stride(0),
        COMPRESSED_STRIDE_BLOCK=compressed_cache.stride(0),
        COMPRESSED_STRIDE_TOKEN=compressed_cache.stride(1),
        COMPRESSED_STRIDE_DIM=compressed_cache.stride(3),
        COMPRESSED_PAGE_SIZE=compressed_cache.shape[1],
        COMPRESSED_NUM_SLOTS=compressed_cache.shape[0] * compressed_cache.shape[1],
        NORM_EPS=norm_eps,
        FUSE_NORM_STORE=True,
        ROTARY_DIM=rotary_cache.shape[1],
        num_warps=4,
    )
