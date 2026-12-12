"""TileLang ports of the two step-prep kernels (env-gated, **default off**).

What this replaces
------------------
``qwen4_step_prep.py`` carries two ``@triton.jit`` kernels:

1. ``_build_qsa_metadata_kernel`` — the fused QSA metadata builder.  In this repo it is not a
   copy of the vendor kernel but a *source transform* of it (``transform_source`` deletes the
   three CUDA PDL intrinsics and re-``jit``-s the rest), so its arithmetic is upstream vLLM's.
   Per-token: a binary search over ``query_start_loc`` -> ``token_to_req`` / ``logical_positions``
   / ``visible_blocks`` / ``slot_mapping``, plus an optional 256-wide "k-work" tile that builds a
   per-request work prefix (inclusive cumsum of ``ceil``-style group counts) and maps each work
   item to its ``(request, work_in_request)`` pair.
2. ``_tileinfer_visible_counts_kernel`` — the 12-op integer block of ``_prepare_gbsa``:
   ``visible = min(max(pos+1, 0), seq_lens[req])``, ``counts = min(visible // ratio, max_groups)``
   with the int32->int64 promotion of ``torch.minimum`` and the negative-index wraparound kept.

This module re-implements both as TileLang-ascend kernels.  Nothing here is on the default path:
``qwen4_step_prep.enabled_tl()`` reads ``TILEINFER_STEP_PREP_TL`` (``1|true|yes|on``), and with it
unset every call still goes through the Triton arms unchanged.

Kernel shape
------------
Both kernels are *scalar* work, not tile work, so they are written as SIMT kernels
(``T.SimtVF``): one thread per row for the row-wise parts, a single thread for the sequential
parts (the work prefix).  Each block owns a fixed number of tiles and the block count is a
build-time constant, so one compiled kernel serves **every** runtime shape — the extents are
symbolic and the true counts arrive as scalar arguments.  That matters here: ``rows`` takes a new
value for every prefill chunk, and a per-shape compile would stall the host for seconds mid-run.

Two deliberate differences from the Triton arms, both fail-safe:

* out-of-contract ``token_to_req`` values (``< -num_reqs`` or ``>= num_reqs``) are clamped before
  the ``seq_lens`` gather here, where Triton would form an out-of-buffer pointer.  In contract
  (which every production caller honours) the two are identical.
* a ``None`` k-work buffer is a *compile-time* variant here (``has_work=False``) exactly as it is
  a constexpr variant in Triton; there is no runtime branch.

No ``from __future__ import annotations``: TileLang resolves the ``T.Tensor`` annotations at
definition time.
"""

import math
import os
from typing import Any, Dict, Optional, Tuple

import torch

#: Selects this module over the Triton arms in ``qwen4_step_prep``.  Unset = off.
TL_ENV = "TILEINFER_STEP_PREP_TL"
_TRUE = ("1", "true", "yes", "on")

#: Host g++ 10.3 has no ``std::bit_cast``; ``tl_templates/ascend/numeric_limits.h`` needs it.
#: Same host-toolchain flag every TileLang kernel in this repo compiles with.
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

try:  # a CPU-only box has no tilelang; the module must still import
    import tilelang
    import tilelang.ascend.language as T

    _TL = True
    _TL_ERR = ""
except Exception as exc:  # pragma: no cover - environment dependent
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TL = False
    _TL_ERR = f"{type(exc).__name__}: {exc}"

__all__ = [
    "COMPILE_FLAGS",
    "TL_ENV",
    "available",
    "build_qsa_metadata_tl",
    "enabled",
    "launch_visible_counts_tl",
    "metadata_cfg",
    "visible_cfg",
]


def enabled(tl: Optional[bool] = None) -> bool:
    """``TILEINFER_STEP_PREP_TL`` resolved to a bool, default **off**.

    ``tl`` is the explicit override the tests and the A/B bench use; ``None`` means "ask the
    environment".  An unparseable value is off (fail closed) -- a mis-spelled switch must never
    arm an unvalidated kernel.
    """
    if tl is not None:
        return bool(tl)
    return os.environ.get(TL_ENV, "").strip().lower() in _TRUE


def available() -> Tuple[bool, str]:
    if not _TL:
        return False, f"tilelang is not importable here: {_TL_ERR}"
    try:
        if not bool(torch.npu.is_available()):
            return False, "torch.npu.is_available() is False"
    except Exception as exc:  # noqa: BLE001
        return False, f"torch_npu is not usable: {type(exc).__name__}: {exc}"
    return True, ""


# --------------------------------------------------------------------------------------------
# kernel 1: visible / counts (row-wise, one thread per row)
# --------------------------------------------------------------------------------------------

_VIS_CACHE: Dict[Tuple[int, int], Any] = {}


def visible_cfg(rows: int) -> Tuple[int, int]:
    """``(grid, block)`` for ``rows`` rows.

    ``block`` is the rows one block covers in one pass and ``grid * block`` is the compiled
    capacity, so the pair is chosen from the row count's next power of two: one block for a decode
    batch (the production shape, 16 rows) and up to 32 blocks for an 8192-token prefill chunk.
    ``grid*block`` must cover ``rows``; the wrapper asserts it.
    """
    block = 256
    tiles = max(1, -(-int(rows) // block))
    grid = 1
    while grid < tiles:
        grid *= 2
    return min(grid, 32), block


def _build_visible_counts(grid: int, block: int, threads: int):
    M = T.symbolic("M")
    S = T.symbolic("S")

    @T.prim_func
    def main(T2R: T.Tensor((M,), "int32"),
             POS: T.Tensor((M,), "int64"),
             SEQ: T.Tensor((S,), "int32"),
             VIS: T.Tensor((M,), "int32"),
             CNT: T.Tensor((M,), "int32"),
             num_rows: T.int32,
             num_reqs: T.int32,
             ratio: T.int32,
             max_groups: T.int32):
        with T.Kernel(grid) as bx:
            with T.SimtVF(threads=threads):
                for j in T.Parallel(block):
                    i = bx * block + j
                    if i < num_rows:
                        req = T2R[i]
                        safe = req + num_reqs if req < 0 else req
                        # keep the gather in-buffer even for an out-of-contract row; in contract
                        # this clamp is a no-op (see the module docstring).
                        safe = T.max(T.min(safe, num_reqs - 1), 0)
                        seq = SEQ[safe]
                        # torch.minimum promotes the int32 side, so the compare is int64.
                        p = POS[i] + T.Cast("int64", 1)
                        p = T.max(p, T.Cast("int64", 0))
                        p = T.min(p, T.Cast("int64", seq))
                        vis = T.Cast("int32", p)
                        VIS[i] = vis
                        CNT[i] = T.min(vis // ratio, max_groups)

    return main


def _visible_kernel(grid: int, block: int):
    key = (grid, block)
    kern = _VIS_CACHE.get(key)
    if kern is None:
        if not _TL:
            raise RuntimeError(f"tilelang is not importable here: {_TL_ERR}")
        kern = tilelang.compile(_build_visible_counts(grid, block, min(block, 128)),
                                out_idx=None, compile_flags=COMPILE_FLAGS)
        _VIS_CACHE[key] = kern
    return kern


def launch_visible_counts_tl(
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    rows: int,
    max_groups: int,
    ratio: int,
    out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """TileLang arm of ``qwen4_step_prep.launch_visible_counts``: same contract, same values."""
    if positions.device.type != "npu":
        raise RuntimeError("visible/counts TileLang launch needs an npu device")
    rows = int(rows)
    grid, block = visible_cfg(rows)
    if rows > grid * block:
        raise ValueError(f"visible/counts: rows={rows} exceeds capacity {grid * block}")
    if positions.dtype != torch.int64 or token_to_req.dtype != torch.int32:
        raise ValueError("visible/counts: positions must be int64 and token_to_req int32")
    if seq_lens.dtype != torch.int32:
        raise ValueError("visible/counts: seq_lens must be int32")
    if out is None:
        visible = torch.empty(rows, dtype=torch.int32, device=positions.device)
        counts = torch.empty(rows, dtype=torch.int32, device=positions.device)
    else:
        visible, counts = out
    _visible_kernel(grid, block)(
        token_to_req[:rows], positions[:rows], seq_lens, visible, counts,
        rows, int(seq_lens.numel()), int(ratio), int(max_groups),
    )
    return visible, counts


# --------------------------------------------------------------------------------------------
# kernel 2: the QSA metadata builder
# --------------------------------------------------------------------------------------------

_META_CACHE: Dict[Tuple[Any, ...], Any] = {}

#: Worst-case token tiles / work tiles the compiled buckets cover.
_TOKEN_BLOCK = 128
_WORK_BLOCK = 256

#: ``query_start_loc`` rows one compiled kernel can hold.  Requests are capped at
#: ``max_num_seqs`` (tens in every measured window), so 256 leaves two orders of magnitude of
#: head-room; a larger batch makes the arm decline and the seam falls back to Triton instead of
#: reading past the staged vector.
_REQ_CAP_MIN = 256


def metadata_cfg(num_tokens: int, max_num_work: int) -> Tuple[int, int, int, int]:
    """``(grid, token_tiles, work_tiles, req_cap)``.

    ``grid * token_tiles`` token tiles of 128 rows and ``grid * work_tiles`` work tiles of 256
    items must cover ``num_tokens`` / ``max_num_work``.  The decode shape (16 rows) gets a single
    block -- the smallest possible launch; a prefill chunk gets 32.
    """
    token_tiles_needed = max(1, -(-int(num_tokens) // _TOKEN_BLOCK))
    work_tiles_needed = max(1, -(-int(max_num_work) // _WORK_BLOCK))
    if token_tiles_needed <= 1 and work_tiles_needed <= 1:
        grid, token_tiles, work_tiles = 1, 1, 1
    else:
        grid = 32
        token_tiles = max(1, -(-token_tiles_needed // grid))
        work_tiles = max(1, -(-work_tiles_needed // grid))
    return grid, token_tiles, work_tiles, _REQ_CAP_MIN


def _build_metadata(grid: int, token_tiles: int, work_tiles: int, req_cap: int,
                    circular: bool, compressed: bool, has_work: bool,
                    cs_dtype: str, bt_dtype: str):
    M = T.symbolic("M")       # token rows
    CM = T.symbolic("CM")     # caller's slot buffer (>= token rows)
    R = T.symbolic("R")       # num_reqs
    R1 = T.symbolic("R1")     # num_reqs + 1
    W = T.symbolic("W")       # block-table columns
    WK = T.symbolic("WK")     # k-work rows
    tb = _TOKEN_BLOCK
    wb = _WORK_BLOCK

    @T.prim_func
    def main(QSL: T.Tensor((R1,), "int32"),
             SEQ: T.Tensor((R,), "int32"),
             CSLOT: T.Tensor((CM,), cs_dtype),
             BT: T.Tensor((R, W), bt_dtype),
             T2R: T.Tensor((M,), "int32"),
             LPOS: T.Tensor((M,), "int64"),
             VIS: T.Tensor((M,), "int32"),
             SLOT: T.Tensor((M,), "int64"),
             KWORK: T.Tensor((WK, 2), "int32"),
             num_reqs: T.int32,
             num_mapped: T.int32,
             num_tokens: T.int32,
             max_work: T.int32,
             nsteps: T.int32,
             wsteps: T.int32,
             ncols: T.int32,
             ratio: T.int32,
             sbs: T.int32,
             ring: T.int32):
        with T.Kernel(grid) as bx:
            qsh = T.alloc_shared((req_cap,), "int32")
            seqsh = T.alloc_shared((req_cap,), "int32")
            wend = T.alloc_shared((req_cap,), "int32")
            rcur = T.alloc_shared((tb,), "int32")
            wcur = T.alloc_shared((wb,), "int32")
            tot = T.alloc_shared((1,), "int32")

            # One guarded load of the two per-request vectors per block: the binary search below
            # then runs out of UB instead of issuing a dependent GM read per step per row.
            with T.SimtVF(threads=128):
                for r in T.Parallel(req_cap):
                    qsh[r] = QSL[r] if r <= num_reqs else 0
                    seqsh[r] = SEQ[r] if r < num_reqs else 0

            # ---------------- token tiles: metadata for TOKEN_BLOCK rows each ----------------
            for t in T.serial(token_tiles):
                with T.SimtVF(threads=tb):
                    for j in T.Parallel(tb):
                        ti = (bx + t * grid) * tb + j
                        if ti < num_tokens:
                            req = T2R[ti]
                            mapped = ti < num_mapped
                            search = T.min(ti, num_mapped - 1)
                            # last query start at or before this token (same descending search
                            # as the Triton arm; `candidate` never exceeds 2*num_reqs)
                            rcur[j] = 0
                            for s in T.serial(nsteps):
                                cand = rcur[j] + (1 << (nsteps - s - 1))
                                cidx = T.min(cand, req_cap - 1)
                                cstart = qsh[cidx] if (cand < num_reqs) else (num_mapped + 1)
                                if (cand < num_reqs) and (cstart <= search):
                                    rcur[j] = cand
                            ri = rcur[j]
                            qs = qsh[ri] if mapped else 0
                            qe = qsh[ri + 1] if mapped else 0
                            sq = seqsh[ri] if mapped else 0
                            lp = sq - (qe - qs) + ti - qs
                            lp = lp if mapped else -1
                            T2R[ti] = ri if mapped else 0
                            LPOS[ti] = T.Cast("int64", lp)
                            vis = T.min((lp + 1) // ratio, sq // ratio)
                            VIS[ti] = T.max(vis, 0)
                            if circular:
                                # raw ring: one slot per token inside the request's own ring
                                valid = mapped and (lp >= 0) and (ti + ring >= qe) \
                                    and (ncols > 0)
                                rr = T.max(T.min(ri, num_reqs - 1), 0)
                                pb = BT[rr, 0] if valid else -1
                                valid = valid and (pb > 0)
                                slot = pb * ring + (lp % ring)
                                SLOT[ti] = T.Cast("int64", slot) if valid else T.Cast("int64", -1)
                            if compressed:
                                # compressed cache: one slot per *completed* group
                                cp = T.max(lp, 0) // ratio
                                lb = cp // sbs
                                valid = mapped and (lp >= 0) and ((lp + 1) % ratio == 0) \
                                    and (lb < ncols)
                                rr = T.max(T.min(ri, num_reqs - 1), 0)
                                cb = T.max(T.min(lb, ncols - 1), 0)
                                pb = BT[rr, cb] if valid else T.Cast(bt_dtype, -1)
                                valid = valid and (pb >= 0)
                                cs = CSLOT[ti] if mapped else T.Cast(cs_dtype, -1)
                                valid = valid and (cs >= 0)
                                slot = pb * sbs + (cp % sbs)
                                SLOT[ti] = T.Cast("int64", slot) if valid else T.Cast("int64", -1)

            # ---------------- work tiles: the k-work prefix, 256 items each -----------------
            if has_work:
                for t in T.serial(work_tiles):
                    with T.SimtVF(threads=1):
                        if (bx + t * grid) * wb < max_work:
                            # inclusive cumsum of per-request work counts, in request order
                            tot[0] = 0
                            for r in T.serial(num_reqs):
                                ql = qsh[r + 1] - qsh[r]
                                ch = seqsh[r] - ql
                                ng = seqsh[r] // ratio - ch // ratio
                                wc = T.max(ng, 1) if ql > 0 else 0
                                tot[0] = tot[0] + wc
                                wend[r] = tot[0]
                    with T.SimtVF(threads=min(wb, 128)):
                        for j in T.Parallel(wb):
                            work = (bx + t * grid) * wb + j
                            if work < max_work:
                                active = work < tot[0]
                                wcur[j] = 0
                                for s in T.serial(wsteps):
                                    cand = wcur[j] + (1 << (wsteps - s - 1))
                                    widx = T.min(cand - 1, req_cap - 1)
                                    cstart = wend[widx] if (cand < num_reqs) else 0
                                    if active and (cand < num_reqs) and (cstart <= work):
                                        wcur[j] = cand
                                rq = wcur[j]
                                owner = wend[rq - 1] if rq > 0 else 0
                                KWORK[work, 0] = rq if active else -1
                                KWORK[work, 1] = (work - owner) if active else -1

    return main


def _metadata_kernel(cfg: Tuple[int, int, int, int], circular: bool, compressed: bool,
                     has_work: bool, cs_dtype: str, bt_dtype: str):
    key = (cfg, circular, compressed, has_work, cs_dtype, bt_dtype)
    kern = _META_CACHE.get(key)
    if kern is None:
        if not _TL:
            raise RuntimeError(f"tilelang is not importable here: {_TL_ERR}")
        grid, token_tiles, work_tiles, req_cap = cfg
        kern = tilelang.compile(
            _build_metadata(grid, token_tiles, work_tiles, req_cap, circular, compressed,
                            has_work, cs_dtype, bt_dtype),
            out_idx=None, compile_flags=COMPILE_FLAGS)
        _META_CACHE[key] = kern
    return kern


def _dtype_name(t: torch.Tensor) -> str:
    if t.dtype == torch.int32:
        return "int32"
    if t.dtype == torch.int64:
        return "int64"
    raise ValueError(f"unsupported dtype {t.dtype}")


def metadata_supported(num_reqs: int, block_table: torch.Tensor,
                       common_slot_mapping: Optional[torch.Tensor]) -> Tuple[bool, str]:
    """Contract of the TileLang arm; anything outside it stays on the Triton path."""
    if not _TL:
        return False, f"tilelang is not importable here: {_TL_ERR}"
    if int(num_reqs) + 1 > _REQ_CAP_MIN:
        return False, f"num_reqs={num_reqs} exceeds the compiled request capacity {_REQ_CAP_MIN}"
    if block_table.dim() != 2 or not block_table.is_contiguous():
        return False, "block_table must be a contiguous 2-D tensor"
    if block_table.dtype not in (torch.int32, torch.int64):
        return False, f"block_table dtype {block_table.dtype} is not int32/int64"
    if common_slot_mapping is not None:
        if common_slot_mapping.dtype not in (torch.int32, torch.int64):
            return False, f"slot_mapping dtype {common_slot_mapping.dtype} is not int32/int64"
        if not common_slot_mapping.is_contiguous():
            return False, "slot_mapping must be contiguous"
    return True, ""


def build_qsa_metadata_tl(
    common_attn_metadata: Any,
    token_to_req_buffer: torch.Tensor,
    logical_positions_buffer: torch.Tensor,
    visible_blocks_buffer: torch.Tensor,
    slot_mapping_buffer: torch.Tensor,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer: Optional[torch.Tensor] = None,
    request_capacity: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop-in for ``qwen4_step_prep.make_build_qsa_metadata``'s callable, TileLang arm.

    The returned tuple and the four written buffers are byte-identical to the Triton arm's
    (same binary search, same integer ordering, same masks); ``slot_mapping`` is *not* rewritten
    when neither the circular nor the compressed rule applies, exactly like upstream.
    """
    num_tokens = int(common_attn_metadata.num_actual_tokens)
    num_mapped_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
    num_reqs = int(common_attn_metadata.query_start_loc.shape[0]) - 1
    token_to_req = token_to_req_buffer[:num_tokens]
    logical_positions = logical_positions_buffer[:num_tokens]
    visible_blocks = visible_blocks_buffer[:num_tokens]
    slot_mapping = slot_mapping_buffer[:num_tokens]
    assert num_reqs > 0

    if num_tokens == 0 and k_work_metadata_buffer is None:
        return token_to_req, logical_positions, visible_blocks, slot_mapping

    block_table = common_attn_metadata.block_table_tensor
    has_work = k_work_metadata_buffer is not None
    max_num_work = int(k_work_metadata_buffer.shape[0]) if has_work else 0
    num_search_steps = int(math.ceil(math.log2(num_reqs)))
    work_search_steps = num_search_steps
    circular = int(circular_buffer_size) > 0
    compressed = (not circular) and int(compress_ratio) != 1

    cfg = metadata_cfg(num_tokens, max_num_work)
    common_slot = common_attn_metadata.slot_mapping
    kern = _metadata_kernel(
        cfg, circular, compressed, has_work,
        _dtype_name(common_slot),
        _dtype_name(block_table),
    )
    kern(
        common_attn_metadata.query_start_loc, common_attn_metadata.seq_lens,
        common_slot, block_table,
        token_to_req, logical_positions, visible_blocks, slot_mapping,
        k_work_metadata_buffer if has_work else _dummy_work(token_to_req.device),
        num_reqs, num_mapped_tokens, num_tokens, max_num_work,
        num_search_steps, work_search_steps,
        int(block_table.shape[1]), int(compress_ratio), int(storage_block_size),
        int(circular_buffer_size),
    )
    if circular_buffer_size == 0 and compress_ratio == 1:
        slot_mapping = common_attn_metadata.slot_mapping[:num_tokens]
    return token_to_req, logical_positions, visible_blocks, slot_mapping


_DUMMY: Dict[str, torch.Tensor] = {}


def _dummy_work(device: torch.device) -> torch.Tensor:
    """Never touched: ``has_work=False`` compiles the work phase out, but the ABI keeps the slot."""
    key = str(device)
    buf = _DUMMY.get(key)
    if buf is None:
        buf = torch.zeros((1, 2), dtype=torch.int32, device=device)
        _DUMMY[key] = buf
    return buf
