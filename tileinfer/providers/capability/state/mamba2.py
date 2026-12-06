"""Correctness-first Mamba2 SSD operators for Ascend (v3 provider).

Why this file exists
--------------------
vLLM 0.23's Mamba2 prefill path calls ``mamba_chunk_scan_combined_varlen`` and its decode path
calls ``selective_state_update``; both are Triton kernels (``ssd_chunk_scan.py`` /
``mamba_ssm.py``).  The Mamba2 mixer's prefill also calls ``causal_conv1d_fn`` before the SSD
scan.  On Ascend the SSD kernel fails in Triton code generation at
``ssd_chunk_scan.py:238`` (``Currently ptr type from different source not supported``), and the
vendor prefill convolution kernel returns all zeros at the target geometry.  This module
implements the three ABI entry points with torch tensor operations, so the Mamba2 mixer has a
real path on the vendor platform.

Scope and honesty
-----------------
* This is the **reference** implementation for correctness, not a performance claim.  It keeps
  the scalar recurrence's arithmetic (softplus dt, exp(dt*A), state update, C read-out, D skip,
  optional z gate) in float32, and only casts at the storage boundary.
* It is an operator replacement, not a model registration and not a claim that the target 30B has
  been through C1/C2.  The provider evidence lives in the Mamba2 bring-up notes.
* No vLLM import at module level: the CPU tests and ``tileinfer doctor`` can import it.
* This is the canonical v3 implementation.  The old v2 module is archived at
  ``legacy/v2/tileinfer/vllm/ops/mamba2.py``; it is no longer part of the installed package.
* No compile, no device sync in the tensor math.  The varlen/chunk loops read host-side metadata
  once per call; a later kernel can replace the inner matmuls without changing this ABI.
"""

from __future__ import annotations

import os
import weakref

from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from tileinfer.observ.phase import timed_fn
from . import scan_diag256, scan_epilogue, scan_full

__all__ = [
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "mamba_chunk_scan_combined_varlen",
    "selective_state_update",
]


def _as_int_list(value: Optional[Iterable], *, device: torch.device) -> List[int]:
    if value is None:
        return []
    if isinstance(value, torch.Tensor):
        return [int(v) for v in value.detach().to("cpu").tolist()]
    return [int(v) for v in value]


#: Largest physical chunk the prefill scan merges into one `_chunk_output` call.
#: 256 is the measured optimum on the target geometry; the environment override is
#: for tuning, not a serving default.
_MAX_SCAN_CHUNK = max(32, int(os.environ.get("TILEINFER_SCAN_MAX_CHUNK", "256")))

#: Multi-chunk batching for the prefill scan.  A single call processes ``nc``
#: equal-length, adjacent chunks of one sequence at once: only the state recurrence links
#: them, everything else (decay matrix, diagonal GEMM, read-out) is independent.  Three
#: properties make it safe to enable: the per-chunk arithmetic and its order are identical
#: (bit-exact, see ``_chunks_output``), groups are only formed for equal-length chunks, and
#: the memory guard is pure arithmetic on the shape -- no device query, no stream sync.
#:
#: Payoff is a fixed per-call cost, so it only shows up when chunks are long: measured -22%
#: on the scan at T=256 for 8 concurrent 8K/4K requests, and -28% for one 32K/128K prefill
#: (TTFT -9% to -13%).  It is not a win at T=128, where the whole-chunk fused kernel
#: already covers a chunk with one launch, so t < 192 never batches.
_SCAN_BATCH_NC_MAX = 4
_SCAN_BATCH_MIN_T = 192
#: One ``[H, nc, T, T]`` float32 decay matrix.  Both the exp buffer and the decayed
#: copy are live at once, so the guard leaves room for a second one.
_SCAN_BATCH_BYTES = 600 << 20



def _scan_full_enabled() -> bool:
    """Whole-chunk fused scan on/off; read per chunk so a test can toggle it."""
    raw = os.environ.get("TILEINFER_SCAN_FULL", "1").strip().lower()
    return raw not in {"", "0", "false", "no", "off"}


def _scan_batch_nc() -> int:
    """Batching width from the environment; 1 means "do not batch".

    On by default.  Measured on C4 (card 3, device timing), batch on vs off, in both
    serving regimes:

    * 8 concurrent, 8K and 4K: 8K 36.8 -> 40.4 tok/s (+9.7%), scan 2.35 s -> 1.85 s, n=3
      interleaved pairs; the per-run ranges do not overlap (off 35.7-37.5, on 39.7-40.8).
    * one request, 32K and 128K prefill at b2048 and b16384: TTFT -8.7% to -13.0%, scan
      -28%, peak HBM unchanged.  Hit rate is 97-99% there, not lower: a single long
      sequence is almost entirely full 256-token chunks (the misses are the partial head
      and tail chunks).

    It applies when a call has at least two adjacent, equal-length chunks of one sequence
    with t >= 192.  T=128 keeps the fused whole-chunk kernel, and z /
    return_intermediate_states keep the serial path.  Read per call, not at import, so a
    serving process or a test can toggle it.  The cap is fixed at 4: nc=8 is
    bandwidth-bound and slower.
    """
    raw = os.environ.get("TILEINFER_SCAN_BATCH", "1").strip().lower()
    if raw in {"", "0", "false", "no", "off"}:
        return 1
    try:
        return max(1, min(_SCAN_BATCH_NC_MAX, int(os.environ.get("TILEINFER_SCAN_BATCH_NC", "4"))))
    except ValueError:
        return _SCAN_BATCH_NC_MAX


def _scan_batch_width(limit: int, t: int, h: int) -> int:
    """Largest ``nc <= limit`` whose ``[h, nc, t, t]`` fp32 matrix fits the budget.

    Arithmetic on the shape only.  ``torch.npu.mem_get_info()`` costs ~1 ms per call and
    synchronises the stream, which is more than the batch saves; the size bound is enough
    because the widest group at the target geometry (h=64, t=256, nc=4) is 67 MB.
    """
    nc = limit
    while nc > 1 and h * nc * t * t * 4 > _SCAN_BATCH_BYTES:
        nc -= 1
    return nc


def _repeat_groups(x: torch.Tensor, nheads: int) -> torch.Tensor:
    """[T, G, N] -> [T, H, N], head ``h`` using group ``h // (H/G)``."""
    groups = x.shape[1]
    if groups == nheads:
        return x
    if nheads % groups:
        raise ValueError(f"nheads={nheads} is not divisible by ngroups={groups}")
    return x.repeat_interleave(nheads // groups, dim=1)


#: fp32 copies of the mamba2 constants (``A``, ``D``), keyed by ``id()`` and validated with a
#: weakref identity check.  ``A`` and ``D`` are ``nn.Parameter``s that never change after load,
#: yet ``_chunk_output``/``_chunks_output`` widened them to fp32 on *every* call: on the 8K
#: profile that is ~2.9 k launches of a 64-element Cast, i.e. pure dispatch cost for a dtype
#: conversion whose result is always the same tensor.  Caching is bit-identical because it is
#: the same ``.to(float32)`` on the same bits; the weakref keeps a rebuilt parameter
#: (``.to(device)``, reload, ``load_state_dict``) from reading a stale entry, and lets a freed
#: one drop out instead of pinning device memory for the process lifetime.
_CONST_FP32: Dict[int, Tuple[Any, torch.Tensor]] = {}


def _fp32_const(t: torch.Tensor) -> torch.Tensor:
    """``t`` in float32, converting once per parameter object (``work`` is always fp32)."""
    if t.dtype is torch.float32:
        return t
    key = id(t)
    hit = _CONST_FP32.get(key)
    if hit is not None and hit[0]() is t:
        return hit[1]
    value = t.to(torch.float32)
    _CONST_FP32[key] = (weakref.ref(t), value)
    return value


def _softplus_dt(dt: torch.Tensor, dt_bias: Optional[torch.Tensor], enabled: bool) -> torch.Tensor:
    if dt_bias is not None:
        dt = dt + dt_bias
    if enabled:
        dt = F.softplus(dt)
    return dt


@lru_cache(maxsize=8)
def _causal_mask(t: int, device: str) -> torch.Tensor:
    """Lower-triangular bool mask, cached by shape/device.

    Every chunk previously allocated and filled a [T,T] mask.  At T=256 that is a
    small tensor but one extra fill/tril launch per chunk; the mask is immutable and
    shape/device-keyed, so it is safe to reuse.
    """
    return torch.tril(torch.ones(t, t, device=device, dtype=torch.bool))


def _chunk_output(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    state: torch.Tensor,
    D: Optional[torch.Tensor],
    z: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    dt_limit: Tuple[float, float],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One logical chunk: math from the Mamba2 recurrence, vectorised over its tokens.

    Returns ``(y, state_end)``.  ``state`` is the state *before* this chunk; ``y``
    has the same dtype as ``x`` and shape [T, H, P].
    """
    t, h, p = x.shape
    n = B.shape[-1]
    device = x.device
    work = torch.float32

    xf = x.to(work)
    # HF's slow path keeps dt in the activation dtype through softplus/clamp and only then
    # combines it with the float32 A.  Reproduce that order: doing softplus in float32 changes
    # the bf16 rounding of small dt values and drifts the decode trajectory.
    dtf = _softplus_dt(dt, dt_bias, dt_softplus)
    # NemotronH sets time_step_min=1e-3 even though vLLM passes dt_limit=(0, inf).
    dtf = torch.clamp(dtf, max(float(dt_limit[0]), 1e-3), float(dt_limit[1])).to(work)
    af = _fp32_const(A)          # dtype round-trip of a constant: see _fp32_const
    sf = state.to(work)

    # A * dt, and its inclusive prefix sum inside this logical chunk.
    da = dtf * af[None, :]  # [T, H]
    da_cs = torch.cumsum(da, dim=0)

    # x is discretised once; both the intra-chunk term and the state update use it.
    # Keep it head-major: the diagonal BMM consumes xdt_h directly, and the state
    # update scales it in place, so no [T,H,P] transpose/view is needed.
    xdt_h = xf.permute(1, 0, 2) * dtf.permute(1, 0)[..., None]  # [H, T, P]

    # Intra-chunk (diagonal block): G[t,s,h] = <C[t,h], B[s,h]>, masked to s <= t.
    #
    # The diagonal GEMM is shared by every head in a group: B and C have G groups
    # (8 for the 64-head target), so computing <C_i,B_j> once per group removes the
    # 8x redundant first GEMM and shrinks the undecayed matrix from [H,T,T] to
    # [G,T,T].  The decay mask is still per head because each head has its own dA.
    groups = B.shape[1]
    if groups <= 0 or h % groups or groups > h:
        raise ValueError(f"mamba2 scan: {groups} B/C groups cannot serve {h} heads")
    c0 = C.to(work)
    b0 = B.to(work)

    if groups == h:
        g_group = torch.einsum("thn,shn->hts", c0, b0)  # [H, T, T]
    else:
        g_group = torch.einsum("tgn,sgn->gts", c0, b0)  # [G, T, T]
    da_h = da_cs.permute(1, 0).contiguous()  # [H, T]

    # Whole-chunk fusion: one cube kernel produces y_diag, y_off, the D/z
    # epilogue and the chunk-end state, so the [T,T] decay matrix never reaches
    # HBM and each chunk costs one adapter call instead of several torch ops.
    y_h = torch.empty((h, t, p), dtype=x.dtype, device=device)
    state_out = torch.empty((h, p, n), dtype=work, device=device)
    full_fused = (
        _scan_full_enabled()
        and x.dtype == torch.bfloat16
        and scan_full.supported(t, h, p, n, sf, y_h)
        and scan_full.available()
    )
    if full_fused:
        has_z = z is not None
        c_bf = C if (C.dtype == torch.bfloat16 and C.is_contiguous()) else C.to(torch.bfloat16).contiguous()
        b_bf = B if (B.dtype == torch.bfloat16 and B.is_contiguous()) else B.to(torch.bfloat16).contiguous()
        if D is None:
            dvec = torch.zeros((h,), dtype=work, device=device)
        else:
            dvec = _fp32_const(D).reshape(h)   # dtype round-trip of a constant
        try:
            w = torch.exp(da_h[:, -1:] - da_h)
            woff = torch.exp(da_h)
            sdec = torch.exp(da_h[:, -1])
            xh = x.permute(1, 0, 2).contiguous()
            if has_z:
                zh = z if z.is_contiguous() else z.contiguous()
                zh = zh.permute(1, 0, 2).contiguous()
            else:
                zh = xh
            scan_full.fused_into(
                g_group, da_h, w, woff, sdec,
                xdt_h.to(torch.bfloat16), c_bf, b_bf, sf,
                xh, zh, dvec, y_h, state_out, has_z,
            )
            return y_h.permute(1, 0, 2), state_out
        except Exception:
            full_fused = False

    y_diag_h = torch.empty((h, t, p), dtype=work, device=device)
    g_all = g_group if groups == h else g_group.repeat_interleave(h // groups, dim=0)
    diff = da_h[:, :, None] - da_h[:, None, :]  # [H, T, T]
    causal = _causal_mask(t, str(device))
    # Mask in place, then exp into the same buffer: both were separate
    # 4M-element allocations before, and these kernels are MTE2/MTE3-bound.
    diff.masked_fill_(~causal.unsqueeze(0), float("-inf"))
    torch.exp(diff, out=diff)
    g_all.mul_(diff)
    torch.bmm(g_all, xdt_h, out=y_diag_h)

    # Inter-chunk (off-diagonal block): C @ state, then scale by exp(dA_cs).
    #
    # Do not materialise the [T,H,N] repeat of C: reshape the group dimension into
    # the batch and let matmul broadcast the shared C over the group's heads.  One
    # 4-D matmul replaces repeat_interleave + a 2 MB elementwise scale + einsum.
    rep = h // groups
    cg = c0.permute(1, 0, 2).unsqueeze(1)  # [G, 1, T, N]
    sg = sf.reshape(groups, rep, p, n).transpose(-1, -2)  # [G, rep, N, P]
    y_off_h = torch.matmul(cg, sg).reshape(h, t, p)  # [H, T, P]
    y_off_h.mul_(torch.exp(da_cs).permute(1, 0)[..., None])

    y_diag_h.add_(y_off_h)
    y = y_diag_h.permute(1, 0, 2)
    if D is not None:
        df = _fp32_const(D)          # dtype round-trip of a constant: see _fp32_const
        if df.dim() == 1:
            df = df[:, None]
        y = y + xf * df[None, :, :]
    if z is not None:
        y.mul_(F.silu(z.to(work)))
    y = y.to(x.dtype)

    # State at the end of this chunk.  The same group-broadcast trick turns
    # ``repeat_interleave(B)`` + einsum into one 4-D matmul:
    #   state_add[g, h, p, n] = sum_t xdt[h,t,p] * B[t,g,n]
    state_decay = torch.exp(da_cs[-1])  # [H]
    weights = torch.exp(da_cs[-1][None, :] - da_cs)  # [T, H]
    xdt_h.mul_(weights.permute(1, 0)[..., None])
    xg = xdt_h.reshape(groups, rep, t, p).transpose(-1, -2)  # [G, rep, P, T]
    bg = b0.permute(1, 0, 2).unsqueeze(1)  # [G, 1, T, N]
    state_add = torch.matmul(xg, bg).reshape(h, p, n)  # [H, P, N]
    state_end = sf * state_decay[:, None, None] + state_add
    return y, state_end


def _chunks_output(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    state: torch.Tensor,
    D: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
    dt_softplus: bool,
    dt_limit: Tuple[float, float],
    nc: int,
    t: int,
    *,
    dest: Optional[torch.Tensor] = None,
    nseq: Optional[int] = None,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """``nc`` adjacent equal-length chunks in one call: [nc*T, H, P] -> ([nc*T, H, P], state).

    Same arithmetic and the same operator order as ``_chunk_output`` applied ``nc`` times;
    the chunks are stacked on a leading batch axis instead of concatenated on time.  That
    removes the per-chunk Python and launch overhead (`nc` calls -> 1) while leaving every
    per-chunk value identical.

    Only the state carry crosses a chunk boundary.  It is linear, so the incoming state of
    chunk ``k`` is the prefix ``s_1..s_{k-1}`` of ``s <- s*exp(dA_end) + xdt^T B``.
    ``prefix[k]`` is the state **before** chunk ``k``: using the state after it shifts every
    off-diagonal block by one chunk.  The recurrence is stepped as a plain scalar loop, not
    by dividing cumulative products: the product of 8 chunks' ``exp(dA_end)`` underflows
    (e^-152) and the division would lose the state entirely.  ``nc`` is at most 4 anyway,
    so the loop is four matmuls, not a bottleneck.
    """
    h, p = x.shape[1], x.shape[2]
    n = B.shape[-1]
    groups = B.shape[1]
    device = x.device
    work = torch.float32

    if groups <= 0 or h % groups or groups > h:
        raise ValueError(f"mamba2 scan: {groups} B/C groups cannot serve {h} heads")
    rep = h // groups

    # The caller only batches contiguous chunks, so every view below is a reshape of one
    # slab; reshape (not view) keeps the call safe if a caller ever passes a strided slice.
    xv = x.reshape(nc, t, h, p)
    dtv = dt.reshape(nc, t, h)
    b0 = B.reshape(nc, t, groups, n).to(work)
    c0 = C.reshape(nc, t, groups, n).to(work)

    xf = xv.to(work)
    # Same order as ``_chunk_output``: softplus/clamp in the caller's dtype, then widen.
    dtf = _softplus_dt(dtv, dt_bias, dt_softplus)
    dtf = torch.clamp(dtf, max(float(dt_limit[0]), 1e-3), float(dt_limit[1])).to(work)
    af = _fp32_const(A)          # dtype round-trip of a constant: see _fp32_const
    sf = state.to(work)

    da = dtf * af[None, None, :]  # [nc, T, H]
    da_cs = torch.cumsum(da, dim=1)
    xdt = xf.permute(0, 2, 1, 3) * dtf.permute(0, 2, 1)[..., None]  # [nc, H, T, P]

    if groups == h:
        g_group = torch.einsum("bthn,bshn->bhts", c0, b0)  # [nc, H, T, T]
    else:
        g_group = torch.einsum("btgn,bsgn->bgts", c0, b0)  # [nc, G, T, T]
    da_h = da_cs.permute(0, 2, 1).contiguous()  # [nc, H, T]

    # Diagonal block.  The fused kernel keeps the [T,T] decay matrix in UB and never
    # writes it: one pass instead of repeat_interleave + sub + mask + exp + mul + bmm.
    # It is gated on nc >= 2 because at nc=1 the per-call adapter/dispatch cost cannot be
    # amortised over enough tokens (that regime is what killed the T=128 decay kernel).
    y_diag = None
    # The decay fusion is gated on the batch width, not on the prompt length: with a
    # single sequence it measures as a regression at every length we can test (+22.4 ms
    # device at 1K, +14.0 at 2K, +7.5 at 4K, never positive), while at 8 sequences it is
    # a clear win (-242 ms at conc8 8K).  ``nseq is None`` means a direct unit-test call
    # into this helper; those keep the fused path so the kernel itself stays covered.
    seqs_ok = nseq is None or nseq >= scan_diag256.min_seqs()
    if nc >= 2 and seqs_ok and scan_diag256.enabled() and scan_diag256.available():
        # The kernel wants a bf16 right operand.  xdt itself must stay fp32: the state
        # update below reuses it and has to remain bit-identical, so the cast is a
        # separate op here rather than a change to the producer.
        xdt_bf = xdt.to(torch.bfloat16)
        cand = torch.empty((nc, h, t, p), dtype=work, device=device)
        if scan_diag256.try_fused_into(g_group, da_h, xdt_bf, cand, True):
            y_diag = cand
    if y_diag is None:
        g_all = g_group if groups == h else g_group.repeat_interleave(rep, dim=1)
        diff = da_h[:, :, :, None] - da_h[:, :, None, :]  # [nc, H, T, T]
        causal = _causal_mask(t, str(device))
        diff.masked_fill_(~causal[None, None], float("-inf"))
        torch.exp(diff, out=diff)
        g_all.mul_(diff)
        y_diag = torch.bmm(g_all.reshape(nc * h, t, t), xdt.reshape(nc * h, t, p))
        y_diag = y_diag.view(nc, h, t, p)

    # Per-chunk state decay and the weights that fold the chunk into the state.
    state_decay = torch.exp(da_cs[:, -1])  # [nc, H]
    weights = torch.exp(da_cs[:, -1:] - da_cs)  # [nc, T, H]
    xw = xdt * weights.permute(0, 2, 1)[..., None]
    xg = xw.reshape(nc, groups, rep, t, p).transpose(-1, -2)  # [nc, G, rep, P, T]
    bg = b0.permute(0, 2, 1, 3).unsqueeze(2)  # [nc, G, 1, T, N]
    b_k = torch.matmul(xg, bg).reshape(nc, h, p, n)  # [nc, H, P, N]

    prefix: List[torch.Tensor] = []
    s = sf
    for k in range(nc):
        prefix.append(s)  # state *before* chunk k
        s = s * state_decay[k][:, None, None] + b_k[k]
    prefix_t = torch.stack(prefix, dim=0)  # [nc, H, P, N]

    cg = c0.permute(0, 2, 1, 3).unsqueeze(2)  # [nc, G, 1, T, N]
    sg = prefix_t.reshape(nc, groups, rep, p, n).transpose(-1, -2)  # [nc, G, rep, N, P]
    y_off = torch.matmul(cg, sg).reshape(nc, h, t, p)
    y_off.mul_(torch.exp(da_cs).permute(0, 2, 1)[..., None])

    # Fused epilogue: one pass instead of ``add_`` + ``+D*x`` + ``to(bf16)`` + ``copy_``.
    # Bit-identical to the torch order (verified element-for-element, with and without D:
    # the product is rounded in its own pass so no FMA contraction can slip in) and 32.7 us
    # cheaper per call at nc=4/T=256.  Only taken when the caller supplied a destination
    # slab; the copy-out path below remains the fallback and the reference.
    if dest is not None and scan_epilogue.enabled() and scan_epilogue.available():
        dv = None if D is None else _fp32_const(D).reshape(-1)
        if scan_epilogue.try_epilogue(y_diag, y_off, xv, dv, dest):
            return None, s

    y = y_diag.add_(y_off).permute(0, 2, 1, 3)  # [nc, T, H, P]
    if D is not None:
        df = _fp32_const(D)          # dtype round-trip of a constant: see _fp32_const
        if df.dim() == 1:
            df = df[:, None]
        y = y + xf * df[None, None, :, :]
    if dest is not None:
        # Write the [nc,T,H,P] result straight into the caller's output slab.  ``copy_``
        # fuses the fp32->x.dtype cast with the transpose store, so this replaces the old
        # ``y.to(x.dtype)`` materialisation + ``reshape`` (which copied again, as a
        # 12.5 M-element strided gather on the 8K profile: 3657 calls x 0.9 ms) plus the
        # caller's ``out[...].copy_(y)``: one pass instead of three, and no y buffer.
        # Bit-identical: same fp32 values, same round-to-nearest-even narrowing.
        dest.copy_(y)
        return None, s
    return y.to(x.dtype).reshape(nc * t, h, p), s


def _chunk_plan(
    cu_seqlens: Optional[Sequence[int]],
    cu_chunk_seqlens: Optional[Sequence[int]],
    seq_idx: Optional[Sequence[int]],
    total: int,
    chunk_size: int,
) -> Tuple[List[int], List[int], List[int]]:
    """Return ``(chunk_starts, chunk_ends, chunk_seq_ids)`` for the packed token buffer.

    The vLLM metadata builder supplies all three; the fallback is only for CPU tests and synthetic
    calls.  Chunk boundaries are physical (``pos % chunk_size``), matching
    ``compute_varlen_chunk_metadata`` so prefix-caching state indices stay valid.
    """
    starts = list(cu_chunk_seqlens or [])
    if starts:
        return starts[:-1], starts[1:], list(seq_idx or [])

    bounds = list(cu_seqlens or [0, total])
    if len(bounds) < 2:
        bounds = [0, total]
    chunk_starts: List[int] = []
    chunk_ends: List[int] = []
    chunk_ids: List[int] = []
    for b in range(len(bounds) - 1):
        pos, end = int(bounds[b]), int(bounds[b + 1])
        while pos < end:
            room = chunk_size - (pos % chunk_size)
            take = min(room, end - pos)
            chunk_starts.append(pos)
            chunk_ends.append(pos + take)
            chunk_ids.append(b)
            pos += take
    return chunk_starts, chunk_ends, chunk_ids


def _merged_chunks(
    starts: Sequence[int],
    ends: Sequence[int],
    seqs: Sequence[int],
    max_scan_chunk: int,
    return_intermediate_states: bool,
) -> List[Tuple[int, int, int]]:
    """Fold adjacent same-sequence chunks into one logical chunk, up to ``max_scan_chunk``.

    Pure metadata: the token order and the per-token arithmetic are unchanged, so this
    only changes how many calls the scan makes.  Merging past an original chunk boundary
    is illegal when the caller wants the state at every boundary, so it is skipped then.
    """
    merged: List[Tuple[int, int, int]] = []
    i = 0
    while i < len(starts):
        start, end, seq = starts[i], ends[i], seqs[i]
        if not return_intermediate_states:
            while (
                i + 1 < len(starts)
                and seqs[i + 1] == seq
                and starts[i + 1] == end
                and ends[i + 1] - start <= max_scan_chunk
            ):
                i += 1
                end = ends[i]
        if end > start:
            merged.append((start, end, seq))
        i += 1
    return merged


@timed_fn("mamba2.chunk_scan")
def mamba_chunk_scan_combined_varlen(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    cu_seqlens: Optional[torch.Tensor],
    cu_chunk_seqlens: Optional[torch.Tensor],
    last_chunk_indices: Optional[torch.Tensor],
    seq_idx: Optional[torch.Tensor],
    out: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    return_intermediate_states: bool = False,
    state_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Torch implementation of vLLM's ``mamba_chunk_scan_combined_varlen`` contract.

    The output is written in-place into ``out`` (shape [tokens, nheads, headdim]).  With
    ``return_intermediate_states`` the return value is the state at every logical chunk boundary,
    [nchunks, nheads, headdim, dstate]; otherwise it is the final state per sequence,
    [batch, nheads, headdim, dstate].
    """
    total, nheads, headdim = x.shape
    ngroups = B.shape[1]
    dstate = B.shape[2]
    device = x.device
    bounds = _as_int_list(cu_seqlens, device=device)
    if not bounds:
        bounds = [0, total]
    starts, ends, seqs = _chunk_plan(
        bounds,
        _as_int_list(cu_chunk_seqlens, device=device),
        _as_int_list(seq_idx, device=device),
        total,
        int(chunk_size),
    )
    max_scan_chunk = _MAX_SCAN_CHUNK if not return_intermediate_states else int(chunk_size)
    chunks = _merged_chunks(starts, ends, seqs, max_scan_chunk, return_intermediate_states)

    nseq = len(bounds) - 1
    state = torch.zeros((nseq, nheads, headdim, dstate), device=device, dtype=torch.float32)
    if initial_states is not None:
        if tuple(initial_states.shape) != tuple(state.shape):
            raise ValueError(
                f"initial_states shape {tuple(initial_states.shape)} != {tuple(state.shape)}"
            )
        # Clone: ``_chunk_output`` writes ``state[seq]`` in place, and the caller owns
        # ``initial_states``.  An fp32 input otherwise aliases it and is silently mutated.
        state = initial_states.to(torch.float32).clone()

    records: List[torch.Tensor] = []
    # The scan is associative over token chunks, and the per-token arithmetic is unchanged;
    # merging two adjacent 128-token chunks into one 256-token block halves the number of
    # Python/kernel launches and gives the vector/matmul kernels a better shape.  This is only
    # legal when the caller does NOT require the state at every original chunk boundary, which
    # is why the merge lives in the step-scoped geometry above and is keyed by that flag too.
    # z gate and per-chunk state records both need the chunk boundary intact, so neither
    # can be batched; both stay on the per-chunk path.
    batch_nc = 1 if (return_intermediate_states or z is not None) else _scan_batch_nc()
    i = 0
    while i < len(chunks):
        start, end, seq = chunks[i]
        if seq < 0 or seq >= nseq:
            raise ValueError(f"chunk seq_idx={seq} outside [0, {nseq})")
        t = end - start
        nc = 1
        if batch_nc > 1 and t >= _SCAN_BATCH_MIN_T:
            # Same sequence, physically adjacent, identical length.  Length is what makes
            # the stack legal, and real packs do produce 192/193/195 tails, so a group ends
            # at the first chunk that does not match instead of padding.
            while (
                nc < batch_nc
                and i + nc < len(chunks)
                and chunks[i + nc][2] == seq
                and chunks[i + nc][0] == start + nc * t
                and chunks[i + nc][1] - chunks[i + nc][0] == t
            ):
                nc += 1
            nc = _scan_batch_width(nc, t, nheads)
        if nc > 1:
            span = nc * t
            # Hand the scan the destination slab so it can store its result in place.
            # Only a contiguous row slice can be viewed as [nc,T,H,P]; a strided caller
            # output keeps the old copy-out path rather than forcing a re-layout here.
            try:
                dest = out[start : start + span].view(nc, t, nheads, headdim)
            except RuntimeError:
                dest = None
            y, state[seq] = _chunks_output(
                x[start : start + span],
                dt[start : start + span],
                A,
                B[start : start + span],
                C[start : start + span],
                state[seq],
                D,
                dt_bias,
                dt_softplus,
                dt_limit,
                nc,
                t,
                dest=dest,
                nseq=nseq,
            )
            if y is not None:
                out[start : start + span].copy_(y)
            i += nc
            continue
        y, state[seq] = _chunk_output(
            x[start:end],
            dt[start:end],
            A,
            B[start:end],
            C[start:end],
            state[seq],
            D,
            None if z is None else z[start:end],
            dt_bias,
            dt_softplus,
            dt_limit,
        )
        out[start:end].copy_(y)
        if return_intermediate_states:
            records.append(state[seq].clone().to(state_dtype or torch.float32))
        i += 1

    if return_intermediate_states:
        if records:
            return torch.stack(records, dim=0)
        return torch.empty(
            (0, nheads, headdim, dstate), device=device, dtype=state_dtype or torch.float32
        )
    return state.to(state_dtype or torch.float32)


def _apply_activation(x: torch.Tensor, activation: object) -> torch.Tensor:
    if activation is True:
        activation = "silu"
    if activation in (None, False):
        return x
    if activation in ("silu", "swish"):
        return x * torch.sigmoid(x)
    raise ValueError(f"unsupported causal-conv activation {activation!r}")


@timed_fn("mamba2.conv_prefill")
def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    conv_states: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    activation: object = "silu",
    pad_slot_id: int = -1,
    null_block_id: int = 0,
    block_idx_first_scheduled_token: Optional[torch.Tensor] = None,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    num_computed_tokens: Optional[torch.Tensor] = None,
    block_size_to_align: int = 0,
    metadata: object = None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Torch implementation of vLLM's prefill ``causal_conv1d_fn`` contract.

    ``x`` is ``[dim, tokens]``.  For each sequence the incoming convolution taps are read from
    the cache line selected by ``cache_indices``/``initial_state_idx`` when
    ``has_initial_state[i]`` is true, and the complete sliding window (``state_len`` columns,
    which is ``width - 1 + num_speculative_tokens`` under speculative decoding) is written back.
    """
    del (null_block_id, block_idx_first_scheduled_token, num_computed_tokens,
         block_size_to_align, metadata, validate_data)
    if x.dim() != 2:
        raise ValueError(f"causal_conv1d_fn expects x [dim, tokens], got {tuple(x.shape)}")
    dim, total = x.shape
    width = int(weight.shape[1])
    if tuple(weight.shape) != (dim, width):
        raise ValueError(f"weight shape {tuple(weight.shape)} != {(dim, width)}")
    starts = _as_int_list(query_start_loc, device=x.device)
    if len(starts) < 2:
        starts = [0, total]
    batch = len(starts) - 1
    initial = (
        _as_int_list(has_initial_state, device=x.device)
        if has_initial_state is not None
        else []
    )
    taps = width - 1
    state_len = int(conv_states.shape[-1]) if conv_states is not None else taps
    if state_len < taps:
        raise ValueError(f"conv_state length {state_len} < width-1={taps}")

    # ``cache_indices`` is 1-D for the ordinary path, but a 2-D block table when
    # ``is_mamba_cache_all`` is on (prefix caching / speculative verify).  The initial
    # state is not necessarily row 0 of that table: vLLM gives us the block pointer in
    # ``initial_state_idx``.
    if cache_indices is None:
        read_lines = write_lines = list(range(batch))
    else:
        read_pointer = initial_state_idx
        write_pointer = (
            block_idx_last_scheduled_token
            if block_idx_last_scheduled_token is not None
            else read_pointer
        )
        if cache_indices.dim() == 2 and read_pointer is None:
            read_pointer = torch.zeros(batch, device=cache_indices.device, dtype=torch.int64)
        if cache_indices.dim() == 2 and write_pointer is None:
            write_pointer = torch.zeros(batch, device=cache_indices.device, dtype=torch.int64)
        read_lines = _conv_lines(batch, cache_indices, read_pointer, x.device).tolist()
        write_lines = _conv_lines(batch, cache_indices, write_pointer, x.device).tolist()

    original_dtype = x.dtype
    work_dtype = conv_states.dtype if conv_states is not None else x.dtype
    xw = x.to(work_dtype)
    out = torch.zeros((dim, total), device=x.device, dtype=work_dtype)

    for seq in range(batch):
        start, end = int(starts[seq]), int(starts[seq + 1])
        if end <= start:
            continue
        read_line = int(read_lines[seq])
        write_line = int(write_lines[seq])
        if write_line == int(pad_slot_id) or write_line < 0:
            continue
        if conv_states is not None and (read_line >= conv_states.shape[0] or write_line >= conv_states.shape[0]):
            raise IndexError(
                f"conv cache line outside {conv_states.shape[0]}: read={read_line}, write={write_line}"
            )
        use_initial = bool(initial[seq]) if initial else conv_states is not None
        if conv_states is not None and use_initial:
            head = conv_states[read_line, :, state_len - taps :].to(work_dtype)
        else:
            head = torch.zeros((dim, taps), device=x.device, dtype=work_dtype)
        full = torch.cat((head, xw[:, start:end]), dim=1)
        # conv1d is cross-correlation: out[:, t] = sum_k weight[:, k] * full[:, t + k].
        y = F.conv1d(
            full.unsqueeze(0),
            weight.to(work_dtype).unsqueeze(1),
            None if bias is None else bias.to(work_dtype),
            groups=dim,
        ).squeeze(0)
        out[:, start:end] = _apply_activation(y, activation)
        if conv_states is not None:
            # Keep the full window, not only the last ``width - 1`` taps: speculative decode
            # indexes into the extra columns with ``num_accepted_tokens``.
            if full.shape[1] >= state_len:
                new_state = full[:, -state_len:]
            else:
                new_state = torch.cat(
                    (torch.zeros((dim, state_len - full.shape[1]), device=x.device, dtype=work_dtype),
                     full),
                    dim=1,
                )
            conv_states[write_line, :, :state_len] = new_state.to(conv_states.dtype)
    return out.to(original_dtype)

def _is_stream_capturing() -> bool:
    """True while an ACL graph is being captured.

    The speculative entry points keep a host-metadata loop for eager execution (it handles
    arbitrary per-sequence lengths), but that loop cannot run inside capture: reading
    ``query_start_loc``/``num_accepted_tokens`` would issue a synchronous D2H copy.  During
    capture vLLM's decode batch has a uniform token count per sequence, so the dedicated
    tensor-only paths below can be captured instead.  On CPU this is always false.
    """
    npu = getattr(torch, "npu", None)
    if npu is None or not hasattr(npu, "is_current_stream_capturing"):
        return False
    try:
        return bool(npu.is_current_stream_capturing())
    except Exception:  # pragma: no cover - defensive, platform dependent
        return False


def _conv_lines(
    batch: int,
    indices: Optional[torch.Tensor],
    pointer: Optional[torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    """Select ``batch`` cache lines without a host round-trip (graph-capture safe)."""
    if indices is None:
        return torch.arange(batch, device=device, dtype=torch.int64)
    if indices.dim() == 1:
        lines = indices[:batch].to(torch.int64)
    else:
        pos = (
            pointer.reshape(-1)[:batch].to(torch.int64)
            if pointer is not None
            else torch.zeros(batch, device=indices.device, dtype=torch.int64)
        )
        lines = indices.gather(1, pos[:, None]).squeeze(1).to(torch.int64)
    if lines.numel() != batch:
        raise ValueError(f"expected {batch} cache lines, got {lines.numel()}")
    return lines


def _write_conv_lines(
    conv_state: torch.Tensor,
    lines: torch.Tensor,
    window: torch.Tensor,
    null_block_id: int,
) -> None:
    """Write one window per sequence to tensor-selected cache lines.

    ``null_block_id`` entries must not be touched.  Keep the existing line instead of using a
    data-dependent host mask: that makes the write capturable and preserves the eager semantics.
    """
    mask = lines != int(null_block_id)
    safe = lines.clamp(min=0).to(torch.int64)
    keep = conv_state.index_select(0, safe).to(torch.float32)
    src = torch.where(mask[:, None, None], window, keep)
    conv_state.index_copy_(0, safe, src.to(conv_state.dtype))


def _causal_conv1d_update_capture(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    activation: object,
    conv_state_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    null_block_id: int,
    block_idx_last_scheduled_token: Optional[torch.Tensor],
    initial_state_idx: Optional[torch.Tensor],
) -> torch.Tensor:
    """Tensor-only speculative convolution for ACL graph capture.

    vLLM's captured decode batch has the same number of scheduled tokens for every sequence.
    Reading that number from ``x``/``query_start_loc`` shapes is free; reading the tensor values
    is not (and is exactly what failed with ``rtMemcpy ... stream is capturing``).  The rolling
    window is therefore built for all sequences at once, with per-token scatter to the 2-D
    destination table used by speculative Mamba2.
    """
    if x.dim() != 2:
        raise RuntimeError("captured speculative conv expects 2-D [tokens, dim] input")
    batch = int(query_start_loc.numel()) - 1
    if batch <= 0 or x.shape[0] % batch:
        raise RuntimeError(
            f"captured speculative conv has non-uniform batch: tokens={x.shape[0]}, "
            f"query_start_loc={query_start_loc.numel()}"
        )
    count = x.shape[0] // batch
    dim = x.shape[1]
    taps = weight.shape[1] - 1
    state_len = int(conv_state.shape[-1])
    if taps > state_len:
        raise ValueError(f"conv_state state_len={state_len} < width-1={taps}")

    dst_table: Optional[torch.Tensor]
    if conv_state_indices is None:
        read_lines = torch.arange(batch, device=x.device, dtype=torch.int64)
        dst_table = None
        write_lines = read_lines
    elif conv_state_indices.dim() == 1:
        read_lines = conv_state_indices[:batch].to(torch.int64)
        write_lines = read_lines
        dst_table = None
    else:
        dst_table = conv_state_indices
        pos = (
            initial_state_idx.reshape(-1)[:batch].to(torch.int64)
            if initial_state_idx is not None
            else (
                (num_accepted_tokens.reshape(-1)[:batch].to(torch.int64) - 1).clamp(min=0)
                if num_accepted_tokens is not None
                else torch.zeros(batch, device=x.device, dtype=torch.int64)
            )
        )
        read_lines = dst_table.gather(1, pos[:, None]).squeeze(1).to(torch.int64)
        write_lines = _conv_lines(batch, dst_table, block_idx_last_scheduled_token, x.device)

    hist = conv_state.index_select(0, read_lines).to(torch.float32)
    hist = hist[:, :, state_len - taps :] if taps else hist[:, :, :0]
    x_seq = x.reshape(batch, count, dim).transpose(1, 2).to(torch.float32)
    full = torch.cat((hist, x_seq), dim=2)
    y = F.conv1d(
        full,
        weight.to(torch.float32).unsqueeze(1),
        None if bias is None else bias.to(torch.float32),
        groups=dim,
    )
    y = _apply_activation(y, activation)
    out = torch.empty_like(x, dtype=conv_state.dtype)
    out.copy_(y.transpose(1, 2).reshape(x.shape).to(out.dtype))

    if dst_table is None:
        window = full[:, :, -state_len:]
        _write_conv_lines(conv_state, write_lines, window, null_block_id)
    else:
        cols = dst_table.shape[1]
        if cols < count:
            raise RuntimeError(f"conv destination table has {cols} columns, need {count}")
        for t in range(count):
            window = torch.cat((hist, x_seq[:, :, : t + 1]), dim=2)[:, :, -state_len:]
            _write_conv_lines(conv_state, dst_table[:, t], window, null_block_id)
    return out.to(x.dtype)


@timed_fn("mamba2.conv_decode")
def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: object = "silu",
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    max_query_len: int = -1,
    null_block_id: int = 0,
    block_idx_last_scheduled_token: Optional[torch.Tensor] = None,
    initial_state_idx: Optional[torch.Tensor] = None,
    validate_data: bool = False,
) -> torch.Tensor:
    """Torch ``causal_conv1d_update`` including speculative multi-token rolling.

    Shapes are the vLLM contract: ``x`` is ``[tokens, dim]`` with ``query_start_loc``,
    ``[batch, dim]`` for one token per sequence, or ``[batch, dim, seqlen]``.  The cache line is
    selected by ``conv_state_indices`` (optionally through the APC block pointers).

    With speculative decoding the cache holds ``width - 1 + num_spec`` columns.  ``num_accepted``
    selects the history offset (``num_accepted - 1``), but the convolution and the cache must
    still advance through **all** scheduled tokens: vLLM later reads the per-token SSM/conv state
    at the accepted position.  Limiting the loop to accepted tokens (the old implementation) or
    writing only the last ``width - 1`` columns leaves the target state one or more tokens behind.
    """
    del validate_data
    _, width = weight.shape
    taps = width - 1
    state_len = int(conv_state.shape[-1])
    if state_len < taps:
        raise ValueError(f"conv_state state_len={state_len} < width-1={taps}")
    spec = num_accepted_tokens is not None
    # Graph capture cannot read query_start_loc/num_accepted_tokens on the host.  Captured
    # speculative decode has a uniform per-sequence token count, so use the tensor-only path.
    if spec and _is_stream_capturing():
        if query_start_loc is None:
            raise RuntimeError("captured speculative conv requires query_start_loc")
        return _causal_conv1d_update_capture(
            x,
            conv_state,
            weight,
            bias,
            activation,
            conv_state_indices,
            num_accepted_tokens,
            query_start_loc,
            int(null_block_id),
            block_idx_last_scheduled_token,
            initial_state_idx,
        )
    # Graph capture needs a host-sync-free path.  Ordinary decode is one token per sequence with
    # a compact (width-1 column) state; keep that vectorised.  Speculative batches take the
    # rolling-window path below.
    single = False
    if num_accepted_tokens is None and state_len == taps:
        if x.dim() == 2 and query_start_loc is None:
            single = True
            batch = x.shape[0]
            starts = None
        elif x.dim() == 2:
            batch = query_start_loc.numel() - 1
            single = x.shape[0] == batch
            starts = query_start_loc[:-1].to(torch.int64) if single else None
        elif x.dim() == 3 and x.shape[2] == 1:
            single = True
            batch = x.shape[0]
            starts = None
    if single:
        dim = x.shape[1]
        _, cache_dim, cache_len = conv_state.shape
        if cache_dim != dim or cache_len < taps:
            raise ValueError("conv_state shape is incompatible with x/weight")
        read_lines = _conv_lines(
            conv_state_indices.size(0) if conv_state_indices is not None else batch,
            conv_state_indices,
            initial_state_idx,
            conv_state.device,
        )
        write_lines = _conv_lines(
            conv_state_indices.size(0) if conv_state_indices is not None else batch,
            conv_state_indices,
            block_idx_last_scheduled_token,
            conv_state.device,
        )
        head = conv_state[read_lines, :, state_len - taps :].to(torch.float32)
        tokens = x if starts is None else x.index_select(0, starts)
        if x.dim() == 3:
            tokens = tokens[:, :, 0]
        full = torch.cat((head, tokens.to(torch.float32).unsqueeze(-1)), dim=2)
        y = F.conv1d(
            full,
            weight.to(torch.float32).unsqueeze(1),
            None if bias is None else bias.to(torch.float32),
            groups=dim,
        )
        y = _apply_activation(y, activation)
        out = torch.empty_like(x, dtype=conv_state.dtype)
        if starts is None:
            if x.dim() == 3:
                out[:, :, 0] = y[:, :, 0].to(out.dtype)
            else:
                out[:] = y[:, :, 0].to(out.dtype)
        else:
            out[starts] = y[:, :, 0].to(out.dtype)
        if taps:
            conv_state[write_lines, :, state_len - taps :] = full[:, :, -taps:].to(
                conv_state.dtype
            )
        return out.to(x.dtype)

    if x.dim() == 3:
        if query_start_loc is not None:
            raise ValueError("3-D x and query_start_loc are mutually exclusive")
        batch, dim, seqlen = x.shape
        source = x
        qsl = None
    elif x.dim() == 2:
        dim = x.shape[1]
        if query_start_loc is not None:
            starts = _as_int_list(query_start_loc, device=x.device)
            batch = len(starts) - 1
            source = x
            qsl = starts
        else:
            batch, seqlen = x.shape
            source = x.unsqueeze(-1)
            qsl = None
    else:
        raise ValueError(f"x must be 2-D or 3-D, got {tuple(x.shape)}")

    num_cache_lines, cache_dim, state_len = conv_state.shape
    if cache_dim != dim:
        raise ValueError(f"conv_state dim={cache_dim} != x dim={dim}")
    if state_len < taps:
        raise ValueError(f"conv_state state_len={state_len} < width-1={taps}")
    out = torch.empty_like(x, dtype=conv_state.dtype)
    accepted = _as_int_list(num_accepted_tokens, device=x.device) if spec else []
    cache_indices = conv_state_indices
    write_pointer = (
        block_idx_last_scheduled_token.reshape(-1).to(torch.int64)
        if block_idx_last_scheduled_token is not None
        else None
    )
    read_pointer = (
        initial_state_idx.reshape(-1).to(torch.int64)
        if initial_state_idx is not None
        else write_pointer
    )

    # vLLM's varlen kernel keeps the old part of the cache at a constant
    # ``state_len - max_query_len`` width; shorter sequences write a correspondingly shorter
    # effective window.  Using ``state_len - count`` here shifts mixed-length batches.
    if qsl is not None:
        counts = [int(qsl[i + 1]) - int(qsl[i]) for i in range(batch)]
    elif x.dim() == 3:
        counts = [x.shape[2]] * batch
    else:
        # [batch, dim] is one token per sequence.
        counts = [1] * batch
    max_count = int(max_query_len) if int(max_query_len) > 0 else max(counts or [0])
    if max_count > state_len:
        raise ValueError(f"max_query_len={max_count} exceeds conv state_len={state_len}")
    old_count = state_len - max_count

    def _cache_line(seq: int, pointer: Optional[torch.Tensor]) -> int:
        if cache_indices is None:
            return seq
        if cache_indices.dim() == 1:
            return int(cache_indices[seq])
        # Without APC, vLLM passes a 2-D table whose first column is the sequence's state slot;
        # with APC, ``initial_state_idx``/``block_idx_last_scheduled_token`` select the block.
        pos = int(pointer[seq]) if pointer is not None and seq < len(pointer) else 0
        return int(cache_indices[seq, pos])

    for seq in range(batch):
        if qsl is not None:
            start, end = int(qsl[seq]), int(qsl[seq + 1])
            count = end - start
            tokens = source[start:end].transpose(0, 1)
        else:
            start = 0
            tokens = source[seq]
            count = tokens.shape[1]
            end = count
        if count == 0:
            continue
        read_line = _cache_line(seq, read_pointer)
        write_line = _cache_line(seq, write_pointer)
        if read_line == int(null_block_id) or write_line == int(null_block_id):
            continue
        if not (0 <= read_line < num_cache_lines and 0 <= write_line < num_cache_lines):
            raise IndexError(f"conv cache line out of range: read={read_line}, write={write_line}")

        # Read the state that precedes this verify step.  With speculative decoding the state
        # table has one column per scheduled token; ``num_accepted - 1`` is the column that
        # holds the state after the accepted prefix.  The convolution itself always needs the
        # last ``width - 1`` taps, independently of how the cache window is laid out.
        init_col = max(0, int(accepted[seq]) - 1) if spec and accepted else 0
        if cache_indices is None:
            read_line = write_line = seq
        elif cache_indices.dim() == 1:
            read_line = write_line = int(cache_indices[seq])
        else:
            if read_pointer is not None:
                read_line = int(cache_indices[seq, int(read_pointer[seq])])
            else:
                read_line = int(cache_indices[seq, min(init_col, cache_indices.shape[1] - 1)])
            if write_pointer is not None:
                write_line = int(cache_indices[seq, int(write_pointer[seq])])
            else:
                write_line = int(cache_indices[seq, 0])
        if read_line == int(null_block_id) or write_line == int(null_block_id):
            continue
        if not (0 <= read_line < num_cache_lines):
            raise IndexError(f"conv cache read line out of range: {read_line}")
        window = conv_state[read_line].to(torch.float32)
        if window.shape[1] < state_len:
            window = torch.cat(
                (torch.zeros((dim, state_len - window.shape[1]), device=x.device), window), dim=1
            )
        else:
            window = window[:, -state_len:]
        seq_out = []
        x_tokens = tokens.to(torch.float32)
        for t in range(count):
            hist = window[:, -taps:] if taps else window[:, :0]
            full = torch.cat((hist, x_tokens[:, t : t + 1]), dim=1)
            y = F.conv1d(
                full.unsqueeze(0),
                weight.to(torch.float32).unsqueeze(1),
                None if bias is None else bias.to(torch.float32),
                groups=dim,
            ).squeeze(0)
            y_out = _apply_activation(y[:, -1], activation)
            seq_out.append(y_out)
            window = torch.cat((window[:, 1:], x_tokens[:, t : t + 1]), dim=1)
            if cache_indices is not None and cache_indices.dim() == 2:
                dst_col = min(t, cache_indices.shape[1] - 1)
                dst_line = int(cache_indices[seq, dst_col])
                if dst_line != int(null_block_id):
                    if not (0 <= dst_line < num_cache_lines):
                        raise IndexError(f"conv cache destination line out of range: {dst_line}")
                    conv_state[dst_line] = window.to(conv_state.dtype)

        y = torch.stack(seq_out, dim=1).to(out.dtype)
        if qsl is not None:
            out[start:end] = y.transpose(0, 1)
        elif x.dim() == 3:
            out[seq, :, :count] = y
        else:
            out[seq, :] = y[:, 0]
        if cache_indices is not None and cache_indices.dim() == 1:
            if write_line != int(null_block_id):
                if not (0 <= write_line < num_cache_lines):
                    raise IndexError(f"conv cache write line out of range: {write_line}")
                conv_state[write_line] = window.to(conv_state.dtype)
    return out.to(x.dtype)

def _softplus_clamp(dt: torch.Tensor, dt_bias: torch.Tensor, enabled: bool) -> torch.Tensor:
    if enabled:
        dt = F.softplus(dt + dt_bias)
    else:
        dt = dt + dt_bias
    return torch.clamp(dt, 1e-3, float("inf"))


def _selective_state_update_varlen(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    z: Optional[torch.Tensor],
    dt_softplus: bool,
    state_batch_indices: Optional[torch.Tensor],
    dst_state_batch_indices: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    null_block_id: int,
) -> None:
    """Speculative-decode update with vLLM's per-token state slots.

    For speculative decoding vLLM passes a 2-D ``state_batch_indices`` of shape
    ``[batch, 1 + num_speculative_tokens]``.  ``num_accepted_tokens`` selects the **initial**
    slot (``max(num_accepted - 1, 0)``), while the recurrence must still run over **every**
    scheduled token and write each intermediate state to ``dst_state_batch_indices[seq, i]``.
    The old implementation flattened the table and wrote only one state, so the target read the
    state of the wrong draft token on the next verify step.
    """
    if state.dim() == 5:
        state = state.squeeze(1)
    if state.dim() != 4:
        raise ValueError(f"state must be [slots, heads, headdim, dstate], got {tuple(state.shape)}")
    if x.dim() != 3:
        raise ValueError(f"varlen x must be [tokens, heads, headdim], got {tuple(x.shape)}")
    slots, nheads, headdim, dstate = state.shape
    ngroups = B.shape[1]
    if nheads % ngroups:
        raise ValueError(f"nheads={nheads} is not divisible by ngroups={ngroups}")
    if out is None:
        out = torch.empty_like(x)
    if z is not None and z.dim() != 3:
        raise ValueError(f"z must be [tokens, heads, headdim], got {tuple(z.shape)}")
    if _is_stream_capturing():
        _selective_state_update_capture(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            z,
            dt_softplus,
            state_batch_indices,
            dst_state_batch_indices,
            out,
            num_accepted_tokens,
            cu_seqlens,
            null_block_id,
        )
        return

    a = A.to(torch.float32)
    if a.dim() == 1:
        a = a[:, None, None].expand(nheads, headdim, dstate)
    elif a.dim() == 2:
        a = a[:, None, :].expand(nheads, headdim, -1)
    elif a.dim() != 3:
        raise ValueError(f"A must be 1-D, 2-D or 3-D, got {tuple(A.shape)}")
    df = D.to(torch.float32)
    if df.dim() == 1:
        df = df[:, None]
    dt_bias_f = dt_bias.to(torch.float32)
    if dt_bias_f.dim() == 1:
        dt_bias_f = dt_bias_f[:, None]
    if dt_bias_f.dim() != 2:
        raise ValueError(f"dt_bias must be 1-D or 2-D, got {tuple(dt_bias.shape)}")
    if dt_bias_f.shape[-1] == 1:
        # The fused kernel receives a per-head bias expanded to [heads, head_dim]; expand the
        # same way here so the batched verify math is identical to the ordinary decode path.
        dt_bias_f = dt_bias_f.expand(nheads, headdim)
    b_rep = _repeat_groups(B.to(torch.float32), nheads)
    c_rep = _repeat_groups(C.to(torch.float32), nheads)

    starts = _as_int_list(cu_seqlens, device=x.device)
    if len(starts) < 2:
        return
    accepted = _as_int_list(num_accepted_tokens, device=x.device) if num_accepted_tokens is not None else []
    src_table = state_batch_indices
    dst_table = dst_state_batch_indices if dst_state_batch_indices is not None else state_batch_indices
    dst_2d = dst_table is not None and dst_table.dim() == 2

    def slot(table: Optional[torch.Tensor], seq: int, token: int) -> int:
        if table is None:
            return seq
        if table.dim() == 1:
            return int(table[seq])
        if token >= table.shape[1]:
            raise IndexError(f"state slot table has {table.shape[1]} columns, need {token + 1}")
        return int(table[seq, token])

    for seq in range(len(starts) - 1):
        start, end = int(starts[seq]), int(starts[seq + 1])
        count = end - start
        if count <= 0:
            continue
        init_token = max(0, int(accepted[seq]) - 1) if accepted else 0
        src_slot = slot(src_table, seq, init_token)
        if src_slot == int(null_block_id):
            current = torch.zeros((nheads, headdim, dstate), device=state.device, dtype=torch.float32)
        else:
            if src_slot < 0 or src_slot >= slots:
                raise IndexError(f"state source slot out of range: {src_slot}, slots={slots}")
            current = state[src_slot].to(torch.float32)
        # The final destination for a 1-D table (ordinary decode) is written once, after the
        # whole sequence; a 2-D table gets one state per scheduled token.
        final_dst = slot(dst_table, seq, 0)
        for offset, pos in enumerate(range(start, end)):
            # Use the exact batch-one formulation of ``selective_state_update``.  A per-token
            # loop with squeezed tensors is algebraically equivalent, but small broadcast /
            # accumulation-order differences can flip near-tie target logits during verify.
            xf1 = x[pos : pos + 1].to(torch.float32)
            dt_t = dt[pos : pos + 1].to(torch.float32)
            if dt_t.dim() == 2:
                dt_t = dt_t.unsqueeze(-1)  # [1, heads, 1] so the bias broadcasts per head
            dtf1 = _softplus_clamp(dt_t, dt_bias_f, dt_softplus)
            b1 = _repeat_groups(B[pos : pos + 1].to(torch.float32), nheads)
            c1 = _repeat_groups(C[pos : pos + 1].to(torch.float32), nheads)
            state_in1 = current.unsqueeze(0)
            decay1 = torch.exp(dtf1[..., None] * a)
            state_out1 = (
                state_in1 * decay1
                + dtf1[..., None] * xf1[..., None] * b1[:, :, None, :]
            )
            y = (state_out1 * c1[:, :, None, :]).sum(dim=-1) + xf1 * df
            current = state_out1[0]
            y = y[0]
            if z is not None:
                y = y * F.silu(z[pos].to(torch.float32))
            out[pos].copy_(y.to(out.dtype))
            if dst_2d:
                dst_slot = slot(dst_table, seq, offset)
                if dst_slot != int(null_block_id):
                    if dst_slot < 0 or dst_slot >= slots:
                        raise IndexError(f"state destination slot out of range: {dst_slot}, slots={slots}")
                    state[dst_slot].copy_(current.to(state.dtype))
        if not dst_2d:
            if final_dst != int(null_block_id):
                if final_dst < 0 or final_dst >= slots:
                    raise IndexError(f"state destination slot out of range: {final_dst}, slots={slots}")
                state[final_dst].copy_(current.to(state.dtype))


def _write_state_slots(
    state: torch.Tensor,
    slots: torch.Tensor,
    value: torch.Tensor,
    null_block_id: int,
) -> None:
    """Scatter states to tensor-selected slots without a host read (capture-safe)."""
    mask = slots != int(null_block_id)
    safe = slots.clamp(min=0).to(torch.int64)
    keep = state.index_select(0, safe).to(torch.float32)
    src = torch.where(mask[:, None, None, None], value, keep)
    state.index_copy_(0, safe, src.to(state.dtype))


def _selective_state_update_capture(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    z: Optional[torch.Tensor],
    dt_softplus: bool,
    state_batch_indices: Optional[torch.Tensor],
    dst_state_batch_indices: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    null_block_id: int,
) -> None:
    """Tensor-only speculative SSM update for ACL graph capture.

    Same arithmetic as the eager batch-one loop, but the batch dimension is vectorised and no
    tensor value is read on the host.  vLLM's captured decode batch has a uniform token count;
    the count comes from shapes, the accepted/source/destination slots from device tensors.
    """
    if state.dim() == 5:
        state = state.squeeze(1)
    if state.dim() != 4:
        raise ValueError(f"state must be [slots, heads, headdim, dstate], got {tuple(state.shape)}")
    if x.dim() != 3:
        raise ValueError(f"captured varlen x must be [tokens, heads, headdim], got {tuple(x.shape)}")
    slots, nheads, headdim, dstate = state.shape
    batch = int(cu_seqlens.numel()) - 1
    if batch <= 0 or x.shape[0] % batch:
        raise RuntimeError(
            f"captured speculative state has non-uniform batch: tokens={x.shape[0]}, "
            f"cu_seqlens={cu_seqlens.numel()}"
        )
    count = x.shape[0] // batch
    if B.shape[1] == 0 or nheads % B.shape[1]:
        raise ValueError(f"nheads={nheads} is not divisible by ngroups={B.shape[1]}")
    if out is None:
        out = torch.empty_like(x)

    a = A.to(torch.float32)
    if a.dim() == 1:
        a = a[:, None, None].expand(nheads, headdim, dstate)
    elif a.dim() == 2:
        a = a[:, None, :].expand(nheads, headdim, -1)
    elif a.dim() != 3:
        raise ValueError(f"A must be 1-D, 2-D or 3-D, got {tuple(A.shape)}")
    df = D.to(torch.float32)
    if df.dim() == 1:
        df = df[:, None]
    dt_bias_f = dt_bias.to(torch.float32)
    if dt_bias_f.dim() == 1:
        dt_bias_f = dt_bias_f[:, None]
    if dt_bias_f.dim() != 2:
        raise ValueError(f"dt_bias must be 1-D or 2-D, got {tuple(dt_bias.shape)}")
    if dt_bias_f.shape[-1] == 1:
        dt_bias_f = dt_bias_f.expand(nheads, headdim)

    src_table = state_batch_indices
    dst_table = dst_state_batch_indices if dst_state_batch_indices is not None else src_table
    if src_table is None:
        src_slots = torch.arange(batch, device=x.device, dtype=torch.int64)
    elif src_table.dim() == 1:
        src_slots = src_table[:batch].to(torch.int64)
    else:
        pos = (
            (num_accepted_tokens.reshape(-1)[:batch].to(torch.int64) - 1).clamp(min=0)
            if num_accepted_tokens is not None
            else torch.zeros(batch, device=x.device, dtype=torch.int64)
        )
        src_slots = src_table.gather(1, pos[:, None]).squeeze(1).to(torch.int64)

    if dst_table is None:
        dst_slots = src_slots
        dst_2d = False
    elif dst_table.dim() == 1:
        dst_slots = dst_table[:batch].to(torch.int64)
        dst_2d = False
    else:
        if dst_table.shape[1] < count:
            raise RuntimeError(f"state destination table has {dst_table.shape[1]} columns, need {count}")
        dst_slots = dst_table[:, :count].to(torch.int64)
        dst_2d = True

    x_r = x.reshape(batch, count, nheads, headdim).to(torch.float32)
    dt_r = dt.reshape(batch, count, *dt.shape[1:]).to(torch.float32)
    if dt_r.dim() == 3:
        dt_r = dt_r.unsqueeze(-1)  # [B, count, heads, 1]
    b_r = B.reshape(batch, count, *B.shape[1:]).to(torch.float32)
    c_r = C.reshape(batch, count, *C.shape[1:]).to(torch.float32)
    z_r = None
    if z is not None:
        z_r = z.reshape(batch, count, *z.shape[1:]).to(torch.float32)
        if z_r.dim() == 3:
            z_r = z_r.unsqueeze(-1)

    src_mask = (src_slots != int(null_block_id))[:, None, None, None]
    state_in = state.index_select(0, src_slots.clamp(min=0)).to(torch.float32) * src_mask
    out_r = out.reshape(batch, count, nheads, headdim)
    for t in range(count):
        dtf = _softplus_clamp(dt_r[:, t], dt_bias_f, dt_softplus)
        b1 = _repeat_groups(b_r[:, t], nheads)
        c1 = _repeat_groups(c_r[:, t], nheads)
        xf = x_r[:, t]
        decay = torch.exp(dtf[..., None] * a)
        state_out = state_in * decay + dtf[..., None] * xf[..., None] * b1[:, :, None, :]
        y = (state_out * c1[:, :, None, :]).sum(dim=-1) + xf * df
        if z_r is not None:
            y = y * F.silu(z_r[:, t])
        out_r[:, t].copy_(y.to(out.dtype))
        state_in = state_out
        if dst_2d:
            _write_state_slots(state, dst_slots[:, t], state_out, null_block_id)
    if not dst_2d:
        _write_state_slots(state, dst_slots, state_in, null_block_id)


@timed_fn("mamba2.state_update")
def selective_state_update(
    state: torch.Tensor,
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: torch.Tensor,
    dt_bias: torch.Tensor,
    z: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    state_batch_indices: Optional[torch.Tensor] = None,
    dst_state_batch_indices: Optional[torch.Tensor] = None,
    null_block_id: int = 0,
    out: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    is_blackwell: bool = False,
) -> None:
    """Torch implementation of the Mamba2 decode/state-update entry point.

    The common decode case is one token per sequence; ``state_batch_indices`` selects the source
    block and ``dst_state_batch_indices`` the destination (they are equal without speculative
    decoding).  Speculative decoding passes ``cu_seqlens`` plus ``num_accepted_tokens``; those
    tokens are replayed in state order so the target state stays exact.  The function is in-place
    on ``state`` and ``out`` like vLLM's kernel.
    """
    del is_blackwell
    if cu_seqlens is not None and x.dim() == 3:
        _selective_state_update_varlen(
            state,
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            z,
            dt_softplus,
            state_batch_indices,
            dst_state_batch_indices,
            out,
            num_accepted_tokens,
            cu_seqlens,
            null_block_id,
        )
        return
    if state.dim() == 3:
        state = state.unsqueeze(1)
    if x.dim() == 2:
        x = x.unsqueeze(1)
    if dt.dim() == 2:
        dt = dt.unsqueeze(1)
    if A.dim() == 2:
        A = A.unsqueeze(0)
    if B.dim() == 2:
        B = B.unsqueeze(1)
    if C.dim() == 2:
        C = C.unsqueeze(1)
    if D.dim() == 1:
        D = D.unsqueeze(0)
    if dt_bias.dim() == 1:
        dt_bias = dt_bias[:, None]
    if z is not None and z.dim() == 2:
        z = z.unsqueeze(1)
    if out is None:
        out = torch.empty_like(x)

    batch, nheads, headdim = x.shape
    ngroups = B.shape[1]
    dstate = state.shape[-1]
    if nheads % ngroups:
        raise ValueError(f"nheads={nheads} is not divisible by ngroups={ngroups}")
    src = (
        state_batch_indices
        if state_batch_indices is not None
        else torch.arange(batch, device=state.device).unsqueeze(1)
    )
    dst = (
        dst_state_batch_indices
        if dst_state_batch_indices is not None
        else src
    )
    src_flat = src.reshape(-1).to(torch.int64)
    dst_flat = dst.reshape(-1).to(torch.int64)
    df = D.to(torch.float32)
    if df.dim() == 1:
        df = df[:, None]

    b_rep = _repeat_groups(B.to(torch.float32), nheads)
    c_rep = _repeat_groups(C.to(torch.float32), nheads)
    a = A.to(torch.float32)
    if a.dim() == 1:
        a = a[:, None, None].expand(nheads, headdim, dstate)
    elif a.dim() == 2:
        a = a[:, None, :].expand(nheads, headdim, -1)
    dt_bias_f = dt_bias.to(torch.float32)
    if dt_bias_f.shape[-1] == 1:
        dt_bias_f = dt_bias_f.expand(nheads, headdim)

    # Vectorised over the batch: no host round-trip for the state indices.  The previous
    # per-row loop did ``src.to('cpu')``/``int(...)`` and therefore failed ACL graph capture with
    # ``rtMemcpy ... stream is capturing``.  Duplicate destination slots keep the same
    # last-writer-wins semantics as the kernel; ordinary decode has one token per sequence.
    dtf = _softplus_clamp(dt.to(torch.float32), dt_bias_f, dt_softplus)
    xf = x.to(torch.float32)
    state_in = state.index_select(0, src_flat).to(torch.float32)
    decay = torch.exp(dtf[..., None] * a)
    state_out = state_in * decay + dtf[..., None] * xf[..., None] * b_rep[:, :, None, :]
    y = (state_out * c_rep[:, :, None, :]).sum(dim=-1) + xf * df
    if z is not None:
        y = y * F.silu(z.to(torch.float32))
    out.copy_(y.to(out.dtype))
    state.index_copy_(0, dst_flat, state_out.to(state.dtype))
