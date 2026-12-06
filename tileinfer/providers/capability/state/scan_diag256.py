"""Fused T=256 decay chain + diagonal GEMM for the Mamba2 prefill scan.

Why this file exists
--------------------
At the serving geometry (nc=4 batches, H=64 heads, T=256, P=64, G=8 groups) the
eager torch decay chain materialises and re-reads the same 67.1 MB fp32
``[nc,H,T,T]`` buffer five times:

    g_all = g_group.repeat_interleave(rep, 1)      #  8 MB R + 67 MB W
    diff  = da_h[:,:,None] - da_h[:,None,:]        #        67 MB W
    diff.masked_fill_(~causal, -inf)               # 67 MB R + 67 MB W
    torch.exp(diff, out=diff)                      # 67 MB R + 67 MB W
    g_all.mul_(diff)                               # 134 MB R + 67 MB W
    y_diag = bmm(g_all, xdt)                       # 67 MB R + 17 MB W

Measured on the clean 8K conc8 window (759 calls): 30.7 + 37.3 + 18.3 + 14.6 +
68.8 + 87.3 = 257.0 ms, i.e. 338.6 us per call.  This kernel does the same
arithmetic in one pass and never materialises the ``[T,T]`` matrix at all: a
block owns one ``(chunk, head)``, streams 32-row bands of the shared
``[G,T,T]`` matrix through a 32 KB UB tile, applies ``exp(dA_i - dA_j)`` with the
causal mask in place, casts to bf16 and feeds the diagonal GEMM band by band.
Per call that is ~34 MB of HBM traffic instead of 705 MB.

Two measurements drove the shape of this kernel, both from the Step-0 probes:

* the fp32->bf16 cast of ``xdt`` belongs *outside* the kernel: doing it in a
  prologue cost 49.7 us/call (8 DMA + 8 VF stages), while a torch ``.to(bf16)``
  on 25 MB is ~17 us.  ``xdt`` cannot simply be produced as bf16 because the
  state update downstream reuses the fp32 value and must stay bit-identical.
* the ``vexp`` itself is free (+0.5 us over the same loop without it); the cost
  is the surrounding sub/select/mul traffic, which is why the band loop is
  unrolled and each band only runs the 64-lane column chunks its rows can reach
  (20 of 32 for T=256) -- all-masked chunks are never executed.

Numerical contract
------------------
The caller guarantees the Mamba2 invariant ``A = -exp(A_log) < 0``, hence
``da = cumsum(dt*A)`` is non-increasing along t and every *kept* (j <= i)
exponent ``da_i - da_j`` is <= 0.  The kernel therefore never forms a one-sided
exponential (``exp(da_i) * exp(-da_j)``) -- that factorisation is what overflows
when |da| ~ 76 and has been rejected.  Upper-triangle lanes may compute
``exp(positive)`` and can reach +inf; they are removed with a select (``vsel``)
and never multiplied, so no ``inf * 0 = NaN`` can occur.  ``assume_negative_A``
is an explicit argument (not a tensor-content probe: the caller runs under
``torch.inference_mode``, where reading ``._version`` raises, and a D2H
``.item()`` would drain the stream).

Geometry / scheduling
---------------------
T=256, H=64, P=64, G=8, nc>=2.  Ascend has no multi-dimensional core grid, so
the grid is the flat ``H*nc`` (256 blocks at nc=4; 28 cube cores -> 10 waves,
91.4% utilisation).  ``bm=32`` is fixed: bm=16 measured 145.3 us against
109.2 us at bm=32 on the same geometry.  A Step-0 probe of this exact geometry
measured 4.5 us adapter host cost, 73.4 us wall for copy-in/copy-out only and
124.5 us with the GEMM added, so the GEMM does not overlap the MTE traffic --
the per-call budget is the sum, not the max.

No ``from __future__ import annotations``: TileLang resolves annotations at
definition time.
"""

import os

from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["available", "band", "fused_into", "min_seqs", "supported", "try_fused_into", "warmup", "STATS"]

# Outcome counters for the serving hot path.  The fallback from a JIT failure must not be
# silent: an A/B that measures "no gain" because the kernel quietly stopped running looks
# exactly like "the kernel is slow", and would roll back a working fusion.
STATS: Dict[str, Any] = {"fused": 0, "fallback_supported": 0, "fallback_exc": 0, "last_exc": ""}

_CACHE: Dict[Tuple[int, int, int, int, int], Any] = {}
_AVAILABLE: Optional[bool] = None

_BM = 32


def available() -> bool:
    """True when TileLang's Ascend dialect and an NPU are both present."""
    global _AVAILABLE
    if _AVAILABLE:
        return True
    try:
        import tilelang  # noqa: F401
        import tilelang.ascend  # noqa: F401

        if bool(torch.npu.is_available()):
            _AVAILABLE = True
            return True
    except Exception:
        pass
    return False


def enabled() -> bool:
    """``TILEINFER_SCAN_DECAY_FUSED``, on by default as of the conc8 8K A/B.

    A/B (3 interleaved rounds, 8 x 8K prompt, card 2): device total 5132-5139 ms ->
    4927-4932 ms (-202 median, -212 best), end-to-end wall 5.75/5.77/5.85 s ->
    5.66/5.60/5.68 s (-2.9% median), 1403 fused calls per round with zero fallbacks.
    """
    raw = os.environ.get("TILEINFER_SCAN_DECAY_FUSED", "1")
    return raw.strip().lower() not in {"", "0", "false", "no", "off"}


def min_seqs() -> int:
    """``TILEINFER_SCAN_DECAY_MIN_SEQS``, default 2: do not fuse a single sequence.

    Measured on card 2, 4K prefill, single request (3 interleaved pairs, sd 4.7 ms):
    the fusion is a *regression* when only one sequence is in flight -- device scan
    99.2 -> 106.7 ms (+7.5), TTFT 292.6 -> 300.7 ms (+8.1).  The penalty shrinks as the
    prompt grows (+22.4 ms at 1K, +14.0 at 2K, +7.5 at 4K) and never turns positive,
    because with one sequence the per-call adapter + 73 us copy-in/copy-out is not
    amortised over enough chunks.  With 8 sequences it is a clear win (conc8 8K, 2 pairs:
    device scan 1828/1994 -> 1658/1680 ms, -242 ms median).  So the gate is the batch
    width, not the prompt length: ``nseq == 1`` keeps the torch path.
    """
    raw = os.environ.get("TILEINFER_SCAN_DECAY_MIN_SEQS", "2").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


def band() -> int:
    """Band height.  Only 32 is supported; anything else is a configuration error."""
    raw = os.environ.get("TILEINFER_SCAN_DECAY_BM", "32").strip()
    if raw not in {"", "32"}:
        raise ValueError(
            "TILEINFER_SCAN_DECAY_BM only accepts 32; bm=16 measured 145.3us vs "
            "109.2us at bm=32 on the target geometry"
        )
    return 32


def supported(t: int, h: int, p: int, groups: int, g_group: torch.Tensor,
              da: torch.Tensor, xdt: torch.Tensor, out: torch.Tensor,
              assume_negative_A: bool = True) -> bool:
    """Shape/dtype gate.  ``assume_negative_A`` is an explicit model assumption."""
    if not assume_negative_A:
        return False
    if t != 256 or p != 64 or h <= 0 or h % 8 or groups <= 0 or groups > h or h % groups:
        return False
    nc = da.shape[0] if da.dim() == 3 else -1
    if nc < 2:
        return False
    return (
        g_group.shape == (nc, groups, t, t)
        and g_group.dtype == torch.float32
        and g_group.is_contiguous()
        and da.shape == (nc, h, t)
        and da.dtype == torch.float32
        and da.is_contiguous()
        and xdt.shape == (nc, h, t, p)
        and xdt.dtype == torch.bfloat16
        and xdt.is_contiguous()
        and out.shape == (nc, h, t, p)
        and out.dtype == torch.float32
        and out.is_contiguous()
    )


def _build(nc: int, h: int, t: int, p: int, groups: int):
    import tilelang.ascend.language as T

    rep = h // groups
    bm = _BM
    nb = t // bm

    @T.prim_func
    def main(Gin: T.Tensor((nc, groups, t, t), "float32"),
             DA: T.Tensor((nc, h, t), "float32"),
             XDT: T.Tensor((nc, h, t, p), "bfloat16"),
             YH: T.Tensor((nc, h, t, p), "float32")):
        with T.Kernel(h * nc) as bx:
            bh = bx % h
            bc = bx // h
            g = bh // rep

            gf = T.alloc_shared((bm, t), "float32")
            gbf = T.alloc_shared((bm, t), "bfloat16")
            da = T.alloc_shared((t,), "float32")
            yt = T.alloc_shared((bm // 2, p), "float32")

            x_l1 = T.alloc_l1((t, p), "bfloat16")
            g_l1 = T.alloc_l1((bm, t), "bfloat16")
            ga = T.alloc_l0a((bm, t), "bfloat16")
            gb = T.alloc_l0b((t, p), "bfloat16")
            acc = T.alloc_l0c((bm, p), "float32")

            T.copy(DA[bc, bh, 0:t], da)
            T.copy(XDT[bc, bh, 0:t, 0:p], x_l1)

            # Unrolled over bands (Python loop, so every extent below is a constant):
            # band ``it`` only needs the 64-lane column chunks that any of its rows can
            # reach, i.e. cc <= (i0 + bm - 1) // 64.  The strict causal mask lives inside
            # the chunks that are still executed, so this skips only all-masked work:
            # 20 chunks instead of 32 for a T=256 chunk, and the upper triangle never
            # reaches the exp at all beyond that bound.
            for it in range(nb):
                i0 = it * bm
                T.copy(Gin[bc, g, i0:i0 + bm, 0:t], gf)
                ncc = (i0 + bm - 1) // 64 + 1
                with T.SimdVF():
                    zero = T.simd.vdup(T.float32(0.0), "float32")
                    for r in T.serial(bm):
                        di = T.simd.vdup(da[i0 + r], "float32")
                        for cc in range(ncc):
                            dv = T.simd.vld(da[cc * 64])
                            dec = T.simd.vexp(T.simd.vsub(di, dv))
                            idx = T.simd.vci(cc * 64, "int32", order="INC_ORDER")
                            keep = T.simd.vcmps(idx, i0 + r, op="le")
                            dec = T.simd.vsel(dec, zero, keep)
                            gv = T.simd.vld(gf[r, cc * 64])
                            T.simd.vsts(gf[r, cc * 64], T.simd.vmul(gv, dec))
                    # The GEMM always runs with K=t, so the chunks no row of this band can
                    # reach must be a real zero here -- otherwise the previous band's
                    # decayed values are folded into this band's accumulator.  A zero-store
                    # beats a per-element select: no predicate, and only the tail.
                    for cc in range(ncc, t // 64):
                        for r in T.serial(bm):
                            T.simd.vsts(gf[r, cc * 64], zero)
                with T.SimtVF():
                    for r, c in T.Parallel(bm, t):
                        gbf[r, c] = T.Cast("bfloat16", gf[r, c])

                T.copy(gbf, g_l1)
                T.copy(g_l1, ga)
                T.copy(x_l1, gb)
                T.gemm(ga, gb, acc, clear_accum=True)
                T.dual_copy(acc, yt)
                T.dual_copy(yt, YH[bc, bh, i0:i0 + bm, 0:p])

    return main


def _kernel(nc: int, h: int, t: int, p: int, groups: int):
    key = (nc, h, t, p, groups)
    kern = _CACHE.get(key)
    if kern is None:
        import tilelang

        kern = tilelang.compile(
            _build(nc, h, t, p, groups),
            out_idx=None,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
        _CACHE[key] = kern
    return kern


def fused_into(g_group: torch.Tensor, da: torch.Tensor, xdt: torch.Tensor,
               out: torch.Tensor, assume_negative_A: bool = True) -> None:
    """``out[bc,bh] = tril(exp(da_i - da_j)) * g_group[bc, bh // rep] @ xdt``.

    Writes ``out`` in place; no allocation besides the compiled kernel's.
    """
    if not assume_negative_A:
        raise ValueError(
            "scan_diag256: the kernel assumes A = -exp(A_log) < 0 (da non-increasing); "
            "refusing to run without that model invariant"
        )
    nc, groups, t, t2 = g_group.shape
    h, t3, p = out.shape[1], out.shape[2], out.shape[3]
    if t != t2 or t3 != t:
        raise ValueError(f"scan_diag256: g_group shape {tuple(g_group.shape)} inconsistent")
    if not supported(t, h, p, groups, g_group, da, xdt, out, assume_negative_A):
        raise ValueError(
            "scan_diag256: unsupported geometry/dtype "
            f"nc={nc} h={h} t={t} p={p} groups={groups} "
            f"g={g_group.dtype} da={da.dtype} xdt={xdt.dtype} out={out.dtype}"
        )
    _kernel(nc, h, t, p, groups)(g_group, da, xdt, out)


def try_fused_into(g_group: torch.Tensor, da: torch.Tensor, xdt: torch.Tensor,
                   out: torch.Tensor, assume_negative_A: bool = True) -> bool:
    """Serving entry point: run the kernel, or report that it was not run.

    Never raises -- a JIT failure must not take the server down -- but every outcome is
    counted in ``STATS`` so a latency A/B can prove which path actually executed.
    """
    try:
        h, t, p = out.shape[1], out.shape[2], out.shape[3]
        groups = g_group.shape[1]
        if not supported(t, h, p, groups, g_group, da, xdt, out, assume_negative_A):
            STATS["fallback_supported"] += 1
            return False
        fused_into(g_group, da, xdt, out, assume_negative_A)
        STATS["fused"] += 1
        return True
    except Exception as exc:  # noqa: BLE001 - the caller falls back to the torch chain
        STATS["fallback_exc"] += 1
        STATS["last_exc"] = f"{type(exc).__name__}: {exc}"
        return False


def warmup(ncs=(2, 3, 4), h: int = 64, t: int = 256, p: int = 64, groups: int = 8) -> int:
    """Compile one kernel per ``nc`` the chunk batcher can emit (2, 3 or 4).

    ``_CACHE`` is keyed by geometry, so each nc is a separate JIT (2.6 s cold, ~0.1 s on
    a warm TileLang cache).  Measured 2026-12-04: vLLM's own ``profile_run`` exercises
    none of them (``STATS["fused"] == 0`` and an empty cache right after ``LLM(...)``
    returns), so the *first* request compiles nc=4, then nc=3, then nc=2 on the critical
    path: +8.2 s with an empty TileLang cache, +0.34 s with a warm one.  Serving must
    therefore call this during engine warm-up, or bake the cache into the image.
    """
    n = 0
    for nc in ncs:
        _kernel(nc, h, t, p, groups)
        n += 1
    return n
