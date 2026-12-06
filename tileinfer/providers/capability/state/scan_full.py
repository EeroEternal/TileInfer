"""Whole-chunk Mamba2 scan for the 128-token serving chunk.

One cube kernel owns one head.  Per 32-token band it applies the head's decay
to the shared ``[G,T,T]`` matrix, computes ``decayed_G @ xdt`` and
``C_band @ state^T``, writes the D/z-gated bf16 output, and accumulates
``xdt^T @ B`` for the chunk-end state in the same pass.

Why one head per block and a band loop: the state update needs the whole chunk,
while the decayed ``[T,T]`` tile does not fit UB at 256 tokens.  Restricting the
kernel to T=128 keeps the band loop, amortises one launch over the whole head,
and stays inside UB (the 256-token path uses the diagonal-only kernel instead).

No ``from __future__ import annotations``: TileLang resolves annotations at
definition time.
"""

from typing import Any, Dict, Optional, Tuple

import torch

__all__ = ["available", "fused_into", "supported"]

_CACHE: Dict[Tuple[int, int, int, int, int], Any] = {}
_AVAILABLE: Optional[bool] = None


def available() -> bool:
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


def supported(t: int, h: int, p: int, n: int, state: torch.Tensor,
              out: torch.Tensor) -> bool:
    return (
        t == 128
        and h % 8 == 0
        and p == 64
        and n == 128
        and state.shape == (h, p, n)
        and state.dtype == torch.float32
        and state.is_contiguous()
        and out.shape == (h, t, p)
        and out.dtype == torch.bfloat16
        and out.is_contiguous()
    )


def _build(h: int, t: int, p: int, n: int, groups: int, has_z: bool):
    import tilelang.ascend.language as T

    rep = h // groups
    bm = 32
    nb = t // bm

    @T.prim_func
    def main(Gin: T.Tensor((groups, t, t), "float32"),
             DA: T.Tensor((h, t), "float32"),
             W: T.Tensor((h, t), "float32"),
             WOFF: T.Tensor((h, t), "float32"),
             SF: T.Tensor((h,), "float32"),
             DD: T.Tensor((h,), "float32"),
             XDT: T.Tensor((h, t, p), "bfloat16"),
             C: T.Tensor((t, groups, n), "bfloat16"),
             B: T.Tensor((t, groups, n), "bfloat16"),
             STATE: T.Tensor((h, p, n), "float32"),
             XH: T.Tensor((h, t, p), "bfloat16"),
             ZH: T.Tensor((h, t, p), "bfloat16"),
             YH: T.Tensor((h, t, p), "bfloat16"),
             SOUT: T.Tensor((h, p, n), "float32")):
        with T.Kernel(h) as bh:
            g = bh // rep
            gf = T.alloc_shared((bm, t), "float32")
            gbf = T.alloc_shared((bm, t), "bfloat16")
            xdt = T.alloc_shared((t, p), "bfloat16")
            xw = T.alloc_shared((bm, p), "bfloat16")
            cb = T.alloc_shared((bm, n), "bfloat16")
            st = T.alloc_shared((p, n), "float32")
            stb = T.alloc_shared((p, n), "bfloat16")
            sth = T.alloc_shared((p // 2, n), "float32")
            stadd = T.alloc_shared((p // 2, n), "float32")
            sttmp = T.alloc_shared((p // 2, n), "float32")
            yh = T.alloc_shared((bm // 2, p), "float32")
            oh = T.alloc_shared((bm // 2, p), "float32")
            xh = T.alloc_shared((bm // 2, p), "bfloat16")
            zh = T.alloc_shared((bm // 2, p), "bfloat16")
            outh = T.alloc_shared((bm // 2, p), "bfloat16")
            da = T.alloc_shared((t,), "float32")
            w = T.alloc_shared((t,), "float32")
            woff = T.alloc_shared((t,), "float32")
            woffh = T.alloc_shared((1, bm // 2), "float32")
            dsh = T.alloc_shared((1,), "float32")
            sfsh = T.alloc_shared((1,), "float32")

            g_l1 = T.alloc_l1((bm, t), "bfloat16")
            x_l1 = T.alloc_l1((p, t), "bfloat16")
            c_l1 = T.alloc_l1((bm, n), "bfloat16")
            b_l1 = T.alloc_l1((bm, n), "bfloat16")
            st_l1 = T.alloc_l1((p, n), "bfloat16")
            xw_l1 = T.alloc_l1((bm, p), "bfloat16")

            ga = T.alloc_l0a((bm, t), "bfloat16")
            gb = T.alloc_l0b((p, t), "bfloat16")
            ga2 = T.alloc_l0a((bm, n), "bfloat16")
            gb2 = T.alloc_l0b((p, n), "bfloat16")
            ga3 = T.alloc_l0a((bm, p), "bfloat16")
            gb3 = T.alloc_l0b((bm, n), "bfloat16")
            acc = T.alloc_l0c((bm, p), "float32")
            accs = T.alloc_l0c((p, n), "float32")

            T.copy(DA[bh, 0:t], da)
            T.copy(W[bh, 0:t], w)
            T.copy(WOFF[bh, 0:t], woff)
            T.copy(SF[bh:bh + 1], sfsh)
            T.copy(DD[bh:bh + 1], dsh)
            T.copy(XDT[bh, 0:t, 0:p], xdt)
            T.copy(XDT[bh, 0:t, 0:p], x_l1[0:p, 0:t], transpose=True)
            T.copy(STATE[bh, 0:p, 0:n], st)
            with T.SimtVF():
                for r, c in T.Parallel(p, n):
                    stb[r, c] = T.Cast("bfloat16", st[r, c])
            T.copy(stb, st_l1)
            with T.SimtVF():
                for r, c in T.Parallel(p // 2, n):
                    stadd[r, c] = T.float32(0)

            for it in T.serial(nb):
                i0 = it * bm
                T.copy(Gin[g, i0:i0 + bm, 0:t], gf)
                with T.SimdVF():
                    zero = T.simd.vdup(T.float32(0.0), "float32")
                    for r in T.serial(bm):
                        di = T.simd.vdup(da[i0 + r], "float32")
                        for cc in T.serial(t // 64):
                            dv = T.simd.vld(da[cc * 64])
                            dec = T.simd.vexp(T.simd.vsub(di, dv))
                            idx = T.simd.vci(cc * 64, "int32", order="INC_ORDER")
                            keep = T.simd.vcmps(idx, i0 + r, op="le")
                            dec = T.simd.vsel(dec, zero, keep)
                            gv = T.simd.vld(gf[r, cc * 64])
                            T.simd.vsts(gf[r, cc * 64], T.simd.vmul(gv, dec))
                with T.SimtVF():
                    for r, c in T.Parallel(bm, t):
                        gbf[r, c] = T.Cast("bfloat16", gf[r, c])

                # intra-chunk: decayed G band @ xdt
                T.copy(gbf, g_l1)
                T.copy(g_l1, ga)
                T.copy(x_l1, gb)
                T.gemm(ga, gb, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, yh)

                # inter-chunk: C band @ state^T
                T.copy(C[i0:i0 + bm, g, 0:n], cb)
                T.copy(cb, c_l1)
                T.copy(c_l1, ga2)
                T.copy(st_l1, gb2)
                T.gemm(ga2, gb2, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, oh)

                # state accumulator: (xdt * w)^T @ B band
                T.copy(B[i0:i0 + bm, g, 0:n], cb)
                T.copy(cb, b_l1)
                with T.SimtVF():
                    for r, c in T.Parallel(bm, p):
                        xw[r, c] = T.Cast("bfloat16", xdt[i0 + r, c] * w[i0 + r])
                T.copy(xw, xw_l1)
                T.copy(xw_l1, ga3)
                T.copy(b_l1, gb3)
                T.gemm(ga3, gb3, accs, transpose_A=True, clear_accum=True)
                T.dual_copy(accs, sttmp)
                with T.SimtVF():
                    for r, c in T.Parallel(p // 2, n):
                        stadd[r, c] = stadd[r, c] + sttmp[r, c]

                # y = (y_diag + y_off*exp(dA) + x*D) * silu(z)
                T.dual_copy(XH[bh, i0:i0 + bm, 0:p], xh)
                T.dual_copy(WOFF[bh, i0:i0 + bm], woffh)
                if has_z:
                    T.dual_copy(ZH[bh, i0:i0 + bm, 0:p], zh)
                    with T.SimtVF():
                        for r, c in T.Parallel(bm // 2, p):
                            off = oh[r, c] * woffh[0, r]
                            yv = yh[r, c] + off + T.Cast("float32", xh[r, c]) * dsh[0]
                            zv = T.Cast("float32", zh[r, c])
                            gate = zv / (T.float32(1) + T.exp(-zv))
                            outh[r, c] = T.Cast("bfloat16", yv * gate)
                else:
                    with T.SimtVF():
                        for r, c in T.Parallel(bm // 2, p):
                            off = oh[r, c] * woffh[0, r]
                            yv = yh[r, c] + off + T.Cast("float32", xh[r, c]) * dsh[0]
                            outh[r, c] = T.Cast("bfloat16", yv)
                T.dual_copy(outh, YH[bh, i0:i0 + bm, 0:p])

            T.dual_copy(STATE[bh, 0:p, 0:n], sth)
            with T.SimtVF():
                for r, c in T.Parallel(p // 2, n):
                    sth[r, c] = sth[r, c] * sfsh[0] + stadd[r, c]
            T.dual_copy(sth, SOUT[bh, 0:p, 0:n])

    return main


def _kernel(h: int, t: int, p: int, n: int, groups: int, has_z: bool):
    key = (h, t, p, n, groups, has_z)
    kern = _CACHE.get(key)
    if kern is None:
        import tilelang

        kern = tilelang.compile(
            _build(h, t, p, n, groups, has_z),
            out_idx=None,
            pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
        )
        _CACHE[key] = kern
    return kern


def fused_into(g_group: torch.Tensor, da: torch.Tensor, w: torch.Tensor,
               woff: torch.Tensor, sdec: torch.Tensor, xdt: torch.Tensor,
               c: torch.Tensor, b: torch.Tensor, state: torch.Tensor,
               xh: torch.Tensor, zh: torch.Tensor, d: torch.Tensor,
               out: torch.Tensor, state_out: torch.Tensor,
               has_z: bool = True) -> None:
    groups, t, t2 = g_group.shape
    h, t3, p = out.shape
    n = state.shape[-1]
    if t != t2 or t3 != t or not supported(t, h, p, n, state, out):
        raise ValueError(f"scan_full: unsupported geometry t={t} h={h} p={p} n={n}")
    if g_group.dtype != torch.float32 or not g_group.is_contiguous():
        raise ValueError("scan_full: g_group must be contiguous fp32")
    for name, tensor, shape in (
        ("da", da, (h, t)),
        ("w", w, (h, t)),
        ("woff", woff, (h, t)),
    ):
        if tensor.shape != shape or tensor.dtype != torch.float32 or not tensor.is_contiguous():
            raise ValueError(f"scan_full: {name} must be contiguous fp32 {shape}")
    if sdec.shape != (h,) or sdec.dtype != torch.float32 or not sdec.is_contiguous():
        raise ValueError("scan_full: sdec must be contiguous fp32 [H]")
    if xdt.shape != (h, t, p) or xdt.dtype != torch.bfloat16 or not xdt.is_contiguous():
        raise ValueError("scan_full: xdt must be contiguous bf16 [H,T,P]")
    if c.shape != (t, groups, n) or c.dtype != torch.bfloat16 or not c.is_contiguous():
        raise ValueError("scan_full: C must be contiguous bf16 [T,G,N]")
    if b.shape != (t, groups, n) or b.dtype != torch.bfloat16 or not b.is_contiguous():
        raise ValueError("scan_full: B must be contiguous bf16 [T,G,N]")
    if xh.shape != (h, t, p) or xh.dtype != torch.bfloat16 or not xh.is_contiguous():
        raise ValueError("scan_full: xh must be contiguous bf16 [H,T,P]")
    if zh.shape != (h, t, p) or zh.dtype != torch.bfloat16 or not zh.is_contiguous():
        raise ValueError("scan_full: zh must be contiguous bf16 [H,T,P]")
    if d.shape != (h,) or d.dtype != torch.float32 or not d.is_contiguous():
        raise ValueError("scan_full: d must be contiguous fp32 [H]")
    if state_out.shape != (h, p, n) or state_out.dtype != torch.float32 or not state_out.is_contiguous():
        raise ValueError("scan_full: state_out must be contiguous fp32 [H,P,N]")
    _kernel(h, t, p, n, groups, bool(has_z))(
        g_group, da, w, woff, sdec, d, xdt, c, b, state, xh, zh, out, state_out
    )
