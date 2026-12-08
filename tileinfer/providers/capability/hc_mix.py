"""Fused Hyper-Connection entry mix (``HC.mix``) for Qwen4 on Ascend, in Triton.

What it replaces
----------------
``torch.ops.cann_ops_transformer.text_gated_residual`` — one ACLNN operator that runs five
dependent phases (grouped RMSNorm -> down 8192->256 -> silu -> up 256->8192 -> weighted sum)
as five serialised device kernels.  At decode (T=1) that costs **28.19 us per call** while
moving only 8.52 MB (302 GB/s = 22% of the 1,360 GB/s peak); the DMA engine is busy at
1,092 GB/s (89% peak) for 7.8 us of the 28.19, i.e. the operator is **latency-bound on phase
boundaries, not bandwidth-bound**.  81 calls per decode step make it 2.283 ms/step (22.7%).

What this module does
---------------------
Two kernels instead of five, each streaming one weight matrix with every AI core busy:

``_hc_down_kernel``  (grid = ``n_tok_blocks * n_out_blocks``)
    grouped Gemma RMSNorm + down projection + silu + optional injection; it also publishes the
    normalised activation the second kernel reads.

``_hc_up_kernel``    (grid = ``n_tok_blocks * n_cb``)
    up projection + sigmoid + per-stream weighted mean.

Why two and not one: the up projection needs the complete rank-256 vector, i.e. a grid-wide
dependency.  triton-ascend has no global barrier and no atomics (``triton/backends/ascend/
op_dtype_config.py`` keeps ``atomic_add`` commented out), so a single kernel would need either
a redundant copy of the 4 MiB down weight per program or a spin barrier that can deadlock.
The ACLNN operator's problem was *four* boundaries; this keeps *two*, and each of them streams
a full 4 MiB matrix concurrently.

Layering: this file is L4 (``providers/``) — it imports torch and triton only, never vllm or
vllm-ascend.  The model-side adapter that calls it belongs in ``bridge/`` and lands only once
the isolated numbers pass (``docs/development-rules.md`` §1).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch

try:  # triton-ascend and CUDA triton share the API surface used here
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    _TRITON_ERROR = ""
except Exception as exc:  # pragma: no cover - a CPU-only box has no triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"


HC = 4          # hyper-connection streams
H = 2048        # hidden size of one stream
RANK = 256      # low-rank bottleneck
D = HC * H      # 8192, the flat activation width


def available() -> bool:
    """Whether a Triton runtime is importable at all."""
    return _TRITON_AVAILABLE


def unavailable_reason() -> str:
    return _TRITON_ERROR


#: Read **once at import** (N3).  Reading ``os.environ`` inside ``hc_mix`` would run on the T=1
#: decode hot path 81 times per step and is a classic ``torch.compile`` graph break.
def _env_programs() -> Optional[int]:
    raw = os.environ.get("TILEINFER_HC_PROGRAMS")
    if not raw:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _env_down_tiling() -> int:
    """``TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING``: H1's wider ``BM`` for the down kernel.

    **On by default** (like the other ``TILEINFER_DISABLE_*`` escapes); ``=1`` restores the
    pre-H1 tiling bit for bit -- it is the same code path with the guard flipped, so the escape
    cannot drift from what shipped.

    On: a **single** wider ``BM`` -- 96 when ``ceil(T/96) >= 28`` (T >= 2688), otherwise the old
    value.  At T=3840 that is ``BM=96`` (40 programs, 2 waves) instead of ``BM=32`` (120, 5
    waves).  There is deliberately no intermediate tier: every T below 2688 keeps the old grid
    exactly (T=1024/1536/2048/256/8/1 all still use BM=32/16).  Nothing else moves: ``BK=128``,
    ``KS``, the 64-step K accumulation and every narrowing point are untouched, so each output
    element's addition tree is unchanged and the result is bit-exact -- proved, not assumed, by
    ``design/raw/H1_bitwise_check.py`` (18 groups, three arms, plus a tail-block mask probe).
    """
    raw = os.environ.get("TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING", "0")
    try:
        return 0 if int(raw) else 1
    except ValueError:
        return 1


_ENV_NUM_PROGRAMS: Optional[int] = _env_programs()
#: N3: frozen at import like ``_ENV_NUM_PROGRAMS``.  A tiling that changed at runtime would give
#: ``torch.compile`` two different grids for one recorded graph.
_ENV_DOWN_TILING: int = _env_down_tiling()
_log = logging.getLogger(__name__)
# One line per process so a service log shows which side of the H1 escape it started on; the
# kernel profile is the authoritative check (down 105 vs 185 us at T=3840), this is the cheap one.
_log.info("TileInfer HC down tiling: %s",
          "OFF (TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING=1), BM=32" if not _ENV_DOWN_TILING
          else "on, BM=96 when T>=2688")


if _TRITON_AVAILABLE:

    @triton.jit
    def _injection_from_gate_dot(acc, HC_CONST: tl.constexpr):
        """**The one injection function.**  Every tiling path funnels through it.

        ``acc`` is the fp32 dot of the *bf16* normalised activation with the gate rows (the same
        operand the projections consume), the quotient by ``hc`` is **not** narrowed before the
        sigmoid, and the only rounding is the single bf16 store.  This is the口径 the T=1 vector
        path uses, and it is the one that reproduces the device operator bit for bit at T=1
        (``raw/bench_hc.json``: ``inj.triton_vs_cann.max_abs = 0.0``).

        It used to differ per path — the ``KS>1`` stats kernel fed **fp32** xn and pre-narrowed
        the quotient, the ``KS>1``/``KS==1`` dot kernels pre-narrowed it — so "the same
        implementation" computed three different functions at T=1 / T=8 / T=128.  Injection is a
        multiplicative weight on the residual branch, so one bf16 ulp (0.39%) rescales a whole
        stream; the path must not depend on ``T`` or ``KS``.  Do not reintroduce a
        ``NARROW``/``KS`` branch here: the ablation axis is the down/up narrowing (D2),
        not this one.
        """
        return (2.0 * tl.sigmoid(acc / HC_CONST)).to(tl.bfloat16)

    @triton.jit
    def _hc_down_kernel(
        x_ptr,            # [T, D] bf16
        w_down_ptr,       # [RANK, D] bf16
        gamma_ptr,        # [D] fp32 (Gemma affine, applied as 1+gamma)
        lr_ptr,           # [T, RANK] bf16 out: silu(down(xn)/HC)
        xn_ptr,           # [T, D] bf16 out: normalised activation
        inj_ptr,          # [T, HC] bf16 out, or a dummy pointer
        gate_ptr,         # [HC, D] bf16, or a dummy pointer
        T,
        n_out: tl.constexpr,
        BT: tl.constexpr,
        RB: tl.constexpr,
        BK: tl.constexpr,
        HAS_GATE: tl.constexpr,
        NARROW: tl.constexpr,
        EPS: tl.constexpr,
        D_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tb = pid // n_out
        ob = pid % n_out
        t0 = tb * BT

        g_offs = tl.arange(0, HC_CONST)
        h_offs = tl.arange(0, H_CONST)
        rows = ob * RB + tl.arange(0, RB)

        for ti in range(BT):
            t_real = t0 + ti
            live = t_real < T
            t = tl.minimum(t_real, T - 1)  # keep every load in bounds; stores are masked

            # ---- pass 1: per-stream sum of squares (needs the whole row) ----
            x2 = tl.load(
                x_ptr + t * D_CONST + g_offs[:, None] * H_CONST + h_offs[None, :]
            ).to(tl.float32)
            sumsq = tl.sum(x2 * x2, axis=1)  # [HC]
            scale = tl.rsqrt(sumsq / H_CONST + EPS)

            acc = tl.zeros([RB], dtype=tl.float32)
            inj = tl.zeros([HC_CONST], dtype=tl.float32)

            # ---- pass 2: chunked normalise + down dot + optional injection ----
            for kb in tl.static_range(D_CONST // BK):
                k = kb * BK
                koffs = k + tl.arange(0, BK)
                group = k // H_CONST  # constexpr: BK divides H, one stream per chunk
                s_g = tl.sum(tl.where(g_offs == group, scale, 0.0))
                xc = tl.load(x_ptr + t * D_CONST + koffs).to(tl.float32)
                gc = tl.load(gamma_ptr + koffs).to(tl.float32)
                # Round to bf16 *before* the projections: the upstream path feeds a bf16
                # normalised activation to its linears, and the per-element value is identical
                # whether it is rounded per chunk or per row.
                xnb = ((xc * (1.0 + gc)) * s_g).to(tl.bfloat16)
                tl.store(
                    xn_ptr + t_real * D_CONST + koffs,
                    xnb,
                    mask=live & (ob == 0),
                )
                wv = tl.load(
                    w_down_ptr + rows[:, None] * D_CONST + koffs[None, :]
                ).to(tl.float32)
                acc += tl.sum(wv * xnb[None, :].to(tl.float32), axis=1)
                if HAS_GATE:
                    gw = tl.load(
                        gate_ptr + g_offs[:, None] * D_CONST + koffs[None, :]
                    ).to(tl.float32)
                    inj += tl.sum(gw * xnb[None, :].to(tl.float32), axis=1)

            # Narrow where the upstream module narrows: F.linear returns bf16, ``/hc`` stays
            # bf16, silu is computed in fp32 and stored back as bf16.  NARROW=True reproduces
            # those boundaries exactly; without them the result differs from the device
            # operator by ~2 bf16 ulp.  Injection is deliberately *not* part of the ablation:
            # it has exactly one口径 (``_injection_from_gate_dot``), independent of KS and T.
            if NARROW:
                lr = (acc / HC_CONST).to(tl.bfloat16).to(tl.float32)
                lr = (lr * tl.sigmoid(lr)).to(tl.bfloat16)
                tl.store(lr_ptr + t_real * RANK_CONST + rows, lr, mask=live)
            else:
                lr = acc / HC_CONST
                lr = lr * tl.sigmoid(lr)
                tl.store(lr_ptr + t_real * RANK_CONST + rows, lr.to(tl.bfloat16), mask=live)
            if HAS_GATE:
                inj = _injection_from_gate_dot(inj, HC_CONST)
                tl.store(
                    inj_ptr + t_real * HC_CONST + g_offs,
                    inj,
                    mask=live & (ob == 0),
                )

    @triton.jit
    def _hc_up_kernel(
        xn_ptr,           # [T, D] bf16
        w_up_ptr,         # [D, RANK] bf16
        lr_ptr,           # [T, RANK] bf16
        out_ptr,          # [T, H] bf16
        T,
        n_cb: tl.constexpr,
        BT: tl.constexpr,
        CB: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
        NARROW: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tb = pid // n_cb
        cb = pid % n_cb
        t0 = tb * BT
        c_offs = cb * CB + tl.arange(0, CB)
        k_offs = tl.arange(0, RANK_CONST)

        for ti in range(BT):
            t_real = t0 + ti
            live = t_real < T
            t = tl.minimum(t_real, T - 1)
            lr = tl.load(lr_ptr + t * RANK_CONST + k_offs).to(tl.float32)
            acc = tl.zeros([CB], dtype=tl.float32)
            for s in tl.static_range(HC_CONST):
                row = c_offs + s * H_CONST
                wv = tl.load(
                    w_up_ptr + row[:, None] * RANK_CONST + k_offs[None, :]
                ).to(tl.float32)
                g = tl.sum(wv * lr[None, :], axis=1)
                xn_s = tl.load(xn_ptr + t * D_CONST + row).to(tl.float32)
                if NARROW:
                    # upstream: sigmoid(bf16 gemm) * bf16 xn, rounded to bf16 per element,
                    # then a fp32-accumulated mean over the four streams
                    gb = g.to(tl.bfloat16).to(tl.float32)
                    prod = (tl.sigmoid(gb) * xn_s).to(tl.bfloat16).to(tl.float32)
                    acc += prod
                else:
                    acc += tl.sigmoid(g) * xn_s
            acc = acc / HC_CONST
            tl.store(out_ptr + t_real * H_CONST + c_offs, acc.to(tl.bfloat16), mask=live)


    # ------------------------------------------------------------------ #
    # tl.dot path (T >= 2).  The vector path above is a per-token matrix-
    # vector product: it re-reads the 128 KiB weight tile of its program for
    # *every* token, which is why T=8 cost 61.5 us and T=128 cost 763 us.
    # Here the weight tile is hoisted out of the token loop and the token
    # dimension becomes the M dimension of a cube (tl.dot) matmul, so the
    # weights are streamed once per program regardless of T.
    # ------------------------------------------------------------------ #

    @triton.jit
    def _hc_stats_kernel(
        x_ptr,            # [T, D] bf16
        gamma_ptr,        # [D] fp32
        gate_ptr,         # [HC, D] bf16 (read only when HAS_GATE)
        rstd_ptr,         # [T, HC] fp32 out
        inj_ptr,          # [T, HC] bf16 out (written only when HAS_GATE)
        T,
        HAS_GATE: tl.constexpr,
        HAS_INJ: tl.constexpr,
        BT_S: tl.constexpr,
        EPS: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
    ):
        """``BT_S`` tokens per program: the per-stream reciprocal RMS, plus injection when T is
        small enough that a per-token pass over ``gate`` (64 KiB) is cheaper than a
        split-K reduction."""
        pid = tl.program_id(0)
        h = tl.arange(0, H_CONST)
        s_offs = tl.arange(0, HC_CONST)
        toff = pid * BT_S + tl.arange(0, BT_S)
        tmask = toff < T
        inj = tl.zeros([BT_S, HC_CONST], dtype=tl.float32)
        for s in tl.static_range(HC_CONST):
            v = tl.load(x_ptr + toff[:, None] * D_CONST + (s * H_CONST + h)[None, :],
                        mask=tmask[:, None], other=0.0).to(tl.float32)
            ssq = tl.sum(v * v, axis=1)
            rstd = tl.rsqrt(ssq / H_CONST + EPS)
            tl.store(rstd_ptr + toff * HC_CONST + s, rstd, mask=tmask)
            if HAS_GATE:
                # bf16 xn, exactly like the two dot paths (N1): the gate dot must see the same
                # operand the down/up projections see, or T=8 would not be the same function as
                # T=1 / T=128.
                g = tl.load(gamma_ptr + s * H_CONST + h).to(tl.float32)
                xn = (v * (1.0 + g)[None, :]) * rstd[:, None]
                xnb = xn.to(tl.bfloat16)
                gw = tl.load(gate_ptr + s_offs[:, None] * D_CONST + (s * H_CONST + h)[None, :])
                inj += tl.sum(gw.to(tl.float32)[None, :, :] * xnb.to(tl.float32)[:, None, :],
                              axis=2)
        if HAS_INJ:
            iv = _injection_from_gate_dot(inj, HC_CONST)
            tl.store(inj_ptr + toff[:, None] * HC_CONST + s_offs[None, :],
                     iv, mask=tmask[:, None])

    @triton.jit
    def _hc_down_dot_kernel(
        x_ptr,            # [T, D] bf16
        w_down_ptr,       # [RANK, D] bf16
        gamma_ptr,        # [D] fp32
        rstd_ptr,         # [T, HC] fp32
        lr_ptr,           # [T, RANK] bf16  (KS == 1)
        part_ptr,         # [KS, T, RANK] fp32 (KS > 1)
        inj_ptr,          # [T, HC] bf16
        gate_ptr,         # [HC, D] bf16
        T,
        KS: tl.constexpr,
        BM: tl.constexpr,
        BK: tl.constexpr,
        HAS_GATE: tl.constexpr,
        NARROW: tl.constexpr,
        EPS: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
    ):
        pid = tl.program_id(0)
        ks = pid % KS
        m = pid // KS
        toff = m * BM + tl.arange(0, BM)
        tmask = toff < T
        r = tl.arange(0, RANK_CONST)
        kk = tl.arange(0, BK)
        acc = tl.zeros([BM, RANK_CONST], dtype=tl.float32)
        if HAS_GATE:
            g16 = tl.arange(0, 16)
            accg = tl.zeros([BM, 16], dtype=tl.float32)
        kchunk = D_CONST // KS
        for it in range(kchunk // BK):
            k0 = ks * kchunk + it * BK
            koff = k0 + kk
            xv = tl.load(x_ptr + toff[:, None] * D_CONST + koff[None, :],
                         mask=tmask[:, None], other=0.0).to(tl.float32)
            gv = tl.load(gamma_ptr + koff).to(tl.float32)
            stream = k0 // H_CONST
            rs = tl.load(rstd_ptr + toff * HC_CONST + stream, mask=tmask, other=0.0)
            ab = ((xv * (1.0 + gv)[None, :]) * rs[:, None]).to(tl.bfloat16)
            wv = tl.load(w_down_ptr + r[:, None] * D_CONST + koff[None, :])
            acc += tl.dot(ab, tl.trans(wv))
            if HAS_GATE:
                gwv = tl.load(
                    gate_ptr + (g16[:, None] % HC_CONST) * D_CONST + koff[None, :],
                    mask=(g16 < HC_CONST)[:, None], other=0.0)
                accg += tl.dot(ab, tl.trans(gwv))
        if KS == 1:
            if NARROW:
                lr = (acc / HC_CONST).to(tl.bfloat16).to(tl.float32)
                lr = (lr * tl.sigmoid(lr)).to(tl.bfloat16)
            else:
                lr = acc / HC_CONST
                lr = (lr * tl.sigmoid(lr)).to(tl.bfloat16)
            tl.store(lr_ptr + toff[:, None] * RANK_CONST + r[None, :], lr, mask=tmask[:, None])
        else:
            tl.store(part_ptr + ks * T * RANK_CONST + toff[:, None] * RANK_CONST + r[None, :],
                     acc, mask=tmask[:, None])
        if HAS_GATE:
            inj = _injection_from_gate_dot(accg, HC_CONST)
            tl.store(inj_ptr + toff[:, None] * HC_CONST + g16[None, :], inj,
                     mask=tmask[:, None] & (g16 < HC_CONST)[None, :])

    @triton.jit
    def _hc_up_dot_kernel(
        x_ptr,            # [T, D] bf16
        w_up_ptr,         # [D, RANK] bf16
        gamma_ptr,        # [D] fp32
        rstd_ptr,         # [T, HC] fp32
        lr_ptr,           # [T, RANK] bf16  (KS == 1)
        part_ptr,         # [KS, T, RANK] fp32 (KS > 1)
        out_ptr,          # [T, H] bf16
        T,
        n_cb: tl.constexpr,
        KS: tl.constexpr,
        BT: tl.constexpr,
        CB: tl.constexpr,
        NARROW: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
    ):
        pid = tl.program_id(0)
        m = pid // n_cb
        cb = pid % n_cb
        toff = m * BT + tl.arange(0, BT)
        tmask = toff < T
        c = cb * CB + tl.arange(0, CB)
        k = tl.arange(0, RANK_CONST)
        if KS == 1:
            lr = tl.load(lr_ptr + toff[:, None] * RANK_CONST + k[None, :],
                         mask=tmask[:, None], other=0.0)
        else:
            acc_lr = tl.zeros([BT, RANK_CONST], dtype=tl.float32)
            for ks in tl.static_range(KS):
                acc_lr += tl.load(part_ptr + ks * T * RANK_CONST
                                  + toff[:, None] * RANK_CONST + k[None, :],
                                  mask=tmask[:, None], other=0.0)
            if NARROW:
                v = (acc_lr / HC_CONST).to(tl.bfloat16).to(tl.float32)
                v = v * tl.sigmoid(v)
            else:
                v = acc_lr / HC_CONST
                v = v * tl.sigmoid(v)
            lr = v.to(tl.bfloat16)
        out = tl.zeros([BT, CB], dtype=tl.float32)
        for s in tl.static_range(HC_CONST):
            row = c + s * H_CONST
            wv = tl.load(w_up_ptr + row[:, None] * RANK_CONST + k[None, :])
            g = tl.dot(lr, tl.trans(wv))
            xv = tl.load(x_ptr + toff[:, None] * D_CONST + row[None, :],
                         mask=tmask[:, None], other=0.0).to(tl.float32)
            gv = tl.load(gamma_ptr + row).to(tl.float32)
            rs = tl.load(rstd_ptr + toff * HC_CONST + s, mask=tmask, other=0.0)
            if NARROW:
                gate = tl.sigmoid(g.to(tl.bfloat16).to(tl.float32))
                xn = ((xv * (1.0 + gv)[None, :]) * rs[:, None]).to(tl.bfloat16).to(tl.float32)
                out += (gate * xn).to(tl.bfloat16).to(tl.float32)
            else:
                gate = tl.sigmoid(g)
                xn = ((xv * (1.0 + gv)[None, :]) * rs[:, None])
                out += gate * xn
        out = out / HC_CONST
        tl.store(out_ptr + toff[:, None] * H_CONST + c[None, :], out.to(tl.bfloat16),
                 mask=tmask[:, None])


def _dot_config(t: int) -> Tuple[int, int, int, int, int, int]:
    """``(BM, BK, KS, BT, CB, n_cb)`` for the tl.dot path.

    * ``KS`` splits the 8192-wide reduction across programs so that even T=8 fills the
      machine: at T=8 there is only one 16-row block of tokens, so parallelism has to come
      from the K dimension.  The partial sums are fp32 and are reduced once in the up
      kernel's prologue (no atomics on Ascend, so a split-K needs an explicit reduction).
      At T>=128 the token dimension alone provides >=4 blocks, so KS=1 and the down kernel
      writes the narrowed ``lr`` directly.
    * ``BM`` is the token block: 16 at small T (the cube's minimum M), 32 above.
    * ``CB`` is the channel block of the up kernel: 4 streams x CB rows, and the rank tile
      ``[BT, 256]`` is shared by all four streams.
    """
    bm = 16 if t < 32 else 32
    if _ENV_DOWN_TILING and t >= 128:
        # H1 (on unless TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING=1): widen the M block only.  The
        # cube has one block per core (28 measured), so a grid below 28 blocks leaves the machine
        # idle; ``ceil(T/96) >= 28`` is the guard (T >= 2688).  One tier only -- every other T
        # keeps the old BM, so this can only affect shapes that were multi-wave anyway.
        bm = 96 if t >= 96 * 28 else 32
    ks = 1 if t >= 128 else 8
    bk = 128
    bt = 16 if t < 32 else (32 if t < 128 else 128)
    bt = min(bt, max(16, 1 << max(0, t - 1).bit_length()))
    cb = 128 if t < 32 else 64
    n_cb = H // cb
    return bm, bk, ks, bt, cb, n_cb


def _launch_dot(x, down, up, gamma, rstd, lr, part, h_out, inj, gate_w, t, eps, has_gate,
                narrow):
    bm, bk, ks, bt, cb, n_cb = _dot_config(t)
    n_m = -(-t // bm)
    n_mb = -(-t // bt)
    gate_for_stats = has_gate and ks > 1
    bt_s = 1 if gate_for_stats else 8
    _hc_stats_kernel[(-(-t // bt_s),)](
        x, gamma, (gate_w if gate_for_stats else down), rstd, inj, t,
        HAS_GATE=gate_for_stats, HAS_INJ=gate_for_stats, BT_S=bt_s, EPS=float(eps),
        D_CONST=D, H_CONST=H, HC_CONST=HC,
    )
    _hc_down_dot_kernel[(n_m * ks,)](
        x, down, gamma, rstd, lr, (part if ks > 1 else lr), inj, gate_w, t,
        KS=ks, BM=bm, BK=bk, HAS_GATE=(has_gate and ks == 1), NARROW=narrow, EPS=float(eps),
        D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
    )
    _hc_up_dot_kernel[(n_mb * n_cb,)](
        x, up, gamma, rstd, lr, (part if ks > 1 else lr), h_out, t,
        n_cb=n_cb, KS=ks, BT=bt, CB=cb, NARROW=narrow,
        D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
    )


def pick_blocks(t: int, num_programs: int) -> Tuple[int, int, int, int, int, int, int, int]:
    """``(n_out, n_tok, bt, rb, bk, n_cb, cb, bt_up)`` for this token count.

    The two kernels have opposite bottlenecks, so the split differs:

    * down: the out dimension is only 256, so the split is over out rows.  Each extra out
      block re-reads the normalised activation; each extra token block re-reads the 4 MiB
      weight.  The split minimises ``n_tok * 8192 + n_out * T * 32`` (elements).
    * up: the out dimension is 8192, so a per-channel split reads every weight element exactly
      once and only re-reads the 256-float rank vector per program.
    """
    p = max(1, int(num_programs))
    best = None
    for n_out in range(1, p + 1):
        if p % n_out or RANK % n_out:
            continue
        n_tok = p // n_out
        bt = -(-t // n_tok)
        cost = n_tok * D + n_out * t * (D // RANK)
        if best is None or cost < best[0]:
            best = (cost, n_out, n_tok, bt)
    assert best is not None
    _, n_out, n_tok, bt = best
    rb = RANK // n_out
    # keep the fp32 product tile near 64 KiB: RB * BK * 4 B
    bk = max(256, min(2048, 16384 // rb))
    while D % bk or H % bk:
        bk //= 2
    # up kernel: largest power-of-two channel split that still divides H
    n_cb = 1
    while n_cb * 2 <= p and n_cb * 2 <= H:
        n_cb *= 2
    bt_up = bt if t <= 64 else -(-t // max(1, p // n_cb))
    cb = H // n_cb
    return n_out, n_tok, bt, rb, bk, n_cb, cb, bt_up


def hc_mix(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    gate: Optional[torch.Tensor] = None,
    num_programs: int = 32,
    out: Optional[torch.Tensor] = None,
    injection: Optional[torch.Tensor] = None,
    narrow: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused ``HC.mix``: ``(mixed [T,H] bf16, injection [T,HC] bf16 or None)``.

    ``x`` is the flat ``[T, 8192]`` activation (the ACLNN operator wants ``[1,T,8192]``; the
    adapter does the unsqueeze).  ``down`` is ``[256, 8192]``, ``up`` is ``[8192, 256]``,
    ``gamma`` is fp32 ``[8192]``, ``gate`` (when given) is ``[4, 8192]``.
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError(f"triton is not available: {_TRITON_ERROR}")
    if x.ndim != 2 or x.shape[-1] != D:
        raise ValueError(f"x must be [T, {D}], got {tuple(x.shape)}")
    t = int(x.shape[0])
    if t <= 0:
        raise ValueError("T must be positive")

    x = x.contiguous()
    down = down.contiguous()
    up = up.contiguous()
    gamma = gamma.to(torch.float32).contiguous()
    has_gate = gate is not None
    gate_w = gate.contiguous() if has_gate else down  # dummy pointer, never read

    h_out = out if out is not None else torch.empty((t, H), dtype=x.dtype, device=x.device)
    lr = torch.empty((t, RANK), dtype=torch.bfloat16, device=x.device)
    inj = injection
    if has_gate:
        if inj is None:
            inj = torch.empty((t, HC), dtype=x.dtype, device=x.device)
    else:
        inj = lr  # dummy, never written

    if t >= 2:
        # tl.dot path: weights are streamed once per program instead of once per token.
        bm, bk, ks, bt, cb, n_cb = _dot_config(t)
        rstd = torch.empty((t, HC), dtype=torch.float32, device=x.device)
        part = (torch.empty((ks, t, RANK), dtype=torch.float32, device=x.device)
                if ks > 1 else lr)
        # N2: no ``xn`` buffer on this path.  The kernel re-derives the normalised activation
        # from ``x``/``gamma``/``rstd`` per tile; allocating it was 63 MB at T=3840 that no
        # kernel argument ever read.
        _launch_dot(x, down, up, gamma, rstd, lr, part, h_out, inj, gate_w, t, eps,
                    has_gate, narrow)
        return h_out, (inj if has_gate else None)

    # T=1 keeps the per-token vector path, which has to publish the normalised activation for
    # its second kernel; this is the only place ``xn`` is allocated.
    xn = torch.empty((t, D), dtype=torch.bfloat16, device=x.device)
    if _ENV_NUM_PROGRAMS is not None:  # N3: module-import-time read, not a hot-path lookup
        num_programs = _ENV_NUM_PROGRAMS

    n_out, n_tok, bt, rb, bk, n_cb, cb, bt_up = pick_blocks(t, num_programs)

    _hc_down_kernel[(n_tok * n_out,)](
        x,
        down,
        gamma,
        lr,
        xn,
        inj,
        gate_w,
        t,
        n_out=n_out,
        BT=bt,
        RB=rb,
        BK=bk,
        HAS_GATE=has_gate,
        NARROW=narrow,
        EPS=float(eps),
        D_CONST=D,
        HC_CONST=HC,
        H_CONST=H,
        RANK_CONST=RANK,
    )
    _hc_up_kernel[(max(1, -(-t // bt_up)) * n_cb,)](
        xn,
        up,
        lr,
        h_out,
        t,
        n_cb=n_cb,
        BT=bt_up,
        CB=cb,
        D_CONST=D,
        H_CONST=H,
        HC_CONST=HC,
        RANK_CONST=RANK,
        NARROW=narrow,
    )
    return h_out, (inj if has_gate else None)


__all__ = [
    "available",
    "unavailable_reason",
    "hc_mix",
    "pick_blocks",
    "HC",
    "H",
    "RANK",
    "D",
]
