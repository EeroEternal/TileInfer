"""The four TileLang phase kernels of ``hc_mix``.

``hc_mix_tl.py`` (host side) compiles and launches these; this module only *builds* IR.  Each
builder returns a ``PrimFunc`` whose token dimension is symbolic (``Tn``) and whose grid is
``T.ceildiv(Tn, <phase block>)`` -- so one compile serves every token count in a band and the
launch geometry is proportional to ``T`` at run time.

Phase split, and why it is four kernels and not one
---------------------------------------------------
The incumbent (``hc_mix.py``, Triton) is ``stats -> down(split-K) -> up``: three launches whose
only reason to exist is that triton-ascend has no grid barrier.  The TileLang carrier this
module replaces collapsed all of them into one kernel with three grid barriers and a grid of 16
blocks -- and that is what made it slow (``docs/topics/platform_facts.md``
§1.8): its latency is flat in ``T`` (36-39 us at T=1..16) because every phase runs inside the
same 16 blocks, one after another, with a full pipeline drain between phases.

Here every phase is its own launch with its own grid, so the block count is whatever the phase
needs (8 down blocks at T=1; at T=3840, 40 down blocks and 96 up blocks -- 960 without the
resident weight hoist) and no phase waits for another phase's blocks.  The price is one compiled
kernel per band per phase instead of one kernel.

The arithmetic is deliberately the incumbent's, point for point
---------------------------------------------------------------
Bitwise equality with ``hc_mix.py`` is a requirement, so the kernels reproduce its narrowing
points, its reduction split and its accumulation order, not a re-derivation:

* ``stats``  sums squares over the **whole 2048-column stream in one reduction** (the old port
  summed four 512-column quarters and added them, which is a different fp32 tree and is why its
  ``rstd`` was 1 ULP off);
* ``down``   splits K exactly like ``_dot_config``: ``KS=8`` contiguous 1024-column ranges at
  ``T < 128``, ``KS=1`` above, and inside a range ascending 128-column chunks accumulated in
  the L0C;
* ``reduce`` adds the ``KS`` fp32 partials in ascending ``ks`` order, then ``/HC`` -> bf16 ->
  SiLU -> bf16 (the incumbent's ``NARROW=True`` epilogue);
* ``up``     one 256-deep cube dot per stream, ``s = 0..3`` ascending, ``gate = sigmoid(bf16(g))``,
  ``xn = bf16((x*(1+gamma))*rstd)``, the product **not** narrowed, ``out/4 -> bf16``.

``T = 1`` is **not** covered by that claim: ``hc_mix.py`` branches ``if t >= 2`` into the dot
path and keeps a per-token vector path below that, whose 8192-deep contraction is a ``tl.sum``
tree rather than a cube MMA.  See ``hc_mix_tl.MIN_T``.

The one thing that is *not* structurally identical is the intra-reduction tree of the 2048-wide
vector reductions (``ssq`` and the gate dot): TileLang lowers ``T.reduce_sum`` to a per-lane
ascending accumulate plus ``AscendAllReduce``, while Triton hands ``linalg.reduce`` to the same
bishengir backend.  See ``docs/topics/hc_chain.md`` §10 (original ``docs/design/hc_mix_tl_rewrite_20261211.md`` §5, 已归档) -- that is the residual
ULP risk, and it is why the validation script compares phase intermediates, not just ``out``.

Grid per phase (``n_m = ceil(T/bm)``, ``n_mb = ceil(T/bt)``, ``n_t = ceil(T/bts)``,
``nrc = RANK/RC``):

     stats   n_t                        one program per ``bts`` tokens, all 4 streams
     down    n_m * nks                  split-K partials (nks=8) or the whole K range (nks=1)
     reduce  n_m * nrc                  the KS partials of a rank-column block, summed in order
     up      ceil(T / (bt*L)) * n_cb     (token group, channel block); ``L`` token blocks each

Every one is ``ceil(T / block) * <static factor>``, i.e. proportional to ``T``.
"""

from __future__ import annotations

import logging

try:
    import tilelang  # noqa: F401  (only to Fail early / report availability)
    import tilelang.ascend.language as T

    _TL_AVAILABLE = True
    _TL_ERROR = ""
except Exception as exc:  # pragma: no cover - a box without tilelang
    tilelang = None  # type: ignore[assignment]
    T = None  # type: ignore[assignment]
    _TL_AVAILABLE = False
    _TL_ERROR = f"{type(exc).__name__}: {exc}"

HC = 4          # hyper-connection streams
H = 2048        # hidden size of one stream
RANK = 256      # low-rank bottleneck
D = HC * H      # 8192

#: Rank columns per ``reduce`` program.  A pure parallelism knob: every output element is a sum
#: over the same ``nks`` partials in the same order, so this cannot change a bit.  At T=1 it
#: turns the reduce phase's 128 KiB of partials from one block into four blocks of 32 KiB.
RC = 64

_log = logging.getLogger(__name__)


def _need_tl() -> None:
    if not _TL_AVAILABLE:
        raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")


def build_stats(bts: int, has_gate: bool, eps: float = 1e-6):
    """``rstd[HC, T]`` and, when ``has_gate``, ``inj[T, HC]``.

    Mirrors ``hc_mix._hc_stats_kernel``: one program per ``bts`` tokens, ``s = 0..3`` streams in
    ascending order, one 2048-wide fp32 reduction per stream for ``ssq``, and -- when a gate is
    given -- one further 2048-wide reduction per (stream, gate row), accumulated into ``inj`` in
    stream order, then ``2*sigmoid(bf16(inj/HC))``.

    ``bts`` is 1 on the split-K band and 8 above it, exactly the incumbent's ``BT_S``
    (``bt_s = 1 if gate_for_stats else 8``).  The gate is only ever computed with ``bts = 1``,
    because above ``T = 128`` the incumbent computes it in the down kernel instead
    (``gate_for_stats = has_gate and ks > 1``).

    UB: ``xb`` ``bts*4 KiB`` + ``xf`` ``bts*8 KiB`` + ``gub`` 8 KiB + ``gw`` 16 KiB +
    ``prod`` ``4*bts*8 KiB``.  At ``bts = 1`` (the gate case) 68 KiB, at ``bts = 8`` (no gate)
    96 KiB -- both inside 192 KiB.  The gate buffers are not allocated at all without a gate.
    """
    _need_tl()
    bts = int(bts)
    if bts <= 0:
        raise ValueError("bts must be positive")
    gate_cols = HC * bts
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(X: T.Tensor((Tn, D), "bfloat16"),
             GAMMA: T.Tensor((D,), "float32"),
             GATE: T.Tensor((HC, D), "bfloat16"),
             RSTD: T.Tensor((HC, Tn), "float32"),
             INJ: T.Tensor((Tn, HC), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, bts)) as bx:
            t0 = bx * bts
            xb = T.alloc_shared((bts, H), "bfloat16")
            xf = T.alloc_shared((bts, H), "float32")
            ssq = T.alloc_shared((bts,), "float32")
            rsh = T.alloc_shared((bts,), "float32")
            if has_gate:
                gub = T.alloc_shared((H,), "float32")
                gw = T.alloc_shared((HC, H), "bfloat16")
                prod = T.alloc_shared((gate_cols, H), "float32")
                gsum = T.alloc_shared((gate_cols,), "float32")
                inj = T.alloc_shared((bts, HC), "float32")
                ivb = T.alloc_shared((bts, HC), "bfloat16")
                with T.SimtVF():
                    for r, g in T.Parallel(bts, HC):
                        inj[r, g] = T.float32(0)
            # ---- streams, ascending: the incumbent's `for s in static_range(HC)` ----
            for s in tuple(range(HC)):
                T.copy(X[t0:t0 + bts, s * H:(s + 1) * H], xb)
                with T.SimtVF():
                    for r, c in T.Parallel(bts, H):
                        xf[r, c] = (T.Cast("float32", xb[r, c])
                                    * T.Cast("float32", xb[r, c]))
                # ONE reduction over the full 2048 columns -- not four quarters.
                with T.SimtVF():
                    T.reduce_sum(xf, ssq, dim=1, clear=True)
                with T.SimtVF():
                    for r in T.Parallel(bts):
                        rsh[r] = T.rsqrt(ssq[r] / T.float32(H) + T.float32(eps))
                T.copy(rsh, RSTD[s, t0:t0 + bts])
                if has_gate:
                    T.copy(GAMMA[s * H:(s + 1) * H], gub)
                    T.copy(GATE[0:HC, s * H:(s + 1) * H], gw)
                    # xn rounded to bf16 *before* the gate dot: the same operand the
                    # projections see.  `prod` carries all HC gate rows in one buffer, so the
                    # reduce below is a single op -- the incumbent's `[bts, HC, 2048]` reduce.
                    with T.SimtVF():
                        for g, r, c in T.Parallel(HC, bts, H):
                            prod[g * bts + r, c] = (
                                T.Cast("float32", gw[g, c])
                                * T.Cast("float32", T.Cast(
                                    "bfloat16",
                                    (T.Cast("float32", xb[r, c])
                                     * (T.float32(1) + gub[c])) * rsh[r])))
                    with T.SimtVF():
                        T.reduce_sum(prod, gsum, dim=1, clear=True)
                    with T.SimtVF():
                        for g, r in T.Parallel(HC, bts):
                            inj[r, g] = inj[r, g] + gsum[g * bts + r]
            if has_gate:
                # 2*sigmoid(bf16(inj/HC)) -> bf16: the incumbent's one injection function.
                with T.SimtVF():
                    for r, g in T.Parallel(bts, HC):
                        ivb[r, g] = T.Cast("bfloat16", T.float32(2) / (
                            T.float32(1) + T.exp(-T.Cast(
                                "float32",
                                T.Cast("bfloat16", inj[r, g] / T.float32(HC))))))
                T.copy(ivb, INJ[t0:t0 + bts, 0:HC])

    return main


def build_down(bm: int, bk: int, nks: int, has_gate: bool, narrow: bool = True):
    """``x_norm @ W_down^T``, split-K over contiguous K ranges.

    ``nks > 1``: this program owns ``[ks*kchunk, (ks+1)*kchunk)`` with ``kchunk = D // nks`` and
    writes its **fp32** partial to ``PART[ks]``; the epilogue belongs to
    :func:`build_reduce`.  ``nks == 1``: it owns all 8192 columns and writes the narrowed ``LR``
    (and the injection when a gate is given), exactly like the incumbent at ``T >= 128``.

    Ascending 128-column chunks accumulated into the L0C, the first peeled so ``clear_accum``
    stays a compile-time bool.  The chunk loop is *rolled* with a runtime ``k0`` (the
    incumbent's own ``for it in range(kchunk // BK)``) and all ``HC`` ``rstd`` rows are staged in
    UB once, so the per-chunk stream (``k0 // H``) costs an index instead of a DMA and the
    scheduler can pipeline chunk DMAs across iterations.  ``kchunk`` divides or is divisible by
    ``H``, so a program never straddles two norm streams.

    UB: ``xub/xnb`` ``2*bm*bk`` bf16 + ``rall`` ``HC*bm`` f32 + the L0C->UB staging tile
    ``(bm/2)*RANK`` f32 (8 KiB at bm=16, 48 KiB at bm=96).  L1: ``wd_l1`` 64 KiB + ``a_l1``
    ``bm*bk`` bf16 (+ ``gw_l1`` 4 KiB when a gate is given).
    """
    _need_tl()
    bm, bk, nks = int(bm), int(bk), int(nks)
    if bm % 16 or bm % 2:
        raise ValueError(f"bm must be an even multiple of 16, got {bm}")
    if D % nks or (D // nks) % bk:
        raise ValueError(f"nks={nks}, bk={bk} do not tile D={D}")
    kchunk = D // nks
    if kchunk < H:
        if H % kchunk:
            raise ValueError(f"kchunk={kchunk} must divide H={H} (one norm stream/program)")
    elif kchunk % H:
        raise ValueError(f"kchunk={kchunk} must be a multiple of H={H}")
    half = bm // 2
    per_stream = kchunk >= H          # nks==1: the K loop walks whole streams
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(X: T.Tensor((Tn, D), "bfloat16"),
             DOWNW: T.Tensor((RANK, D), "bfloat16"),
             GAMMA: T.Tensor((D,), "float32"),
             GATE: T.Tensor((HC, D), "bfloat16"),
             RSTD: T.Tensor((HC, Tn), "float32"),
             PART: T.Tensor((nks, Tn, RANK), "float32"),
             LR: T.Tensor((Tn, RANK), "bfloat16"),
             INJ: T.Tensor((Tn, HC), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, bm) * nks) as pid:
            tid = pid // nks
            ks = pid % nks
            t0 = tid * bm
            xub = T.alloc_shared((bm, bk), "bfloat16")
            xnb = T.alloc_shared((bm, bk), "bfloat16")
            gub = T.alloc_shared((bk,), "float32")
            rall = T.alloc_shared((HC, bm), "float32")
            pacc = T.alloc_shared((half, RANK), "float32")
            rbf = T.alloc_shared((half, RANK), "bfloat16")
            a_l1 = T.alloc_l1((bm, bk), "bfloat16")
            wd_l1 = T.alloc_l1((RANK, bk), "bfloat16")
            dacc = T.alloc_l0c((bm, RANK), "float32")
            if has_gate:
                gwub = T.alloc_shared((16, bk), "bfloat16")
                gw_l1 = T.alloc_l1((16, bk), "bfloat16")
                gd_acc = T.alloc_l0c((bm, 16), "float32")
                pgacc = T.alloc_shared((half, 16), "float32")
                gbf = T.alloc_shared((half, HC), "bfloat16")

            # A *rolled* loop over 128-column chunks with a runtime ``k0`` -- the incumbent's
            # own structure (``for it in range(kchunk // BK)``).  Rolling it matters twice:
            # the four streams of the ``nks == 1`` band become one loop body instead of 64
            # unrolled ones (compile time 7 s instead of >10 min), and the scheduler can
            # pipeline the chunk DMAs across iterations.
            #
            # All four ``rstd`` rows are staged in UB once, so the per-chunk stream (a runtime
            # ``k0 // H``, exactly the incumbent's) costs an index, not a DMA.  ``clear_accum``
            # has to be a compile-time bool, so the first chunk is peeled.
            T.copy(RSTD[0:HC, t0:t0 + bm], rall)
            base = 0 if per_stream else ks * kchunk
            chunks = (D // bk) if per_stream else (kchunk // bk)

            # peel: initialises the L0C accumulators (clear_accum=True)
            k0 = base
            stream = k0 // H
            T.copy(X[t0:t0 + bm, k0:k0 + bk], xub)
            T.copy(GAMMA[k0:k0 + bk], gub)
            with T.SimtVF():
                for r, c in T.Parallel(bm, bk):
                    xnb[r, c] = T.Cast("bfloat16",
                                       (T.Cast("float32", xub[r, c])
                                        * (T.float32(1) + gub[c])) * rall[stream, r])
            T.copy(xnb, a_l1)
            T.copy(DOWNW[0:RANK, k0:k0 + bk], wd_l1)
            T.gemm(a_l1, wd_l1, dacc, transpose_B=True, clear_accum=True)
            if has_gate:
                with T.SimtVF():
                    for g, c in T.Parallel(16, bk):
                        gwub[g, c] = T.Cast("bfloat16", T.float32(0))
                T.copy(GATE[0:HC, k0:k0 + bk], gwub[0:HC, 0:bk])
                T.copy(gwub, gw_l1)
                T.gemm(a_l1, gw_l1, gd_acc, transpose_B=True, clear_accum=True)

            # the remaining chunks, ascending in K
            for i in T.serial(chunks - 1):
                k0 = base + (i + 1) * bk
                stream = k0 // H
                T.copy(X[t0:t0 + bm, k0:k0 + bk], xub)
                T.copy(GAMMA[k0:k0 + bk], gub)
                with T.SimtVF():
                    for r, c in T.Parallel(bm, bk):
                        xnb[r, c] = T.Cast("bfloat16",
                                           (T.Cast("float32", xub[r, c])
                                            * (T.float32(1) + gub[c])) * rall[stream, r])
                T.copy(xnb, a_l1)
                T.copy(DOWNW[0:RANK, k0:k0 + bk], wd_l1)
                T.gemm(a_l1, wd_l1, dacc, transpose_B=True, clear_accum=False)
                if has_gate:
                    # rows 0..HC-1 are the gate, rows HC..15 zero: the incumbent's masked
                    # `g16 % HC` layout, so the cube's N=16 tile has the same shape.
                    with T.SimtVF():
                        for g, c in T.Parallel(16, bk):
                            gwub[g, c] = T.Cast("bfloat16", T.float32(0))
                    T.copy(GATE[0:HC, k0:k0 + bk], gwub[0:HC, 0:bk])
                    T.copy(gwub, gw_l1)
                    T.gemm(a_l1, gw_l1, gd_acc, transpose_B=True, clear_accum=False)

            T.dual_copy(dacc, pacc)
            if nks > 1:
                # fp32 partial; the reduce phase owns the epilogue.
                T.dual_copy(pacc, PART[ks, t0:t0 + bm, 0:RANK])
            else:
                # ---- the incumbent's NARROW epilogue, in the down kernel ----
                if narrow:
                    with T.SimtVF():
                        for r, c in T.Parallel(half, RANK):
                            v = T.Cast("float32", T.Cast("bfloat16",
                                                         pacc[r, c] / T.float32(HC)))
                            rbf[r, c] = T.Cast("bfloat16",
                                               v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
                else:
                    with T.SimtVF():
                        for r, c in T.Parallel(half, RANK):
                            v = pacc[r, c] / T.float32(HC)
                            rbf[r, c] = T.Cast("bfloat16",
                                               v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
                T.dual_copy(rbf, LR[t0:t0 + bm, 0:RANK])
                if has_gate:
                    T.dual_copy(gd_acc, pgacc)
                    with T.SimtVF():
                        for r, g in T.Parallel(half, HC):
                            gbf[r, g] = T.Cast("bfloat16", T.float32(2) / (
                                T.float32(1) + T.exp(-T.Cast(
                                    "float32",
                                    T.Cast("bfloat16", pgacc[r, g] / T.float32(HC))))))
                    T.dual_copy(gbf, INJ[t0:t0 + bm, 0:HC])

    return main


def build_reduce(bm: int, nks: int, narrow: bool = True):
    """``PART[0..nks-1]`` summed in ascending ``ks`` -> ``/HC`` -> bf16 -> SiLU -> bf16 ``LR``.

    Bit-for-bit the prologue of the incumbent's ``_hc_up_dot_kernel`` (``KS > 1`` branch),
    hoisted out of the up kernel so the partials are read once instead of once per (token
    block, channel block) -- at T=1 that is 128 KiB instead of 2 MiB.

    ``RC`` rank columns per program (``nrc = RANK // RC`` blocks per token block): a pure
    parallelism knob, never an arithmetic order.
    """
    _need_tl()
    bm, nks = int(bm), int(nks)
    if nks < 2:
        raise ValueError("the reduce phase only exists for nks > 1")
    if RANK % RC or bm % 2:
        raise ValueError(f"RC={RC} must divide RANK={RANK}; bm must be even")
    nrc = RANK // RC
    half = bm // 2
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(PART: T.Tensor((nks, Tn, RANK), "float32"),
             LR: T.Tensor((Tn, RANK), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, bm) * nrc) as pid:
            tid = pid // nrc
            t0 = tid * bm
            c0 = (pid % nrc) * RC
            tmp = T.alloc_shared((half, RC), "float32")
            acc = T.alloc_shared((half, RC), "float32")
            lrb = T.alloc_shared((half, RC), "bfloat16")
            for ks in tuple(range(nks)):
                T.dual_copy(PART[ks, t0:t0 + bm, c0:c0 + RC], tmp)
                with T.SimtVF():
                    for r, c in T.Parallel(half, RC):
                        acc[r, c] = (tmp[r, c] if ks == 0 else acc[r, c] + tmp[r, c])
            if narrow:
                with T.SimtVF():
                    for r, c in T.Parallel(half, RC):
                        v = T.Cast("float32", T.Cast("bfloat16",
                                                     acc[r, c] / T.float32(HC)))
                        lrb[r, c] = T.Cast("bfloat16",
                                           v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
            else:
                with T.SimtVF():
                    for r, c in T.Parallel(half, RC):
                        v = acc[r, c] / T.float32(HC)
                        lrb[r, c] = T.Cast("bfloat16",
                                           v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
            T.dual_copy(lrb, LR[t0:t0 + bm, c0:c0 + RC])

    return main


def build_up(bt: int, cb: int, l_blocks: int = 1, narrow: bool = True):
    """``sigmoid(lr @ W_up^T)`` gated onto the normalised activation, meaned over 4 streams.

    Mirrors ``_hc_up_dot_kernel`` (and, at ``l_blocks > 1``, ``_hc_up_dot_resident_kernel``,
    which differs only in loop nesting and is proven bit-identical by the incumbent's
    ``p0c_selftest``): ``s = 0..3`` ascending, ``gate = sigmoid(bf16(g))``,
    ``xn = bf16((x*(1+gamma))*rstd)``, ``out += gate * xn`` in fp32, ``out/HC -> bf16``.

    ``l_blocks`` token blocks per program with the four ``[cb, RANK]`` weight slabs hoisted into
    L1: the resident trick, which keeps weight traffic at ``n_groups`` re-reads instead of one
    per token block at large ``T``.  ``l_blocks = 1`` is the plain kernel (the decode form).

    UB: ``lr`` ``bt*RANK`` bf16 + ``oacc/ghalf`` ``(bt/2)*cb`` f32 + ``xh/obf`` bf16.
    L1: ``HC*cb*RANK`` bf16 of weights + ``bt*RANK`` bf16 of ``lr``.
    """
    _need_tl()
    bt, cb, l_blocks = int(bt), int(cb), int(l_blocks)
    if bt % 16 or bt % 2:
        raise ValueError(f"bt must be an even multiple of 16, got {bt}")
    if l_blocks < 1:
        raise ValueError("l_blocks must be >= 1")
    if H % cb:
        raise ValueError(f"cb={cb} must divide H={H}")
    n_cb = H // cb
    half = bt // 2
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(X: T.Tensor((Tn, D), "bfloat16"),
             UP: T.Tensor((D, RANK), "bfloat16"),
             GAMMA: T.Tensor((D,), "float32"),
             RSTD: T.Tensor((HC, Tn), "float32"),
             LR: T.Tensor((Tn, RANK), "bfloat16"),
             OUT: T.Tensor((Tn, H), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, bt * l_blocks) * n_cb) as pid:
            grp = pid // n_cb
            c0 = (pid % n_cb) * cb
            lrub = T.alloc_shared((bt, RANK), "bfloat16")
            lr_l1 = T.alloc_l1((bt, RANK), "bfloat16")
            rsh = T.alloc_shared((bt,), "float32")
            gh = T.alloc_shared((cb,), "float32")
            ghalf = T.alloc_shared((half, cb), "float32")
            xh = T.alloc_shared((half, cb), "bfloat16")
            oacc = T.alloc_shared((half, cb), "float32")
            obf = T.alloc_shared((half, cb), "bfloat16")
            wu_l1 = [T.alloc_l1((cb, RANK), "bfloat16") for _ in tuple(range(HC))]
            uacc = T.alloc_l0c((bt, cb), "float32")
            # loop-invariant prologue: the four slabs this program owns, read once
            for s in tuple(range(HC)):
                T.copy(UP[c0 + s * H:c0 + s * H + cb, 0:RANK], wu_l1[s])
            for lb in T.serial(l_blocks):
                t0 = (grp * l_blocks + lb) * bt
                T.copy(LR[t0:t0 + bt, 0:RANK], lrub)
                T.copy(lrub, lr_l1)
                with T.SimtVF():
                    for r, c in T.Parallel(half, cb):
                        oacc[r, c] = T.float32(0)
                for s in tuple(range(HC)):
                    T.copy(RSTD[s, t0:t0 + bt], rsh)
                    T.copy(GAMMA[c0 + s * H:c0 + s * H + cb], gh)
                    T.gemm(lr_l1, wu_l1[s], uacc, transpose_B=True, clear_accum=True)
                    T.dual_copy(uacc, ghalf)
                    T.dual_copy(X[t0:t0 + bt, c0 + s * H:c0 + s * H + cb], xh)
                    if narrow:
                        with T.SimtVF():
                            for r, c in T.Parallel(half, cb):
                                gv = T.Cast("float32", T.Cast("bfloat16", ghalf[r, c]))
                                xn = ((T.Cast("float32", xh[r, c])
                                       * (T.float32(1) + gh[c])) * rsh[r])
                                # the product is *not* narrowed: the vendor's F1F2F3F4 = 1110
                                # has F4 = 0, and the incumbent adds `gate * xn` as-is.
                                oacc[r, c] = oacc[r, c] + (
                                    (T.float32(1) / (T.float32(1) + T.exp(-gv)))
                                    * T.Cast("float32", T.Cast("bfloat16", xn)))
                    else:
                        with T.SimtVF():
                            for r, c in T.Parallel(half, cb):
                                gv = ghalf[r, c]
                                xn = ((T.Cast("float32", xh[r, c])
                                       * (T.float32(1) + gh[c])) * rsh[r])
                                oacc[r, c] = oacc[r, c] + (
                                    (T.float32(1) / (T.float32(1) + T.exp(-gv))) * xn)
                with T.SimtVF():
                    for r, c in T.Parallel(half, cb):
                        obf[r, c] = T.Cast("bfloat16", oacc[r, c] / T.float32(HC))
                T.dual_copy(obf, OUT[t0:t0 + bt, c0:c0 + cb])

    return main


__all__ = ["build_stats", "build_down", "build_reduce", "build_up",
           "HC", "H", "RANK", "D", "RC"]
