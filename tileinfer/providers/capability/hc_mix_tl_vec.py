"""The ``hc_mix`` **T = 1 vector path** in TileLang -- and why it is not wired in.

What this is
------------
``hc_mix.hc_mix`` branches on ``T``: ``t >= 2`` runs the ``tl.dot`` path, ``t == 1`` runs a
per-token **vector** path (``_hc_down_kernel`` / ``_hc_up_kernel``) whose 8192-deep contraction is
``acc += tl.sum(wv * xnb, axis=1)`` over four 2048-column chunks instead of a cube MMA.  That
vector path is the last Triton remnant of ``hc_mix`` (81 calls/step; see
``docs/topics/hc_chain.md`` and registry §2.16), and this module is its
TileLang port: two phase kernels, same geometry (32 down programs of 8 rank rows, 32 up programs
of 64 channels), same 4 x 2048 chunk order, same narrowing points, same epilogues.

Status: **ported, not bitwise, therefore not wired** (``hc_mix_tl.MIN_T`` stays 2)
------------------------------------------------------------------------------
``torch.equal`` against the Triton vector path is the acceptance target, and three of the four
arithmetic stages can be -- and are -- reproduced exactly:

    stage                                   verdict
    -------------------------------------   ------------------------------------------------
    normalised activation ``xn``            exact: ``bf16((x*(1+gamma))*rstd)``, one narrowing
    ``rstd``                                exact formula; the *reduction tree* of ``ssq`` is
                                            the residual unknown (below)
    down / up epilogues (``/HC``, SiLU      exact: same order, same bf16 rounding, same
    order, gate narrow, injection)          ``2/(1+exp(-v))`` form
    the four fp32 reductions                **not expressible** -- see next paragraph

The reductions are the blocker.  Triton lowers every ``tl.sum(..., axis=1)`` in the vector path
to ``linalg.reduce`` -> ``hivm.hir.vreduce <sum> ... reduce_dims = [1]`` (verified in the cached
adapter IR of the compiled T=1 kernel, ``~/.triton/cache/*/_hc_down_kernel.ttadapter``), i.e. the
adder tree is chosen by **bishengir's own vector-reduce codegen**.  TileLang has no primitive that
emits ``hivm.hir.vreduce`` (zero occurrences in the whole installed tree); ``T.reduce_sum`` always
lowers to ``tl::AscendAllReduce<SumOp, threads, scale, off>`` over a *thread-lane* layout -- for
this kernel: each of 128 threads sums its 16 elements in the order
``0,2,4,...,14,1,3,...,15`` and then a 32-lane hardware ``asc_reduce_add`` per warp plus a 4-value
fold.  Two different code generators, therefore two trees, therefore no bitwise claim: the port
reproduces the vector path *except* at the four reductions, and which elements that costs is an
empirical question that only a device can answer.

What it is for
--------------
1. it is the artifact the settlement experiment runs (``/home/userlist/zxs/hc_mix_t1_validate.py``
   ``--mode check``: ``torch.equal`` port vs incumbent at T=1, plus the per-phase ULP table);
2. it removes every Triton *structural* question from that experiment except the tree: if the
   device says ``torch.equal`` holds, the two trees agree and ``MIN_T`` can become 1 with a
   three-line change in ``hc_mix.py``; if it says ``<= 1 ULP on n elements``, the U-class package
   in the design doc decides.

Nothing here is reachable from ``hc_mix``: there is no env gate, no dispatch hook and no default
flip.  ``hc_mix.py`` is untouched, so the incumbent T=1 path -- and the dot-path carrier's device
validation -- stay exactly as they were.

Arithmetic, point by point (``narrow=True``, the shipped form)
--------------------------------------------------------------
Down (per token, per program ``ob``, four chunks ``kb = 0..3`` of 2048 columns)::

    ssq[g]  = sum_{c} x[g,c]^2                (one 2048-wide fp32 reduction per stream)
    rstd[g] = rsqrt(ssq[g] / 2048 + eps)
    xnb[c]  = bf16((f32(x[k0+c]) * (1 + gamma[k0+c])) * rstd[k0 // 2048])
    acc[r] += sum_{c} f32(down[ob*8+r, k0+c]) * f32(xnb[c])          # fp32, ascending kb
    inj[g] += sum_{c} f32(gate[g, k0+c]) * f32(xnb[c])
    lr[r]   = bf16(bf16(acc[r]/4) * sigmoid(bf16(acc[r]/4)))
    inj[g]  = bf16(2 / (1 + exp(-bf16(inj[g]/4))))

Up (per token, per program ``cb``)::

    g[r]   = sum_k f32(up[cb0+s*2048+r, k]) * f32(lr[k])             # s = 0..3 ascending
    acc[r] += sigmoid(bf16(g[r])) * f32(xn[cb0+s*2048+r])            # product not narrowed
    out[r]  = bf16(acc[r] / 4)

Two things the incumbent computes that are *not* reproduced literally, both exact:

* ``s_g = tl.sum(tl.where(g_offs == group, scale, 0.0))`` (a 4-element reduce) is ``scale[group]``
  bit for bit: adding zeros to a finite value is exact, and ``rstd`` is never ``-0.0``
  (``rsqrt`` of a non-negative fp32 is ``+0.0`` or a positive normal).  The port indexes
  ``rstd[group]`` directly;
* ``xn`` is *materialised* (a ``[T, D]`` bf16 workspace), exactly like the incumbent -- the up
  kernel reads it instead of recomputing it.  That is a real difference from the dot path, which
  re-derives ``xn`` from ``x``/``gamma``/``rstd``; the values are identical only if ``rstd`` is.

Graph capture: :func:`prepare` compiles and allocates everything; :func:`launch` performs no
allocation, no host sync and no device read (``tests/test_hc_mix_tl_vec.py`` pins it).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

from . import hc_mix_tl_phases as PH

try:
    import tilelang

    _TL_AVAILABLE = True
    _TL_ERROR = ""
except Exception as exc:  # pragma: no cover - a box without tilelang
    tilelang = None  # type: ignore[assignment]
    _TL_AVAILABLE = False
    _TL_ERROR = f"{type(exc).__name__}: {exc}"

_log = logging.getLogger(__name__)

HC = PH.HC
H = PH.H
RANK = PH.RANK
D = PH.D

#: Host g++ is 10.3; its libstdc++ lacks std::bit_cast, which tl_templates needs.
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]


def available() -> bool:
    return _TL_AVAILABLE


def unavailable_reason() -> str:
    return _TL_ERROR


# --------------------------------------------------------------------------- #
# Geometry: the incumbent's ``pick_blocks(1, 32)``, not a new choice
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class VecCfg:
    """The T=1 vector path's static parameters -- ``hc_mix.pick_blocks(1, 32)``.

    ``pick_blocks`` minimises ``n_tok * D + n_out * T * (D // RANK)``; at ``T = 1`` with
    ``num_programs = 32`` that is ``n_out = 32, n_tok = 1, bt = 1, rb = RANK/32 = 8,
    bk = 2048``, and the up split is ``n_cb = 32, cb = H/32 = 64, bt_up = 1``.  Pinned field by
    field against ``pick_blocks`` in ``tests/test_hc_mix_tl_vec.py``; the values are constants,
    not a re-derivation, because ``bk`` decides the chunk order of the fp32 accumulation.
    """

    n_out: int = 32     # down programs over the 256 rank rows
    rb: int = 8         # rank rows per down program
    bk: int = 2048      # columns per chunk == H, so one norm stream per chunk
    n_cb: int = 32      # up programs over 2048 channels
    cb: int = 64        # channels per up program
    bt: int = 1         # tokens per program (the vector path is per token)
    narrow: bool = True
    has_gate: bool = True
    eps: float = 1e-6

    @property
    def nchunk(self) -> int:
        return D // self.bk

    @property
    def names(self) -> Tuple[str, ...]:
        return ("down", "up")

    def grids(self, t: int) -> Dict[str, int]:
        """Launch geometry at ``t`` tokens: both phases are ``t * <static factor>``."""
        t = int(t)
        return {"down": -(-t // self.bt) * self.n_out, "up": -(-t // self.bt) * self.n_cb}


def cfg_for(t: int, narrow: bool = True, has_gate: bool = True, eps: float = 1e-6) -> VecCfg:
    """The one band of this module.  ``T`` reaches only the grid, never the compiler.

    The values are the incumbent's ``pick_blocks(1, 32)``, so they are *T-independent by
    construction*: the vector path is the T=1 path, and at ``T >= 2`` the incumbent (and
    ``hc_mix_tl``) use the dot path instead.
    """
    t = int(t)
    if t <= 0:
        raise ValueError("T must be positive")
    return VecCfg(narrow=bool(narrow), has_gate=bool(has_gate), eps=float(eps))


# --------------------------------------------------------------------------- #
# Phase kernels (IR only; hc_mix_tl_phases owns the reduction vocabulary)
# --------------------------------------------------------------------------- #
def build_down_vec(cfg: VecCfg):
    """``_hc_down_kernel`` at ``BT = 1``: ``ssq -> xn -> down dot (+ gate dot) -> epilogue``.

    One program per ``(token, 8 rank rows)``; it re-reads the whole normalised row for its four
    chunks because that is what the incumbent does (the vector path's defining cost).  ``xn`` and
    ``inj`` are written by ``ob == 0`` only, exactly like the incumbent's ``mask=live & (ob==0)``.

    ``bk == H`` is required: the chunk then covers exactly one norm stream, so ``s_g`` is
    ``rstd[kb]`` (see the module docstring) and the gate product tile can reuse the ``ssq`` tile.
    The T=1 geometry always satisfies it (``pick_blocks(1, 32)`` gives ``bk = 2048``).

    UB: ``xb`` 16 KiB + ``sq`` 32 KiB (reused as the gate product) + ``wvb`` 32 KiB + ``pr``
    64 KiB + ``xc`` 4 KiB + ``gc`` 8 KiB + ``xnb`` 4 KiB + ``gwb`` 16 KiB, ~176 KiB of 192 KiB.
    """
    if not _TL_AVAILABLE:
        raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
    if cfg.bk != H:
        raise ValueError(
            f"the T=1 vector path needs bk == H == {H} (one norm stream per chunk), "
            f"got bk={cfg.bk}; the incumbent only reaches this path via pick_blocks(1, 32)")
    import tilelang.ascend.language as T

    n_out, rb, bk = int(cfg.n_out), int(cfg.rb), int(cfg.bk)
    nchunk = cfg.nchunk
    has_gate, narrow, eps = bool(cfg.has_gate), bool(cfg.narrow), float(cfg.eps)
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(X: T.Tensor((Tn, D), "bfloat16"),
             DOWNW: T.Tensor((RANK, D), "bfloat16"),
             GAMMA: T.Tensor((D,), "float32"),
             GATE: T.Tensor((HC, D), "bfloat16"),
             XN: T.Tensor((Tn, D), "bfloat16"),
             LR: T.Tensor((Tn, RANK), "bfloat16"),
             INJ: T.Tensor((Tn, HC), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, 1) * n_out) as pid:
            tid = pid // n_out
            ob = pid % n_out
            xb = T.alloc_shared((D,), "bfloat16")
            sq = T.alloc_shared((HC, H), "float32")
            ssq = T.alloc_shared((HC,), "float32")
            rsh = T.alloc_shared((HC,), "float32")
            aa = T.alloc_shared((rb,), "float32")
            xc = T.alloc_shared((bk,), "bfloat16")
            gc = T.alloc_shared((bk,), "float32")
            xnb = T.alloc_shared((bk,), "bfloat16")
            wvb = T.alloc_shared((rb, bk), "bfloat16")
            pr = T.alloc_shared((rb, bk), "float32")
            lrb = T.alloc_shared((rb,), "bfloat16")
            if has_gate:
                gwb = T.alloc_shared((HC, bk), "bfloat16")
                ga = T.alloc_shared((HC,), "float32")
                ib = T.alloc_shared((HC,), "bfloat16")

            # ---- pass 1: per-stream sum of squares over the whole row (one reduction) ----
            T.copy(X[tid, 0:D], xb)
            with T.SimtVF():
                for r, c in T.Parallel(HC, H):
                    sq[r, c] = (T.Cast("float32", xb[r * H + c])
                                * T.Cast("float32", xb[r * H + c]))
            with T.SimtVF():
                T.reduce_sum(sq, ssq, dim=1, clear=True)
            with T.SimtVF():
                for r in T.Parallel(HC):
                    rsh[r] = T.rsqrt(ssq[r] / T.float32(H) + T.float32(eps))
            if has_gate:
                with T.SimtVF():
                    for g in T.Parallel(HC):
                        ga[g] = T.float32(0)
            with T.SimtVF():
                for r in T.Parallel(rb):
                    aa[r] = T.float32(0)

            # ---- pass 2: chunked normalise + down dot + gate dot ----
            for kb in T.serial(nchunk):
                k0 = kb * bk
                T.copy(X[tid, k0:k0 + bk], xc)
                T.copy(GAMMA[k0:k0 + bk], gc)
                with T.SimtVF():
                    for c in T.Parallel(bk):
                        # the incumbent's `s_g` is rstd[kb] bit for bit -- see the docstring
                        xnb[c] = T.Cast("bfloat16",
                                        (T.Cast("float32", xc[c]) * (T.float32(1) + gc[c]))
                                        * rsh[k0 // H])
                if ob == 0:                       # the incumbent's `mask=live & (ob==0)`
                    T.copy(xnb, XN[tid, k0:k0 + bk])
                T.copy(DOWNW[ob * rb:ob * rb + rb, k0:k0 + bk], wvb)
                with T.SimtVF():
                    for r, c in T.Parallel(rb, bk):
                        pr[r, c] = T.Cast("float32", wvb[r, c]) * T.Cast("float32", xnb[c])
                with T.SimtVF():
                    T.reduce_sum(pr, aa, dim=1, clear=False)
                if has_gate:
                    T.copy(GATE[0:HC, k0:k0 + bk], gwb)
                    with T.SimtVF():
                        for g, c in T.Parallel(HC, bk):
                            sq[g, c] = T.Cast("float32", gwb[g, c]) * T.Cast("float32", xnb[c])
                    with T.SimtVF():
                        T.reduce_sum(sq, ga, dim=1, clear=False)

            # ---- the incumbent's NARROW epilogue, in the down kernel ----
            with T.SimtVF():
                for r in T.Parallel(rb):
                    if narrow:
                        v = T.Cast("float32", T.Cast("bfloat16", aa[r] / T.float32(HC)))
                        lrb[r] = T.Cast("bfloat16",
                                        v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
                    else:
                        v = aa[r] / T.float32(HC)
                        lrb[r] = T.Cast("bfloat16",
                                        v * (T.float32(1) / (T.float32(1) + T.exp(-v))))
            T.copy(lrb, LR[tid, ob * rb:ob * rb + rb])
            if has_gate:
                with T.SimtVF():
                    for g in T.Parallel(HC):
                        ib[g] = T.Cast("bfloat16", T.float32(2) / (
                            T.float32(1) + T.exp(-T.Cast(
                                "float32", T.Cast("bfloat16", ga[g] / T.float32(HC))))))
                if ob == 0:
                    T.copy(ib, INJ[tid, 0:HC])

    return main


def build_up_vec(cfg: VecCfg):
    """``_hc_up_kernel`` at ``BT = 1``: ``sigmoid(bf16(lr @ W_up^T))`` gated onto ``xn``, /HC.

    One program per ``(token, 64 channels)``, ``s = 0..3`` ascending, ``gate = sigmoid(bf16(g))``,
    the product ``gate * xn`` **not** narrowed (the vendor's F1F2F3F4 = 1110 has F4 = 0), and
    ``xn`` read from the materialised bf16 buffer -- all four of those are the incumbent's.

    UB: ``lrb``/``lrf`` 0.5/1 KiB + ``wvb`` 32 KiB + ``pr`` 64 KiB + ``xnb`` 128 B.
    """
    if not _TL_AVAILABLE:
        raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
    import tilelang.ascend.language as T

    n_cb, cb = int(cfg.n_cb), int(cfg.cb)
    narrow = bool(cfg.narrow)
    Tn = T.symbolic("Tn")

    @T.prim_func
    def main(XN: T.Tensor((Tn, D), "bfloat16"),
             UP: T.Tensor((D, RANK), "bfloat16"),
             LR: T.Tensor((Tn, RANK), "bfloat16"),
             OUT: T.Tensor((Tn, H), "bfloat16")):
        with T.Kernel(T.ceildiv(Tn, 1) * n_cb) as pid:
            tid = pid // n_cb
            c0 = (pid % n_cb) * cb
            lrb = T.alloc_shared((RANK,), "bfloat16")
            lrf = T.alloc_shared((RANK,), "float32")
            wvb = T.alloc_shared((cb, RANK), "bfloat16")
            pr = T.alloc_shared((cb, RANK), "float32")
            gv = T.alloc_shared((cb,), "float32")
            xnb = T.alloc_shared((cb,), "bfloat16")
            oa = T.alloc_shared((cb,), "float32")
            obf = T.alloc_shared((cb,), "bfloat16")

            T.copy(LR[tid, 0:RANK], lrb)
            with T.SimtVF():
                for k in T.Parallel(RANK):
                    lrf[k] = T.Cast("float32", lrb[k])
            with T.SimtVF():
                for r in T.Parallel(cb):
                    oa[r] = T.float32(0)
            for s in tuple(range(HC)):
                T.copy(UP[c0 + s * H:c0 + s * H + cb, 0:RANK], wvb)
                T.copy(XN[tid, c0 + s * H:c0 + s * H + cb], xnb)
                with T.SimtVF():
                    for r, k in T.Parallel(cb, RANK):
                        pr[r, k] = T.Cast("float32", wvb[r, k]) * lrf[k]
                with T.SimtVF():
                    T.reduce_sum(pr, gv, dim=1, clear=True)
                if narrow:
                    with T.SimtVF():
                        for r in T.Parallel(cb):
                            v = T.Cast("float32", T.Cast("bfloat16", gv[r]))
                            oa[r] = oa[r] + ((T.float32(1) / (T.float32(1) + T.exp(-v)))
                                             * T.Cast("float32", xnb[r]))
                else:
                    with T.SimtVF():
                        for r in T.Parallel(cb):
                            v = gv[r]
                            oa[r] = oa[r] + ((T.float32(1) / (T.float32(1) + T.exp(-v)))
                                             * T.Cast("float32", xnb[r]))
            with T.SimtVF():
                for r in T.Parallel(cb):
                    obf[r] = T.Cast("bfloat16", oa[r] / T.float32(HC))
            T.copy(obf, OUT[tid, c0:c0 + cb])

    return main


# --------------------------------------------------------------------------- #
# Compiled kernels
# --------------------------------------------------------------------------- #
_CACHE: Dict[tuple, object] = {}
_STATS: Dict[str, int] = {"compiled": 0, "launches": 0, "calls": 0}


def _compile(key: tuple, builder) -> object:
    kern = _CACHE.get(key)
    if kern is None:
        if not _TL_AVAILABLE:
            raise RuntimeError(f"tilelang is not available: {_TL_ERROR}")
        kern = tilelang.compile(builder(), out_idx=None, compile_flags=COMPILE_FLAGS)
        _CACHE[key] = kern
        _STATS["compiled"] += 1
        _log.info("hc_mix_tl_vec: compiled %s", key)
    return kern


def kernels_for(cfg: VecCfg) -> Dict[str, object]:
    """Compile (once) and return the two phase kernels of this band."""
    return {
        "down": _compile(("down_vec", cfg.n_out, cfg.rb, cfg.bk, cfg.has_gate, cfg.narrow,
                          cfg.eps), lambda: build_down_vec(cfg)),
        "up": _compile(("up_vec", cfg.n_cb, cfg.cb, cfg.narrow), lambda: build_up_vec(cfg)),
    }


def metrics() -> dict:
    return dict(_STATS, cached=len(_CACHE))


def reset_for_tests() -> None:
    _CACHE.clear()
    for k in _STATS:
        _STATS[k] = 0


# --------------------------------------------------------------------------- #
# Plan: kernels + workspace, allocated once
# --------------------------------------------------------------------------- #
@dataclass
class Plan:
    """A T=1 vector-path plan: compiled kernels, workspace, and the views.

    ``xn`` is the materialised normalised activation -- the one buffer the dot path does not
    need, and the reason the incumbent allocates it only on this path.
    """

    cfg: VecCfg
    t: int
    device: torch.device
    kernels: Dict[str, object] = field(default_factory=dict)
    xn: Optional[torch.Tensor] = None
    lr: Optional[torch.Tensor] = None
    inj: Optional[torch.Tensor] = None
    out: Optional[torch.Tensor] = None

    def grids(self) -> Dict[str, int]:
        return self.cfg.grids(self.t)


_DUMMY_GATE: Dict[tuple, torch.Tensor] = {}


def _gate_dummy(dev, dtype) -> torch.Tensor:
    """A never-read ``[HC, D]`` zero buffer: the compiled signature always declares GATE."""
    key = (str(dev), dtype)
    buf = _DUMMY_GATE.get(key)
    if buf is None:
        buf = torch.zeros((HC, D), dtype=dtype, device=dev)
        _DUMMY_GATE[key] = buf
    return buf


def prepare(t: int, device: torch.device, has_gate: bool = True, narrow: bool = True,
            eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16) -> Plan:
    """Compile the two kernels and allocate the workspace.  Call this **before** capture."""
    if dtype != torch.bfloat16:
        raise ValueError(f"hc_mix works in bfloat16, got {dtype}")
    cfg = cfg_for(t, narrow=narrow, has_gate=has_gate, eps=eps)
    t = int(t)
    plan = Plan(cfg=cfg, t=t, device=device, kernels=kernels_for(cfg))
    plan.xn = torch.empty((t, D), dtype=torch.bfloat16, device=device)
    plan.lr = torch.empty((t, RANK), dtype=torch.bfloat16, device=device)
    plan.inj = torch.empty((t, HC), dtype=torch.bfloat16, device=device)
    plan.out = torch.empty((t, H), dtype=torch.bfloat16, device=device)
    _gate_dummy(device, torch.bfloat16)
    return plan


_PLANS: Dict[tuple, Plan] = {}


def plan_for(t: int, device: torch.device, has_gate: bool = True, narrow: bool = True,
             eps: float = 1e-6) -> Plan:
    """Cached :func:`prepare`."""
    key = (int(t), str(device), bool(has_gate), bool(narrow), float(eps))
    plan = _PLANS.get(key)
    if plan is None:
        plan = prepare(t, device, has_gate=has_gate, narrow=narrow, eps=eps)
        _PLANS[key] = plan
    return plan


# --------------------------------------------------------------------------- #
# Launch: no allocation, no sync, no .item()
# --------------------------------------------------------------------------- #
def supported(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
              gamma: torch.Tensor, gate: Optional[torch.Tensor] = None,
              narrow: bool = True) -> bool:
    """Can this carrier honour exactly this call?  Never raises, never touches a device."""
    try:
        if x.dim() != 2 or tuple(x.shape[1:]) != (D,):
            return False
        if x.dtype != torch.bfloat16 or not x.is_contiguous():
            return False
        if int(x.shape[0]) <= 0:
            return False
        if tuple(down.shape) != (RANK, D) or down.dtype != torch.bfloat16:
            return False
        if tuple(up.shape) != (D, RANK) or up.dtype != torch.bfloat16:
            return False
        if tuple(gamma.shape) != (D,) or gamma.dtype != torch.float32:
            return False
        if gate is not None:
            if tuple(gate.shape) != (HC, D) or gate.dtype != torch.bfloat16:
                return False
        return isinstance(narrow, bool)
    except Exception:  # pragma: no cover - defensive: a weird tensor subclass
        return False


def launch(plan: Plan, x: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
           gamma: torch.Tensor, gate: Optional[torch.Tensor] = None,
           out: Optional[torch.Tensor] = None,
           injection: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the two phases.  Zero allocation, zero host sync -- safe inside ``NPUGraph``."""
    cfg, t = plan.cfg, plan.t
    k = plan.kernels
    dev = plan.device
    x = x if x.is_contiguous() else x.contiguous()
    down = down if down.is_contiguous() else down.contiguous()
    up = up if up.is_contiguous() else up.contiguous()
    gamma = gamma if (gamma.dtype == torch.float32 and gamma.is_contiguous()) \
        else gamma.to(torch.float32).contiguous()
    if gate is not None and not gate.is_contiguous():
        gate = gate.contiguous()
    gate_w = gate if gate is not None else _gate_dummy(dev, x.dtype)

    h_out = out if (out is not None and out.shape == (t, H)
                    and out.dtype == torch.bfloat16 and out.is_contiguous()) else plan.out
    inj_buf = injection if (injection is not None and injection.shape == (t, HC)
                            and injection.dtype == torch.bfloat16
                            and injection.is_contiguous()) else plan.inj

    k["down"](x, down, gamma, gate_w, plan.xn, plan.lr, inj_buf)
    k["up"](plan.xn, up, plan.lr, h_out)
    _STATS["calls"] += 1
    _STATS["launches"] += len(cfg.names)
    return h_out, (inj_buf if cfg.has_gate else None)


# --------------------------------------------------------------------------- #
# Phase probes: the same two calls, one at a time, for marginal-cost attribution
# --------------------------------------------------------------------------- #
def launch_down(plan: Plan, x: torch.Tensor, down: torch.Tensor, gamma: torch.Tensor,
                gate: Optional[torch.Tensor] = None):
    """Only the down phase: writes ``plan.xn``/``plan.lr``/``plan.inj``.  Allocation-free.

    Exists so the device script can attribute cost per phase without a second copy of the launch
    logic.  It is the *same* call ``launch`` makes, with the same arguments.
    """
    gate_w = gate if gate is not None else _gate_dummy(plan.device, x.dtype)
    plan.kernels["down"](x, down, gamma, gate_w, plan.xn, plan.lr, plan.inj)
    return plan.xn, (plan.inj if plan.cfg.has_gate else None)


def launch_up(plan: Plan, up: torch.Tensor):
    """Only the up phase: reads ``plan.xn``/``plan.lr``, writes ``plan.out``."""
    plan.kernels["up"](plan.xn, up, plan.lr, plan.out)
    return plan.out


# --------------------------------------------------------------------------- #
# Entry point (the device script calls exactly this)
# --------------------------------------------------------------------------- #
def hc_mix_t1(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, gamma: torch.Tensor,
              eps: float = 1e-6,
              gate: Optional[torch.Tensor] = None,
              out: Optional[torch.Tensor] = None,
              narrow: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(mixed [T,H] bf16, injection [T,HC] bf16 or None)`` on the T=1 **vector** geometry.

    Contract-compatible with ``hc_mix.hc_mix`` for a decoder step (``T = 1``).  It is *not* the
    dot path: the four fp32 reductions are TileLang's ``AscendAllReduce`` tree, not Triton's
    ``hivm.hir.vreduce`` tree, so ``torch.equal`` against the incumbent is a measurement, not a
    promise.  See the module docstring and the design doc.
    """
    t = int(x.shape[0])
    plan = plan_for(t, x.device, has_gate=gate is not None, narrow=narrow, eps=eps)
    return launch(plan, x, down, up, gamma, gate=gate, out=out)


__all__ = ["available", "unavailable_reason", "hc_mix_t1", "prepare", "plan_for", "launch",
           "launch_down", "launch_up", "supported", "cfg_for", "kernels_for",
           "build_down_vec", "build_up_vec", "VecCfg", "Plan", "metrics", "reset_for_tests",
           "COMPILE_FLAGS", "HC", "H", "RANK", "D"]
