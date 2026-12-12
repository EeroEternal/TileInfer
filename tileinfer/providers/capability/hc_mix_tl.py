"""``hc_mix`` as **four flat-grid TileLang kernels**, one launch per phase.

What this replaces
------------------
``tileinfer/providers/capability/hc_mix.py`` computes the Hyper-Connection mix with Triton:
``stats -> down(split-K) -> up``, three launches that exist only because triton-ascend has no
grid barrier and no atomics, so the split-K partials have to go through GM.

The previous TileLang carrier in this file collapsed all of that into **one** kernel with three
grid barriers and a grid of 16 blocks (``grid == nks == nq*HC == ncb``, forced by the barrier
protocol: every phase had to use every block).  It was 1.47-1.98x slower than Triton at
T=1/8/16 and 2.8-8x at T=1024/3840, with latency **flat in T** (36-39 us), because every phase
ran inside the same 16 blocks one after another behind a full pipeline drain
(``docs/topics/platform_facts.md`` §3, original ``docs/design/tl_slow_shapes_rootcause_20261211.md`` §1.8, 已归档, registry §2.7.1).

This version keeps TileLang and throws away the fusion.  Each phase is its own kernel with its
own grid (``hc_mix_tl_phases.py`` builds the IR):

    phase    grid                          work
    ------   ---------------------------   ----------------------------------------------
    stats    ceil(T/bts)                   ssq over each 2048-column stream -> rstd; on the
                                          split-K band also the gate dot -> inj
    down     ceil(T/bm) * nks              contiguous K ranges of 1024 (nks=8) or the whole
                                          8192 (nks=1) -> fp32 PART / narrowed LR (+inj)
    reduce   ceil(T/bm) * (RANK/RC)        PART[0..nks-1] in order -> /HC -> SiLU -> bf16 LR
    up       ceil(T/(bt*L)) * (H/cb)        lr @ W_up^T, sigmoid, 4-stream mean -> OUT

Each grid is ``ceil(T / block) * <static factor>``: proportional to ``T``, and independent of
every other phase (there is no barrier left anywhere -- ``tests/test_hc_mix_tl_phases.py`` pins
that).  ``reduce`` only exists on the split-K band; above ``T = 128`` the down kernel writes
``LR`` itself, exactly like the incumbent, so those shapes run three launches -- the same count
as Triton.

Arithmetic == the incumbent's, on purpose
-----------------------------------------
Bitwise equality is a requirement (``torch.equal`` on both outputs, every shape), so the split-K
width (``nks = 8`` below T=128, 1 above), the 128-column chunk order inside a K range, the
``ks``-ascending partial sum, the five bf16 narrowing points and the ``out/4`` epilogue are all
the incumbent's (``_dot_config`` / ``_hc_down_dot_kernel`` / ``_hc_up_dot_kernel``), not a
re-derivation.  Two things are not structurally identical, and both are documented rather than
papered over: the intra-reduction tree of the 2048-wide vector reductions, and ``T = 1``, where
the incumbent does not run the dot path at all (see ``MIN_T`` below).

Bands (the only place ``T`` reaches the compiler)
-------------------------------------------------
``cfg_for(t)`` is the incumbent's own band split, because bitwise forces it: ``KS = 8`` below
T=128 and ``KS = 1`` above is a different arithmetic order, and ``BT_S = 1`` vs ``8`` is a
different ``tl.sum`` tile.  So one compiled kernel serves each (band, has_gate, narrow), not
each T -- ``cfg_for(1) == cfg_for(16)`` because the decode band is one bucket.

Graph capture
-------------
Nothing in :func:`launch` allocates, syncs or reads a device value.  All buffers live in a
:class:`Plan` created by :func:`prepare` (or the first :func:`plan_for` call), and every kernel
launch takes them by reference.  Two things are *not* deferred to launch time and must not be:
the kernel *compile* (``plan_for``) and the buffer *allocation* (``prepare``).  ``launch`` is
therefore seven host-side calls plus N kernel launches, all capturable by ``NPUGraph``;
``tests/test_hc_mix_tl_phases.py`` pins that ``launch`` performs no ``torch.empty``.

Selection
---------
``hc_mix.py`` dispatches here only when ``TILEINFER_QWEN4_HC_TL=1`` (default **off**, frozen at
import there).  Nothing in this module is reachable when that variable is unset.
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
RC = PH.RC

#: Host g++ is 10.3; its libstdc++ lacks std::bit_cast, which tl_templates needs.
COMPILE_FLAGS = ["--gcc-toolchain=/opt/openEuler/gcc-toolset-14/root/usr"]

#: Token-block buckets, one per arithmetic band -- **the incumbent's**, not a fresh choice:
#: ``_dot_config`` gives ``bm/BK/KS/BT/CB`` as a function of ``t`` and the split-K width changes
#: the fp32 reduction order, so a band may not be merged with another without changing bits.
_BAND_SMALL_T = 32          # bm=16, bt=16, cb=128, KS=8
_BAND_MID_T = 128           # bm=32, bt=32, cb=64,  KS=8
_BAND_RES_T = 1536          # `up` becomes resident (L>1) here: the incumbent's measured band
_BAND_TIER_T = 2688         # bm=96 from here: 28 full-wave blocks (incumbent's H1 rule)
_CORES = 28

#: Smallest T for which this carrier claims **bitwise** equality with ``hc_mix``.
#:
#: The incumbent does not run the dot path at ``T = 1``: ``hc_mix.hc_mix`` branches
#: ``if t >= 2`` into ``_launch_dot`` and keeps a per-token *vector* path (``_hc_down_kernel`` /
#: ``_hc_up_kernel``) for a single token, where the 8192-deep contraction is accumulated as
#: ``acc += tl.sum(wv * xnb, axis=1)`` per 128-column chunk -- a vector tree -- instead of a cube
#: MMA over the same chunks.  Different tree, therefore no bitwise claim: at ``T = 1`` this
#: carrier reproduces the *dot* path (what production runs for ``T >= 2``), not the vector path.
#:
#: So the dispatcher must keep ``T = 1`` on Triton (``if t < MIN_T: return hc_mix(...)``); it
#: costs ~19.7 us of a 1.56 ms TPOT budget and removes the only case whose arithmetic cannot be
#: matched by construction.  Set ``MIN_T = 1`` only to *measure* the ULP distance, not to ship.
MIN_T = 2


def available() -> bool:
    return _TL_AVAILABLE


def unavailable_reason() -> str:
    return _TL_ERROR


# --------------------------------------------------------------------------- #
# Bands
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Cfg:
    """One band: every static parameter of the four phase kernels.

    Nothing here is a function of an individual ``T`` -- only of the band -- so the compiled
    kernels are shared by every token count inside the band.
    """

    bts: int            # tokens per `stats` program (1 on the split-K band; incumbent's BT_S)
    bm: int             # tokens per `down`/`reduce` program
    nks: int            # split-K width == 8 below T=128, 1 above (incumbent's KS)
    bt: int             # tokens per `up` program
    cb: int             # up channel block (per stream)
    l_blocks: int       # token blocks walked by one `up` program (1 = plain, >1 = resident)
    narrow: bool = True
    has_gate: bool = True
    eps: float = 1e-6

    # ---- derived ----
    @property
    def n_cb(self) -> int:
        return H // self.cb

    @property
    def nrc(self) -> int:
        return RANK // RC

    @property
    def bk(self) -> int:
        return 128

    @property
    def has_reduce(self) -> bool:
        """The reduce phase exists only where the down kernel writes fp32 partials."""
        return self.nks > 1

    @property
    def names(self) -> Tuple[str, ...]:
        return ("stats", "down", "reduce", "up") if self.has_reduce else ("stats", "down", "up")

    def grids(self, t: int) -> Dict[str, int]:
        """The launch geometry at ``t`` tokens -- every grid proportional to ``T``."""
        t = int(t)
        out = {
            "stats": -(-t // self.bts),
            "down": -(-t // self.bm) * self.nks,
            "up": -(-t // (self.bt * self.l_blocks)) * self.n_cb,
        }
        if self.has_reduce:
            out["reduce"] = -(-t // self.bm) * self.nrc
        return out


def cfg_for(t: int, narrow: bool = True, has_gate: bool = True,
            eps: float = 1e-6) -> Cfg:
    """The band for ``t`` tokens.  Split points are the incumbent's arithmetic boundaries."""
    t = int(t)
    if t <= 0:
        raise ValueError("T must be positive")
    if t < _BAND_SMALL_T:
        bts, bm, nks, bt, cb = 1, 16, 8, 16, 128
    elif t < _BAND_MID_T:
        bts, bm, nks, bt, cb = 1, 32, 8, 32, 64
    else:
        bts, bm, nks, bt, cb = 8, 32, 1, 128, 64
        if t >= _BAND_TIER_T:
            bm = 96
    if t >= _BAND_RES_T:
        # resident `up`: three groups of token blocks, the incumbent's measured optimum
        n_mb = -(-t // bt)
        l_blocks = max(1, -(-n_mb // 3))
    else:
        l_blocks = 1
    return Cfg(bts=bts, bm=bm, nks=nks, bt=bt, cb=cb, l_blocks=l_blocks,
               narrow=bool(narrow), has_gate=bool(has_gate), eps=float(eps))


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
        _log.info("hc_mix_tl: compiled %s", key)
    return kern


def kernels_for(cfg: Cfg) -> Dict[str, object]:
    """Compile (once) and return the phase kernels of this band."""
    out = {
        "stats": _compile(("stats", cfg.bts, cfg.has_gate, cfg.eps),
                          lambda: PH.build_stats(cfg.bts, cfg.has_gate, cfg.eps)),
        "down": _compile(("down", cfg.bm, cfg.bk, cfg.nks, cfg.has_gate, cfg.narrow),
                         lambda: PH.build_down(cfg.bm, cfg.bk, cfg.nks, cfg.has_gate,
                                               cfg.narrow)),
        "up": _compile(("up", cfg.bt, cfg.cb, cfg.l_blocks, cfg.narrow),
                       lambda: PH.build_up(cfg.bt, cfg.cb, cfg.l_blocks, cfg.narrow)),
    }
    if cfg.has_reduce:
        out["reduce"] = _compile(("reduce", cfg.bm, cfg.nks, cfg.narrow),
                                 lambda: PH.build_reduce(cfg.bm, cfg.nks, cfg.narrow))
    return out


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
    """A band bound to one token count: compiled kernels, workspace, and the views.

    Everything a launch needs is here, so :func:`launch` allocates nothing.  ``rows`` is
    ``t`` -- the kernels take the row extent from the tensor itself (``Tn`` is symbolic), so
    there is no padding, no tail copy, and no per-shape host branch inside the phases.
    """

    cfg: Cfg
    t: int
    device: torch.device
    kernels: Dict[str, object] = field(default_factory=dict)
    rstd: Optional[torch.Tensor] = None
    part: Optional[torch.Tensor] = None
    lr: Optional[torch.Tensor] = None
    inj: Optional[torch.Tensor] = None
    out: Optional[torch.Tensor] = None

    def grids(self) -> Dict[str, int]:
        return self.cfg.grids(self.t)


_DUMMY_GATE: Dict[tuple, torch.Tensor] = {}


def _gate_dummy(dev, dtype) -> torch.Tensor:
    """A never-read ``[HC, D]`` zero buffer: the compiled signature always declares GATE.

    Allocated once per (device, dtype) -- in :func:`prepare` on the capture path, so that a
    launch never allocates one.
    """
    key = (str(dev), dtype)
    buf = _DUMMY_GATE.get(key)
    if buf is None:
        buf = torch.zeros((HC, D), dtype=dtype, device=dev)
        _DUMMY_GATE[key] = buf
    return buf


def prepare(t: int, device: torch.device, has_gate: bool = True, narrow: bool = True,
            eps: float = 1e-6, dtype: torch.dtype = torch.bfloat16) -> Plan:
    """Compile the band's kernels and allocate its workspace.  Call this **before** capture."""
    if dtype != torch.bfloat16:
        raise ValueError(f"hc_mix works in bfloat16, got {dtype}")
    cfg = cfg_for(t, narrow=narrow, has_gate=has_gate, eps=eps)
    t = int(t)
    plan = Plan(cfg=cfg, t=t, device=device, kernels=kernels_for(cfg))
    plan.rstd = torch.empty((HC, t), dtype=torch.float32, device=device)
    plan.lr = torch.empty((t, RANK), dtype=torch.bfloat16, device=device)
    plan.inj = torch.empty((t, HC), dtype=torch.bfloat16, device=device)
    # PART is declared by the compiled signature for every band (``nks == 1`` never reads it);
    # allocating it keeps one signature instead of two, at 3.9 MB at T=3840 for the wide band.
    plan.part = torch.empty((cfg.nks, t, RANK), dtype=torch.float32, device=device)
    plan.out = torch.empty((t, H), dtype=torch.bfloat16, device=device)
    _gate_dummy(device, torch.bfloat16)          # compile-free, allocation-free launches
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
           injection: Optional[torch.Tensor] = None,
           rstd_out: Optional[torch.Tensor] = None
           ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Run the four phases.  Zero allocation, zero host sync -- safe inside ``NPUGraph``."""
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

    k["stats"](x, gamma, gate_w, plan.rstd, inj_buf)
    k["down"](x, down, gamma, gate_w, plan.rstd, plan.part, plan.lr, plan.inj)
    if cfg.has_reduce:
        k["reduce"](plan.part, plan.lr)
    k["up"](x, up, gamma, plan.rstd, plan.lr, h_out)
    _STATS["calls"] += 1
    _STATS["launches"] += len(cfg.names)

    mixed = h_out
    inj = inj_buf if cfg.has_gate else None
    if rstd_out is not None:
        rstd_out.copy_(plan.rstd.t())          # [T, HC] view of the [HC, T] buffer
    return mixed, inj



# --------------------------------------------------------------------------- #
# Compatibility entry point (``hc_mix._hc_mix_tl_dispatch`` calls exactly this)
# --------------------------------------------------------------------------- #
def hc_mix_tl(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    gamma: torch.Tensor,
    eps: float = 1e-6,
    gate: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    narrow: bool = True,
    rstd_out: Optional[torch.Tensor] = None,
    injection: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """``(mixed [T,H] bf16, injection [T,HC] bf16 or None)``.

    Same inputs, outputs and buffer-reuse contract as the Triton path, so
    ``hc_mix._hc_mix_tl_dispatch`` needs no change.  The first call for a band compiles and
    allocates; after that this is :func:`launch` (capture-safe).
    """
    t = int(x.shape[0])
    plan = plan_for(t, x.device, has_gate=gate is not None, narrow=narrow, eps=eps)
    return launch(plan, x, down, up, gamma, gate=gate, out=out, injection=injection,
                  rstd_out=rstd_out)


__all__ = ["available", "unavailable_reason", "hc_mix_tl", "prepare", "plan_for", "launch",
           "supported", "cfg_for", "kernels_for", "Cfg", "Plan", "metrics", "reset_for_tests",
           "COMPILE_FLAGS", "MIN_T", "HC", "H", "RANK", "D", "RC"]
