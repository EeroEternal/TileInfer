"""Decode-band ``MoeInitRoutingV3`` replacement (P4i): one Triton kernel, no sorting algorithm.

What it replaces
----------------
``TokenDispatcherWithAllGather.token_dispatch``'s single ``DeviceOperator.npu_moe_init_routing``
(``vllm_ascend/ops/fused_moe/token_dispatcher.py:433``), whose device-side name is
``aclnnMoeInitRoutingV3``.  It produces four things:

* ``sorted_hidden_states``  bf16 ``(T*K, H)``  -- the token rows permuted so each expert's slots
  are contiguous,
* ``expanded_row_idx``      int32 ``(T*K,)``   -- **slot -> dest** (see below),
* ``expert_tokens_count``   int64 ``(E,)``     -- per-expert slot count (``expert_tokens_num_type=1``),
* ``dynamic_scale``         fp32 ``(T*K,)``    -- the fused-quantizer placeholder (see below).

At decode (T=1) the vendor operator costs 10.875 us/call in the profile and 40 layers make it
0.435 ms of a 9.69 ms TPOT (``C1_prof_T0a``, 360 calls, tp0/tp1 identical).  At T=1 there are
8 slots: there is nothing to sort, only 8 rows to copy and 8 ranks to compute -- the vendor's
fixed prologue is the whole cost.

The exact semantics, measured not assumed (``.work/qwen4/design/raw/p4i_probe.py``)
-------------------------------------------------------------------------------
``expanded_row_idx`` is indexed by the **original flat (token, k) slot** and gives the row that
slot landed in::

    sh[eri[s]] == x[s // top_k]        # measured True
    sh[d]      == x[eri[d] // top_k]   # measured False

i.e. **slot -> dest**, not dest -> slot.  It is exactly the rank of slot ``s`` in a *stable*
ascending sort of the flattened ``topk_ids`` (measured identical to
``torch.argsort(ids.flatten(), stable=True)``'s inverse for T=2/4/8/16).  Both halves of that
sentence are load bearing and both were got wrong by the P4 prototype:

* the **direction** -- writing ``ERI[dest[s]] = s`` instead produces a valid permutation and the
  *finalize* output still comes out right (all ``top_k`` rows of a token are the same token), so
  only a comparison of ``eri`` itself catches it.  ``p4i_proto.py`` shipped that inversion;
  ``P4_verify.py`` fixed it.
* the **tie-break** -- within one expert the slots must stay in ascending slot order.  Reversing
  it (``P4_verify._init1``'s ``kk[:, None] < kk[None, :]`` against ``ej``/``ei``) is *also*
  invisible downstream and *also* only shows up in ``eri``.  ``p4i_selftest.json`` carries an
  explicit negative control for both.

``dynamic_scale`` at ``quant_mode=-1`` is an **uninitialised buffer** in the vendor operator: it
measured all zeros at T=1 and wild sign-changing values at T=2/4/8/16 (``p4i_probe2/4``), i.e. it
has no defined contents.  It is not part of any bitwise claim, and the one caller discards it
(``dynamic_scale if with_quant else None`` with ``with_quant=False`` whenever ``quant_mode==-1``).
This module returns **zeros** for it: deterministic where the vendor is undefined, and the path is
gated on ``quant_mode == -1`` so nothing can read it.

Kernel
------
One program per **slot** (``pid`` = slot index), so the grid is the slot count and no program
ever needs a second slot's data beyond the slot ids:

1. rank -- load all ``S`` slot ids, ``dest = #{j : e_j < e_pid} + #{j < pid : e_j == e_pid}``
   (that is the stable rank, ``S <= 128`` so the compare is trivial), store ``ERI[pid]``
2. move -- copy one 4 KiB row: ``OUT[dest] = X[pid // K]``
3. counts -- the first ``E/NBC`` programs each histogram one 64-expert chunk of the slot ids
   (in parallel with the row copies, so it is nearly free)
4. program 0 zeroes the ``dynamic_scale`` placeholder

``if pid < ...`` / ``if pid == 0`` are **scalar** branches (measured to work on triton-ascend
3.6.0); the two branches are independent, so no program is ever the serial tail.

Measured on card 3 (one ACL graph holding 20 calls, /20, median of 5 batches, same harness both
arms; ``.work/qwen4/design/raw/p4i_selftest.json`` section 3): T=1 9.539 -> **1.756 us**
(0.184x, -81.6%), T=8 9.638 -> **4.320 us** (0.448x).  Through the bridge's custom op the T=1
number is **1.792 us** - the wrapper is below the measurement noise.  At 40 layers a step that
is -0.311 ms, 3.2% of the 9.69 ms TPOT.  Bitwise on all three real
outputs for T=1/2/4/8/16 and for all-identical / two-cluster / uniform / distinct expert
distributions.  ``T=1`` alternatives were measured and rejected: all-in-one ``grid=1`` 1.65 us
(faster, but needs a ``[S, H]`` tile so it cannot grow past T=2), ``pid==0`` single-pass
histogram 2.04 us.  The install-time probe costs **5-9 ms** wall (budget 20 ms), Triton's
first-call compile and the capture self-test included.

Layering: L4 (``providers/``) -- torch + triton only, never vllm/vllm-ascend.  The bridge
(``bridge/qwen4_moe_init.py``) owns the call-site substitution, the custom op and the env switch.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

try:  # a CPU-only box has no triton, and must still be able to import the contract
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    _TRITON_ERROR = ""
except Exception as exc:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"

_log = logging.getLogger("tileinfer.providers.moe_init")

#: Qwen4-35B-A3B: 256 experts, top_k = 8, hidden = 2048.  ``E`` is the width of
#: ``expert_tokens_count``; ``K`` only documents the decode shape (the kernel takes top_k as a
#: constexpr and the band is expressed in slots, not tokens).
E = 256
K = 8
H = 2048

#: Expert ids are histogrammed ``NBC`` lanes at a time, one chunk per program.  64 keeps the
#: ``[SP, NBC]`` compare tile at 32 KiB for the widest band (SP=128) and needs 4 programs for
#: ``E=256`` -- fewer than the 8 slots the narrowest band already has.
NBC = 64

#: The measured decode band, in **tokens**: ``[]`` at T=1, and T=8 still wins by 2x.  The hard
#: ceiling is the slot count (``T*K <= MAX_SLOTS``), because the rank step loads all slot ids.
BAND_T = 16
MAX_SLOTS = 128
MAX_TOPK = 16
#: ``N`` (hidden) must be a power of two because the row copy is one ``tl.arange(0, N)`` tile.
MAX_N = 32768

_MODES = ("vendor", "auto", "ours")

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    #: Every call whose bytes were produced by the vendor instead of ours.  The ``fallback_*``
    #: counters are the *reasons*; this is the total, so
    #: ``delegated_calls == fallback_shape + fallback_disabled + fallback_static
    #: + fallback_probe + fallback_capture + kernel_errors`` on the op path
    #: (``fallback_static`` moves at the trace face, never inside the op).
    "delegated_calls": 0,
    "fallback_shape": 0,
    #: Inside the kernel's shape limits but outside the *measured* band (``T > BAND_T``), which
    #: is what ``auto`` mode is for: the prefill chunks are the same shape family, they just do
    #: not win (P4 measured the prefill floor at 100.6 us against the vendor's 120.6, i.e. no
    #: room for the three extra launches the sort needs).
    "fallback_band": 0,
    "fallback_disabled": 0,
    #: The bridge's trace-face pre-filter declined before the op was reached: ``quant_mode`` is
    #: not -1, ``scale`` is present, ``act_quant_type`` is set, or the dtypes are not the two
    #: measured ones.  Counted here so "why is the vendor still running" has one answer.
    "fallback_static": 0,
    "fallback_probe": 0,
    "kernel_errors": 0,
    "fallback_capture": 0,
    "probe_calls": 0,
    "probe_failed": 0,
    "probe_inconclusive": 0,
    "retired": 0,
}

_MODE = "vendor"           # frozen by the bridge's install(); the provider never reads env
_ENABLED = False
_PROBED = False
_PROBE_ACTIVE = False
_CAPTURE_SAFE = False
_RETIRED_REASON = ""
_PROBE_INFO: Dict[str, Any] = {}


def available() -> Tuple[bool, str]:
    if not _TRITON_AVAILABLE:
        return False, f"triton not importable: {_TRITON_ERROR}"
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:  # pragma: no cover
        return False, f"torch_npu not importable: {type(exc).__name__}: {exc}"
    return True, "ok"


def configure(mode: str) -> None:
    """Freeze the mode.  ``vendor`` means "never replace" and is the shipped default."""
    global _MODE, _ENABLED
    _MODE = mode if mode in _MODES else "vendor"
    _ENABLED = _MODE != "vendor"


def mode() -> str:
    return _MODE


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
if _TRITON_AVAILABLE:

    @triton.jit
    def _decode_init(X, IDS, OUT, ERI, CNT, DS, N: tl.constexpr, KK: tl.constexpr,
                     NE: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                     NBC: tl.constexpr):
        """Decode ``MoeInitRoutingV3``: one program per slot, rank then 4 KiB row copy.

        The rank is the *stable* one: ties (same expert) are broken by ascending slot index,
        which is what makes ``ERI`` bitwise equal to the vendor's.  Reversing the tie-break is
        invisible in the finalize output and visible here -- that asymmetry is why the install
        probe compares ``ERI`` itself.
        """
        pid = tl.program_id(0)
        idx = tl.arange(0, SP)
        m = idx < S                                   # SP is S rounded up to a power of two
        e = tl.load(IDS + idx, mask=m, other=-1)      # every slot id, int32
        mine = tl.load(IDS + pid)
        # rank of slot pid among slots: smaller expert first, then ascending slot index
        before = (e < mine) | ((e == mine) & (idx < pid))
        dest = tl.sum(tl.where(m & before, 1, 0), 0).to(tl.int32)
        tl.store(ERI + pid, dest)
        n = tl.arange(0, N)
        tl.store(OUT + dest.to(tl.int64) * N + n,
                 tl.load(X + (pid // KK).to(tl.int64) * N + n))
        if pid < NE // NBC:                           # one 64-expert chunk per program
            ne = pid * NBC + tl.arange(0, NBC)
            hist = tl.sum((m[:, None] & (e[:, None] == ne[None, :])).to(tl.int32), 0)
            tl.store(CNT + ne, hist.to(tl.int64))
        if pid == 0:                                  # the vendor leaves this buffer undefined
            tl.store(DS + idx, tl.zeros([SP], tl.float32), mask=m)


# --------------------------------------------------------------------------- #
# static plan (never reads a device value)
# --------------------------------------------------------------------------- #
def _next_pow2(v: int) -> int:
    p = 1
    while p < v:
        p <<= 1
    return p


def band_for(slots: int) -> Dict[str, Any]:
    """The kernel shape for a slot count.  Pure integer function: CPU-testable, no SymInt."""
    return {"S": int(slots), "SP": _next_pow2(int(slots)), "P": int(slots)}


def in_band(t: int, top_k: int = K) -> bool:
    """Whether a ``t``-token call with ``top_k`` is inside the *measured* band.

    ``auto`` is a **token** limit (``t <= BAND_T``, the shapes that were measured); ``ours`` is
    the kernel's **slot** ceiling (``t * top_k <= MAX_SLOTS``, the shapes the rank step can
    address at all).  For Qwen4's top_k=8 the two coincide at t=16, so this round they select the
    same calls; for a narrower top_k ``ours`` reaches further, which is exactly the case that
    must not silently take an unmeasured shape in ``auto``.
    """
    if t <= 0 or top_k <= 0:
        return False
    if _MODE == "auto":
        return t <= BAND_T
    if _MODE == "ours":
        return t * top_k <= MAX_SLOTS
    return False


def plan(x: torch.Tensor, topk_ids: torch.Tensor, active_num: int,
         expert_num: int) -> Optional[Dict[str, Any]]:
    """The shape gate.  ``None`` means "delegate to the vendor", never "raise".

    Everything here is a Python-level static property of the tensors (shape / dtype /
    contiguity / device type) plus the two integer arguments the caller passed.  ``T`` is
    ``int(x.shape[0])``: a real int in eager and only a SymInt under tracing, where this function
    runs inside the opaque op body rather than on the trace face.

    The **band** is deliberately not tested here: ``plan`` answers "can the kernel run this
    shape" (a slot-count limit, ``T*K <= MAX_SLOTS``), :func:`in_band` answers "is it worth
    running" (a *token*-count limit, mode-dependent), and the install probe needs the first
    without the second.  For Qwen4's top_k=8 the two coincide at T=16, which is why ``auto`` and
    ``ours`` select the same calls this round; for a narrower top_k they do not.
    """
    if x.ndim != 2 or topk_ids.ndim != 2:
        return None
    t, n = int(x.shape[0]), int(x.shape[1])
    if int(topk_ids.shape[0]) != t:
        return None
    k = int(topk_ids.shape[1])
    if k <= 0 or k > MAX_TOPK or t > MAX_SLOTS:
        return None
    s = t * k
    if s > MAX_SLOTS:
        return None
    if n <= 0 or n > MAX_N or (n & (n - 1)) != 0:
        return None
    if int(active_num) != s:            # the vendor only writes rows [0, active_num)
        return None
    if int(expert_num) <= 0 or int(expert_num) % NBC != 0:
        return None
    if int(expert_num) // NBC > s:      # every histogram chunk needs its own program
        return None
    if x.dtype is not torch.bfloat16 or topk_ids.dtype is not torch.int32:
        return None
    if x.device.type != "npu" or topk_ids.device != x.device:
        return None
    if not (x.is_contiguous() and topk_ids.is_contiguous()):
        return None
    if x.storage_offset() != 0 or topk_ids.storage_offset() != 0:
        return None
    p = band_for(s)
    return {"T": t, "K": k, "N": n, "NE": int(expert_num), **p}


# --------------------------------------------------------------------------- #
# launch / vendor
# --------------------------------------------------------------------------- #
#: TileLang carrier (2026-12-11 port, ``providers/capability/moe_init_tl.py``).  **Default OFF**:
#: with the variable unset/0 ``launch`` runs the Triton kernel below unchanged; ``=1`` routes it
#: through the TileLang kernel for every shape that carrier can frame.  Read once per process.
_TL_ENV = "TILEINFER_QWEN4_MOE_INIT_TL"
_TL_TRUE = {"1", "true", "yes", "on"}
_TL: Any = None


def _tilelang_carrier() -> Optional[Any]:
    global _TL
    if _TL is None:
        if os.environ.get(_TL_ENV, "").strip().lower() in _TL_TRUE:
            try:
                from . import moe_init_tl as mod

                _TL = mod if mod.available() else False
            except Exception as exc:  # pragma: no cover - import-time only
                _log.warning("moe_init_tl unavailable (%s); staying on Triton", exc)
                _TL = False
        else:
            _TL = False
    return _TL or None


def launch(x: torch.Tensor, topk_ids: torch.Tensor, expert_num: int) -> Tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the band kernel.  Caller has already checked :func:`plan`.

    The four output buffers are allocated here, exactly as the vendor allocates its own: under
    graph capture they come from the caching allocator's capture pool, and the install probe's
    capture/replay self-test is what proves that this is replayable before the feature is armed.
    """
    tl_impl = _tilelang_carrier()
    if tl_impl is not None and tl_impl.supported(x, topk_ids, expert_num):
        return tl_impl.launch(x, topk_ids, expert_num)

    p = plan(x, topk_ids, int(x.shape[0]) * int(topk_ids.shape[1]), expert_num)
    if p is None:  # pragma: no cover - callers check first
        raise ValueError("launch() called outside the band")
    s, n, ne = p["S"], p["N"], p["NE"]
    out = torch.empty((s, n), dtype=torch.bfloat16, device=x.device)
    eri = torch.empty((s,), dtype=torch.int32, device=x.device)
    cnt = torch.empty((ne,), dtype=torch.int64, device=x.device)
    ds = torch.empty((s,), dtype=torch.float32, device=x.device)
    _decode_init[(s,)](x, topk_ids, out, eri, cnt, ds,
                       N=n, KK=p["K"], NE=ne, S=s, SP=p["SP"], NBC=NBC)
    return out, eri, cnt, ds


def vendor_init(x: torch.Tensor, topk_ids: torch.Tensor, *, scale: Optional[torch.Tensor] = None,
                active_num: int, expert_num: int, expert_tokens_num_type: int = 1,
                expert_tokens_num_flag: bool = True,
                active_expert_range: Optional[Any] = None,
                quant_mode: int = -1,
                x_dtype: Optional[torch.dtype] = None):
    """The operator this module replaces, called with ``DeviceOperator.npu_moe_init_routing``'s
    own arguments (``vllm_ascend/device/device_op.py``, ``A5DeviceAdaptor``).

    ``x_dtype`` is the fused-quantizer dtype that adaptor derives from ``act_quant_type``
    (``device_op.py:1291``, ``input_dtype if input_dtype in QUANT_DTYPES else None``).  This
    module only ever calls the **non-quant** path - the bridge refuses every call with
    ``quant_mode != -1``, ``scale is not None`` or ``act_quant_type is not None`` before the op
    is entered - so reproducing that mapping here would be dead code, and a copy of
    ``QUANT_DTYPES`` that can silently drift is worse than none.  A quant call keeps its own
    vendor operator instead.
    """
    import torch_npu

    return torch_npu.npu_moe_init_routing_v2(
        x,
        topk_ids,
        scale=scale,
        active_num=int(active_num),
        expert_num=int(expert_num),
        expert_tokens_num_type=int(expert_tokens_num_type),
        expert_tokens_num_flag=bool(expert_tokens_num_flag),
        active_expert_range=active_expert_range,
        quant_mode=int(quant_mode),
        x_dtype=x_dtype,
    )


# --------------------------------------------------------------------------- #
# install-time bitwise probe
# --------------------------------------------------------------------------- #
#: The three expert distributions the P4 review requires at T=1, plus a wider shape so the band
#: above T=1 is exercised too.  Kept as *ids only* (no tensor) so the list is CPU-constructible
#: and the distributions are readable in the source.
_PROBE_CASES: Tuple[Tuple[str, list], ...] = (
    ("distinct", [5, 0, 3, 7, 1, 6, 2, 4]),      # 8 different experts, non-monotone
    ("alldup", [3, 3, 3, 3, 3, 3, 3, 3]),        # every slot on one expert (count = 8)
    ("twocluster", [5, 0, 5, 0, 7, 7, 0, 5]),    # three experts, interleaved -> direction test
    ("uniform", [0, 1, 2, 3, 4, 5, 6, 7]),       # one expert per slot, ascending
)

#: ``(token_count, case)`` pairs actually executed.  T=2 adds a second token so the cross-token
#: prefix of the stable rank is covered; both are "small shape" per the P4 requirement.
_PROBE_SHAPES: Tuple[int, ...] = (1, 2)


def _bitwise(ref, got) -> Dict[str, Any]:
    """Bitwise compare of two int32/int64/bf16 tensors, resized identically."""
    if ref.shape != got.shape or ref.dtype != got.dtype:
        return {"equal": False,
                "why": f"shape/dtype {tuple(ref.shape)}/{ref.dtype} vs "
                       f"{tuple(got.shape)}/{got.dtype}"}
    a = ref.reshape(-1).view(torch.int16) if ref.dtype is torch.bfloat16 else ref.reshape(-1)
    b = got.reshape(-1).view(torch.int16) if got.dtype is torch.bfloat16 else got.reshape(-1)
    neq = int((a != b).sum())
    return {"equal": neq == 0, "neq": neq, "n": int(a.numel())}


def probe(force: bool = False) -> Dict[str, Any]:
    """Install-time bitwise self-test: synthetic T=1/T=2 inputs, three output tensors, then a
    graph capture/replay of the same op.  Never raises; sets ``_PROBED``/``_CAPTURE_SAFE``.

    ``dynamic_scale`` is deliberately **not** compared: the vendor returns an uninitialised
    buffer there (measured: zeros at T=1, wild values at T=2/4/8/16), so it has no reference to
    be equal to.

    ``launch`` (not ``_run``) is used on purpose: the probe must exercise the kernel even when
    the policy of the moment would decline the shape.

    Cost: 4 distributions x 2 token counts x (one vendor call + one of ours) plus one graph
    capture -- a few hundred microseconds of operator time on top of the capture itself, well
    inside the 20 ms start-up budget (measured value is in ``p4i_selftest.json``).
    """
    global _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _PROBE_INFO
    if _PROBED and not force:
        return _PROBE_INFO
    info: Dict[str, Any] = {"cases": {}, "verdict": "failed"}
    try:
        import torch_npu  # noqa: F401
        from torch_npu.npu.graphs import NPUGraph
    except Exception as exc:  # noqa: BLE001 - no device yet: stay unprobed, retry later
        _PROBE_INFO = {"verdict": "deferred",
                       "reason": f"device not ready: {type(exc).__name__}: {exc}"}
        return _PROBE_INFO

    _COUNTERS["probe_calls"] += 1
    try:
        x0 = torch.randn(max(_PROBE_SHAPES), H, dtype=torch.bfloat16, device="npu")
        if float(x0.abs().max()) == 0.0:  # pragma: no cover - randn is never all zero
            _COUNTERS["probe_inconclusive"] += 1
            _PROBE_INFO = {"verdict": "inconclusive", "reason": "degenerate random input"}
            return _PROBE_INFO
    except Exception as exc:  # noqa: BLE001
        _PROBE_INFO = {"verdict": "deferred",
                       "reason": f"device not ready: {type(exc).__name__}: {exc}"}
        return _PROBE_INFO

    all_ok = True
    for t in _PROBE_SHAPES:
        for name, ids0 in _PROBE_CASES:
            row = [ids0] * t
            ids = torch.tensor(row, dtype=torch.int32, device="npu")
            x = x0[:t].contiguous()
            key = f"T{t}/{name}"
            try:
                v = vendor_init(x, ids, active_num=t * K, expert_num=E,
                                active_expert_range=[0, E])
                o = launch(x, ids, E)
                got = _bitwise(v[0], o[0]), _bitwise(v[1], o[1]), \
                    _bitwise(v[2], o[2])
                ok = all(g["equal"] for g in got)
                info["cases"][key] = {
                    "ok": ok,
                    "rows": got[0], "eri": got[1], "counts": got[2],
                    "eri_values": o[1].tolist() if not got[1]["equal"] else None,
                    "eri_vendor": v[1].tolist() if not got[1]["equal"] else None,
                }
            except Exception as exc:  # noqa: BLE001
                info["cases"][key] = {"ok": False,
                                      "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            all_ok = all_ok and info["cases"][key]["ok"]

    if not all_ok:
        _COUNTERS["probe_failed"] += 1
        info["verdict"] = "failed"
        _PROBE_INFO = info
        _warn_once("install-time bitwise probe FAILED -> vendor")
        return info

    # Capture self-test: the op must be replayable bit-identically or the graph keeps the vendor.
    cap: Dict[str, Any] = {}
    try:
        ids = torch.tensor([_PROBE_CASES[2][1]], dtype=torch.int32, device="npu")
        x = x0[:1].contiguous()
        ref = launch(x, ids, E)
        holder: Dict[str, Any] = {}
        _PROBE_ACTIVE = True
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            holder["out"] = _run(x, ids, K, E, probing=True)
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        g = NPUGraph()
        with torch.npu.stream(stream):
            g.capture_begin()
            holder["out"] = _run(x, ids, K, E, probing=True)
            g.capture_end()
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        r1 = _bitwise(ref[1], holder["out"][1])
        g.replay()
        torch.npu.synchronize()
        r2 = _bitwise(ref[1], holder["out"][1])
        cap = {"capture_ok": True, "replay_equals_eager": bool(r1["equal"] and r2["equal"]),
               "replay_twice_stable": bool(r1["equal"] and r2["equal"])}
        _CAPTURE_SAFE = bool(r1["equal"] and r2["equal"])
    except Exception as exc:  # noqa: BLE001 - a probe failure must never break the model
        cap = {"capture_ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        _CAPTURE_SAFE = False
    finally:
        _PROBE_ACTIVE = False
    info["capture"] = cap
    if not _CAPTURE_SAFE:
        info["verdict"] = "failed"
        _COUNTERS["probe_failed"] += 1
        _warn_once("capture/replay is not bit-identical -> vendor")
        _PROBE_INFO = info
        return info
    info["verdict"] = "ok"
    _PROBED = True
    _PROBE_INFO = info
    return info


def _warn_once(message: str) -> None:
    """One line, once per process: a probe verdict is a start-up fact, not a per-call event."""
    global _WARNED
    if not _WARNED:
        _WARNED = True
        _log.warning("qwen4_moe_init: %s", message)


_WARNED = False


# --------------------------------------------------------------------------- #
# the single entry point every call goes through (this is the op body)
# --------------------------------------------------------------------------- #
def _is_capturing() -> bool:
    """``True`` while an NPUGraph is being recorded.

    Only ever called from the op body - never from the trace face, where this builtin is a
    dynamo skip that aborts capture at startup.  Same helper, same placement as
    ``providers/capability/moe_down.py``.
    """
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - no NPU / older torch_npu: assume not capturing
        return False


def _delegate(x: torch.Tensor, topk_ids: torch.Tensor, active_num: int,
              expert_num: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hand the whole call to the vendor.  **The only place** ``delegated_calls`` moves."""
    _COUNTERS["delegated_calls"] += 1
    return vendor_init(x, topk_ids, scale=None, active_num=int(active_num),
                       expert_num=int(expert_num), expert_tokens_num_type=1,
                       expert_tokens_num_flag=True, active_expert_range=[0, int(expert_num)],
                       quant_mode=-1)


def _run(x: torch.Tensor, topk_ids: torch.Tensor, active_num: int, expert_num: int,
         probing: bool = False):
    """Band dispatch + three-layer fail-closed.  No device value in any branch."""
    if probing:
        return launch(x, topk_ids, int(expert_num))
    p = plan(x, topk_ids, active_num, expert_num)
    if not _ENABLED:
        _COUNTERS["fallback_disabled"] += 1
        return _delegate(x, topk_ids, active_num, expert_num)
    if p is None:
        _COUNTERS["fallback_shape"] += 1
        return _delegate(x, topk_ids, active_num, expert_num)
    if not in_band(p["T"], p["K"]):
        _COUNTERS["fallback_band"] += 1
        return _delegate(x, topk_ids, active_num, expert_num)
    if _RETIRED_REASON:
        _COUNTERS["fallback_probe"] += 1
        return _delegate(x, topk_ids, active_num, expert_num)

    capturing = _is_capturing()
    if not _PROBED:
        if capturing:
            # A capture that starts before the first real execution must not freeze an unproven
            # decision: record the vendor, refuse ours, do not retire.
            _COUNTERS["fallback_capture"] += 1
            return _delegate(x, topk_ids, active_num, expert_num)
        info = probe()
        if info.get("verdict") != "ok":
            _COUNTERS["fallback_probe"] += 1
            return _delegate(x, topk_ids, active_num, expert_num)
    if capturing and not (_CAPTURE_SAFE or _PROBE_ACTIVE):
        _COUNTERS["fallback_capture"] += 1
        return _delegate(x, topk_ids, active_num, expert_num)
    _COUNTERS["ours_calls"] += 1
    try:
        return launch(x, topk_ids, int(expert_num))
    except Exception as exc:  # noqa: BLE001 - one call must not take the process down
        _COUNTERS["kernel_errors"] += 1
        retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _delegate(x, topk_ids, active_num, expert_num)


def serve(x: torch.Tensor, topk_ids: torch.Tensor, active_num: int,
          expert_num: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Public body: band dispatch + fail-closed fallbacks, all inside the opaque op."""
    return _run(x, topk_ids, int(active_num), int(expert_num))


def forget_static_fallback() -> None:
    """The bridge calls this when its trace-face pre-filter declines a call."""
    _COUNTERS["fallback_static"] += 1


def retire(reason: str) -> None:
    global _RETIRED_REASON
    if not _RETIRED_REASON:
        _RETIRED_REASON = reason
        _COUNTERS["retired"] = 1
        _warn_once(f"retired -> vendor ({reason})")


def metrics() -> Dict[str, Any]:
    return {
        "mode": _MODE,
        "enabled": _ENABLED and not _RETIRED_REASON,
        "probed": _PROBED,
        "capture_safe": _CAPTURE_SAFE,
        "retired_reason": _RETIRED_REASON,
        "band": {"band_t": BAND_T, "max_slots": MAX_SLOTS, "max_topk": MAX_TOPK, "nbc": NBC},
        "probe": _PROBE_INFO,
        **{k: v for k, v in _COUNTERS.items()},
    }


def reset_for_tests() -> None:
    global _MODE, _ENABLED, _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _RETIRED_REASON, _TL
    global _PROBE_INFO, _WARNED
    _MODE = "vendor"
    _ENABLED = False
    _PROBED = False
    _CAPTURE_SAFE = False
    _PROBE_ACTIVE = False
    _RETIRED_REASON = ""
    _PROBE_INFO = {}
    _WARNED = False
    _TL = None
    for key in list(_COUNTERS):
        _COUNTERS[key] = 0


__all__ = [
    "E", "K", "H", "NBC", "BAND_T", "MAX_SLOTS", "MAX_TOPK",
    "available", "configure", "mode", "in_band", "band_for", "plan", "launch",
    "vendor_init", "probe", "serve", "retire", "forget_static_fallback", "metrics",
    "reset_for_tests",
]
