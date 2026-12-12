"""Decode-band ``MoeFinalizeRoutingV2`` replacement (P4f): gather by token, no atomics.

What it replaces
----------------
``TokenDispatcherWithAllGather.token_combine``'s single
``DeviceOperator.npu_moe_token_unpermute`` call -- ``vllm_ascend/ops/fused_moe/token_dispatcher.py:461``
-- whose device-side name is ``aclnnMoeTokenUnpermute_MoeFinalizeRoutingV2``::

    final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
        permuted_tokens=hidden_states,                              # bf16 (T*K, H)
        sorted_indices=combine_metadata.expanded_row_idx,           # int32 (T*K,)
        probs=combine_metadata.topk_weights.to(hidden_states.dtype),  # bf16 (T, K)
    )

i.e. ``out[t] = sum_{k=0..K-1} permuted[idx[t*K+k]] * probs[t,k]``, rounded to bf16 once.

At decode (T=1) the vendor operator costs **3.35 us/call** (``C1_prof_T0a`` median) and 40 layers
make it 0.134 ms of a 9.69 ms TPOT; this kernel measures **1.27 us** on the same harness (2.29 us
for the vendor in that harness, 0.56x), i.e. a 1-2 us/call cut.  At T=1 there are 8 rows of 4 KiB
to gather and 8 fp32 products to add -- the vendor's fixed prologue is most of the cost.

Why no atomic add (and why that is not a limitation)
----------------------------------------------------
If the loop ran in **expert order** and scattered into token rows, several programs would accumulate
into the same row and the vendor's ``AI_VECTOR_CORE``/``Block Num=56`` operator would need atomics.
Looping in **token order** instead gives every output row exactly one writer: the whole reduction
for a row happens inside one program, so no atomic and no barrier is needed at all.  That matters
because triton-ascend has no atomics (``providers/capability/hc_mix.py``: "no global barrier and no
atomics"; ``op_dtype_config.py`` has ``atomic_add`` commented out).  The price is one 4 KiB strided
read per slot, which P4 measured to be free (4 KiB random gather 204.6 us vs sequential 203.8 us,
i.e. no penalty on this HBM).

Bitwise: fp32, ascending k, one round at the end
------------------------------------------------
``bf16 x bf16`` is exact in fp32 (8+8 significand bits <= 24), so the only degree of freedom in the
result is the **order of the fp32 additions**.  Measured on card 3: ascending ``k = 0..7`` with one
final round to bf16 reproduces the vendor **bit for bit** over 299,008 values -- T=1 with four index
distributions, and T=2/4/8/16/32/64 with the real global-permutation layout (plus a "one row for all
tokens" stress case); P4 measured the same for the prefill shape (3840 tokens, 7.86 M values).  That
is a vendor implementation detail and a CANN upgrade may change it, so it is not assumed.

How the claim is actually tested, and what random data cannot see (``p4f_selftest.json`` section 2):

* a **descending** kernel is caught by the same comparison, but only on 1 of 36 random cases: an
  order-only defect moves the fp32 sum by ~1 ulp, which flips the bf16 result only when the exact
  value sits within ~5e-5 of a rounding midpoint.  Reported as measured; a random-only probe would
  be nearly blind to the one upgrade it exists to catch.
* a **bf16 accumulator** (a coarser error) is caught on 6/6 cases, which proves the harness detects
  arithmetic differences at all.
* the **order-decisive** case ``[2^30, 1, -2^30, 1, 0...]`` with ``probs = 1`` sums to 1.0 ascending
  and 0.0 descending *in bf16*, and the vendor lands on 1.0: the vendor's addition order is measured
  to be ascending, not inferred.  This case is part of the install probe too, so an order change in
  a future CANN makes the probe fail instead of silently costing correctness.

Kernel
------
One program per ``(token, n-block)``: ``grid = T * NB``, ``W = H // NB`` elements of one row per
program.  ``for k in tl.static_range(K)`` is ascending and fully unrolled, the accumulator is fp32,
the output row is written once.  ``NB`` is chosen by :func:`band_for` so that even T=1 spreads over
the vector cores; splitting on ``n`` is bitwise free because every output *element* keeps its own
ascending order.

Measured on card 3 (one ACL graph holding 20 calls, /20, median of 5 batches, same harness both
arms; ``.work/qwen4/design/raw/p4f_selftest.json`` section 3): T=1 2.29 -> **1.27 us** (0.56x,
-44%), T=8 2.81 -> **1.45 us** (0.52x), T=16 2.92 -> **1.56 us** (0.54x).  The kernel is at the ACL
launch floor by then (an empty 1-program kernel measures 0.97 us), so the remaining difference to
the profile's 3.35 us/call is the vendor's prologue, not something ours can win again: from the
profile median the projection is **(3.35 - 1.27) x 40 layers = -0.083 ms/step**, 0.86% of the
9.69 ms TPOT.  Through the bridge's custom op the wrapper is below the measurement noise
(1.32 us).  ``T=32/64`` still win (0.60x / 0.71x) but were not in the decode path; ``3840`` is
outside every band because P4 measured the prefill form 18% slower than the vendor.

Layering: L4 (``providers/``) -- torch + triton only, never vllm/vllm-ascend.  The bridge
(``bridge/qwen4_moe_finalize.py``) owns the call-site substitution, the custom op and the env switch.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Callable, Dict, Optional, Tuple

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

_log = logging.getLogger("tileinfer.providers.moe_finalize")

#: Qwen4-35B-A3B: 256 experts, top_k = 8, hidden = 2048.
E = 256
K = 8
H = 2048

#: The measured decode band, in **tokens**.  ``auto`` never reaches past this: T=1 is the profile
#: shape and T=8/T=16 were measured on the same harness.  ``ours`` additionally accepts up to
#: ``MAX_T`` (the kernel's own ceiling), which is *not* the prefill chunk width: P4 measured the
#: prefill form of this kernel 18% slower than the vendor at 3840 tokens, so 3840 is deliberately
#: outside every band.
BAND_T = 16
MAX_T = 64
MAX_K = 16
#: ``N`` (hidden) must be a power of two (one ``tl.arange`` tile per program) and the block width
#: ``W = N // NB`` must stay at least this wide, so a program always moves a whole burst.
MAX_N = 32768
MIN_W = 64
#: Program count a shape should cover, and the widest ``n``-split.  Both are **measured**: at T=1
#: ``NB=4`` (4 programs, 512 elements each) is 1.29 us against 1.54 us for ``NB=1`` (grid=1), while
#: ``NB=32`` (64 elements per program) loses 8% to DMA granularity, and at T>=16 a wider split only
#: adds programs that have nothing left to do (T=16/NB=2 1.54 us vs NB=4 1.92 us).
TARGET_PROGRAMS = 32
MAX_NB = 4

_MODES = ("vendor", "auto", "ours")

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    #: Kernel-language observability (protocol P9).  ``tl_calls`` moves when the TileLang
    #: carrier is **selected**; ``tl_fired`` moves at the launch site after
    #: ``carrier.launch`` returned.  The gap is the point: the default flip is only real if
    #: ``tl_fired`` moves on the target load, and a dump must be able to tell it from
    #: ``tl_calls`` (selected but unsupported) without a second instrument.
    "tl_calls": 0,
    "tl_fired": 0,
    #: Every call whose bytes were produced by the vendor instead of ours.  The ``fallback_*``
    #: counters are the *reasons*; this is the total, so
    #: ``delegated_calls == fallback_shape + fallback_band + fallback_disabled
    #: + fallback_probe + fallback_capture + kernel_errors`` on the op path
    #: (``fallback_static`` moves at the trace face, never inside the op).
    "delegated_calls": 0,
    "fallback_shape": 0,
    #: Inside the kernel's limits but outside the *measured* band (``t > BAND_T``), which is what
    #: ``auto`` mode is for.
    "fallback_band": 0,
    "fallback_disabled": 0,
    #: The bridge's trace-face pre-filter declined before the op was reached: a dtype that is not
    #: the measured one, or a non-NPU tensor.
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
#: The vendor entry point the **bridge** captured from the vendor namespace (the platform adaptor's
#: ``npu_moe_token_unpermute``).  Set by :func:`set_vendor`; when it is ``None`` the fallback is
#: :func:`vendor_finalize`, which mirrors ``A5DeviceAdaptor`` (indices used as they are).
_VENDOR_FN: Optional[Callable[..., torch.Tensor]] = None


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


def set_vendor(fn: Optional[Callable[..., torch.Tensor]]) -> None:
    """Point the delegate/probe at the platform adaptor's real entry point.

    The dispatcher calls ``DeviceOperator.npu_moe_token_unpermute``, which is a *platform* method:
    ``A5DeviceAdaptor`` passes ``sorted_indices`` straight through while ``BaseDeviceAdaptor``
    takes ``torch.abs`` of it first (``device/device_op.py:1140`` vs ``:2178``).  Delegating with a
    hard-coded reading would silently differ from the vendor on the other platform, and the probe
    would not catch it (it would compare against the same wrong reference).  The bridge therefore
    hands its captured vendor function to the provider, and both the probe and the delegate use it.
    """
    global _VENDOR_FN
    _VENDOR_FN = fn


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
if _TRITON_AVAILABLE:

    @triton.jit
    def _decode_finalize(X, IDX, PR, OUT, N: tl.constexpr, KK: tl.constexpr, NB: tl.constexpr,
                         W: tl.constexpr):
        """``out[t] = sum_{k=0..KK-1} X[idx[t*KK+k]] * pr[t,k]`` for one ``(token, n-block)``.

        ``tl.static_range(KK)`` makes the reduction **ascending** ``k`` and fully unrolled; that
        order is what the bitwise claim rests on (bf16 x bf16 is exact in fp32, so only the order
        of the adds is observable).  Every output row has exactly one writer -- the whole row is
        accumulated here -- so there is no atomic add and no cross-program reduction.
        """
        pid = tl.program_id(0)
        t = pid // NB
        b = pid % NB
        n = b * W + tl.arange(0, W)
        acc = tl.zeros([W], tl.float32)
        for k in tl.static_range(KK):                  # ascending k: do not reverse
            src = tl.load(IDX + t * KK + k)            # row index of the (t, k) slot
            w = tl.load(PR + t * KK + k).to(tl.float32)
            v = tl.load(X + src.to(tl.int64) * N + n).to(tl.float32)
            acc += v * w                               # exact product, fp32 add, in order
        tl.store(OUT + t.to(tl.int64) * N + n, acc.to(tl.bfloat16))


# --------------------------------------------------------------------------- #
# static plan (never reads a device value)
# --------------------------------------------------------------------------- #
def band_for(tokens: int, hidden: int) -> Dict[str, Any]:
    """The kernel shape for ``tokens`` x ``hidden``.  Pure integer function: CPU-testable.

    ``NB`` is the number of ``n``-blocks per token: as many as needed to reach
    ``TARGET_PROGRAMS`` programs, but never narrower than ``MIN_W``.  Splitting on ``n`` cannot
    change a single output element (each keeps its own ascending ``k`` order), so this is free to
    tune for occupancy.
    """
    t = int(tokens)
    n = int(hidden)
    nb = 1
    while nb * 2 <= MAX_NB and nb * t < TARGET_PROGRAMS and n // (nb * 2) >= MIN_W:
        nb <<= 1
    return {"T": t, "N": n, "NB": nb, "W": n // nb, "P": t * nb}


def in_band(t: int, top_k: int = K) -> bool:
    """Whether a ``t``-token call is inside the *measured* band.

    ``auto`` is the measured token limit (``t <= BAND_T``); ``ours`` is the kernel's own ceiling
    (``t <= MAX_T``), which exists so a shape the kernel can frame is never refused by a policy
    constant -- but prefill chunks stay outside both, because P4 measured this kernel 18% slower
    than the vendor at 3840 tokens.
    """
    if t <= 0 or top_k <= 0:
        return False
    if _MODE == "auto":
        return t <= BAND_T
    if _MODE == "ours":
        return t <= MAX_T
    return False


def plan(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
         probs: torch.Tensor) -> Optional[Dict[str, Any]]:
    """The shape gate.  ``None`` means "delegate to the vendor", never "raise".

    Everything here is a Python-level static property of the tensors (shape / dtype / contiguity /
    device type).  ``T`` is ``int(probs.shape[0])``: a real int in eager and only a SymInt under
    tracing, where this function runs inside the opaque op body rather than on the trace face.
    """
    if permuted_tokens.ndim != 2 or probs.ndim != 2 or sorted_indices.ndim != 1:
        return None
    rows, n = int(permuted_tokens.shape[0]), int(permuted_tokens.shape[1])
    t, k = int(probs.shape[0]), int(probs.shape[1])
    # one expert row per (token, k) slot: that relation is the operator's whole shape contract
    if t <= 0 or t > MAX_T or k <= 0 or k > MAX_K:
        return None
    if rows != t * k or int(sorted_indices.numel()) != rows:
        return None
    if n <= 0 or n > MAX_N or (n & (n - 1)) != 0:
        return None
    if n // MIN_W < 1 or n % MIN_W != 0:
        return None
    if permuted_tokens.dtype is not torch.bfloat16 or probs.dtype is not torch.bfloat16:
        return None
    if sorted_indices.dtype is not torch.int32:
        return None
    if permuted_tokens.device.type != "npu" or probs.device != permuted_tokens.device \
            or sorted_indices.device != permuted_tokens.device:
        return None
    for tensor in (permuted_tokens, sorted_indices, probs):
        if not tensor.is_contiguous() or tensor.storage_offset() != 0:
            return None
    p = band_for(t, n)
    return {"K": k, **p}


# --------------------------------------------------------------------------- #
# launch / vendor
# --------------------------------------------------------------------------- #
#: TileLang carrier switch.  **The flat-grid carrier is the default at the one token count it
#: was measured to win** (policy flip 2026-12-11, restated by the effectiveness review in
#: ``docs/topics/step_ledger.md`` §6 (original ``docs/notes/tl_default_on_20261211.md`` §生效性复审, 已归档):
#:
#: =================  ===============================================================
#: unset (default)    ``moe_finalize_tl_grid`` at ``T == 2`` only (0.9705x Triton, bitwise;
#:                    ``.work/ccg/width_flat.json``).  **T == 2 is c=2 decode**: in the
#:                    51-rung capture ladder ``[1,2,4,8,16,24,...,512]`` that single rung is
#:                    the shape c=2 lands on, so the flip covers ~1 % of decode calls and 0 %
#:                    at c=1/8/16.  ``T = 4/8/16`` are 1.0185/1.0301/1.0879x and stay on the
#:                    Triton kernel below (in-progress: see the residual table in the note).
#: ``=1``             force TileLang for the whole band the carrier can frame (A/B only).
#: ``=0``             rollback: the pre-change Triton path, byte-identical to what shipped.
#: =================  ===============================================================
#:
#: Effect must be proven, not inferred: ``tl_fired`` at c=2 > 0 and at c=1/8/16 == 0 is the
#: expected dump signature until the T=4/8/16 port lands (``delete_when`` in the registry).
_TL_ENV = "TILEINFER_QWEN4_MOE_FINALIZE_TL"
#: Which carrier a TileLang arm uses: ``grid`` (default, the faster one) or ``legacy``
#: (``moe_finalize_tl``, the pre-flip carrier, 2.5-4.2x Triton -- kept as the rewrite reference).
_TL_CARRIER_ENV = "TILEINFER_QWEN4_MOE_FINALIZE_TL_CARRIER"
_TL_TRUE = {"1", "true", "yes", "on"}
_TL_FALSE = {"0", "false", "no", "off"}

#: The measured winning token counts, and only those.  ``.work/ccg/width_flat.json`` (11 rounds x
#: 100 replays, Triton arm pinned): ``over_triton`` = 0.9705 at T=2, 1.0185 at T=4, 1.0301 at T=8,
#: 1.0879 at T=16.  T=1 is 1.044 (``.work/port_tl/grid_parallel.json``).  So the default is the
#: one shape that is faster; the rest are a *known-unfinished* TileLang port, not a fallback.
TL_WIN_TOKENS = (2,)

#: One entry per carrier module: the module, or ``False`` once it was found unavailable.
_TL: Dict[str, Any] = {"grid": None, "legacy": None}
_TL_MODE: Optional[str] = None


def tl_mode() -> str:
    """``"off"`` / ``"force"`` / ``"default"``.  Read once per process, never on the hot path."""
    global _TL_MODE
    if _TL_MODE is None:
        raw = os.environ.get(_TL_ENV, "").strip().lower()
        _TL_MODE = "off" if raw in _TL_FALSE else ("force" if raw in _TL_TRUE else "default")
    return _TL_MODE


def tilelang_wins(p: Optional[Dict[str, Any]]) -> bool:
    """The default policy's predicate: the measured winning token counts, nothing else."""
    if not p:
        return False
    try:
        return int(p["T"]) in TL_WIN_TOKENS
    except (KeyError, TypeError, ValueError):
        return False


def _carrier(name: str) -> Optional[Any]:
    """Import + cache one carrier module.  ``None`` when it is unavailable, never raises."""
    if _TL.get(name) is None:
        try:
            if name == "legacy":
                from . import moe_finalize_tl as mod
            else:
                from . import moe_finalize_tl_grid as mod
            _TL[name] = mod if mod.available() else False
        except Exception as exc:  # pragma: no cover - import-time only
            _log.warning("moe_finalize TL carrier %r unavailable (%s); staying on Triton", name,
                         exc)
            _TL[name] = False
    return _TL[name] or None


def _tilelang_carrier(plan: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    """The carrier that serves this plan, or ``None`` for the Triton kernel.

    Called with no argument it answers "is a TileLang arm forced?" -- ``None`` whenever the
    default policy is not in play, which is what the gate tests pin.
    """
    mode = tl_mode()
    if mode == "off":
        return None
    if mode == "default" and not tilelang_wins(plan):
        return None
    forced = os.environ.get(_TL_CARRIER_ENV, "").strip().lower()
    return _carrier("legacy" if forced == "legacy" else "grid")


def launch(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
           probs: torch.Tensor) -> torch.Tensor:
    """Run the band kernel.  Caller has already checked :func:`plan`.

    The output buffer is allocated here, exactly as the vendor allocates its own: under graph
    capture it comes from the caching allocator's capture pool, and the install probe's
    capture/replay self-test is what proves that this is replayable before the feature is armed.
    """
    p = plan(permuted_tokens, sorted_indices, probs)
    tl_impl = _tilelang_carrier(p)
    if tl_impl is not None:
        # P9: selected here (one line before the carrier's own support gate) so the dump can
        # distinguish "selected but unsupported" from "never selected".
        _COUNTERS["tl_calls"] += 1
        if tl_impl.supported(permuted_tokens, sorted_indices, probs):
            out = tl_impl.launch(permuted_tokens, sorted_indices, probs)
            # P9: the launch site, after the call returned -- never at the decision site.
            _COUNTERS["tl_fired"] += 1
            return out

    if p is None:  # pragma: no cover - callers check first
        raise ValueError("launch() called outside the band")
    out = torch.empty((p["T"], p["N"]), dtype=torch.bfloat16, device=permuted_tokens.device)
    _decode_finalize[(p["P"],)](permuted_tokens, sorted_indices, probs, out,
                                N=p["N"], KK=p["K"], NB=p["NB"], W=p["W"])
    return out


def vendor_finalize(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
                    probs: torch.Tensor) -> torch.Tensor:
    """The operator this module replaces, called with the dispatcher's own arguments.

    Mirrors ``A5DeviceAdaptor.npu_moe_token_unpermute`` (the adaptor A5/950PR resolves to): the
    indices are used exactly as given, with no ``torch.abs``.  ``BaseDeviceAdaptor``'s variant does
    take an ``abs`` first; the bridge's :func:`set_vendor` is what keeps the delegate and the probe
    on whichever variant the platform actually uses.
    """
    import torch_npu

    return torch_npu.npu_moe_token_unpermute(
        permuted_tokens=permuted_tokens,
        sorted_indices=sorted_indices,
        probs=probs,
    )


def _vendor_call(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
                 probs: torch.Tensor) -> torch.Tensor:
    """The real vendor entry point when the bridge has captured one, else the A5-shaped mirror."""
    if _VENDOR_FN is not None:
        return _VENDOR_FN(permuted_tokens=permuted_tokens, sorted_indices=sorted_indices,
                          probs=probs)
    return vendor_finalize(permuted_tokens, sorted_indices, probs)


# --------------------------------------------------------------------------- #
# install-time bitwise probe
# --------------------------------------------------------------------------- #
#: The four index patterns the P4 review requires at T=1, as *offsets* into the ``T*K`` rows (the
#: "expert distribution" of the finalize side is which permuted rows each token reads):
#: ``distinct`` reads eight different rows, ``alldup`` reads one row eight times (a token whose
#: whole top-k landed in one expert), ``twocluster`` two groups of four, ``uniform`` the identity.
#: ``alldup`` is the one that would expose any accidental "multiply once then add" shortcut, and
#: ``uniform`` is the only pattern whose reads are contiguous.
_PROBE_CASES: Tuple[Tuple[str, list], ...] = (
    ("distinct", [5, 0, 3, 7, 1, 6, 2, 4]),
    ("alldup", [3, 3, 3, 3, 3, 3, 3, 3]),
    ("twocluster", [0, 1, 2, 3, 0, 1, 2, 3]),
    ("uniform", [0, 1, 2, 3, 4, 5, 6, 7]),
)

#: ``(token_count, case)`` pairs actually executed.  T=8 exercises a grid wider than the T=1 case
#: and the ``auto`` band's upper half.
_PROBE_SHAPES: Tuple[int, ...] = (1, 8)

#: The **order-decisive** case: terms ``[2^30, 1, -2^30, 1, 0, 0, 0, 0]`` with ``probs = 1``, so the
#: ascending reading sums to ``1.0`` and the descending one to ``0.0`` -- in bf16, after the single
#: final rounding.  This is the probe case that tests *the property the bitwise claim rests on*
#: (the fp32 addition order) rather than its consequences: on random data an order change moves the
#: sum by ~1 ulp and only crosses a bf16 rounding boundary for ~5e-5 of the elements, so a
#: random-only probe would be nearly blind to exactly the upgrade it exists to catch.
_CANCEL_TERMS: Tuple[float, ...] = (2.0 ** 30, 1.0, -(2.0 ** 30), 1.0, 0.0, 0.0, 0.0, 0.0)


def _order_probe_inputs() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The cancellation case of :data:`_CANCEL_TERMS`, one token, row ``k`` = term ``k``."""
    x = torch.zeros((K, H), dtype=torch.bfloat16, device="npu")
    for k, value in enumerate(_CANCEL_TERMS):
        x[k, :] = value
    idx = torch.arange(K, dtype=torch.int32, device="npu")
    pr = torch.ones((1, K), dtype=torch.bfloat16, device="npu")
    return x, idx, pr


def _bitwise(ref: torch.Tensor, got: torch.Tensor) -> Dict[str, Any]:
    """Bitwise compare of two bf16 tensors (as int16 bit patterns), shapes checked first."""
    if ref.shape != got.shape or ref.dtype != got.dtype:
        return {"equal": False,
                "why": f"shape/dtype {tuple(ref.shape)}/{ref.dtype} vs "
                       f"{tuple(got.shape)}/{got.dtype}"}
    a = ref.reshape(-1).view(torch.int16)
    b = got.reshape(-1).view(torch.int16)
    neq = int((a != b).sum())
    return {"equal": neq == 0, "neq": neq, "n": int(a.numel())}


def _probe_inputs(t: int, ids0: list, seed: int,
                  global_perm: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One probe case: random rows, random probs, and one of two index layouts.

    ``global_perm=False`` gives each token its own ``K`` rows through the case's pattern (the
    narrow reading of ``expanded_row_idx``); ``global_perm=True`` gives a permutation of all
    ``T*K`` rows, which is what the vendor's init-routing actually produces -- a token's slots end
    up scattered anywhere in the buffer, not in its own block.  Both layouts are probed.
    """
    torch.manual_seed(seed)
    rows = t * K
    x = torch.randn(rows, H, dtype=torch.bfloat16, device="npu")
    if global_perm:
        idx = torch.randperm(rows, device="npu").to(torch.int32).contiguous()
    else:
        offsets = torch.tensor(ids0, dtype=torch.int32, device="npu")
        base = torch.arange(t, device="npu", dtype=torch.int32)[:, None] * K
        idx = (base + offsets[None, :]).reshape(-1).contiguous()
    pr = torch.rand(t, K, dtype=torch.bfloat16, device="npu")
    return x, idx, pr


def _probe_plan() -> list:
    """The probe's case list as ``(key, tokens, pattern, seed, global_perm)`` tuples.

    Pure data, so the CPU tests can assert what the probe actually covers without a card.  The last
    two entries are the ones that matter beyond the four distributions: a permutation of all
    ``T*K`` rows (the layout the vendor's init-routing really produces) and the order-decisive
    cancellation case.
    """
    plan_cases: list = []
    for t in _PROBE_SHAPES:
        for ci, (name, ids0) in enumerate(_PROBE_CASES):
            plan_cases.append((f"T{t}/{name}", t, ids0, t * 10 + ci, False))
    plan_cases.append((f"T{max(_PROBE_SHAPES)}/global_permutation", max(_PROBE_SHAPES),
                       _PROBE_CASES[0][1], 777, True))
    plan_cases.append(("T1/order_decisive", 1, None, 0, False))
    return plan_cases


def probe(force: bool = False) -> Dict[str, Any]:
    """Install-time bitwise self-test: four T=1 index patterns plus T=8, **then** a graph
    capture/replay of the same op.  Never raises; sets ``_PROBED`` / ``_CAPTURE_SAFE``.

    ``launch`` (not ``_run``) is used on purpose: the probe must exercise the kernel even when the
    policy of the moment would decline the shape.

    Cost: 4 patterns x 2 token counts + one global-permutation case, each one vendor call and one
    of ours, plus one graph capture -- a few hundred microseconds of operator time on top of the
    capture itself, well inside the 20 ms start-up budget (measured: 6.6 ms,
    ``p4f_selftest.json`` section 7).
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
        first = _probe_inputs(1, _PROBE_CASES[0][1], seed=0)
        if float(first[0].abs().max()) == 0.0:  # pragma: no cover - randn is never all zero
            _COUNTERS["probe_inconclusive"] += 1
            _PROBE_INFO = {"verdict": "inconclusive", "reason": "degenerate random input"}
            return _PROBE_INFO
    except Exception as exc:  # noqa: BLE001
        _PROBE_INFO = {"verdict": "deferred",
                       "reason": f"device not ready: {type(exc).__name__}: {exc}"}
        return _PROBE_INFO

    all_ok = True
    for key, t, ids0, seed, gp in _probe_plan():
        try:
            if ids0 is None:
                x, idx, pr = _order_probe_inputs()
            else:
                x, idx, pr = _probe_inputs(t, ids0, seed=seed, global_perm=gp)
            v = _vendor_call(x, idx, pr)
            o = launch(x, idx, pr)
            got = _bitwise(v, o)
            info["cases"][key] = {"ok": got["equal"], "out": got}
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
        x, idx, pr = _probe_inputs(1, _PROBE_CASES[2][1], seed=99)
        ref = launch(x, idx, pr)
        holder: Dict[str, Any] = {}
        _PROBE_ACTIVE = True
        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            holder["out"] = _run(x, idx, pr, probing=True)
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        g = NPUGraph()
        with torch.npu.stream(stream):
            g.capture_begin()
            holder["out"] = _run(x, idx, pr, probing=True)
            g.capture_end()
        torch.npu.synchronize()
        g.replay()
        torch.npu.synchronize()
        r1 = _bitwise(ref, holder["out"])
        g.replay()
        torch.npu.synchronize()
        r2 = _bitwise(ref, holder["out"])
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
        _log.warning("qwen4_moe_finalize: %s", message)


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


def _delegate(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
              probs: torch.Tensor) -> torch.Tensor:
    """Hand the whole call to the vendor.  **The only place** ``delegated_calls`` moves."""
    _COUNTERS["delegated_calls"] += 1
    return _vendor_call(permuted_tokens, sorted_indices, probs)


def _run(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor, probs: torch.Tensor,
         probing: bool = False) -> torch.Tensor:
    """Band dispatch + three-layer fail-closed.  No device value in any branch."""
    if probing:
        return launch(permuted_tokens, sorted_indices, probs)
    p = plan(permuted_tokens, sorted_indices, probs)
    if not _ENABLED:
        _COUNTERS["fallback_disabled"] += 1
        return _delegate(permuted_tokens, sorted_indices, probs)
    if p is None:
        _COUNTERS["fallback_shape"] += 1
        return _delegate(permuted_tokens, sorted_indices, probs)
    if not in_band(p["T"], p["K"]):
        _COUNTERS["fallback_band"] += 1
        return _delegate(permuted_tokens, sorted_indices, probs)
    if _RETIRED_REASON:
        _COUNTERS["fallback_probe"] += 1
        return _delegate(permuted_tokens, sorted_indices, probs)

    capturing = _is_capturing()
    if not _PROBED:
        if capturing:
            # A capture that starts before the first real execution must not freeze an unproven
            # decision: record the vendor, refuse ours, do not retire.
            _COUNTERS["fallback_capture"] += 1
            return _delegate(permuted_tokens, sorted_indices, probs)
        info = probe()
        if info.get("verdict") != "ok":
            _COUNTERS["fallback_probe"] += 1
            return _delegate(permuted_tokens, sorted_indices, probs)
    if capturing and not (_CAPTURE_SAFE or _PROBE_ACTIVE):
        _COUNTERS["fallback_capture"] += 1
        return _delegate(permuted_tokens, sorted_indices, probs)
    _COUNTERS["ours_calls"] += 1
    try:
        return launch(permuted_tokens, sorted_indices, probs)
    except Exception as exc:  # noqa: BLE001 - one call must not take the process down
        _COUNTERS["kernel_errors"] += 1
        retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _delegate(permuted_tokens, sorted_indices, probs)


def serve(permuted_tokens: torch.Tensor, sorted_indices: torch.Tensor,
          probs: torch.Tensor) -> torch.Tensor:
    """Public body: band dispatch + fail-closed fallbacks, all inside the opaque op."""
    return _run(permuted_tokens, sorted_indices, probs)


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
        "band": {"band_t": BAND_T, "max_t": MAX_T, "max_k": MAX_K,
                 "min_w": MIN_W, "target_programs": TARGET_PROGRAMS, "max_nb": MAX_NB},
        # The kernel-language decision, next to the capability decision: `=0` is the rollback.
        # ``tl_calls`` / ``tl_fired`` sit next to ``mode`` so a dump can answer "did the
        # T==2 flip actually fire?" (P9); the same numbers are repeated top level below.
        "tl": {"switch": _TL_ENV, "mode": tl_mode(), "win_tokens": list(TL_WIN_TOKENS),
               "tl_calls": _COUNTERS["tl_calls"], "tl_fired": _COUNTERS["tl_fired"]},
        "probe": _PROBE_INFO,
        **{k: v for k, v in _COUNTERS.items()},
    }


def reset_for_tests() -> None:
    global _MODE, _ENABLED, _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _RETIRED_REASON, _TL
    global _PROBE_INFO, _WARNED, _VENDOR_FN, _TL_MODE
    _MODE = "vendor"
    _ENABLED = False
    _PROBED = False
    _CAPTURE_SAFE = False
    _PROBE_ACTIVE = False
    _RETIRED_REASON = ""
    _PROBE_INFO = {}
    _WARNED = False
    _VENDOR_FN = None
    _TL = {"grid": None, "legacy": None}
    _TL_MODE = None
    for key in list(_COUNTERS):
        _COUNTERS[key] = 0


__all__ = [
    "E", "K", "H", "BAND_T", "MAX_T", "MAX_K", "MIN_W", "TARGET_PROGRAMS", "MAX_NB",
    "TL_WIN_TOKENS", "available", "configure", "mode", "set_vendor", "in_band", "band_for",
    "plan", "tl_mode", "tilelang_wins", "launch", "vendor_finalize", "probe", "serve", "retire",
    "forget_static_fallback",
    "_CANCEL_TERMS",
    "metrics", "reset_for_tests",
]
