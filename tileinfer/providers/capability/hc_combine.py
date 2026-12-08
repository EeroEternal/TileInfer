"""``HC.combine`` (final injection write-back) in Triton, for Qwen4 on Ascend.

What it replaces
----------------
``vllm_ascend/ops/triton/qwen4_exp/hc.py:439`` ``_hc_combine_final_kernel``, reached through
``hc.py:541 combine_final`` and, in the model, through
``hc_fused.AscendTextGatedResidual.combine`` (``hc_fused.py:96``) plus the MTP layer's call of the
same **method** (``mtp.py:228``).  It is a pure elementwise blend::

    out[row, s*GROUP_DIM + i] = residual[row, s*GROUP_DIM + i]
                                + injection[row, s] * block_output[row, i]

with ``injection=None`` meaning ``residual + block_output`` broadcast over the HC streams.  Every
intermediate is fp32 and the only rounding is the fp32 -> bf16 of the store, which is why this
operator can be replaced **bit for bit** rather than to a ULP gate.  ``residual`` is never
modified: the vendor allocates ``residual.new_empty(...)`` (``hc.py:489``), and so do we.

Why the vendor kernel leaves 25-30% on the table
------------------------------------------------
Its grid is ``(rows, hc_count, cdiv(GROUP_DIM, 1024))`` -- one program per 2 KiB tile,
so 30,720 programs at T=3840.  The profile of one 124.26 us call (``C3prof_B1``) attributes
94.1% of the duration to ``aiv_mte2_time`` and **55.6% to ``aiv_scalar_time``**: the DMA never
fills and every program pays its address/mask prologue.  Making programs fewer and fatter fixes
both.  This module therefore gives each program **one whole row and all HC streams**: a 2-D
``[HC_COUNT, GROUP_DIM]`` tile (16 KiB bf16 / 32 KiB fp32 at Qwen4's 4x2048), and
``ROWS_PER_PROG`` rows walked statically.  Measured same-process, 5 batches x 20 iterations,
median (``.work/qwen4/design/raw/p7_combine_sweep*.json``)::

    T=3840   vendor 114.1-117.9 us   ours 78.5-82.4 us   ratio 0.68-0.72 (cold-L2 0.80)
    T=512    vendor   9.849 us       ours   4.752 us     ratio 0.482
    T=64     vendor   2.739 us       ours   2.198 us     ratio 0.802
    T=1      vendor   1.988 us       ours   1.977 us     ratio 0.995   (decode does not pay)

141.56 MB per call at T=3840 (62.9 read + 15.7 read + 62.9 write) is the traffic floor and this
kernel is at it: a pure ``copy2`` reference moving the same bytes takes 84.87 us against our
79.66-81.88 us, i.e. we are faster than the same-traffic copy.  There is nothing left in the
pure-replacement direction; the remaining win would need the *fused stats* variant (design §6),
which is **not** part of this module.

Bitwise, not approximate
------------------------
The vendor computes ``f32(residual) + f32(block) * f32(injection)`` and rounds once at the store.
We keep exactly that: fp32 cast on load, multiply before add, no early narrowing, no FMA
reassociation (proved by measurement, not by reading the generated code: five kernel shapes x
seven cases, ``torch.equal`` on 31,457,280 elements, 0 differences -- design §3).  ``torch.equal``
is also the acceptance gate: the install-time probe (below) never uses an ULP threshold, because
an ULP threshold would pass a real regression.

Tiling rule (frozen, integer-only)
----------------------------------
``ROWS_PER_PROG = 4`` when ``rows >= 1024`` else ``2``; ``num_warps = 4``; ``grid =
cdiv(rows, ROWS_PER_PROG)``.  Both arms are bitwise-verified.  This is a **python constant** chosen
from ``rows`` -- never a device value, never ``injection is None``, never a data read -- because
the shape is part of a captured graph and the branch must be resolvable at trace time.

Layout
------
* the **strides come from the tensors** (``stride(0)``), never ``.contiguous()``: the vendor only
  requires unit inner strides, and a ``.contiguous()`` would add a 63 MB copy that the design
  explicitly forbids (a strided probe case covers ``stride(0) = 2*D``);
* ``GROUP_DIM = dim // hc_count`` is a constexpr and ``hc_count`` is taken from the module, never
  hard-coded to 4;
* the output dtype is ``residual.dtype`` by construction (``new_empty``).

Layering: L4 (``providers/``) -- torch + triton only, never vllm/vllm-ascend.  The vendor entry
point is **injected** (:func:`set_vendor`) by ``bridge/qwen4_hc_combine.py``, which is the only
place allowed to import the engine; that module also owns the env switches and the two patch
points.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import torch

try:  # a CPU-only box has no triton, and must still be able to import the contract
    import triton
    import triton.language as tl

    _TRITON_AVAILABLE = True
    _TRITON_ERROR = ""
except Exception as exc:  # pragma: no cover - exercised only without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _TRITON_AVAILABLE = False
    _TRITON_ERROR = f"{type(exc).__name__}: {exc}"

_log = logging.getLogger("tileinfer.providers.hc_combine")

#: Qwen4-35B-A3B hyper-connection geometry: ``HC`` streams of ``H`` channels, flat width ``D``.
HC = 4
H = 2048
D = HC * H

#: Tiling, measured (§4.1 of the design): the values are the gated point, not a guess.
ROWS_PER_PROG_BIG = 4
ROWS_PER_PROG_SMALL = 2
#: ``rows`` at which the fatter program starts paying.  T=3840 -> 4, T=512/64/1 -> 2.
RPP_BIG_AT = 1024
NUM_WARPS = 4
#: The 2-D tile is ``[HC, GROUP_DIM]`` fp32 = ``HC * GROUP_DIM * 4`` bytes in UB.  Qwen4 is 32 KiB;
#: the ceiling keeps a future wider model from silently blowing the 192 KiB UB (the ``flat3d``
#: variant that exceeded it fell off a cliff at 1.01x, design §4.1).
MAX_TILE_ELEMS = 16384

#: The measured band, in tokens.  **Everything** is in band: the kernel does not lose at T=1
#: (1.977 vs 1.988 us, graph-timed) and wins from T=64 up, so the band's only job is to be a
#: single, overridable knob.  ``T_MAX`` has no measured reason to exist yet: every shape above
#: 3840 is the same code path and row-count-driven, and it would only ever be set to make a
#: prefill-only A/B arm.
T_MIN = 1
T_MAX: Optional[int] = None
DEFAULT_T_MIN = T_MIN

_MODES = ("vendor", "auto", "ours")

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    #: every call served by the vendor: ``delegated_calls == fallback_shape + fallback_band
    #: + fallback_disabled + fallback_probe + fallback_capture + kernel_errors``.
    "delegated_calls": 0,
    "fallback_shape": 0,
    "fallback_band": 0,
    "fallback_disabled": 0,
    "fallback_probe": 0,
    "fallback_capture": 0,
    "kernel_errors": 0,
    #: P7 stage 2: combines that wrote the bridge's ``rstd`` channel (+ the stamp)
    "stats_written": 0,
    #: stage 2: a write was reserved and then the launch raised, so it was never committed
    "stats_aborted": 0,
    #: stage 2: the channel refused (T > buffer after a capture, allocation refused, no eps)
    "stats_refused": 0,
    "probe_calls": 0,
    "probe_failed": 0,
    "probe_inconclusive": 0,
    "retired": 0,
}

_MODE = "vendor"            # frozen by the bridge's install(); the provider never reads env
_ENABLED = False
_PROBED = False
_CAPTURE_SAFE = False
_PROBE_ACTIVE = False
_RETIRED_REASON = ""
_PROBE_INFO: Dict[str, Any] = {}
_T_MIN = DEFAULT_T_MIN
_T_MAX: Optional[int] = T_MAX
_VENDOR: Optional[Any] = None
#: The bridge-owned ``combine -> mix`` rstd channel (P7 stage 2).  Duck-typed on purpose: the
#: provider knows only ``begin/commit/abort``, the bridge owns the buffer and the stamp.  Never
#: touched on a trace surface -- every call below happens inside the custom-op body.
_STATS_CHANNEL: Optional[Any] = None
_WARNED = False

_TRUE = {"1", "true", "yes", "on"}


def available() -> Tuple[bool, str]:
    """Whether the kernel can run here at all (triton + torch_npu importable)."""
    if not _TRITON_AVAILABLE:
        return False, f"triton not importable: {_TRITON_ERROR}"
    try:
        import torch_npu  # noqa: F401
    except Exception as exc:  # pragma: no cover - a CPU box
        return False, f"torch_npu not importable: {type(exc).__name__}: {exc}"
    return True, "ok"


def configure(mode: str, t_min: Optional[int] = None, t_max: Optional[int] = None) -> None:
    """Freeze the mode and the band.  ``vendor`` (the default) never replaces anything."""
    global _MODE, _ENABLED, _T_MIN, _T_MAX
    _MODE = mode if mode in _MODES else "vendor"
    _ENABLED = _MODE != "vendor"
    _T_MIN = int(DEFAULT_T_MIN if t_min is None else t_min)
    _T_MAX = None if t_max is None else int(t_max)


def mode() -> str:
    return _MODE


def band() -> Dict[str, Any]:
    return {"t_min": _T_MIN, "t_max": _T_MAX}


def in_band(t: int) -> bool:
    """Whether a ``t``-token call is inside the measured band.  Pure integer function."""
    t = int(t)
    if t <= 0:
        return False
    if _MODE == "ours":
        return True
    if _MODE != "auto":
        return False
    if t < _T_MIN:
        return False
    if _T_MAX is not None and t > _T_MAX:
        return False
    return True


def set_vendor(fn: Optional[Any]) -> None:
    """Inject the vendor entry point (``hc.combine_final``).  Called by the bridge only."""
    global _VENDOR
    _VENDOR = fn


def set_stats_channel(channel: Optional[Any]) -> None:
    """Inject the P7 stage-2 channel (or ``None`` to disable it).  Called by the bridge only."""
    global _STATS_CHANNEL
    _STATS_CHANNEL = channel


def stats_channel() -> Optional[Any]:
    return _STATS_CHANNEL


def vendor_available() -> bool:
    return _VENDOR is not None


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
if _TRITON_AVAILABLE:

    @triton.jit
    def _combine_final_kernel(
        residual_ptr,
        block_output_ptr,
        injection_ptr,
        output_ptr,
        rstd_ptr,
        stamp_ptr,
        n_rows,
        seq,              # runtime scalar: the stamp's monotonic writer id (NOT a constexpr)
        s_res,
        s_blk,
        s_inj,
        s_out,
        GROUP_DIM: tl.constexpr,
        HC_COUNT: tl.constexpr,
        HAS_INJECTION: tl.constexpr,
        ROWS_PER_PROG: tl.constexpr,
        WRITE_STATS: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """One program owns ``ROWS_PER_PROG`` whole rows (all ``HC_COUNT`` streams at once).

        Same arithmetic as the vendor kernel, statement for statement -- ``f32 load ->
        multiply -> add -> one store`` -- because the bitwise claim is about *this* order:
        pre-narrowing ``b`` or letting the compiler contract ``r + b`` into an FMA changes the
        number of roundings.  The only structural change is the program shape.

        ``WRITE_STATS`` (P7 stage 2) adds one more statement per row: the per-(row, stream)
        ``rstd`` that ``HC.mix`` would otherwise spend 53 us re-reading these 62.9 MB for.  It is
        computed from the **stored bf16 value**, which is exactly what the two-pass path loads,
        and reduced with ``tl.sum(..., axis=1)`` over the same 2048-wide axis -- measured
        bit-identical to ``_hc_stats_kernel``'s ``[BT_S, 2048]`` tile (``p7s2_reduce_tree.json``,
        0/15360 differences).  With ``WRITE_STATS=False`` both new arguments are dead and the
        emitted code is stage 1 byte for byte.
        """
        pid = tl.program_id(0)
        s = tl.arange(0, HC_COUNT)[:, None]
        i = tl.arange(0, GROUP_DIM)[None, :]
        if WRITE_STATS:
            # The stamp is the *device-side* truth of "which combine wrote this channel".
            # Two measured traps live in this one statement (``p7s2_attr.json``, T=3840):
            #   * ``seq`` must be a **runtime argument, never a constexpr** -- a constexpr keys
            #     the kernel cache on the sequence number and recompiles on every layer;
            #   * only **program 0** may store it.  Letting all 960-1920 programs write the same
            #     4-byte address costs +19 us (rpp=4) to +104 us (rpp=2) of pure contention,
            #     against +1.5 us for the scalar branch.  Same value either way (verified).
            if pid == 0:
                tl.store(stamp_ptr + tl.arange(0, 1), seq)
        for k in tl.static_range(ROWS_PER_PROG):
            row = pid * ROWS_PER_PROG + k
            if row < n_rows:
                r = tl.load(residual_ptr + row * s_res + s * GROUP_DIM + i).to(tl.float32)
                b = tl.load(block_output_ptr + row * s_blk + i).to(tl.float32)
                if HAS_INJECTION:
                    inj = tl.load(
                        injection_ptr + row * s_inj + tl.arange(0, HC_COUNT)
                    ).to(tl.float32)
                    b = b * inj[:, None]
                o = (r + b).to(tl.bfloat16)
                tl.store(output_ptr + row * s_out + s * GROUP_DIM + i, o)
                if WRITE_STATS:
                    of = o.to(tl.float32)
                    ssq = tl.sum(of * of, axis=1)
                    tl.store(rstd_ptr + row * HC_COUNT + tl.arange(0, HC_COUNT),
                             tl.rsqrt(ssq / GROUP_DIM + EPS))


# --------------------------------------------------------------------------- #
# static plan (never reads a device value)
# --------------------------------------------------------------------------- #
def rows_per_prog(rows: int) -> int:
    """The frozen tiling rule: ``4`` from 1024 rows, ``2`` below.  Integer in, integer out."""
    return ROWS_PER_PROG_BIG if int(rows) >= RPP_BIG_AT else ROWS_PER_PROG_SMALL


def _is_pow2(v: int) -> bool:
    return v > 0 and (v & (v - 1)) == 0


def _on_npu(t: torch.Tensor) -> bool:
    """``t.device.type == "npu"`` as one seam.

    The check has to exist (a CPU tensor must never enter the Triton launcher), and it is a static
    property of the tensor, so it costs the trace face nothing.  It is a named function only so
    the CPU test suite can exercise the *accepted* branch of :func:`plan` without a card.
    """
    return t.device.type == "npu"


def plan(residual: torch.Tensor, block_output: torch.Tensor,
         injection: Optional[torch.Tensor], hc_count: int) -> Optional[Dict[str, Any]]:
    """The shape gate.  ``None`` means "delegate to the vendor", never "raise".

    Mirrors the vendor's own ``_validate_combine_final_inputs`` (``hc.py:412``) exactly --
    ``ndim == 2``, ``dim % hc_count == 0``, unit inner stride, matching shapes -- and adds what
    *our* kernel needs on top of it: a power-of-two constexpr tile (``tl.arange``) and a tile that
    fits UB.  Anything that fails here is delegated, so a shape this kernel cannot serve costs a
    vendor call, never a wrong answer and never an exception.
    """
    if not isinstance(residual, torch.Tensor) or not isinstance(block_output, torch.Tensor):
        return None
    if residual.ndim != 2:
        return None
    rows, dim = int(residual.shape[0]), int(residual.shape[1])
    hc = int(hc_count)
    if hc <= 0 or dim <= 0 or dim % hc:
        return None
    group_dim = dim // hc
    if tuple(block_output.shape) != (rows, group_dim):
        return None
    if residual.stride(1) != 1 or block_output.stride(1) != 1:
        return None
    if injection is not None:
        if not isinstance(injection, torch.Tensor):
            return None
        if tuple(injection.shape) != (rows, hc):
            return None
        if injection.stride(1) != 1:
            return None
        if injection.dtype not in (torch.bfloat16, torch.float32):
            return None
        if injection.device != residual.device:
            return None
    # Only the dtype the real path uses is served.  ``residual.dtype`` would also work for fp32
    # (both sides round once at the store), but it is unmeasured, so it delegates instead of
    # being claimed -- see "known limitations" in ``.work/qwen4/design/P7_IMPL.md``.
    if residual.dtype is not torch.bfloat16:
        return None
    if block_output.dtype is not residual.dtype:
        return None
    if not _on_npu(residual) or block_output.device != residual.device:
        return None
    if not _is_pow2(hc) or not _is_pow2(group_dim):
        return None
    if hc * group_dim > MAX_TILE_ELEMS:
        return None
    return {
        "T": rows,
        "D": dim,
        "HC": hc,
        "GD": group_dim,
        "rpp": rows_per_prog(rows),
        "grid": max(1, -(-rows // rows_per_prog(rows))),
    }


# --------------------------------------------------------------------------- #
# launch / delegate
# --------------------------------------------------------------------------- #
def launch(residual: torch.Tensor, block_output: torch.Tensor,
           injection: Optional[torch.Tensor], p: Dict[str, Any]) -> torch.Tensor:
    """Run the band kernel.  Caller has already checked :func:`plan`.

    ``out = residual.new_empty(...)`` is the vendor's own contract (``hc.py:489``): a new buffer,
    never ``residual`` -- the layer above keeps ``residual`` as the next block's handle.

    ``p["stats"]`` (P7 stage 2, optional) is the bridge-owned channel entry for this call:
    ``{"rstd": [rows, HC] fp32 view, "stamp": [1] int32, "seq": int, "eps": float}``.  Without it
    the two extra pointers are the usual ``residual`` dummy and ``WRITE_STATS=False`` deletes both
    new statements from the kernel -- i.e. the stage-1 operator, unchanged.
    """
    rows = int(p["T"])
    out = residual.new_empty(residual.shape)
    if not rows:  # the vendor also skips the launch (``if rows:``) and returns the empty tensor
        return out
    rpp = int(p["rpp"])
    stats = p.get("stats")
    if stats is None:
        rstd_arg, stamp_arg, write_stats, seq, eps = residual, residual, False, 0, 0.0
    else:
        rstd_arg, stamp_arg, write_stats = stats["rstd"], stats["stamp"], True
        seq = int(stats["seq"])
        eps = float(stats["eps"])
    _combine_final_kernel[(max(1, -(-rows // rpp)),)](
        residual,
        block_output,
        residual if injection is None else injection,   # dummy pointer, never read
        out,
        rstd_arg,
        stamp_arg,
        rows,
        seq,
        residual.stride(0),
        block_output.stride(0),
        0 if injection is None else injection.stride(0),
        out.stride(0),
        GROUP_DIM=int(p["GD"]),
        HC_COUNT=int(p["HC"]),
        HAS_INJECTION=injection is not None,
        ROWS_PER_PROG=rpp,
        WRITE_STATS=write_stats,
        EPS=eps,
        num_warps=NUM_WARPS,
    )
    return out


def vendor_combine_final(residual: torch.Tensor, block_output: torch.Tensor,
                         injection: Optional[torch.Tensor], hc_count: int) -> torch.Tensor:
    """The operator this module replaces, as the bridge injected it (``hc.combine_final``)."""
    if _VENDOR is None:
        raise RuntimeError(
            "hc_combine: the vendor entry point was never injected; the bridge must call "
            "set_vendor() before any dispatch can fall back"
        )
    return _VENDOR(residual, block_output, injection, int(hc_count))


def _delegate(residual, block_output, injection, hc_count):
    """Hand the whole call to the vendor.  **The only place** ``delegated_calls`` moves."""
    _COUNTERS["delegated_calls"] += 1
    return vendor_combine_final(residual, block_output, injection, hc_count)


# --------------------------------------------------------------------------- #
# install-time bitwise probe (fail-closed)
# --------------------------------------------------------------------------- #
#: The cases the design's fail-closed rule names (§5.4): T in {1, 64, 3840}, ``injection=None``,
#: an **fp32** injection, and a non-contiguous ``stride(0)`` input.  Kept as plain data (no
#: tensor) so the list is CPU-constructible and the coverage is readable in the source -- a test
#: asserts every one of them is present.
_PROBE_CASES: Tuple[Dict[str, Any], ...] = (
    {"name": "T1/inj", "rows": 1, "inj": "bf16", "strided": False},
    {"name": "T64/inj", "rows": 64, "inj": "bf16", "strided": False},
    {"name": "T3840/inj", "rows": 3840, "inj": "bf16", "strided": False},
    {"name": "T3840/noinj", "rows": 3840, "inj": None, "strided": False},
    {"name": "T3840/fp32inj", "rows": 3840, "inj": "fp32", "strided": False},
    {"name": "T3840/strided", "rows": 3840, "inj": "bf16", "strided": True},
)
#: The case the capture probe replays: small, and the decode shape where a graph is what runs.
_PROBE_CAPTURE_CASE = "T1/inj"


def _make_inputs(case: Dict[str, Any], gen: torch.Generator):
    """Build one probe case's tensors.  Deterministic (a CPU generator), device-independent."""
    rows = int(case["rows"])
    if case["strided"]:
        big_r = torch.randn((rows, 2, D), dtype=torch.bfloat16, generator=gen).to("npu")
        residual = big_r[:, 0, :]                       # stride(0) = 2*D, stride(1) = 1
        big_b = torch.randn((rows, 2, H), dtype=torch.bfloat16, generator=gen).to("npu")
        block = big_b[:, 0, :]                          # stride(0) = 2*H
    else:
        residual = torch.randn((rows, D), dtype=torch.bfloat16, generator=gen).to("npu")
        block = torch.randn((rows, H), dtype=torch.bfloat16, generator=gen).to("npu")
    kind = case["inj"]
    if kind is None:
        injection = None
    else:
        dtype = torch.float32 if kind == "fp32" else torch.bfloat16
        injection = torch.randn((rows, HC), dtype=dtype, generator=gen).to("npu")
    return residual, block, injection


def case_report(residual: torch.Tensor, ref: torch.Tensor, got: torch.Tensor) -> Dict[str, Any]:
    """The verdict record for one probe case, split out so it can be pinned on the CPU.

    It reads every field off the tensors it is handed -- including ``stride0`` -- which is the
    point: an independent review found the original test only asserted that the *string*
    ``"stride0"`` appeared in the probe source, so hard-coding the recorded value to ``0`` still
    passed.  With the record as its own pure function, the suite can build a padded CPU tensor and
    require the recorded stride to be the tensor's own.
    """
    return {
        "equal": bool(torch.equal(ref, got)),
        "n_diff": int((ref != got).sum().item()),      # recorded even when equal (0)
        "n": int(ref.numel()),
        "max_abs": float((ref.float() - got.float()).abs().max().item()),
        "stride0": int(residual.stride(0)),
    }


def _probe_one(case: Dict[str, Any], gen: torch.Generator) -> Dict[str, Any]:
    """One probe case: vendor vs ours, ``torch.equal`` (never an ULP threshold).

    Kept as a function of its own so every tensor it allocates is released when it returns: the
    3840-row cases are ~200 MB each, and holding two of them at once on a serving box is exactly
    the kind of install-time allocation this probe must not do.
    """
    try:
        residual, block, injection = _make_inputs(case, gen)
        ref = vendor_combine_final(residual, block, injection, HC)
        p = plan(residual, block, injection, HC)
        if p is None:
            raise RuntimeError("probe input is outside the kernel's own shape gate")
        got = launch(residual, block, injection, p)
        torch.npu.synchronize()
        # The acceptance criterion is ``torch.equal``, not an ULP threshold: an ULP gate would
        # pass exactly the regressions this probe exists to catch (design §5.4).
        return case_report(residual, ref, got)
    except Exception as exc:  # noqa: BLE001 - a broken case is a failed case, not a crash
        return {"equal": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}


def probe(force: bool = False) -> Dict[str, Any]:
    """Install-time bitwise self-test **plus** a graph capture/replay, both against the vendor.

    Runs once, outside any graph, on synthetic inputs.  Never raises: every failure becomes a
    verdict.  Sets ``_PROBED`` only when all five/six cases are ``torch.equal`` **and** two
    replays of a captured call are bitwise equal to the eager result.

    Verdicts:

    ``ok``          every case is ``torch.equal`` and the capture replays bitwise.
    ``failed``      a real mismatch (or a raise on real device work): the bridge must not patch.
    ``deferred``    no device yet (CPU process, ``torch_npu`` missing): nothing was measured, so
                    nothing is claimed -- the bridge may patch and the op body re-probes on the
                    first real call, delegating until it passes.

    Cost: six cases at up to 3840 rows (about 300 MB peak, sub-millisecond of device time) plus
    one capture.  All buffers are released before returning.
    """
    global _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _PROBE_INFO
    if _PROBED and not force:
        return _PROBE_INFO
    info: Dict[str, Any] = {"cases": {}, "verdict": "failed"}
    try:
        import torch_npu  # noqa: F401

        # ``torch.npu.NPUGraph`` is the public spelling the P7 prototype measured; the private
        # module path is the fallback for older torch_npu.
        NPUGraph = getattr(torch.npu, "NPUGraph", None)
        if NPUGraph is None:  # pragma: no cover - version dependent
            from torch_npu.npu.graphs import NPUGraph
    except Exception as exc:  # noqa: BLE001 - no device yet: stay unprobed, retry later
        _PROBE_INFO = {"verdict": "deferred",
                       "reason": f"device not ready: {type(exc).__name__}: {exc}"}
        return _PROBE_INFO
    if _VENDOR is None:
        _PROBE_INFO = {"verdict": "deferred", "reason": "vendor entry point not injected"}
        return _PROBE_INFO
    try:  # ``import torch_npu`` can succeed in a process that has no usable card (the API server)
        smoke = torch.zeros((1,), dtype=torch.float32, device="npu")
        del smoke
    except Exception as exc:  # noqa: BLE001
        _PROBE_INFO = {"verdict": "deferred",
                       "reason": f"device not usable: {type(exc).__name__}: {exc}"}
        return _PROBE_INFO

    _COUNTERS["probe_calls"] += 1
    gen = torch.Generator(device="cpu").manual_seed(20261208)
    all_ok = True
    for case in _PROBE_CASES:
        name = str(case["name"])
        row = _probe_one(case, gen)
        info["cases"][name] = row
        all_ok = all_ok and bool(row.get("equal"))

    if not all_ok:
        _COUNTERS["probe_failed"] += 1
        info["verdict"] = "failed"
        _PROBE_INFO = info
        _warn_once("install-time bitwise probe FAILED -> vendor (nothing is patched)")
        return info

    # Capture self-test: the whole point of this replacement is that it runs *inside* a graph, so
    # a capture that does not replay bitwise means the feature is not shippable at all.
    cap: Dict[str, Any] = {}
    graph = None
    try:
        case = next(c for c in _PROBE_CASES if c["name"] == _PROBE_CAPTURE_CASE)
        residual, block, injection = _make_inputs(case, gen)
        p = plan(residual, block, injection, HC)
        if p is None:  # pragma: no cover - the case above is a supported shape by construction
            raise RuntimeError("capture case is outside the kernel's own shape gate")
        eager = launch(residual, block, injection, p)
        torch.npu.synchronize()
        holder: Dict[str, Any] = {}

        def one_call() -> None:
            holder["out"] = launch(residual, block, injection, p)

        stream = torch.npu.Stream()
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            one_call()
        torch.npu.current_stream().wait_stream(stream)
        torch.npu.synchronize()
        _PROBE_ACTIVE = True
        graph = NPUGraph()
        with torch.npu.stream(stream):
            graph.capture_begin()
            one_call()
            graph.capture_end()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        replay1 = bool(torch.equal(holder["out"], eager))
        graph.replay()
        torch.npu.synchronize()
        replay2 = bool(torch.equal(holder["out"], eager))
        vendor_ref = vendor_combine_final(residual, block, injection, HC)
        torch.npu.synchronize()
        cap = {
            "capture_ok": True,
            "replays": 2,
            "replay1_equals_eager": replay1,
            "replay2_equals_eager": replay2,
            "replay_equals_vendor": bool(torch.equal(holder["out"], vendor_ref)),
        }
        _CAPTURE_SAFE = bool(replay1 and replay2)
    except Exception as exc:  # noqa: BLE001 - a probe failure must never break the model
        cap = {"capture_ok": False, "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
        _CAPTURE_SAFE = False
    finally:
        _PROBE_ACTIVE = False
        del graph
    info["capture"] = cap
    if not _CAPTURE_SAFE:
        info["verdict"] = "failed"
        _COUNTERS["probe_failed"] += 1
        _PROBE_INFO = info
        _warn_once("capture/replay is not bit-identical -> vendor")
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
        _log.warning("qwen4_hc_combine: %s", message)


# --------------------------------------------------------------------------- #
# the single entry point every call goes through (this is the op body)
# --------------------------------------------------------------------------- #
def _is_capturing() -> bool:
    """``True`` while an NPUGraph is being recorded.

    Only ever called from the op body -- never from the trace surface, where this builtin is a
    dynamo skip that aborts capture at startup.  Same helper, same placement as
    ``providers/capability/moe_init.py``.
    """
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - no NPU / older torch_npu: assume not capturing
        return False


def serve(residual: torch.Tensor, block_output: torch.Tensor,
          injection: Optional[torch.Tensor], hc_count: int,
          eps: float = -1.0) -> torch.Tensor:
    """Public body: shape gate -> band -> fail-closed fallbacks, all inside the opaque op.

    Every decision here is a **python-level static** property of the tensors plus the frozen
    switches, so a captured graph cannot see two different operators.  No I/O, no logging on the
    success path, no device sync: the only thing that can raise is the kernel launch, and that
    costs one call (retire + vendor), never the process.

    ``eps`` (P7 stage 2) is the module's ``rms_norm_eps``.  It is only used to publish ``rstd``
    for ``HC.mix``; ``-1``/NaN (the caller could not read it) simply means "do not publish", and
    then every mix computes ``rstd`` itself -- exactly the stage-1 behaviour.
    """
    p = plan(residual, block_output, injection, hc_count)
    if not _ENABLED:
        _COUNTERS["fallback_disabled"] += 1
        return _delegate(residual, block_output, injection, hc_count)
    if p is None:
        _COUNTERS["fallback_shape"] += 1
        return _delegate(residual, block_output, injection, hc_count)
    if not in_band(p["T"]):
        _COUNTERS["fallback_band"] += 1
        return _delegate(residual, block_output, injection, hc_count)
    if _RETIRED_REASON:
        _COUNTERS["fallback_probe"] += 1
        return _delegate(residual, block_output, injection, hc_count)

    capturing = _is_capturing()
    if not _PROBED:
        if capturing:
            # A capture that starts before the first real execution must not freeze an unproven
            # decision: record the vendor, refuse ours, do not retire.
            _COUNTERS["fallback_capture"] += 1
            return _delegate(residual, block_output, injection, hc_count)
        info = probe()
        if info.get("verdict") != "ok":
            _COUNTERS["fallback_probe"] += 1
            return _delegate(residual, block_output, injection, hc_count)
    if capturing and not _CAPTURE_SAFE:
        _COUNTERS["fallback_capture"] += 1
        return _delegate(residual, block_output, injection, hc_count)
    _COUNTERS["ours_calls"] += 1
    # P7 stage 2: reserve this call's channel slot *after* every gate, so a delegated call never
    # writes it.  ``begin`` is a "no" for every reason not to publish, never an error; a reserve
    # that is not committed (the launch raised) leaves the previous, older seq visible.
    channel = _STATS_CHANNEL
    stats = None
    if channel is not None:
        try:
            stats = channel.begin(p, residual.device, float(eps), capturing)
        except Exception:  # noqa: BLE001 - publishing stats is never worth a failed call
            stats = None
        if stats is None:
            _COUNTERS["stats_refused"] += 1
    if stats is not None:
        _COUNTERS["stats_written"] += 1
        p = dict(p, stats=stats)
    try:
        out = launch(residual, block_output, injection, p)
    except Exception as exc:  # noqa: BLE001 - one call must not take the process down
        if stats is not None:
            _COUNTERS["stats_written"] = max(0, _COUNTERS["stats_written"] - 1)
            _COUNTERS["stats_aborted"] += 1
            try:
                channel.abort(stats)
            except Exception:  # noqa: BLE001 - bookkeeping must never mask the real error
                pass
            p = dict(p)
            p.pop("stats", None)
        _COUNTERS["kernel_errors"] += 1
        retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _delegate(residual, block_output, injection, hc_count)
    if stats is not None:
        try:
            channel.commit(stats, out)
        except Exception:  # noqa: BLE001 - an uncommitted write is a miss, not a wrong answer
            pass
    return out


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
        "band": {"t_min": _T_MIN, "t_max": _T_MAX,
                 "rpp_big": ROWS_PER_PROG_BIG, "rpp_small": ROWS_PER_PROG_SMALL,
                 "rpp_big_at": RPP_BIG_AT},
        "probe": _PROBE_INFO,
        **{k: v for k, v in _COUNTERS.items()},
    }


def reset_for_tests() -> None:
    global _MODE, _ENABLED, _PROBED, _CAPTURE_SAFE, _PROBE_ACTIVE, _RETIRED_REASON
    global _PROBE_INFO, _T_MIN, _T_MAX, _VENDOR, _WARNED, _STATS_CHANNEL
    _MODE = "vendor"
    _ENABLED = False
    _PROBED = False
    _CAPTURE_SAFE = False
    _PROBE_ACTIVE = False
    _RETIRED_REASON = ""
    _PROBE_INFO = {}
    _T_MIN = DEFAULT_T_MIN
    _T_MAX = T_MAX
    _VENDOR = None
    _WARNED = False
    _STATS_CHANNEL = None
    for key in list(_COUNTERS):
        _COUNTERS[key] = 0


__all__ = [
    "HC", "H", "D", "T_MIN", "T_MAX", "DEFAULT_T_MIN",
    "ROWS_PER_PROG_BIG", "ROWS_PER_PROG_SMALL", "RPP_BIG_AT", "NUM_WARPS", "MAX_TILE_ELEMS",
    "available", "configure", "mode", "band", "in_band", "rows_per_prog", "plan", "launch",
    "set_vendor", "vendor_available", "vendor_combine_final",
    "set_stats_channel", "stats_channel", "probe", "serve", "retire",
    "metrics", "reset_for_tests",
]
