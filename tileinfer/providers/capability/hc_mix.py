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

import inspect
import logging
import os
from typing import Optional, Tuple

import torch

from .. import ab_override as _ab
from . import hc_prefetch as _pf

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
#:
#: ``varies_per_call = True`` for the A/B control channel only: ``_resolve_num_programs`` re-reads
#: ``ab_override.arm(_PROGRAMS_ENV)`` per call, so a harness holding ``TILEINFER_AB_OVERRIDE=1``
#: can alternate 16 vs 32 blocks inside one process (runbook §9 item 5, arm A3).  With no arm set
#: -- production, always -- the import-time value is what every call sees, byte-identical to
#: before.  The grid is part of a captured graph, so an arm must be set **before** that arm is
#: captured; a replayed NPUGraph keeps the arm it was recorded with.
_PROGRAMS_ENV = "TILEINFER_HC_PROGRAMS"


def _env_programs() -> Optional[int]:
    raw = os.environ.get(_PROGRAMS_ENV)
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


#: R45: the **tiered** down launch.  The cube has 28 cores, so at T=3840 the production ``BM=96``
#: grid (40 blocks) is 1.43 waves: the second wave runs 12 blocks and 16 cores idle.  R43 showed
#: a *second BM* does not fix that (48/80 are 1.17x/1.22x slower even though their grids are
#: smaller -- the cube's M fractal wants 32 alignment), but *two launches* do: one full wave of
#: ``28*96 = 2688`` rows, then a ``BM=64`` tail for the remainder.  Order matters -- 96 first; a
#: leading single wave of 80 costs 356.7 us.  R43 measured 246.5 vs 274.9 us = 0.897x on a
#: *contended* card; on an idle one the same schedule is 96.0 vs 100.2 us = **0.958x** (R45,
#: A/A control 1.000, spread <= 1%), and 0.981x for the whole ``hc_mix`` call.  ``torch.equal``
#: True in both -- the win shrinks when per-block time is flat in ``BM``, it never reverses.
#:
#: The split is a row *view* (``x[off:off+n]`` and the same slice of ``rstd``/``lr``/``inj``),
#: and the kernel is called with ``T = n``, so no kernel argument or arithmetic changes: the same
#: rows, the same K loop, the same accumulation order -- only the grid moves.
_DOWN_TIERED_OPT_IN = "TILEINFER_QWEN4_DOWN_TIERED"
_DOWN_TIERED_ON_BY_DEFAULT = True
#: Cube cores on this part (R43 counter profile: every grid <= 28 is one wave, 40 is two).
_DOWN_WAVE_CORES = 28
#: Largest legal ``BM``.  M must be a multiple of 16 and the fractal wants 32 alignment; 112
#: overflows UB (2,483,712 > 2,031,616 bits) and 120 fails MLIR, so 96 is the ceiling -- and it
#: is exactly what ``_dot_config`` already picks from 2688 tokens up.
_DOWN_TIER_BM = 96
#: Rows in exactly one full wave: the split unit.
_DOWN_TIER_FULL = _DOWN_WAVE_CORES * _DOWN_TIER_BM  # 2688
#: Tail block: the next legal size down from 96 and 32-aligned.  48/80 are excluded on
#: measurement (1.17x / 1.22x slower than 96 for the same rows).
_DOWN_TIER_TAIL_BM = 64


def _env_down_tiered() -> int:
    """``TILEINFER_QWEN4_DOWN_TIERED``: R45's tiered down launch (**on by default**).

    ``=0`` restores the single launch bit for bit -- it is the same code path with the guard
    flipped (one grid of ``ceil(T/BM)`` blocks), so the escape cannot drift from pre-R45.  Any
    other integer is taken at face value; an unparseable value keeps the default.  Frozen at
    import (N3), like ``_ENV_DOWN_TILING``: a schedule that changed at runtime would give
    ``torch.compile`` two grids behind one recorded graph.
    """
    raw = os.environ.get(_DOWN_TIERED_OPT_IN)
    if raw is not None and raw != "":
        try:
            return 1 if int(raw) else 0
        except ValueError:
            pass
    return 1 if _DOWN_TIERED_ON_BY_DEFAULT else 0


#: P0c default.  **On** since the independent service A/B (``raw/p0d_serve_ab.json``,
#: ``raw/p0d_verify.json``): three interleaved cold starts at 4K gave *paired* TTFT deltas of
#: -3.47 / -5.63 / **+4.28** ms -- the third pair was hit by a neighbouring tenant (both TTFT and
#: TPOT rose in that arm), so the mean is -1.61 +/- 5.21 ms and the paired TTFT is too noisy to
#: quote as a win.  The attribution that is not noisy is the profiler: the same 4K prefill shows
#: ``_hc_up_dot_kernel`` 241.88 us/call replaced by ``_hc_up_dot_resident_kernel`` 219.28 us/call
#: over 162 calls = **-22.6 us/call, kernel sum -3.74 ms**, and TPOT moved -0.009 ms (the
#: negative control this kernel needs: it only runs above 1536 tokens).  Teacher-forced token ids
#: are identical across arms and the op is bitwise equal in every group of
#: ``raw/p0c_selftest.json``.  ``TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT`` (any truthy value) still
#: returns the pristine ``_hc_up_dot_kernel``, and ``TILEINFER_QWEN4_HC_UP_RESIDENT=0`` is the
#: other way off; both are frozen at import like ``_ENV_DOWN_TILING``.
_UP_RESIDENT_OPT_IN = "TILEINFER_QWEN4_HC_UP_RESIDENT"
_UP_RESIDENT_ON_BY_DEFAULT = True
#: P0c band: the resident kernel only runs at/above this token count.  Measured, not guessed
#: (``.work/qwen4/design/raw/p0c_probe3.json``, ng=3 same-process A/B): T=1024 is **0.995x**
#: (breakeven -- ``wv`` is re-read ``n_groups`` times whatever ``t`` is, so the smaller grid
#: stops paying), T=1536 is **0.881x**, T=2048 **0.804x**, T=2689 **0.809x**, T=3840 **0.767x**.
#: The first shape with a >=5% win is therefore 1536; everything below keeps the old grid.
_UP_RESIDENT_MIN_T = 1536


def _env_up_resident() -> int:
    """``TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT`` / ``TILEINFER_QWEN4_HC_UP_RESIDENT``: P0c.

    **Default on**, inside the measured band only.  Precedence, first match wins:

    ``TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT`` truthy  -> old kernel (the "go back to what
    shipped" lever; ``=1``, ``=true`` or any unparseable value all mean off).
    ``TILEINFER_QWEN4_HC_UP_RESIDENT=0/1``             -> explicit either way, so an operator can
    still turn it off without reaching for the disable var.
    unset                                              -> ``_UP_RESIDENT_ON_BY_DEFAULT``.

    Any of these only decides *which* up kernel runs; the band (``_UP_RESIDENT_MIN_T``) decides
    whether the resident one is even eligible, and it never is below 1536 tokens.
    """
    raw = os.environ.get("TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT")
    if raw is not None:
        try:
            if int(raw):
                return 0
        except ValueError:
            return 0
    opt_in = os.environ.get(_UP_RESIDENT_OPT_IN)
    if opt_in is not None and opt_in != "":
        try:
            return 1 if int(opt_in) else 0
        except ValueError:
            pass
    return 1 if _UP_RESIDENT_ON_BY_DEFAULT else 0


#: **The TileLang gate** (2026-12-11).  ``TILEINFER_QWEN4_HC_TL=1`` sends ``hc_mix`` to
#: ``providers/capability/hc_mix_tl.py`` -- one fused TileLang kernel with three grid barriers
#: -- instead of the two/three Triton launches below.  **Default off**, and frozen at import
#: like every other schedule switch in this module: a path that changed at runtime would put
#: two different kernels behind one ``torch.compile`` guard / one recorded NPUGraph.
#:
#: Nothing about the Triton path changes when it is off (same kernels, same grids, same bits),
#: and nothing above this line reads the variable.  The TileLang path is numerically *not*
#: bitwise identical to the Triton path (different split-K and reduction tree); it is measured
#: in ``docs/topics/hc_chain.md``, which is the file to read before turning it on.
#:
#: ``varies_per_call = False`` (capture-time only; listed in ``providers/ab_override``'s
#: ``CAPTURE_TIME_ONLY``).  It selects a different fused kernel and a different arithmetic tree,
#: so a mid-process flip would put two carriers behind one recorded graph.  Deliberately **not**
#: wired for the A/B override.
_HC_TL_OPT_IN = "TILEINFER_QWEN4_HC_TL"


def _env_hc_tl() -> int:
    raw = os.environ.get(_HC_TL_OPT_IN)
    if raw is None or raw == "":
        return 0
    try:
        return 1 if int(raw) else 0
    except ValueError:
        return 0


_ENV_HC_TL: int = _env_hc_tl()

#: N3: frozen at import.  ``varies_per_call = False`` (capture-time only, listed in
#: ``providers/ab_override.CAPTURE_TIME_ONLY``): ``_ENV_NUM_PROGRAMS`` is the exception and is
#: re-read per call through ``_resolve_num_programs``.
_ENV_NUM_PROGRAMS: Optional[int] = _env_programs()
#: N3: frozen at import like ``_ENV_NUM_PROGRAMS``.  A tiling that changed at runtime would give
#: ``torch.compile`` two different grids for one recorded graph.
#: ``varies_per_call = False``: BM/tiling is a kernel constexpr (capture-time only).
_ENV_DOWN_TILING: int = _env_down_tiling()
#: N3: same reason.  Also frozen because the two up kernels have different signatures and a
#: per-call flip would put two kernel variants behind one dynamo-guarded call.
#: ``varies_per_call = False``: kernel signature changes (capture-time only).
_ENV_UP_RESIDENT: int = _env_up_resident()
#: R45: the down launch schedule (one grid vs. full-wave tiers).  Frozen at import for the same
#: reason as the two above.
#: ``varies_per_call = False``: a tiered call fires **two** kernels per call, i.e. it changes the
#: number of graph nodes (capture-time only).
_ENV_DOWN_TIERED: int = _env_down_tiered()

#: Override values that already warned (a typo in an arm table must not log 81 times per step).
_PROGRAMS_BAD_OVERRIDE: set = set()


def _resolve_num_programs(num_programs: int) -> int:
    """This call's block count: **A/B override > import-time env > the caller's argument**.

    ``None`` from :func:`ab_override.arm` (production, always) leaves the previous two-step rule
    exactly as it was, so the default path is byte-identical.  An unparseable override falls back
    to the frozen value instead of guessing, and says so once.
    """
    override = _ab.arm(_PROGRAMS_ENV)  # one global-bool check when nothing is armed
    if override is not None:
        try:
            return int(override)
        except ValueError:
            if override not in _PROGRAMS_BAD_OVERRIDE:
                _PROGRAMS_BAD_OVERRIDE.add(override)
                _COUNTERS["programs_bad_override"] += 1
                logging.getLogger(__name__).warning(
                    "%s=%r is not an integer A/B arm; using the frozen value %r",
                    _PROGRAMS_ENV, override, _ENV_NUM_PROGRAMS,
                )
    if _ENV_NUM_PROGRAMS is not None:
        return _ENV_NUM_PROGRAMS
    return num_programs

#: **The T=1 tiling gate** (2026-12-11).  ``TILEINFER_QWEN4_HC_T1_SPLITK`` decides how ``hc_mix``
#: spends the *two* kernels at one token -- it is **independent of ``hc_mix_tl.MIN_T``** (which
#: picks TileLang vs Triton), so the two can be measured apart: ``MIN_T`` is "which carrier", this
#: is "which tiling inside the Triton carrier".
#:
#: The value is a small word, because the two halves of the T=1 tiling are separable and one of
#: them is bitwise by construction (see below)::
#:
#:   unset / 0 / off        incumbent vector path, byte-identical to before (the default)
#:   1 / on / all           split-K down **and** 64-channel up (the full arm)
#:   down / ks / splitk     split-K down only (up keeps 32 channel blocks)
#:   up / cb / channels     64-channel up only (bitwise, no accuracy gate)
#:
#: Why T=1 needs a switch at all: at T=1 the down kernel splits over the 256 **rank** rows
#: (``pick_blocks`` -> ``n_out = 32``), so each of the 32 programs re-reads the whole γ (32 KiB),
#: gate (64 KiB) and x (16 KiB) row: issued 8,405,512 B against 4,325,896 unique (audit
#: ``docs/topics/step_ledger.md`` §3 #1), and 32 of the 56 AIV cores are used.
#: The split-K (KS) path that exists for ``2 <= t < 128`` is *disabled at t == 1* by the
#: ``if t >= 2`` dispatch below; this switch re-enables it with a T=1 geometry: ``KS=64`` makes
#: every program own a 128-wide K slice (γ 512 B + gate 0 + x 4 KiB per program, no duplication)
#: and puts the down grid at 64.  The up half is a pure occupancy change: ``n_cb`` 32 -> 64 does
#: not move a byte (every ``w_up`` element is already read once) and no reduction changes, so its
#: result is bitwise identical.
#:
#: **The fold wins over this switch.**  A deferred-combine descriptor (``fold``) is only honoured
#: by the vector path, whose prologue forms the row; the split-K down kernel does not implement
#: it.  A call carrying a descriptor therefore stays on the incumbent path and is counted in
#: ``t1_splitk_fold_passthrough`` -- the two changes remove *the same* γ/gate/x re-reads and are
#: **not additive** (``docs/topics/hc_chain.md`` §6; original ``docs/design/hc_t1_splitk_20261211.md`` §4, 已归档).
_T1_SPLITK_OPT_IN = "TILEINFER_QWEN4_HC_T1_SPLITK"
#: bit 0 = split-K down, bit 1 = 64-channel up.
T1_SPLITK_DOWN = 1
T1_SPLITK_UP = 2
_T1_SPLITK_WORDS = {
    "": 0, "0": 0, "off": 0, "none": 0,
    "1": 3, "on": 3, "all": 3, "both": 3,
    "down": 1, "ks": 1, "splitk": 1,
    "up": 2, "cb": 2, "channels": 2,
}


def _env_t1_splitk() -> int:
    raw = os.environ.get(_T1_SPLITK_OPT_IN)
    if raw is None:
        return 0
    word = raw.strip().lower()
    if word in _T1_SPLITK_WORDS:
        return _T1_SPLITK_WORDS[word]
    # Fail **closed to the incumbent**, but never silently: a typo in an A/B arm would otherwise
    # measure A against A (the counters ``t1_splitk_calls``/``t1_splitk_up_calls`` are the second
    # line of defence, and the pre-registered run asserts them).
    logging.getLogger(__name__).warning(
        "%s=%r is not a known value %s; keeping the incumbent T=1 path",
        _T1_SPLITK_OPT_IN, raw, sorted(_T1_SPLITK_WORDS))
    return 0


_ENV_T1_SPLITK: int = _env_t1_splitk()

#: ``varies_per_call = True`` (A/B control channel only): ``_resolve_t1_arm`` re-reads
#: ``ab_override.arm(_T1_SPLITK_OPT_IN)`` per call, so the T=1 path can be A/B'd inside one
#: process -- runbook §9 item 5; the alternative is two cold starts per round.  With no arm set
#: the frozen ``_ENV_T1_SPLITK`` is what every call sees, byte-identical to before.  Both arms are
#: kernels that already live in this module, and a captured graph keeps the arm it recorded.
_T1_BAD_OVERRIDE: set = set()


def _resolve_t1_arm() -> int:
    """This call's T=1 tiling bits: **A/B override > frozen env value**.

    Returns 0 (the incumbent vector path) unless the switch or an arm asks otherwise.  An
    unparseable override falls back to the frozen value -- never to the incumbent -- so a typo
    cannot silently turn the measured arm into A0.
    """
    override = _ab.arm(_T1_SPLITK_OPT_IN)  # one global-bool check when nothing is armed
    if override is None:
        return _ENV_T1_SPLITK
    word = override.strip().lower()
    bits = _T1_SPLITK_WORDS.get(word)
    if bits is not None:
        return bits
    if override not in _T1_BAD_OVERRIDE:
        _T1_BAD_OVERRIDE.add(override)
        _COUNTERS["t1_splitk_bad_override"] += 1
        logging.getLogger(__name__).warning(
            "%s=%r is not a known A/B arm %s; using the frozen value %r",
            _T1_SPLITK_OPT_IN, override, sorted(_T1_SPLITK_WORDS), _ENV_T1_SPLITK)
    return _ENV_T1_SPLITK

#: T=1 split-K geometry.  ``KS=64`` is the largest split that still divides ``D // BK = 64`` and
#: is what takes the down grid from 32 to 64 (56 AIV cores: 1.14 waves instead of 0.57).  ``BM=16``
#: is the cube's minimum M and the only legal value with one token; ``BK=128`` is the existing
#: K-block of every dot shape, so with KS=64 each program runs exactly one K iteration.  The
#: partial sums are fp32 ``part[KS, T, RANK]`` (64 KiB at T=1) and are reduced by
#: ``_hc_splitk_reduce_kernel`` -- the up kernel cannot do it here: it has 64 programs and each
#: would re-read the whole ``part`` (4 MiB) to reduce 64 partials over a 16-row tile.
_T1_KS = 64
_T1_BM = 16
_T1_BK = 128
#: Up channel blocks at T=1: ``n_cb=32`` today (``pick_blocks`` caps it at ``num_programs``).
#: 64 blocks x 4 streams x 32 channels = the same 8192 rows, each weight element read once.
_T1_UP_NCB = 64

#: **The weight-prefetch gate** (2026-12-11, P1/P2 of the ``hc`` platform column).
#:
#: This is a *source-order* change, not an arithmetic one: the first ``w_down`` tile of every
#: down program is issued before the ``sumsq`` reduce (P1), and the ``w_up`` stream tiles are
#: issued one stream ahead (P2, two-deep: the four-deep shape is rejected by the production
#: JIT with ``ub overflow``).  Both kernels below are the *same*
#: kernels -- one trailing constexpr ``PREFETCH`` selects the reordered prologue, and with the
#: switch off the kwarg is **not dispatched at all**, so the launch tuple is exactly the one a
#: pre-change process sends (``tests/test_qwen4_hc_prefetch.py`` pins it).
#:
#: Default **on** since the 2026-12-11 landing gate (``hc_chain.md`` §11): unset arms both
#: halves, ``0/off/none`` is the incumbent, ``down/p1`` / ``up/p2`` arm one half, ``all/both/1``
#: both.  ``TILEINFER_DISABLE_QWEN4_HC_PREFETCH=1`` wins over all of them.  An unknown word stays
#: off and is counted in ``hc_prefetch_rejected_reason[bad_word]``.
#:
#: Why a gate at all instead of always reordering: P1/P2 are W-grade only while the emitted
#: schedule actually moves the load.  ``hc_prefetch.check_down_source`` / ``check_up_source``
#: read the live kernel source at import; if the unique first-block load disappears, if the up
#: kernel no longer has exactly four stream tiles with the one-ahead issue points, or if the
#: ``s = 0,1,2,3`` consumption chain is broken, the corresponding bit is cleared and the reason
#: is counted -- **fail closed**,
#: never "compile it anyway and hope".
_HC_PREFETCH_OPT_IN = _pf.ENV
_PREFETCH_DOWN = _pf.PREFETCH_DOWN
_PREFETCH_UP = _pf.PREFETCH_UP
#: ``TILEINFER_DISABLE_QWEN4_HC_PREFETCH`` when it was the reason the arm is off, else "".
_PREFETCH_DISABLED_BY: str = ""

#: Reasons rejected before ``_COUNTERS`` exists (the switch is parsed at import, the counter
#: table is built a few lines later).  Flushed into the histogram once it does.
_PREFETCH_PENDING_REJECTS: list = []


def _record_prefetch_reject(reason: str) -> None:
    """Count one refused prefetch half (or bad word).  Safe before ``_COUNTERS`` exists."""
    if "_COUNTERS" in globals():
        hist = _COUNTERS["hc_prefetch_rejected_reason"]
        hist[reason] = hist.get(reason, 0) + 1
    else:  # pragma: no cover - only the import-time parse takes this path
        _PREFETCH_PENDING_REJECTS.append(reason)


def _env_hc_prefetch() -> int:
    """Parse the switch pair **once** (import time, N3).

    Unset means the shipped default (both halves).  The disable var wins over every word.
    Unknown words fail closed to the incumbent *and* increment ``bad_word``; a typo must not
    turn an A/B run into A-against-A.
    """
    global _PREFETCH_DISABLED_BY
    raw = os.environ.get(_HC_PREFETCH_OPT_IN)
    bits, reason, disabled_by = _pf.resolve(raw, os.environ.get(_pf.DISABLE_ENV))
    _PREFETCH_DISABLED_BY = disabled_by
    if reason is not None:
        _record_prefetch_reject(reason)
        logging.getLogger(__name__).warning(
            "%s=%r is not a known value %s; keeping the incumbent load order",
            _HC_PREFETCH_OPT_IN, raw, sorted(_pf.WORDS))
    elif disabled_by:
        logging.getLogger(__name__).info(
            "hc prefetch off: %s is set (wins over %s=%r)", disabled_by, _pf.ENV, raw)
    return bits


_ENV_HC_PREFETCH: int = _env_hc_prefetch()

#: P7 stage 2 counters.  ``stats_kernel_calls`` is the number that must be **0** when the
#: ``combine -> mix`` ``rstd`` channel is live: the whole point of that channel is that this
#: kernel never runs, so its 62.9 MB read (53.0 us at T=3840) disappears.
#:
#: R45 adds the down-launch accounting: ``down_tiered_calls`` counts ``hc_mix`` calls that took
#: the tiered schedule and ``down_tier_launches`` the extra down-kernel launches it fired.  The
#: per-launch detail (rows / BM / blocks / whether it was a tier) lives in ``_DOWN_TIER_LOG``
#: and is published under ``down_launches`` -- diagnostics only, nothing reads it back.
_COUNTERS = {
    "stats_kernel_calls": 0,
    "stats_kernel_skipped": 0,
    "rstd_hints": 0,
    "rstd_hint_rejected": 0,
    "down_tiered_calls": 0,
    "down_tier_launches": 0,
    #: TileLang path (``TILEINFER_QWEN4_HC_TL=1``): calls that went to the fused kernel.  The
    #: stats/down/up Triton kernels do not run on those calls, so ``stats_kernel_calls`` stays
    #: at 0 for them (there is no separate stats launch to retire on this path).
    "tl_calls": 0,
    #: The T=1 tiling arm (``TILEINFER_QWEN4_HC_T1_SPLITK``), P9's "selected vs fired" pair.
    #: ``t1_splitk_calls`` counts calls that launched the split-K down kernel (grid 64),
    #: ``t1_splitk_up_calls`` those that launched the up kernel with 64 channel blocks, and
    #: ``t1_splitk_fold_passthrough`` those that asked for the arm but carried a fold descriptor
    #: and therefore stayed on the incumbent path.  The geometry of the down launch is in
    #: ``down_launches`` (rows/bm/blocks) like every other down launch.
    "t1_splitk_calls": 0,
    "t1_splitk_up_calls": 0,
    "t1_splitk_fold_passthrough": 0,
    #: An unparseable ``TILEINFER_QWEN4_HC_T1_SPLITK`` **A/B arm** (``providers/ab_override``):
    #: counted once per distinct bad value, and the frozen env value is used instead.  Same for
    #: ``programs_bad_override`` below.  Zero on every production run (no arms exist there).
    "t1_splitk_bad_override": 0,
    "programs_bad_override": 0,
    #: The "L1" fold, mix side.  ``fold_calls`` moves when a deferred-combine descriptor reaches
    #: this operator (the bridge handed one over); ``fold_fired`` moves after the folded
    #: ``_hc_down`` launch returned -- P9's "selected" vs "fired" pair, mirroring
    #: ``hc_combine``'s ``fold_calls`` (asked for) and ``fold_materialized`` (the miss side).
    "fold_calls": 0,
    "fold_fired": 0,
    #: **P1/P2 weight prefetch** (``TILEINFER_QWEN4_HC_PREFETCH``), the four numbers the
    #: no-card verdict is read from.  ``calls`` counts ``hc_mix`` entries with the switch armed
    #: (whether or not the T=1 vector path was taken); ``down_applied`` / ``up_applied`` count
    #: the launches that actually carried ``PREFETCH=True`` -- P9's "selected vs fired": a
    #: non-zero ``calls`` with ``down_applied == 0`` means the arm was armed but never fired.
    #: ``rejected_reason`` is a histogram (bad word, structural gate, operand type, split-K
    #: passthrough); every entry is a *refusal*, never a silent fallback.
    "hc_prefetch_calls": 0,
    "hc_prefetch_down_applied": 0,
    "hc_prefetch_up_applied": 0,
    "hc_prefetch_rejected_reason": {},
}

#: Flush the reasons the import-time switch/gate refused before the table existed.
for _reason in _PREFETCH_PENDING_REJECTS:
    _COUNTERS["hc_prefetch_rejected_reason"][_reason] = (
        _COUNTERS["hc_prefetch_rejected_reason"].get(_reason, 0) + 1)
_PREFETCH_PENDING_REJECTS.clear()

#: Last few down-kernel launches, newest last, capped at ``_DOWN_TIER_LOG_MAX``.  Kept out of
#: ``_COUNTERS`` (which the bridge snapshots wholesale) and zeroed by ``reset_counters``.
_DOWN_TIER_LOG_MAX = 8
_DOWN_TIER_LOG: list = []


def metrics() -> dict:
    """The stage-2 counters, for the bridge's metrics block (``hc_mix.stats_kernel_calls``)."""
    out = dict(_COUNTERS)
    out["hc_prefetch_rejected_reason"] = dict(_COUNTERS["hc_prefetch_rejected_reason"])
    out["down_launches"] = [dict(e) for e in _DOWN_TIER_LOG]
    #: Second prefetch block: the *requested* vs *effective* bits plus the structural verdict.
    #: ``rejected_reason`` above is the counting half; this is the explanation half, so a log
    #: can answer "armed but not effective, and why" without reading the kernel source.
    out["hc_prefetch"] = {
        "env": _pf.ENV,
        "requested": _ENV_HC_PREFETCH,
        "effective": _prefetch_bits(),
        "struct_down": _PREFETCH_STRUCT["down"] or "ok",
        "struct_up": _PREFETCH_STRUCT["up"] or "ok",
        "disabled_by": _PREFETCH_DISABLED_BY,
    }
    return out


def reset_counters() -> None:
    for key, value in list(_COUNTERS.items()):
        if isinstance(value, dict):
            value.clear()
        else:  # pragma: no cover - every non-histogram counter is an int today
            _COUNTERS[key] = 0
    del _DOWN_TIER_LOG[:]
    _PROGRAMS_BAD_OVERRIDE.clear()
    _T1_BAD_OVERRIDE.clear()
    # A leaked A/B arm would make every later suite read an override instead of the frozen
    # default (``providers/ab_override``); test teardown always drops it.
    _ab.clear_arms()


def _prefetch_bits() -> int:
    """The structural part of the arm: requested bits **masked by the source gate**.

    No per-call information is used here, so it is also the number the metrics block reports as
    ``effective`` before any call happens.
    """
    return int(_ENV_HC_PREFETCH) & int(_PREFETCH_STRUCT_BITS)


def _prefetch_bits_for_call(down, up) -> int:
    """This call's prefetch bits: structural gate **and** operand gate.

    A rejected half is cleared for this call and its reason counted.  The gate is checked only
    when the switch asks for that half, so the default path costs one integer comparison.
    """
    bits = _prefetch_bits()
    if not bits:
        return 0
    reasons = _pf.check_call(down, up, (RANK, D), (D, RANK))
    for half, bit in (("down", _PREFETCH_DOWN), ("up", _PREFETCH_UP)):
        if bits & bit and reasons.get(half):
            _record_prefetch_reject(reasons[half])
            bits &= ~bit
    return bits


def _record_down_launch(rows: int, bm: int, blocks: int, tiered: bool) -> None:
    """Append one down-kernel launch to the ring (R45 diagnostics)."""
    _DOWN_TIER_LOG.append({"rows": int(rows), "bm": int(bm), "blocks": int(blocks),
                           "tiered": bool(tiered)})
    if len(_DOWN_TIER_LOG) > _DOWN_TIER_LOG_MAX:
        del _DOWN_TIER_LOG[0]


def stats_is_rstd_only(t: int, has_gate: bool) -> bool:
    """Whether, at ``t`` tokens, ``_hc_stats_kernel`` computes **only** ``rstd``.

    This is the single source of truth for "may a caller hand us ``rstd`` and skip the kernel",
    and it mirrors ``_launch_dot``'s ``gate_for_stats = has_gate and ks > 1`` exactly:

    * ``t < 2``: the vector path, no stats kernel at all;
    * gate present and ``KS > 1`` (``2 <= t < 128``): the stats kernel *also* produces the
      injection (it is the only place the gate dot happens at those sizes), so skipping it would
      drop ``injection`` -- never allowed;
    * gate present and ``KS == 1`` (``t >= 128``) or no gate at all: ``rstd`` is the only output.
    """
    t = int(t)
    if t < 2:
        return False
    return (not has_gate) or _dot_config(t)[2] == 1


def _check_fold(fold: dict, x: torch.Tensor, t: int) -> None:
    """Refuse a deferred-combine descriptor this call cannot honour.  **Raises, never falls back.**

    There is deliberately no unfused path from here: with a fold in hand, ``x`` has no value yet
    (the combine never launched), so "fall back to reading x" would serve whatever the caching
    allocator left in the buffer.  The bridge is the one that decides; if it decides against the
    fold it calls ``hc_combine.materialize`` *before* this function -- so a raise here means a
    bug, and a bug must be loud.
    """
    if t != 1:
        raise ValueError(
            f"HC.mix fold is legal at T == 1 only (got T={t}): every T >= 2 form needs `rstd` "
            "from the stats kernel or from the P7 channel, i.e. from a combine that ran"
        )
    if fold.get("out") is not x:
        raise ValueError("HC.mix fold descriptor does not own this x (identity mismatch)")
    res, blk = fold.get("residual"), fold.get("block_output")
    inj = fold.get("injection")
    for name, tensor, shape in (("residual", res, (t, D)),
                                ("block_output", blk, (t, H)),
                                ("injection", inj, (t, HC))):
        if tensor is None:
            if name == "injection":
                continue
            raise ValueError(f"HC.mix fold descriptor has no {name}")
        if tuple(tensor.shape) != shape:
            raise ValueError(f"HC.mix fold {name} must be {shape}, got {tuple(tensor.shape)}")
        if tensor.dtype is not x.dtype:
            raise ValueError(f"HC.mix fold {name} must be {x.dtype}, got {tensor.dtype}")
        if tensor.device != x.device:
            raise ValueError(f"HC.mix fold {name} lives on {tensor.device}, x on {x.device}")
    if res.stride(0) != D or blk.stride(0) != H:
        raise ValueError("HC.mix fold buffers must be row-major (the prologue indexes rows)")
    if inj is not None and inj.stride(0) != HC:
        raise ValueError("HC.mix fold injection must be row-major")


@triton.jit
def _bf16_rne(x):
    """Round to bf16 (nearest-even) in *integer* arithmetic -- and keep that rounding.

    ``x.to(tl.bfloat16).to(tl.float32)`` is **not** a reliable way to narrow on this backend: the
    round-trip is folded away whenever its result feeds elementwise arithmetic, so a kernel can
    look like it narrows at four points and actually narrow at one (measured 2026-12-10: removing
    the ``(gate*xn)`` cast changed nothing bit for bit, see
    ``.work/qwen4/precision_std_1210/narrowing_search.json``).  A cast that feeds ``tl.dot`` or a
    store survives; a cast that feeds arithmetic does not.

    Integer rounding cannot be folded: ``(i + 0x7FFF + ((i>>16)&1)) & -65536`` reproduces
    ``torch.Tensor.to(torch.bfloat16)`` exactly (probe_bf16_elision.py: 4096/4096 identical, and
    identical when accumulated; default NaN/overflow behaviour of two's-complement wrap matches
    the hardware cast on every value tested).

    Regression test: ``tests/test_qwen4_hc_mix_narrow_effective.py`` -- it fails if this function
    is ever rewritten back into ``.to(bfloat16).to(float32)``.
    """
    i = x.to(tl.int32, bitcast=True)
    r = (i + 0x7FFF + ((i >> 16) & 1)) & -65536
    return r.to(tl.float32, bitcast=True)

_log = logging.getLogger(__name__)
# One line per process so a service log shows which side of the H1 escape it started on; the
# kernel profile is the authoritative check (down 105 vs 185 us at T=3840), this is the cheap one.
_log.info("TileInfer HC down tiling: %s; up resident: %s; down tiered: %s; tilelang: %s; "
          "T=1 split-K: %s",
          "OFF (TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING=1), BM=32" if not _ENV_DOWN_TILING
          else "on, BM=96 when T>=2688",
          f"on, wv resident in L1, T>={_UP_RESIDENT_MIN_T}" if _ENV_UP_RESIDENT
          else f"OFF (TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT=1 disables, T>={_UP_RESIDENT_MIN_T} band)",
          f"on, {_DOWN_TIER_FULL} rows (one full wave) + BM={_DOWN_TIER_TAIL_BM} tail"
          if _ENV_DOWN_TIERED else "OFF (TILEINFER_QWEN4_DOWN_TIERED=0), one launch",
          "ON (TILEINFER_QWEN4_HC_TL=1), fused kernel, triton path unused"
          if _ENV_HC_TL else "OFF, triton path",
          "OFF, vector path (TILEINFER_QWEN4_HC_T1_SPLITK unset)" if not _ENV_T1_SPLITK
          else f"ON, {_ENV_T1_SPLITK:#b} (KS={_T1_KS}, up n_cb={_T1_UP_NCB})")


if _TRITON_AVAILABLE:

    #: **The fold's blend is the combine's blend.**  ``_hc_blend`` lives in
    #: ``providers/capability/hc_combine.py`` -- the operator that owns ``bf16(r + c*b)`` -- and
    #: is imported here so the vector down kernel's folded prologue executes *that function*,
    #: not a copy of it.  There is no cycle: ``hc_combine`` imports this module only lazily
    #: (``stats_write_is_dead`` -> ``stats_is_rstd_only``).  Triton resolves the call at compile
    #: time, which is why this is a module-level import and not a bridge injection.
    from .hc_combine import _hc_blend  # noqa: E402

    @triton.jit
    def _injection_from_gate_dot(acc, HC_CONST: tl.constexpr):
        """**The one injection function.**  Every tiling path funnels through it.

        ``acc`` is the fp32 dot of the *bf16* normalised activation with the gate rows (the same
        operand the projections consume); the quotient by ``hc`` **is** narrowed to bf16 before
        the sigmoid, and the store narrows again.

        Measured 2026-12-10, do not "simplify" this back (``probe_inj_variants.json`` /
        ``probe_inj_operand.json``, both in ``.work/qwen4/precision_std_1210/``):
        ``2*sigmoid(acc/hc)`` reproduces the device operator on 0.8301 of the elements
        (T=256 iid) and 0.8083 (T=1024 realish), while ``2*sigmoid(bf16(acc/hc))`` reproduces it
        on 1.0000 / 0.9995.  Six other variants were tried and none exceeded 0.83: fp64 sigmoid,
        ``bf16(sigmoid)*2``, ``exp`` form, RTZ store, fp32 activation operand, and every
        summation order (chunk 64..4096, sequential or pairwise) -- the last ruling out the
        reduction tree as the cause.

        This docstring previously claimed the opposite ("the quotient is **not** narrowed ... the
        one that reproduces the device operator bit for bit at T=1"), which was measured at T=1
        only and did not survive the T>=8 dot path; the un-narrowed form is the reason ``injection``
        disagreed with the vendor on ~17% of elements for every T>1.  Injection is a
        multiplicative weight on the residual branch, so one bf16 ulp (0.39%) rescales a whole
        stream; the path must not depend on ``T`` or ``KS``.  Do not reintroduce a
        ``NARROW``/``KS`` branch here: the ablation axis is the down/up narrowing (D2),
        not this one.
        """
        return (2.0 * tl.sigmoid(_bf16_rne(acc / HC_CONST))).to(tl.bfloat16)

    @triton.jit
    def _hc_down_kernel(
        x_ptr,            # [T, D] bf16
        w_down_ptr,       # [RANK, D] bf16
        gamma_ptr,        # [D] fp32 (Gemma affine, applied as 1+gamma)
        lr_ptr,           # [T, RANK] bf16 out: silu(down(xn)/HC)
        xn_ptr,           # [T, D] bf16 out: normalised activation
        inj_ptr,          # [T, HC] bf16 out, or a dummy pointer
        gate_ptr,         # [HC, D] bf16, or a dummy pointer
        fold_res_ptr,     # [T, D] bf16, or a dummy pointer (FOLD only)
        fold_blk_ptr,     # [T, H] bf16, or a dummy pointer (FOLD only)
        fold_inj_ptr,     # [T, HC] bf16, or a dummy pointer (FOLD only)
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
        FOLD: tl.constexpr,
        FOLD_INJECTION: tl.constexpr,
        PREFETCH: tl.constexpr = False,
    ):
        """``x`` is either loaded (``FOLD=False``) or **formed in the prologue** (``FOLD=True``).

        ``FOLD`` is the epilogue fold ("L1"): the standalone ``_combine_final`` launch was
        skipped, the caller's buffer is unwritten, and this kernel owes it
        ``bf16(residual + injection*block_output)``.  It calls ``_hc_blend`` -- the *same*
        function ``hc_combine``'s kernel stores -- and then widens the bf16 result back to fp32
        for the norm, so the bf16 fence sits exactly where the unfused path's store/load put it.
        Program ``ob == 0`` writes the buffer (every program needs the whole row for ``sumsq``,
        so all ``n_out`` of them form it; only one may store).

        Everything below the fence is untouched: ``sumsq``/``rstd`` are the same
        ``tl.sum(x2*x2, axis=1)`` over the same ``[HC, H]`` tile, and the K loop consumes the
        same fp32 values it would have loaded.
        """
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

            # ---- P1: issue the first K block's ``w_down`` tile before the norm reduce ----
            # The tile does not depend on ``t``: it is this program's ``[RB, BK]`` slice of the
            # first stream.  Issuing it here lets its cold-HBM transfer overlap pass 1
            # (``sumsq``/``rstd``) instead of starting after it.  Nothing below changes -- the
            # same bytes, the same ``tl.sum`` tree, the same accumulation order; the loop's
            # ``kb == 0`` iteration consumes this tile instead of loading it again.  ``PREFETCH``
            # is a constexpr, so with the switch off this block is not emitted at all and the
            # kernel is the pre-change kernel bit for bit.
            if PREFETCH:
                wv_pf = tl.load(
                    w_down_ptr + rows[:, None] * D_CONST + tl.arange(0, BK)[None, :]
                )

            # ---- pass 1: per-stream sum of squares (needs the whole row) ----
            if FOLD:
                fr = tl.load(
                    fold_res_ptr + t * D_CONST + g_offs[:, None] * H_CONST + h_offs[None, :]
                ).to(tl.float32)
                fb = tl.load(
                    fold_blk_ptr + t * H_CONST + h_offs[None, :]
                ).to(tl.float32)
                if FOLD_INJECTION:
                    fc = tl.load(fold_inj_ptr + t * HC_CONST + g_offs).to(tl.float32)
                    fcc = fc[:, None]
                else:
                    fcc = fr  # dummy: the constexpr prunes the multiply
                yb = _hc_blend(fr, fb, fcc, FOLD_INJECTION)
                if ob == 0:
                    tl.store(
                        x_ptr + t * D_CONST + g_offs[:, None] * H_CONST + h_offs[None, :],
                        yb,
                        mask=live & (ob == 0),
                    )
                x2 = yb.to(tl.float32)
            else:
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
                if FOLD:
                    # Same blend, one stream's K chunk at a time: this program does not read
                    # ``x`` at all (it may not have been written yet), so the prologue's work is
                    # repeated here for the columns it owns.
                    fr2 = tl.load(fold_res_ptr + t * D_CONST + koffs).to(tl.float32)
                    fb2 = tl.load(
                        fold_blk_ptr + t * H_CONST + (koffs - group * H_CONST)
                    ).to(tl.float32)
                    if FOLD_INJECTION:
                        finj = tl.load(fold_inj_ptr + t * HC_CONST + g_offs).to(tl.float32)
                        c2 = tl.sum(tl.where(g_offs == group, finj, 0.0))
                    else:
                        c2 = 0.0
                    xc = _hc_blend(fr2, fb2, c2, FOLD_INJECTION).to(tl.float32)
                else:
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
                if PREFETCH and kb == 0:
                    wv = wv_pf.to(tl.float32)
                else:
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
                lr = _bf16_rne(acc / HC_CONST)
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
        PREFETCH: tl.constexpr = False,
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
            # ---- P2: two-deep stream pipeline (2 tiles in flight, one reduce ahead) ----
            # The four ``wv`` tiles are independent ``[CB, RANK]`` slices.  The original arm
            # issued all four before the first consumption; the production JIT on Ascend950PR
            # rejects that shape with ``ub overflow, requires 2637824 bits while 2031616 bits
            # available`` (4 * 32 KiB bf16 + double-buffered 64 KiB fp32 product), so the
            # shipped schedule holds **two** bf16 tiles: s=0,1 are issued above the loop, s=2 is
            # issued before s=1 is consumed and s=3 before s=2 is consumed.  Every tile is still
            # issued one reduce ahead of its use, peak live is 2 * 32 KiB, and the consumption
            # order and every ``acc +=`` are byte-for-byte unchanged (W-grade).
            if PREFETCH:
                wv0 = tl.load(
                    w_up_ptr + (c_offs + 0 * H_CONST)[:, None] * RANK_CONST + k_offs[None, :])
                wv1 = tl.load(
                    w_up_ptr + (c_offs + 1 * H_CONST)[:, None] * RANK_CONST + k_offs[None, :])
            for s in tl.static_range(HC_CONST):
                row = c_offs + s * H_CONST
                if PREFETCH:
                    if s == 1:
                        wv2 = tl.load(
                            w_up_ptr + (c_offs + 2 * H_CONST)[:, None] * RANK_CONST + k_offs[None, :])
                    if s == 2:
                        wv3 = tl.load(
                            w_up_ptr + (c_offs + 3 * H_CONST)[:, None] * RANK_CONST + k_offs[None, :])
                    if s == 0:
                        wv = wv0.to(tl.float32)
                    elif s == 1:
                        wv = wv1.to(tl.float32)
                    elif s == 2:
                        wv = wv2.to(tl.float32)
                    else:
                        wv = wv3.to(tl.float32)
                else:
                    wv = tl.load(
                        w_up_ptr + row[:, None] * RANK_CONST + k_offs[None, :]
                    ).to(tl.float32)
                g = tl.sum(wv * lr[None, :], axis=1)
                xn_s = tl.load(xn_ptr + t * D_CONST + row).to(tl.float32)
                if NARROW:
                    # upstream: sigmoid(bf16 gemm) * bf16 xn, accumulated in fp32 (no per-element
                    # round of the product), then a fp32 mean over the four streams.
                    #
                    # The gate-logits narrow **must** go through _bf16_rne.  Written the obvious
                    # way (``g.to(tl.bfloat16).to(tl.float32)``) it feeds a transcendental and is
                    # folded away -- measured 2026-12-10: this vector path agreed with the device
                    # operator on 0.6172 of the values at T=1 (iid) / 0.7671 (realish) while the
                    # dot path agreed on 0.9987.  The vector and dot paths are two independent
                    # code paths: fixing the narrow points in one does **not** fix the other, and
                    # each has to be verified on its own (T=1 exercises this one).
                    # The per-element product is *not* narrowed: the vendor's F1F2F3F4 = 1110 has
                    # F4 = 0 (narrowing_search.json, three hold-outs).
                    gb = _bf16_rne(g)
                    acc += tl.sigmoid(gb) * xn_s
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
        xn_ptr,           # [T, D] bf16 out (written only when WRITE_XN)
        T,
        HAS_GATE: tl.constexpr,
        HAS_INJ: tl.constexpr,
        WRITE_XN: tl.constexpr,
        BT_S: tl.constexpr,
        EPS: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
    ):
        """``BT_S`` tokens per program: the per-stream reciprocal RMS, plus injection when T is
        small enough that a per-token pass over ``gate`` (64 KiB) is cheaper than a
        split-K reduction.

        ``WRITE_XN`` (T=1 split-K arm only, 2026-12-11) publishes the bf16 normalised activation
        to ``xn_ptr``.  The vector path publishes it from ``_hc_down_kernel``'s second pass; the
        split-K down kernel does not have a whole row (each program owns a 128-wide K slice), so
        the *stats* pass -- which already computes ``(v * (1+g)) * rstd`` per stream -- is the
        natural producer, and it writes each element exactly once (16 KiB, one row, no
        duplication) instead of the down kernel's 16-row masked tile.  Same expression, same
        bf16 rounding, same store shape as ``_hc_down_kernel``'s ``xn`` (``H_CONST`` wide), so the
        value is the vector path's, byte for byte, whenever ``rstd`` is.
        """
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
            if HAS_GATE or WRITE_XN:
                # bf16 xn, exactly like the two dot paths (N1): the gate dot must see the same
                # operand the down/up projections see, or T=8 would not be the same function as
                # T=1 / T=128.
                g = tl.load(gamma_ptr + s * H_CONST + h).to(tl.float32)
                xn = (v * (1.0 + g)[None, :]) * rstd[:, None]
                xnb = xn.to(tl.bfloat16)
                if WRITE_XN:
                    tl.store(xn_ptr + toff[:, None] * D_CONST + (s * H_CONST + h)[None, :],
                             xnb, mask=tmask[:, None])
                if HAS_GATE:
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
                lr = _bf16_rne(acc / HC_CONST)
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
                gate = tl.sigmoid(_bf16_rne(g))
                xn = _bf16_rne((xv * (1.0 + gv)[None, :]) * rs[:, None])
                out += gate * xn
            else:
                gate = tl.sigmoid(g)
                xn = ((xv * (1.0 + gv)[None, :]) * rs[:, None])
                out += gate * xn
        out = out / HC_CONST
        tl.store(out_ptr + toff[:, None] * H_CONST + c[None, :], out.to(tl.bfloat16),
                 mask=tmask[:, None])


    @triton.jit
    def _hc_up_dot_resident_kernel(
        x_ptr,            # [T, D] bf16
        w_up_ptr,         # [D, RANK] bf16
        gamma_ptr,        # [D] fp32
        rstd_ptr,         # [T, HC] fp32
        lr_ptr,           # [T, RANK] bf16  (KS == 1 only, see _up_resident_config)
        out_ptr,          # [T, H] bf16
        T,
        n_cb: tl.constexpr,
        L: tl.constexpr,
        BT0: tl.constexpr,
        CB: tl.constexpr,
        NARROW: tl.constexpr,
        D_CONST: tl.constexpr,
        H_CONST: tl.constexpr,
        HC_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
    ):
        """``_hc_up_dot_kernel`` with the up weight hoisted out of the token loop.

        Same operator, **same four streams in the same order**, same narrowing points and the
        same ``(out / HC) -> bf16`` epilogue -- only the loop nesting changes, so the result is
        bit-identical (proved by ``.work/qwen4/design/raw/p0c_selftest.py``).  A program is
        ``(group, cb)``: it loads its four ``[CB, RANK]`` weight tiles **once** into the
        loop-invariant prologue, then walks ``L`` token blocks of ``BT0`` rows.  ``wv`` traffic
        drops from one copy per token block to one copy per group, which is what takes T=3840's
        GM->L1 from 270.3 MB to 154.1 MB (216.8 us vs 282.6 us same-process).

        Cost of the hoist: four ``[CB, RANK]`` bf16 tiles stay live.  They land in ``cbuf``
        (L1), not UB: at ``BT0=64/CB=64`` bishengir reports 320 KiB of the 512 KiB cbuf
        (checked by the compiler, hard error above it -- ``CB=128`` does not build) and 64 KiB
        of UB for the four fp32 ``[BT0, CB]`` vector tiles.  Keeping the four tiles live is also
        why ``BT0`` is 64 and not 128: 128 doubles both the cbuf ``lr`` tile and the UB tiles.
        """
        pid = tl.program_id(0)
        grp = pid // n_cb
        cb = pid % n_cb
        c = cb * CB + tl.arange(0, CB)
        k = tl.arange(0, RANK_CONST)
        # Loop-invariant: the four [CB, RANK] stream slabs this program owns.  Read once.
        wv0 = tl.load(w_up_ptr + (c + 0 * H_CONST)[:, None] * RANK_CONST + k[None, :])
        wv1 = tl.load(w_up_ptr + (c + 1 * H_CONST)[:, None] * RANK_CONST + k[None, :])
        wv2 = tl.load(w_up_ptr + (c + 2 * H_CONST)[:, None] * RANK_CONST + k[None, :])
        wv3 = tl.load(w_up_ptr + (c + 3 * H_CONST)[:, None] * RANK_CONST + k[None, :])
        for lb in range(L):
            toff = (grp * L + lb) * BT0 + tl.arange(0, BT0)
            tmask = toff < T      # the last group's padding blocks are masked, not skipped
            lr = tl.load(lr_ptr + toff[:, None] * RANK_CONST + k[None, :],
                         mask=tmask[:, None], other=0.0)
            out = tl.zeros([BT0, CB], dtype=tl.float32)
            for s in tl.static_range(HC_CONST):
                if s == 0:
                    wv = wv0
                elif s == 1:
                    wv = wv1
                elif s == 2:
                    wv = wv2
                else:
                    wv = wv3
                row = c + s * H_CONST
                g = tl.dot(lr, tl.trans(wv))
                xv = tl.load(x_ptr + toff[:, None] * D_CONST + row[None, :],
                             mask=tmask[:, None], other=0.0).to(tl.float32)
                gv = tl.load(gamma_ptr + row).to(tl.float32)
                rs = tl.load(rstd_ptr + toff * HC_CONST + s, mask=tmask, other=0.0)
                if NARROW:
                    gate = tl.sigmoid(_bf16_rne(g))
                    xn = _bf16_rne((xv * (1.0 + gv)[None, :]) * rs[:, None])
                    out += gate * xn
                else:
                    gate = tl.sigmoid(g)
                    xn = ((xv * (1.0 + gv)[None, :]) * rs[:, None])
                    out += gate * xn
            out = out / HC_CONST
            tl.store(out_ptr + toff[:, None] * H_CONST + c[None, :], out.to(tl.bfloat16),
                     mask=tmask[:, None])


    @triton.jit
    def _hc_splitk_reduce_kernel(
        part_ptr,         # [KS, T, RANK] fp32 partial sums
        lr_ptr,           # [T, RANK] bf16 out: silu(bf16(sum / hc))
        T,
        KS: tl.constexpr,
        BT: tl.constexpr,
        NARROW: tl.constexpr,
        HC_CONST: tl.constexpr,
        RANK_CONST: tl.constexpr,
    ):
        """Split-K reduction for the **T=1** arm: ``part[KS] -> lr``, one kernel, one row.

        The ``2 <= t < 128`` dot path does this inside ``_hc_up_dot_kernel``'s prologue.  At T=1
        that is not viable: the up kernel is the *vector* one (``n_cb`` channel blocks, grid 64
        for the split-K arm) and every program would re-read the whole ``part`` to reduce the
        same 64 partials -- 64 x 64 KiB = 4 MiB of pure duplication, i.e. exactly the cost the
        arm exists to remove.  So the reduction gets its own launch: payload 64 KiB in, 512 B out.

        The epilogue is the vector down kernel's, not the dot path's: ``_bf16_rne(acc / hc)``
        before ``silu`` (``_hc_down_kernel``'s narrowing point), so at T=1 the only arithmetic
        difference against the incumbent is the **order** of the 8192-deep fp32 accumulation
        (4 x 2048 chunk trees vs. 64 x 128 partials plus a 64-term sum), never an extra or a
        missing rounding.  ``docs/topics/hc_chain.md`` §6 is the ULP table (original ``docs/design/hc_t1_splitk_20261211.md`` §3, 已归档).
        """
        pid = tl.program_id(0)
        k = tl.arange(0, RANK_CONST)
        toff = pid * BT + tl.arange(0, BT)
        tmask = toff < T
        acc = tl.zeros([BT, RANK_CONST], dtype=tl.float32)
        for ks in tl.static_range(KS):
            acc += tl.load(part_ptr + ks * T * RANK_CONST + toff[:, None] * RANK_CONST
                           + k[None, :], mask=tmask[:, None], other=0.0)
        if NARROW:
            lr = _bf16_rne(acc / HC_CONST)
            lr = (lr * tl.sigmoid(lr)).to(tl.bfloat16)
        else:
            lr = acc / HC_CONST
            lr = (lr * tl.sigmoid(lr)).to(tl.bfloat16)
        tl.store(lr_ptr + toff[:, None] * RANK_CONST + k[None, :], lr, mask=tmask[:, None])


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


def _down_tiers(t: int, bm: int, ks: int) -> Optional[Tuple[Tuple[int, int, int], ...]]:
    """``((row_off, rows, BM), ...)`` for the down projection, or ``None`` = one launch (R45).

    The rule is generic in ``t`` and has no shape baked into it: a *full wave* is
    ``_DOWN_WAVE_CORES * 96 = 2688`` rows, the largest grid that does not start a second wave.

    * ``t < 2688`` (or the escape ``TILEINFER_QWEN4_DOWN_TIERED=0``, or a ``BM`` other than 96,
      or the split-K shape): ``None`` -- the caller keeps its single launch, byte-identically.
    * ``t >= 2688``: one ``BM=96`` launch covering ``k * 2688`` rows (``k = t // 2688``), i.e.
      exactly ``k`` full waves, then a ``BM=64`` launch for the ``r = t - k*2688`` remainder.
      ``r == 0`` collapses to the single ``BM=96`` launch, so the boundary (``t == 2688``) is
      the old launch and not a special case.

    The tail is a *view*: rows are not reordered, re-tiled or re-accumulated.  Each launch sees
    ``T = rows`` and ``toff = 0 .. rows-1``, which is the same per-row K loop the single launch
    runs, so the outputs are bit-identical (measured on 10 shapes incl. 2688/2689 boundaries).

    ``BM=64`` for the tail is measured, not stylistic: at 50% of a wave the block time of 64 is
    ~2/3 of 96's, while 48 and 80 pay the cube's non-32-aligned M fractal penalty.  Order is
    96-then-64; a leading wave of 80 costs 356.7 us at T=3840.

    The tail must fit **one** wave or the split loses: a remainder ``r > 28*64 = 1792`` needs two
    ``BM=64`` waves (28 blocks + the stragglers), while the single launch covers those same rows
    in ``ceil(r/96) <= 28`` blocks of one wave.  In that band (``r`` in 1793..2687) the plan is
    therefore ``None`` -- tiering can only ever trade a *partial* wave for a full one, never a
    partial wave for two.
    """
    if not _ENV_DOWN_TIERED or ks != 1 or bm != _DOWN_TIER_BM or t < _DOWN_TIER_FULL:
        return None
    k, r = divmod(t, _DOWN_TIER_FULL)
    tiers = [(0, k * _DOWN_TIER_FULL, _DOWN_TIER_BM)]
    if r:
        if -(-r // _DOWN_TIER_TAIL_BM) > _DOWN_WAVE_CORES:
            return None  # the 64 tail would need two waves; the single launch needs one
        tiers.append((k * _DOWN_TIER_FULL, r, _DOWN_TIER_TAIL_BM))
    return tuple(tiers)


#: Resident-weight up kernel (P0c): the token block it walks and the group count it aims for.
#: ``BT0=64`` keeps ``lr`` at 32 KiB and the four fp32 ``[BT0, CB]`` tiles at 64 KiB of UB;
#: ``_UP_RES_GROUPS=3`` is the measured optimum at T=3840 (3 groups x 32 channel blocks = 96
#: programs, L=20 slots each, 3.4 waves of 28 cores): 216.8 us / 154.1 MB against 227.8 us /
#: 170.9 MB at 7 groups and 220.5 us at 5, all same-process, and 211.7 us in the prototype's
#: 12-group table.  Fewer groups means fewer ``wv`` re-reads, and 96 programs still hide the
#: token stream; one group (grid 32) falls off a cliff at 260.6 us.
_UP_RES_BT0 = 64
_UP_RES_GROUPS = 3


def _up_resident_config(t: int) -> Tuple[int, int, int]:
    """``(n_groups, L, BT0)`` for ``_hc_up_dot_resident_kernel`` at ``t`` tokens.

    ``L`` targets ``_UP_RES_GROUPS`` groups and ``n_groups`` is then the *smallest* count that
    still covers every token block, so the padded slots of the last group never exceed one
    group's worth of work.  At T=3840 (60 blocks of 64): ``L=20``, ``n_groups=3``,
    ``grid = 3 * 32 = 96`` -- the gated point.  T=2689 gives ``L=15``, T=2048 ``L=11``,
    T=1536 ``L=8``; all three keep ``n_groups=3``.  Below the band the caller keeps the old
    kernel (``_UP_RESIDENT_MIN_T``), so ``t < 1536`` never reaches this configuration.

    No shape can index out of range: the walk stops at ``grp * L + l == n_groups * L`` slots and
    every slot masks its rows with ``toff < t`` (the same mask the old kernel uses), so the tail
    block of the last group is a masked store, not a different code path.  The resident kernel
    is the ``KS == 1`` shape only, which the caller guarantees (``_dot_config`` sets ``KS=1``
    for every ``t >= 128``).
    """
    nblocks = -(-t // _UP_RES_BT0)
    l_blocks = -(-nblocks // _UP_RES_GROUPS)
    n_groups = -(-nblocks // l_blocks)
    return n_groups, l_blocks, _UP_RES_BT0


def _launch_dot(x, down, up, gamma, rstd, lr, part, h_out, inj, gate_w, t, eps, has_gate,
                narrow, rstd_ready=False):
    """The tl.dot path's two/three launches.  ``rstd_ready`` (P7 stage 2) means ``rstd`` was
    already written by the combine kernel that produced ``x``, so the stats kernel (and its
    62.9 MB re-read) is skipped entirely."""
    bm, bk, ks, bt, cb, n_cb = _dot_config(t)
    n_m = -(-t // bm)
    n_mb = -(-t // bt)
    gate_for_stats = has_gate and ks > 1
    bt_s = 1 if gate_for_stats else 8
    if rstd_ready:
        # Reachable for ``stats_is_rstd_only`` (rstd is the only output) -- the caller owns that
        # decision.
        _COUNTERS["stats_kernel_skipped"] += 1
    else:
        _hc_stats_kernel[(-(-t // bt_s),)](
            x, gamma, (gate_w if gate_for_stats else down), rstd, inj, x, t,
            HAS_GATE=gate_for_stats, HAS_INJ=gate_for_stats, WRITE_XN=False, BT_S=bt_s,
            EPS=float(eps), D_CONST=D, H_CONST=H, HC_CONST=HC,
        )
        _COUNTERS["stats_kernel_calls"] += 1
    # R45: tiered down launch.  ``tiers`` is ``None`` for every shape that keeps the old single
    # launch (all ``t < 2688``, the split-K shapes, and the ``TILEINFER_QWEN4_DOWN_TIERED=0``
    # escape); when it is not ``None`` the same kernel is launched once per row tier on views of
    # ``x``/``rstd``/``lr``/``inj``, so the operator's semantics -- and every bit -- are the
    # single launch's.  The up kernel below reads the whole ``lr`` either way.
    tiers = _down_tiers(t, bm, ks)
    down_gate = has_gate and ks == 1
    if tiers is None:
        _hc_down_dot_kernel[(n_m * ks,)](
            x, down, gamma, rstd, lr, (part if ks > 1 else lr), inj, gate_w, t,
            KS=ks, BM=bm, BK=bk, HAS_GATE=down_gate, NARROW=narrow, EPS=float(eps),
            D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
        )
        _record_down_launch(t, bm, n_m * ks, False)
    else:
        for off, rows, tier_bm in tiers:
            blocks = -(-rows // tier_bm)
            _hc_down_dot_kernel[(blocks,)](
                x[off:off + rows], down, gamma, rstd[off:off + rows], lr[off:off + rows],
                lr, inj[off:off + rows], gate_w, rows,
                KS=1, BM=tier_bm, BK=bk, HAS_GATE=down_gate, NARROW=narrow, EPS=float(eps),
                D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
            )
            # ``len(tiers) == 1`` (remainder zero: 2688, 5376, ...) is the pre-R45 launch with a
            # different code path, not a split -- counting it as tiered would make
            # ``down_tiered_calls`` unable to answer "did this call actually save a wave" (R47 §8).
            _record_down_launch(rows, tier_bm, blocks, len(tiers) > 1)
        if len(tiers) > 1:
            _COUNTERS["down_tiered_calls"] += 1
            _COUNTERS["down_tier_launches"] += len(tiers)
    if _ENV_UP_RESIDENT and t >= _UP_RESIDENT_MIN_T and ks == 1:
        # P0c (off unless TILEINFER_QWEN4_HC_UP_RESIDENT=1): same operator, with the four
        # up-weight slabs hoisted out of the token loop.  Bit-identical, 0.767x at T=3840,
        # 0.881x at T=1536 -- below ``_UP_RESIDENT_MIN_T`` the old kernel stays, because the
        # wv re-reads are per group and no longer amortise there.
        n_groups, l_blocks, bt0 = _up_resident_config(t)
        _hc_up_dot_resident_kernel[(n_groups * n_cb,)](
            x, up, gamma, rstd, lr, h_out, t,
            n_cb=n_cb, L=l_blocks, BT0=bt0, CB=cb, NARROW=narrow,
            D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
        )
    else:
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


def _hc_mix_tl_dispatch(x, down, up, gamma, eps, gate, has_gate, narrow, out,
                        injection, t):
    """The ``TILEINFER_QWEN4_HC_TL=1`` path: **one fused TileLang kernel**, three grid barriers.

    Contract-compatible with the Triton path, not bit-compatible with it:

    * same inputs (``x [T,8192] bf16``, ``down [256,8192]``, ``up [8192,256]``, ``gamma`` fp32,
      optional ``gate [4,8192]``), same ``(mixed [T,H] bf16, injection [T,HC] bf16 | None)``;
    * ``out`` / ``injection`` are written into when the caller supplies them, exactly like the
      Triton path, so a caller that reuses buffers keeps working;
    * ``rstd`` is **ignored**: it is internal to the fused kernel (it computes it itself, one
      launch either way), so the P7 hint channel has nothing to retire here.  The value it
      computes is returned by ``hc_mix_tl.hc_mix_tl(..., rstd_out=...)`` for callers that need
      the third output.
    * ``T`` is a runtime dimension of the kernel: no new compile per prompt length.

    Imported lazily so that ``hc_mix`` keeps importing (and the Triton path keeps running) on a
    box without tilelang.
    """
    from . import hc_mix_tl as _tl

    if not _tl.available():
        raise RuntimeError(
            f"TILEINFER_QWEN4_HC_TL=1 but tilelang is not importable: {_tl.unavailable_reason()}")
    _COUNTERS["tl_calls"] += 1
    mixed, inj = _tl.hc_mix_tl(x, down, up, gamma, eps, gate, out=out, narrow=narrow)
    if not has_gate:
        return mixed, None
    if injection is not None:
        injection.copy_(inj)
        inj = injection
    return mixed, inj


def _hc_mix_t1_splitk(x, down, up, gamma, rstd, gate_w, has_gate, narrow, out, injection,
                      h_out, lr, eps, t, n_cb, cb):
    """The T=1 split-K arm (``TILEINFER_QWEN4_HC_T1_SPLITK`` bit 0): **four** launches.

    ``stats -> down(dot, KS=64) -> reduce -> up(vector)``, against the incumbent's two
    (``down(vector) -> up``).  What each launch owns, and why it cannot be merged at T=1:

    ``stats``   ``_hc_stats_kernel``, grid 1: ``rstd`` (the vector path computes it inside the
                down kernel's pass 1, which needs a whole row -- a 128-wide K slice does not have
                one) plus the injection, because ``down_gate = has_gate and ks == 1`` is False at
                KS=64 and the gate dot must happen exactly once.  It also publishes ``xn``
                (``WRITE_XN``), which is the input the vector up kernel consumes.
    ``down``    ``_hc_down_dot_kernel``, grid 64 (``KS=64``): each program loads a 128-wide K
                slice of γ, x and the weight block, so γ/gate/x are read once instead of 32
                times, and 64 of the 56 AIV cores are occupied (0.57 -> 1.14 waves).  The fp32
                partials go to ``part[KS, 1, RANK]`` (64 KiB).
    ``reduce``  ``_hc_splitk_reduce_kernel``, grid 1: 64 partials -> ``lr`` bf16 (512 B).
    ``up``      the incumbent ``_hc_up_kernel`` with ``n_cb = 64``: same bytes, twice the grid,
                bitwise identical (no reduction changes when the channel split changes).

    The bytes are in ``docs/topics/hc_chain.md`` §6 (original ``docs/design/hc_t1_splitk_20261211.md`` §2, 已归档): issued 12,632,712 -> 8,995,416
    (-28.8 %).  The *time* the two extra launches cost is the open question, not the bytes --
    that is what the pre-registered A/B measures.  Nothing here touches ``t >= 2``.

    Numerics: ``xn``/``injection`` are the incumbent's expressions on the incumbent's operands;
    ``lr`` and therefore ``out`` differ only in the **order** of the 8192-deep fp32 accumulation.
    """
    bm, bk, ks = _T1_BM, _T1_BK, _T1_KS
    bt_s = 1                                      # T=1: one row per program either way
    gate_for_stats = has_gate
    if rstd is None:
        rstd = torch.empty((t, HC), dtype=torch.float32, device=x.device)
    xn = torch.empty((t, D), dtype=x.dtype, device=x.device)
    _hc_stats_kernel[(t,)](                       # grid = ceil(T / BT_S) = 1
        x, gamma, (gate_w if has_gate else down), rstd, (injection if has_gate else down), xn, t,
        HAS_GATE=gate_for_stats, HAS_INJ=has_gate, WRITE_XN=True, BT_S=bt_s,
        EPS=float(eps), D_CONST=D, H_CONST=H, HC_CONST=HC,
    )
    _COUNTERS["stats_kernel_calls"] += 1
    part = torch.empty((ks, t, RANK), dtype=torch.float32, device=x.device)
    _hc_down_dot_kernel[(ks,)](
        x, down, gamma, rstd, lr, part, (injection if has_gate else down),
        (gate_w if has_gate else down), t,
        KS=ks, BM=bm, BK=bk, HAS_GATE=False, NARROW=narrow, EPS=float(eps),
        D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
    )
    _record_down_launch(t, bm, ks, False)
    _hc_splitk_reduce_kernel[(t,)](               # grid = ceil(T / BT) = 1
        part, lr, t, KS=ks, BT=1, NARROW=narrow, HC_CONST=HC, RANK_CONST=RANK,
    )
    _hc_up_kernel[(t * n_cb,)](                   # grid = 1 * 64
        xn, up, lr, h_out, t,
        n_cb=n_cb, BT=1, CB=cb, D_CONST=D, H_CONST=H, HC_CONST=HC, RANK_CONST=RANK,
        NARROW=narrow,
    )
    _COUNTERS["t1_splitk_calls"] += 1
    return h_out, (injection if has_gate else None)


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
    narrow: bool = True,
    rstd: Optional[torch.Tensor] = None,
    fold: Optional[dict] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Fused ``HC.mix``: ``(mixed [T,H] bf16, injection [T,HC] bf16 or None)``.

    ``x`` is the flat ``[T, 8192]`` activation (the ACLNN operator wants ``[1,T,8192]``; the
    adapter does the unsqueeze).  ``down`` is ``[256, 8192]``, ``up`` is ``[8192, 256]``,
    ``gamma`` is fp32 ``[8192]``, ``gate`` (when given) is ``[4, 8192]``.

    ``rstd`` (P7 stage 2, optional) is a caller-supplied fp32 ``[T, HC]`` reciprocal-RMS written
    by the *combine* kernel that produced ``x``.  It is used **only** when
    :func:`stats_is_rstd_only` says the stats kernel would have produced nothing else, and only
    after a shape/dtype/stride check; anything unexpected is counted
    (``rstd_hint_rejected``) and the kernel recomputes it -- this operator is never allowed to be
    wrong because of a hint.

    ``fold`` (the "L1" epilogue fold, optional) is the bridge's deferred-combine descriptor --
    ``{"out", "residual", "block_output", "injection"}`` from
    ``hc_combine.take_pending``.  Its presence means ``x`` is **unwritten** and this call owes
    it the combined row; only ``T == 1`` is legal (the vector kernel is the one whose pass 1
    already owns a whole row, and the one whose ``rstd`` comes from that same row instead of
    from the stats kernel).  A descriptor that fails any check **raises**: there is no unfused
    fallback here, because ``x`` has no value to fall back to (the bridge materialises before
    calling when it is not going to hand the descriptor over).
    """
    if not _TRITON_AVAILABLE:
        raise RuntimeError(f"triton is not available: {_TRITON_ERROR}")
    if x.ndim != 2 or x.shape[-1] != D:
        raise ValueError(f"x must be [T, {D}], got {tuple(x.shape)}")
    t = int(x.shape[0])
    if t <= 0:
        raise ValueError("T must be positive")

    # P9 trigger-rate denominator: every ``hc_mix`` entry with the prefetch switch armed, no
    # matter which carrier / tiling this call ends up on.  ``down_applied`` / ``up_applied``
    # below are the *fired* half; ``calls > 0 and applied == 0`` is a visible "armed, never
    # fired" (the no-card failure mode is a structural gate, and that is counted separately).
    if _ENV_HC_PREFETCH:
        _COUNTERS["hc_prefetch_calls"] += 1

    if fold is not None:
        _check_fold(fold, x, t)
        _COUNTERS["fold_calls"] += 1

    x = x.contiguous()
    down = down.contiguous()
    up = up.contiguous()
    gamma = gamma.to(torch.float32).contiguous()
    has_gate = gate is not None
    gate_w = gate.contiguous() if has_gate else down  # dummy pointer, never read

    if _ENV_HC_TL:  # 2026-12-11: the TileLang port, opt-in (default off)
        from . import hc_mix_tl as _tl

        # T=1 must stay on the Triton vector path below (``if t >= 2`` selects the dot path):
        # ``hc_mix_tl`` reproduces the *dot* path's arithmetic, while the per-token vector path
        # reduces the 8192-deep contraction with ``tl.sum`` instead of a cube MMA.  Different
        # tree, different bits, so T=1 cannot be honoured there by construction.  The carve-out
        # is ``hc_mix_tl.MIN_T``; what it costs and how it is retired is written down in
        # ``docs/topics/hc_chain.md`` §10 (original ``docs/design/hc_mix_tl_rewrite_20261211.md`` §5.2, 已归档) and registry §2.16.
        if t >= _tl.MIN_T:
            return _hc_mix_tl_dispatch(x, down, up, gamma, eps, gate, has_gate, narrow, out,
                                       injection, t)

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
        rstd_only = stats_is_rstd_only(t, has_gate)
        rstd_ok = bool(
            rstd is not None
            and rstd.dtype is torch.float32
            and rstd.device == x.device
            and tuple(rstd.shape) == (t, HC)
            and rstd.stride(0) == HC
            and rstd.stride(1) == 1
        )
        skip_stats = bool(rstd_ok and rstd_only)
        if rstd is not None:
            if skip_stats:
                _COUNTERS["rstd_hints"] += 1
            else:
                _COUNTERS["rstd_hint_rejected"] += 1
        if not skip_stats:
            rstd = torch.empty((t, HC), dtype=torch.float32, device=x.device)
        part = (torch.empty((ks, t, RANK), dtype=torch.float32, device=x.device)
                if ks > 1 else lr)
        # N2: no ``xn`` buffer on this path.  The kernel re-derives the normalised activation
        # from ``x``/``gamma``/``rstd`` per tile; allocating it was 63 MB at T=3840 that no
        # kernel argument ever read.
        _launch_dot(x, down, up, gamma, rstd, lr, part, h_out, inj, gate_w, t, eps,
                    has_gate, narrow, rstd_ready=skip_stats)
        return h_out, (inj if has_gate else None)

    # ---- T=1 tiling arm (2026-12-11, ``TILEINFER_QWEN4_HC_T1_SPLITK``) ------------------
    # ``t1_arm`` is 0 unless the switch is set *and* this call may use it.  A fold descriptor
    # pins the call to the vector path: ``_hc_down_dot_kernel`` has no folded prologue, so taking
    # the split-K arm would leave ``x`` unwritten.  The two changes remove the same γ/gate/x
    # re-reads (design doc §4), so the passthrough is counted and the arms never double-count.
    t1_arm = _resolve_t1_arm()  # A/B arm > frozen env value; ``None`` means the frozen value
    if t1_arm and fold is not None:
        _COUNTERS["t1_splitk_fold_passthrough"] += 1
        t1_arm = 0
    num_programs = _resolve_num_programs(num_programs)  # A/B arm > frozen env > argument
    n_out, n_tok, bt, rb, bk, n_cb, cb, bt_up = pick_blocks(t, num_programs)
    if t1_arm & T1_SPLITK_UP:
        # Bitwise by construction: the up kernel's per-element value (a 256-deep tl.sum per
        # output row) does not depend on how many channel blocks the grid has, and every
        # ``w_up`` element is already read exactly once at any ``n_cb``.  Only the grid moves:
        # 32 -> 64 (0.57 -> 1.14 waves of the 56 AIV cores).
        n_cb, cb = _T1_UP_NCB, H // _T1_UP_NCB
    # P1/P2 (``TILEINFER_QWEN4_HC_PREFETCH``).  Structural gate first (import time), then the
    # operand gate for this call.  A split-K arm is a *different* down kernel and its up launch
    # has a different grid, so the prefetch arm refuses to ride along: mixing two unmeasured
    # reorderings would make the A/B unattributable.  Counted, never silent.
    pf_bits = _prefetch_bits_for_call(down, up)
    if pf_bits and t1_arm:
        _record_prefetch_reject(_pf.T1_SPLITK_ARM)
        pf_bits = 0
    if t1_arm & T1_SPLITK_DOWN:
        h_out, inj = _hc_mix_t1_splitk(x, down, up, gamma, rstd, gate_w, has_gate, narrow, out,
                                       injection, h_out, lr, eps, t, n_cb, cb)
        if t1_arm & T1_SPLITK_UP:
            _COUNTERS["t1_splitk_up_calls"] += 1
        return h_out, inj

    # T=1 keeps the per-token vector path, which has to publish the normalised activation for
    # its second kernel; this is the only place ``xn`` is allocated.
    xn = torch.empty((t, D), dtype=torch.bfloat16, device=x.device)

    if fold is None:
        # ``x`` already holds the combined row: the standalone combine kernel wrote it, and the
        # three extra pointers are dummies the constexpr never reads (byte-identical to before).
        f_res, f_blk, f_inj = x, x, x
        has_f_inj = False
    else:
        f_res = fold["residual"]
        f_blk = fold["block_output"]
        f_inj = fold["injection"] if fold["injection"] is not None else x
        has_f_inj = fold["injection"] is not None

    down_kwargs = dict(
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
        FOLD=(fold is not None),
        FOLD_INJECTION=has_f_inj,
    )
    if pf_bits & _PREFETCH_DOWN:
        # Only the on-arm adds the kwarg.  With the switch off this dict is exactly the one a
        # pre-change process dispatches (``tests/test_qwen4_hc_prefetch.py`` pins it) -- the
        # kernel's default ``PREFETCH=False`` never needs to be sent over the wire.
        down_kwargs["PREFETCH"] = True
    _hc_down_kernel[(n_tok * n_out,)](
        x,
        down,
        gamma,
        lr,
        xn,
        inj,
        gate_w,
        f_res,
        f_blk,
        f_inj,
        t,
        **down_kwargs,
    )
    if pf_bits & _PREFETCH_DOWN:
        _COUNTERS["hc_prefetch_down_applied"] += 1
    if fold is not None:
        # P9: the launch site, after the call returned -- the mix-side half of the trigger rate
        # (``fold_calls`` on the combine side counts what was *asked* for).
        _COUNTERS["fold_fired"] += 1
    up_kwargs = dict(
        n_cb=n_cb,
        BT=bt_up,
        CB=cb,
        D_CONST=D,
        H_CONST=H,
        HC_CONST=HC,
        RANK_CONST=RANK,
        NARROW=narrow,
    )
    if pf_bits & _PREFETCH_UP:
        # The 4-deep shape does not fit the production UB (JIT ``ub overflow``); the kernel's
        # PREFETCH path is the 2-deep pipeline, one reduce ahead, peak 2 bf16 tiles.
        up_kwargs["PREFETCH"] = True
    _hc_up_kernel[(max(1, -(-t // bt_up)) * n_cb,)](
        xn,
        up,
        lr,
        h_out,
        t,
        **up_kwargs,
    )
    if pf_bits & _PREFETCH_UP:
        _COUNTERS["hc_prefetch_up_applied"] += 1
    if t1_arm & T1_SPLITK_UP:
        _COUNTERS["t1_splitk_up_calls"] += 1
    return h_out, (inj if has_gate else None)


def _resolve_prefetch_structure() -> dict:
    """Import-time **fail-closed** gate for P1/P2 (see ``hc_prefetch``).

    Reads the *live* source of the two kernels it is about to reorder.  Any drift returns a
    reason; the corresponding bit is then masked out of every call and the reason is counted.
    This is deliberately not a comment-marker scheme: the checks are about the load statements
    themselves and the ``s`` chain that consumes them.
    """
    struct = {"down": _pf.TRITON_UNAVAILABLE, "up": _pf.TRITON_UNAVAILABLE}
    if not _TRITON_AVAILABLE:
        return struct
    try:
        dsrc = inspect.getsource(_hc_down_kernel.fn)
        usrc = inspect.getsource(_hc_up_kernel.fn)
    except (OSError, TypeError):  # pragma: no cover - a frozen/zip import has no source
        struct["down"] = struct["up"] = _pf.SOURCE_UNAVAILABLE
        return struct
    struct["down"] = _pf.check_down_source(dsrc, _hc_down_kernel.fn.__name__)
    # The four explicit tiles are written for ``HC == 4``; a different stream count would leave
    # the constexpr loop consuming tiles that were never loaded.
    if HC != 4:
        struct["up"] = _pf.UP_SEGMENTS
    else:
        struct["up"] = _pf.check_up_source(usrc, _hc_up_kernel.fn.__name__)
    return struct


def _mask_prefetch_bits(requested: int, struct: dict):
    """``(effective_bits, rejection_reasons)``: the import-time fail-closed mask.

    Pure, so the counter-examples can be exercised without a device or a re-import.
    """
    bits, reasons = 0, []
    for half, bit in (("down", _PREFETCH_DOWN), ("up", _PREFETCH_UP)):
        if not (requested & bit):
            continue
        why = struct.get(half)
        if why:
            reasons.append(why)
        else:
            bits |= bit
    return bits, reasons


_PREFETCH_STRUCT: dict = _resolve_prefetch_structure()
_PREFETCH_STRUCT_BITS, _PREFETCH_MASK_REASONS = _mask_prefetch_bits(
    _ENV_HC_PREFETCH, _PREFETCH_STRUCT)
for _why in _PREFETCH_MASK_REASONS:
    _record_prefetch_reject(_why)
if _PREFETCH_MASK_REASONS:
    _log.warning(
        "TILEINFER_QWEN4_HC_PREFETCH=%d asked for a half the kernel source no longer matches "
        "(%s); effective bits 0b%s -- that half stays on the incumbent load order",
        _ENV_HC_PREFETCH, ", ".join(_PREFETCH_MASK_REASONS),
        format(_PREFETCH_STRUCT_BITS, "b"))


__all__ = [
    "available",
    "unavailable_reason",
    "hc_mix",
    "stats_is_rstd_only",
    "metrics",
    "reset_counters",
    "pick_blocks",
    "HC",
    "H",
    "RANK",
    "D",
]
