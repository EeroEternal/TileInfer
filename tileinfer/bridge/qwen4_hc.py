"""Qwen4 ``HC.mix`` bridge: replace ``AscendTextGatedResidual.mix`` with our fused operator.

The layer contract
------------------
``hc_fused.AscendTextGatedResidual.mix(hidden_states)`` returns a **3-tuple**
``(hidden_states, mixed, injection)`` where the first element is the argument itself (a handle,
not a new tensor), ``mixed`` is ``[T, H]`` bf16 and ``injection`` is ``[T, hc]`` bf16 (it is
``None`` when the module has ``use_combine=False``; there is exactly one such module, the
final mixer).  ``injection`` is a *weight*, not a logit: ``combine_final`` multiplies the block
output by it.  We must reproduce that contract exactly, including the handle identity.

Why an opaque custom op and not a plain python wrapper
-----------------------------------------------------
``HC_COMBINE_RETRACTION.md`` experiment 1: replacing ``combine_final`` with a python function
broke the decode graph (``torch._dynamo.exc.Unsupported: Unsupported method call``).  So the
Triton launcher is hidden behind ``torch.library.custom_op`` + ``register_fake`` +
``torch.compiler.allow_in_graph``: dynamo sees one node and never traces into the launcher, and
the capture-time branch (``torch.npu.is_current_stream_capturing()``) is evaluated when the op
really runs, not when it is traced.

Three switches, all fail-closed to the saved original method
-----------------------------------------------------------
======================================  ====================================================
``TILEINFER_DISABLE_QWEN4_HC_MIX=1``    the hook is skipped by ``compat_hooks``; the class is
                                        never touched
``TILEINFER_QWEN4_HC_MIX_MODE=vendor``  the method is replaced, but every call returns
                                        ``orig(self, x)``
``TILEINFER_QWEN4_HC_MIX_MODE=auto``    **opt-in**: dispatch on ``T <= T_MAX or T >= T_MIN``
``TILEINFER_QWEN4_HC_MIX_MODE=decode``  **opt-in**: dispatch on ``T <= T_MAX`` only, with **no
                                        upper band** (``t_min`` reports ``null``).  This is the
                                        measured-best shape (``T_MAX=16``): prefill -- 54 calls per
                                        request at ``T=8192`` -- goes back to the vendor, decode
                                        stays ours.  It exists because the only previous way to
                                        express "no upper band" was ``T_MIN=1000000000``, and that
                                        magic number produced a false green on 2026-12-10 (arm
                                        H1d: five metrics all zero, zero kernel calls).
``TILEINFER_QWEN4_HC_MIX_MODE=vendor``  **the shipped default since 2026-12-10**: the method is
                                        replaced, but every call returns ``orig(self, x)``.
                                        The seam is off until someone opts in, because neither
                                        arithmetic口径 proved bit-comparable to the device
                                        operator (``docs/notes/hc_mix_bitwise_fix_20261210.md``).
``TILEINFER_QWEN4_HC_MIX_NARROW=0``      measurement arm only: fp32 accumulators for **every**
                                        t, i.e. the pre-2026-12-10口径.  Default is ``1``
                                        (the vendor's five bf16 narrowing points) because the
                                        end-to-end campaign showed the fp32 arm is not
                                        bit-comparable; see ``narrow_for`` below.
======================================  ====================================================

The band defaults are **derived**, not chosen: see ``raw/P1_sweep_T.json`` (the 18-point sweep)
and the ``T_MAX``/``T_MIN`` rules in the design §5.3.  ``[T_MAX+1, T_MIN-1]`` is the *loss*
region, not an unmeasured one: the sweep measured 24, 32, 48, 64, 96, 128, 192, 256 and 512
there and only T=24 is (marginally) above 1.0× vendor, so the whole region stays with the
vendor (``docs/design/textgated_residual.md`` §7.5).  The gaps *between* those points
(17-23, 25-31, ... , 513-1023) are unmeasured and are never served either.

Layering: this module is L5 (``bridge/``) - it is the only place allowed to import
vllm-ascend, and it imports nothing from it at module import time (the import happens inside
``install()`` so that a CPU box and a bare ``import tileinfer`` never touch the engine).
"""

from __future__ import annotations

import logging
import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

from ..providers.capability import hc_combine as _combine
from ..providers.capability import hc_mix as _kernel
from . import qwen4_hc_site as _site
from . import qwen4_hc_stats_channel as _fuse_channel

logger = logging.getLogger("tileinfer.bridge.qwen4_hc")

__all__ = [
    "install",
    "uninstall",
    "counters",
    "state",
    "enabled",
    "dispatch_decision",
    "dispatch_reason",
    "vendor_op_available",
    "term_row_scale",
    "injection_row_scale",
    "runtime_gate",
    "narrow_for",
    "reset_for_tests",
    "_mix_impl",
]

HC = 4
H = 2048
D = 8192

#: Arithmetic口径.  ``narrow=True`` keeps the five narrowing points the device operator has
#: (bf16 xn, bf16 low-rank before silu, bf16 low-rank after silu, bf16 up output before sigmoid,
#: bf16 stream product); ``False`` keeps the fp32 accumulator through silu/sigmoid.
#:
#: **The answer is True for every t - it is a correctness property, not a speed knob.**
#: Until 2026-12-10 this was ``t >= 128`` on the strength of ``raw/P1_ulp_l1.json`` (fp32 looked
#: better on p99.9 at T=1/8), which meant every call of the *served* workload (decode t=1,
#: prefill t=8..36) ran the fp32 arm and therefore could not be bit-comparable to the vendor op.
#: The end-to-end four-arm campaign measured the consequence: 3/4 prompts changed their greedy
#: token sequence, and `raw/bench_hc.json` shows why that is a *loss*, not an equivalent trade -
#: at the real working point (T=8) our exact_frac vs the fp64 chain is 0.60 while the vendor's is
#: 0.73, i.e. we were further from the truth than the operator we were replacing.  See
#: ``docs/notes/hc_mix_bitwise_fix_20261210.md``.
#:
#: ``TILEINFER_QWEN4_HC_MIX_NARROW=0`` exists **only** to run the old arm as a performance
#: control (``N0`` in that note); it is read once in :func:`configure_from_env` (a captured graph
#: freezes the value) and anything unrecognised is ``True`` - a typo must never silently mean
#: "drop the narrowing points", because that is exactly the configuration that lost accuracy.
_NARROW = True
_NARROW_FALSE = frozenset({"0", "false", "no", "off"})

def narrow_for(t: int) -> bool:  # noqa: ARG001 - t kept so call sites and tests stay unchanged
    """Always the vendor's five narrowing points; the token count no longer selects a口径."""
    return _NARROW


DEFAULT_T_MAX = 16
DEFAULT_T_MIN = 1024

_TRUE = {"1", "true", "yes", "on"}

_ORIG_MIX: Optional[Any] = None
_PATCHED = False
_TARGET_CLS: Optional[Any] = None

#: ``"decode"`` = dispatch on ``T <= T_MAX`` (**the shipped default since 2026-12-11**);
#: ``"vendor"`` = always the original method (the escape hatch); ``"auto"`` = dispatch on the
#: measured two-sided band (measurement arms only); ``"ours"`` = always ours.
_MODE = "auto"
#: The **raw spelling** the operator wrote (``auto``/``vendor``/``ours``/``decode``).
#: ``_MODE_FROZEN`` is the effective mode, so ``decode`` freezes as ``auto``; without
#: this separate field a report of a ``decode`` process says ``auto`` and the reader
#: cannot tell it from a banded ``auto`` run.  Reporting only - never consulted when
#: deciding where a call goes.
_MODE_SPELLING = "decode"
#: What ``install()`` parsed from the environment.  Frozen at startup: it is **not** re-read on
#: the trace surface (``os.environ.get`` there is constant-folded into the graph, so an A/B
#: switch would silently stop working).  ``_MODE`` may additionally be retired to ``"vendor"``
#: at runtime (probe failure / capture before the probe).
_MODE_FROZEN = "auto"
#: Hook switch, also frozen at startup.
_ENABLED = True
#: Measured band, frozen at startup.
_T_MAX: Optional[int] = 16
_T_MIN: Optional[int] = None
#: Sticky capture verdict.  Starts ``False``: the first capture is recorded with the vendor op,
#: and only a real capture/replay probe can set it.
_CAPTURE_SAFE = False
#: True only while the capture probe itself runs, so the probe can record *our* kernels even
#: though ``_CAPTURE_SAFE`` is still False.  Never set outside ``_probe_capture``.
_PROBE_ACTIVE = False
_JUDGED = False
#: Re-entrancy guard for ``_self_check``.  The probe runs *inside* the first real call and
#: needs one more execution of the operator to have something to compare against; if that
#: execution went through the custom op it would land in ``_serve`` again, whose guard is
#: ``not _JUDGED`` -- and ``_JUDGED`` is only set once the probe has returned.  That is an
#: unbounded recursion, measured 2026-12-10: ``RecursionError`` at startup, 3 326 frames.
#: The primary fix is that the probe now calls the kernel directly (``_kernel.hc_mix``),
#: so it cannot re-enter ``_serve`` at all; this flag is the belt to that braces.
_IN_SELF_CHECK = False
#: How many *consecutive* inconclusive probes before we stop trying and retire.  A degenerate
#: input (vLLM's warmup dummy run is all zeros) is not a defect, but "never deciding" is: the
#: cap keeps a broken environment from silently keeping the vendor forever without a signal.
PROBE_MAX_INCONCLUSIVE = 5
#: Diagnostic only, default off: ``TILEINFER_QWEN4_HC_MIX_TRACE=<dir>`` compares, on **real**
#: service activations, our kernel against the vendor operator for the same input, and records
#: every ``t`` this process dispatched to us.  It answers one question a synthetic bench cannot:
#: "on the activations this model actually produces, is the kernel bitwise?"  Budget:
#: ``TILEINFER_QWEN4_HC_MIX_TRACE_N`` calls (default 64).  Costs one extra vendor call per traced
#: call, so it is never enabled in a measured arm.
_TRACE_DIR = os.environ.get("TILEINFER_QWEN4_HC_MIX_TRACE") or None
_TRACE_N = int(os.environ.get("TILEINFER_QWEN4_HC_MIX_TRACE_N") or 64)
#: Restrict the *comparison* budget to one token count (all shapes are still logged when
#: ``..._SHAPES`` is set).  Decode and a short prefill can share the same band, so a budget
#: that is not shape-restricted is spent on whichever shape happens to come first this run.
_TRACE_ONLY_T = os.environ.get("TILEINFER_QWEN4_HC_MIX_TRACE_ONLY_T")
_TRACE_SHAPES = os.environ.get("TILEINFER_QWEN4_HC_MIX_SHAPES") or None
_TRACE_STATE: Dict[str, Any] = {"compared": 0, "saved": False, "ts": {}}


def _trace_call(x, down, up, gamma, gate, eps: float, rstd) -> None:
    """Record one real ``(x, ours, vendor)`` triple.  Never raises, never changes the result."""
    t = int(x.shape[0])
    _TRACE_STATE["ts"][str(t)] = int(_TRACE_STATE["ts"].get(str(t), 0)) + 1
    if _TRACE_SHAPES:
        try:
            with open(_TRACE_SHAPES, "a") as fh:
                fh.write(f"{t} {_TRACE_STATE['ts'][str(t)]}\n")
        except Exception:  # noqa: BLE001
            pass
    if _TRACE_ONLY_T is not None and str(t) != str(_TRACE_ONLY_T):
        return
    if _TRACE_STATE["compared"] >= _TRACE_N:
        return
    try:
        _trace_kwargs = {"narrow": narrow_for(t), "rstd": rstd}
        ours_mixed, ours_inj = _kernel.hc_mix(x, down, up, gamma, eps, gate, **_trace_kwargs)
        vend_mixed, vend_inj = _vendor_mix_op(x, down, up, gamma, gate, eps)
        _sync()
        rec = {
            "t": t,
            "rstd_hint": rstd is not None,
            "exact_mixed": float((ours_mixed == vend_mixed).float().mean()),
            "max_abs_mixed": float((ours_mixed.float() - vend_mixed.float()).abs().max()),
            "exact_inj": (None if ours_inj is None or vend_inj is None
                          else float((ours_inj == vend_inj).float().mean())),
            "seq": _TRACE_STATE["compared"],
        }
        with open(os.path.join(_TRACE_DIR, "calls.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        # Save the first call that is *not* bitwise (fall back to the first call if every one is):
        # a sample that already agrees cannot localise anything, and which layer disagrees is
        # exactly the fact under investigation.
        want = rec["exact_mixed"] < 1.0
        if want and not _TRACE_STATE["saved"]:
            _TRACE_STATE["saved"] = True
            # the weights too: without them the saved input cannot be replayed offline, and the
            # whole point of this diagnostic is to re-run variants on a *real* activation.
            torch.save({"x": x.detach().cpu(),
                        "down": down.detach().cpu(),
                        "up": up.detach().cpu(),
                        "gamma": gamma.detach().cpu(),
                        "gate": None if gate is None else gate.detach().cpu(),
                        "ours": ours_mixed.detach().cpu(),
                        "vendor": vend_mixed.detach().cpu(),
                        "ours_inj": None if ours_inj is None else ours_inj.detach().cpu(),
                        "vendor_inj": None if vend_inj is None else vend_inj.detach().cpu()},
                       os.path.join(_TRACE_DIR, f"call0_t{t}.pt"))
        _TRACE_STATE["compared"] += 1
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never cost a request
        try:
            with open(os.path.join(_TRACE_DIR, "calls.jsonl"), "a") as fh:
                fh.write(json.dumps({"t": t, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
        except Exception:  # noqa: BLE001
            pass
_INCONCLUSIVE_STREAK = 0
#: Verdict of the one capture probe (what it compared and what it found), exposed by ``state``.
_PROBE_INFO: Optional[Dict[str, Any]] = None

_COUNTERS: Dict[str, int] = {
    "ours_calls": 0,
    "vendor_calls": 0,
    "fallback_shape": 0,
    "fallback_mode": 0,
    "fallback_capture": 0,
    "fallback_exception": 0,
    #: (fold) mix calls that arrived with a deferred-combine descriptor and are going to write
    #: ``x`` themselves.  ``fold_fired`` (below, from the operator) counts the launches that
    #: returned; the pair is the P9 trigger rate on the consume side.
    "fold_consumed": 0,
    "probe_calls": 0,
    "probe_failed": 0,
    "probe_inconclusive": 0,
    #: a failure of the *measurement* itself (quantile too large, missing op, OOM in the probe):
    #: says nothing about the operator, so it must never retire it
    "probe_error": 0,
    "capture_probe_ok": 0,
    "capture_probe_failed": 0,
    #: how many times the *capture* itself dispatched to our kernels (the only in-process
    #: proof that the thing recorded into the graph is ours, short of a profiler)
    "capture_ours_calls": 0,
    "capture_vendor_calls": 0,
    #: The five reasons a *captured* call took the vendor operator.  They are incremented from
    #: ``_vendor_call`` itself (the one place that also increments ``capture_vendor_calls``), so
    #: they always sum to it - which is what makes the capture-time share attributable from the
    #: metrics dump alone instead of from a five-file reconstruction (design §7.5).
    #:   ``out_of_band``  ``dispatch_decision`` said vendor because T is in [T_MAX+1, T_MIN-1]
    #:   ``probe_gate``   the capture probe has not passed yet (``_CAPTURE_SAFE`` still False)
    #:   ``shape``        ``_check_args`` refused the shape/dtype/contiguity
    #:   ``exception``    our kernel raised and the call fell back mid-capture
    #:   ``mode``         disabled / retired / ``MODE=vendor``
    "capture_vendor_out_of_band": 0,
    "capture_vendor_probe_gate": 0,
    "capture_vendor_shape": 0,
    "capture_vendor_exception": 0,
    "capture_vendor_mode": 0,
    #: A capture that starts before the first real execution: an **ordering** diagnostic that
    #: overlaps ``capture_vendor_probe_gate`` on purpose (it is what ``probe_status`` reports as
    #: ``capture_early``).  It used to be incremented without being declared here, so the first
    #: such capture raised ``KeyError`` inside the custom-op body.
    "capture_before_probe": 0,
    "bad_mode": 0,
}

#: Which counter each captured-vendor reason increments.  A missing key is a programming
#: error, not a silent ``mode``: the invariant "the five sum to capture_vendor_calls" is tested.
_CAPTURE_VENDOR_COUNTER: Dict[str, str] = {
    "band": "capture_vendor_out_of_band",
    "probe_gate": "capture_vendor_probe_gate",
    "shape": "capture_vendor_shape",
    "exception": "capture_vendor_exception",
    "mode": "capture_vendor_mode",
}

#: ``dispatch_decision``'s refusal reason -> the capture-vendor reason vocabulary above.
_DISPATCH_TO_CAPTURE_REASON: Dict[str, str] = {
    "band": "band",
    "capture_unsafe": "probe_gate",
    "disabled": "mode",
    "retired": "mode",
    "mode_vendor": "mode",
}

#: Captured token counts are the graph sizes the engine freezes (51 of them in the shipped
#: config), so this histogram is naturally tiny.  The cap only protects a pathological run;
#: bucket ``0`` collects everything past it (T=0 never reaches here: empty input is refused).
CAPTURE_T_BUCKETS = 64
_CAPTURE_VENDOR_T: Dict[int, int] = {}

_OPS_REGISTERED = False


# --------------------------------------------------------------------------- #
# environment switches (read per call: they are python-level and must be
# switchable for an A/B in prefill; the *band* is what gets frozen in a graph)
# --------------------------------------------------------------------------- #
_VALID_MODES = frozenset({"auto", "vendor", "ours", "decode"})
_BAD_MODE_LOGGED = False


def _env_mode() -> str:
    """Parse ``TILEINFER_QWEN4_HC_MIX_MODE`` strictly: an unknown value means **vendor**.

    ``decode`` is returned verbatim and translated by :func:`configure_from_env` into
    ``auto`` + "no upper band"; keeping it a distinct spelling means the translation (and the
    warning when ``T_MIN`` is also set) lives in one place.

    A typo must not silently mean "auto" - a mis-spelled A/B arm would otherwise put the
    unproven path in the serving graph.  **Unset/empty is `_MODE` (the shipped default)**,
    which since 2026-12-11 is ``decode``: the operator now meets the industry precision bar
    (teacher-forced PPL +0.086 % against a 1 % gate, task accuracy +1.00 pp at p=0.87) and the
    end-to-end gain is measured at c=1/c=8/c=16 (-9.4 / -7.8 / -5.4 %).  Shipping it off while
    it is the only landed win was the wrong default; ``vendor`` remains available as an escape.
    """
    global _BAD_MODE_LOGGED
    raw = os.environ.get("TILEINFER_QWEN4_HC_MIX_MODE")
    if raw is None or not str(raw).strip():
        # The *spelling*, not `_MODE`: `_MODE` already holds the translated ``auto``, and
        # feeding that back would lose the "no upper band" half of the decode contract.
        return _MODE_SPELLING
    value = str(raw).strip().lower()
    if value not in _VALID_MODES:
        if not _BAD_MODE_LOGGED:
            _BAD_MODE_LOGGED = True
            _COUNTERS["bad_mode"] = _COUNTERS.get("bad_mode", 0) + 1
            logger.warning(
                "TileInfer HC.mix: invalid TILEINFER_QWEN4_HC_MIX_MODE=%r; "
                "known values are %s - using the vendor path",
                raw, sorted(_VALID_MODES),
            )
        return "vendor"
    return value


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("TileInfer HC.mix: ignoring non-integer %s=%r", name, raw)
        return default


def enabled() -> bool:
    """Whether the replacement is live at all (frozen switch; ``configure_from_env`` sets it)."""
    return _ENABLED


def configure_from_env() -> Dict[str, Any]:
    """Read every environment switch **once** and freeze it into module state.

    This is the only place that touches ``os.environ`` for dispatch.  It runs from
    ``install()`` (and from the CPU tests).  Keeping it off the trace surface matters because
    dynamo constant-folds ``os.environ.get``: the graph would freeze whatever the value was at
    trace time, so a "hot-switchable A/B" would silently stop being switchable.
    """
    global _MODE, _MODE_FROZEN, _MODE_SPELLING, _ENABLED, _T_MAX, _T_MIN, _NARROW
    _ENABLED = os.environ.get("TILEINFER_DISABLE_QWEN4_HC_MIX", "").strip().lower() not in _TRUE
    spelling = _env_mode()
    # ``decode`` is ``auto`` with the upper band removed.  Translation rather than a fourth
    # dispatch branch: the band predicate below already reads ``_T_MIN is None`` as "no upper
    # band", so there is exactly one implementation of the rule and one place it can be wrong.
    _MODE_SPELLING = spelling
    _MODE = _MODE_FROZEN = "auto" if spelling == "decode" else spelling
    _T_MAX = _env_int("TILEINFER_QWEN4_HC_MIX_T_MAX", DEFAULT_T_MAX)
    if spelling == "decode":
        raw_t_min = os.environ.get("TILEINFER_QWEN4_HC_MIX_T_MIN")
        if raw_t_min is not None and str(raw_t_min).strip():
            logger.warning(
                "TileInfer HC.mix: MODE=decode means \"no upper band\"; ignoring "
                "TILEINFER_QWEN4_HC_MIX_T_MIN=%r. Set MODE=auto if you wanted a band.",
                raw_t_min)
        _T_MIN = None
    else:
        _T_MIN = _env_int("TILEINFER_QWEN4_HC_MIX_T_MIN", DEFAULT_T_MIN)
    # Fail-closed to the bit-comparable口径: only the four spellings above turn narrowing off,
    # and an unrecognised value is reported so a mis-typed arm cannot look like it ran.
    _raw_narrow = os.environ.get("TILEINFER_QWEN4_HC_MIX_NARROW")
    _NARROW = True if _raw_narrow is None else (
        str(_raw_narrow).strip().lower() not in _NARROW_FALSE)
    if _raw_narrow is not None and str(_raw_narrow).strip().lower() in _NARROW_FALSE:
        logger.warning("TileInfer HC.mix: TILEINFER_QWEN4_HC_MIX_NARROW=%r - fp32 accumulators "
                       "for EVERY t (the pre-2026-12-10 behaviour, NOT bit-comparable to the "
                       "vendor operator; measurement arm only)", _raw_narrow)
    tags = _site.configure_from_env()  # one read, frozen here with the rest of the bridge
    return {"enabled": _ENABLED, "mode": _MODE_FROZEN, "t_max": _T_MAX, "t_min": _T_MIN,
            "narrow": _NARROW, **tags}


def _down_tiling_state() -> Optional[int]:
    """H1's down-kernel M-block switch (``hc_mix._ENV_DOWN_TILING``), for the self-report.

    Read through the kernel module because the switch is frozen there at import; the service
    log's ``hc_mix=installed(...)`` line then says which side of the escape this process is on,
    which is the cheap check before falling back to the kernel profile (down 105 vs 185 us).
    """
    try:
        from ..providers.capability import hc_mix

        return int(hc_mix._ENV_DOWN_TILING)
    except Exception:  # noqa: BLE001 - reporting must never break startup
        return None


def dispatch_reason(t: int, capturing: bool = False) -> str:
    """**Why** ``dispatch_decision`` answers what it answers; ``"ours"`` is the only serve.

    Added for the capture-time attribution (design §7.5): ``capture_vendor_calls`` used to be
    one opaque number, so "90% of the captured calls are the vendor" could not be split into
    band / probe gate / shape without re-deriving it from five files.  The decision itself is
    unchanged - ``dispatch_decision`` is now literally this function compared to ``"ours"`` -
    and this is called from the op body only, never from the trace surface.
    """
    if not _ENABLED:
        return "disabled"
    if _MODE == "vendor":  # sticky: a failed probe or a broken capture retires us for the process
        return "retired"
    if _MODE_FROZEN == "vendor":
        return "mode_vendor"
    if _MODE_FROZEN == "auto":
        in_band = (_T_MAX is not None and t <= _T_MAX) or (_T_MIN is not None and t >= _T_MIN)
        if not in_band:
            return "band"
    if capturing and not (_CAPTURE_SAFE or _PROBE_ACTIVE):
        return "capture_unsafe"
    return "ours"


def dispatch_decision(t: int, capturing: bool = False) -> str:
    """``"ours"`` or ``"vendor"`` for ``t`` tokens.  Pure function of the **frozen** switches.

    Called from the custom-op body only (never from the trace surface).
    """
    return "ours" if dispatch_reason(t, capturing) == "ours" else "vendor"


def _is_capturing() -> bool:
    try:
        return bool(torch.npu.is_current_stream_capturing())
    except Exception:  # noqa: BLE001 - no NPU / older torch_npu: assume not capturing
        return False


# --------------------------------------------------------------------------- #
# the operator contract (shared by the vendored and our implementation)
# --------------------------------------------------------------------------- #
def _check_args(x, down, up, gamma, gate) -> bool:
    """Shape/dtype/contiguity gate.  ``False`` means "call the vendor", never "raise"."""
    if x.ndim != 2 or x.shape[-1] != D:
        return False
    if x.shape[0] == 0:  # empty batch: nothing to compute, the kernel must not see it
        return False
    if down.shape != (256, D) or up.shape != (D, 256) or gamma.shape != (D,):
        return False
    if gate is not None and gate.shape != (HC, D):
        return False
    if x.dtype is not torch.bfloat16 or down.dtype is not torch.bfloat16:
        return False
    if up.dtype is not torch.bfloat16:
        return False
    return x.is_contiguous() and down.is_contiguous() and up.is_contiguous()


_VENDOR_OP_READY: Optional[bool] = None


def vendor_op_available() -> bool:
    """Whether ``torch.ops.cann_ops_transformer.text_gated_residual`` can be reached.

    The operator is registered by importing its Python builder module.  ``vllm_ascend`` does that
    during weight preparation, but our bridge must not *assume* someone else imported it: if we
    take the class over before that happens, the vendor path we promise to fall back to would
    not exist.  (This is exactly what a first smoke run caught: the op namespace was empty and
    the probe had nothing to compare against.)
    """
    global _VENDOR_OP_READY
    # Only the *positive* answer is cached.  A negative one must stay retryable: a process can
    # import the CANN package (or be unblocked) after the first look, and a sticky "no" would
    # then make every later fallback raise even though the operator is there.
    if _VENDOR_OP_READY:
        return True
    try:
        torch.ops.cann_ops_transformer.text_gated_residual
        _VENDOR_OP_READY = True
        return True
    except AttributeError:
        pass
    try:
        import cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual  # noqa: F401
    except Exception:  # noqa: BLE001 - no CANN package at all
        return False
    try:
        torch.ops.cann_ops_transformer.text_gated_residual
    except AttributeError:
        return False
    _VENDOR_OP_READY = True
    return True


def _vendor_mix_op(x, down, up, gamma, gate, eps: float):
    """The vendor operator with the module's own calling convention (no gate => no injection)."""
    if not vendor_op_available():
        raise RuntimeError("cann_ops_transformer.text_gated_residual is not registered")
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        x.unsqueeze(0),
        down,
        up,
        w_gate=gate,
        channels=HC,
        gamma=gamma,
        eps=float(eps),
        need_backward=False,
    )
    return outputs[0].squeeze(0), outputs[1].squeeze(0)


# --------------------------------------------------------------------------- #
# torch.library custom ops: one node for dynamo, and a real capture-time branch
# --------------------------------------------------------------------------- #
def _register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    @torch.library.custom_op("tileinfer::hc_mix", mutates_args=())
    def hc_mix_gated(
        x: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
        gamma: torch.Tensor,
        gate: torch.Tensor,
        eps: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mixed, injection = _serve(x, down, up, gamma, gate, eps)
        return mixed, injection

    @hc_mix_gated.register_fake
    def _(x, down, up, gamma, gate, eps):
        t = x.shape[0]
        return (
            x.new_empty((t, H)),
            x.new_empty((t, HC)),
        )

    @torch.library.custom_op("tileinfer::hc_mix_nogate", mutates_args=())
    def hc_mix_nogate(
        x: torch.Tensor,
        down: torch.Tensor,
        up: torch.Tensor,
        gamma: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        mixed, _ = _serve(x, down, up, gamma, None, eps)
        return mixed

    @hc_mix_nogate.register_fake
    def _(x, down, up, gamma, eps):
        return x.new_empty((x.shape[0], H))

    # No ``torch.compiler.allow_in_graph`` here: it has no effect on the ``torch.ops.*`` calling
    # convention dynamo actually sees, and calling a ``CustomOpDef`` object directly would raise
    # ``InternalTorchDynamoError``.  Both were dead code; deleted so nobody inherits the trap.
    _OPS_REGISTERED = True


# --------------------------------------------------------------------------- #
# row scale S (accuracy.md §3.1) and the runtime gate
# --------------------------------------------------------------------------- #
def term_row_scale(x: torch.Tensor, down: torch.Tensor, up: torch.Tensor,
                   gamma: torch.Tensor, eps: float) -> torch.Tensor:
    """``S`` per output row: ``max_{s,h} |sigmoid(g_s[h]) * xn_s[h]|`` (§3.1, 抵消型算子).

    The row - not the element - is the unit §3.1 names ("该输出行参与求和各项的绝对值最大值"):
    one denormalised term anywhere in the row raises S for every element of that row, which is
    what makes the scale a property of the *sum*, not of the cancellation.

    This is **the** definition used by the L1 report (``raw/P1_ulp_l1.json`` field
    ``S_definition``) and by the runtime gate; the only difference is that the report computes
    the same quantity in fp64 from the exact chain, and this function computes it in the
    operator's own bf16/fp32 arithmetic.  The report carries the cross-check between the two
    (``S_crosscheck``).  A third definition must never appear: three different ``S`` were what
    made the 2026-12-07 conclusions contradict each other.
    """
    with torch.no_grad():
        t = x.shape[0]
        xf = x.to(torch.float32).view(t, HC, H)
        var = xf.square().mean(dim=-1, keepdim=True)
        xn = ((xf * torch.rsqrt(var + float(eps))).view(t, D)) * (
            1.0 + gamma.to(torch.float32)
        )
        xn = xn.to(torch.bfloat16).to(torch.float32)
        low = (xn @ down.to(torch.float32).t()) / HC
        low = torch.nn.functional.silu(low)
        logits = low @ up.to(torch.float32).t()
        terms = torch.sigmoid(logits).view(t, HC, H) * xn.view(t, HC, H)
        return terms.abs().amax(dim=(1, 2))  # [t] - the whole output row


def injection_row_scale(x: torch.Tensor, gamma: torch.Tensor,
                        gate_w: torch.Tensor, eps: float) -> torch.Tensor:
    """``S`` for ``injection``: ``max_i |xn_i * gate_w_i|`` over the 8192 terms, per stream.

    Returns ``[T, HC]``: each of the four injection outputs is its own dot product over the
    8192-wide row, so each needs its own term scale.
    """
    with torch.no_grad():
        t = x.shape[0]
        xf = x.to(torch.float32).view(t, HC, H)
        var = xf.square().mean(dim=-1, keepdim=True)
        xn = ((xf * torch.rsqrt(var + float(eps))).view(t, D)) * (
            1.0 + gamma.to(torch.float32)
        )
        xn = xn.to(torch.bfloat16).to(torch.float32).view(t, 1, D)
        gw = gate_w.to(torch.float32).view(1, HC, D)
        return (xn * gw).abs().amax(dim=-1)  # [t, HC], one row per injection output


def _ulp_from_scale(scale: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, torch.floor(torch.log2(scale.clamp_min(1e-300))) - 7.0)


#: ``torch.quantile`` refuses > 2**24 elements ("input tensor is too large").  vLLM's memory
#: profile dummy run calls this with ``[16384, 2048]`` = 33.5M elements, so the exact quantile
#: raised there, the probe counted that as a failure and retired the whole process.  Above this
#: many elements the p99.9 is computed on a **deterministic stride sample** instead (see
#: ``p999_subsampled`` in the verdict); the max is still exact over every element.
P999_MAX_ELEMS = 1 << 23


def _p999(values: torch.Tensor) -> Tuple[float, bool]:
    """p99.9 of ``values``, deterministic and defined for any size.  Returns (value, subsampled)."""
    flat = values.flatten()
    numel = flat.numel()
    if numel <= P999_MAX_ELEMS:
        return float(torch.quantile(flat, 0.999)), False
    step = -(-numel // P999_MAX_ELEMS)          # ceil: the sample is <= P999_MAX_ELEMS
    return float(torch.quantile(flat[::step], 0.999)), True


def runtime_gate(ref: torch.Tensor, got: torch.Tensor,
                 scale: torch.Tensor) -> Tuple[bool, Dict[str, Any]]:
    """Constructively loose: ``cosine >= 0.9999`` **and** ``max_abs <= 8 ulp_S``.

    The runtime check is not the L1 gate.  Its job is to catch the defects that would silently
    wreck a whole layer - sign flipped, one stream dropped, a row transposed - all of which land
    at 1e5 ulp; it must **not** fire inside the normal numeric range, because one firing is
    sticky and retires the replacement for the life of the process.  8 ulp_S is an order of
    magnitude wider than the L1 gate (``p99.9 <= 1``, ``max <= 2``) and still two orders tighter
    than a dropped term.  Every failure is counted and logged, never silent.
    """
    # Ascend has no fp64: ``double`` is silently narrowed, and ``F.cosine_similarity`` on the
    # narrowed tensors can mis-normalise on degenerate inputs (observed cosine > 1 on vLLM's
    # profiling dummy data, which falsely retired a correct kernel).  Use fp32 and compute the
    # cosine explicitly.
    a = ref.detach().to(torch.float32)
    b = got.detach().to(torch.float32)
    if a.shape != b.shape:
        return False, {"reason": "shape mismatch", "cosine": 0.0, "max_ulp_S": float("inf")}
    finite_ok = bool(torch.equal(torch.isfinite(a), torch.isfinite(b)))
    diffs = (a - b).abs()
    diffs = torch.where(torch.isfinite(diffs), diffs, torch.full_like(diffs, float("inf")))
    scale = scale.detach().to(torch.float32)
    if scale.ndim == a.ndim - 1:
        # S is a scalar per output row ([T]) while the error is [T, H]: broadcasting [T] the
        # naive way divides row 0 by S[0] and *every* column by it only when T == 1.  That
        # bug made the gate pass for T=1 and raise for T>=2, which retired the replacement on
        # the first in-band call of a real service (that first call is a prefill, not a decode).
        scale = scale.unsqueeze(-1)
    try:
        scale = torch.broadcast_to(scale, a.shape)  # [T,1] / [T] -> [T,H]; anything else fails
    except RuntimeError:
        return False, {
            "reason": f"S shape {tuple(scale.shape)} does not broadcast to {tuple(a.shape)}",
            "cosine": 0.0,
            "max_ulp_S": float("inf"),
        }
    ulp = _ulp_from_scale(scale)
    ulp_err = diffs / ulp
    af = torch.nan_to_num(a).flatten()
    bf = torch.nan_to_num(b).flatten()
    na = float(af.norm())
    nb = float(bf.norm())
    # A zero norm is degenerate (dummy/warmup data): report nan so ``_inconclusive_reason``
    # treats it as inconclusive instead of retiring a correct kernel.
    cos = float((af * bf).sum() / (na * nb)) if na > 0.0 and nb > 0.0 else float("nan")
    p999, subsampled = _p999(ulp_err)
    info = {
        "cosine": cos,
        "max_ulp_S": float(ulp_err.max()),
        "p999_ulp_S": p999,
        "p999_subsampled": subsampled,
        "probe_numel": int(ulp_err.numel()),
        "finite_mask_equal": finite_ok,
        "S_min": float(scale.min()),
        "S_max": float(scale.max()),
    }
    ok = finite_ok and info["cosine"] >= 0.9999 and info["max_ulp_S"] <= 8.0
    return ok, info


# --------------------------------------------------------------------------- #
# first-call self check (§6.5) + the real capture probe (§6.5 / R8)
# --------------------------------------------------------------------------- #
def _probe_capture(x, down, up, gamma, gate, eps: float,
                   eager_mixed, eager_inj=None) -> Dict[str, Any]:
    """Capture one kernel call into an NPUGraph, replay, compare with eager.

    It captures ``_kernel.hc_mix`` directly rather than ``torch.ops.tileinfer.hc_mix``; see
    ``one_call`` for why (recursion through ``_serve``, and the probe counting itself as traffic).

    ``_CAPTURE_SAFE`` is set **only** by this function and only when the replay is bit-identical
    to the eager result (both outputs when a gate is present).  Until it passes, every
    capture-time call dispatches to the vendor (design §2.2: "默认不信、探针自证").
    Runs from the custom-op body, i.e. only on a **real** execution that is not itself captured.
    """
    global _CAPTURE_SAFE, _PROBE_ACTIVE, _PROBE_INFO
    from torch_npu.npu.graphs import NPUGraph  # imported here: a CPU box has no torch_npu.graphs

    holder: Dict[str, Any] = {}
    # From here to the end of this function, ``_PROBE_ACTIVE`` is the guard that keeps a call
    # made by the probe from re-entering ``_serve``'s decisions.  It used to cover only the
    # capture/replay window, which left the eager call below unprotected.
    _PROBE_ACTIVE = True

    def one_call():
        # The **kernel**, not the custom op, on purpose:
        #  * the op body is ``_serve``, which re-enters ``_self_check`` while ``_JUDGED`` is still
        #    False -> unbounded recursion (measured: RecursionError at startup, 3 326 frames);
        #  * the op body also reads the band and bumps the call counters, so a probe driven through
        #    it would count itself as service traffic and would be disabled by the very knobs it is
        #    supposed to validate.
        # What has to replay identically is what the graph will contain: the kernel launch.  The
        # band decision is taken before capture and is frozen into the graph separately.
        mixed, inj = _kernel.hc_mix(x, down, up, gamma, eps, gate,
                                    narrow=narrow_for(int(x.shape[0])))
        holder["mixed"] = mixed
        if inj is not None:
            holder["inj"] = inj

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        one_call()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    graph = NPUGraph()
    try:
        with torch.npu.stream(stream):
            graph.capture_begin()
            one_call()
            graph.capture_end()
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        replay_mixed = holder["mixed"]
        mixed_equal = bool(torch.equal(replay_mixed, eager_mixed))
        inj_equal = None
        if gate is not None and eager_inj is not None:
            inj_equal = bool(torch.equal(holder["inj"], eager_inj))
        equal = mixed_equal and (True if inj_equal is None else inj_equal)
        info = {
            "capture_ok": True,
            "replay_equals_eager": equal,
            "replay_mixed_equals_eager": mixed_equal,
            "replay_injection_equals_eager": inj_equal,
            "replay_max_abs": float(
                (replay_mixed.float() - eager_mixed.float()).abs().max()
            ),
            "captured_calls": 1,
        }
    except Exception as exc:  # noqa: BLE001
        info = {"capture_ok": False, "error": f"{type(exc).__name__}: {exc}"}
        equal = False
    finally:
        _PROBE_ACTIVE = False
        del graph

    _CAPTURE_SAFE = bool(equal)
    previous = _PROBE_INFO if isinstance(_PROBE_INFO, dict) else {}
    _PROBE_INFO = dict(previous, capture=dict(info, gate_present=gate is not None,
                                              t=int(x.shape[0])))
    _COUNTERS["capture_probe_ok" if equal else "capture_probe_failed"] += 1
    if equal:
        logger.info("TileInfer HC.mix: capture probe passed, capture-time dispatch = ours")
    else:
        logger.warning("TileInfer HC.mix: capture probe failed (%s); capture keeps the vendor op",
                       info)
    return info


def _retire(reason: str) -> None:
    """Retire the replacement for the rest of the process (sticky), loudly."""
    global _MODE
    if _MODE != "vendor":
        _MODE = "vendor"
        logger.error("TileInfer HC.mix: retired for this process: %s", reason)


_NONFINITE = ("nan", "inf", "-inf")


def _inconclusive_reason(x, ref_mixed, ref_inj, info: Dict[str, Any],
                         info_inj: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Why this pair of outputs **cannot** decide anything (``None`` = it can).

    vLLM's ``Initial profiling/warmup run`` executes the model once on **all-zero** dummy data,
    before any real request.  There ``S == 0``, so ``ulp = 2^(floor(log2 S) - 7)`` is 0, every
    ``err/ulp`` is nan, and ``cosine`` is the angle between two zero vectors - undefined.  Judging
    "failed" there retired the replacement in every process that ever started a server, i.e. the
    feature could not be installed at all.  Degenerate is **inconclusive**: do not decide, do not
    retire, retry on the next real input.
    """
    if int(x.shape[0]) == 0:
        return "empty input (0 rows)"
    if float(x.abs().max()) == 0.0:
        return "all-zero input (dummy/warmup data)"
    if float(ref_mixed.abs().max()) == 0.0:
        return "all-zero vendor reference"
    if float(info.get("S_max", 0.0)) <= 1e-30:
        return f"S_max={info.get('S_max')} (zero scale: ulp undefined)"
    for key in ("cosine", "max_ulp_S", "p999_ulp_S", "S_max"):
        value = info.get(key)
        if value is None:
            continue
        text = repr(float(value)).lower()
        if any(tok in text for tok in _NONFINITE):
            return f"non-finite {key}={value} (zero-scale artefact)"
    for key, value in (info_inj or {}).items():
        if key in ("cosine", "max_ulp_S", "p999_ulp_S", "S_max"):
            text = repr(float(value)).lower()
            if any(tok in text for tok in _NONFINITE):
                return f"non-finite injection {key}={value} (zero-scale artefact)"
    return None


def _inconclusive(reason: str, info: Optional[Dict[str, Any]] = None) -> None:
    """Do not decide: neither prove nor retire.  Retried on the next real input."""
    global _JUDGED, _PROBE_INFO, _INCONCLUSIVE_STREAK
    _INCONCLUSIVE_STREAK += 1
    _COUNTERS["probe_inconclusive"] += 1
    _PROBE_INFO = {"self_check_inconclusive": dict(
        info or {}, reason=reason, streak=_INCONCLUSIVE_STREAK,
        max_inconclusive=PROBE_MAX_INCONCLUSIVE,
    )}
    if _INCONCLUSIVE_STREAK >= PROBE_MAX_INCONCLUSIVE:
        _JUDGED = True
        _retire(f"probe could not decide {_INCONCLUSIVE_STREAK} times in a row; "
                f"last reason: {reason}")
        _COUNTERS["probe_failed"] += 1
        return
    logger.info(
        "TileInfer HC.mix: probe inconclusive (%s); not deciding, will retry on the next "
        "real input (%d/%d)", reason, _INCONCLUSIVE_STREAK, PROBE_MAX_INCONCLUSIVE,
    )


def _sync() -> None:
    """``torch.npu.synchronize`` when there is a device; a no-op on a CPU-only box."""
    try:
        torch.npu.synchronize()
    except Exception:  # noqa: BLE001 - CPU unit tests run this path
        pass


#: The two decode shapes the self check proves.  ``T=1`` is not a smaller version of ``T=16``:
#: it takes the **vector** kernel (one row, no dot), a different compile unit and the path whose
#: measured bitwise rate against the vendor was 0.617.  Proving only the dot kernel would prove a
#: path decode does not use at ``T=1``.
SELF_CHECK_SHAPES = (1, 16)


def _self_check_shapes(t: int) -> tuple:
    """Which decode shapes this real call can supply (a slice of its own activations)."""
    return tuple(sorted({k for k in (1, min(SELF_CHECK_SHAPES[-1], int(_T_MAX or 1)))
                         if k <= t}))


def _self_check(x, down, up, gamma, gate, eps: float) -> None:
    """Re-entrancy guard around ``_self_check_body`` (see ``_IN_SELF_CHECK``)."""
    global _IN_SELF_CHECK
    if _IN_SELF_CHECK:
        return
    _IN_SELF_CHECK = True
    try:
        _self_check_body(x, down, up, gamma, gate, eps)
    finally:
        _IN_SELF_CHECK = False


def _self_check_body(x, down, up, gamma, gate, eps: float) -> None:
    """First **real** execution in this process: prove the replacement on these weights.

    It runs on **any** first eager call, not only one the band would serve, and it proves the
    kernel on **decode-shaped slices of that call's own activations** (real values, real dtype,
    real layout - never synthetic zeros; ``input_source`` records which was used).  Both decode
    endpoints are proven: ``T=1`` takes the vector kernel, ``T=16`` the dot kernel.

    Why it cannot be gated on the band any more, measured rather than argued: with the band
    narrowed to ``T <= T_MAX`` (the "decode only" configuration) the service produced 10 692
    eager ``HC.mix`` calls and **not one had ``t <= 16``** - decode shapes only occur inside the
    graph capture - so a band-gated probe ran zero times and the process retired to the vendor
    while every visible declaration looked right (``probe_calls=0``, ``capture_before_probe=8262``,
    ``probe_status=capture_early``).  A probe that waits for traffic can be starved by a knob.

    What this does **not** prove: numerical equivalence with the vendor.  This function asks only
    "is the graph replay of our kernel identical to its eager execution" (plus one tolerance gate
    against the vendor at capture time).  Accuracy is the five §12.3 metrics; a passing probe must
    never be quoted as evidence that the kernel is numerically correct.
    """
    global _MODE, _JUDGED, _INCONCLUSIVE_STREAK, _PROBE_INFO
    if _JUDGED:
        return
    shapes = _self_check_shapes(int(x.shape[0]))
    if not shapes:
        _inconclusive("no decode-shaped slice available yet", {"t": int(x.shape[0])})
        return
    # The decision is the AND over every decode shape: T=1 (vector kernel) and T=16 (dot kernel)
    # are different compile units, so one passing shape must not arm the other.
    global _CAPTURE_SAFE
    _CAPTURE_SAFE = False
    for shape in shapes:
        if not _self_check_one(x[:shape].contiguous(), down, up, gamma, gate, eps):
            _CAPTURE_SAFE = False
            return
    _CAPTURE_SAFE = True


def _self_check_one(x, down, up, gamma, gate, eps: float) -> bool:
    """One shape: vendor-vs-ours tolerance gate, then eager-vs-replay bitwise.  ``False`` stops."""
    global _MODE, _JUDGED, _INCONCLUSIVE_STREAK, _PROBE_INFO
    t = int(x.shape[0])
    _COUNTERS["probe_calls"] += 1
    stage = "vendor"
    try:
        ref_mixed, ref_inj = _vendor_mix_op(x, down, up, gamma, gate, eps)
        stage = "kernel"
        got_mixed, got_inj = _kernel.hc_mix(x, down, up, gamma, eps, gate,
                                            narrow=narrow_for(t))
        stage = "measure"
        scale = term_row_scale(x, down, up, gamma, eps)
        ok, info = runtime_gate(ref_mixed, got_mixed, scale)
        if gate is not None:
            inj_scale = injection_row_scale(x, gamma, gate, eps)
            ok_inj, info_inj = runtime_gate(ref_inj, got_inj, inj_scale)
            info.update({f"inj_{k}": v for k, v in info_inj.items()})
            ok = ok and ok_inj
        _sync()
    except Exception as exc:  # noqa: BLE001 - a broken probe must never kill the feature
        # A raise here is the **measurement** failing (torch.quantile refusing >2**24 elements,
        # a missing auxiliary op, an OOM inside the probe), not the measured operator being
        # wrong.  Treating it as "failed" retired the process on vLLM's [16384, 2048] dummy
        # run.  Only a measurement that *completed* and said "not ok" may retire.
        _COUNTERS["probe_error"] += 1
        _inconclusive(f"{stage} raised {type(exc).__name__}: {exc}", {"stage": stage, "t": t})
        return False
    reason = _inconclusive_reason(x, ref_mixed, ref_inj, info, info_inj if gate is not None else None)
    if reason is not None:
        _inconclusive(reason, {**info, "t": t})
        return False
    info["t"] = t
    info["ok"] = ok
    info["input_source"] = "slice of the first real activation"
    if not ok:
        _INCONCLUSIVE_STREAK = 0
        _JUDGED = True
        _PROBE_INFO = {"self_check": info}
        _sync()
        _retire(f"first-call self check FAILED {info}")
        _COUNTERS["probe_failed"] += 1
        return False
    logger.info("TileInfer HC.mix: first-call self check passed %s", info)
    # ``_JUDGED`` means "this process has a verdict", not "the verdict is positive"
    # (``_CAPTURE_SAFE`` is the positive one).  It must be raised **before** ``_probe_capture``:
    # that probe performs one more real execution of the operator, and if that execution ever
    # routes through ``_serve`` again, ``_serve``'s guard is ``not _JUDGED``.  Raising it
    # afterwards (which is what happened on 2026-12-10) turns the guard off exactly while the
    # re-entrant call happens: RecursionError at startup, 3 326 frames, every auto arm dead.
    _JUDGED = True
    cap = _probe_capture(x, down, up, gamma, gate, eps, got_mixed, got_inj)
    previous = _PROBE_INFO if isinstance(_PROBE_INFO, dict) else {}
    _PROBE_INFO = dict(previous, self_check=info)
    _INCONCLUSIVE_STREAK = 0
    _JUDGED = True
    if not cap.get("replay_equals_eager", False):
        # The replay is not the eager result: the graph would freeze a different kernel.  Fail
        # closed for the whole process instead of pretending the band is safe.
        _INCONCLUSIVE_STREAK = 0
        _JUDGED = True
        _PROBE_INFO = dict(previous, self_check=info, capture=cap)
        _COUNTERS["probe_failed"] += 1
        _retire(f"capture replay != eager at t={t}: {cap}")
        return False
    return True


def _serve(x, down, up, gamma, gate, eps: float):
    """The custom-op body: every decision, the probe and the counters live here.

    The trace surface must only ever see *one opaque op call*, so nothing in this function may
    be reachable from dynamo: it runs on real executions (eager, capture), never during tracing,
    and never during a graph replay.
    """
    t = int(x.shape[0])
    # The fold's consume side ("L1"), first statement of the body on purpose: a deferred
    # combine buffer is *unwritten*, so every path below that might let anything read ``x`` must
    # write it first (``materialize``), and this is where the descriptor is taken out of the
    # one-shot slot.  With the fold off this is one ``is None`` check: ``_PENDING`` is only ever
    # set by ``hc_combine.serve`` when the switch is on, so the off arm is unchanged in effect
    # and costs a dict lookup.  Identity, not address: see ``hc_combine.take_pending``.
    pending = _combine.take_pending(x)
    if _PROBE_ACTIVE:
        # The probe's own execution.  Whatever else changes around it, a call made *by* the
        # probe must not re-enter the decisions that made the probe: no band, no counters, no
        # second probe.  Independent of the ``_JUDGED`` ordering above on purpose - two
        # defence lines, because that ordering was moved once already.
        _combine.materialize(pending, reason="probe")  # no-op when there is nothing pending
        return _kernel.hc_mix(x, down, up, gamma, eps, gate, narrow=narrow_for(t))
    # Call-site accounting only: no tag ever reaches the operator, and the module was armed by
    # the wrapper (``_make_mix_wrapper``) right before this op call.  Counted for every dispatch
    # decision, vendor fallbacks included, because "which layer called HC.mix" is the question.
    _site.record("mix", t)
    capturing = _is_capturing()
    if capturing and not _JUDGED:
        _COUNTERS["capture_before_probe"] += 1
        _combine.materialize(pending, reason="capture")
        if _COUNTERS["probe_inconclusive"]:
            # Not an ordering bug: the probe ran but every input so far was degenerate (vLLM's
            # warmup uses all zeros), so it legitimately could not decide.  Record the **vendor**
            # into the graph - safe, and the counters say why - and leave the door open for an
            # eager probe on a later real input instead of killing the process over dummy data.
            _COUNTERS["fallback_capture"] += 1
            logger.warning(
                "TileInfer HC.mix: capture started while the probe was still inconclusive "
                "(%d degenerate attempt(s)); recording the vendor op. No retirement.",
                _COUNTERS["probe_inconclusive"],
            )
            return _vendor_call(x, down, up, gamma, gate, eps, reason="probe_gate")
        # No probe was ever attempted: the startup ordering invariant really did break, and the
        # graph being recorded would freeze an unproven decision.  Retire loudly.
        _retire("capture started before the first real execution; the probe never ran")
    if not _check_args(x, down, up, gamma, gate):
        _COUNTERS["fallback_shape"] += 1
        _combine.materialize(pending, reason="shape")
        return _vendor_call(x, down, up, gamma, gate, eps, reason="shape")
    if not _JUDGED and not capturing and _ENABLED and _MODE != "vendor":
        # Before the band test, not after it: a band that excludes every eager call must still be
        # able to prove the kernel, otherwise the knob silently turns the seam off (measured in
        # _self_check's docstring).  Costs two extra calls plus one capture, exactly once.
        # Guarded on the *decision* (enabled and not explicitly vendor) so the fallback arms -
        # hard disable, MODE=vendor, the shipped default - still cost exactly one vendor call.
        # The self-check compares our kernel against the vendor on the *same* buffer; a buffer
        # whose write was deferred has no value yet, so it is written first (and then this call
        # simply counts as a fold miss).
        _combine.materialize(pending, reason="self_check")
        _self_check(x, down, up, gamma, gate, eps)
    why = dispatch_reason(t, capturing)
    if why != "ours":
        _COUNTERS["fallback_mode"] += 1
        if capturing:
            _COUNTERS["fallback_capture"] += 1
        _combine.materialize(pending, reason="mode")
        return _vendor_call(x, down, up, gamma, gate, eps,
                            reason=_DISPATCH_TO_CAPTURE_REASON.get(why, "mode"))
    _COUNTERS["ours_calls"] += 1
    if capturing:
        _COUNTERS["capture_ours_calls"] += 1
    # The fold only exists on the T == 1 vector path (the folded kernel is the *only* place the
    # write can happen), so a descriptor on any other shape is written here and the call
    # continues as the ordinary one.  This is also the last line of defence: ``hc_mix`` refuses
    # a fold at T != 1 outright.
    fold = pending
    if fold is not None and t != 1:
        _combine.materialize(fold, reason="band")
        fold = None
    # P7 stage 2: the combine kernel that produced ``x`` may already have written its per-(row,
    # stream) rstd.  ``try_consume`` is the whole stamp protocol (freshness + geometry + tensor
    # identity) and answers ``None`` for every reason not to trust the channel; the kernel then
    # recomputes rstd itself, which is exactly the stage-1 path.  Only asked for when the stats
    # kernel would otherwise have produced nothing else.
    rstd = None
    if fold is not None:
        # No combine kernel ran for this call, so nothing was published for it.  Asking the
        # channel would be harmless (``try_consume`` re-checks the writer identity and
        # ``stats_is_rstd_only(1, *)`` is False), but a folded call must not even probe it.
        _COUNTERS["fold_consumed"] += 1
    elif _fuse_channel.armed() and _kernel.stats_is_rstd_only(t, gate is not None):
        try:
            rstd, _why = _fuse_channel.try_consume(x, t, HC, H, eps)
        except Exception:  # noqa: BLE001 - a hint is never worth a failed call
            rstd = None
    if _TRACE_DIR:
        _trace_call(x, down, up, gamma, gate, eps, rstd)
    try:
        # The pre-change call, keyword for keyword.  ``fold`` is ``None`` on every unfused call,
        # which is ``hc_mix``'s own default: one argument, no branch.
        return _kernel.hc_mix(x, down, up, gamma, eps, gate, narrow=narrow_for(t), rstd=rstd,
                              fold=fold)
    except Exception as exc:  # noqa: BLE001 - one call costs the request, not the process
        _COUNTERS["ours_calls"] = max(0, _COUNTERS["ours_calls"] - 1)
        if capturing:  # the graph gets the vendor op, so it must not stay counted as ours
            _COUNTERS["capture_ours_calls"] = max(0, _COUNTERS["capture_ours_calls"] - 1)
        _COUNTERS["fallback_exception"] += 1
        if fold is not None:
            # The folded launch is the one that failed, so ``x`` was never written: the vendor
            # must not read it.  ``materialize`` re-raises if the plain kernel fails too - a
            # loud failure, because serving on an unwritten buffer would be a wrong answer.
            _combine.materialize(fold, reason="kernel_raised")
        _retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _vendor_call(x, down, up, gamma, gate, eps, reason="exception")


def _vendor_call(x, down, up, gamma, gate, eps: float, reason: str = "mode"):
    """The vendor operator, counted once, with the module's own 3-tuple convention.

    ``reason`` only classifies a **captured** call; both increments live here so
    ``sum(capture_vendor_*)`` equals ``capture_vendor_calls`` by construction (``reason`` is
    required in practice - the default exists so an out-of-tree caller cannot crash the op).
    """
    _COUNTERS["vendor_calls"] += 1
    if _is_capturing():
        _COUNTERS["capture_vendor_calls"] += 1
        _note_capture_vendor(int(x.shape[0]), reason)
    mixed, injection = _vendor_mix_op(x, down, up, gamma, gate, eps)
    return mixed, (injection if gate is not None else None)


def _note_capture_vendor(t: int, reason: str) -> None:
    """Attribute one captured vendor call to its reason and to the graph's token count."""
    _COUNTERS[_CAPTURE_VENDOR_COUNTER.get(reason, "capture_vendor_mode")] += 1
    if len(_CAPTURE_VENDOR_T) < CAPTURE_T_BUCKETS or t in _CAPTURE_VENDOR_T:
        _CAPTURE_VENDOR_T[t] = _CAPTURE_VENDOR_T.get(t, 0) + 1
    else:
        _CAPTURE_VENDOR_T[0] = _CAPTURE_VENDOR_T.get(0, 0) + 1


# --------------------------------------------------------------------------- #
# the trace surface (the only code dynamo ever inlines)
# --------------------------------------------------------------------------- #
def _make_mix_wrapper() -> Any:
    """Build the patched ``mix`` method: two variants, chosen once from the frozen tag switch.

    The OFF body is the same single statement the bridge installed before tagging existed, so
    "off" is literally the old code path.  The ON body adds two python statements around it;
    ``torch.compiler.is_compiling()`` is constant-folded to ``True`` while dynamo traces, so the
    arming statement is not part of the graph (verified: 0 graph breaks).  Neither variant reads
    the environment, allocates, or touches a tensor: the tag is a process-local counter.
    """
    if _site.enabled():
        arm = _site.arm              # bound once: the wrapper runs per eager/capture call
        is_compiling = torch.compiler.is_compiling
        def mix(self, hidden_states):  # noqa: ANN001 - mirrors the vendor signature
            if not is_compiling():
                arm(self, "mix")
            return _mix_impl(self, hidden_states, _ORIG_MIX)
    else:
        def mix(self, hidden_states):  # noqa: ANN001 - mirrors the vendor signature
            return _mix_impl(self, hidden_states, _ORIG_MIX)
    return mix


def _mix_impl(module: Any, hidden_states: torch.Tensor, original: Any):
    """One opaque op call.  This is the whole trace surface.

    Three statements, all of them safe for dynamo: attribute reads, a ``None`` check and the
    op call.  No environment reads, no counters, no device probing, no ``int(shape)`` - those
    live in ``_serve`` (op body) and are invisible to tracing.  The saved vendor method is only
    reached for the one case a custom op cannot express: weights that were never prepared.
    """
    gamma = module._textgr_gamma
    if gamma is None:
        # The vendor raises here; matching it keeps a mis-sequenced load loud.
        return original(module, hidden_states)
    gate = module._textgr_gate if module.use_combine else None
    eps = float(module.config.rms_norm_eps)
    if gate is None:
        mixed = torch.ops.tileinfer.hc_mix_nogate(
            hidden_states, module._textgr_down, module._textgr_up, gamma, eps
        )
        return hidden_states, mixed, None
    mixed, injection = torch.ops.tileinfer.hc_mix(
        hidden_states, module._textgr_down, module._textgr_up, gamma, gate, eps
    )
    return hidden_states, mixed, injection


# --------------------------------------------------------------------------- #
# installation
# --------------------------------------------------------------------------- #
def install() -> Any:
    """Monkeypatch ``AscendTextGatedResidual.mix``.

    Returns a status mapping on success and **``False`` on any failure** - ``False`` is what
    ``compat_hooks.install_compat_hook`` reads as "failed", so a failed install is reported as a
    failed install instead of a green line item.  The service keeps running exactly as if
    TileInfer had not installed this, which is the only acceptable failure mode for a
    performance replacement.
    """
    global _ORIG_MIX, _PATCHED, _TARGET_CLS

    configure_from_env()  # the one and only environment read; frozen for the process
    if not _ENABLED:
        logger.info("TileInfer HC.mix: disabled by TILEINFER_DISABLE_QWEN4_HC_MIX")
        return False
    if not _kernel.available():
        logger.info("TileInfer HC.mix: triton unavailable (%s)", _kernel.unavailable_reason())
        return False
    try:
        from vllm_ascend.models.qwen4_exp import hc_fused
    except Exception as exc:  # noqa: BLE001 - vllm-ascend absent or cyclic import
        logger.info("TileInfer HC.mix: cannot import hc_fused (%s: %s)",
                    type(exc).__name__, exc)
        return False

    cls = getattr(hc_fused, "AscendTextGatedResidual", None)
    if cls is None or not hasattr(cls, "mix"):
        return False
    if _PATCHED and cls is _TARGET_CLS:
        return {"installed": True, "reason": "already installed", "idempotent": True}

    try:
        _register_ops()
    except Exception as exc:  # noqa: BLE001
        logger.warning("TileInfer HC.mix: custom op registration failed (%s: %s); "
                       "vendor path kept", type(exc).__name__, exc)
        return False

    _ORIG_MIX = cls.mix
    _TARGET_CLS = cls

    cls.mix = _make_mix_wrapper()
    _PATCHED = True
    try:  # operator-facing view: hc_mix.mode / probe_status / counters in every metrics dump
        from . import metrics as _metrics

        _metrics.record_hc_mix(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    # The fold needs *both* hooks: this one to write the deferred buffer, and
    # ``qwen4_hc_combine``'s pair head to ask for the deferral in the first place.  Asking the
    # combine bridge at the end of this install makes the two installers order-independent
    # (``compat_hooks`` installs the combine hook at bring-up but this one only when a plan
    # selects it, so "the other one already ran" is the normal case, not a guarantee).
    fold = _arm_fold_consumer()
    logger.info("TileInfer HC.mix: installed on %s.%s (fold=%s)", cls.__module__, cls.__name__,
                fold.get("armed"))
    return {
        "installed": True,
        "class": f"{cls.__module__}.{cls.__name__}",
        "band": {"t_max": _T_MAX, "t_min": _T_MIN},
        "mode": _env_mode(),
        "fold": fold,
    }


def _arm_fold_consumer() -> Dict[str, Any]:
    """Tell the combine bridge that the mix hook is now in place (no-op on any failure).

    Failure is not fatal and never silent: the returned reason lands in the install report and
    in ``state()["fold"]``.  A fold that cannot be armed simply leaves the pair head as the
    vendor wrote it, i.e. the off arm.
    """
    try:
        from . import qwen4_hc_combine as _combine_bridge

        return _combine_bridge.install_pair_hook()
    except Exception as exc:  # noqa: BLE001 - an unarmable fold is not an install failure
        return {"armed": False, "reason": f"{type(exc).__name__}: {exc}"}


def uninstall() -> bool:
    """Restore the saved original method (test/rollback helper; the service never needs it)."""
    global _PATCHED, _ORIG_MIX, _TARGET_CLS
    if not _PATCHED or _TARGET_CLS is None or _ORIG_MIX is None:
        return False
    _TARGET_CLS.mix = _ORIG_MIX
    _PATCHED = False
    return True


def counters() -> Dict[str, int]:
    return dict(_COUNTERS)


def _capture_ours_share() -> Optional[float]:
    """``ours / (ours + vendor)`` over the captured calls; ``None`` before the first capture.

    One number, because "which operator got frozen into the graph" is the only question this
    check asks, and computing it by hand from four counters is how the 9.5% share was found
    (``docs/design/textgated_residual.md`` §7.5).
    """
    ours = _COUNTERS.get("capture_ours_calls", 0)
    vendor = _COUNTERS.get("capture_vendor_calls", 0)
    total = ours + vendor
    return None if total == 0 else ours / total


def metrics() -> Dict[str, Any]:
    """The operator-facing view of this bridge (``hc_mix.*`` in the metrics dump).

    Answers the one question a serving log cannot: is this process on ``ours`` or on
    ``vendor``, and why.  ``probe_status`` is decided at startup/first-execution and never
    changes afterwards, which is exactly what makes it usable as a support signal.
    """
    if _MODE == "vendor" or _MODE_FROZEN == "vendor" or not _ENABLED:
        mode = "vendor"
    else:
        mode = "ours"
    if _CAPTURE_SAFE:
        probe = "ok"
    elif _COUNTERS.get("capture_before_probe"):
        probe = "capture_early"
    elif _COUNTERS.get("probe_failed"):
        probe = "failed"
    elif _COUNTERS.get("probe_inconclusive"):
        probe = "inconclusive"
    elif _JUDGED:
        probe = "no_capture_evidence"
    else:
        probe = "not_run"
    return {
        "mode": mode,
        "configured_mode": _MODE_SPELLING,
        "probe_status": probe,
        # In graph mode these integers were produced by the *capture* (and any eager calls),
        # never by a replay: a replay runs no Python.  Operators must not read ours_calls=3 as
        # "three executions" of a decode window.
        "counts_are_static_in_graph": True,
        "counts_note": "ours_calls/vendor_calls/fallback_* are incremented inside the custom-op "
                       "body: eager and capture only. Graph replay executes no Python, so these "
                       "do not grow in steady state - use a profiler to count kernels there.",
        "capture_safe": bool(_CAPTURE_SAFE),
        "probed": bool(_JUDGED),
        "t_max": _T_MAX,
        "t_min": _T_MIN,
        # H1: which side of the down-tiling escape this process froze at import.  Surfaced in the
        # bridge's one-line self-report so a service log answers "is the wider BM on?".
        "down_tiling": _down_tiling_state(),
        "ours_calls": _COUNTERS["ours_calls"],
        "vendor_calls": _COUNTERS["vendor_calls"],
        "fallback_shape": _COUNTERS["fallback_shape"],
        "fallback_mode": _COUNTERS["fallback_mode"],
        "fallback_capture": _COUNTERS["fallback_capture"],
        "fallback_exception": _COUNTERS["fallback_exception"],
        # The fold ("L1"), consume side: a descriptor arrived (``fold_consumed``), a folded
        # down launch returned (``fold_fired``), and the writer's own counters live in
        # ``hc_combine.fold`` -- the trigger rate is ``fold_fired / hc_combine.fold.calls``.
        "fold_consumed": _COUNTERS["fold_consumed"],
        "fold_fired": _kernel.metrics().get("fold_fired", 0),
        "fold_materialized": _combine.metrics().get("fold_materialized", 0),
        "capture_before_probe": _COUNTERS.get("capture_before_probe", 0),
        "capture_ours_calls": _COUNTERS.get("capture_ours_calls", 0),
        "capture_vendor_calls": _COUNTERS.get("capture_vendor_calls", 0),
        # Why the captured (i.e. *frozen*) part of the graph took the vendor op.  The five
        # reasons sum to ``capture_vendor_calls``; ``capture_vendor_t`` is the histogram of the
        # captured token counts behind them (0 = overflow bucket).  See design §7.5.
        "capture_vendor_out_of_band": _COUNTERS["capture_vendor_out_of_band"],
        "capture_vendor_probe_gate": _COUNTERS["capture_vendor_probe_gate"],
        "capture_vendor_shape": _COUNTERS["capture_vendor_shape"],
        "capture_vendor_exception": _COUNTERS["capture_vendor_exception"],
        "capture_vendor_mode": _COUNTERS["capture_vendor_mode"],
        "capture_vendor_t": {str(k): v for k, v in sorted(_CAPTURE_VENDOR_T.items())},
        # The one number the capture check reads: ours / (ours + vendor) over the captured calls.
        # ``None`` until a capture has happened (a replay runs no Python, so it never moves).
        "capture_ours_share": _capture_ours_share(),
        "probe_calls": _COUNTERS["probe_calls"],
        "probe_failed": _COUNTERS["probe_failed"],
        "probe_inconclusive": _COUNTERS["probe_inconclusive"],
        "probe_error": _COUNTERS["probe_error"],
        "probe_inconclusive_streak": _INCONCLUSIVE_STREAK,
        "probe_max_inconclusive": PROBE_MAX_INCONCLUSIVE,
        # P7 stage 2: how many times the stats kernel actually ran.  With the combine -> mix
        # ``rstd`` channel live this stays 0 and ``stats_kernel_skipped`` grows instead; on the
        # stage-1 / vendor path it grows.  Read inside the op body, so like the counters above it
        # does not move during graph replay.
        "stats_kernel_calls": _kernel.metrics().get("stats_kernel_calls", 0),
        "stats_kernel_skipped": _kernel.metrics().get("stats_kernel_skipped", 0),
        # MEASUREMENT ONLY (2026-12-11, hc prefetch P1/P2 on-card round): the four P9 trigger
        # counters live in ``hc_mix.metrics()`` but had no column here, so a service metrics
        # dump could not tell "switch off" from "armed but never fired".  Same numbers, no new
        # state; revert with the round's artifacts.
        "hc_prefetch": _kernel.metrics().get("hc_prefetch"),
        "hc_prefetch_calls": _kernel.metrics().get("hc_prefetch_calls", 0),
        "hc_prefetch_down_applied": _kernel.metrics().get("hc_prefetch_down_applied", 0),
        "hc_prefetch_up_applied": _kernel.metrics().get("hc_prefetch_up_applied", 0),
        "hc_prefetch_rejected_reason": _kernel.metrics().get("hc_prefetch_rejected_reason", {}),
        "trace_ts": dict(_TRACE_STATE["ts"]),
        "rstd_hints": _kernel.metrics().get("rstd_hints", 0),
        "rstd_hint_rejected": _kernel.metrics().get("rstd_hint_rejected", 0),
        "fused_hits": _fuse_channel.metrics().get("fused_hits", 0),
        "fused_misses_stale": _fuse_channel.metrics().get("fused_misses_stale", 0),
        "fused_misses_shape": _fuse_channel.metrics().get("fused_misses_shape", 0),
        # Call-site accounting (R12): which layer type / layer / phase called HC.mix.  Counts,
        # not times: pair them with the profiler's hc_mix total to split 10.11% by site.
        **_site.metrics("mix"),
    }


def state() -> Dict[str, Any]:
    return {
        "patched": _PATCHED,
        "mode": _MODE,
        "configured_mode": _MODE_SPELLING,
        "env_mode": _env_mode(),
        # H1: which side of the down-tiling escape this process froze at import; the bridge's
        # one-line self-report prints it, so a service log answers "is the wider BM on?".
        "down_tiling": _down_tiling_state(),
        "capture_safe": _CAPTURE_SAFE,
        # what the one capture probe compared and found (None until it runs)
        "capture_probe": None if _PROBE_INFO is None else dict(_PROBE_INFO),
        "probed": _JUDGED,
        "band": {"t_max": _T_MAX, "t_min": _T_MIN},
        # The captured token counts whose graph froze the vendor op; the histogram is what turns
        # "90% is vendor" into "46 of the 51 capture sizes, 24..512" (design §7.5).
        "capture_vendor_t": {str(k): v for k, v in sorted(_CAPTURE_VENDOR_T.items())},
        "capture_ours_share": _capture_ours_share(),
        "counters": counters(),
    }


def reset_for_tests() -> None:
    """Forget the sticky state without touching the class (the CPU unit tests rely on this)."""
    global _MODE, _MODE_FROZEN, _MODE_SPELLING, _ENABLED, _T_MAX, _T_MIN, _JUDGED
    global _CAPTURE_SAFE, _PROBE_INFO
    global _INCONCLUSIVE_STREAK, _NARROW
    _NARROW = True
    _MODE = "auto"
    _MODE_FROZEN = "auto"
    _ENABLED = True
    _T_MAX = DEFAULT_T_MAX
    _T_MIN = None
    _MODE_SPELLING = "decode"
    _JUDGED = False
    _INCONCLUSIVE_STREAK = 0
    _CAPTURE_SAFE = False
    _PROBE_INFO = None
    _CAPTURE_VENDOR_T.clear()
    _site.reset_for_tests()
    for key in _COUNTERS:
        _COUNTERS[key] = 0
