"""Qwen4 ``HC.combine`` bridge: replace ``AscendTextGatedResidual.combine`` with our kernel.

The call site
-------------
``vllm_ascend/models/qwen4_exp/hc_fused.py:92`` ::

    def combine(self, hidden_states, block_output, injection):
        if not getattr(self, "_textgr_enabled", True):
            return super().combine(hidden_states, block_output, injection)
        return combine_final(hidden_states, block_output, injection, self.hc_count)

and ``combine_final`` (``hc.py:541``) calls the custom op
``torch.ops.vllm.qwen4_exp_ascend_hc_combine_final``, which wraps
``_hc_combine_final_kernel`` (``hc.py:439``).  There are **two** callers and both go through the
*method*: ``hc_fused.py:96`` (the layer's own ``combine``/``combine_and_mix``) and
``mtp.py:228`` (``layer.mlp_hyper_connection.combine(...)``).  So patching the method once covers
both, which is why this is the primary patch point.

The ``_textgr_enabled`` early-out is **copied, not swallowed**: when the module was built without
the CANN operator it falls through to ``super().combine`` -- i.e. the *upstream vLLM* path
(``vllm/models/qwen4_exp/amd/hyperconnection.py``), which is a different numeric path from the
Ascend Triton kernel.  Serving that case from our kernel would be a behaviour change on a
configuration we never measured.

Two patch points, either one failing is not fatal
-------------------------------------------------
1. **primary** -- ``AscendTextGatedResidual.combine``: covers ``hc_fused.py:96`` and ``mtp.py:228``
   (the MTP layer calls the method too).  Restored verbatim by :func:`uninstall`.
2. **redundant** -- the module attribute ``vllm_ascend.ops.triton.qwen4_exp.hc._hc_combine_final``.
   It is the python function behind the vendor custom op.  Measured caveat, stated up front:
   ``direct_register_custom_op`` captured that object at import, so re-binding the module
   attribute does **not** change the registered op -- this point only covers a *direct* caller of
   the module name (there is none today).  It is installed anyway because it is the only
   python-level name left, it costs nothing, and it is the spot a future vendor refactor would
   start calling; the primary point is what actually carries the coverage.

Env (all read **once**, in ``install()``; nothing on the trace surface touches ``os.environ``)
---------------------------------------------------------------------------------------------
=========================================  ==================================================
``TILEINFER_DISABLE_QWEN4_HC_COMBINE=1``   no hook at all: the vendor module is never even
                                           imported by this bridge (``compat_hooks`` skips it
                                           first), the class is never touched
``TILEINFER_QWEN4_HC_COMBINE=0|1``         explicit arm.  **Default ON** (``_DEFAULT_ON = True``,
                                           measured faster and bitwise): with no variable set the
                                           band is patched; ``=0`` returns to the vendor path, which
                                           is literally the untouched method
``TILEINFER_QWEN4_HC_COMBINE=auto|ours``   the two explicit arms (``ours`` ignores the band)
``TILEINFER_QWEN4_HC_COMBINE_MIN_T=<int>`` the band's lower edge (default ``1``: decode T=1 does
                                           not lose, 1.977 vs 1.988 us)
=========================================  ==================================================

The epilogue fold (``TILEINFER_QWEN4_HC_COMBINE_FOLD``, **default off**)
-----------------------------------------------------------------------
==============================  =====================================================
unset / ``=0``                   **off**: ``combine_and_mix`` is not touched at all,
                                 every ``combine`` launches, byte for byte
``=1``                           fold on: ``T == 1`` pairs defer the combine's write
                                 into the next ``HC.mix``'s ``_hc_down`` prologue
==============================  =====================================================

The switch itself lives in the provider (``hc_combine.fold_mode``: one reader, one fail-closed
rule, one warning) -- this bridge only *consumes* it, because a fold needs a third patch point:

3. **pair head** -- ``AscendTextGatedResidual.combine_and_mix``.  It is the only place where a
   combine's output is guaranteed to be consumed by the very next op and by nothing else; a bare
   ``combine`` is read immediately by the PLE branch, the deepstack add, the PP transport and
   ``mtp.py:228``, so those keep launching.  Installed **only** when the fold switch is on *and*
   both this bridge and ``bridge/qwen4_hc.py`` have patched (``_arm_fold``): with the fold off the
   vendor method is what runs, and there is no "installed but inert" third state.

Armed, the pair head calls the combine with ``defer=True`` -- a **python literal**, so dynamo
folds it into the FX graph as a constant -- and the deferral is decided in the op body from the
frozen switch and the shape.  ``T == 1`` is the only legal band (see ``hc_combine``'s docstring);
anything else counts ``fold_rejected_band`` and launches.  A forced ``..._COMBINE_TL`` arm wins
and the fold stands down (``fold_rejected_tl``), so the two A/B arms never share one call.

Fail-closed
-----------
``install()`` runs the provider's install-time probe **before** any substitution: six cases
(``T in {1, 64, 3840}``, ``injection=None``, an fp32 injection, a non-contiguous ``stride(0)``)
compared with ``torch.equal`` -- not an ULP threshold -- plus a capture/replay of a captured call.
A ``failed`` verdict leaves the vendor path completely unwired (the method is not replaced, the
module attribute is not touched).  A ``deferred`` verdict (no device in this process, e.g. the API
server) still patches, and the op body re-probes on its first real call, delegating until it
passes -- the same rule ``bridge/qwen4_hc.py`` and ``bridge/qwen4_moe_init.py`` use.

Why an opaque custom op (and why nothing happens on the trace surface)
---------------------------------------------------------------------
``HC_COMBINE_RETRACTION.md``'s crash was a probe writing a log file **inside the traced function
body**, not monkeypatching per se.  So: dynamo sees exactly one ``torch.ops.tileinfer.*`` node
(``torch.library.custom_op`` + ``register_fake``), and ``_combine_impl`` contains three statements
-- an attribute read, a frozen-constant check and the op call.  Every decision (band, shape,
probe, capture verdict, counters) lives in the op body, which never runs during tracing or
replay.  There is no ``.item()``, no allocation, no logging and no device query on that surface.

Layering: L5 (``bridge/``) -- the only place allowed to import vllm-ascend, and it does so inside
``install()`` so a CPU box or a bare ``import tileinfer`` never touches the engine.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

import torch

from ..providers.capability import hc_combine
from . import qwen4_hc_site as _site
from . import qwen4_hc_stats_channel as _channel

logger = logging.getLogger("tileinfer.bridge.qwen4_hc_combine")

__all__ = [
    "install",
    "uninstall",
    "metrics",
    "state",
    "enabled",
    "configure_from_env",
    "reset_for_tests",
    "_combine_impl",
    "_register_ops",
]

#: Default **on** since the independent check and the service-level attribution both landed:
#: bitwise 8/8 ``torch.equal`` (31.46M elements; a 1-ULP counter-example is still caught), the OFF
#: arm's bytecode is identical to pristine, and the profiler shows the vendor
#: ``_hc_combine_final_kernel`` **134.2 us -> 98.81 us (0.736)** on a real 4K prefill with our
#: kernel taking its place (160 calls in the window).  ``TILEINFER_QWEN4_HC_COMBINE=0`` and
#: ``TILEINFER_DISABLE_QWEN4_HC_COMBINE=1`` both return the vendor path, the latter without even
#: importing the vendor module.
#:
#: Scope note (2026-12-11 effectiveness review, ``docs/topics/step_ledger.md``
#: §4.1): this flag arms the **bridge** -- the Triton ``HC.combine`` replacement *and* the P7
#: stats channel it feeds -- and the review explicitly keeps both ("hc_combine 保持 Triton 是
#: 对的").  It is **not** the TileLang-carrier switch: that one lives in
#: ``providers/capability/hc_combine.py::tl_mode`` (``TILEINFER_QWEN4_HC_COMBINE_TL``) and was
#: reverted to **default off** (A/B-only), because the TL plain band was unreachable behind the
#: stats channel.  Do not read this constant as the TL default.
_DEFAULT_ON = True

_ENV = "TILEINFER_QWEN4_HC_COMBINE"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_HC_COMBINE"
_TMIN_ENV = "TILEINFER_QWEN4_HC_COMBINE_MIN_T"
#: P7 **stage 2** (fused ``rstd`` for ``HC.mix``).  Its own three switches, all read once here:
#: ====================================  ============================================
#: ``..._FUSE=0|1``                      explicit arm of the channel.  Default **1** (on,
#:                                       ``_FUSE_DEFAULT_ON``): the channel is only ever
#:                                       written when this is on *and* the stage-1
#:                                       replacement itself is armed
#: ``TILEINFER_DISABLE_..._FUSE=1``      hard off: the combine kernel does not even compute
#:                                       the sums, i.e. literally stage 1
#: ``..._FUSE_STRICT=1``                 device-stamp check on every consume (syncs; tests)
#: ``..._FUSE_T_MAX=<int>``              the static buffer's token capacity (default 16384)
#: ====================================  ============================================
_FUSE_ENV = "TILEINFER_QWEN4_HC_COMBINE_FUSE"
_FUSE_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE"
_FUSE_STRICT_ENV = "TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT"
_FUSE_TMAX_ENV = "TILEINFER_QWEN4_HC_COMBINE_FUSE_T_MAX"

_TARGET_MODULE = "vllm_ascend.models.qwen4_exp.hc_fused"
_TARGET_CLASS = "AscendTextGatedResidual"
_TARGET_METHOD = "combine"
#: The fold's patch point: ``combine_and_mix`` is the only place in the vendor model where a
#: combine's output is guaranteed to be consumed by the *next* op and by nothing else.
_PAIR_METHOD = "combine_and_mix"
#: The fold's switch, owned by the provider (one reader, one logger, one fail-closed rule):
#: ``hc_combine.fold_mode()``.  Named here so this module can name it in the report.
_FOLD_ENV = hc_combine._FOLD_ENV
_HC_MODULE = "vllm_ascend.ops.triton.qwen4_exp.hc"
_HC_FUNCTION = "_hc_combine_final"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_VALID_MODES = ("vendor", "auto", "ours")

_MODE = "vendor"
_MODE_FROZEN = "vendor"
_ENABLED = False
_T_MIN = hc_combine.DEFAULT_T_MIN
_T_MAX: Optional[int] = hc_combine.T_MAX

#: Stage 2 is **on by default** and additionally requires stage 1 to be armed: the channel is
#: written by *our* combine kernel, so with the vendor combine running there is nothing to read.
#:
#: Flipped after the device-keyed fix (``290ade3``) and a re-run of the same service protocol:
#: both ranks now drop from 80 to **2** ``_hc_stats_kernel`` calls per 4K prefill, and the
#: fixed-set delta is **-8.666 ms / 4K forward** (TP=2 combined; -8.466 from the removed stats
#: kernels, +0.169 from the extra work inside combine, residual -0.369 ms = 0.183%).  The 2
#: survivors are not a geometry the channel cannot serve -- their input shapes are identical to
#: the fused ones -- they are the 2 ``try_consume`` calls per forward that land on an already
#: consumed slot (the same write read by a second consumer).  Those fall back bitwise, so the
#: steady state trades 2 x 53 us to save 78 x 53 us; do not "fix" that without a new measurement.
_FUSE_DEFAULT_ON = True
_FUSE_ENABLED = False
_FUSE_ARMED = False
_FUSE_REASON = "not configured"
_FUSE_T_MAX = _channel.DEFAULT_T_MAX
_FUSE_STRICT = False

_INSTALLED = False
_PATCHED = False
_ORIG_METHOD: Optional[Any] = None
_ORIG_HC_FUNC: Optional[Any] = None
_TARGET_CLS: Optional[Any] = None
_HC_MOD: Optional[Any] = None
_REPORT: Dict[str, Any] = {}
_VENDOR_META: Dict[str, Any] = {}
_OPS_REGISTERED = False
_BAD_MODE_LOGGED = False

#: The fold's pair head: saved vendor method, patch flag, and the frozen "is it armed" bit.
#: ``_FOLD_ARMED`` is what ``qwen4_hc`` asks before letting a descriptor through, so the two
#: bridges cannot disagree about whether the pair head is patched.
_ORIG_CAM: Optional[Any] = None
_PAIR_WRAPPER: Optional[Any] = None
_PAIR_PATCHED = False
_FOLD_ARMED = False
_FOLD_REASON = "not configured"

_COUNTERS: Dict[str, int] = {
    #: an unparseable ``TILEINFER_QWEN4_HC_COMBINE`` value: fail-closed to vendor, counted once
    "bad_mode": 0,
    "fuse_bad_mode": 0,
    "install_calls": 0,
    "patched_method": 0,
    "patched_module_func": 0,
}


# --------------------------------------------------------------------------- #
# environment (the only place that reads it)
# --------------------------------------------------------------------------- #
def _env_mode() -> str:
    """Parse ``TILEINFER_QWEN4_HC_COMBINE`` strictly; an unknown value means **vendor**.

    A typo must not silently mean "on": a mis-spelled A/B arm would otherwise put an unproven
    path in the serving graph.  Unset/empty means ``auto`` only when ``_DEFAULT_ON`` says so.
    """
    global _BAD_MODE_LOGGED
    raw = os.environ.get(_ENV)
    if raw is None or not str(raw).strip():
        return "auto" if _DEFAULT_ON else "vendor"
    value = str(raw).strip().lower()
    if value in _VALID_MODES:
        return value
    if value in _TRUE:
        return "auto"
    if value in _FALSE:
        return "vendor"
    if not _BAD_MODE_LOGGED:
        _BAD_MODE_LOGGED = True
        _COUNTERS["bad_mode"] += 1
        logger.warning(
            "TileInfer HC.combine: invalid %s=%r; known values are %s, 0/1 or "
            "auto/ours/vendor - using the vendor path",
            _ENV, raw, sorted(_VALID_MODES),
        )
    return "vendor"


def _env_fuse() -> bool:
    """``TILEINFER_QWEN4_HC_COMBINE_FUSE``: explicit 0/1, default **on** (``_FUSE_DEFAULT_ON``).

    Same fail-closed rule as ``_env_mode``: an unparseable value means "off" and is counted,
    because a mis-spelled arm must never put an unvalidated channel into a serving graph.
    """
    global _COUNTERS
    raw = os.environ.get(_FUSE_ENV)
    if raw is None or not str(raw).strip():
        return bool(_FUSE_DEFAULT_ON)
    value = str(raw).strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    _COUNTERS["fuse_bad_mode"] += 1
    logger.warning(
        "TileInfer HC.combine fuse: invalid %s=%r; known values are 0/1 - keeping it off",
        _FUSE_ENV, raw,
    )
    return False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return int(default)
    try:
        return int(raw)
    except ValueError:
        logger.warning("TileInfer HC.combine: ignoring non-integer %s=%r", name, raw)
        return int(default)


def configure_from_env() -> Dict[str, Any]:
    """Read every switch **once** and freeze it into module state (and into the provider).

    Kept off the trace surface on purpose: dynamo constant-folds ``os.environ.get``, so a
    "hot-switchable A/B" read there would silently stop being switchable.
    """
    global _MODE, _MODE_FROZEN, _ENABLED, _T_MIN, _T_MAX
    global _FUSE_ENABLED, _FUSE_ARMED, _FUSE_REASON, _FUSE_T_MAX, _FUSE_STRICT
    disabled = os.environ.get(_DISABLE_ENV, "").strip().lower() in _TRUE
    mode = "vendor" if disabled else _env_mode()
    _MODE = _MODE_FROZEN = mode
    _ENABLED = mode != "vendor"
    _T_MIN = _env_int(_TMIN_ENV, hc_combine.DEFAULT_T_MIN)
    _T_MAX = hc_combine.T_MAX
    hc_combine.configure(mode, t_min=_T_MIN, t_max=_T_MAX)

    # ---- stage 2 (fuse) switches -------------------------------------------------------- #
    fuse_off = os.environ.get(_FUSE_DISABLE_ENV, "").strip().lower() in _TRUE
    _FUSE_ENABLED = False if fuse_off else _env_fuse()
    _FUSE_T_MAX = max(1, _env_int(_FUSE_TMAX_ENV, _channel.DEFAULT_T_MAX))
    _FUSE_STRICT = os.environ.get(_FUSE_STRICT_ENV, "").strip().lower() in _TRUE
    if fuse_off:
        _FUSE_REASON = f"disabled by {_FUSE_DISABLE_ENV}"
    elif not _FUSE_ENABLED:
        _FUSE_REASON = f"explicitly disabled: {_FUSE_ENV}=0 (needs {_ENV}=1 too)"
    elif not _ENABLED:
        _FUSE_REASON = f"stage 1 is not armed ({_ENV}={_MODE_FROZEN}); the channel needs our combine"
    else:
        _FUSE_REASON = "requested"
    _FUSE_ARMED = bool(_FUSE_ENABLED and _ENABLED)
    tags = _site.configure_from_env()  # same one read, same frozen switch as HC.mix
    return {
        "mode": _MODE_FROZEN,
        "enabled": _ENABLED,
        "disabled_by": _DISABLE_ENV if disabled else "",
        "t_min": _T_MIN,
        "t_max": _T_MAX,
        "fuse_env": _FUSE_ENABLED,
        "fuse_armed": _FUSE_ARMED,
        "fuse_reason": _FUSE_REASON,
        "fuse_t_max": _FUSE_T_MAX,
        "fuse_strict": _FUSE_STRICT,
        **tags,
    }


def enabled() -> bool:
    """Whether the replacement is armed (frozen switch)."""
    return _ENABLED


# --------------------------------------------------------------------------- #
# the trace surface (the only code dynamo ever inlines)
# --------------------------------------------------------------------------- #
def _combine_impl(module: Any, hidden_states: torch.Tensor, block_output: torch.Tensor,
                  injection: Optional[torch.Tensor], original: Any, defer: bool = False):
    """One opaque op call.  This is the whole trace surface.

    Three statements, all safe for dynamo: an attribute read (``_textgr_enabled``), a check of
    **frozen python constants**, and the op call.  No environment read, no counter, no device
    query, no ``int(shape)`` -- those live in the op body (``hc_combine.serve``) and are
    invisible to tracing.  The saved vendor method is reached only for the two cases a custom op
    must not express: the module fell back to *upstream* vLLM (``_textgr_enabled`` false), or
    this process is on the vendor arm.

    ``defer`` (fold) is a **literal** at its only call site (:func:`_make_pair_wrapper`, whose
    next statement is ``self.mix``), so dynamo folds it into the graph as a constant.  It says
    "a mix consumes this call immediately"; whether it actually defers is decided in the op body
    from the frozen switch and the shape.
    """
    if not getattr(module, "_textgr_enabled", True):
        return original(module, hidden_states, block_output, injection)
    if not _ENABLED or _MODE_FROZEN == "vendor":
        return original(module, hidden_states, block_output, injection)
    # The mix paired with this site has a gate iff its ``_textgr_gate`` exists -- the same read
    # ``_mix_impl`` makes (``module._textgr_gate if module.use_combine else None``).  A python
    # constant on the trace surface, like ``_module_eps`` below; it is what lets the provider
    # skip the dead decode-band stats write per **site** while the gate-less final mixer keeps
    # its channel hit.
    has_gate = getattr(module, "_textgr_gate", None) is not None
    # The pre-2026-12-11 call site, argument for argument, plus the site's gate presence.
    return torch.ops.tileinfer.hc_combine_final(
        hidden_states, block_output, injection, int(module.hc_count), has_gate,
        _module_eps(module), defer
    )


def _module_eps(module: Any) -> float:
    """The module's ``rms_norm_eps``, or ``-1.0`` when it cannot be read.

    Read on the trace surface on purpose: it is a **python constant** (``_mix_impl`` reads the
    same attribute one call later, so this is the established pattern), it is constant-folded
    into the graph, and it is only used to publish ``rstd`` for stage 2.  ``-1.0`` means "do not
    publish": every mix then computes ``rstd`` itself, i.e. the stage-1 behaviour.
    """
    config = getattr(module, "config", None)
    if config is None:
        return -1.0
    value = getattr(config, "rms_norm_eps", None)
    # ``isinstance`` on a python constant, not a ``try``: this function is inlined by dynamo on
    # the trace surface, and an exception there is a graph break, not a fallback.
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return -1.0
    return float(value)


# --------------------------------------------------------------------------- #
# torch.library custom op: one node for dynamo, and a real capture-time branch
# --------------------------------------------------------------------------- #
def _register_ops() -> None:
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    @torch.library.custom_op("tileinfer::hc_combine_final", mutates_args=())
    def hc_combine_final(
        residual: torch.Tensor,
        block_output: torch.Tensor,
        injection: Optional[torch.Tensor],
        hc_count: int,
        has_gate: bool,
        eps: float = -1.0,
        defer: bool = False,
    ) -> torch.Tensor:
        # Call-site accounting only (R12): the tagged module was armed by the patched
        # ``combine`` just before this op call.  No tag reaches ``hc_combine.serve``, no tensor
        # and no device sync -- just process-local integers.
        _site.record("combine", int(residual.shape[0]))
        return hc_combine.serve(residual, block_output, injection, int(hc_count),
                                float(eps), has_gate=bool(has_gate), defer=bool(defer))

    @hc_combine_final.register_fake
    def _(residual, block_output, injection, hc_count, has_gate, eps=-1.0, defer=False):
        # shape/dtype only - never a data read, so it also works under dynamic shapes.
        # ``defer=True`` is the same allocation with the write moved to the consumer, so the
        # fake signature does not change: a folded call still returns a real ``[T, D]`` buffer.
        return residual.new_empty(residual.shape)

    _OPS_REGISTERED = True


# --------------------------------------------------------------------------- #
# vendor metadata (recorded, never judged - design §5.4)
# --------------------------------------------------------------------------- #
def _vendor_meta(hc_mod: Any) -> Dict[str, Any]:
    """Log which vendor kernel this process is replacing: block size + source hash.

    Not part of any decision: the pass/fail verdict belongs to the ``torch.equal`` probe alone.
    It exists so that after a vendor upgrade the service log answers "did the thing we replaced
    change?" without a second investigation.
    """
    meta: Dict[str, Any] = {}
    try:
        meta["block_size"] = int(getattr(hc_mod, "_HC_COMBINE_FINAL_BLOCK_SIZE", -1))
    except Exception as exc:  # noqa: BLE001 - reporting must never break install
        meta["block_size"] = f"unreadable: {type(exc).__name__}"
    try:
        import hashlib
        import inspect
        import textwrap

        kernel = getattr(hc_mod, "_hc_combine_final_kernel", None)
        fn = getattr(kernel, "fn", kernel)  # triton JITFunction wraps the python function
        source = textwrap.dedent(inspect.getsource(fn))
        meta["kernel_sha256"] = hashlib.sha256(source.encode("utf-8")).hexdigest()
        meta["kernel_lines"] = len(source.splitlines())
    except Exception as exc:  # noqa: BLE001
        meta["kernel_sha256"] = f"unreadable: {type(exc).__name__}: {exc}"
    return meta


# --------------------------------------------------------------------------- #
# the two patch points
# --------------------------------------------------------------------------- #
def _install_patches(cls: Any, hc_mod: Any) -> Dict[str, Any]:
    """Replace the method (primary) and the module-level function (redundant), independently.

    "Either one failing is not fatal" is literal: each substitution is guarded on its own and the
    report says which one took.  The method is what covers both real call sites.
    """
    global _ORIG_METHOD, _ORIG_HC_FUNC, _TARGET_CLS, _HC_MOD, _PATCHED, _INSTALLED
    out: Dict[str, Any] = {"method": False, "module_func": False, "errors": {}}

    _ORIG_METHOD = cls.combine
    _TARGET_CLS = cls
    _HC_MOD = hc_mod

    combine = _make_combine_wrapper()

    try:
        cls.combine = combine
        out["method"] = cls.combine is combine
        if out["method"]:
            _PATCHED = True
            _COUNTERS["patched_method"] = 1
    except Exception as exc:  # noqa: BLE001 - a failed patch leaves the vendor method in place
        out["errors"]["method"] = f"{type(exc).__name__}: {exc}"

    try:
        original = getattr(hc_mod, _HC_FUNCTION, None)
        if not callable(original):
            raise RuntimeError(f"{_HC_MODULE}.{_HC_FUNCTION} is not callable")
        _ORIG_HC_FUNC = original

        def _hc_combine_final(residual, block_output, injection, hc_count):
            return _module_impl(residual, block_output, injection, hc_count)

        setattr(hc_mod, _HC_FUNCTION, _hc_combine_final)
        out["module_func"] = getattr(hc_mod, _HC_FUNCTION, None) is _hc_combine_final
        if out["module_func"]:
            _COUNTERS["patched_module_func"] = 1
    except Exception as exc:  # noqa: BLE001
        out["errors"]["module_func"] = f"{type(exc).__name__}: {exc}"

    _INSTALLED = bool(out["method"] or out["module_func"])
    return out


def _make_combine_wrapper() -> Any:
    """The patched ``combine``: OFF is the old body verbatim, ON adds the arming statements.

    Same construction as ``qwen4_hc._make_mix_wrapper``; ``torch.compiler.is_compiling()`` is
    constant-folded while dynamo traces, so the graph sees only ``_combine_impl`` as before.
    """
    if _site.enabled():
        arm = _site.arm              # bound once: the wrapper runs per eager/capture call
        is_compiling = torch.compiler.is_compiling
        def combine(self, hidden_states, block_output, injection):  # noqa: ANN001
            if not is_compiling():
                arm(self, "combine")
            return _combine_impl(self, hidden_states, block_output, injection, _ORIG_METHOD)
    else:
        def combine(self, hidden_states, block_output, injection):  # noqa: ANN001
            return _combine_impl(self, hidden_states, block_output, injection, _ORIG_METHOD)
    return combine


def _module_impl(residual, block_output, injection, hc_count):
    """Redundant entry point: one opaque op call, or the saved vendor function.

    See the module docstring for the measured caveat: the registered vendor op captured the
    original object at import, so this only covers a direct caller of the module name.
    """
    if not _ENABLED or _MODE_FROZEN == "vendor":
        if _ORIG_HC_FUNC is None:  # unreachable while patched; a clear error beats a None call
            raise RuntimeError("hc_combine: the saved vendor function was never captured")
        return _ORIG_HC_FUNC(residual, block_output, injection, int(hc_count))
    # This entry point has no module, hence no ``rms_norm_eps`` and no gate: ``eps=-1`` keeps
    # stage 2 off for it (nothing is published, every mix computes rstd itself), and
    # ``has_gate=False`` is the safe "write if a channel somehow exists" answer.  It covers no
    # live caller today - see the module docstring.  It also has no module to tag: drop any stale
    # arm so the op body counts ``unknown`` rather than the previous module's layer.
    _site.clear_arm("combine")
    return torch.ops.tileinfer.hc_combine_final(
        residual, block_output, injection, int(hc_count), False, -1.0, False
    )


# --------------------------------------------------------------------------- #
# the fold's pair head (third patch point, installed only while the fold is armed)
# --------------------------------------------------------------------------- #
def _make_pair_wrapper() -> Any:
    """The patched ``combine_and_mix``: the vendor's own body, with one literal added.

    The vendor method is three lines -- ``combine()`` then ``mix()`` -- and **nothing between
    them reads the combined buffer**, which is the entire safety argument for deferring the write:
    the mix it hands the buffer to is the only consumer, and it runs immediately.  That is not
    true of a bare ``combine`` (the PLE branch, the deepstack add and the PP transport all read
    the result), so those call sites keep launching -- they go through :func:`_make_combine_wrapper`
    with ``defer=False``.

    ``defer=True`` is a python literal here and ``mix`` is looked up on the instance, so the
    *patched* mix (``bridge/qwen4_hc.py``) is what consumes it.  With the mix hook absent this
    wrapper is never installed (see :func:`_arm_fold`), so a deferred buffer can never reach a
    reader that would not write it.
    """
    if _site.enabled():
        arm = _site.arm
        is_compiling = torch.compiler.is_compiling

        def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):  # noqa: ANN001
            if not getattr(self, "_textgr_enabled", True):
                return _ORIG_CAM(self, hidden_states, prev_block_output, prev_injection)
            if not is_compiling():
                arm(self, "combine")
            hidden_states = _combine_impl(self, hidden_states, prev_block_output,
                                          prev_injection, _ORIG_METHOD, True)
            return self.mix(hidden_states)
    else:
        def combine_and_mix(self, hidden_states, prev_block_output, prev_injection):  # noqa: ANN001
            if not getattr(self, "_textgr_enabled", True):
                return _ORIG_CAM(self, hidden_states, prev_block_output, prev_injection)
            hidden_states = _combine_impl(self, hidden_states, prev_block_output,
                                          prev_injection, _ORIG_METHOD, True)
            return self.mix(hidden_states)
    return combine_and_mix


def fold_armed() -> bool:
    """Whether the pair head is patched, i.e. whether a call can ask to defer at all."""
    return bool(_FOLD_ARMED)


def _arm_fold() -> Dict[str, Any]:
    """Patch ``combine_and_mix`` iff the switch is on **and** both hooks are ours.  Idempotent.

    The three conditions are the whole safety story: the fold needs a writer that can defer
    (this module's combine), a consumer that will write (``HC.mix``), and the switch.  Any one
    missing and the pair head is left as the vendor wrote it, so the off arm is *literally* the
    vendor method -- there is no "installed but inert" third state.
    """
    global _ORIG_CAM, _PAIR_WRAPPER, _PAIR_PATCHED, _FOLD_ARMED, _FOLD_REASON
    reason = "requested"
    cls = _TARGET_CLS
    if not hc_combine.fold_enabled():
        _FOLD_REASON = f"{_FOLD_ENV} is off (the default)"
        return {"armed": False, "reason": _FOLD_REASON}
    if not _INSTALLED or cls is None:
        _FOLD_REASON = "stage 1 did not install; nothing could defer"
        return {"armed": False, "reason": _FOLD_REASON}
    try:
        from . import qwen4_hc as _mix_bridge

        mix_patched = bool(_mix_bridge.state().get("patched"))
    except Exception as exc:  # noqa: BLE001 - an unreadable mix bridge is a "no"
        mix_patched = False
        reason = f"cannot read the HC.mix bridge ({type(exc).__name__}: {exc})"
    if not mix_patched:
        _FOLD_REASON = ("the HC.mix hook is not armed; a deferred buffer would never be written"
                        if reason == "requested" else reason)
        return {"armed": False, "reason": _FOLD_REASON}
    if _PAIR_PATCHED and _PAIR_WRAPPER is not None and \
            getattr(cls, _PAIR_METHOD, None) is _PAIR_WRAPPER:
        return {"armed": True, "reason": "already installed", "idempotent": True}
    if not hasattr(cls, _PAIR_METHOD):
        _FOLD_REASON = f"{_TARGET_CLASS}.{_PAIR_METHOD} not found"
        return {"armed": False, "reason": _FOLD_REASON}
    _ORIG_CAM = getattr(cls, _PAIR_METHOD)
    wrapper = _make_pair_wrapper()
    try:
        setattr(cls, _PAIR_METHOD, wrapper)
    except Exception as exc:  # noqa: BLE001 - a failed patch leaves the vendor method in place
        _FOLD_REASON = f"patch failed ({type(exc).__name__}: {exc})"
        return {"armed": False, "reason": _FOLD_REASON}
    _PAIR_WRAPPER = wrapper
    _PAIR_PATCHED = getattr(cls, _PAIR_METHOD) is wrapper
    _FOLD_ARMED = bool(_PAIR_PATCHED)
    _FOLD_REASON = reason if _FOLD_ARMED else f"patch did not take ({_TARGET_CLASS}.{_PAIR_METHOD})"
    return {"armed": _FOLD_ARMED, "reason": _FOLD_REASON,
            "band_t": hc_combine.fold_mode()}


def install_pair_hook() -> Dict[str, Any]:
    """Public, idempotent entry point for the *other* installer (import-order independent).

    ``qwen4_hc`` (the mix bridge) calls this at the end of its own ``install()`` when it patches,
    and this module calls it at the end of its ``install()``.  Whichever runs last sees both
    hooks and arms the pair; whichever runs first reports ``armed: False`` with a reason instead
    of pretending.  ``reset_for_tests`` / ``uninstall`` undo it.
    """
    return _arm_fold()


# --------------------------------------------------------------------------- #
# stage 2: arming the channel
# --------------------------------------------------------------------------- #
def _arm_fuse() -> Dict[str, Any]:
    """Arm or disarm the ``rstd`` channel to match the switches **and** the real install.

    Armed means: stage 1 patched (so *our* combine kernel is the writer) and the fuse switch on.
    Disarming installs no channel at all, and then ``serve`` never asks for one -- which is what
    makes "fuse off" literally stage 1 rather than stage 1 plus two dead counters.
    """
    global _FUSE_ARMED, _FUSE_REASON
    wanted = bool(_FUSE_ENABLED and _INSTALLED)
    if not wanted:
        _FUSE_ARMED = False
        if _FUSE_ENABLED and not _INSTALLED:
            _FUSE_REASON = "stage 1 did not install; nothing would write the channel"
        _channel.configure(enabled=False, reason=_FUSE_REASON)
        hc_combine.set_stats_channel(None)
        return {"armed": False, "reason": _FUSE_REASON}
    info = _channel.configure(enabled=True, t_max=_FUSE_T_MAX, strict=_FUSE_STRICT,
                              reason="armed")
    _FUSE_ARMED = True
    hc_combine.set_stats_channel(_channel)
    info["prewarmed"] = bool(_channel.prewarm())
    # One slot per device, not one per process: the TP=1 bug was a channel built on npu:0 while
    # this rank's residual lived on npu:1 (P7S2_VERIFY.md §5.4).  Report the whole set so a
    # service dump shows both devices got a buffer.
    info["prewarmed_devices"] = [str(dev) for dev in _channel.devices()]
    return info


# --------------------------------------------------------------------------- #
# install / uninstall
# --------------------------------------------------------------------------- #
def install() -> Any:
    """Patch the two points, but only after the bitwise probe passed.  Idempotent.

    A **disabled** install returns a mapping with ``installed: False`` and a reason that starts
    with "disabled by ..." -- that is what ``compat_hooks.install_bringup_hooks`` reads as
    "deliberately off" (not as a failure), and what the self-report turns into
    ``requested-but-not-installed`` when the env asked for it.  A **failed** install returns the
    same shape with the probe verdict attached.
    """
    global _REPORT, _VENDOR_META
    _COUNTERS["install_calls"] += 1
    env = configure_from_env()
    if not _ENABLED:
        # Two different "off"s, and the report must not blur them: an operator's hard disable is
        # a rollback, an unset switch is the default.  ``compat_hooks`` already words the first
        # one that way; saying the same thing here keeps the direct-install path honest too.
        reason = (
            f"disabled by {_DISABLE_ENV}" if env.get("disabled_by")
            else f"disabled by default: set {_ENV}=1 to opt in (mode={_MODE_FROZEN})"
        )
        _channel.configure(enabled=False, reason=f"stage 1 off ({reason})")
        _REPORT = {"installed": False, "reason": reason, **env, "fuse": _arm_fuse()}
        logger.info("TileInfer HC.combine: %s", _REPORT["reason"])
        return _REPORT
    ok, why = hc_combine.available()
    if not ok:
        _REPORT = {"installed": False, "reason": why, **env}
        return _REPORT

    # The vendor module is imported only after the two checks above: a disabled or unsupported
    # process must not even load vllm-ascend's qwen4 HC tree.
    try:
        from vllm_ascend.models.qwen4_exp import hc_fused
        from vllm_ascend.ops.triton.qwen4_exp import hc as hc_mod
    except Exception as exc:  # noqa: BLE001 - vllm-ascend absent or a cyclic import
        _REPORT = {"installed": False,
                   "reason": f"cannot import the vendor HC modules "
                             f"({type(exc).__name__}: {exc})",
                   **env}
        return _REPORT

    cls = getattr(hc_fused, _TARGET_CLASS, None)
    if cls is None or not hasattr(cls, _TARGET_METHOD):
        _REPORT = {"installed": False,
                   "reason": f"{_TARGET_MODULE}.{_TARGET_CLASS}.{_TARGET_METHOD} not found",
                   **env}
        return _REPORT
    vendor_fn = getattr(hc_mod, "combine_final", None)
    if not callable(vendor_fn):
        _REPORT = {"installed": False,
                   "reason": f"{_HC_MODULE}.combine_final is not callable", **env}
        return _REPORT
    if _INSTALLED and cls is _TARGET_CLS:
        return {"installed": True, "reason": "already installed", "idempotent": True,
                "fold": {"armed": fold_armed(), "reason": _FOLD_REASON},
                "probe": hc_combine.metrics().get("probe"), **env}

    try:
        _register_ops()
    except Exception as exc:  # noqa: BLE001
        _REPORT = {"installed": False,
                   "reason": f"custom op registration failed ({type(exc).__name__}: {exc})",
                   **env}
        return _REPORT

    hc_combine.set_vendor(vendor_fn)
    _VENDOR_META = _vendor_meta(hc_mod)
    try:
        probe = hc_combine.probe()
    except Exception as exc:  # noqa: BLE001 - a broken probe must never break a start-up
        probe = {"verdict": "deferred", "reason": f"{type(exc).__name__}: {exc}"}
    if probe.get("verdict") == "failed":
        _REPORT = {"installed": False, "probe": probe, "vendor": dict(_VENDOR_META),
                   "reason": "install-time bitwise probe FAILED -> vendor (nothing is patched)",
                   "fuse": _arm_fuse(), **env}
        logger.warning("TileInfer HC.combine: %s", _REPORT["reason"])
        return _REPORT

    try:
        patches = _install_patches(cls, hc_mod)
    except Exception as exc:  # noqa: BLE001 - a failed patch must leave the vendor path intact
        _REPORT = {"installed": False, "probe": probe, "vendor": dict(_VENDOR_META),
                   "reason": f"patching raised {type(exc).__name__}: {exc}", **env}
        return _REPORT

    fuse = _arm_fuse()
    fold = _arm_fold()
    _REPORT = {
        "installed": bool(patches["method"] or patches["module_func"]),
        "reason": "ok" if (patches["method"] or patches["module_func"]) else "no patch point took",
        "class": f"{cls.__module__}.{cls.__name__}",
        "patches": patches,
        "probe": probe,
        "vendor": dict(_VENDOR_META),
        "fuse": fuse,
        "fold": fold,
        **env,
    }
    if probe.get("verdict") == "deferred":
        _REPORT["probe_note"] = ("probe deferred (no device in this process); the op body "
                                 "re-probes on its first real call and delegates until it passes")
    try:  # the counters must land in the metrics dump, not only in process state (P1 lesson)
        from . import metrics as _metrics

        _metrics.record_hc_combine(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    logger.info(
        "TileInfer HC.combine: installed on %s.%s (method=%s, module_func=%s, probe=%s, "
        "vendor block=%s)", cls.__module__, cls.__name__, patches["method"],
        patches["module_func"], probe.get("verdict"), _VENDOR_META.get("block_size"),
    )
    return _REPORT


def uninstall() -> bool:
    """Restore both saved objects **and stand down** (test/rollback helper).

    Standing down is part of the contract: leaving ``enabled=True`` would keep the metrics block
    claiming ``mode=auto`` after the method had already been restored.  The counters are not
    reset -- the history of what ran is evidence.
    """
    global _INSTALLED, _PATCHED, _ORIG_METHOD, _ORIG_HC_FUNC, _TARGET_CLS, _REPORT, _ENABLED
    global _MODE, _MODE_FROZEN
    global _ORIG_CAM, _PAIR_PATCHED, _FOLD_ARMED, _FOLD_REASON
    restored = False
    if _TARGET_CLS is not None and _ORIG_CAM is not None and _PAIR_PATCHED:
        if getattr(_TARGET_CLS, _PAIR_METHOD, None) is not _ORIG_CAM:
            setattr(_TARGET_CLS, _PAIR_METHOD, _ORIG_CAM)
            restored = True
    _PAIR_PATCHED = False
    _FOLD_ARMED = False
    _FOLD_REASON = "uninstalled"
    _ORIG_CAM = None
    _PAIR_WRAPPER = None
    if _TARGET_CLS is not None and _ORIG_METHOD is not None:
        if getattr(_TARGET_CLS, _TARGET_METHOD, None) is not _ORIG_METHOD:
            setattr(_TARGET_CLS, _TARGET_METHOD, _ORIG_METHOD)
            restored = True
    if _HC_MOD is not None and _ORIG_HC_FUNC is not None:
        if getattr(_HC_MOD, _HC_FUNCTION, None) is not _ORIG_HC_FUNC:
            setattr(_HC_MOD, _HC_FUNCTION, _ORIG_HC_FUNC)
            restored = True
    hc_combine.set_stats_channel(None)
    _channel.configure(enabled=False, reason="uninstalled")
    hc_combine.configure("vendor")
    _MODE = _MODE_FROZEN = "vendor"
    _ENABLED = False
    _INSTALLED = False
    _PATCHED = False
    _ORIG_METHOD = None
    _ORIG_HC_FUNC = None
    _TARGET_CLS = None
    _REPORT = {"installed": False, "reason": "uninstalled"}
    return restored


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def metrics() -> Dict[str, Any]:
    """The operator-facing view of this bridge (``hc_combine.*`` in the metrics dump)."""
    return {
        "installed": _INSTALLED,
        "mode": _MODE_FROZEN,
        "enabled": _ENABLED,
        "default_on": _DEFAULT_ON,
        "install": _REPORT,
        "vendor": dict(_VENDOR_META),
        # Stage 2's own switches, named apart from the channel's live state below.
        "fuse_default_on": _FUSE_DEFAULT_ON,
        "fuse_env_enabled": _FUSE_ENABLED,
        "fuse_requested": bool(_FUSE_ENABLED and _ENABLED),
        "fuse_reason_bridge": _FUSE_REASON,
        **hc_combine.metrics(),
        **{k: v for k, v in _COUNTERS.items()},
        # Live channel state last: ``fuse_armed`` here is what actually happened, not the env.
        **_channel.metrics(),
        # Call-site accounting (R12): layer type / layer / phase of every combine call.
        **_site.metrics("combine"),
    }


def state() -> Dict[str, Any]:
    """What the self-report reads: did this process arm the replacement, and what did it find."""
    reason = str(_REPORT.get("reason") or "")
    if not reason:
        # A process that never ran ``install()`` still has to say *why* nothing is armed: "not
        # attempted" is indistinguishable from "someone forgot", while the disabled default is
        # the truth for every service that did not opt in.
        reason = (
            f"disabled by default: set {_ENV}=1 to opt in (mode={_MODE_FROZEN})"
            if not _ENABLED else "not attempted (mode says on, install() did not run)"
        )
    return {
        "installed": _INSTALLED,
        "reason": reason,
        "mode": _MODE_FROZEN,
        "env_mode": os.environ.get(_ENV, ""),
        "default_on": _DEFAULT_ON,
        "patched": _PATCHED,
        "band": {"t_min": _T_MIN, "t_max": _T_MAX},
        "probe": _REPORT.get("probe"),
        "fuse": {
            "requested": bool(_FUSE_ENABLED),
            "armed": bool(_FUSE_ARMED),
            "reason": _FUSE_REASON,
            "t_max": _FUSE_T_MAX,
            "strict": _FUSE_STRICT,
        },
        "fold": {
            "requested": bool(hc_combine.fold_enabled()),
            "armed": bool(_FOLD_ARMED),
            "reason": _FOLD_REASON,
            "env": _FOLD_ENV,
        },
        "fused_hits": _channel.metrics().get("fused_hits", 0),
        "fused_misses_stale": _channel.metrics().get("fused_misses_stale", 0),
        "fused_misses_shape": _channel.metrics().get("fused_misses_shape", 0),
        "capture_safe": bool(hc_combine.metrics().get("capture_safe")),
        "ours_calls": hc_combine.metrics().get("ours_calls", 0),
        "delegated_calls": hc_combine.metrics().get("delegated_calls", 0),
    }


def reset_for_tests() -> None:
    """Forget the sticky state without touching the class (the CPU unit tests rely on this)."""
    global _MODE, _MODE_FROZEN, _ENABLED, _T_MIN, _T_MAX, _INSTALLED, _PATCHED
    global _ORIG_METHOD, _ORIG_HC_FUNC, _TARGET_CLS, _HC_MOD, _REPORT, _VENDOR_META
    global _BAD_MODE_LOGGED, _FUSE_ENABLED, _FUSE_ARMED, _FUSE_REASON, _FUSE_T_MAX
    global _FUSE_STRICT, _ORIG_CAM, _PAIR_WRAPPER, _PAIR_PATCHED, _FOLD_ARMED, _FOLD_REASON
    _MODE = "vendor"
    _MODE_FROZEN = "vendor"
    _ENABLED = False
    _T_MIN = hc_combine.DEFAULT_T_MIN
    _T_MAX = hc_combine.T_MAX
    _INSTALLED = False
    _PATCHED = False
    _ORIG_METHOD = None
    _ORIG_HC_FUNC = None
    _TARGET_CLS = None
    _HC_MOD = None
    _REPORT = {}
    _VENDOR_META = {}
    _BAD_MODE_LOGGED = False
    _FUSE_ENABLED = False
    _FUSE_ARMED = False
    _FUSE_REASON = "not configured"
    _FUSE_T_MAX = _channel.DEFAULT_T_MAX
    _FUSE_STRICT = False
    # Put the vendor's own ``combine_and_mix`` back before forgetting it: a test that armed the
    # fold on a class it does not own would otherwise leave the wrapper behind for the next test.
    if _PAIR_PATCHED and _TARGET_CLS is not None and _ORIG_CAM is not None:
        try:
            setattr(_TARGET_CLS, _PAIR_METHOD, _ORIG_CAM)
        except Exception:  # noqa: BLE001 - a frozen/builtin class: nothing to restore
            pass
    _ORIG_CAM = None
    _PAIR_WRAPPER = None
    _PAIR_PATCHED = False
    _FOLD_ARMED = False
    _FOLD_REASON = "not configured"
    hc_combine.set_stats_channel(None)
    _channel.reset_for_tests()
    _site.reset_for_tests()
    for key in list(_COUNTERS):
        _COUNTERS[key] = 0
    hc_combine.reset_for_tests()
