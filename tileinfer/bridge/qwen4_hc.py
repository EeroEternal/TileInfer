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
``TILEINFER_QWEN4_HC_MIX_MODE=auto``    dispatch on ``T <= T_MAX or T >= T_MIN`` (default)
======================================  ====================================================

The band defaults are **derived**, not chosen: see ``raw/P1_sweep_T.json`` (the 18-point sweep)
and the ``T_MAX``/``T_MIN`` rules in the design §5.3.  ``[T_MAX+1, T_MIN-1]`` is unmeasured and
therefore never served by us.

Layering: this module is L5 (``bridge/``) - it is the only place allowed to import
vllm-ascend, and it imports nothing from it at module import time (the import happens inside
``install()`` so that a CPU box and a bare ``import tileinfer`` never touch the engine).
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional, Tuple

import torch

from ..providers.capability import hc_mix as _kernel
from . import qwen4_hc_stats_channel as _fuse_channel

logger = logging.getLogger("tileinfer.bridge.qwen4_hc")

__all__ = [
    "install",
    "uninstall",
    "counters",
    "state",
    "enabled",
    "dispatch_decision",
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

#: Arithmetic口径, as a pure function of T - a captured graph must never be able to see two
#: different paths.  ``narrow=True`` keeps the five narrowing points the device operator has
#: (bf16 xn, bf16 low-rank before silu, bf16 up output before sigmoid); ``False`` keeps the fp32
#: accumulator through silu/sigmoid.  Neither dominates, so the *band* owns the口径:
#:   T <= 16   -> False   (fp32 accumulators; raw/P1_ulp_l1.json T1 p99.9_S 0.1336 vs vendor
#:                         0.2068, max 0.2138 vs 0.2862, near-zero 0.0035 vs 0.0172 - better on
#:                         all three; T8 the same story, 0.0996/0.1986/0.0245 vs
#:                         0.1014/0.2447/0.0345)
#:   T >= 128  -> True    (the five narrowing points; at T128 0.0692/0.2441/0.0117 vs vendor
#:                         0.0979/0.8906/0.0327, at T3840 0.0796/0.5233/0.0318 vs
#:                         0.103/1.4475/0.1105 - better on all three, and the other arm is
#:                         *worse* than the vendor on p99.9 at both sizes)
#: Do not change this without re-running ``raw/P1_l1_ulp.py``.
def narrow_for(t: int) -> bool:
    """``False`` (fp32 accumulators) up to the decode band, ``True`` (5 narrowing points) after."""
    return int(t) >= 128


DEFAULT_T_MAX = 16
DEFAULT_T_MIN = 1024

_TRUE = {"1", "true", "yes", "on"}

_ORIG_MIX: Optional[Any] = None
_PATCHED = False
_TARGET_CLS: Optional[Any] = None

#: ``"auto"`` = dispatch on the measured band; ``"vendor"`` = always the original method;
#: ``"ours"`` = always ours (experiment arm; still falls back on a shape mismatch).
_MODE = "auto"
#: What ``install()`` parsed from the environment.  Frozen at startup: it is **not** re-read on
#: the trace surface (``os.environ.get`` there is constant-folded into the graph, so an A/B
#: switch would silently stop working).  ``_MODE`` may additionally be retired to ``"vendor"``
#: at runtime (probe failure / capture before the probe).
_MODE_FROZEN = "auto"
#: Hook switch, also frozen at startup.
_ENABLED = True
#: Measured band, frozen at startup.
_T_MAX: Optional[int] = 16
_T_MIN: Optional[int] = 1024
#: Sticky capture verdict.  Starts ``False``: the first capture is recorded with the vendor op,
#: and only a real capture/replay probe can set it.
_CAPTURE_SAFE = False
#: True only while the capture probe itself runs, so the probe can record *our* kernels even
#: though ``_CAPTURE_SAFE`` is still False.  Never set outside ``_probe_capture``.
_PROBE_ACTIVE = False
_PROBED = False
#: How many *consecutive* inconclusive probes before we stop trying and retire.  A degenerate
#: input (vLLM's warmup dummy run is all zeros) is not a defect, but "never deciding" is: the
#: cap keeps a broken environment from silently keeping the vendor forever without a signal.
PROBE_MAX_INCONCLUSIVE = 5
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
    "bad_mode": 0,
}

_OPS_REGISTERED = False


# --------------------------------------------------------------------------- #
# environment switches (read per call: they are python-level and must be
# switchable for an A/B in prefill; the *band* is what gets frozen in a graph)
# --------------------------------------------------------------------------- #
_VALID_MODES = frozenset({"auto", "vendor", "ours"})
_BAD_MODE_LOGGED = False


def _env_mode() -> str:
    """Parse ``TILEINFER_QWEN4_HC_MIX_MODE`` strictly: an unknown value means **vendor**.

    A typo must not silently mean "auto" - a mis-spelled A/B arm would otherwise put the
    unproven path in the serving graph.  Unset/empty is ``auto`` because that is the default.
    """
    global _BAD_MODE_LOGGED
    raw = os.environ.get("TILEINFER_QWEN4_HC_MIX_MODE")
    if raw is None or not str(raw).strip():
        return "auto"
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
    global _MODE, _MODE_FROZEN, _ENABLED, _T_MAX, _T_MIN
    _ENABLED = os.environ.get("TILEINFER_DISABLE_QWEN4_HC_MIX", "").strip().lower() not in _TRUE
    _MODE = _MODE_FROZEN = _env_mode()
    _T_MAX = _env_int("TILEINFER_QWEN4_HC_MIX_T_MAX", DEFAULT_T_MAX)
    _T_MIN = _env_int("TILEINFER_QWEN4_HC_MIX_T_MIN", DEFAULT_T_MIN)
    return {"enabled": _ENABLED, "mode": _MODE_FROZEN, "t_max": _T_MAX, "t_min": _T_MIN}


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


def dispatch_decision(t: int, capturing: bool = False) -> str:
    """``"ours"`` or ``"vendor"`` for ``t`` tokens.  Pure function of the **frozen** switches.

    Called from the custom-op body only (never from the trace surface).
    """
    if not _ENABLED:
        return "vendor"
    if _MODE == "vendor":  # sticky: a failed probe or a broken capture retires us for the process
        return "vendor"
    if _MODE_FROZEN == "vendor":
        return "vendor"
    if _MODE_FROZEN == "auto":
        in_band = (_T_MAX is not None and t <= _T_MAX) or (_T_MIN is not None and t >= _T_MIN)
        if not in_band:
            return "vendor"
    if capturing and not (_CAPTURE_SAFE or _PROBE_ACTIVE):
        return "vendor"
    return "ours"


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
    """Capture one call of the custom op into an NPUGraph, replay, compare with eager.

    ``_CAPTURE_SAFE`` is set **only** by this function and only when the replay is bit-identical
    to the eager result (both outputs when a gate is present).  Until it passes, every
    capture-time call dispatches to the vendor (design §2.2: "默认不信、探针自证").
    Runs from the custom-op body, i.e. only on a **real** execution that is not itself captured.
    """
    global _CAPTURE_SAFE, _PROBE_ACTIVE, _PROBE_INFO
    from torch_npu.npu.graphs import NPUGraph  # imported here: a CPU box has no torch_npu.graphs

    holder: Dict[str, Any] = {}

    def one_call():
        if gate is None:
            holder["mixed"] = torch.ops.tileinfer.hc_mix_nogate(x, down, up, gamma, eps)
        else:
            holder["mixed"], holder["inj"] = torch.ops.tileinfer.hc_mix(
                x, down, up, gamma, gate, eps
            )

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        one_call()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    _PROBE_ACTIVE = True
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
    global _PROBED, _PROBE_INFO, _INCONCLUSIVE_STREAK
    _INCONCLUSIVE_STREAK += 1
    _COUNTERS["probe_inconclusive"] += 1
    _PROBE_INFO = {"self_check_inconclusive": dict(
        info or {}, reason=reason, streak=_INCONCLUSIVE_STREAK,
        max_inconclusive=PROBE_MAX_INCONCLUSIVE,
    )}
    if _INCONCLUSIVE_STREAK >= PROBE_MAX_INCONCLUSIVE:
        _PROBED = True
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


def _self_check(x, down, up, gamma, gate, eps: float) -> None:
    """First **real** execution in this process: prove the replacement on these weights."""
    global _MODE, _PROBED, _INCONCLUSIVE_STREAK, _PROBE_INFO
    if _PROBED:
        return
    _COUNTERS["probe_calls"] += 1
    stage = "vendor"
    try:
        ref_mixed, ref_inj = _vendor_mix_op(x, down, up, gamma, gate, eps)
        stage = "kernel"
        got_mixed, got_inj = _kernel.hc_mix(x, down, up, gamma, eps, gate,
                                            narrow=narrow_for(int(x.shape[0])))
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
        _inconclusive(f"{stage} raised {type(exc).__name__}: {exc}", {"stage": stage})
        return
    reason = _inconclusive_reason(x, ref_mixed, ref_inj, info, info_inj if gate is not None else None)
    if reason is not None:
        _inconclusive(reason, info)
        return
    _INCONCLUSIVE_STREAK = 0
    _PROBED = True
    info["ok"] = ok
    _PROBE_INFO = {"self_check": info}
    _sync()
    if not ok:
        _retire(f"first-call self check FAILED {info}")
        _COUNTERS["probe_failed"] += 1
        return
    logger.info("TileInfer HC.mix: first-call self check passed %s", info)
    _probe_capture(x, down, up, gamma, gate, eps, got_mixed, got_inj)


def _serve(x, down, up, gamma, gate, eps: float):
    """The custom-op body: every decision, the probe and the counters live here.

    The trace surface must only ever see *one opaque op call*, so nothing in this function may
    be reachable from dynamo: it runs on real executions (eager, capture), never during tracing,
    and never during a graph replay.
    """
    t = int(x.shape[0])
    capturing = _is_capturing()
    if capturing and not _PROBED:
        _COUNTERS["capture_before_probe"] += 1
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
            return _vendor_call(x, down, up, gamma, gate, eps)
        # No probe was ever attempted: the startup ordering invariant really did break, and the
        # graph being recorded would freeze an unproven decision.  Retire loudly.
        _retire("capture started before the first real execution; the probe never ran")
    if not _check_args(x, down, up, gamma, gate):
        _COUNTERS["fallback_shape"] += 1
        return _vendor_call(x, down, up, gamma, gate, eps)
    if dispatch_decision(t, capturing) != "ours":
        _COUNTERS["fallback_mode"] += 1
        if capturing:
            _COUNTERS["fallback_capture"] += 1
        return _vendor_call(x, down, up, gamma, gate, eps)
    if not _PROBED and not capturing:
        # First real execution of a call we would have served: prove it on these weights.  It is
        # two extra calls (one vendor, one ours) plus one capture - acceptable exactly once, and
        # only on the path that is about to replace the vendor anyway.
        _self_check(x, down, up, gamma, gate, eps)
        if dispatch_decision(t, capturing) != "ours":
            _COUNTERS["fallback_mode"] += 1
            return _vendor_call(x, down, up, gamma, gate, eps)
    _COUNTERS["ours_calls"] += 1
    if capturing:
        _COUNTERS["capture_ours_calls"] += 1
    # P7 stage 2: the combine kernel that produced ``x`` may already have written its per-(row,
    # stream) rstd.  ``try_consume`` is the whole stamp protocol (freshness + geometry + tensor
    # identity) and answers ``None`` for every reason not to trust the channel; the kernel then
    # recomputes rstd itself, which is exactly the stage-1 path.  Only asked for when the stats
    # kernel would otherwise have produced nothing else.
    rstd = None
    if _fuse_channel.armed() and _kernel.stats_is_rstd_only(t, gate is not None):
        try:
            rstd, _why = _fuse_channel.try_consume(x, t, HC, H, eps)
        except Exception:  # noqa: BLE001 - a hint is never worth a failed call
            rstd = None
    try:
        return _kernel.hc_mix(x, down, up, gamma, eps, gate, narrow=narrow_for(t), rstd=rstd)
    except Exception as exc:  # noqa: BLE001 - one call costs the request, not the process
        _COUNTERS["ours_calls"] = max(0, _COUNTERS["ours_calls"] - 1)
        _COUNTERS["fallback_exception"] += 1
        _retire(f"kernel raised {type(exc).__name__}: {exc}")
        return _vendor_call(x, down, up, gamma, gate, eps)


def _vendor_call(x, down, up, gamma, gate, eps: float):
    """The vendor operator, counted once, with the module's own 3-tuple convention."""
    _COUNTERS["vendor_calls"] += 1
    if _is_capturing():
        _COUNTERS["capture_vendor_calls"] += 1
    mixed, injection = _vendor_mix_op(x, down, up, gamma, gate, eps)
    return mixed, (injection if gate is not None else None)


# --------------------------------------------------------------------------- #
# the trace surface (the only code dynamo ever inlines)
# --------------------------------------------------------------------------- #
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

    def mix(self, hidden_states):  # noqa: ANN001 - mirrors the vendor signature
        return _mix_impl(self, hidden_states, _ORIG_MIX)

    cls.mix = mix
    _PATCHED = True
    try:  # operator-facing view: hc_mix.mode / probe_status / counters in every metrics dump
        from . import metrics as _metrics

        _metrics.record_hc_mix(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass
    logger.info("TileInfer HC.mix: installed on %s.%s", cls.__module__, cls.__name__)
    return {
        "installed": True,
        "class": f"{cls.__module__}.{cls.__name__}",
        "band": {"t_max": _T_MAX, "t_min": _T_MIN},
        "mode": _env_mode(),
    }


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
    elif _PROBED:
        probe = "no_capture_evidence"
    else:
        probe = "not_run"
    return {
        "mode": mode,
        "configured_mode": _MODE_FROZEN,
        "probe_status": probe,
        # In graph mode these integers were produced by the *capture* (and any eager calls),
        # never by a replay: a replay runs no Python.  Operators must not read ours_calls=3 as
        # "three executions" of a decode window.
        "counts_are_static_in_graph": True,
        "counts_note": "ours_calls/vendor_calls/fallback_* are incremented inside the custom-op "
                       "body: eager and capture only. Graph replay executes no Python, so these "
                       "do not grow in steady state - use a profiler to count kernels there.",
        "capture_safe": bool(_CAPTURE_SAFE),
        "probed": bool(_PROBED),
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
        "capture_before_probe": _COUNTERS.get("capture_before_probe", 0),
        "capture_ours_calls": _COUNTERS.get("capture_ours_calls", 0),
        "capture_vendor_calls": _COUNTERS.get("capture_vendor_calls", 0),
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
        "rstd_hints": _kernel.metrics().get("rstd_hints", 0),
        "rstd_hint_rejected": _kernel.metrics().get("rstd_hint_rejected", 0),
        "fused_hits": _fuse_channel.metrics().get("fused_hits", 0),
        "fused_misses_stale": _fuse_channel.metrics().get("fused_misses_stale", 0),
        "fused_misses_shape": _fuse_channel.metrics().get("fused_misses_shape", 0),
    }


def state() -> Dict[str, Any]:
    return {
        "patched": _PATCHED,
        "mode": _MODE,
        "configured_mode": _MODE_FROZEN,
        "env_mode": _env_mode(),
        # H1: which side of the down-tiling escape this process froze at import; the bridge's
        # one-line self-report prints it, so a service log answers "is the wider BM on?".
        "down_tiling": _down_tiling_state(),
        "capture_safe": _CAPTURE_SAFE,
        # what the one capture probe compared and found (None until it runs)
        "capture_probe": None if _PROBE_INFO is None else dict(_PROBE_INFO),
        "probed": _PROBED,
        "band": {"t_max": _T_MAX, "t_min": _T_MIN},
        "counters": counters(),
    }


def reset_for_tests() -> None:
    """Forget the sticky state without touching the class (the CPU unit tests rely on this)."""
    global _MODE, _MODE_FROZEN, _ENABLED, _T_MAX, _T_MIN, _PROBED, _CAPTURE_SAFE, _PROBE_INFO
    global _INCONCLUSIVE_STREAK
    _MODE = "auto"
    _MODE_FROZEN = "auto"
    _ENABLED = True
    _T_MAX = DEFAULT_T_MAX
    _T_MIN = DEFAULT_T_MIN
    _PROBED = False
    _INCONCLUSIVE_STREAK = 0
    _CAPTURE_SAFE = False
    _PROBE_INFO = None
    for key in _COUNTERS:
        _COUNTERS[key] = 0
