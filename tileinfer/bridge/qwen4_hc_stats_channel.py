"""P7 stage 2: the ``combine -> mix`` ``rstd`` channel, owned by the bridge.

Why a channel at all
--------------------
``combine_and_mix`` (``vllm_ascend/models/qwen4_exp/hc_fused.py:87``) is one python method::

    hidden_states = self.combine(hidden_states, prev_block_output, prev_injection)
    return self.mix(hidden_states)

so the tensor ``mix`` reads (``x``) **is** the tensor ``combine`` just produced.  In prefill
``_dot_config(T)`` has ``KS == 1`` and therefore ``gate_for_stats = has_gate and ks > 1`` is
False, which means ``_hc_stats_kernel`` only does one thing for the whole layer: read those same
62.9 MB back and turn them into ``rstd = rsqrt(ssq / H + eps)`` (53.0 us/call, design §6.2).
The combine kernel already holds every one of those values in registers.  This module is the
*channel* that carries the result across the two operators:

    combine  --writes-->  rstd[T, HC] fp32 (static buffer) + stamp(seq)
    mix      --reads -->  rstd[T, HC]        (if, and only if, the stamp says it is ours)

Ownership and lifetime
----------------------
The buffer is allocated **once** by :func:`_ensure` and never freed while the process lives.  It
is not a per-call allocation: a per-call buffer would be a fresh 240 KB allocator round trip, and
-- much worse -- a capture would freeze an address the next call could free.  Two rules keep the
address stable:

* never allocate inside a captured region (``capturing=True`` -> refuse, miss, fall back to
  computing ``rstd`` in ``mix``).  Allocating there would put an allocator call inside the graph.
* never grow once a capture has been seen (``_CAPTURE_SEEN``).  A graph captured earlier holds
  the *old* address; growing would free it under the graph's feet.  After the first capture a
  shape bigger than the buffer is a ``fused_misses_shape`` miss, never a reallocation.

The default ``T_MAX`` is 16384 tokens (256 KiB at ``HC=4``), i.e. 4x the measured 4K prefill, so
growing is a cold-start event at worst.

The stamp (design R9: this is the part that must not be skipped)
----------------------------------------------------------------
A channel whose contents can be one layer old does not crash, it just computes the wrong answer.
So every write carries a **monotonic sequence number** and the consumer checks three things
against it before using the buffer:

1. **freshness** -- the seq written by a combine has not been consumed yet
   (``_WRITTEN_SEQ > _CONSUMED_SEQ``);
2. **geometry** -- ``(hc_count, group_dim, eps)`` of the writer equals the consumer's, so a
   different model geometry (or a different ``rms_norm_eps``) can never be read as ours;
3. **identity** -- the consumer's ``x`` *is* the tensor the writer produced (a weak reference, so
   the channel never keeps a 63 MB activation alive), which is the data dependency
   ``combine_and_mix`` gives us for free.

Any failure is a **fallback to the two-pass path** (``mix`` launches ``_hc_stats_kernel`` itself),
never an exception and never a silent wrong answer.  Both paths are always compiled in; the
counter that moves is ``fused_hits`` vs ``fused_misses_stale`` / ``fused_misses_shape``.

The device-side stamp is the *truth* the host shadow is checked against: combine stores ``seq``
into ``_STAMP`` from inside the kernel, and ``TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT=1`` makes
every consume read it back (``.item()``, i.e. a sync) and fall back on a mismatch.  Strict mode
exists for validation runs and tests -- it is off by default because a per-layer sync would cost
more than the 51 us it protects.  With strict mode off the host shadow is authoritative, and the
argument that graph replay stays correct is the data dependency above: the residual handle ``x``
cannot exist before the combine that wrote it has run, so a replayed ``mix`` cannot read a
``rstd`` older than its own input.

Nothing here runs during tracing: the module is imported by the two bridges (L5) and every
function below is called from a **custom-op body** (a real execution), except
:func:`configure` / :func:`arm`, which run in ``install()``.
"""

from __future__ import annotations

import logging
import weakref
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger("tileinfer.bridge.qwen4_hc_stats_channel")

__all__ = [
    "DEFAULT_T_MAX",
    "configure",
    "armed",
    "reason",
    "arm",
    "disarm",
    "begin",
    "commit",
    "abort",
    "try_consume",
    "peek",
    "prewarm",
    "metrics",
    "reset_for_tests",
]

#: Static buffer size in tokens.  ``HC * 4 B`` per token: 16384 tokens is 256 KiB.
DEFAULT_T_MAX = 16384
#: ``HC`` of Qwen4-35B-A3B; only used when the first call has to size the buffer.
DEFAULT_HC = 4

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}

_ARMED = False
_REASON = "never configured"
_T_MAX: Optional[int] = None
_STRICT = False
_GROW_AFTER_CAPTURE = False

_DEVICE: Optional[torch.device] = None
_HC: Optional[int] = None
_RSTD: Optional[torch.Tensor] = None
_STAMP: Optional[torch.Tensor] = None
_T_ALLOC = 0

#: Monotonic writer sequence.  ``_WRITTEN_SEQ`` only moves on :func:`commit`, so a begin() that
#: never reached the launch cannot make the channel look fresh.
_SEQ = 0
_WRITTEN_SEQ = 0
_CONSUMED_SEQ = 0
_GEO: Optional[Tuple[int, int, float]] = None
_WRITER: Optional[weakref.ref] = None
_CAPTURE_SEEN = False
_WARNED_ALLOC = False

_COUNTERS: Dict[str, int] = {
    #: combines that wrote ``rstd`` + the stamp (one per layer in prefill)
    "fused_writes": 0,
    #: mixes served from the channel (their ``_hc_stats_kernel`` was not launched)
    "fused_hits": 0,
    #: mixes that found a write they could not trust (consumed already / other geometry /
    #: other tensor / device stamp mismatch): they computed ``rstd`` themselves
    "fused_misses_stale": 0,
    #: mixes that found no usable buffer at all (never armed, T out of range, wrong device,
    #: allocation refused inside a capture)
    "fused_misses_shape": 0,
    "fused_unarmed": 0,
    "fused_aborts": 0,
    "fused_allocations": 0,
    "fused_grow_refused": 0,
    "fused_strict_checks": 0,
    "fused_strict_mismatches": 0,
    "fused_eps_missing": 0,
    "fused_resets": 0,
}


# --------------------------------------------------------------------------- #
# switches (read once, in install(); never on a trace surface)
# --------------------------------------------------------------------------- #
def configure(*, enabled: bool, t_max: Optional[int] = None,
              strict: Optional[bool] = None, reason: str = "") -> Dict[str, Any]:
    """Freeze the channel's switches.  ``enabled=False`` leaves every path at stage 1."""
    global _ARMED, _REASON, _T_MAX, _STRICT
    _ARMED = bool(enabled)
    _REASON = str(reason or ("ok" if enabled else "not armed"))
    if t_max is not None:
        try:
            value = int(t_max)
        except (TypeError, ValueError):
            value = DEFAULT_T_MAX
        _T_MAX = max(1, value)
    if strict is not None:
        _STRICT = bool(strict)
    return {"armed": _ARMED, "reason": _REASON, "t_max": _T_MAX, "strict": _STRICT}


def arm(*, t_max: Optional[int] = None, strict: Optional[bool] = None) -> Dict[str, Any]:
    return configure(enabled=True, t_max=t_max, strict=strict, reason="ok")


def disarm(reason: str = "disarmed") -> None:
    global _ARMED, _REASON
    _ARMED = False
    _REASON = str(reason)


def armed() -> bool:
    return _ARMED


def reason() -> str:
    return _REASON


def env_flag(name: str, default: bool = False) -> bool:
    """``0/1``/``true``/``false`` from a frozen environment switch (install-time only)."""
    import os

    raw = os.environ.get(name)
    if raw is None or not str(raw).strip():
        return bool(default)
    value = str(raw).strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    logger.warning("TileInfer HC.combine fuse: ignoring invalid %s=%r", name, raw)
    return bool(default)


# --------------------------------------------------------------------------- #
# the buffer
# --------------------------------------------------------------------------- #
def _resolve_device(device: Any) -> torch.device:
    """A concrete device index, so ``npu`` and ``npu:3`` cannot share one buffer by accident."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "npu" and dev.index is None:
        try:
            dev = torch.device("npu", int(torch.npu.current_device()))
        except Exception:  # noqa: BLE001 - a CPU-only box cannot have called us with npu anyway
            dev = torch.device("npu", 0)
    return dev


def _ensure(device: torch.device, rows: int, hc: int, capturing: bool) -> Optional[torch.Tensor]:
    """The ``[T_ALLOC, hc]`` fp32 buffer for ``(device, hc)``; ``None`` means "do not write".

    Allocates only on a cold start or a *pre-capture* growth.  See the module docstring for why
    neither of those may happen inside a capture or after the first capture.
    """
    global _RSTD, _STAMP, _DEVICE, _HC, _T_ALLOC, _CAPTURE_SEEN, _WARNED_ALLOC

    dev = _resolve_device(device)
    if capturing:
        _CAPTURE_SEEN = True
    fits = (
        _RSTD is not None
        and _DEVICE == dev
        and _HC == int(hc)
        and _T_ALLOC >= int(rows)
    )
    if fits:
        return _RSTD
    if capturing:
        _COUNTERS["fused_grow_refused"] += 1
        return None
    if _RSTD is not None and (_CAPTURE_SEEN or _DEVICE != dev) and not _GROW_AFTER_CAPTURE:
        # A captured graph holds the old address: reallocating here would free it under the
        # graph.  A missing fuse on an unexpected shape is cheap; a dangling pointer is not.
        _COUNTERS["fused_grow_refused"] += 1
        return None
    want = max(int(rows), int(_T_MAX or DEFAULT_T_MAX), int(_T_ALLOC))
    if _RSTD is not None and _HC == int(hc) and _DEVICE == dev:
        want = max(want, min(_T_ALLOC * 2, 1 << 20))
    try:
        rstd = torch.empty((int(want), int(hc)), dtype=torch.float32, device=dev)
        stamp = torch.zeros((1,), dtype=torch.int32, device=dev)
    except Exception as exc:  # noqa: BLE001 - no buffer is a miss, never a broken call
        if not _WARNED_ALLOC:
            _WARNED_ALLOC = True
            logger.warning("TileInfer HC.combine fuse: cannot allocate the rstd channel "
                           "(%s: %s); every layer will compute rstd itself",
                           type(exc).__name__, exc)
        _COUNTERS["fused_grow_refused"] += 1
        return None
    _RSTD, _STAMP, _DEVICE, _HC, _T_ALLOC = rstd, stamp, dev, int(hc), int(want)
    _COUNTERS["fused_allocations"] += 1
    return _RSTD


def prewarm(device: Any = None, hc: int = DEFAULT_HC) -> bool:
    """Allocate the static buffer now (``install()``), so the first real call is not a cold miss.

    Best-effort and never fatal: a process with no device yet simply allocates on its first
    combine instead.  Returns whether a buffer exists afterwards.
    """
    if device is None:
        try:
            import torch_npu  # noqa: F401

            device = torch.device("npu", int(torch.npu.current_device()))
        except Exception:  # noqa: BLE001 - no device in this process (API server, CPU box)
            return False
    try:
        return _ensure(device, 1, int(hc), False) is not None
    except Exception:  # noqa: BLE001 - prewarming is an optimisation, not a contract
        return False


def _reset_channel_state(keep_counters: bool = True) -> None:
    """Forget the buffer and the sequence (tests, and a device/hc change with no capture yet)."""
    global _RSTD, _STAMP, _DEVICE, _HC, _T_ALLOC, _SEQ, _WRITTEN_SEQ, _CONSUMED_SEQ
    global _GEO, _WRITER, _CAPTURE_SEEN
    _RSTD = _STAMP = _DEVICE = _HC = None
    _T_ALLOC = 0
    _SEQ = _WRITTEN_SEQ = _CONSUMED_SEQ = 0
    _GEO = None
    _WRITER = None
    _CAPTURE_SEEN = False
    if not keep_counters:
        for key in list(_COUNTERS):
            _COUNTERS[key] = 0


# --------------------------------------------------------------------------- #
# writer side (called from the combine custom-op body, after every gate passed)
# --------------------------------------------------------------------------- #
def begin(plan: Dict[str, Any], device: Any, eps: float,
          capturing: bool) -> Optional[Dict[str, Any]]:
    """Reserve this call's ``seq`` and return the tensors the kernel must write.

    Called by ``hc_combine.serve`` *after* the shape/band/probe gates and *before* the launch, so
    a delegated call never writes the channel.  Returns ``None`` for every reason not to write;
    no reason is ever an error.
    """
    global _SEQ
    if not _ARMED:
        return None
    try:
        rows = int(plan["T"])
        hc = int(plan["HC"])
        gd = int(plan["GD"])
    except Exception:  # noqa: BLE001 - a plan without geometry is a "do not write"
        return None
    if rows <= 0 or hc <= 0 or gd <= 0:
        return None
    if not (eps > 0.0) or eps != eps:  # NaN / -1 sentinel: the module's eps was unreadable
        _COUNTERS["fused_eps_missing"] += 1
        return None
    buf = _ensure(device, rows, hc, bool(capturing))
    if buf is None:
        _COUNTERS["fused_misses_shape"] += 1
        return None
    _SEQ += 1
    return {
        "rows": rows,
        "hc": hc,
        "gd": gd,
        "eps": float(eps),
        "seq": int(_SEQ),
        "rstd": buf[:rows],
        "stamp": _STAMP,
        "capturing": bool(capturing),
    }


def commit(info: Optional[Dict[str, Any]], out: torch.Tensor) -> None:
    """The launch happened: this ``seq`` is now the channel's content, keyed by ``out``."""
    global _WRITTEN_SEQ, _WRITER, _GEO, _CONSUMED_SEQ
    if not info:
        return
    _WRITTEN_SEQ = int(info["seq"])
    _WRITER = weakref.ref(out)
    _GEO = (int(info["hc"]), int(info["gd"]), float(info["eps"]))
    _COUNTERS["fused_writes"] += 1
    if _WRITTEN_SEQ <= _CONSUMED_SEQ:      # cannot happen; keeps the invariant explicit
        _CONSUMED_SEQ = _WRITTEN_SEQ - 1


def abort(info: Optional[Dict[str, Any]]) -> None:
    """The launch raised: leave the previous (older) seq as the only thing a consumer can see."""
    if not info:
        return
    _COUNTERS["fused_aborts"] += 1


# --------------------------------------------------------------------------- #
# reader side (called from the mix custom-op body)
# --------------------------------------------------------------------------- #
def _stale(reason: str) -> Tuple[None, str]:
    _COUNTERS["fused_misses_stale"] += 1
    return None, reason


def _shape(reason: str) -> Tuple[None, str]:
    _COUNTERS["fused_misses_shape"] += 1
    return None, reason


def try_consume(x: torch.Tensor, rows: int, hc: int, gd: int,
                eps: float) -> Tuple[Optional[torch.Tensor], str]:
    """``(rstd[T, hc] fp32 or None, reason)``.  ``None`` means "compute it in ``mix``"."""
    global _CONSUMED_SEQ
    if not _ARMED:
        _COUNTERS["fused_unarmed"] += 1
        return None, "unarmed"
    if _WRITTEN_SEQ <= _CONSUMED_SEQ:
        return _stale("consumed" if _WRITTEN_SEQ else "never_written")
    if _RSTD is None:
        return _shape("no_buffer")
    if _GEO != (int(hc), int(gd), float(eps)):
        return _stale("geometry")
    writer = _WRITER() if _WRITER is not None else None
    if writer is not x:
        return _stale("not_the_writer_output")
    t = int(rows)
    if t <= 0 or t > _T_ALLOC or _RSTD.shape[1] != int(hc) or _RSTD.device != x.device:
        return _shape("shape")
    buf = _RSTD[:t]
    if not buf.is_contiguous():
        return _shape("not_contiguous")
    if _STRICT:
        _COUNTERS["fused_strict_checks"] += 1
        try:
            got = int(_STAMP[0].item())
        except Exception:  # noqa: BLE001 - a failed read is a mismatch, not a crash
            got = -1
        if got != _WRITTEN_SEQ:
            _COUNTERS["fused_strict_mismatches"] += 1
            return _stale(f"device_stamp({got}!={_WRITTEN_SEQ})")
    _CONSUMED_SEQ = _WRITTEN_SEQ
    _COUNTERS["fused_hits"] += 1
    return buf, "hit"


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def peek() -> Dict[str, Any]:
    """The channel's state without touching counters (tests and metrics)."""
    return {
        "armed": _ARMED,
        "reason": _REASON,
        "strict": _STRICT,
        "t_alloc": _T_ALLOC,
        "t_max": _T_MAX,
        "hc": _HC,
        "device": str(_DEVICE) if _DEVICE is not None else "",
        "seq": _SEQ,
        "written_seq": _WRITTEN_SEQ,
        "consumed_seq": _CONSUMED_SEQ,
        "geometry": list(_GEO) if _GEO is not None else [],
        "capture_seen": _CAPTURE_SEEN,
        "writer_alive": bool(_WRITER is not None and _WRITER() is not None),
    }


def metrics() -> Dict[str, Any]:
    return {
        "fuse_armed": _ARMED,
        "fuse_reason": _REASON,
        "fuse_strict": _STRICT,
        "fuse_t_max": _T_MAX,
        "fuse_t_alloc": _T_ALLOC,
        "fuse_device": str(_DEVICE) if _DEVICE is not None else "",
        "fuse_capture_seen": _CAPTURE_SEEN,
        "fuse_seq": _SEQ,
        "fuse_written_seq": _WRITTEN_SEQ,
        "fuse_consumed_seq": _CONSUMED_SEQ,
        **{k: v for k, v in _COUNTERS.items()},
    }


def reset_for_tests(clear_buffer: bool = True) -> None:
    """Forget everything (the CPU tests rely on this; the device tests re-arm)."""
    global _ARMED, _REASON, _T_MAX, _STRICT, _GROW_AFTER_CAPTURE, _WARNED_ALLOC
    _ARMED = False
    _REASON = "reset"
    _T_MAX = None
    _STRICT = False
    _GROW_AFTER_CAPTURE = False
    _WARNED_ALLOC = False
    if clear_buffer:
        _reset_channel_state(keep_counters=False)
    _COUNTERS["fused_resets"] += 1
