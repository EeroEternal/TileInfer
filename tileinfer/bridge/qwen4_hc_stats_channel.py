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
The channel is **keyed by device**: ``dict[torch.device, _Slot]``, and each slot owns its own
``rstd`` buffer, device stamp and stamp-protocol state (sequence, geometry, writer).  This is not
optional bookkeeping.  A tensor-parallel worker can have its static channel built on one device
while its real ``residual`` lives on another: ``install()`` runs before the worker sets its
device, so ``torch.npu.current_device()`` may still answer ``npu:0`` when this rank will use
``npu:1``.  A single global buffer would then reject every write for the rest of the process
(``P7S2_VERIFY.md`` §5.4: TP1 had ``fused_grow_refused == writes attempted``, 16480/16480), and
the fuse would silently serve only rank 0.  Keying by device makes "a buffer already exists on a
*different* device" a non-event instead of a permanent refusal.

Each slot's buffer is allocated **once** by :func:`_ensure` and never freed while the process
lives.  It is not a per-call allocation: a per-call buffer would be a fresh 240 KB allocator
round trip, and -- much worse -- a capture would freeze an address the next call could free.  Two
rules keep every address stable:

* never allocate inside a captured region (``capturing=True`` -> refuse, miss, fall back to
  computing ``rstd`` in ``mix``).  Allocating there would put an allocator call inside the graph.
* never grow a slot, and never add a slot, once a capture has been seen (``_CAPTURE_SEEN``) while
  any buffer exists.  A graph captured earlier holds a *specific* address; growing or adding one
  after the capture would either free it under the graph's feet or hand a captured kernel a second
  address.  After the first capture a shape bigger than the slot's buffer, or a device with no
  slot, is a ``fused_grow_refused`` + miss, never a reallocation.  (A capture taken while *no*
  buffer existed froze no address -- its kernel was compiled with ``WRITE_STATS=False`` -- so a
  later cold start is still allowed; that is the pre-existing behaviour, kept.)

:func:`prewarm` therefore allocates one slot for **every NPU visible to the process**, not only
for the current one, so the device the rank actually uses already has its slot before any capture.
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
into the slot's ``stamp`` from inside the kernel, and
``TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT=1`` makes every consume read it back (``.item()``, i.e. a
sync) and fall back on a mismatch.  Strict mode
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
from typing import Any, Dict, List, Optional, Tuple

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
    "buffer",
    "stamp",
    "devices",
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


class _Slot:
    """One device's static ``rstd`` buffer, device stamp and stamp-protocol state.

    The channel is ``dict[torch.device, _Slot]``.  Keeping the sequence / geometry / writer in
    the slot (instead of module globals) is what makes two devices independent: a write on one
    device can never make another device's channel look fresh, and the consume slice is always
    this slot's own buffer at offset 0.
    """

    __slots__ = ("device", "rstd", "stamp", "t_alloc", "hc", "seq", "written_seq",
                 "consumed_seq", "geo", "writer")

    def __init__(self, device: torch.device, rstd: torch.Tensor, stamp: torch.Tensor,
                 t_alloc: int, hc: int) -> None:
        self.device = device
        self.rstd = rstd
        self.stamp = stamp
        self.t_alloc = int(t_alloc)
        self.hc = int(hc)
        #: This device's monotonic writer sequence.  Moves only on :func:`commit`.
        self.seq = 0
        self.written_seq = 0
        self.consumed_seq = 0
        self.geo: Optional[Tuple[int, int, float]] = None
        self.writer: Optional[weakref.ref] = None


#: The per-device channel: one slot per ``torch.device`` that has been prewarmed / used.
_CHANNELS: Dict[torch.device, _Slot] = {}
#: Most recently touched device (reporting only; the protocol always looks up ``x.device``).
_LAST_DEVICE: Optional[torch.device] = None
#: Any capture, on any device.  Once set, a slot may not grow and a new device may not appear
#: while a buffer exists (see the module docstring).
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
    #: mixes that found no usable buffer at all (never armed, T out of range, no slot on this
    #: device, allocation refused inside a capture)
    "fused_misses_shape": 0,
    "fused_unarmed": 0,
    "fused_aborts": 0,
    "fused_allocations": 0,
    #: an allocation was needed (new device or bigger shape) but was refused: inside a capture,
    #: or after a capture while some slot already exists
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


def _ensure(device: torch.device, rows: int, hc: int, capturing: bool) -> Optional[_Slot]:
    """The slot for ``device`` with room for ``rows`` rows of ``hc``; ``None`` means "do not write".

    Allocates only on a device's cold start or a *pre-capture* growth of that device's slot.
    A buffer on a **different** device is not a conflict any more -- that was the TP=1 bug: the
    install-time prewarm landed on ``npu:0`` while the rank's residual lived on ``npu:1``, and the
    old single-buffer guard turned "different device" into a permanent refusal.
    """
    global _CAPTURE_SEEN, _LAST_DEVICE, _WARNED_ALLOC

    dev = _resolve_device(device)
    if capturing:
        _CAPTURE_SEEN = True
    slot = _CHANNELS.get(dev)
    if slot is not None and slot.hc == int(hc) and slot.t_alloc >= int(rows):
        _LAST_DEVICE = dev
        return slot
    if capturing:
        _COUNTERS["fused_grow_refused"] += 1
        return None
    if _CAPTURE_SEEN and _CHANNELS and not _GROW_AFTER_CAPTURE:
        # A captured graph holds a specific address: growing a slot, or adding a slot on a
        # device that was not seen at capture time, is refused.  A missing fuse on an unexpected
        # device/shape is cheap; a dangling or second address is not.
        _COUNTERS["fused_grow_refused"] += 1
        return None
    want = max(int(rows), int(_T_MAX or DEFAULT_T_MAX),
               slot.t_alloc if slot is not None else 0)
    if slot is not None and slot.hc == int(hc):
        want = max(want, min(slot.t_alloc * 2, 1 << 20))
    try:
        rstd = torch.empty((int(want), int(hc)), dtype=torch.float32, device=dev)
        stamp = torch.zeros((1,), dtype=torch.int32, device=dev)
    except Exception as exc:  # noqa: BLE001 - no buffer is a miss, never a broken call
        if not _WARNED_ALLOC:
            _WARNED_ALLOC = True
            logger.warning("TileInfer HC.combine fuse: cannot allocate the rstd channel "
                           "on %s (%s: %s); that device will compute rstd itself",
                           dev, type(exc).__name__, exc)
        _COUNTERS["fused_grow_refused"] += 1
        return None
    slot = _Slot(dev, rstd, stamp, want, int(hc))
    _CHANNELS[dev] = slot
    _LAST_DEVICE = dev
    _COUNTERS["fused_allocations"] += 1
    return slot


def prewarm(device: Any = None, hc: int = DEFAULT_HC) -> bool:
    """Allocate the static slot now (``install()``), so the first real call is not a cold miss.

    With ``device=None`` this covers **every NPU visible to the process**, not just the current
    one.  The current-device guess is not authoritative: in a TP worker ``install()`` can run
    before the worker's device is set, so both ranks saw ``npu:0`` at prewarm while rank 1's
    residual lived on ``npu:1`` (``P7S2_VERIFY.md`` §5.4).  Prewarming the visible set puts the
    buffer on the device the rank will actually use before any capture can see it.

    Best-effort and never fatal: a process with no device yet simply allocates on its first
    combine instead.  Returns whether at least one buffer exists afterwards.
    """
    if device is not None:
        targets: List[Any] = [device]
    else:
        try:
            import torch_npu  # noqa: F401
        except Exception:  # noqa: BLE001 - no device in this process (API server, CPU box)
            return False
        targets = []
        try:
            targets.append(torch.device("npu", int(torch.npu.current_device())))
        except Exception:  # noqa: BLE001 - keep going; device_count may still work
            pass
        try:
            for index in range(int(torch.npu.device_count())):
                targets.append(torch.device("npu", index))
        except Exception:  # noqa: BLE001
            pass
    ok = False
    seen = set()
    for target in targets:
        try:
            dev = _resolve_device(target)
        except Exception:  # noqa: BLE001
            continue
        if dev in seen:
            continue
        seen.add(dev)
        try:
            ok = (_ensure(target, 1, int(hc), False) is not None) or ok
        except Exception:  # noqa: BLE001 - prewarming is an optimisation, not a contract
            continue
    return ok


def _reset_channel_state(keep_counters: bool = True) -> None:
    """Forget every device's buffer and sequence (tests; a full disarm)."""
    global _LAST_DEVICE, _CAPTURE_SEEN
    _CHANNELS.clear()
    _LAST_DEVICE = None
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
    slot = _ensure(device, rows, hc, bool(capturing))
    if slot is None:
        _COUNTERS["fused_misses_shape"] += 1
        return None
    slot.seq += 1
    return {
        "rows": rows,
        "hc": hc,
        "gd": gd,
        "eps": float(eps),
        "seq": int(slot.seq),
        "rstd": slot.rstd[:rows],
        "stamp": slot.stamp,
        "capturing": bool(capturing),
        # Which device's slot this reservation belongs to.  ``commit`` must use *this* slot, not
        # "the last one touched": with one slot per device a concurrent/other-device write is a
        # normal event, and confusing the two would publish one device's seq on another.
        "_slot": slot,
    }


def commit(info: Optional[Dict[str, Any]], out: torch.Tensor) -> None:
    """The launch happened: this ``seq`` is now this device's channel content, keyed by ``out``."""
    if not info:
        return
    slot = info.get("_slot")
    if slot is None:  # pragma: no cover - every begin() since the device keying sets it
        slot = _CHANNELS.get(_resolve_device(out.device))
    if slot is None:  # pragma: no cover - a reservation without a slot is not a writer
        return
    slot.written_seq = int(info["seq"])
    slot.writer = weakref.ref(out)
    slot.geo = (int(info["hc"]), int(info["gd"]), float(info["eps"]))
    _COUNTERS["fused_writes"] += 1
    if slot.written_seq <= slot.consumed_seq:   # cannot happen; keeps the invariant explicit
        slot.consumed_seq = slot.written_seq - 1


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


def _consume(x: torch.Tensor, rows: int, hc: int, gd: int,
             eps: float) -> Tuple[Optional[_Slot], str]:
    """Run the whole stamp protocol once and consume the write on success."""
    if not _ARMED:
        _COUNTERS["fused_unarmed"] += 1
        return None, "unarmed"
    # The protocol is keyed on the device the consumer's tensor lives on, which is by
    # construction the device of the combine that produced it.  A device that never had a slot
    # has never been written, so it is "never_written", not a read of some other device's buffer.
    slot = _CHANNELS.get(_resolve_device(x.device))
    written = slot.written_seq if slot is not None else 0
    consumed = slot.consumed_seq if slot is not None else 0
    if written <= consumed:
        return _stale("consumed" if written else "never_written")
    if slot is None:  # unreachable while written > 0, kept explicit
        return _shape("no_buffer")
    if slot.geo != (int(hc), int(gd), float(eps)):
        return _stale("geometry")
    writer = slot.writer() if slot.writer is not None else None
    if writer is not x:
        return _stale("not_the_writer_output")
    t = int(rows)
    if t <= 0 or t > slot.t_alloc or slot.rstd.shape[1] != int(hc) or slot.rstd.device != x.device:
        return _shape("shape")
    # The writer's view is always this slot's prefix, at offset 0: one combine writes rows
    # [0:T] and the next overwrites them.  Never a slice from another layer's offset.
    buf = slot.rstd[:t]
    if not buf.is_contiguous():
        return _shape("not_contiguous")
    if _STRICT:
        _COUNTERS["fused_strict_checks"] += 1
        try:
            got = int(slot.stamp[0].item())
        except Exception:  # noqa: BLE001 - a failed read is a mismatch, not a crash
            got = -1
        if got != slot.written_seq:
            _COUNTERS["fused_strict_mismatches"] += 1
            return _stale(f"device_stamp({got}!={slot.written_seq})")
    slot.consumed_seq = slot.written_seq
    return slot, "hit"


def try_consume(x: torch.Tensor, rows: int, hc: int, gd: int,
                eps: float) -> Tuple[Optional[torch.Tensor], str]:
    """``(rstd[T, hc] fp32 or None, reason)``.  ``None`` means "compute it in ``mix``"."""
    slot, why = _consume(x, rows, hc, gd, eps)
    if slot is None:
        return None, why
    _COUNTERS["fused_hits"] += 1
    return slot.rstd[:int(rows)], "hit"


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def _slot_for(device: Any = None) -> Optional[_Slot]:
    """The slot for ``device`` (default: the most recently touched one)."""
    dev = _resolve_device(device) if device is not None else _LAST_DEVICE
    return _CHANNELS.get(dev) if dev is not None else None


def buffer(device: Any = None) -> Optional[torch.Tensor]:
    """The raw ``[t_alloc, hc]`` buffer for ``device`` (tests/diagnostics only)."""
    slot = _slot_for(device)
    return slot.rstd if slot is not None else None


def stamp(device: Any = None) -> Optional[torch.Tensor]:
    """The device-side ``[1]`` int32 stamp for ``device`` (tests/strict mode only)."""
    slot = _slot_for(device)
    return slot.stamp if slot is not None else None


def devices() -> List[torch.device]:
    """Every device that currently owns a slot, in allocation order (diagnostics)."""
    return list(_CHANNELS)


def peek(device: Any = None) -> Dict[str, Any]:
    """The channel's state for one device, without touching counters (tests and metrics)."""
    slot = _slot_for(device)
    return {
        "armed": _ARMED,
        "reason": _REASON,
        "strict": _STRICT,
        "t_alloc": slot.t_alloc if slot is not None else 0,
        "t_max": _T_MAX,
        "hc": slot.hc if slot is not None else None,
        "device": str(slot.device) if slot is not None else "",
        "seq": slot.seq if slot is not None else 0,
        "written_seq": slot.written_seq if slot is not None else 0,
        "consumed_seq": slot.consumed_seq if slot is not None else 0,
        "geometry": list(slot.geo) if slot is not None and slot.geo is not None else [],
        "capture_seen": _CAPTURE_SEEN,
        "writer_alive": bool(slot is not None and slot.writer is not None
                             and slot.writer() is not None),
        "devices": [str(dev) for dev in _CHANNELS],
    }


def metrics() -> Dict[str, Any]:
    slot = _slot_for()
    return {
        "fuse_armed": _ARMED,
        "fuse_reason": _REASON,
        "fuse_strict": _STRICT,
        "fuse_t_max": _T_MAX,
        "fuse_t_alloc": slot.t_alloc if slot is not None else 0,
        "fuse_device": str(slot.device) if slot is not None else "",
        "fuse_devices": len(_CHANNELS),
        "fuse_device_list": [str(dev) for dev in _CHANNELS],
        "fuse_capture_seen": _CAPTURE_SEEN,
        "fuse_seq": slot.seq if slot is not None else 0,
        "fuse_written_seq": slot.written_seq if slot is not None else 0,
        "fuse_consumed_seq": slot.consumed_seq if slot is not None else 0,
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


#: Pre-device-keying module globals, kept as a read-only view of the most recently touched slot so
#: existing diagnostics/scripts do not break.  New code must use :func:`buffer` / :func:`stamp` /
#: :func:`peek`, which take the device explicitly -- with more than one slot the "last one" is
#: ambiguous by construction.
_LEGACY_VIEW = {
    "_RSTD": "rstd",
    "_STAMP": "stamp",
    "_DEVICE": "device",
    "_HC": "hc",
    "_T_ALLOC": "t_alloc",
    "_SEQ": "seq",
    "_WRITTEN_SEQ": "written_seq",
    "_CONSUMED_SEQ": "consumed_seq",
    "_GEO": "geo",
    "_WRITER": "writer",
}


def __getattr__(name: str) -> Any:
    attr = _LEGACY_VIEW.get(name)
    if attr is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    slot = _slot_for()
    return getattr(slot, attr) if slot is not None else None
