"""Reader-side SHM wait: replace the worker's 1 s spin window with a sleeping zmq poll.

The stall this exists for (``docs/notes/host-stall-investigation.md`` §0-§3): inside a worker
process the main thread waits for the next EngineCore RPC in
``multiproc_executor.py:1188 worker_busy_loop`` -> ``shm_broadcast.py:844 _wait_until_readable``
-> ``SpinCondition.wait`` (``shm_broadcast.py:209``).  That ``wait()`` only polls the notify
socket once ``busy_loop_s`` seconds have passed since the last read (``:221``); the default is
``busy_loop_s = 1`` (``:144``) and every ``MessageQueue`` construction leaves it there, so a
decode step that arrives 10 ms after the previous one never reaches the sleeping branch and the
reader spins on ``sched_yield()`` (``:222``) for the whole inter-step gap.  Holding the GIL in
that loop starves the same process's async-output thread, which is the only thread that can hand
the step's output to EngineCore - so EngineCore cannot issue the next RPC and the device idles.

What this hook does, and nothing else: wraps ``SpinCondition.__init__`` and, **for readers
only**, supplies ``busy_loop_s=<value>`` when the caller did not.  ``wait()`` then takes the
existing ``poller.poll(timeout=...)`` branch, which is a blocking ``epoll_wait``/``zmq_poll``
and releases the GIL.  The writer's ``SpinCondition`` (``is_reader=False``) is untouched: its
``busy_loop_s`` is already forced to 0 at ``:188`` and ``wait()`` asserts ``is_reader``.  The
poller wiring, the ``SPINLOOP_EXT_ENABLED`` fast path (``:854``) and the ``sched_yield()`` in
``acquire_write`` (``:755``) are left exactly as the vendor wrote them: with
``VLLM_USE_SPINLOOP_EXT=1`` the C extension still spins holding the GIL for up to 0.1 s before
``wait()`` is reached, which is why :func:`state` reports that switch.

Cost when data is already there: zero.  ``_wait_until_readable`` calls ``check_readable()``
first and returns ``True`` without entering ``wait()`` at all, so the common case (the RPC was
already enqueued while the worker was executing) pays no syscall.  Only a reader that really has
to wait reaches ``poller.poll``, and the writer already sends one notify per enqueue today, so
the writer side is unchanged.

Switch (default off, and off means "no patch at all"):

* ``TILEINFER_QWEN4_SHM_NO_SPIN=1``            -> readers get ``busy_loop_s=0``;
* ``TILEINFER_QWEN4_SHM_NO_SPIN=0.0002``       -> readers get that many seconds (experiments);
* ``TILEINFER_QWEN4_SHM_NO_SPIN=0``            -> off (the baseline arm);
* ``TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN=1``    -> rollback arm, wins over the enable switch.

Fail-open: a missing/moved vendor symbol, an unexpected signature or any exception inside
:func:`install` leaves the vendor default in place and is reported as ``installed=False`` with a
reason; it never raises out and never blocks a start.

**Status (2026-12-11, policy §0.3): unproven, on a deadline - not a permanent default-off.**
The mechanism is real (the busy-poll does run: 444 609 `sched_yield` in 8.11 s under the
profiler), but in the unprofiled steady state the device per-step union is 11.94-12.02 ms
against `TPOT_off` 11.63 ms, i.e. **at most 0.4 ms/step of host stall and no measured TPOT
gain** (``docs/notes/idle-truth-20261210.md`` §3.2).  ``delete_when``: the c=64 A/B
(``tools/run_shm_nospin_ab.sh``, interleaved, A/A adjacent) shows either no TPOT gain or a gain
smaller than that round's A/A floor -> **delete this module, its compat hook entry, and its
tests**; keep it only if it wins at c=64, in which case it also gets a default-on flip.
"""

from __future__ import annotations

import functools
import importlib
import logging
import math
import os
import threading
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger("tileinfer.bridge")

#: Positive switch.  Unset means "install nothing"; ``0``/``false``/``off`` are the same.
ENV = "TILEINFER_QWEN4_SHM_NO_SPIN"
#: Rollback arm, consistent with every other bridge hook: it wins over :data:`ENV`.
DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN"
#: The bridge master switch (``install.py``).  ``TILEINFER_V3=0`` skips the bring-up pass, so
#: this hook is not installed at all; listed here because it silently overrides :data:`ENV`.
BRIDGE_ENV = "TILEINFER_V3"
#: Vendor C-extension spin (``shm_broadcast.py:49-59``).  Not ours and deliberately not touched:
#: when on, it still holds the GIL for up to 0.1 s *before* ``wait()``, so this hook alone is
#: not a complete fix in that configuration.  Reported by :func:`state`.
SPINLOOP_ENV = "VLLM_USE_SPINLOOP_EXT"

#: Every environment variable that changes what this hook does, in the order they win.
#: The test suite pins this tuple so "two capabilities overwrite each other" stays visible.
SWITCHES: Tuple[str, ...] = (DISABLE_ENV, BRIDGE_ENV, ENV, SPINLOOP_ENV)

MODULE = "vllm.distributed.device_communicators.shm_broadcast"
CLASS = "SpinCondition"
SEAM = "shm.no_spin"

_TRUE = frozenset({"1", "true", "yes", "on", "y"})
_FALSE = frozenset({"", "0", "false", "no", "off", "n"})

_LOCK = threading.Lock()
#: The class whose ``__init__`` we replaced, so ``reset_for_tests`` restores *that* object even
#: after a test swapped ``sys.modules`` with a stub (the convention ``qwen4_mtp_compat`` uses).
_WRAPPED_CLASS: Any = None
_ORIGINAL_INIT: Any = None
_INSTALLED = False

#: ``installed`` / ``requested`` / ``reason`` are what ``selfreport`` prints; ``readers`` and
#: ``busy_loop_s_seen`` are the self-proof that the injection reached a real reader (an install
#: with ``readers == 0`` in a worker means the hook ran too late to matter).
#: Printed to stderr once, at the first reader construction: the stderr line survives a process
#: that never reaches the self-report (the worker's plugin import happens before vLLM has a log
#: record of its own), and "a reader was constructed after the wrap" is the only proof that the
#: hook was early enough to matter.
_MARKER = "[tileinfer] pid={pid} shm_no_spin first reader busy_loop_s={value}"
_FIRST_READER = False

_STATUS: Dict[str, Any] = {
    "installed": False,
    "enabled": False,
    "busy_loop_s": None,
    "readers": 0,
    "writers": 0,
    "busy_loop_s_seen": None,
    "spinloop_ext": False,
    "reason": "not installed",
}


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUE


def _busy_loop_value(raw: Optional[str]) -> Optional[float]:
    """Seconds readers should spin before sleeping, or ``None`` for "off".

    Words in :data:`_TRUE` mean ``0.0`` (sleep immediately); a finite **positive** number means
    exactly that many seconds, clamped to the vendor's own maximum of 1 s (a larger window can
    only make the stall worse, so it is not a supported configuration).  Any spelling of zero
    (``0`` / ``0.0``) is "off", not "sleep immediately": one of those two meanings would silently
    win otherwise, and the boolean spelling is the one an operator types.
    """
    text = (raw or "").strip().lower()
    if text in _FALSE:
        return None
    if text in _TRUE:
        return 0.0
    try:
        value = float(text)
    except ValueError:
        return None
    if not math.isfinite(value) or value <= 0:
        return None
    return min(value, 1.0)


def configure_from_env() -> Dict[str, Any]:
    """Read the switches once; return ``{enabled, busy_loop_s, reason, disabled_by}``."""
    disabled = _truthy(DISABLE_ENV)
    raw = os.environ.get(ENV)
    value = None if disabled else _busy_loop_value(raw)
    enabled = value is not None
    if disabled:
        reason = f"disabled by {DISABLE_ENV} (rollback arm)"
    elif enabled:
        reason = f"{ENV}={raw.strip() or '1'} -> reader busy_loop_s={value}"
    else:
        reason = (
            f"disabled by default: set {ENV}=1 to make the SHM reader sleep instead of "
            f"spinning (vendor default busy_loop_s=1 s)"
        )
    return {
        "enabled": enabled,
        "busy_loop_s": value,
        "reason": reason,
        "disabled_by": DISABLE_ENV if disabled else "",
    }


def _signature_plan(init: Any) -> Tuple[int, int]:
    """``(is_reader index, busy_loop_s index)`` in the vendor ``SpinCondition.__init__``.

    Fail-closed on purpose: a signature that does not name both parameters means the injection
    cannot be proven correct, so the hook reports "not installed" and the vendor default runs.
    """
    import inspect

    params = [
        p for p in inspect.signature(init).parameters.values()
        if p.name != "self"
    ]
    names = [p.name for p in params]
    if "is_reader" not in names or "busy_loop_s" not in names:
        raise RuntimeError(
            f"{MODULE}:{CLASS}.__init__ has no is_reader/busy_loop_s parameters "
            f"(saw {names}); refusing to guess an injection point"
        )
    return names.index("is_reader"), names.index("busy_loop_s")


def _make_init(orig: Any, value: float, is_reader_idx: int, busy_idx: int) -> Any:
    """Build the replacement ``__init__``: inject for readers, never for writers."""

    @functools.wraps(orig)
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        is_reader = kwargs.get("is_reader")
        if is_reader is None and len(args) > is_reader_idx:
            is_reader = args[is_reader_idx]
        # ``len(args) > busy_idx`` means the caller passed busy_loop_s positionally, so its
        # explicit choice wins.  ``"busy_loop_s" in kwargs`` covers the keyword spelling.
        if (
            bool(is_reader)
            and "busy_loop_s" not in kwargs
            and len(args) <= busy_idx
        ):
            kwargs["busy_loop_s"] = value
        orig(self, *args, **kwargs)
        # Self-proof, construction-time only (a handful of queues per process): the value the
        # instance actually carries, not the value the env asked for.
        try:
            if is_reader:
                global _FIRST_READER
                _STATUS["readers"] += 1
                seen = getattr(self, "busy_loop_s", None)
                _STATUS["busy_loop_s_seen"] = seen
                if not _FIRST_READER:
                    _FIRST_READER = True
                    import sys

                    print(
                        _MARKER.format(pid=os.getpid(), value=seen),
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                _STATUS["writers"] += 1
        except Exception:  # noqa: BLE001 - a counter must never break a queue construction
            pass

    __init__._tileinfer_shm_no_spin = True  # type: ignore[attr-defined]
    return __init__


def install() -> Dict[str, Any]:
    """Install the reader-side wrap once.  Never raises; ``installed=False`` + a reason on failure."""
    global _INSTALLED, _WRAPPED_CLASS, _ORIGINAL_INIT

    cfg = configure_from_env()
    _STATUS.update(
        enabled=bool(cfg["enabled"]),
        busy_loop_s=cfg["busy_loop_s"],
        reason=str(cfg["reason"]),
    )
    if not cfg["enabled"]:
        _STATUS["installed"] = False
        return state()

    with _LOCK:
        if _INSTALLED:
            _STATUS["reason"] = "already installed"
            return state()
        try:
            module = importlib.import_module(MODULE)
            cls = getattr(module, CLASS)
            if getattr(cls.__init__, "_tileinfer_shm_no_spin", False):
                _WRAPPED_CLASS, _ORIGINAL_INIT = cls, cls.__init__
                _INSTALLED = True
                _STATUS["installed"] = True
                _STATUS["reason"] = "already wrapped in this process"
                return state()
            orig = cls.__init__
            is_reader_idx, busy_idx = _signature_plan(orig)
            value = float(cfg["busy_loop_s"])
            cls.__init__ = _make_init(orig, value, is_reader_idx, busy_idx)
            _WRAPPED_CLASS, _ORIGINAL_INIT = cls, orig
            _INSTALLED = True
            _STATUS["installed"] = True
            _STATUS["spinloop_ext"] = bool(getattr(module, "SPINLOOP_EXT_ENABLED", False))
            _STATUS["reason"] = (
                f"wrapped {MODULE}:{CLASS}.__init__ for readers only: busy_loop_s={value}"
            )
            if _STATUS["spinloop_ext"]:
                _STATUS["reason"] += (
                    f"; WARNING {SPINLOOP_ENV}=1 still spins in C for up to 0.1 s before "
                    f"wait() and holds the GIL there"
                )
            logger.info("tileinfer bridge: %s", _STATUS["reason"])
        except Exception as exc:  # noqa: BLE001 - fail-open: vendor default stays in place
            _INSTALLED = False
            _STATUS["installed"] = False
            _STATUS["reason"] = (
                f"not installed: {type(exc).__name__}: {exc} (vendor busy_loop_s=1 kept)"
            )
            logger.warning("tileinfer bridge: %s", _STATUS["reason"])
        return state()


def state() -> Dict[str, Any]:
    """What the self-report prints: what was asked for and what actually happened."""
    return {
        "seam": SEAM,
        "env": ENV,
        "installed": bool(_STATUS["installed"]),
        "enabled": bool(_STATUS["enabled"]),
        "busy_loop_s": _STATUS["busy_loop_s"],
        "readers": int(_STATUS["readers"]),
        "writers": int(_STATUS["writers"]),
        "busy_loop_s_seen": _STATUS["busy_loop_s_seen"],
        "spinloop_ext": bool(_STATUS["spinloop_ext"]),
        "switches": list(SWITCHES),
        "reason": str(_STATUS["reason"]),
    }


def reset_for_tests() -> None:
    """Restore the vendor ``__init__`` and forget the counters (test helper only)."""
    global _INSTALLED, _WRAPPED_CLASS, _ORIGINAL_INIT, _FIRST_READER
    _FIRST_READER = False
    if _WRAPPED_CLASS is not None and _ORIGINAL_INIT is not None:
        try:
            _WRAPPED_CLASS.__init__ = _ORIGINAL_INIT  # type: ignore[method-assign]
        except Exception:  # noqa: BLE001 - a test cleanup must not mask the real failure
            pass
    _INSTALLED = False
    _WRAPPED_CLASS = None
    _ORIGINAL_INIT = None
    _STATUS.update(
        installed=False, enabled=False, busy_loop_s=None, readers=0, writers=0,
        busy_loop_s_seen=None, spinloop_ext=False, reason="not installed",
    )


__all__ = [
    "BRIDGE_ENV",
    "CLASS",
    "DISABLE_ENV",
    "ENV",
    "MODULE",
    "SEAM",
    "SPINLOOP_ENV",
    "SWITCHES",
    "configure_from_env",
    "install",
    "reset_for_tests",
    "state",
]
