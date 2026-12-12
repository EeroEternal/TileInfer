"""Host-side attribution: which Python/ATen function owns the host time of a step.

Why this exists
---------------
The decode step of this service is ~20.3 ms, of which 6.470 ms is the eager segment outside
the aclgraph replay, and 83.8% of *that* segment is host busy (5.420 ms).  The step-prep
fusion (``step.prep.qsa``) removed 213 launches but moved the end-to-end number by only
238 us, so the host time is provably somewhere else.  Eleven MoE entry-point candidates had
already been probed and all reported zero hits, i.e. the previous method answered "which
*entry point* is running", not "which function is burning host time".

This module answers exactly one question: **rank the host functions inside one engine step by
own-time (``tottime``), with ``file:line``**.  It is a ranking instrument, nothing else.

The caveat (also in the manifest, by contract)
----------------------------------------------
``cProfile`` charges roughly **1 us per Python function call** (call overhead + timestamp
pair).  A decode step makes thousands of Python calls, so an instrumented step is slower than
an uninstrumented one and the absolute numbers here are inflated.  **Use this data to rank
functions and to read their share of host CPU, never as absolute latency.**  The probe also
must not add a measurement cost of its own: no device synchronisation, no
``torch_npu.synchronize``, no tensor read, no ``.item()`` / ``.cpu()`` / ``.tolist()``.  It
touches the profiler and a dict, nothing else (``tests/test_host_attr.py`` guards this on the
source).

What "our frames" means
-----------------------
Only frames from the serving stack are aggregated: modules resolved from the live
``vllm``, ``vllm_ascend``, ``torch`` and ``tileinfer`` imports.  The standard library,
``importlib``, ``pstats`` itself and this file are dropped, because their time is the
instrument, not the workload.  Aggregation is by ``(filename, funcname)`` - one logical
function spread over several call sites is one row, and the row's line is the line that
carried the most own time.

Recording shape
---------------
One sample is one profiled step::

    {"step": 50, "kind": "decode", "closed_by": "sample_tokens",
     "wall_ms": 27.4, "frames": 4123, "included_frames": 1187,
     "python_calls": 90211, "total_tottime_ms": 5.9, "included_tottime_ms": 5.1,
     "included_share": 0.86,
     "top": [{"file": ".../gpu_model_runner.py", "func": "_update_states", "line": 2311,
              "file_line": ".../gpu_model_runner.py:2311",
              "tottime_ms": 0.812, "calls": 1, "share": 0.137}, ...],
     "top_by_calls": [{"func": "to", "file": "~", "line": 0,
                       "file_line": "~:0", "tottime_ms": 0.4, "calls": 1183,
                       "share": 0.067, "callers": [...]}, ...],
     "calls_covered": 2314, "call_share": 0.553,
     "by_prefix": [{"prefix": "vllm_ascend", "calls": 1902, "calls_share": 0.455,
                    "tottime_ms": 2.1, "tottime_share": 0.36}, ...]}

Why a *second* ranking by call count
------------------------------------
On the device a decode step made **4182** Python calls while the ``tottime`` top 20 covered only
**404 (9.7%)**: the host time is spread over hundreds of functions, so "rank by own time" cannot
name an optimisation target.  Removing one host call is worth a calibrated **~1.1 us** (two
independent experiments agree: W1 238 us / 210 calls, A0 107 us / 99 calls), so the actionable
view is "rank by how often a function is called".  ``top_by_calls`` is that view; ``call_share``
says how much of the step the top 30 accounts for, so a low number is read as "the traffic is
further down the tail", not as "few calls".  ``by_prefix`` answers the ownership question
(``vllm_ascend`` vs ``vllm/models/qwen4_exp`` vs the rest) before any line is read.

``wall_ms`` is profiled time (inflated); ``total_tottime_ms`` is the sum of *all* frames'
own time and ``included_share`` says how much of it the serving stack accounts for - a
sudden drop in ``included_share`` means the time went somewhere this filter does not see,
which is itself a finding, not a reason to widen the filter silently.

What a large row does **not** prove: a blocking C wait (a synchronisation, a graph wait, a
device-to-host copy) issued directly by a Python frame is charged to that frame's ``tottime``,
so a big number can mean "this function waits", not "this function burns CPU".  Read ``calls``
and ``share`` together with the ``file:line`` before attributing work; the sampler/launch
boundary is visible, the reason for a wait is not.

Builtin rows: who called them, and how big the allocation was
-------------------------------------------------------------
A C builtin (``torch.zeros``, ``torch.clamp_max``, ``copy_``, ``to``, ``arange``) has no Python
frame of its own, so ``cProfile`` reports it under ``~:0`` and the ranking cannot say who called
it.  For exactly those rows this module adds two things:

* ``callers`` - the slowest 3 Python frames that called the builtin, taken from
  ``pstats``' own ``callers`` map (``(file, line, func) -> (cc, nc, tt)``)::

      "callers": [{"where": "/…/attn_utils.py:428 in build_attn_metadata",
                   "tottime_ms": 0.41, "calls": 1}, ...]

  Python function rows keep their existing ``file``/``file_line`` and carry **no** ``callers``
  key: their location is already the answer.

* ``alloc_sites`` - for ``torch.zeros`` / ``torch.arange`` only, and only inside a sampled step,
  a **read-only wrapper** records the call site, the requested size, the dtype and the device of
  the first 4 distinct call sites per function (8 rows max).  It never reads a tensor, never
  synchronises and returns the original object untouched; the wrapper is removed in a
  ``try/finally`` as soon as the window closes.  Turn it off with
  ``TILEINFER_HOST_ATTR_SIZES=0`` (it is **on** by default when the probe is on)::

      "alloc_sites": [{"where": "/…/attn_utils.py:428 in build_attn_metadata",
                       "size": "(16,)", "dtype": "torch.int64", "device": "npu:0",
                       "calls": 1}, ...]

The wrapper sits between the workload and the C function, so while it is installed ``pstats``
names the *wrapper* as the caller; the aggregation puts the recorded call site back, splitting
the wrapper's attributed time over the sites by call count.  Two limits are inherent and are
not defects: only attribute lookups on the ``torch`` module are redirected (a module-level
``from torch import zeros`` alias captured earlier keeps calling the original and therefore
records nothing), and the site is the *first* call's line, not every call's.
"""

from __future__ import annotations

import functools
import math
import os
import re
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "BUILTIN_CALLERS",
    "CAVEAT",
    "DEFAULT_EVERY",
    "DISABLE_ENV",
    "ENABLE_ENV",
    "EVERY_ENV",
    "HISTORY",
    "MANIFEST_ENV",
    "MAX_ALLOC_SITES",
    "RECORDER",
    "SEAM",
    "SITES_PER_FUNC",
    "SIZES_ENV",
    "TOP_CALLS_N",
    "TOP_N",
    "FrameFilter",
    "Recorder",
    "SizeProbe",
    "sizes_enabled",
    "step_kind",
]

#: Opt-in switch.  Unset (the default) means "install nothing, profile nothing".
ENABLE_ENV = "TILEINFER_HOST_ATTR"
#: Explicit "do not install", which wins over :data:`ENABLE_ENV` (the rollback arm).
DISABLE_ENV = "TILEINFER_DISABLE_HOST_ATTR"
#: Sample one step out of N (default 50).
EVERY_ENV = "TILEINFER_HOST_ATTR_EVERY"
#: Print the one-line JSON manifest after every sample and at exit (on whenever enabled).
MANIFEST_ENV = "TILEINFER_HOST_ATTR_MANIFEST"
#: Wrap ``torch.zeros`` / ``torch.arange`` inside the sampled step to record allocation sites.
#: **On by default** whenever the probe is on; ``TILEINFER_HOST_ATTR_SIZES=0`` turns it off.
SIZES_ENV = "TILEINFER_HOST_ATTR_SIZES"

DEFAULT_EVERY = 50
TOP_N = 20
#: Depth of the *call-count* ranking.  The tottime top 20 covers 9.7% of a 4182-call step, so
#: 30 rows are published for the frequency view without pretending it is exhaustive.
TOP_CALLS_N = 30
#: Filename-prefix buckets for "whose code are these calls".  Longest first: the qwen4_exp
#: subpackage is split out of ``vllm`` because it is the model code under optimisation, and
#: everything unmatched (standard library, ``~`` builtins, test doubles) lands in ``other``.
_PREFIX_BUCKETS = (
    "vllm/models/qwen4_exp/",
    "vllm_ascend/",
    "vllm/",
    "tileinfer/",
    "torch/",
    "numpy/",
)
_PREFIX_OTHER = "other"
#: How many recent samples to keep as a trend (the full sample is kept for the last one only).
HISTORY = 8
#: The manifest seam name; the self-report feature name derives from it.
SEAM = "host.attr"
#: A builtin row keeps its slowest N callers: "who called ``torch.zeros``".
BUILTIN_CALLERS = 3
#: Distinct allocation call sites recorded per wrapped function (4 + 4 = the row cap below).
SITES_PER_FUNC = 4
#: Hard cap on ``alloc_sites`` rows: one entry per call site, never more than this.
MAX_ALLOC_SITES = 8

#: The honesty contract.  Every consumer (docstring, docs/notes, metrics, manifest) repeats it.
CAVEAT = (
    "cProfile costs about 1 us per Python function call on top of the call itself, so a "
    "sampled step is slower than an unsampled one and these numbers rank host functions and "
    "give their share only - they are NOT absolute latency; a builtin row's tottime also "
    "includes the synchronous wait of the device-side memset it triggers, so it is not pure "
    "CPU time"
)

#: ``"0"``-style values are the only way to turn the size probe off (unset means on).
_OFF_VALUES = {"0", "false", "off", "no"}

#: The two allocators worth wrapping: pure allocation, no tensor content involved.
_SIZED_FUNCS = ("zeros", "arange")
#: ``pstats`` names a C function ``<built-in method torch.zeros>``; the word match is exact.
_SIZED_PATTERNS = {name: re.compile(rf"\b{name}\b") for name in _SIZED_FUNCS}

#: Packages whose frames are the workload.  ``numpy`` / stdlib are deliberately absent: a
#: conversion into numpy is a symptom, and leaving it out of the numerator keeps that visible.
_INTEREST_PACKAGES = ("vllm", "vllm_ascend", "torch", "tileinfer")

#: ``cProfile`` reports C-level frames under the filename ``"~"``.  Most of them are noise
#: (``time.sleep``, the profiler's own ``disable``), but the ATen/ACL OP wrappers are exactly
#: the boundary this probe exists to expose, so those are kept and nothing else is.
_BUILTIN_FILE = "~"
_ATEN_MARKERS = (
    "torch", "npu", "aten", "_c.", "_nn.", "hccl", "c10d", "acl", "cann",
)

_SELF_FILE = os.path.abspath(__file__)


def _prefix_of(filename: str) -> str:
    """Which ownership bucket a frame's file belongs to (longest prefix wins; never raises).

    Matched at a path boundary, because the profile records absolute paths: ``/x/vllm/...``
    matches ``vllm/`` while ``/x/my_vllm/...`` must not.  ``~`` (a C frame) and ``<frozen ...>``
    both land in ``other``; that is deliberate - they are not in any package's code.
    """
    try:
        text = str(filename).replace("\\", "/")
    except Exception:  # noqa: BLE001 - a broken filename is still grouped, as ``other``
        return _PREFIX_OTHER
    for prefix in _PREFIX_BUCKETS:
        if text.startswith(prefix) or f"/{prefix}" in text:
            return prefix.rstrip("/")
    return _PREFIX_OTHER


def step_kind(scheduler_output: Any) -> str:
    """``decode`` / ``prefill`` for one engine step, without touching a tensor.

    Same rule as the phase counters: a batch whose largest scheduled count is 1 is decode.
    ``""`` when the object does not say (the probe then still records, under an empty kind).
    """
    scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
    if not scheduled:
        return ""
    try:
        largest = max(int(value) for value in scheduled.values())
    except Exception:  # noqa: BLE001 - a diagnostic must never break a step
        return ""
    return "decode" if largest <= 1 else "prefill"


def _new_profile() -> Any:
    """One ``cProfile.Profile``.  A seam so a test can make construction fail on purpose."""
    import cProfile

    return cProfile.Profile()


# ------------------------------------------------------------------------ allocation sites
def sizes_enabled() -> bool:
    """Is the allocation-site probe on?  **Default on**; only an explicit ``0`` turns it off.

    The switch is read at install time (like the other switches), never per allocation: a
    ``getenv`` inside a step would be part of the workload it measures.
    """
    return os.environ.get(SIZES_ENV, "").strip().lower() not in _OFF_VALUES


def _alloc_where(frame: Any) -> str:
    """``file:line in func`` for the frame that called the allocator, absolute file."""
    code = frame.f_code
    try:
        filename = os.path.abspath(code.co_filename)
    except Exception:  # noqa: BLE001 - a synthetic filename is still readable as text
        filename = str(code.co_filename)
    return f"{filename}:{frame.f_lineno} in {code.co_name}"


def _number_text(value: Any) -> str:
    """A size component as text; ``int`` stays an ``int`` (``(4, 8)`` not ``(4.0, 8.0)``)."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return str(value)


def _size_text(name: str, args: Sequence[Any], kwargs: Dict[str, Any]) -> str:
    """The requested shape, from the arguments only.  Never looks at a tensor.

    ``torch.zeros(4, 8)``, ``torch.zeros((4, 8))`` and ``torch.zeros(size=(4, 8))`` all read as
    ``"(4, 8)"``; ``torch.arange(0, 9, 2)`` reads as ``"(5,)"`` (the length it allocates).
    """
    if name == "zeros":
        if "size" in kwargs:
            declared = kwargs["size"]
            dims = tuple(declared) if isinstance(declared, (tuple, list)) else (declared,)
        elif not args:
            return "?"
        elif len(args) == 1 and isinstance(args[0], (tuple, list)):
            dims = tuple(args[0])
        else:
            dims = tuple(args)
        # A one-dimensional size reads like a tuple, ``(4,)`` not ``(4)``.
        suffix = "," if len(dims) == 1 else ""
        return "(" + ", ".join(_number_text(dim) for dim in dims) + suffix + ")"

    # arange(start=0, end, step=1): the allocation is the resulting length.
    positional = list(args)
    if "end" in kwargs:
        start = kwargs.get("start", 0)
        end = kwargs["end"]
        step = kwargs.get("step", 1)
    elif len(positional) >= 2:
        start, end = positional[0], positional[1]
        step = positional[2] if len(positional) >= 3 else kwargs.get("step", 1)
    elif len(positional) == 1:
        start, end, step = 0, positional[0], kwargs.get("step", 1)
    else:
        return "?"
    try:
        length = int(math.ceil((float(end) - float(start)) / float(step)))
    except Exception:  # noqa: BLE001 - a symbolic bound is reported as text, not guessed
        return f"arange({start}, {end}, {step})"
    return f"({max(0, length)},)"


def _describe_alloc(name: str, args: Sequence[Any], kwargs: Dict[str, Any]) -> Tuple[str, str, str]:
    """``(size, dtype, device)`` as text, each field independently fault tolerant."""
    try:
        size = _size_text(name, args, kwargs)
    except Exception:  # noqa: BLE001
        size = "?"
    try:
        dtype = kwargs.get("dtype")
        dtype_text = "default" if dtype is None else str(dtype)
    except Exception:  # noqa: BLE001
        dtype_text = "?"
    try:
        device = kwargs.get("device")
        device_text = "default" if device is None else str(device)
    except Exception:  # noqa: BLE001
        device_text = "?"
    return size, dtype_text, device_text


def _merge_callers(acc: Dict[Any, List[float]], callers: Any) -> None:
    """Fold ``pstats``' ``caller -> (cc, nc, tt, ct)`` map into ``key -> [tt, calls]``.

    CPython has shipped both a 3-tuple and a 4-tuple for that value (the call-time tuple grew
    ``ct``), so the indices are read defensively instead of unpacked.  One builtin can appear
    under several profiler keys; merging keeps one caller map per ``(file, func)`` row, exactly
    like the row itself.
    """
    if not isinstance(callers, dict):
        return
    for key, value in callers.items():
        try:
            nc, tt = value[1], value[2]
        except Exception:  # noqa: BLE001 - a malformed caller entry is skipped
            continue
        slot = acc.get(key)
        if slot is None:
            acc[key] = [float(tt), float(int(nc))]
        else:
            slot[0] += float(tt)
            slot[1] += float(int(nc))


class SizeProbe:
    """Read-only wrappers around ``torch.zeros`` / ``torch.arange`` for one sampled step.

    Installed by :meth:`Recorder.begin` when the size switch is on, removed by
    :meth:`Recorder._finish` **before** the profile is read - always, including the exception
    paths - so a serving step never runs with a monkey-patched ``torch`` outside the window.

    Why a wrapper at all: ``pstats`` says a builtin was called 4 times, never how large the
    allocation was.  The wrapper reads the *arguments* (a tuple of ints), never the tensor, and
    returns the original object, so ``torch.equal`` against an unwrapped call is exact.

    The cost is one Python frame per allocation for the duration of one sampled step; the
    wrapper's own frame is instrument and is filtered out of the ranking.  Like the recorder it
    assumes one owner thread (two threads would restore each other's wrappers).

    Each call site (``file:line in func``) is recorded **once**, with the size of its first call,
    and only the first :data:`SITES_PER_FUNC` distinct sites of each function are kept.  Later
    calls only increment ``calls``: the point is "what allocates", not a call trace.
    """

    FUNCS = _SIZED_FUNCS

    def __init__(self, enabled: Optional[bool] = None) -> None:
        self.enabled = sizes_enabled() if enabled is None else bool(enabled)
        #: Wrapping failures and exceptions raised by the wrappers themselves.
        self.errors = 0
        self._armed = False
        self._originals: List[Tuple[Any, str, Any, Any]] = []
        self._sites: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._order: List[Tuple[str, str]] = []

    # ----------------------------------------------------------------------------- lifecycle
    def arm(self) -> bool:
        """Install the wrappers.  No-op when off or when ``torch`` is not imported.

        Importing ``torch`` here would make the probe a cost in a process that has not paid for
        it yet (and this module is deliberately torch-free); with no ``torch`` in
        ``sys.modules`` there is also nothing to wrap.

        The recorded sites always belong to the *current* window: a probe that is off (or a
        previous sample's rows) must not leak into this sample's ``alloc_sites``.
        """
        if not self.enabled:
            self.clear()
            return False
        if self._armed:
            return False
        self.clear()
        module = sys.modules.get("torch")
        if module is None:
            return False
        try:
            for name in _SIZED_FUNCS:
                original = getattr(module, name, None)
                if not callable(original) or getattr(original, "__tileinfer_size_probe__", ""):
                    continue
                wrapper = self._wrap(name, original)
                setattr(module, name, wrapper)
                self._originals.append((module, name, original, wrapper))
        except Exception:  # noqa: BLE001 - a patch failure must not break the step
            self.errors += 1
            self.disarm()
            return False
        self._armed = bool(self._originals)
        return self._armed

    def disarm(self) -> List[Dict[str, Any]]:
        """Restore every original and return the recorded rows.  Never raises."""
        rows = self.rows()
        for module, name, original, wrapper in reversed(self._originals):
            try:
                # Only put ours back: if something else wrapped on top, leave it alone.
                if getattr(module, name, None) is wrapper:
                    setattr(module, name, original)
            except Exception:  # noqa: BLE001
                self.errors += 1
        self._originals.clear()
        self._armed = False
        return rows

    @property
    def armed(self) -> bool:
        """Whether the wrappers are currently installed."""
        return self._armed

    def clear(self) -> None:
        """Forget the recorded sites (a new window starts empty)."""
        self._sites = {}
        self._order = []

    # -------------------------------------------------------------------------------- rows
    def rows(self) -> List[Dict[str, Any]]:
        """The ``alloc_sites`` list: one entry per distinct call site, capped."""
        out: List[Dict[str, Any]] = []
        for func, where in self._order:
            site = self._sites.get(func, {}).get(where)
            if site is None:
                continue
            out.append(dict(site))
            if len(out) >= MAX_ALLOC_SITES:
                break
        return out

    def site_counts(self, funcname: str) -> List[Tuple[str, int]]:
        """``[(where, calls)]`` recorded for a builtin row, in first-seen order.

        Used by the aggregation to undo the wrapper: while it is installed ``pstats`` charges
        the builtin to the wrapper frame, and the recorded site is the real caller.
        """
        for name in _SIZED_FUNCS:
            if _SIZED_PATTERNS[name].search(str(funcname)):
                return [
                    (where, int(site["calls"]))
                    for where, site in self._sites.get(name, {}).items()
                ]
        return []

    # ---------------------------------------------------------------------------- recording
    def _wrap(self, name: str, original: Any) -> Any:
        probe = self

        @functools.wraps(original)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            try:
                probe._record(name, args, kwargs, sys._getframe(1))
            except Exception:  # noqa: BLE001 - recording must never change the call
                probe.errors += 1
            return original(*args, **kwargs)

        wrapper.__tileinfer_size_probe__ = name  # type: ignore[attr-defined]
        return wrapper

    def _record(
        self,
        name: str,
        args: Sequence[Any],
        kwargs: Dict[str, Any],
        frame: Any,
    ) -> None:
        if not self._armed:
            return
        where = _alloc_where(frame)
        known = self._sites.setdefault(name, {})
        site = known.get(where)
        if site is not None:
            site["calls"] += 1
            return
        if len(known) >= SITES_PER_FUNC:
            return  # the first SITES_PER_FUNC distinct sites are the map; later ones add nothing
        size, dtype, device = _describe_alloc(name, args, kwargs)
        known[where] = {
            "where": where,
            "size": size,
            "dtype": dtype,
            "device": device,
            "calls": 1,
        }
        self._order.append((name, where))


class FrameFilter:
    """Keep only frames from the serving stack; drop the instrument and the standard library.

    ``roots`` is resolved lazily from the *live* modules, so a wheel install, an editable
    install and a source checkout all work without a path list to maintain.  A test may pass
    ``roots`` explicitly; then discovery never happens.
    """

    def __init__(self, roots: Optional[Sequence[str]] = None) -> None:
        self._explicit = roots is not None
        self._roots: Tuple[str, ...] = tuple(roots) if roots is not None else ()
        self._discovered = roots is not None
        self._ignored: Tuple[str, ...] = (_SELF_FILE,)

    def ignore_file(self, path: str) -> None:
        """Never aggregate this file (the installer's own wrapper frame is instrument, not work)."""
        try:
            absolute = os.path.abspath(path)
        except Exception:  # noqa: BLE001
            return
        if absolute not in self._ignored:
            self._ignored = self._ignored + (absolute,)

    def _discover(self) -> Tuple[str, ...]:
        roots: List[str] = []
        for name in _INTEREST_PACKAGES:
            path = getattr(sys.modules.get(name), "__file__", None)
            if not path:
                continue
            root = os.path.dirname(os.path.abspath(path))
            if root not in roots:
                roots.append(root)
        return tuple(sorted(roots))

    @property
    def roots(self) -> Tuple[str, ...]:
        """Directories whose frames count, in sorted order (empty when nothing is imported).

        Discovery happens once: ``interesting`` runs for every profiled frame, so probing
        ``sys.modules`` there would make the instrument the workload.
        """
        if not self._discovered:
            self._roots = self._discover()
            self._discovered = True
        return self._roots

    @property
    def explicit(self) -> bool:
        """Whether the roots were supplied by the caller (discovery is then never used)."""
        return self._explicit

    def interesting(self, filename: str, funcname: str = "") -> bool:
        """Is this frame part of the workload?  Never raises on ``<frozen ...>`` names.

        ``C`` frames (``"~"``) are kept only when the name names an ATen/ACL/HCCL entry
        point: ``time.sleep`` and the profiler's own ``disable`` are instrument, while
        ``torch._C._nn.linear`` is the op cost this probe is asked to rank.
        """
        if filename == _BUILTIN_FILE:
            lowered = (funcname or "").lower()
            return any(marker in lowered for marker in _ATEN_MARKERS)
        if not filename or filename.startswith("<"):
            return False
        try:
            path = os.path.abspath(filename)
        except Exception:  # noqa: BLE001 - a synthetic filename is simply not interesting
            return False
        if path in self._ignored:
            return False  # the instrument's own frames
        for root in self.roots:
            if path == root or path.startswith(root + os.sep):
                return True
        return False


class Recorder:
    """Step counter + one-step-at-a-time ``cProfile`` window + ``(file, func)`` aggregation.

    Not thread safe on purpose: the bridge wraps *the* per-step entry point of a worker, which
    is called from one thread.  Running it from two threads would interleave two enable/
    disable windows on the same thread profiler, so the contract is "one owner thread".

    Two derived views ride along with the ranking: ``callers`` on every builtin row (who called
    the C function) and ``alloc_sites`` on the sample (which ``torch.zeros``/``arange`` call
    sites ran, and how large they asked to be - see :class:`SizeProbe`).
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        every: int = DEFAULT_EVERY,
        top_n: int = TOP_N,
        frame_filter: Optional[FrameFilter] = None,
        on_sample: Optional[Callable[[], None]] = None,
        clock: Callable[[], float] = time.perf_counter,
        sizes: Optional[bool] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.every = int(every)
        self.top_n = int(top_n)
        self.frame_filter = frame_filter if frame_filter is not None else FrameFilter()
        #: Called once after each completed sample (the bridge writes the manifest line there).
        self.on_sample = on_sample
        self.clock = clock
        self.steps = 0
        self.samples = 0
        self.errors = 0
        self.last: Optional[Dict[str, Any]] = None
        self.history: List[Dict[str, Any]] = []
        self._sizes = SizeProbe(enabled=sizes)
        self._profile: Any = None
        self._t0 = 0.0
        self._sample_step = 0
        self._kind = ""
        self._depth = 0

    # ------------------------------------------------------------------ configuration
    def configure(
        self,
        enabled: bool,
        every: int,
        top_n: int = TOP_N,
        on_sample: Optional[Callable[[], None]] = None,
        sizes: Optional[bool] = None,
    ) -> None:
        """Set the sample schedule once, at install time (never per step)."""
        self.enabled = bool(enabled)
        try:
            self.every = max(1, int(every))
        except (TypeError, ValueError):
            self.every = DEFAULT_EVERY
        self.top_n = max(1, int(top_n))
        self.on_sample = on_sample
        self._sizes.enabled = sizes_enabled() if sizes is None else bool(sizes)

    # -------------------------------------------------------------------------- window
    def begin(self, scheduler_output: Any = None) -> bool:
        """Start the window if this call is *the* sampled step.  Returns "opened".

        Re-entrancy: a runner whose ``execute_model`` calls ``super().execute_model`` would
        otherwise advance the step counter twice and misalign ``every``.  Only the outermost
        call counts a step; nested calls return ``False``.
        """
        if not self.enabled or self.every <= 0:
            return False
        outer = self._depth == 0
        self._depth += 1
        if not outer:
            return False
        self.steps += 1
        if self.steps % self.every != 0:
            return False
        if self._profile is not None:
            # The previous sampled step never reached its closing half (an early return or a
            # runner without ``sample_tokens``).  Close it instead of profiling two steps.
            self._finish("next_begin")
        try:
            profile = _new_profile()
            profile.enable()
        except Exception:  # noqa: BLE001 - a probe must never break the step it measures
            self.errors += 1
            return False
        self._profile = profile
        # Arm the allocation-site wrappers *before* the clock starts, so their installation is
        # not charged to the sampled step as workload.
        try:
            self._sizes.arm()
        except Exception:  # noqa: BLE001 - a wrapper that cannot install is an error, not a raise
            self.errors += 1
        self._t0 = self.clock()
        self._sample_step = self.steps
        self._kind = step_kind(scheduler_output)
        return True

    def leave(self, close: bool = True) -> None:
        """End the ``execute_model`` half.

        ``close=True`` finishes the window here, which is correct for a runner whose
        ``execute_model`` contains sampling.  With a split runner (``execute_model`` then
        ``sample_tokens``) the window is closed by :meth:`end` instead, so the sampler's host
        time is inside the sample rather than silently outside it.
        """
        if self._depth:
            self._depth -= 1
        if self._depth == 0 and close:
            self._finish("execute_model")

    def end(self) -> None:
        """Close the window (idempotent: no open window is a no-op)."""
        if self._depth:
            self._depth -= 1
        if self._depth == 0:
            self._finish("sample_tokens")

    def close_open(self, reason: str = "forced") -> None:
        """Close a window abandoned by an exception path; used by ``reset`` / uninstall."""
        self._depth = 0
        self._finish(reason)

    def _finish(self, reason: str) -> None:
        profile = self._profile
        self._profile = None
        # Restore ``torch.zeros`` / ``torch.arange`` *first*, on every closing path: a step must
        # never run with the wrappers installed once it is outside the sampling window.
        try:
            size_rows = self._sizes.disarm()
        except Exception:  # noqa: BLE001 - a failed restore is an error count, not a crash
            self.errors += 1
            size_rows = []
        if profile is None:
            return
        wall = 0.0
        try:
            wall = self.clock() - self._t0
        except Exception:  # noqa: BLE001
            self.errors += 1
        try:
            profile.disable()
        except Exception:  # noqa: BLE001 - a failed disable must not leave the profiler on
            self.errors += 1
        try:
            sample = self._collect(profile, wall, reason)
        except Exception:  # noqa: BLE001 - a broken sample is an error count, not a crash
            self.errors += 1
            return
        sample["step"] = self._sample_step
        sample["kind"] = self._kind
        sample["alloc_sites"] = list(size_rows[:MAX_ALLOC_SITES])
        self.samples += 1
        self.last = sample
        top = sample.get("top") or []
        self.history.append(
            {
                "step": sample["step"],
                "kind": sample["kind"],
                "wall_ms": sample["wall_ms"],
                "included_share": sample["included_share"],
                "top": top[0]["file_line"] if top else "",
                "top_share": top[0]["share"] if top else 0.0,
            }
        )
        del self.history[:-HISTORY]
        if self.on_sample is not None:
            try:
                self.on_sample()
            except Exception:  # noqa: BLE001 - the manifest must not break the step
                self.errors += 1

    # --------------------------------------------------------------------- aggregation
    def _collect(self, profile: Any, wall: float, reason: str) -> Dict[str, Any]:
        """Aggregate one finished profile into ``(file, funcname)`` rows, slowest first."""
        profile.create_stats()
        raw = getattr(profile, "stats", None)
        if not isinstance(raw, dict):  # pragma: no cover - defensive for other profilers
            import pstats

            raw = pstats.Stats(profile).stats

        groups: Dict[Tuple[str, str], Dict[str, Any]] = {}
        by_prefix: Dict[str, Dict[str, float]] = {}
        total_tt = 0.0
        total_calls = 0
        frames = 0
        for key, value in raw.items():
            try:
                filename, lineno, funcname = key
                _cc, nc, tt, _ct, callers = value
            except Exception:  # noqa: BLE001 - an unexpected key is skipped, not fatal
                continue
            frames += 1
            own = float(tt)
            total_tt += own
            total_calls += int(nc)
            # Prefix aggregation covers **all** frames, not only the "interesting" ones: the
            # point is exactly to show how much of the step is somebody else's code (stdlib,
            # numpy, ``~`` builtins), so its buckets must sum to ``python_calls``/total time.
            prefix = _prefix_of(str(filename))
            bucket = by_prefix.get(prefix)
            if bucket is None:
                bucket = by_prefix[prefix] = {"calls": 0.0, "tottime": 0.0}
            bucket["calls"] += int(nc)
            bucket["tottime"] += own
            if not self.frame_filter.interesting(str(filename), str(funcname)):
                continue
            group = groups.get((str(filename), str(funcname)))
            if group is None:
                group = {
                    "file": str(filename),
                    "func": str(funcname),
                    "line": int(lineno),
                    "tottime": 0.0,
                    "calls": 0,
                    "_line_tt": -1.0,
                    "_callers": {} if str(filename) == _BUILTIN_FILE else None,
                }
                groups[(str(filename), str(funcname))] = group
            group["tottime"] += own
            group["calls"] += int(nc)
            if own > group["_line_tt"]:
                # The reported line is the one that carried the most own time, not the first.
                group["_line_tt"] = own
                group["line"] = int(lineno)
            if group["_callers"] is not None:
                _merge_callers(group["_callers"], callers)

        included_tt = sum(group["tottime"] for group in groups.values())
        ranked = sorted(groups.values(), key=lambda item: item["tottime"], reverse=True)
        top: List[Dict[str, Any]] = []
        for group in ranked[: self.top_n]:
            entry = {
                "file": group["file"],
                "func": group["func"],
                "line": group["line"],
                "file_line": f"{group['file']}:{group['line']}",
                "tottime_ms": round(group["tottime"] * 1e3, 3),
                "calls": group["calls"],
                "share": round(group["tottime"] / total_tt, 4) if total_tt > 0 else 0.0,
            }
            if group["_callers"] is not None:
                # Only a builtin has no frame of its own, so only a builtin needs a caller map.
                entry["callers"] = self._builtin_callers(group)
            top.append(entry)

        # Frequency ranking ("where is the call traffic"), same row shape as ``top``.  The
        # tie-break is own time, so two equally-frequent rows are still ordered usefully.
        by_calls: List[Dict[str, Any]] = []
        for group in sorted(
            groups.values(),
            key=lambda item: (-item["calls"], -item["tottime"], item["file"], item["func"]),
        )[:TOP_CALLS_N]:
            entry = {
                "file": group["file"],
                "func": group["func"],
                "line": group["line"],
                "file_line": f"{group['file']}:{group['line']}",
                "tottime_ms": round(group["tottime"] * 1e3, 3),
                "calls": group["calls"],
                "share": round(group["tottime"] / total_tt, 4) if total_tt > 0 else 0.0,
            }
            if group["_callers"] is not None:
                entry["callers"] = self._builtin_callers(group)
            by_calls.append(entry)
        calls_covered = sum(entry["calls"] for entry in by_calls)
        prefix_rows = [
            {
                "prefix": name,
                "calls": int(bucket["calls"]),
                "calls_share": (
                    round(bucket["calls"] / total_calls, 4) if total_calls > 0 else 0.0
                ),
                "tottime_ms": round(bucket["tottime"] * 1e3, 3),
                "tottime_share": (
                    round(bucket["tottime"] / total_tt, 4) if total_tt > 0 else 0.0
                ),
            }
            for name, bucket in sorted(
                by_prefix.items(), key=lambda item: (-item[1]["calls"], item[0])
            )
        ]
        return {
            "closed_by": reason,
            "wall_ms": round(wall * 1e3, 3),
            "frames": frames,
            "included_frames": len(groups),
            "python_calls": total_calls,
            "total_tottime_ms": round(total_tt * 1e3, 3),
            "included_tottime_ms": round(included_tt * 1e3, 3),
            "included_share": round(included_tt / total_tt, 4) if total_tt > 0 else 0.0,
            "top": top,
            "top_by_calls": by_calls,
            "calls_covered": int(calls_covered),
            "call_share": round(calls_covered / total_calls, 4) if total_calls > 0 else 0.0,
            "by_prefix": prefix_rows,
        }

    def _builtin_callers(self, group: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The slowest :data:`BUILTIN_CALLERS` callers of one C function, ``where`` as text.

        While the allocation-size wrapper is installed, ``pstats`` names *the wrapper* as the
        caller of ``torch.zeros``; a caller from this file is therefore re-attributed to the
        sites the wrapper recorded, splitting the wrapper's time over them by call count.  Both
        halves of the probe have to agree, or the row would say "host_attr.py called zeros".
        """
        merged: Dict[str, List[float]] = {}

        def add(where: str, tt: float, calls: float) -> None:
            slot = merged.get(where)
            if slot is None:
                merged[where] = [float(tt), float(calls)]
            else:
                slot[0] += float(tt)
                slot[1] += float(calls)

        wrapper_entries: List[Tuple[float, float]] = []
        for (file, line, func), (tt, calls) in (group.get("_callers") or {}).items():
            if str(file) == _SELF_FILE:
                wrapper_entries.append((float(tt), float(calls)))
                continue
            add(f"{file}:{line} in {func}", tt, calls)

        sites = self._sizes.site_counts(group["func"])
        if wrapper_entries and sites:
            total_site_calls = float(sum(count for _where, count in sites)) or 1.0
            wrapper_tt = sum(tt for tt, _calls in wrapper_entries)
            for where, count in sites:
                add(where, wrapper_tt * (count / total_site_calls), count)
        elif wrapper_entries:
            # The wrapper ran but recorded nothing (a failed ``_record``): stay honest and name
            # the wrapper frame instead of inventing a site.
            stale_tt = sum(tt for tt, _calls in wrapper_entries)
            stale_calls = sum(calls for _tt, calls in wrapper_entries)
            add(f"{_SELF_FILE} size wrapper in {group['func']}", stale_tt, stale_calls)

        ranked = sorted(merged.items(), key=lambda item: (-item[1][0], item[0]))
        return [
            {
                "where": where,
                "tottime_ms": round(tt * 1e3, 3),
                "calls": int(calls),
            }
            for where, (tt, calls) in ranked[:BUILTIN_CALLERS]
        ]

    # ------------------------------------------------------------------------ reporting
    def snapshot(self) -> Dict[str, Any]:
        """Counters + the last sample + the trend; safe to call at any time."""
        return {
            "enabled": self.enabled,
            "every": self.every,
            "top_n": self.top_n,
            "steps_seen": self.steps,
            "samples": self.samples,
            "errors": self.errors,
            "open": self._profile is not None,
            "caveat": CAVEAT,
            "sizes": self._sizes.enabled,
            "sizes_armed": self._sizes.armed,
            "sizes_errors": self._sizes.errors,
            "last": self.last,
            "history": list(self.history),
            "frame_roots": list(self.frame_filter.roots),
        }

    def reset(self) -> None:
        """Stand down and forget everything; used by tests and by ``uninstall``."""
        self.close_open("reset")
        try:
            self._sizes.disarm()
        except Exception:  # noqa: BLE001 - a restore failure is already counted above
            self.errors += 1
        self._sizes.clear()
        self.enabled = False
        self.steps = 0
        self.samples = 0
        self.errors = 0
        self.last = None
        self.history.clear()
        self._depth = 0
        self._kind = ""
        self._sample_step = 0


#: The process-wide recorder.  The bridge configures it and wraps the per-step entry point.
RECORDER = Recorder()
