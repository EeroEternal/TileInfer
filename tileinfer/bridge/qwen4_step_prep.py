"""Installation half of R57 (``step.prep.qsa``): the only place that touches vllm / vllm-ascend.

Split mirrors P2's ``qwen4_gbsa.py``: ``providers/capability/qwen4_step_prep.py`` (L4) owns the
source transform, the re-JIT and the launch, this module owns

* reading the vendor kernel / method source and its module globals,
* the two bindings (module global + class attribute) and their own fail-closed gates,
* the per-seam counters and the ``TILEINFER_STEP_PREP_MANIFEST`` distribution dump.

Why a module global and a class attribute, and not a per-op replacement: the vendor already
swaps the module global itself (``vllm_ascend/models/qwen4_exp/qsa.py:823``), so that seam is
proven; and ``qsa_indexer.QSAIndexerMetadataBuilder.build`` looks the name up in the module at
**call** time, so binding it reaches builders that were constructed before us.

Ordering hazard that decides the shape of this module: ``qsa.py`` performs its swap at *its*
import time, which is later than TileInfer's plugin install.  Rebinding only
``qsa_indexer.build_qsa_metadata`` would therefore be undone.  So the binding is written to
**both** names -- the global, and ``_build_qsa_metadata_torch`` (the very object ``qsa.py``
assigns).  A late ``qsa.py`` import then installs TileInfer by itself.

The same ordering decides *which* vendor callable is the fallback: at install time the global is
still ``build_qsa_metadata_triton`` (``qsa_indexer.py:570-572``, PDL intrinsics and all), while
the path this service actually runs is ``_build_qsa_metadata_torch`` (installed by
``qsa.py:823``).  A fallback must reproduce the *production* arm, so the captured object is the
Torch function, **never** whatever the global happened to be at install time (R71 §1.6).

Why a **runtime** toggle (``TILEINFER_STEP_PREP_QSA_CONTROL``)
-------------------------------------------------------------
The B2 acceptance is currently "whole-arm" A/B: each arm restarts the service, and a start costs
about 3.5 minutes, so the two arms are minutes apart on a host that also runs somebody else's
``vllm serve``.  Measured on this box: the *same* base code produced 12.515 / 15.655 ms eight
minutes apart, i.e. sigma ~ 1 ms.  At that sigma, five pairs and a target effect of 900 us give
**power 0.25** -- a real 900 us win is called INCONCLUSIVE three times out of four, and the
obvious fix (more pairs) costs card-hours that are not available.

The drift is common-mode: it comes from the host state (CPU contention, page cache, clocks), not
from the branch the engine takes.  If both measurements are taken in **one process, twenty
seconds apart**, that common mode mostly cancels and the pair difference is left with the
within-process noise (~50 us in the same window), which is the only way to reach a decisive
result without changing machines.

So this seam can be **flipped at runtime** from a control file.  The switch is a measurement
instrument, not a production decision: the install-time state (``TILEINFER_STEP_PREP_QSA``) still
decides whether anything is bound at all, and with ``TILEINFER_STEP_PREP_QSA_CONTROL`` unset the
hot path is **byte-for-byte today's**: one module-global compare, **no ``open``/``stat``**, and
the installed path is the only path that can run.

Switches
--------
``TILEINFER_STEP_PREP_QSA``            **default on** (unset = enabled).  ``0|false|no|off`` is an
                                      explicit opt-out, ``1|true|yes|on`` an explicit opt-in, and
                                      an unparseable value fails closed to *off* (a mis-spelled
                                      switch must never put an unvalidated seam on a serving
                                      path).  Flipped by R103: the B2 device judgement PASSed --
                                      per-step host delta median **-210 us**, 6/6 same sign, sign
                                      test p=0.0156 against the pre-registered 200 us gate -- so
                                      the measured win ships by default instead of waiting.
``TILEINFER_DISABLE_QWEN4_STEP_PREP=1`` the rollback arm: never import, never bind.  It wins over
                                      the enable switch and is what an A/B reverts to.
``TILEINFER_STEP_PREP_QSA=0``          the same rollback expressed on the enable switch (kept
                                      because the measurement harness already sets it).
``TILEINFER_STEP_PREP_MANIFEST=1``    print the per-seam call distribution once, at ``SIGTERM``
                                      *and* at ``atexit`` (the B2 teardown is ``kill -TERM``,
                                      which does not run ``atexit``).
``TILEINFER_STEP_PREP_QSA_CONTROL=<path>``
                                      runtime toggle: poll ``path`` once every
                                      ``TILEINFER_STEP_PREP_QSA_POLL_EVERY`` metadata calls
                                      (default 16); ``1|on`` -> fused path, ``0|off`` ->
                                      delegate to the captured vendor Torch function, anything
                                      else / an unreadable file -> **keep the previous state**
                                      (fail-safe: a half-written control file must never make
                                      the engine guess).  Read once per poll, never per step.

The toggle's liveness counters (``toggle_polls``, ``path_fused_calls``, ``path_vendor_calls``,
``toggle_switches``) are the evidence that *both* paths actually ran; without them a run whose
control file was never read looks exactly like a run where the two paths measure the same.

Default-on has three consequences worth stating where the switches are implemented:

* a **non-qwen4** model leaves the seams ``not applicable`` instead of warning.  The default is
  model-scoped (``covers={"model_type": "qwen4_moe"}``), so a LFM3/Nemotron start must not log
  "requested but not installed" on every boot -- that is how a warning stops being read.
* ``qwen4_meta_fuse`` (opt-in) rewrites the same ``_prepare_gbsa`` block, and the mutual
  exclusion of design §7.4 now fires for an operator who arms meta_fuse while step-prep is on by
  default: in the bring-up order step-prep binds first and meta_fuse refuses with ``conflict``.
  Run a meta-fuse A/B with ``TILEINFER_STEP_PREP_QSA=0`` in the environment.
* "installed" stopped being enough evidence the moment it became the default: on a service that
  is expected to run the fused path, ``metadata_calls == 0`` is a broken install.  ``health()``
  says so (``installed-without-calls``) and the manifest/self-report carry the verdict.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import signal
import sys
import textwrap
import threading
from collections import Counter
from typing import Any, Dict, Optional

_VENDOR_QSA_INDEXER = "vllm.models.qwen4_exp.common.qsa_indexer"
_VENDOR_INPUT_ADAPTER = "vllm_ascend.models.qwen4_exp.input_adapter"

_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_STEP_PREP"
_ENABLE_ENV = "TILEINFER_STEP_PREP_QSA"
#: Default-on.  Unset means enabled (R103 PASS); the only ways off are an explicit
#: ``TILEINFER_STEP_PREP_QSA=0|false|no|off`` or the rollback switch above.  Same fail-closed
#: rule as the HC.combine fuse: an unparseable value is "off" and is counted, because a
#: mis-spelled switch must never arm an unvalidated seam.
_DEFAULT_ON = True
_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_BAD_VALUE_WARNED = False
_MANIFEST_ENV = "TILEINFER_STEP_PREP_MANIFEST"
#: Optional belt: dump every N ``build_qsa_metadata`` calls (0 = off).  The SIGTERM handler is
#: the primary path, but vLLM's engine core installs **its own** SIGTERM handler
#: (``vllm/v1/engine/core.py:1715``); if that happens *after* ours it silently replaces the dump
#: (only ``atexit`` survives, which ``kill -TERM`` skips).  A periodic line makes the evidence
#: independent of that ordering; it is opt-in so the default path is untouched.
_MANIFEST_EVERY_ENV = "TILEINFER_STEP_PREP_MANIFEST_EVERY"
#: Runtime toggle (see the module docstring).  Unset = today's behaviour, one global compare on
#: the hot path and **no file system access at all**; set = the seam re-reads this file every
#: ``_TOGGLE_POLL_ENV`` calls and switches between the fused and the vendor path in-process.
_TOGGLE_ENV = "TILEINFER_STEP_PREP_QSA_CONTROL"
_TOGGLE_POLL_ENV = "TILEINFER_STEP_PREP_QSA_POLL_EVERY"
#: 16 calls is ~8 steps at 2 metadata calls per step: a 20 s measurement block still gets ~10
#: polls, so a block boundary is honoured within ~1% of the block, while the file is touched
#: ~8 times/s instead of every step.
TOGGLE_POLL_DEFAULT = 16

logger = logging.getLogger("tileinfer.bridge.qwen4_step_prep")

#: The two callables the vendor module may legitimately hold when we install.
_KNOWN_METADATA_FNS = ("build_qsa_metadata_triton", "_build_qsa_metadata_torch")

_STATE: Dict[str, Any] = {
    "installed": False,
    "reason": "not attempted",
    "disabled": False,
    "metadata_seam": False,
    "gbsa_seam": False,
    "vendor_source_len": 0,
    "gbsa_transform": "not attempted",
    #: Name of the captured vendor callable the fallback arms invoke.  Recorded (and printed in
    #: the manifest / self-report) because capturing the wrong one is a silent behaviour change:
    #: it is the difference between "the vendor Torch path" and "the PDL Triton path vllm-ascend
    #: replaced" (R71 §1.6).
    "fallback_target": None,
    #: Whether this model is the one the capability covers.  ``False`` means the vendor qwen4
    #: modules do not exist here (LFM3/Nemotron), which is *not* a failure and must not warn:
    #: the capability is declared ``covers={"model_type": "qwen4_moe"}``, so the default-on
    #: switch is a no-op elsewhere.  Set only on the "could not bind" path in ``install()``.
    "applicable": True,
}

#: Per-seam counters.  Always incremented (one dict bump on a host-bound path is noise next to
#: the launch it annotates) so a metrics dump never has to be armed in advance.
#:
#: Contract: **every key here is incremented somewhere in this module.**  A declared-but-never-
#: bumped entry is a fake metric and is worse than no metric (R71 §1.2); the invariant is pinned
#: by ``test_no_counter_is_declared_without_an_increment``.
_COUNTERS: Dict[str, int] = {
    # seam 1: qsa_indexer.build_qsa_metadata
    "metadata_calls": 0,
    "metadata_ours": 0,
    "metadata_fallback_gate": 0,
    "metadata_fallback_error": 0,
    "metadata_tail_primed": 0,
    "metadata_tail_trimmed": 0,
    "metadata_tail_evicted": 0,
    # seam 2: input_adapter._prepare_gbsa
    "gbsa_calls": 0,
    "gbsa_ours": 0,
    "gbsa_fused_launches": 0,
    "gbsa_cache_hits": 0,
    "gbsa_fallback_error": 0,
    # runtime toggle (CONTROL): polls, and the per-path dispatch counts that prove *both* paths
    # ran in this process.  ``path_fused_calls``/``path_vendor_calls`` count seam-1 dispatches
    # only (seam 2 follows the same polled state; its own calls are already in ``gbsa_calls``).
    "toggle_polls": 0,
    "path_fused_calls": 0,
    "path_vendor_calls": 0,
    "toggle_switches": 0,
}

_ORIG_METADATA_TORCH: Any = None
_ORIG_METADATA_CURRENT: Any = None
_ORIG_PREPARE_GBSA: Any = None
_OURS: Any = None

#: ``PAD_SLOT_ID`` from vLLM: the value the resident ``slot_mapping`` buffer must carry in the
#: rows the fused kernel does not write (``qsa_indexer.py:155``/``:186``).
_PAD_SLOT_ID = -1

#: Resident buffers already primed to ``PAD_SLOT_ID``, mapped to ``[buffer, last_num_tokens]``.
#: The vendor Torch path calls ``out.fill_(PAD_SLOT_ID)`` on the **whole** resident buffer and
#: then copies ``[:n]``, so its tail is -1 *every call*; the fused kernel (like upstream vLLM's
#: own Triton path) only writes ``[:n]``.  Priming once is not enough: ``slot_mapping_buffer`` is
#: allocated with ``max_num_batched_tokens`` and lives for the process, while ``num_tokens``
#: changes per step (a prefill of 8192 followed by a decode of 16 is the normal shape), so when
#: ``n`` **shrinks** the rows in ``[n, previous_n)`` keep the previous step's slot values instead
#: of -1 (R71 §1.5).  The list holds the tensor for two reasons: the strong reference keeps
#: ``id()`` from being reused by a different resident buffer, and ``[1]`` is the high-water mark
#: needed to restore the tail in one small fill on the transitions where ``n`` shrinks.
#:
#: The mapping is **capped** at ``MAX_PRIMED_BUFFERS`` (insertion-ordered = least recently used
#: first).  Without a cap, any caller that hands us a fresh ``slot_mapping`` per step would grow
#: the dict without bound *and* pin every one of those buffers in device memory through the
#: strong reference -- a slow OOM with no error and no counter (R72 review).  Eviction is safe:
#: the dropped buffer's next visit takes the "first prime" branch, which re-fills the **whole**
#: buffer with -1 before the kernel writes ``[:n]``, i.e. exactly what the Torch arm does anyway;
#: it is just one full-buffer fill instead of nothing (bit-identical output, see the docstring of
#: ``_keep_slot_tail_padded``).
_PRIMED_BUFFERS: Dict[tuple, list] = {}

#: Hard cap on ``_PRIMED_BUFFERS``.  The production call site has exactly one resident buffer, so
#: this is a safety valve against a non-resident caller, not a tuning knob; 8 leaves room for a
#: few concurrent shapes (e.g. DP ranks in one process) without ever pinning an unbounded set.
MAX_PRIMED_BUFFERS = 8

#: ``(n, num_groups, compress_ratio, circular)`` tuples already known to fall back.  Design
#: §6 forbids retrying a shape that failed once: the try/except is cheap only when it is cold.
_FALLBACK_SHAPES: set = set()

#: Gate rejections bucketed by *which* check fired.  ``metadata_fallback_gate`` alone cannot
#: answer that: a real service run showed ``fallback_gate=499, ours=0`` and every one of the ten
#: checks has a different fix, so the histogram is the difference between a diagnosis and a
#: guess.  Only the reject path bumps it (the fused path pays one ``is None`` compare), and it is
#: **not** gated on ``MANIFEST``: the self-report may dump ``metrics()`` without a manifest.
_GATE_REASONS: Counter = Counter()

#: First gate **pass** and first gate **reject** input snapshot.  Primitives only (ints, shapes,
#: dtype names) -- never tensor data, never an ``.item()``/host sync.  At most two small dicts per
#: process, recorded only when a manifest is armed, so the default path is unchanged.
_GATE_PROBES: Dict[str, Optional[Dict[str, Any]]] = {"pass": None, "fail": None}
_MANIFEST_ARMED = False

#: Once-only guard for ``_dump_manifest``: the dump is reachable from ``SIGTERM`` *and* from
#: ``atexit``, and two lines per process would make "count once" impossible for a reader.
_MANIFEST_DUMPED = False

#: ``MANIFEST_EVERY`` value (0 = off): write one manifest line every N metadata calls.  Set by
#: ``install()`` only when ``TILEINFER_STEP_PREP_MANIFEST=1`` too.
_MANIFEST_EVERY = 0

#: Runtime-toggle state, armed once by ``install()`` from the environment and never re-read.
#: ``_TOGGLE_PATH is None`` (the default) is the zero-syscall fast path: the hot path only loads
#: this global and compares it to ``None``.
_TOGGLE_PATH: Optional[str] = None
_TOGGLE_EVERY = TOGGLE_POLL_DEFAULT
#: Calls since the last poll; reset after each poll so the period is N *calls*, not wall time.
_TOGGLE_TICK = 0
#: Last **known** path.  Starts at ``True`` because install-time opted-in means the fused path is
#: the one that was installed; the first poll resolves a control file that says ``0|off``.  An
#: unreadable/illegal file never flips it (``_read_toggle_state`` returns ``None``).
_TOGGLE_FUSED = True

#: The SIGTERM disposition that was in place before ``_on_sigterm``; chained, not swallowed.
_SIGTERM_PREV: Any = None

#: Gate ceiling from design §4.2.  ``block_table.shape[1] * storage_block_size`` must stay
#: inside the int32 proof (``< 2**31``), which it does by a wide margin at these bounds.
MAX_TOKENS = 8192
MAX_BLOCK_TABLE_COLUMNS = 8192
VALID_COMPRESS_RATIOS = (1, 2, 4, 8)
VALID_STORAGE_BLOCK_SIZES = (64, 128, 256, 512)


def _env_enabled() -> bool:
    """``TILEINFER_STEP_PREP_QSA`` resolved to a bool, default **on** (``_DEFAULT_ON``).

    Three values, and the default is the middle one:

    ==========================  =======
    ``unset`` / empty           enabled
    ``1|true|yes|on``           enabled
    ``0|false|no|off``          disabled
    anything else               disabled, once-per-process WARNING

    Junk fails closed, like every other switch in this tree: a typo must not be able to arm a
    seam nobody validated.  It cannot be "enabled by accident" because the default already *is*
    enabled; the failure it prevents is the opposite one, an operator believing they disabled it.
    """
    global _BAD_VALUE_WARNED
    raw = os.environ.get(_ENABLE_ENV)
    if raw is None or not str(raw).strip():
        return bool(_DEFAULT_ON)
    value = str(raw).strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    if not _BAD_VALUE_WARNED:
        _BAD_VALUE_WARNED = True
        logger.warning(
            "TileInfer step.prep.qsa: invalid %s=%r; known values are 0/1 (and unset = on). "
            "Keeping it off", _ENABLE_ENV, raw,
        )
    return False


def configure_from_env() -> Dict[str, Any]:
    """Read the switches once; the trace surface never touches ``os.environ``.

    ``explicit`` is true only when ``TILEINFER_STEP_PREP_QSA`` carries a value.  It is what
    separates "off because it is not this model" (quiet, see ``install``) from "off because
    somebody asked for it" (which must be reported).
    """
    raw_enable = os.environ.get(_ENABLE_ENV)
    explicit = raw_enable is not None and str(raw_enable).strip() != ""
    disabled = os.environ.get(_DISABLE_ENV, "").strip().lower() in _TRUE
    enabled = _env_enabled()
    manifest = os.environ.get(_MANIFEST_ENV, "").strip().lower() in _TRUE
    try:
        manifest_every = max(0, int(os.environ.get(_MANIFEST_EVERY_ENV, "0") or 0))
    except ValueError:
        manifest_every = 0
    return {"enabled": enabled, "disabled": disabled, "explicit": explicit,
            "manifest": manifest, "manifest_every": manifest_every}


def _read_toggle_state(path: str) -> Optional[bool]:
    """``1|on`` -> fused, ``0|off`` -> vendor, anything else / unreadable -> ``None``.

    ``None`` is not a path: it means "no new information", and the caller keeps the previous
    state.  That is the whole fail-safe contract -- a control file caught mid-write (empty,
    truncated, or holding junk) must never silently move the measurement to the other arm, or
    the paired difference would be polluted by a flip nobody recorded.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            body = fh.read().strip().lower()
    except (OSError, UnicodeError):
        return None
    if body in ("1", "on"):
        return True
    if body in ("0", "off"):
        return False
    return None


def _poll_toggle() -> bool:
    """Poll the control file on schedule and return the path to take for **this** call.

    Called only when ``_TOGGLE_PATH is not None`` (the caller inlines that compare), so the
    default path never enters this function.  ``open().read().strip()`` happens once per
    ``_TOGGLE_EVERY`` calls: the seam runs twice per decode step, and reading a file every step
    would put an avoidable ``open`` on the very path this instrument exists to time.
    """
    global _TOGGLE_TICK, _TOGGLE_FUSED
    _TOGGLE_TICK += 1
    if _TOGGLE_TICK % _TOGGLE_EVERY:
        return _TOGGLE_FUSED
    _TOGGLE_TICK = 0
    _COUNTERS["toggle_polls"] += 1
    state = _read_toggle_state(_TOGGLE_PATH)  # type: ignore[arg-type]
    if state is not None and state != _TOGGLE_FUSED:
        _TOGGLE_FUSED = state
        _COUNTERS["toggle_switches"] += 1
        _STATE["path"] = "fused" if state else "vendor"
        logger.info("TileInfer step.prep.qsa: runtime toggle -> %s path", _STATE["path"])
    return _TOGGLE_FUSED


def _arm_toggle_from_env() -> None:
    """Read the runtime-toggle switches once, at install time (never per call).

    Deliberately not part of ``configure_from_env``: that function is the *install* decision
    (enabled / disabled / manifest) and has its own pinned contract.  The toggle is an
    instrument that can only exist on top of a bound seam, so it is armed here, after the
    install switch was already honoured, and it can never turn a not-installed seam on.
    """
    global _TOGGLE_PATH, _TOGGLE_EVERY, _TOGGLE_TICK, _TOGGLE_FUSED
    path = (os.environ.get(_TOGGLE_ENV) or "").strip()
    try:
        every = int(os.environ.get(_TOGGLE_POLL_ENV, "") or TOGGLE_POLL_DEFAULT)
    except ValueError:
        every = TOGGLE_POLL_DEFAULT
    _TOGGLE_PATH = path or None
    _TOGGLE_EVERY = max(1, every)
    _TOGGLE_TICK = 0
    _TOGGLE_FUSED = True
    _STATE.update(control=_TOGGLE_PATH, poll_every=_TOGGLE_EVERY,
                  path="fused" if _TOGGLE_FUSED else "vendor")
    if _TOGGLE_PATH is not None:
        logger.info(
            "TileInfer step.prep.qsa: runtime toggle armed on %s (poll every %d metadata calls)",
            _TOGGLE_PATH, _TOGGLE_EVERY,
        )


def toggle_state() -> Dict[str, Any]:
    """The runtime toggle's own report block (never raises)."""
    try:
        return {
            "armed": _TOGGLE_PATH is not None,
            "control": _TOGGLE_PATH,
            "poll_every": int(_TOGGLE_EVERY),
            "path": "fused" if _TOGGLE_FUSED else "vendor",
            "tick": int(_TOGGLE_TICK),
        }
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a dump
        return {"armed": False, "error": f"{type(exc).__name__}: {exc}"}


def _seam_identity() -> Dict[str, Any]:
    """Live object-identity probe: is the vendor global (still) the installed function?

    This replaces the old ``metadata_rebinds`` counter, which could never fire: a rebind of
    ``qsa_indexer.build_qsa_metadata`` is *unobservable from inside* the function that the
    rebind removed -- we would simply never be called again.  Identity read at dump time is the
    observable form of the same question (R71 §3.1), and it is what the independent verifier
    asserts, so the manifest now carries it.  Never raises; ``None`` when the seam is not bound.
    """
    try:
        if not _STATE.get("metadata_seam"):
            return {"global_is_ours": None, "torch_attr_is_ours": None, "fallback": None}
        module = sys.modules.get(_VENDOR_QSA_INDEXER)
        if module is None:
            return {"global_is_ours": None, "torch_attr_is_ours": None,
                    "fallback": _STATE.get("fallback_target")}
        return {
            "global_is_ours": getattr(module, "build_qsa_metadata", None)
            is _build_qsa_metadata_ours,
            "torch_attr_is_ours": getattr(module, "_build_qsa_metadata_torch", None)
            is _build_qsa_metadata_ours,
            "fallback": _STATE.get("fallback_target"),
        }
    except Exception as exc:  # noqa: BLE001 - a probe must never break a dump
        return {"error": f"{type(exc).__name__}: {exc}"}


#: Decode steps that must have run before "installed and zero metadata calls" is a *failure*
#: rather than "the service has not decoded yet".  The counter is the graph dispatcher's own
#: ``bridge.metrics.COUNTERS.decode_calls`` -- the existing per-step counter, read at dump time.
#: No new polling: ``health()`` is only called from the manifest/metrics/self-report dumps, which
#: already exist.  100 steps is 200 expected metadata calls, i.e. a window in which a working
#: seam that is on the executed path cannot stay at zero.
NO_CALL_STEPS_MIN = 100


def _decode_steps() -> int:
    """Decode steps this process has dispatched, from the existing counter.  Never raises.

    ``metrics.COUNTERS.decode_calls`` is bumped by the bridged ``CudagraphDispatcher`` /
    ``CudaGraphManager`` dispatch (``bridge/seams.py``) once capture is done, so it is the
    process's own step clock rather than a second instrument.  It stays 0 in a box where that
    hook could not bind (no vLLM, an eager-only run): the verdict then remains
    ``installed-but-never-called``, which is honest -- nothing proves steps ran either.
    """
    try:
        from . import metrics as metrics_mod

        return max(0, int(getattr(metrics_mod.COUNTERS, "decode_calls", 0)))
    except Exception:  # noqa: BLE001 - a diagnostic must never break a dump
        return 0


def health() -> Dict[str, Any]:
    """The verdict on the *install*, not on the speed-up.  Never raises.

    Why this exists: with the seam on by default, "installed" is no longer evidence that the
    fused path runs.  R77.1 measured exactly that failure -- ``metadata_fallback_gate=499``,
    ``metadata_ours=0`` -- for a whole campaign, because every counter that could have caught it
    was read by a human after the fact.  The rule here is the one ``qwen4_meta_fuse`` already
    applies to ``hits``: **an install that never runs is a failed install**, not a slow one.

    Verdicts:

    ``not-applicable``              this start's plan does not ask for the capability (or, with
                                    no plan to ask, the vendor qwen4 modules are absent): the
                                    model is not Qwen4.  Nothing is claimed, nothing is failed.
    ``not-installed``               the switch is off / the bind refused.
    ``installed-but-never-called``  bound, steps have not reached ``NO_CALL_STEPS_MIN`` yet.
    ``installed-without-calls``     bound, steps ran, **zero** metadata calls -> FAILED.
    ``installed``                   bound and called at least once.

    Deliberately *not* a speed verdict: ``metadata_ours == 0`` with ``metadata_calls > 0`` means
    every call took the vendor fallback, which the counters below report as plain numbers rather
    than folding into the verdict (the gate histogram is the diagnosis, not this line).
    """
    counters = dict(_COUNTERS)
    calls = int(counters.get("metadata_calls", 0))
    ours = int(counters.get("metadata_ours", 0))
    gbsa_calls = int(counters.get("gbsa_calls", 0))
    steps = _decode_steps()
    installed = bool(_STATE.get("installed"))
    applicable = bool(_STATE.get("applicable", True))
    if not applicable:
        verdict = "not-applicable"
    elif not installed:
        verdict = "not-installed"
    elif calls == 0 and steps >= NO_CALL_STEPS_MIN:
        verdict = "installed-without-calls"
    elif calls == 0:
        verdict = "installed-but-never-called"
    else:
        verdict = "installed"
    return {
        "ok": verdict == "installed",
        # ``failed`` is the verdict a service start must not accept silently: it is the
        # "switched on, installed, running steps, and never entered" state.
        "failed": verdict == "installed-without-calls",
        "verdict": verdict,
        "installed": installed,
        "applicable": applicable,
        "calls": calls,
        "ours": ours,
        "gbsa_calls": gbsa_calls,
        "fallback_gate": int(counters.get("metadata_fallback_gate", 0)),
        "steps": steps,
        "steps_min": NO_CALL_STEPS_MIN,
    }


def _health_line() -> str:
    """The one-line form carried in ``reason`` (manifest/self-report read this string)."""
    try:
        block = health()
        line = (
            f"calls={block['calls']} ours={block['ours']} steps={block['steps']} "
            f"verdict={block['verdict']}"
        )
        if block["failed"]:
            line += " -> FAILED install (bound but never entered)"
        return line
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a dump
        return f"health unavailable: {type(exc).__name__}: {exc}"


def _tl_block() -> Dict[str, Any]:
    """The provider's TileLang decision/launch state, for the metrics dump.  Never raises.

    This is the block that used to be missing entirely: ``tl.mode`` (here: the arm state) and
    the P9 counters ``tl_calls`` / ``tl_fired`` plus the observed ``rows`` histogram.  Import is
    local so the bridge never pulls the provider at module import time.
    """
    try:
        from ..providers.capability import qwen4_step_prep as Q4

        return dict(Q4.tl_state())
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a dump
        return {"error": f"{type(exc).__name__}: {exc}"}


def metrics() -> Dict[str, Any]:
    """This provider's block for a metrics dump (never raises)."""
    tl = _tl_block()
    return {"state": dict(_STATE), "counters": dict(_COUNTERS),
            "seams": _seam_identity(),
            # The kernel-language decision next to the capability decision (P9), plus the
            # observed rows.  Top-level copies make the block self-describing without knowing
            # the provider schema; ``tl`` carries the full state (switch/module/error/...).
            "tl": tl,
            "calls": tl.get("calls", 0),
            "tl_calls": tl.get("tl_calls", 0),
            "tl_fired": tl.get("tl_fired", 0),
            "rows_min": tl.get("rows_min"),
            "rows_max": tl.get("rows_max"),
            "rows_hist": dict(tl.get("rows_hist") or {}),
            # Install liveness: the default-on seam must prove it was *entered*, not just bound
            # (``installed-without-calls`` is the R77.1 failure turned into a machine verdict).
            "health": health(),
            # Runtime-toggle evidence: the path currently selected, how often the control file
            # was actually read, and how many times the seam changed arms.  ``path_*_calls`` live
            # in ``counters`` (they are bumped on the hot path); this block says what they mean.
            "toggle": toggle_state(),
            # Gate diagnosis: which check rejects (top 5 buckets) and the first pass/fail inputs.
            # Without it a run that never takes the fused path looks identical to a run whose
            # fused path is merely not faster (R77.1).
            **_gate_report(),
            "fallback_shapes": len(_FALLBACK_SHAPES),
            # Boundedness evidence for the primed-buffer cache (R72 review): a long run must show
            # this at 1 (one resident buffer) and never above ``MAX_PRIMED_BUFFERS``.
            "primed_buffers": len(_PRIMED_BUFFERS),
            "primed_buffer_limit": MAX_PRIMED_BUFFERS}


def _publish_metrics() -> None:
    """Register this block with ``bridge/metrics.py`` so it appears in every dump.

    Before this call existed the third TileLang default flip had no metrics block at all --
    ``tileinfer/bridge/metrics.py`` snapshot listed every neighbour but not ``step_prep`` --
    so "ACTIVE 3/3" could only be derived from source.  Never raises: a metrics hook must not
    break installation.
    """
    try:
        from . import metrics as _metrics

        _metrics.record_step_prep(metrics)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass


def state() -> Dict[str, Any]:
    """Self-report block (``tileinfer.bridge.selfreport``): requested vs actually bound.

    Written from this module's own ``_STATE`` -- the reason a seam refused to bind is the whole
    point, and ``install()`` already stores it there.  Never raises and never imports vendor code,
    so the report can render before/without the install.

    ``enabled`` is the *configuration* answer (unset = on), ``applicable`` says whether this
    model is the one the capability covers, and an installed seam appends the health line to
    ``reason`` so a single self-report row carries the "bound but never entered" verdict.
    """
    try:
        env = configure_from_env()
        enabled = bool(env["enabled"]) and not bool(env["disabled"])
        installed = bool(_STATE.get("installed"))
        reason = str(_STATE.get("reason") or "not attempted")
        if installed:
            reason = f"{reason}; {_health_line()}"
        return {
            "enabled": enabled,
            "installed": installed,
            "applicable": bool(_STATE.get("applicable", True)),
            "verified": bool(installed and health()["ok"]),
            "reason": reason,
            "metadata_seam": bool(_STATE.get("metadata_seam")),
            "gbsa_seam": bool(_STATE.get("gbsa_seam")),
            "gbsa_transform": _STATE.get("gbsa_transform"),
            "fallback_target": _STATE.get("fallback_target"),
            "counters": dict(_COUNTERS),
            "health": health(),
        }
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break start-up
        return {"installed": False, "reason": f"state() failed: {type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------------------------
# seam 2: the source transform of ``_prepare_gbsa``'s integer prefix
# --------------------------------------------------------------------------------------------

_GBSA_CAST_ANCHOR = """    token_to_req = raw.token_to_req[:rows].to(torch.int64)
"""

_GBSA_BLOCK_ANCHOR = """    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        raw.seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
    max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    counts = counts.clamp_max(max_groups)
"""

_GBSA_BLOCK_REPLACEMENT = """    max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    visible, counts = _tileinfer_visible_counts(
        raw, positions, rows, max_groups, prepared_this_step
    )
"""


def transform_gbsa_source(src: str) -> str:
    """Replace the 12-op integer prefix of ``_prepare_gbsa`` with one fused launch.

    Two anchors, both exact.  The ``token_to_req`` int64 cast goes away with the block that was
    its only consumer (``raw.seq_lens[token_to_req]``): the fused kernel loads the int32 buffer
    and applies the wraparound itself, so the cast would be 9 dead launches per step.
    Everything else in the method -- including the signature tuple that keys the per-step cache
    and the ``generic_block_sparse_attention_metadata`` call -- stays byte identical.
    """
    src = textwrap.dedent(src)
    if _GBSA_CAST_ANCHOR not in src:
        raise RuntimeError("`token_to_req = raw.token_to_req[:rows].to(torch.int64)` anchor missing")
    if _GBSA_BLOCK_ANCHOR not in src:
        raise RuntimeError("the visible/counts block anchor is missing from _prepare_gbsa")
    out = src.replace(_GBSA_CAST_ANCHOR, "")
    out = out.replace(_GBSA_BLOCK_ANCHOR, _GBSA_BLOCK_REPLACEMENT)
    if "raw.seq_lens[token_to_req]" in out:
        raise RuntimeError("a second read of raw.seq_lens[token_to_req] survived the transform")
    return out


def _make_visible_counts(module_ns: Dict[str, Any]):
    """Build ``_tileinfer_visible_counts`` against the vendor module's own namespace."""
    from ..providers.capability import qwen4_step_prep as Q4

    ratio = int(module_ns["GBSA_COMPRESS_RATIO"])

    def _tileinfer_visible_counts(raw, positions, rows, max_groups, prepared_this_step):
        _COUNTERS["gbsa_calls"] += 1
        # The cache key must NOT be a second `_tensor_storage_signature(...)` of the same three
        # tensors the method already signs: that call is ~9 us each on this box, three of them
        # twice over is 51-55 us per step, a quarter of the 200 us the B2 criterion has to
        # resolve.  `prepared_this_step` is rebuilt every step, so buffer identity inside it is
        # already "this step's buffer"; `data_ptr()` gives the same discrimination for ~0.1 us.
        key = (
            "tileinfer.step_prep.visible_counts",
            int(rows),
            int(max_groups),
            raw.token_to_req.data_ptr(),
            positions.data_ptr(),
            raw.seq_lens.data_ptr(),
        )
        hit = prepared_this_step.get(key)
        if hit is not None:
            _COUNTERS["gbsa_cache_hits"] += 1
            return hit
        # Runtime toggle: seam 2 follows the state seam 1 polled (it does **not** poll again --
        # one poll site keeps ``toggle_polls`` a single, interpretable number).  The "vendor" arm
        # here is ``visible_counts_torch``, the arithmetic-equivalent transcription of the five
        # vendor lines that the fused kernel was verified bitwise against (R71/R72).  It is the
        # same object this seam's own error fallback already uses; the cache key is identical for
        # both arms because both write the same values, so a switch never returns a stale entry
        # with different numbers.
        if not _TOGGLE_FUSED:
            out = Q4.visible_counts_torch(
                raw.token_to_req[:rows].to(positions.dtype), positions,
                raw.seq_lens, int(rows), int(max_groups), ratio,
            )
            prepared_this_step[key] = out
            return out
        try:
            out = Q4.launch_visible_counts(
                raw.token_to_req[:rows], positions, raw.seq_lens, int(rows),
                int(max_groups), ratio,
            )
            _COUNTERS["gbsa_fused_launches"] += 1
            _COUNTERS["gbsa_ours"] += 1
        except Exception as exc:  # noqa: BLE001 - never break the step
            _COUNTERS["gbsa_fallback_error"] += 1
            logger.warning("TileInfer step-prep: visible/counts fused launch failed: %s", exc)
            out = Q4.visible_counts_torch(
                raw.token_to_req[:rows].to(positions.dtype), positions,
                raw.seq_lens, int(rows), int(max_groups), ratio,
            )
        prepared_this_step[key] = out
        return out

    return _tileinfer_visible_counts


# --------------------------------------------------------------------------------------------
# seam 1: the module-global metadata builder
# --------------------------------------------------------------------------------------------

#: ``reason`` prefix -> stable bucket.  Prefixes, not equality, because each string embeds the
#: offending value (``num_tokens 9000 > 8192``); bucketing the literal string would fragment the
#: histogram per shape and hide the one check that is actually blocking.
_GATE_BUCKETS = (
    ("empty batch", "empty batch"),
    ("num_tokens ", "num_tokens > MAX_TOKENS"),
    ("compress_ratio ", "compress_ratio not in VALID_COMPRESS_RATIOS"),
    ("circular_buffer_size ", "circular_buffer_size < 0"),
    ("storage_block_size ", "storage_block_size <= 0"),
    ("block_table width ", "block_table width > MAX_BLOCK_TABLE_COLUMNS"),
    ("block_table dtype ", "block_table dtype not int32/int64"),
    ("common slot_mapping dtype ", "slot_mapping dtype not int32/int64"),
    ("shape marked fallback", "shape marked fallback"),
    ("shape probe", "shape probe"),
)


def _gate_bucket(reason: str) -> str:
    """Map a gate reason (which embeds the offending value) to a stable histogram bucket."""
    for prefix, bucket in _GATE_BUCKETS:
        if reason.startswith(prefix):
            return bucket
    return "other"


def _probe_gate_inputs(common_attn_metadata, storage_block_size, compress_ratio,
                       circular_buffer_size) -> Dict[str, Any]:
    """The gate's actual inputs as JSON primitives: shapes and dtype names, no tensor data.

    ``Tensor.shape``/``Tensor.dtype`` are host-side attributes even for a device tensor, so this
    never synchronises the stream, and it runs at most twice per process (first pass, first
    reject).  A missing or odd field degrades to a short string instead of raising: a probe that
    can break a step would be worse than the blind spot it removes.
    """
    def _get(fn, default=None):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - explain a rejection, never become one
            return f"<{type(exc).__name__}>"

    table = getattr(common_attn_metadata, "block_table_tensor", None)
    slots = getattr(common_attn_metadata, "slot_mapping", None)
    return {
        "num_tokens": _get(lambda: int(common_attn_metadata.num_actual_tokens)),
        "num_reqs": _get(lambda: int(common_attn_metadata.query_start_loc.shape[0]) - 1),
        "compress_ratio": _get(lambda: int(compress_ratio)),
        "circular_buffer_size": _get(lambda: int(circular_buffer_size)),
        "storage_block_size": _get(lambda: int(storage_block_size)),
        # The two dtypes are the checks most likely to differ between the verifier's hand-built
        # metadata and the real runner, so they are reported even when they are the reason.
        "block_table_shape": _get(lambda: [int(x) for x in table.shape]),
        "block_table_dtype": _get(lambda: str(table.dtype)),
        "slot_mapping_dtype": _get(lambda: str(slots.dtype)),
        "max_tokens": MAX_TOKENS,
        "max_block_table_columns": MAX_BLOCK_TABLE_COLUMNS,
        "valid_compress_ratios": list(VALID_COMPRESS_RATIOS),
    }


def _note_gate(reason: Optional[str], common_attn_metadata, storage_block_size,
               compress_ratio, circular_buffer_size) -> None:
    """Record one gate decision: bucket a reject, snapshot the first pass/reject inputs."""
    outcome = "pass" if reason is None else "fail"
    try:
        if reason is not None:
            _GATE_REASONS[_gate_bucket(reason)] += 1
    except Exception:  # noqa: BLE001
        pass
    if _MANIFEST_ARMED and _GATE_PROBES[outcome] is None:
        try:
            probe = _probe_gate_inputs(common_attn_metadata, storage_block_size,
                                       compress_ratio, circular_buffer_size)
            if reason is not None:
                probe["reason"] = reason
            _GATE_PROBES[outcome] = probe
        except Exception:  # noqa: BLE001
            _GATE_PROBES[outcome] = {"error": "probe failed"}


def _gate_report(limit: int = 5) -> Dict[str, Any]:
    """The gate's evidence block: top-``limit`` reject buckets and the input snapshots."""
    try:
        # Stable sort: equal counts keep insertion order, so the ranking is deterministic and the
        # first bucket seen is not silently replaced by an arbitrary alphabetical neighbour.
        ranked = sorted(_GATE_REASONS.items(), key=lambda item: -item[1])[:max(1, int(limit))]
        reasons = {name: int(count) for name, count in ranked}
    except Exception:  # noqa: BLE001
        reasons = {}
    try:
        total = int(sum(_GATE_REASONS.values()))
    except Exception:  # noqa: BLE001
        total = 0
    return {
        "gate_reasons": reasons,
        "gate_rejections": total,
        "gate_inputs": {key: (dict(value) if isinstance(value, dict) else value)
                        for key, value in _GATE_PROBES.items()},
    }


def _gate_metadata(common_attn_metadata, storage_block_size, compress_ratio,
                   circular_buffer_size, k_work_metadata_buffer) -> Optional[str]:
    """Return a fallback reason, or ``None`` to take the fused path.  Design §4.2."""
    try:
        num_tokens = int(common_attn_metadata.num_actual_tokens)
        num_reqs = int(common_attn_metadata.query_start_loc.shape[0]) - 1
        block_table = common_attn_metadata.block_table_tensor
    except Exception as exc:  # noqa: BLE001
        return f"shape probe: {type(exc).__name__}: {exc}"
    if num_tokens == 0 or num_reqs <= 0:
        return "empty batch"
    if num_tokens > MAX_TOKENS:
        return f"num_tokens {num_tokens} > {MAX_TOKENS}"
    if int(compress_ratio) not in VALID_COMPRESS_RATIOS:
        return f"compress_ratio {compress_ratio} not in {VALID_COMPRESS_RATIOS}"
    if int(circular_buffer_size) < 0:
        return f"circular_buffer_size {circular_buffer_size} < 0"
    if int(storage_block_size) <= 0:
        return f"storage_block_size {storage_block_size} <= 0"
    if block_table.dim() != 2 or block_table.shape[1] > MAX_BLOCK_TABLE_COLUMNS:
        return f"block_table width {tuple(block_table.shape)} over the int32 proof"
    import torch

    if block_table.dtype not in (torch.int32, torch.int64):
        return f"block_table dtype {block_table.dtype}"
    # ``slot_mapping`` is only **read** by the fused kernel, element-wise:
    # ``tl.load(common_slot_mapping_ptr + token_idx, mask=mapped, other=-1) >= 0``
    # (``qsa_indexer.py:316``).  The load returns whatever the pointer's dtype is, the compare is
    # against an int literal, and the *output* is always the vendor's resident **int64** buffer
    # (``qsa_indexer.py:634-635``), so int32 and int64 are equally supported.  The production
    # v2 runner passes int32 (``vllm_ascend/worker/v2/block_table.py:74-79``: "reshape_and_cache
    # requires int32 slot mappings"), so an int64-only gate rejected 499 of 500 real calls and
    # the fused path never ran (R77.2).
    if common_attn_metadata.slot_mapping.dtype not in (torch.int32, torch.int64):
        return f"common slot_mapping dtype {common_attn_metadata.slot_mapping.dtype}"
    shape = (num_tokens, num_reqs, int(compress_ratio), int(circular_buffer_size))
    if shape in _FALLBACK_SHAPES:
        return "shape marked fallback earlier in this process"
    return None


def _keep_slot_tail_padded(slot_mapping_buffer, num_tokens: int) -> None:
    """Keep the rows the kernel will not write at ``PAD_SLOT_ID`` when ``num_tokens`` shrinks.

    The vendor Torch arm fills the **whole** resident buffer each call (``qsa_indexer.py:155``,
    ``:186``); the fused kernel only writes ``[:num_tokens]``.  Priming once is therefore only
    equivalent while ``num_tokens`` is non-decreasing.  It is not: the resident buffer is sized
    ``max_num_batched_tokens`` (``qsa_indexer.py:633-636``) and lives for the process, while a
    step's token count moves between prefill (thousands) and decode (tens), so a later, smaller
    step would leave the *previous* step's slots in ``[n, previous_n)`` instead of -1.

    The fix costs nothing in the decode steady state: the high-water mark is tracked per buffer
    and only a **shrinking** transition pays one small fill of ``[n, previous_n)`` -- the region
    above ``previous_n`` is already -1, so the whole tail is -1 again afterwards, byte for byte
    the buffer the Torch arm would have produced.

    Eviction (``MAX_PRIMED_BUFFERS``, see ``_PRIMED_BUFFERS``) does **not** need to be undone
    before dropping an entry: a buffer that comes back after being evicted re-enters the
    ``primed is None`` branch, which fills the whole buffer with -1 *before* the kernel writes
    ``[:n]``.  That is the same buffer the Torch arm produces, so the result is bit-identical;
    the only difference is that this one step pays a full-buffer fill instead of a tail trim.
    A hit is moved to the end, so the hot resident buffer is the last candidate for eviction and
    a long run's steady state still primes once (``metadata_tail_primed`` stays flat).
    """
    key = (id(slot_mapping_buffer), int(slot_mapping_buffer.numel()))
    primed = _PRIMED_BUFFERS.get(key)
    if primed is not None:
        # Least-recently-used order: a buffer in use every step can never be the victim while
        # only a bounded set of others appears.  ``dict`` is insertion-ordered (3.7+), so a hit
        # is re-inserted at the end; that is two dict ops, no launch, and no extra import.
        del _PRIMED_BUFFERS[key]
        _PRIMED_BUFFERS[key] = primed
    else:
        limit = max(1, int(MAX_PRIMED_BUFFERS))
        while len(_PRIMED_BUFFERS) >= limit:
            oldest = next(iter(_PRIMED_BUFFERS))
            del _PRIMED_BUFFERS[oldest]
            _COUNTERS["metadata_tail_evicted"] += 1
        slot_mapping_buffer.fill_(_PAD_SLOT_ID)
        # The strong reference is the point: keyed on identity, the entry must also *keep* the
        # object alive, or a freed buffer's address could be reused by a new one and the prime
        # would be skipped for a buffer that was never primed.
        primed = [slot_mapping_buffer, 0]
        _PRIMED_BUFFERS[key] = primed
        _COUNTERS["metadata_tail_primed"] += 1
    previous_n = int(primed[1])
    if num_tokens < previous_n:
        slot_mapping_buffer[int(num_tokens):previous_n].fill_(_PAD_SLOT_ID)
        _COUNTERS["metadata_tail_trimmed"] += 1
    primed[1] = int(num_tokens)


def _note_vendor_wrote_slot_buffer(slot_mapping_buffer, num_tokens: int) -> None:
    """Keep the primed high-water mark true when the **vendor** arm writes the buffer.

    The vendor Torch arm fills the *whole* resident buffer with ``PAD_SLOT_ID`` and then copies
    ``[:n]`` (``qsa_indexer.py:155-156``/``:186-187`` via
    ``_logical_to_physical_qsa_slots(..., out=...)``), so after it returns, the tail above ``n``
    is -1 again and the high-water mark is exactly ``n``.  Recording that is what makes a
    fused -> vendor -> fused round trip safe: if the vendor call ran with a *larger* ``n`` than
    the last fused call and the mark were left alone, the next fused call with an ``n`` between
    the two would see ``num_tokens >= previous_n``, skip the trim, and leave the vendor arm's
    slot values in ``[n, previous_n)`` for ever -- a stale tail the vendor path would never
    produce.

    A buffer that is not tracked needs no entry: the next fused call takes the "first prime"
    branch and fills the whole buffer, which is byte-identical to the vendor arm's own fill.
    """
    key = (id(slot_mapping_buffer), int(slot_mapping_buffer.numel()))
    primed = _PRIMED_BUFFERS.get(key)
    if primed is not None:
        primed[1] = int(num_tokens)


def _forget_primed_buffer(slot_mapping_buffer) -> None:
    """Drop the high-water mark for a buffer whose contents are no longer known.

    Only the vendor arm's *exception* path needs this: the fill happens before the copy, so a
    raise can leave the buffer in either state.  Dropping the entry is fail-safe -- the next
    fused call re-primes the whole buffer, which is what the vendor arm would have produced.
    """
    _PRIMED_BUFFERS.pop((id(slot_mapping_buffer), int(slot_mapping_buffer.numel())), None)


def _vendor_arm(common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
                visible_blocks_buffer, slot_mapping_buffer, *, storage_block_size: int,
                compress_ratio: int, circular_buffer_size: int,
                k_work_metadata_buffer=None, request_capacity: Optional[int] = None):
    """Delegate to the captured vendor Torch function; the only place that calls it.

    Three callers reach this: the runtime toggle says ``0|off``, the gate rejects a shape, and
    the fused launch failed.  Keeping the delegate in one function is what makes the toggle's
    bookkeeping (``path_vendor_calls``, the primed high-water mark) apply to **every** vendor
    dispatch instead of only the new one.
    """
    _COUNTERS["path_vendor_calls"] += 1
    # With `circ == 0 and cr == 1` neither arm writes the resident buffer (the vendor returns the
    # caller's own ``slot_mapping`` view), so there is no high-water mark to maintain.  ``None``
    # appears in the fail-closed tests (an empty batch that never reaches a buffer).
    if slot_mapping_buffer is not None and (
        int(circular_buffer_size) > 0 or int(compress_ratio) != 1
    ):
        _note_vendor_wrote_slot_buffer(
            slot_mapping_buffer, int(common_attn_metadata.num_actual_tokens)
        )
    try:
        return _ORIG_METADATA_TORCH(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    except BaseException:
        _forget_primed_buffer(slot_mapping_buffer)
        raise


def _build_qsa_metadata_ours(
    common_attn_metadata,
    token_to_req_buffer,
    logical_positions_buffer,
    visible_blocks_buffer,
    slot_mapping_buffer,
    *,
    storage_block_size: int,
    compress_ratio: int,
    circular_buffer_size: int = 0,
    k_work_metadata_buffer=None,
    request_capacity: Optional[int] = None,
):
    """The installed global: fused Triton path with a per-call gate and a vendor fallback."""
    _COUNTERS["metadata_calls"] += 1
    _maybe_periodic_manifest()
    # Runtime toggle: the compare against ``None`` is the whole cost of the default path (no
    # ``open``/``stat``), and only an armed toggle can ever take the branch.
    if _TOGGLE_PATH is not None and not _poll_toggle():
        return _vendor_arm(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    reason = _gate_metadata(common_attn_metadata, storage_block_size, compress_ratio,
                            circular_buffer_size, k_work_metadata_buffer)
    _note_gate(reason, common_attn_metadata, storage_block_size, compress_ratio,
               circular_buffer_size)
    if reason is not None:
        _COUNTERS["metadata_fallback_gate"] += 1
        return _vendor_arm(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    try:
        _COUNTERS["metadata_ours"] += 1
        _COUNTERS["path_fused_calls"] += 1
        # With `circ == 0 and cr == 1` the metadata is the caller's own slot_mapping view and the
        # resident buffer is never written by either arm; priming it would be a difference we
        # created, not one we removed.
        writes_buffer = (int(circular_buffer_size) > 0) or (int(compress_ratio) != 1)
        if writes_buffer:
            _keep_slot_tail_padded(
                slot_mapping_buffer, int(common_attn_metadata.num_actual_tokens)
            )
        return _OURS(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )
    except Exception as exc:  # noqa: BLE001 - a kernel failure must not kill the step
        _COUNTERS["metadata_fallback_error"] += 1
        _FALLBACK_SHAPES.add((
            int(common_attn_metadata.num_actual_tokens),
            int(common_attn_metadata.query_start_loc.shape[0]) - 1,
            int(compress_ratio), int(circular_buffer_size),
        ))
        logger.warning("TileInfer step-prep: fused metadata launch failed, vendor path: %s", exc)
        return _vendor_arm(
            common_attn_metadata, token_to_req_buffer, logical_positions_buffer,
            visible_blocks_buffer, slot_mapping_buffer,
            storage_block_size=storage_block_size, compress_ratio=compress_ratio,
            circular_buffer_size=circular_buffer_size,
            k_work_metadata_buffer=k_work_metadata_buffer,
            request_capacity=request_capacity,
        )


# --------------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------------

def _write_manifest(kind: str = "exit") -> None:
    """Emit one manifest line.  ``kind`` says why it fired (``exit`` / ``periodic``)."""
    gate = _gate_report()
    payload = {
        "seam": "step.prep.qsa",
        "kind": kind,
        "counters": dict(_COUNTERS),
        "state": dict(_STATE),
        # The identity probe the verifier asks for (§3.1): proves the *bound* objects, not just
        # that a switch was set.  Replaces the old ``metadata_rebinds`` counter, which no code
        # path could ever increment (a rebind means we are not called any more).
        "seams": _seam_identity(),
        # Install liveness (R103): bound vs *entered*.  ``installed-without-calls`` is the one
        # verdict a reader must not have to derive from three other counters.
        "health": health(),
        "toggle": toggle_state(),
        "gate_reasons": gate["gate_reasons"],
        "gate_rejections": gate["gate_rejections"],
        "gate_inputs": gate["gate_inputs"],
        "primed_buffers": len(_PRIMED_BUFFERS),
        "primed_buffer_limit": MAX_PRIMED_BUFFERS,
    }
    try:
        sys.stderr.write("TILEINFER_STEP_PREP_MANIFEST " + json.dumps(payload, sort_keys=True) + "\n")
        sys.stderr.flush()
    except Exception:  # noqa: BLE001
        pass


def _dump_manifest() -> None:
    """Write the manifest line exactly once per process (``SIGTERM`` *and* ``atexit``).

    Idempotent on purpose: the B2 teardown is ``kill -TERM`` (which does **not** run ``atexit``),
    so a dump reachable only from ``atexit`` is invisible exactly when the counters are
    interesting (R71 §1.7).  Both paths call this; the second one is a no-op, so a reader can
    count occurrences instead of guessing which exit path fired.
    """
    global _MANIFEST_DUMPED
    if _MANIFEST_DUMPED:
        return
    _MANIFEST_DUMPED = True
    _write_manifest("exit")


def _maybe_periodic_manifest() -> None:
    """Belt for the SIGTERM-suspenders: one line every ``MANIFEST_EVERY`` metadata calls.

    Why it exists: vLLM's engine core installs its own ``SIGTERM`` handler
    (``vllm/v1/engine/core.py:1715``).  If that happens after ours, our handler is replaced and
    ``kill -TERM`` produces no dump at all (``atexit`` is not run either).  The periodic line is
    emitted from the hot path itself, so it cannot be intercepted -- at two metadata calls per
    step the check is a compare and a modulo, i.e. noise next to the launch it annotates.
    """
    every = _MANIFEST_EVERY
    if every > 0 and _COUNTERS["metadata_calls"] % every == 0:
        _write_manifest("periodic")


def _on_sigterm(signum, frame):  # noqa: ANN001 - signal handler signature
    """Dump once, then hand the signal back to whoever owned it before us.

    Chaining instead of swallowing keeps the engine's own shutdown path (and the exit status,
    when the previous disposition was the default) exactly as it was; only an extra stderr line
    is added.  ``SIG_IGN`` stays ignored.
    """
    _dump_manifest()
    previous = _SIGTERM_PREV
    if previous is signal.SIG_IGN:
        return
    if callable(previous):
        return previous(signum, frame)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGTERM)
    except Exception:  # noqa: BLE001 - a failed re-raise must not mask the shutdown
        pass


def _install_manifest_dump() -> None:
    """Arm the manifest dump for both exit paths.  Idempotent; never raises.

    ``atexit`` alone is not enough: ``kill -TERM`` skips it.  ``SIGTERM`` alone is not enough
    either: a handler installed later by the engine (or a non-main-thread install, which
    ``signal`` forbids) can replace or prevent ours.  Arming both is the only version that has
    evidence in every teardown the harness actually uses.
    """
    global _SIGTERM_PREV
    try:
        on_main_thread = threading.current_thread() is threading.main_thread()
        if on_main_thread and signal.getsignal(signal.SIGTERM) is _on_sigterm:
            return  # already armed by us: no second atexit entry, no handler wrapping itself
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        on_main_thread = False
    try:
        atexit.register(_dump_manifest)
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        pass
    if not on_main_thread:
        # ``signal.signal`` raises outside the main thread; ``atexit`` above still applies.
        return
    try:
        previous = signal.getsignal(signal.SIGTERM)
        if previous is _on_sigterm:
            return
        _SIGTERM_PREV = previous
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        pass


def _install_metadata_seam(report: Optional[Any]) -> bool:
    global _ORIG_METADATA_TORCH, _ORIG_METADATA_CURRENT, _OURS
    from ..providers.capability import qwen4_step_prep as Q4

    Q = sys.modules.get(_VENDOR_QSA_INDEXER)
    if Q is None:
        try:
            import vllm.models.qwen4_exp.common.qsa_indexer as Q  # noqa: F811
        except Exception as exc:  # noqa: BLE001
            _STATE["reason"] = f"cannot import {_VENDOR_QSA_INDEXER}: {type(exc).__name__}: {exc}"
            return False

    current = getattr(Q, "build_qsa_metadata", None)
    if getattr(current, "__name__", "") not in _KNOWN_METADATA_FNS:
        _STATE["reason"] = (
            "fail-closed: qsa_indexer.build_qsa_metadata is "
            f"{getattr(current, '__name__', current)!r}, expected one of {_KNOWN_METADATA_FNS}"
        )
        return False

    torque = getattr(Q, "_build_qsa_metadata_torch", None)
    if not callable(torque) or _ORIG_METADATA_TORCH is not None:
        # Either version drift or a second install: both take the idempotent exit.
        if _STATE.get("metadata_seam"):
            return True
        _STATE["reason"] = "fail-closed: qsa_indexer._build_qsa_metadata_torch is not callable"
        return False

    try:
        kernel_obj = Q._build_qsa_metadata_kernel
        vendor_source = textwrap.dedent(
            __import__("inspect").getsource(getattr(kernel_obj, "fn", kernel_obj))
        )
    except Exception as exc:  # noqa: BLE001
        _STATE["reason"] = f"fail-closed: cannot read the vendor kernel source: {exc}"
        return False

    ok, why = Q4.available(vendor_source)
    if not ok:
        _STATE["reason"] = why
        return False
    kernel = Q4.metadata_kernel(vendor_source)

    # Capture the **Torch** function, not the global: at plugin install time the global is still
    # ``build_qsa_metadata_triton`` (``qsa_indexer.py:570-572``) because ``qsa.py:823`` -- the
    # swap to the Torch path -- happens at *its* import, which is later than this install.  Both
    # fallback arms must reproduce the arm production runs, and that is the Torch path; capturing
    # ``current`` would send every rejected shape to the PDL kernel vllm-ascend itself replaced
    # (R71 §1.6).  ``torque`` was read and validated above, and it is the object ``qsa.py`` would
    # have assigned, so the two orderings (qsa first / plugin first) capture the same function.
    _ORIG_METADATA_TORCH = torque
    _ORIG_METADATA_CURRENT = current
    _OURS = Q4.make_build_qsa_metadata(kernel)

    # Both names, on purpose: ``qsa.py:823`` assigns ``_build_qsa_metadata_torch`` to the global
    # at *its* import time, which is after this install.  Patching the source object too means
    # that late assignment installs TileInfer instead of undoing it.
    Q.build_qsa_metadata = _build_qsa_metadata_ours
    Q._build_qsa_metadata_torch = _build_qsa_metadata_ours
    _STATE["vendor_source_len"] = len(vendor_source)
    _STATE["fallback_target"] = getattr(torque, "__name__", repr(torque))
    _STATE["metadata_seam"] = True
    logger.info(
        "TileInfer step.prep.qsa: metadata seam bound (fallback=%s)", _STATE["fallback_target"]
    )
    return True


def _meta_fuse_conflict_reason() -> Optional[str]:
    """Why seam 2 must not bind because ``qwen4_meta_fuse`` owns the same ``_prepare_gbsa``.

    Design §7.4: the two implementations rewrite the same ``visible``/``counts`` block, so the
    later binder would silently replace the earlier one and the counters would belong to a seam
    that is no longer running.  Checked in **both** directions, and the check treats an *armed*
    switch as a conflict even before that install runs, so "both switches on" fails closed
    regardless of import order.  Never raises and never imports the vendor module.
    """
    try:
        from . import qwen4_meta_fuse as MF

        mf = MF.state()
    except Exception:  # noqa: BLE001 - an unavailable neighbour is not a conflict
        mf = {}
    if mf.get("installed"):
        return "skipped: meta_fuse owns _prepare_gbsa"
    enabled = os.environ.get("TILEINFER_QWEN4_META_FUSE", "").strip().lower() in (
        "1", "true", "yes", "on")
    disabled = os.environ.get("TILEINFER_DISABLE_QWEN4_META_FUSE", "").strip().lower() in (
        "1", "true", "yes", "on")
    if enabled and not disabled:
        return (
            "skipped: meta_fuse owns _prepare_gbsa (TILEINFER_QWEN4_META_FUSE=1; design §7.4)"
        )
    return None


def _install_gbsa_seam(report: Optional[Any]) -> bool:
    global _ORIG_PREPARE_GBSA
    if _ORIG_PREPARE_GBSA is not None:
        return bool(_STATE.get("gbsa_seam"))
    # Mutual exclusion, before any vendor import: with both switches on, neither seam 2 nor
    # meta_fuse may bind (design §7.4).  The reason is recorded so the manifest shows *why* the
    # second target of this provider did nothing, instead of a bare ``False``.
    conflict = _meta_fuse_conflict_reason()
    if conflict is not None:
        _STATE["gbsa_transform"] = conflict
        return False
    try:
        import vllm_ascend.models.qwen4_exp.input_adapter as IA
    except Exception as exc:  # noqa: BLE001 - vllm-ascend absent: the metadata seam still works
        _STATE["gbsa_transform"] = f"skipped: {type(exc).__name__}: {exc}"
        return False

    cls = getattr(IA, "Qwen4ExpPreparedInputAdapter", None)
    original = getattr(cls, "_prepare_gbsa", None) if cls is not None else None
    if not callable(original):
        _STATE["gbsa_transform"] = "fail-closed: Qwen4ExpPreparedInputAdapter._prepare_gbsa missing"
        return False

    try:
        src = transform_gbsa_source(__import__("inspect").getsource(original))
        # The live module namespace, **not** a copy: the generated method must resolve the same
        # globals the vendor method does, so that a later patch of the vendor module (or a
        # per-test stub) reaches both arms identically.  A snapshot silently pinned the
        # install-time objects and made the two arms disagree for a reason that had nothing to
        # do with this provider.
        ns = vars(IA)
        ns["_tileinfer_visible_counts"] = _make_visible_counts(ns)
        exec(compile(src, "<tileinfer step_prep _prepare_gbsa>", "exec"), ns)  # noqa: S102
        patched = ns["_prepare_gbsa"]
    except Exception as exc:  # noqa: BLE001
        _STATE["gbsa_transform"] = f"failed: {type(exc).__name__}: {exc}"
        return False

    _ORIG_PREPARE_GBSA = original
    cls._prepare_gbsa = patched
    _STATE["gbsa_transform"] = "transformed"
    _STATE["gbsa_seam"] = True
    return True


def _capability_in_plan() -> Optional[bool]:
    """Whether this start's plan asks for ``step.prep.qsa``; ``None`` when there is no plan.

    The plan is the authority on *which model* this process is serving (``install.py`` reads the
    same path), and it is the only authority available this early: the plugin entry point runs
    before ``ModelConfig`` exists.  Used only on the "nothing bound" path, to decide between
    "this model does not have the capability" (quiet) and "the plan promised it and it failed"
    (a warning).
    """
    raw = os.environ.get("TILEINFER_PLAN", "").strip()
    if not raw:
        return None
    try:
        with open(raw, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return any(
            str(row.get("capability")) == "step.prep.qsa"
            for row in (data.get("selections") or ())
        )
    except Exception:  # noqa: BLE001 - an unreadable plan is "unknown", not "absent"
        return None


def _vendor_qwen4_absent() -> bool:
    """Whether *this model is not Qwen4* -- i.e. neither vendor qwen4 module exists here.

    Only called on the "no seam bound" path of ``install()``, once per process, so the import
    machinery is not on any hot path.  It answers a different question from "why did the bind
    fail": a missing ``vllm.models.qwen4_exp`` package means the capability does not apply to
    this checkpoint (LFM3, Nemotron, Qwen3.6), while an importable module with a drifted anchor
    means the capability applies and is broken.  The first is quiet, the second is a warning.
    """
    if any(path in sys.modules for path in (_VENDOR_QSA_INDEXER, _VENDOR_INPUT_ADAPTER)):
        return False
    import importlib.util as ilu

    def _absent(path: str) -> bool:
        try:
            return ilu.find_spec(path) is None
        except (ImportError, AttributeError, ValueError):
            # ``find_spec`` imports the parent packages, so a *missing* ``vllm.models.qwen4_exp``
            # arrives here as ``ModuleNotFoundError``: that is the normal "absent" answer, not a
            # broken environment (this is the branch that keeps LFM3/Nemotron quiet).
            return True
        except Exception:  # noqa: BLE001 - anything else is "unknown", which must stay loud
            return False

    return all(_absent(path) for path in (_VENDOR_QSA_INDEXER, _VENDOR_INPUT_ADAPTER))


def install(report: Optional[Any] = None) -> Dict[str, Any]:
    """Bind both seams.  Idempotent; never raises; returns a mapping for the self-report.

    ``report`` is only passed on the ``impl_bind`` path (``impl_table``); the bring-up hook
    calls it with no arguments, which is why it is optional here.
    """
    env = configure_from_env()

    if _STATE["installed"]:
        result = dict(_STATE)
        _publish_metrics()
        if report is not None:
            report.installed.append("step.prep.qsa")
        return result

    if env["disabled"]:
        _STATE.update(installed=False, disabled=True,
                      reason=f"disabled by {_DISABLE_ENV}")
        logger.info("TileInfer step.prep.qsa: %s", _STATE["reason"])
        if report is not None:
            report.disabled.append("step.prep.qsa")
        return dict(_STATE)

    if not env["enabled"]:
        # Only an explicit ``TILEINFER_STEP_PREP_QSA=0|false|no|off`` (or an unparseable value,
        # which fails closed) reaches this branch: the default is *on* since R103's B2 PASS.
        _STATE.update(installed=False,
                      reason=(f"disabled by {_ENABLE_ENV}=0 "
                              f"(default is on: unset or =1 enables)"))
        logger.info("TileInfer step.prep.qsa: %s", _STATE["reason"])
        if report is not None:
            report.disabled.append("step.prep.qsa")
        return dict(_STATE)

    # Armed only when the capability is actually enabled: a manifest line for a run that never
    # installed anything is an all-zero line that a reader mistakes for evidence (R71 §1.7).
    # Since R103 "enabled" includes the default, so a normal Qwen4 service start carries the line
    # without any environment variable -- that line is the per-seam call distribution the
    # default-on claim rests on.
    global _MANIFEST_EVERY, _MANIFEST_ARMED
    if env["manifest"]:
        _install_manifest_dump()
        _MANIFEST_EVERY = int(env.get("manifest_every") or 0)
        # ``MANIFEST_EVERY`` may stay 0 (exit/SIGTERM dump only); the probe flag must still arm,
        # or a manifest run without a periodic line would never carry the gate inputs.
        _MANIFEST_ARMED = True

    # The runtime toggle is an instrument on top of a bound seam, so it is armed at the same
    # point: with ``TILEINFER_STEP_PREP_QSA_CONTROL`` unset this is a no-op that leaves
    # ``_TOGGLE_PATH`` at ``None`` (the hot path's zero-syscall branch).
    _arm_toggle_from_env()

    metadata_ok = _install_metadata_seam(report)
    gbsa_ok = _install_gbsa_seam(report)

    _STATE["installed"] = bool(metadata_ok or gbsa_ok)
    if not _STATE["installed"]:
        _STATE["reason"] = _STATE["reason"] if _STATE["reason"] != "not attempted" else (
            _STATE.get("gbsa_transform") or "no seam could be bound"
        )
        # "Not applicable" needs a reason, not a shrug: the plan says which model this is, and
        # on a plan without the capability (LFM3 / Nemotron / Qwen3.6) the default-on switch is
        # a no-op -- a WARNING per start there is how the one warning that matters gets filtered
        # out (same rule as the hc_mix self-report row).  With no plan to ask, the vendor module
        # probe answers the same question conservatively.
        in_plan = _capability_in_plan()
        if not env["explicit"] and (in_plan is False or (in_plan is None
                                                        and _vendor_qwen4_absent())):
            _STATE.update(applicable=False,
                          reason=(f"not applicable: {_VENDOR_QSA_INDEXER} and "
                                  f"{_VENDOR_INPUT_ADAPTER} are not importable "
                                  "(model_type != qwen4_moe)"))
            logger.info("TileInfer step.prep.qsa: %s", _STATE["reason"])
            if report is not None:
                report.skipped.append("step.prep.qsa (not applicable to this model)")
            return dict(_STATE)
        logger.warning("TileInfer step.prep.qsa: not installed (%s)", _STATE["reason"])
        if report is not None:
            report.failed["step.prep.qsa"] = _STATE["reason"]
        return dict(_STATE)

    _STATE["reason"] = (
        f"metadata seam {'bound' if metadata_ok else 'skipped'}, "
        f"gbsa seam {'bound' if gbsa_ok else _STATE['gbsa_transform']}"
    )
    _STATE["applicable"] = True
    _publish_metrics()
    logger.info("TileInfer step.prep.qsa: %s", _STATE["reason"])
    if report is not None:
        report.installed.append("step.prep.qsa:metadata" if metadata_ok else "step.prep.qsa:gbsa")
        if gbsa_ok:
            report.installed.append("step.prep.qsa:gbsa")
        elif metadata_ok:
            report.skipped.append(f"step.prep.qsa:gbsa {_STATE['gbsa_transform']}")
    return dict(_STATE)


def reset_state() -> None:
    """Test/lifecycle helper: unbind both seams, forget the state, zero the counters.

    The gbsa seam is a plain ``setattr`` on the vendor adapter class, so "installed" outlives any
    env change and any later test in the same process.  That is what made ``qwen4.meta_fuse``
    report ``conflict: step_prep gbsa seam already owns _prepare_gbsa`` once step-prep became
    default-on (R103): the seam was bound by an earlier test and never put back.  Restoring the
    captured originals is the exact inverse of the two binds below.
    """
    global _ORIG_PREPARE_GBSA, _ORIG_METADATA_TORCH, _ORIG_METADATA_CURRENT, _OURS
    global _TOGGLE_PATH, _TOGGLE_SEEN, _TOGGLE_LAST
    original = _ORIG_PREPARE_GBSA
    if original is not None:
        try:
            from vllm_ascend.models.qwen4_exp.input_adapter import (
                Qwen4ExpPreparedInputAdapter as _Adapter,
            )

            _Adapter._prepare_gbsa = original  # noqa: SLF001 - undo our own setattr
        except Exception:  # noqa: BLE001 - a helper must not raise
            pass
    _ORIG_PREPARE_GBSA = None
    if _ORIG_METADATA_CURRENT is not None:
        try:
            module = sys.modules.get(_VENDOR_QSA_INDEXER)
            target = getattr(module, "build_qsa_metadata", None)
            if getattr(target, "__name__", "") == getattr(_OURS, "__name__", "<ours>"):
                module.build_qsa_metadata = _ORIG_METADATA_CURRENT
        except Exception:  # noqa: BLE001
            pass
    _ORIG_METADATA_TORCH = None
    _ORIG_METADATA_CURRENT = None
    _OURS = None
    _TOGGLE_PATH = None
    _TOGGLE_SEEN = False
    _TOGGLE_LAST = ""
    _STATE.update(installed=False, disabled=False, reason="not attempted",
                  metadata_seam=False, gbsa_seam=False, toggle="not attempted")
    for key in _COUNTERS:
        _COUNTERS[key] = 0


__all__ = [
    "NO_CALL_STEPS_MIN",
    "configure_from_env",
    "health",
    "install",
    "metrics",
    "reset_state",
    "state",
    "transform_gbsa_source",
]
