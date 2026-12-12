"""Guarded, **per-call** overrides for A/B arms that are otherwise resolved once per process.

Why this module exists
----------------------
Every pre-registered experiment in ``docs/topics/open_experiments.md`` asks for the
same thing: the arms of an A/B alternate **inside one process**, because drift between sessions
is larger than the effect being measured (this repo already recorded an interleaved replication
that failed its pre-registered A/A gate while each arm was self-consistent).  But the switches
that select those arms are, by design, read once: ``hc_combine.fold_mode`` freezes
``TILEINFER_QWEN4_HC_COMBINE_FOLD`` at first use and ``hc_mix`` freezes ``TILEINFER_HC_PROGRAMS``
at import, because a value that changed under a recorded ``NPUGraph`` would put two kernels
behind one graph.  So "same process, four arms alternating" was **not executable as written**:
``C0``'s 11 rounds x 2 arms = 44 process starts x ~3.5 min = ~154 min, which alone is the whole
device window (runbook §9 item 5).

This module is the missing control channel: a switch can keep its frozen, env-derived default
*and* still be re-read once per call, preferring an arm that a measurement harness sets between
rounds.  There is exactly one rule the switch owners must follow::

    resolve once from the env at import  ->  module-level default, unchanged
    per-call lookup that prefers the override  ->  `arm(NAME) or default`

Default behaviour (no arm set) is byte-identical to before: :func:`arm` takes one global ``bool``
read and returns ``None``, so the switch sees the value it has always seen.
``tests/test_ab_override.py`` pins that by resolving every wired switch in two subprocesses --
one with this module imported, one without -- and comparing the values byte for byte.

The hard guard
--------------
Mutation is permitted **only** when ``TILEINFER_AB_OVERRIDE=1`` (also ``true``/``yes``/``on``).
Without it :func:`set_arm` raises ``RuntimeError`` and :func:`arm` returns ``None``, so a
production process has no way to acquire an arm even if it imports this module.  The guard is
read by the *mutators* and, while at least one arm is live, by :func:`arm` itself -- never on the
served hot path of an unarmed process (that is the ``N3`` rule the switch owners document: no
``os.environ`` on a 81-calls-per-step surface).

The audit tag
-------------
While an arm is live, the first time a switch **consumes** it in a round, this module logs one
INFO line::

    [ab] TILEINFER_QWEN4_HC_COMBINE_FOLD=on

A round is the interval between two mutations, so a protocol that alternates 11 rounds yields
~11 lines per wired switch and no more.  The tag is emitted from the *consumption* side, not
from :func:`set_arm`: a dump that contains ``set_arm`` calls but no ``[ab]`` line proves that no
switch ever consulted the override, i.e. the arm was ignored and the run is invalid (runbook §7
exists for exactly this class of silent no-op).  :func:`set_arm` logs only at DEBUG, with a
different prefix (``[ab:set]``), so it cannot be mistaken for the consumption tag.

Per-call vs capture-time only
-----------------------------
``varies_per_call = True`` (wired here, ``PER_CALL``) -- safe to flip between rounds **as long as
the arm is set before the graph for that arm is captured**; an already-recorded ``NPUGraph``
replays the arm it was captured with.  The four-arm protocol in ``hc_chain_round2`` §5 captures
one graph per arm per round, which is what makes this sound.

``varies_per_call = False`` (``CAPTURE_TIME_ONLY``) -- must never change mid-process.  These
decide *which kernel exists*, *what the graph contains* or *where memory lives*, so a flip would
be a graph break / a recompile / a plan mismatch rather than a new arm.  :func:`set_arm` raises
for them; :func:`arm` returns ``None`` if anything still asks:

* ``TILEINFER_QWEN4_HC_COMBINE`` / ``TILEINFER_DISABLE_QWEN4_HC_COMBINE`` -- installs (or does
  not install) the bridge's monkeypatch of the vendor method.  Wiring is a process fact.
* ``TILEINFER_QWEN4_HC_COMBINE_MIN_T`` -- the band edge is baked into the plan and the guard.
* ``TILEINFER_QWEN4_HC_COMBINE_FUSE`` / ``..._FUSE_STRICT`` / ``..._FUSE_T_MAX`` /
  ``TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE`` -- arms/unwires the ``rstd`` channel and sizes its
  static buffer: allocation + identity, not a per-call choice.
* ``TILEINFER_QWEN4_HC_COMBINE_TL`` / ``TILEINFER_QWEN4_HC_COMBINE_TL_CARRIER`` -- a different
  kernel carrier (different compiled kernel) and the fold's mutual-exclusion partner.
* ``TILEINFER_QWEN4_HC_TL`` -- ``hc_mix``'s carrier: same reason.
* ``TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING`` / ``TILEINFER_QWEN4_DOWN_TIERED`` -- block shape and
  launch count per call (a tiered call fires two kernels; a captured graph has one node).
* ``TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT`` -- selects a different up kernel **with a different
  signature**, so a flip is two kernel variants behind one dynamo-guarded call.

Note what is *not* on that list: ``TILEINFER_QWEN4_HC_T1_SPLITK`` and ``TILEINFER_HC_PROGRAMS``
change geometry inside one call (grid, split-K) but not the allocated layout or the plan
identity, and the fold changes which kernel owns one row's write, all decided per call inside an
opaque custom-op body -- so all three are measured per call, and only *capture* freezes them.

Usage, from a measurement harness::

    import os
    os.environ["TILEINFER_AB_OVERRIDE"] = "1"        # once, in the runner
    from tileinfer.providers import ab_override as ab
    for round in range(11):
        for name, value in (("A0", None), ("A2", ("TILEINFER_QWEN4_HC_COMBINE_FOLD", "1"))):
            ab.clear_arms()
            if value:
                ab.set_arm(*value)
            ...  # capture this arm's graph, replay --rep times, record
    ab.clear_arms()                                   # restore env behaviour exactly

Thread-safety: one :class:`threading.RLock` guards the table, the generation counter and the
log-once bookkeeping.  Two threads may flip different arms concurrently; each sees a consistent
snapshot of its own name, and each round logs at most one tag per name.

Layering: L4 (``providers/``) -- stdlib only, no torch, no triton, no vLLM.  It is imported by
``providers/capability/hc_combine.py`` and ``providers/capability/hc_mix.py``; nothing above that
may depend on it (the harness is the only mutator).
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Dict, Optional

__all__ = [
    "CAPTURE_TIME_ONLY",
    "GUARD_ENV",
    "PER_CALL",
    "TAG",
    "arm",
    "clear_arms",
    "guard_enabled",
    "is_capture_time_only",
    "reset_for_tests",
    "rounds",
    "set_arm",
    "snapshot",
]

_LOG = logging.getLogger(__name__)

#: The mutation guard.  Absent/0/false means this module is **inert**: ``set_arm`` raises and
#: ``arm`` returns ``None``.  There is no default-on spelling and no other way in.
GUARD_ENV = "TILEINFER_AB_OVERRIDE"

#: The distinctive log tag.  A run whose log lacks ``[ab] <name>=<value>`` did not consume the
#: override and is invalid (see the module docstring).
TAG = "[ab]"

_GUARD_TRUE = frozenset({"1", "true", "yes", "on"})

#: Switches wired for per-call lookup, with the reason they are safe.  This is an allowlist: a
#: name that is neither here nor in :data:`CAPTURE_TIME_ONLY` is refused by :func:`set_arm`, so a
#: typo in an arm table cannot silently measure A against A.
PER_CALL: Dict[str, str] = {
    "TILEINFER_QWEN4_HC_COMBINE_FOLD": (
        "hc_combine.serve decides 'defer or launch' inside the opaque custom-op body, per call; "
        "flipping it changes which kernel owns one row's write, not the graph's shape"
    ),
    "TILEINFER_HC_PROGRAMS": (
        "hc_mix pick_blocks() grid hint at T == 1; geometry inside one call, no allocation and "
        "no kernel variant changes"
    ),
    "TILEINFER_QWEN4_HC_T1_SPLITK": (
        "the T=1 path selector: split-K down / 64-channel up inside one call, both kernels "
        "already exist in the same module"
    ),
}

#: Switches that must **not** change mid-process, with the reason.  See the module docstring for
#: the full argument; :func:`set_arm` raises on all of them.
CAPTURE_TIME_ONLY: Dict[str, str] = {
    "TILEINFER_QWEN4_HC_COMBINE": "installs the vendor monkeypatch: a process fact, not an arm",
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE": "same patch point, hard disable",
    "TILEINFER_QWEN4_HC_COMBINE_MIN_T": "band edge baked into the plan and the guard",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE": "arms the rstd channel and sizes its static buffer",
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE": "same channel, hard disable",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT": "channel buffer stamp mode, fixed at arming",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE_T_MAX": "channel buffer capacity: an allocation",
    "TILEINFER_QWEN4_HC_COMBINE_TL": "a different compiled kernel carrier (and the fold's rival)",
    "TILEINFER_QWEN4_HC_COMBINE_TL_CARRIER": "carrier identity: which kernel object runs",
    "TILEINFER_QWEN4_HC_TL": "hc_mix's kernel carrier: which fused kernel runs",
    "TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING": "BM/tiling: kernel constexpr and grid",
    "TILEINFER_QWEN4_DOWN_TIERED": "launch schedule: a tiered call fires two kernels per call",
    "TILEINFER_DISABLE_QWEN4_HC_UP_RESIDENT": "selects an up kernel with a different signature",
}

_lock = threading.RLock()

#: ``name -> value`` for the live round.  Empty in production, always.
_ARMS: Dict[str, str] = {}

#: Plain ``bool`` **global**: the one read that :func:`arm` does on the production fast path.
#: ``torch.compile`` guards on it as a constant (``False``) and folds the whole lookup away, so
#: importing this module costs an unarmed process nothing on a served surface.
_ACTIVE = False

#: Bumped by every mutation.  A name whose last logged generation is older logs again, which is
#: what "once per round" means when several arms share a round.
_GEN = 0

#: ``name -> generation`` of the last INFO tag emitted for it.
_LOGGED: Dict[str, int] = {}

#: Number of mutations so far (diagnostics / test assertions).
_ROUNDS = 0


# --------------------------------------------------------------------------- #
# the guard and the allowlists
# --------------------------------------------------------------------------- #
def guard_enabled() -> bool:
    """Whether ``TILEINFER_AB_OVERRIDE`` permits mutation **right now**.

    Read per call (this is only ever called from a mutator, or from :func:`arm` while an arm is
    already live -- i.e. inside a measurement harness, never on an unarmed served path).
    """
    raw = os.environ.get(GUARD_ENV, "")
    return raw.strip().lower() in _GUARD_TRUE


def is_capture_time_only(name: str) -> bool:
    """Whether ``name`` is on the "must not change mid-process" list."""
    return name in CAPTURE_TIME_ONLY


def _check_name(name: str) -> None:
    """Refuse anything that is not an explicitly wired per-call switch."""
    reason = CAPTURE_TIME_ONLY.get(name)
    if reason is not None:
        raise ValueError(
            f"{name} is capture-time only ({reason}); it cannot be flipped mid-process -- "
            "give the A/B two processes or re-capture per arm"
        )
    if name not in PER_CALL:
        raise ValueError(
            f"{name} is not a wired per-call switch; wire it (resolve once from the env, then "
            f"prefer arm() per call) and add it to ab_override.PER_CALL. Wired: "
            f"{sorted(PER_CALL)}"
        )


# --------------------------------------------------------------------------- #
# the channel
# --------------------------------------------------------------------------- #
def arm(name: str) -> Optional[str]:
    """The override for ``name``, or ``None``.

    ``None`` means "no arm is active, use the module's own default" -- it is the answer in
    production, the answer when the guard is off, and the answer for a capture-time-only switch.
    A returned value is a **string** exactly as the harness set it; parsing (and failing closed
    on a bad value) stays the switch owner's job.
    """
    if not _ACTIVE:                 # production fast path: one global bool, no lock, no env
        return None
    if not guard_enabled():         # the guard was removed after the arm was set: inert again
        return None
    with _lock:
        value = _ARMS.get(name)
        if value is None:
            return None
        if _LOGGED.get(name) != _GEN:
            _LOGGED[name] = _GEN
            _LOG.info("%s %s=%s", TAG, name, value)
        return value


def set_arm(name: str, value: str) -> None:
    """Arm ``name`` for the current round.  Requires ``TILEINFER_AB_OVERRIDE=1``.

    Raises ``RuntimeError`` without the guard, ``ValueError`` for a capture-time-only or
    unwired name, and ``TypeError``/``ValueError`` for a non-string or empty value.  Setting the
    same name twice simply replaces the value and starts a new round (the tag logs again).
    """
    global _ACTIVE, _GEN, _ROUNDS
    if not guard_enabled():
        raise RuntimeError(
            f"refusing to set an A/B arm ({name}={value!r}) without {GUARD_ENV}=1: mutation is "
            "a measurement-only capability and must never be reachable from a served process"
        )
    _check_name(name)
    if not isinstance(value, str):
        raise TypeError(f"{name} must be set to a string, got {type(value).__name__}")
    text = value.strip()
    if not text:
        raise ValueError(f"{name} must be set to a non-empty value")
    with _lock:
        _ARMS[name] = text
        _GEN += 1
        _ROUNDS += 1
        _ACTIVE = True
    _LOG.debug("[ab:set] requested %s=%s", name, text)


def clear_arms() -> None:
    """Drop every arm and restore the env-derived behaviour **exactly**.

    Always allowed, guard or not: this is the safe direction, and it is what a harness calls
    between rounds and in its ``finally``.  ``arm()`` returns ``None`` for every name afterwards,
    so each wired switch falls back to the value it resolved from the environment.
    """
    global _ACTIVE, _GEN
    with _lock:
        _ARMS.clear()
        _LOGGED.clear()
        _GEN += 1
        _ACTIVE = False


def snapshot() -> Dict[str, str]:
    """A copy of the live arms (for a run's JSON dump / a ``finally`` assertion)."""
    with _lock:
        return dict(_ARMS)


def rounds() -> int:
    """How many mutations this process has seen (one per arm change)."""
    return _ROUNDS


def reset_for_tests() -> None:
    """``clear_arms`` plus the diagnostics bookkeeping (tests/teardown only)."""
    global _ROUNDS
    clear_arms()
    with _lock:
        _ROUNDS = 0
