"""Call-site tags for the Qwen4 HC operators: *which* layer called ``mix``/``combine``.

Why this exists
---------------
The HC operators run in **all 40 layers** (30 GDN + 10 GBSA), twice per layer plus the final
mixer - 81 calls per forward.  A profiler aggregates by kernel name only, so ``hc_mix`` at
10.11% cannot be split into "how much is GDN, how much is GBSA, how much is the MoE boundary".
This module records that split as **counters**, next to the existing ``hc_mix``/``hc_combine``
blocks in the metrics dump.

Design rules (they are the whole contract)
------------------------------------------
* **No stack walk per call.**  The first call of a module pays one ``inspect.stack(0)``; every
  later call is a ``dict.get`` plus a few integer increments.  ``tag_stack_captures`` in the
  dump is the proof: it never exceeds the number of HC modules (81 in a 40-layer model).
* **No kernel argument, no tensor, no device sync.**  The tag never reaches the operator: it is
  read *after* the module object is already known to the Python wrapper, and written into plain
  process-local integers.  Numerics are bitwise unchanged.
* **Nothing the graph can see.**  Arming happens in the patched method only when
  ``torch.compiler.is_compiling()`` is false (dynamo constant-folds the guard; verified 0 graph
  breaks).  The recording happens in the custom-op body, which runs on eager/capture only - the
  same place the existing counters live, and never during graph replay.  Under ``torch.compile``
  execution the wrapper's Python does not run at all, so the tag degrades to ``unknown``
  (measured: arming without the guard is replayed *after* the op body, i.e. one call late) -
  attribute with ``enforce_eager=True``, which is also the arm the 10.11% profile used.
* **Unknown is a first-class answer.**  A tag that cannot be resolved is counted as ``unknown``;
  it is never guessed.  A negative result is cached too, so "cannot resolve" cannot turn into a
  per-call stack walk either.

Where the three dimensions come from
------------------------------------
``layer_type``
    The enclosing decoder layer's own attribute (``Qwen4ExpDecoderLayer.layer_type``,
    ``vllm/models/qwen4_exp/amd/model.py:195``): ``linear_attention`` -> ``gdn``;
    ``qwen_sparse_attention`` / ``indexed_attention`` -> ``gbsa``.  A call made from
    ``mlp_hyper_connection`` (the mix immediately before the MoE) and the final mixer
    (``use_combine=False``) are ``moe_boundary`` by definition - the question this dimension
    answers is "GDN / GBSA / MoE boundary", a partition of all 81 calls.
``layer_idx``
    ``Qwen4ExpDecoderLayer.layer_idx`` (``model.py:199``, ``extract_layer_index(prefix)``), read
    from the same frame.  It is ``-1`` when the layer cannot be identified, when the index is
    outside ``[0, config.num_hidden_layers)`` (an MTP draft layer has index 40+), or when the
    call did not come from a decoder layer.
``phase``
    ``decode`` when ``T <= 16``, else ``prefill``; ``T`` is the op input's first dimension,
    already computed by the op body.

The wrapper sets a module-level "current module" immediately before the op call; the op body
consumes it.  It is a *last armed wins* protocol: all live call sites arm right before their op
call, and a kind mismatch (`arm(..., "mix")` then `record("combine", ...)`) falls back to
``unknown`` instead of attributing one operator's call to the other's module.
"""

from __future__ import annotations

import inspect
import logging
import os
import weakref
from typing import Any, Dict, Optional

logger = logging.getLogger("tileinfer.bridge.qwen4_hc_site")

__all__ = [
    "DECODE_T_MAX",
    "DEFAULT_ON",
    "ENV",
    "LAYER_GBSA",
    "LAYER_GDN",
    "LAYER_MOE",
    "LAYER_UNKNOWN",
    "SITE_ATTN",
    "SITE_FINAL",
    "SITE_MOE",
    "SITE_UNKNOWN",
    "TOP_N_LAYERS",
    "arm",
    "clear_arm",
    "configure_from_env",
    "enabled",
    "metrics",
    "record",
    "reset_for_tests",
]

#: Default **on**: it only writes process-local counters, changes no numeric path, and a
#: disabled observer means the next profiling question is unanswerable again.  A process that
#: finds the extra Python measurable can set this to ``0``; see ``R12_SITE_TAGS.md``.
ENV = "TILEINFER_QWEN4_HC_SITE_TAGS"
DEFAULT_ON = True

#: Same edge the dispatch band uses for the decode side: ``T <= 16`` is a decode step.
DECODE_T_MAX = 16
#: ``calls_by_layer`` is top-N + ``other``: a 40-key dict per block is noise in a metrics file.
TOP_N_LAYERS = 8

SITE_ATTN = "attn"
SITE_MOE = "moe"
SITE_FINAL = "final"
SITE_UNKNOWN = "unknown"

LAYER_GDN = "gdn"
LAYER_GBSA = "gbsa"
LAYER_MOE = "moe_boundary"
LAYER_UNKNOWN = "unknown"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_GDN_TYPES = frozenset({"linear_attention"})
_GBSA_TYPES = frozenset({"qwen_sparse_attention", "indexed_attention"})

KINDS = ("mix", "combine")

_ENABLED = DEFAULT_ON
_BAD_ENV_LOGGED = False
#: The module armed by the wrapper immediately before its op call (see module docstring).
_CURRENT_MODULE: Optional[Any] = None
_CURRENT_KIND: Optional[str] = None


class _Bucket:
    """Everything known about one module's calls.  One object per (kind, module)."""

    __slots__ = ("calls", "decode", "layer_idx", "layer_type", "prefill", "ref", "site")

    def __init__(self, layer_type: str, layer_idx: int, site: str, ref: Any) -> None:
        self.layer_type = layer_type
        self.layer_idx = layer_idx
        self.site = site
        self.ref = ref
        self.calls = 0
        self.decode = 0
        self.prefill = 0


_CACHE: Dict[str, Dict[int, _Bucket]] = {kind: {} for kind in KINDS}
#: Buckets whose module died and whose ``id`` was then reused by another module.  The calls they
#: recorded already happened and must stay in the dump; they are kept here instead of being
#: overwritten by the new module's bucket (R37 §2).  A dead module cannot call again, so a
#: retired bucket never grows; the list is bounded by the number of module teardowns.
_RETIRED: Dict[str, list] = {kind: [] for kind in KINDS}
_STACK_CAPTURES: Dict[str, int] = {kind: 0 for kind in KINDS}


def configure_from_env() -> Dict[str, Any]:
    """Read ``TILEINFER_QWEN4_HC_SITE_TAGS`` once (from ``install()``) and freeze it.

    Unset means the default (on).  An unrecognised value also keeps the default and warns:
    silently switching the observer off on a typo would produce an empty block that looks like
    "no HC calls" instead of "misconfigured".
    """
    global _ENABLED, _BAD_ENV_LOGGED
    raw = os.environ.get(ENV)
    value = "" if raw is None else str(raw).strip().lower()
    if not value:
        _ENABLED = DEFAULT_ON
    elif value in _TRUE:
        _ENABLED = True
    elif value in _FALSE:
        _ENABLED = False
    else:
        _ENABLED = DEFAULT_ON
        if not _BAD_ENV_LOGGED:
            _BAD_ENV_LOGGED = True
            logger.warning(
                "TileInfer HC call-site tags: ignoring %s=%r (known: 0/1); keeping default %s",
                ENV, raw, "on" if DEFAULT_ON else "off",
            )
    if not _ENABLED:
        # Standing down must also forget a pre-existing arm: otherwise the first call after a
        # switch back on could inherit a module that was armed while tagging was off.
        global _CURRENT_MODULE, _CURRENT_KIND
        _CURRENT_MODULE = None
        _CURRENT_KIND = None
    return {"site_tags": _ENABLED, "site_tags_default_on": DEFAULT_ON}


def enabled() -> bool:
    """Whether tagging is live (frozen switch; the wrapper is built from this)."""
    return _ENABLED


def arm(module: Any, kind: str) -> None:
    """Set the module the next op body belongs to.  Called from the patched method only."""
    global _CURRENT_MODULE, _CURRENT_KIND
    _CURRENT_MODULE = module
    _CURRENT_KIND = kind


def clear_arm(kind: str) -> None:
    """Forget the armed module for ``kind`` (an entry point that has no module)."""
    global _CURRENT_MODULE, _CURRENT_KIND
    if _CURRENT_KIND == kind:
        _CURRENT_MODULE = None
        _CURRENT_KIND = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _weakref(module: Any) -> Any:
    try:
        return weakref.ref(module)
    except TypeError:  # pragma: no cover - nn.Module always supports weakref
        return None


def _num_layers(layer: Any) -> Optional[int]:
    config = getattr(layer, "config", None)
    total = getattr(config, "num_hidden_layers", None)
    return int(total) if _is_int(total) and total > 0 else None


def _classify(site: str, layer_type: Optional[str]) -> str:
    """Map (where in the layer, the layer's own type) onto the four exported values."""
    if site in (SITE_MOE, SITE_FINAL):
        return LAYER_MOE
    if site == SITE_ATTN:
        if layer_type in _GDN_TYPES:
            return LAYER_GDN
        if layer_type in _GBSA_TYPES:
            return LAYER_GBSA
    return LAYER_UNKNOWN


def _resolve(kind: str, module: Any) -> _Bucket:
    """One ``inspect.stack(0)``: who is calling this module, and from which layer?

    Only ever called on the first call of a module (or after ``id`` reuse), never per call.
    The frame walk is deliberately shallow: ``decoder layer`` frames are recognised by their own
    ``layer_idx``/``layer_type`` attributes, and the module is classified by identity against
    that layer's ``attn_hyper_connection``/``mlp_hyper_connection`` attributes - the same objects
    the patched method was entered through, so no heuristic on method names is needed.
    """
    _STACK_CAPTURES[kind] += 1
    layer = None
    if module is not None:
        for frame_info in inspect.stack(0):
            candidate = frame_info.frame.f_locals.get("self")
            if candidate is None or candidate is module:
                continue
            if hasattr(candidate, "layer_idx") and hasattr(candidate, "layer_type"):
                layer = candidate
                break

    site = SITE_UNKNOWN
    layer_idx = -1
    layer_type = None
    if module is not None:
        if getattr(module, "use_combine", True) is False:
            # The one module built with use_combine=False is the final mixer (P1 docstring:
            # "there is exactly one such module, the final mixer").
            site = SITE_FINAL
        elif layer is not None:
            if getattr(layer, "attn_hyper_connection", None) is module:
                site = SITE_ATTN
            elif getattr(layer, "mlp_hyper_connection", None) is module:
                site = SITE_MOE
            elif getattr(layer, "hyper_connection_mixer", None) is module:
                site = SITE_FINAL
        if layer is not None:
            layer_type = getattr(layer, "layer_type", None)
            idx = getattr(layer, "layer_idx", None)
            total = _num_layers(layer)
            if _is_int(idx) and idx >= 0 and (total is None or idx < total):
                layer_idx = int(idx)

    return _Bucket(_classify(site, layer_type), layer_idx, site, _weakref(module))


def record(kind: str, t: int) -> None:
    """Count one call of ``kind`` at the currently armed site.  Allocation-free by design.

    ``arm``/``clear_arm`` bracket the op call in the Python wrapper; ``t`` is the token count
    the op body already computed.  The cache lookup is inlined (it is the only per-call work
    that can be removed): a hit is a ``dict.get`` + one weakref identity check + two integer
    increments.  There is no logging and no environment read here; a broken resolver is cached
    as ``unknown`` instead of retried, so observation can never fail or stall a call.  This runs
    once per eager/capture call, exactly where the bridge's existing counters run.
    """
    global _CURRENT_MODULE, _CURRENT_KIND
    if not _ENABLED:
        return
    module = _CURRENT_MODULE if _CURRENT_KIND == kind else None
    # Consume the arm: a path that never runs the wrapper (``torch.compile`` execution: dynamo
    # folds the arming branch out, see the module docstring) must count ``unknown``, never
    # inherit the module of an earlier eager call.
    _CURRENT_MODULE = None
    _CURRENT_KIND = None
    key = id(module) if module is not None else 0
    try:
        cache = _CACHE[kind]
        bucket = cache.get(key)
        if bucket is None or (bucket.ref is not None and bucket.ref() is not module):
            # First call of this module (or ``id`` reuse after a teardown): pay the one stack
            # walk.  A broken resolver is cached as ``unknown`` so a bad frame can never turn
            # into one stack walk per call (and metrics must never break the request).
            if bucket is not None:
                # ``id`` was reused by a new module because the old one died (the identity
                # check above only passes for a dead referent: a live one at the same key *is*
                # this module).  Retire its counters rather than dropping them - overwriting
                # ``cache[key]`` would silently under-count calls that already happened, and
                # that is invisible in the dump.  ``record`` is the only place this can happen,
                # so retired buckets never move again.
                _RETIRED[kind].append(bucket)
            try:
                bucket = _resolve(kind, module)
            except Exception:  # noqa: BLE001 - observation must not fail a call
                bucket = _Bucket(LAYER_UNKNOWN, -1, SITE_UNKNOWN, _weakref(module))
            cache[key] = bucket
    except Exception:  # noqa: BLE001 - a failed counter is not a failed request
        return
    bucket.calls += 1
    if t <= DECODE_T_MAX:
        bucket.decode += 1
    else:
        bucket.prefill += 1


def _top_layers(by_layer: Dict[int, int]) -> Dict[str, int]:
    items = sorted(by_layer.items(), key=lambda item: (-item[1], item[0]))
    out: Dict[str, int] = {f"L{idx}": int(count) for idx, count in items[:TOP_N_LAYERS]}
    other = sum(int(count) for _, count in items[TOP_N_LAYERS:])
    if other:
        out["other"] = other
    return out


def _zero_site() -> Dict[str, int]:
    return {LAYER_GDN: 0, LAYER_GBSA: 0, LAYER_MOE: 0, LAYER_UNKNOWN: 0}


def metrics(kind: str) -> Dict[str, Any]:
    """The ``calls_by_site`` view, merged into the ``hc_mix`` / ``hc_combine`` metrics blocks.

    Aggregation happens here, at dump time (every ``dump_every`` decode steps / SIGUSR1), not on
    the call path: per call only the owning bucket's integers move.
    """
    if kind not in _CACHE:
        raise ValueError(f"unknown HC op kind {kind!r}; expected one of {KINDS}")
    by_site = _zero_site()
    by_site_at = {SITE_ATTN: 0, SITE_MOE: 0, SITE_FINAL: 0, SITE_UNKNOWN: 0}
    by_phase = {"decode": 0, "prefill": 0}
    by_layer: Dict[int, int] = {}
    calls = 0
    unknown_layer = 0
    modules = 0
    for bucket in (*_CACHE[kind].values(), *_RETIRED[kind]):
        n = bucket.calls
        if not n:
            continue
        modules += 1
        calls += n
        by_site[bucket.layer_type] += n
        by_site_at[bucket.site] += n
        by_phase["decode"] += bucket.decode
        by_phase["prefill"] += bucket.prefill
        if bucket.layer_idx >= 0:
            by_layer[bucket.layer_idx] = by_layer.get(bucket.layer_idx, 0) + n
        else:
            unknown_layer += n
    return {
        "tags_enabled": _ENABLED,
        "tags_default_on": DEFAULT_ON,
        "tagged_calls": calls,
        "calls_by_site": by_site,
        "calls_by_site_at": by_site_at,
        "calls_by_phase": by_phase,
        "calls_by_layer": _top_layers(by_layer),
        "calls_by_layer_distinct": len(by_layer),
        "tag_unknown_calls": by_site[LAYER_UNKNOWN],
        "tag_unknown_layer_calls": unknown_layer,
        "tag_modules": modules,
        "tag_stack_captures": _STACK_CAPTURES[kind],
        "tag_decode_t_max": DECODE_T_MAX,
    }


def reset_for_tests() -> None:
    """Clear caches and counters (test helper; the default switch is restored, not the env)."""
    global _ENABLED, _BAD_ENV_LOGGED, _CURRENT_MODULE, _CURRENT_KIND
    _ENABLED = DEFAULT_ON
    _BAD_ENV_LOGGED = False
    _CURRENT_MODULE = None
    _CURRENT_KIND = None
    for kind in KINDS:
        _CACHE[kind].clear()
        _RETIRED[kind].clear()
        _STACK_CAPTURES[kind] = 0
