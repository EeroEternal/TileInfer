"""Installation half of Qwen4 **meta fuse** (A0): the per-step dedup lookup moves first.

What this module owns
---------------------
* reading the vendor method source of ``Qwen4ExpPreparedInputAdapter._prepare_lightning`` and
  ``._prepare_gbsa`` (``vllm_ascend/models/qwen4_exp/input_adapter.py``);
* the anchored source transform that moves the integer-metadata arithmetic **after** the
  per-step dedup lookup (``prepared_this_step.get(signature)``), so a hit returns before a
  single ``floor_divide``/``remainder``/``clamp_max``/``to``/``minimum`` is dispatched;
* the class binding, its fail-closed gates and its mutual exclusion against ``step.prep.qsa``;
* the per-seam counters (``calls`` / ``hits`` / ``dupes_skipped`` / ``fallbacks``), the manifest
  line and the self-report block.

Mechanism (design ``docs/design/qwen4_meta_fuse.md`` §5.1)
---------------------------------------------------------
The vendor already has the cache and it already hits: ``signature`` is identical for the ten QSA
layers of one decode step (one global layer config, and ``raw``/``compressed`` are the *same*
objects by ``prefix``), which the vendor's own allocation trace proves --
``torch.zeros`` at ``input_adapter.py:369`` runs **once** per step while ``_prepare_gbsa`` runs
**ten** times.  The only wrong thing is the order: the integer chain is built before the lookup.

A0 fixes the order and nothing else.  No new operator, no new transfer, no new buffer, no change
to ``signature``, ``_persistent_metadata``, ``sparse_idx``/``cu_q``, the CANN op arguments or the
loop.  The same expressions run on the same tensors -- once instead of ten times at the same
signature -- so bitwise equality holds **by construction**, and the CPU tests compare every
output tensor of the original method against the transformed one.

Why anchored strings and not line numbers
-----------------------------------------
Line numbers drift on every vllm-ascend update, and a slice by line number that lands one line
off is a *silently different method* (this is the failure mode the design's §6.3 "CPU 变换自检"
exists for).  Every anchor below is an exact multi-line snippet from the in-service file; the
transform asserts **exactly one** occurrence of each, asserts their relative order, and then
re-checks the output (the arithmetic now appears once, after the lookup, and nowhere else).  Any
mismatch raises before a single attribute is bound: a class is either fully transformed or not
touched at all (both methods are compiled first, then bound).

For ``_prepare_gbsa`` the vendor block also contains two statements the signature needs and that
dispatch nothing -- ``positions = raw.logical_positions[:rows]`` (a view) and
``max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)`` (Python int
arithmetic).  They are **hoisted**, not moved, and the transform proves this structurally: the
moved text must be exactly the vendor block minus those two lines, byte for byte.  The vendor
source is therefore not reinterpreted, only reordered.

Switches (design §7.2)
----------------------
``TILEINFER_QWEN4_META_FUSE=1``          opt in.  **Default off**: the device judgement has not
                                         been run, and an unmeasured gain does not ship on.
``TILEINFER_DISABLE_QWEN4_META_FUSE=1``  rollback arm; wins over the switch, never imports the
                                         vendor module and never touches a class attribute.
``TILEINFER_QWEN4_META_FUSE_MANIFEST=1`` print one manifest line at ``SIGTERM`` *and* ``atexit``
                                         (``kill -TERM`` skips ``atexit``).
``TILEINFER_QWEN4_META_FUSE_MANIFEST_EVERY=N``
                                         also print a line every N calls (0 = off); the engine
                                         core installs its own ``SIGTERM`` handler
                                         (``vllm/v1/engine/core.py``), so the periodic line is
                                         the belt for that ordering.
``TILEINFER_QWEN4_META_FUSE_CONTROL=<path>``
                                         runtime toggle: every ``_POLL_EVERY`` **steps** read
                                         ``path`` -- ``1|on`` binds the transformed methods,
                                         ``0|off`` binds the captured vendor methods back;
                                         unreadable/illegal content keeps the current arm and
                                         is counted, never raises.  The two env names are the
                                         mechanical ``tools/ab_flags.py`` derivation for the
                                         seam ``qwen4.meta_fuse``.
``TILEINFER_QWEN4_META_FUSE_POLL_EVERY=N``
                                         poll period in steps (default 16).  The anchor is
                                         ``prepare_attention_metadata``: once per step and
                                         *before* every ``_prepare_*`` call, so a flip always
                                         lands between steps and the pair of class attributes
                                         changes in one ``setattr`` loop (no mixed step).

Default off means **zero install and zero file system access**: before the enable switch is seen
this module imports no vendor module, reads no file and sets no class attribute; with the control
switch unset the poll wrapper is not even bound, so no code path introduced here runs.
"""

from __future__ import annotations

import atexit
import functools
import inspect
import json
import logging
import os
import signal
import sys
import textwrap
import threading
from typing import Any, Dict, Optional

logger = logging.getLogger("tileinfer.bridge.qwen4_meta_fuse")

_ENABLE_ENV = "TILEINFER_QWEN4_META_FUSE"
_DISABLE_ENV = "TILEINFER_DISABLE_QWEN4_META_FUSE"
_MANIFEST_ENV = "TILEINFER_QWEN4_META_FUSE_MANIFEST"
_MANIFEST_EVERY_ENV = "TILEINFER_QWEN4_META_FUSE_MANIFEST_EVERY"

#: Runtime toggle, same shape as ``bridge/qwen4_step_prep.py:99-100``.  The two names are derived
#: mechanically from the seam name ``qwen4.meta_fuse`` by ``tools/ab_flags.py``
#: (``control_env``/``poll_env``: ``TILEINFER_`` + upper case with ``.`` -> ``_``), so the driver
#: and the bridge cannot disagree about which file is read.  Unset = **zero file system access**
#: and not even the poll wrapper is bound.
_TOGGLE_ENV = "TILEINFER_QWEN4_META_FUSE_CONTROL"
_TOGGLE_POLL_ENV = "TILEINFER_QWEN4_META_FUSE_POLL_EVERY"
#: One poll every 16 *steps*: the anchor is ``prepare_attention_metadata``, which runs exactly
#: once per decode step, so a 20 s block still gets ~10 polls -- a block boundary is honoured
#: within ~1% of the block -- while the control file is touched ~8 times/s, not every step.
TOGGLE_POLL_DEFAULT = 16
#: The per-step anchor.  It is the only method that runs once per step and *before* every
#: ``_prepare_lightning``/``_prepare_gbsa`` call, so a flip always lands between steps.
_TOGGLE_METHOD = "prepare_attention_metadata"

_VENDOR_INPUT_ADAPTER = "vllm_ascend.models.qwen4_exp.input_adapter"
_VENDOR_CLASS = "Qwen4ExpPreparedInputAdapter"

#: Design §7.3 health band: the theoretical hit ratio is 0.9 (nine of ten layers share one
#: signature); anything below 0.85 means the layers stopped sharing a signature and the "one
#: computation per step" premise is gone, so the install must not be reported as proven.
HIT_RATIO_MIN = 0.85

#: Launches the moved block performs per call, from design §3.1 (``110 = 10 x (3 + 8)``).  Kept
#: here as plain ints because this module must not import torch at import time; a test pins them
#: against ``providers.capability.qwen4_meta_fuse`` so the two cannot drift.
_LIGHTNING_OPS = 3
_GBSA_OPS = 8

_STATE: Dict[str, Any] = {
    "installed": False,
    "reason": "not attempted",
    "disabled": False,
    "transform": "not attempted",
    "anchors": {},
}

#: Per-seam counters.  Every key is incremented somewhere in this module (pinned by a test):
#: a declared-but-never-bumped counter is a fake metric and is worse than no metric.
_COUNTERS: Dict[str, int] = {
    "meta_fuse_calls": 0,
    "meta_fuse_hits": 0,
    "meta_fuse_misses": 0,
    "meta_fuse_dupes_skipped": 0,
    "meta_fuse_fallbacks": 0,
    "meta_fuse_lightning_calls": 0,
    "meta_fuse_lightning_hits": 0,
    "meta_fuse_gbsa_calls": 0,
    "meta_fuse_gbsa_hits": 0,
    #: Steps seen by the poll anchor (only bound when the control env is set).
    "meta_fuse_steps": 0,
    #: Runtime-toggle liveness: the control file was read / the bound arm actually changed /
    #: a read failed or carried junk.  ``switches == 0`` with a file ever seen is the
    #: "toggle-never-fired" failure the manifest and the self-report name explicitly.
    "meta_fuse_toggle_polls": 0,
    "meta_fuse_switches": 0,
    "meta_fuse_toggle_errors": 0,
}

#: Counters that can only move while a control file is armed (excluded from the "every counter
#: is bumped by a real path" test unless that test drives the toggle itself).
_TOGGLE_COUNTERS = (
    "meta_fuse_steps",
    "meta_fuse_toggle_polls",
    "meta_fuse_switches",
    "meta_fuse_toggle_errors",
)

#: Bound class + wrappers, kept for the live identity probe.  ``None`` until a successful bind,
#: which is also the only state in which ``_identity()`` touches the vendor module.
_BOUND: Dict[str, Any] = {}

#: Runtime-toggle state, armed once by ``install()`` from the environment and never re-read.
#: ``_TOGGLE_PATH is None`` (the default) is the zero-syscall fast path: no ``open``/``stat``,
#: and no poll wrapper is bound at all.  ``_TOGGLE_ARM`` is the arm **currently bound**; it only
#: changes inside ``_set_arm``, which swaps the two class attributes in one call.
_TOGGLE_PATH: Optional[str] = None
_TOGGLE_EVERY = TOGGLE_POLL_DEFAULT
_TOGGLE_TICK = 0
_TOGGLE_ARM = "fused"
#: The control file was successfully opened at least once (illegal content still counts: the
#: file exists, so "``switches == 0``" is now a broken instrument rather than a missing file).
_TOGGLE_SEEN = False
_TOGGLE_LAST = ""
_TOGGLE_LAST_ERROR = ""

_MANIFEST_EVERY = 0
_MANIFEST_DUMPED = False
_SIGTERM_PREV: Any = None


# --------------------------------------------------------------------------------------------
# switches
# --------------------------------------------------------------------------------------------

def configure_from_env() -> Dict[str, Any]:
    """Read the install switches once.  The hot path never touches ``os.environ``."""
    disabled = os.environ.get(_DISABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")
    enabled = os.environ.get(_ENABLE_ENV, "").strip().lower() in ("1", "true", "yes", "on")
    manifest = os.environ.get(_MANIFEST_ENV, "").strip().lower() in ("1", "true", "yes", "on")
    try:
        manifest_every = max(0, int(os.environ.get(_MANIFEST_EVERY_ENV, "0") or 0))
    except ValueError:
        manifest_every = 0
    return {"enabled": enabled, "disabled": disabled, "manifest": manifest,
            "manifest_every": manifest_every}


# --------------------------------------------------------------------------------------------
# the anchored transforms (pure string functions: no vendor import, no torch)
# --------------------------------------------------------------------------------------------

_LIGHTNING_DEF = "def _prepare_lightning("
_GBSA_DEF = "def _prepare_gbsa("

#: ``_prepare_lightning``: the three integer launches plus the ``common`` dict, verbatim.
_LIGHTNING_ARITH = '''    compressed_lengths = lengths.floor_divide(GBSA_COMPRESS_RATIO)
    residual_lengths = lengths.remainder(GBSA_COMPRESS_RATIO)
    common = dict(
        cu_seqlens_q=query_start_loc.clamp_max(rows),
        seqused_k=compressed_lengths,
        cmp_residual_k=residual_lengths,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=GBSA_COMPRESS_RATIO,
    )
'''

#: The vendor signature tuple.  Checked, not moved: it must stay *before* the lookup (it is the
#: key), and the transform asserts its position between the arithmetic and the lookup.
_LIGHTNING_SIGNATURE = '''    signature = (
        "lightning_v2",
        int(layer.indexer.index_n_heads),
        head_dim,
        block_topk,
        requests,
        rows,
        _tensor_storage_signature(lengths),
        _tensor_storage_signature(query_start_loc),
    )
'''

_LIGHTNING_LOOKUP = '''    prepared = prepared_this_step.get(signature)
    if prepared is not None:
        metadata.qsa_lightning_v2_metadata = prepared
        return
'''

#: The hit branch with the counter call injected.  One added line inside the branch that
#: already returns is the whole "new code"; the three vendor statements stay byte identical.
_LIGHTNING_LOOKUP_FUSED = _LIGHTNING_LOOKUP.replace(
    "    if prepared is not None:\n",
    "    if prepared is not None:\n        _tileinfer_meta_fuse_hit_lightning()\n",
)

_GBSA_POSITIONS = "    positions = raw.logical_positions[:rows]\n"
_GBSA_MAX_GROUPS = (
    "    max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)\n"
)

#: ``_prepare_gbsa``: the int64 cast, the ``visible`` chain and the two ``counts`` statements.
#: ``positions`` and ``max_groups`` are inside this block in the vendor source; both are hoisted
#: by the transform (see ``_GBSA_MOVED``).
_GBSA_BLOCK = '''    token_to_req = raw.token_to_req[:rows].to(torch.int64)
    positions = raw.logical_positions[:rows]
    # Match both Python indexing and the Triton preparation kernel: a
    # negative request index addresses from the end, so graph-padding -1
    # rows use the final request rather than request zero.
    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        raw.seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
    max_groups = int(layer.indexer.token_topk // layer.indexer.compress_ratio)
    counts = counts.clamp_max(max_groups)
'''

#: What actually moves: the vendor block minus the two hoisted statements.  The transform
#: derives this text from ``_GBSA_BLOCK`` and raises if it is not byte-identical, so the move can
#: never quietly reinterpret a line.
_GBSA_MOVED = '''    token_to_req = raw.token_to_req[:rows].to(torch.int64)
    # Match both Python indexing and the Triton preparation kernel: a
    # negative request index addresses from the end, so graph-padding -1
    # rows use the final request rather than request zero.
    visible = torch.minimum(
        positions.add(1).clamp_min(0),
        raw.seq_lens[token_to_req],
    ).to(torch.int32)
    counts = visible.floor_divide(GBSA_COMPRESS_RATIO)
    counts = counts.clamp_max(max_groups)
'''

_GBSA_HOISTED = _GBSA_POSITIONS + _GBSA_MAX_GROUPS

_GBSA_SIGNATURE = '''    signature = (
        "gbsa",
        int(layer.num_heads),
        num_kv_heads,
        int(layer.head_dim),
        max_groups,
        requests,
        rows,
        int(main.block_table.shape[1]),
        _tensor_storage_signature(raw.token_to_req[:rows]),
        _tensor_storage_signature(positions),
        _tensor_storage_signature(raw.seq_lens),
    )
'''

_GBSA_LOOKUP = '''    prepared = prepared_this_step.get(signature)
    if prepared is not None:
        main.qsa_gbsa_metadata = prepared
        return
'''

_GBSA_LOOKUP_FUSED = _GBSA_LOOKUP.replace(
    "    if prepared is not None:\n",
    "    if prepared is not None:\n        _tileinfer_meta_fuse_hit_gbsa()\n",
)


def _require_once(text: str, anchor: str, label: str, anchors: Optional[Dict[str, int]]) -> int:
    """Assert ``anchor`` occurs exactly once; record the count for the manifest.

    Fail-closed by construction: ``0`` means the vendor moved or the method is not the one this
    transform was written for, and ``>1`` means the anchor is no longer a unique handle (a
    ``str.replace`` would then edit an unrelated line).
    """
    count = text.count(anchor)
    if anchors is not None:
        anchors[label] = count
    if count != 1:
        raise RuntimeError(
            f"anchor_missing: {label} occurs {count} times (expected exactly 1); "
            "the vendor source drifted, refusing to transform"
        )
    return count


def _require_method(text: str, def_line: str, other_def: str) -> str:
    """The dedented text must be exactly one method, and it must be the expected one."""
    if not text.lstrip().startswith(def_line):
        raise RuntimeError(
            f"anchor_missing: expected a method starting with {def_line!r}, got "
            f"{text.lstrip().splitlines()[0][:80]!r}"
        )
    if other_def in text:
        raise RuntimeError(f"anchor_missing: source contains {other_def!r}; wrong boundary")
    return text


def transform_lightning_source(src: str, anchors: Optional[Dict[str, int]] = None) -> str:
    """Move ``_prepare_lightning``'s integer chain after the per-step dedup lookup.

    The moved block is **byte identical** to the vendor's; only its position changes.  The
    lookup branch gains one counter call (``_tileinfer_meta_fuse_hit_lightning``) and nothing
    else, so the hit arm returns before ``floor_divide``/``remainder``/``clamp_max`` run.
    """
    text = _require_method(textwrap.dedent(src), _LIGHTNING_DEF, "def _prepare_gbsa(")
    _require_once(text, _LIGHTNING_ARITH, "lightning_arithmetic", anchors)
    _require_once(text, _LIGHTNING_SIGNATURE, "lightning_signature", anchors)
    _require_once(text, _LIGHTNING_LOOKUP, "lightning_lookup", anchors)
    if not (text.index(_LIGHTNING_ARITH) < text.index(_LIGHTNING_SIGNATURE)
            < text.index(_LIGHTNING_LOOKUP)):
        raise RuntimeError(
            "anchor_order: expected arithmetic < signature < lookup in _prepare_lightning"
        )

    out = text.replace(_LIGHTNING_ARITH, "", 1)
    out = out.replace(_LIGHTNING_LOOKUP, _LIGHTNING_LOOKUP_FUSED, 1)
    out = out.replace(_LIGHTNING_LOOKUP_FUSED, _LIGHTNING_LOOKUP_FUSED + _LIGHTNING_ARITH, 1)

    # Post-conditions: the arithmetic runs exactly once, after the lookup, before the miss path;
    # a second copy or a copy left behind is the exact bug this transform can introduce.
    if out.count(_LIGHTNING_ARITH) != 1:
        raise RuntimeError("transform_check: the arithmetic block is not present exactly once")
    if out.count(_LIGHTNING_LOOKUP_FUSED) != 1:
        raise RuntimeError("transform_check: the fused lookup is not present exactly once")
    if out.index(_LIGHTNING_ARITH) < out.index(_LIGHTNING_LOOKUP_FUSED):
        raise RuntimeError("transform_check: the arithmetic is still before the lookup")
    if out.index(_LIGHTNING_ARITH) > out.index("    import cann_ops_transformer"):
        raise RuntimeError("transform_check: the arithmetic moved past the miss path")
    if out.count("compressed_lengths") != 2 or out.count("residual_lengths") != 2:
        raise RuntimeError("transform_check: a duplicate or missing derived-length reference")
    return out


def transform_gbsa_source(src: str, anchors: Optional[Dict[str, int]] = None) -> str:
    """Move ``_prepare_gbsa``'s ``visible``/``counts`` chain after the dedup lookup.

    ``positions`` (a view) and ``max_groups`` (host int arithmetic) stay before the signature
    because the signature reads them and they dispatch nothing.  The moved text is derived from
    the vendor block and compared byte for byte with ``_GBSA_MOVED`` before anything is written.
    """
    text = _require_method(textwrap.dedent(src), _GBSA_DEF, "def _prepare_lightning(")
    _require_once(text, _GBSA_BLOCK, "gbsa_arithmetic", anchors)
    _require_once(text, _GBSA_SIGNATURE, "gbsa_signature", anchors)
    _require_once(text, _GBSA_LOOKUP, "gbsa_lookup", anchors)

    derived = "".join(
        line
        for line in _GBSA_BLOCK.splitlines(keepends=True)
        if line not in (_GBSA_POSITIONS, _GBSA_MAX_GROUPS)
    )
    if derived != _GBSA_MOVED:
        raise RuntimeError(
            "anchor_shape: the vendor visible/counts block is not the block this transform "
            "was written for (the moved text would not be byte identical)"
        )
    if _GBSA_POSITIONS not in _GBSA_BLOCK or _GBSA_MAX_GROUPS not in _GBSA_BLOCK:
        raise RuntimeError("anchor_shape: the two hoisted statements are not in the block")

    if not (text.index(_GBSA_BLOCK) < text.index(_GBSA_SIGNATURE)
            < text.index(_GBSA_LOOKUP)):
        raise RuntimeError("anchor_order: expected arithmetic < signature < lookup in _prepare_gbsa")

    out = text.replace(_GBSA_BLOCK, _GBSA_HOISTED, 1)
    out = out.replace(_GBSA_LOOKUP, _GBSA_LOOKUP_FUSED, 1)
    out = out.replace(_GBSA_LOOKUP_FUSED, _GBSA_LOOKUP_FUSED + _GBSA_MOVED, 1)

    if out.count(_GBSA_MOVED) != 1:
        raise RuntimeError("transform_check: the moved visible/counts block is not unique")
    if out.count(_GBSA_LOOKUP_FUSED) != 1:
        raise RuntimeError("transform_check: the fused lookup is not present exactly once")
    if out.index(_GBSA_MOVED) < out.index(_GBSA_LOOKUP_FUSED):
        raise RuntimeError("transform_check: visible/counts are still before the lookup")
    if out.index(_GBSA_MOVED) > out.index("    sparse_count = counts.unsqueeze(0)"):
        raise RuntimeError("transform_check: visible/counts moved past their first consumer")
    if out.count("raw.seq_lens[token_to_req]") != 1:
        raise RuntimeError("transform_check: the request gather is not performed exactly once")
    if out.count("positions.add(1)") != 1:
        raise RuntimeError("transform_check: the visible chain is not performed exactly once")
    # ``positions`` is read by the signature, so it must still be defined before it.
    if out.index(_GBSA_POSITIONS) > out.index(_GBSA_SIGNATURE):
        raise RuntimeError("transform_check: positions is no longer defined before the signature")
    if out.index(_GBSA_MAX_GROUPS) > out.index(_GBSA_SIGNATURE):
        raise RuntimeError("transform_check: max_groups is no longer defined before the signature")
    return out


# --------------------------------------------------------------------------------------------
# counters (installed into the vendor namespace, bumped from the transformed hit branch)
# --------------------------------------------------------------------------------------------

def _count_hit_lightning() -> None:
    _COUNTERS["meta_fuse_hits"] += 1
    _COUNTERS["meta_fuse_lightning_hits"] += 1
    _COUNTERS["meta_fuse_dupes_skipped"] += _LIGHTNING_OPS


def _count_hit_gbsa() -> None:
    _COUNTERS["meta_fuse_hits"] += 1
    _COUNTERS["meta_fuse_gbsa_hits"] += 1
    _COUNTERS["meta_fuse_dupes_skipped"] += _GBSA_OPS


def _wrap(fn, kind: str, original):
    """Count calls/misses around the fused method, and fall back to the captured original.

    The fallback is a safety net, not a second implementation: A0 has no gate, so an exception
    here means the input is outside what the vendor method accepts too.  It is counted
    (``meta_fuse_fallbacks``) because design §7.3/§9#3 make ``fallbacks == 0`` part of the
    verdict -- a run that silently limped back to the vendor path must not look healthy.
    """

    @functools.wraps(fn)
    def _fused(self, *args, **kwargs):
        _COUNTERS["meta_fuse_calls"] += 1
        _COUNTERS[f"meta_fuse_{kind}_calls"] += 1
        if _MANIFEST_EVERY:
            _maybe_periodic_manifest()
        hit_before = _COUNTERS["meta_fuse_hits"]
        try:
            out = fn(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001 - a preparation must never kill the step
            _COUNTERS["meta_fuse_fallbacks"] += 1
            logger.warning(
                "TileInfer meta_fuse: _prepare_%s raised %s: %s; vendor path",
                kind, type(exc).__name__, exc,
            )
            return original(self, *args, **kwargs)
        if _COUNTERS["meta_fuse_hits"] == hit_before:
            _COUNTERS["meta_fuse_misses"] += 1
        return out

    return _fused


# --------------------------------------------------------------------------------------------
# binding
# --------------------------------------------------------------------------------------------

def _bind(cls: Any, ns: Dict[str, Any]) -> Dict[str, Dict[str, int]]:
    """Transform both methods of ``cls``, compile them, then bind them.  All-or-nothing.

    ``ns`` is the vendor module's namespace **by reference** in production (the precedent in
    ``qwen4_step_prep.py:1029-1064``): the generated functions must resolve the same globals the
    vendor methods resolve, so a test double and the service cannot disagree about ``torch`` or
    about the metadata op.  Tests pass their own namespace and a subclass.

    Nothing is bound until both transforms and both ``exec`` calls succeeded: a half-applied
    seam (one method moved, the other not) would be a 55-launch step that no counter explains.
    """
    if cls is None or not isinstance(cls, type):
        raise RuntimeError("fail-closed: the vendor adapter class is missing")
    sources: Dict[str, str] = {}
    originals: Dict[str, Any] = {}
    anchors: Dict[str, Dict[str, int]] = {}
    plans = (
        ("_prepare_lightning", "lightning", transform_lightning_source),
        ("_prepare_gbsa", "gbsa", transform_gbsa_source),
    )
    for name, _kind, transform in plans:
        original = getattr(cls, name, None)
        if not callable(original):
            raise RuntimeError(f"fail-closed: {cls.__name__}.{name} is not callable")
        matched: Dict[str, int] = {}
        try:
            source = inspect.getsource(original)
        except OSError as exc:
            # A method with no retrievable source (``exec``-ed synthetic classes in bring-up
            # tests, frozen/zipimported modules, C extensions) cannot be anchor-transformed.
            # Fail closed *without* raising: the seam simply does not install, and the reason
            # names the real cause instead of surfacing an inspect traceback.
            raise RuntimeError(f"no-source:{cls.__name__}.{name}: {exc}") from exc
        sources[name] = transform(source, matched)
        originals[name] = original
        anchors[name] = matched

    ns["_tileinfer_meta_fuse_hit_lightning"] = _count_hit_lightning
    ns["_tileinfer_meta_fuse_hit_gbsa"] = _count_hit_gbsa
    patched: Dict[str, Any] = {}
    for name in sources:
        exec(compile(sources[name], f"<tileinfer meta_fuse {name}>", "exec"), ns)  # noqa: S102
        candidate = ns.get(name)
        if not callable(candidate):
            raise RuntimeError(f"fail-closed: exec did not produce a callable {name}")
        patched[name] = candidate

    wrappers: Dict[str, Any] = {}
    for name, kind, _transform in plans:
        wrappers[name] = _wrap(patched[name], kind, originals[name])
    for name, wrapper in wrappers.items():
        setattr(cls, name, wrapper)

    global _BOUND
    _BOUND = {"cls": cls, "wrappers": wrappers, "originals": dict(originals),
              "where": "+".join(f"{cls.__name__}.{name}" for name in sources)}
    return anchors


def _installed_where() -> str:
    """Class + method names the seam is bound to (the design's ``installed_where``)."""
    return str(_BOUND.get("where") or "")


def _state_view() -> Dict[str, Any]:
    """``_STATE`` plus the derived ``installed_where`` (the class is only known after a bind)."""
    view = dict(_STATE)
    view["installed_where"] = _installed_where()
    return view


def _identity() -> Dict[str, Any]:
    """Live identity probe: are the class attributes still the wrappers we installed?

    Reading the class attribute at dump time is the observable form of "still installed"; a
    later import that rebinds the vendor method would otherwise be invisible (R71 §3.1).
    Never raises and never imports the vendor module itself.
    """
    try:
        bound = _BOUND
        if not bound:
            return {"bound": False, "class": None, "lightning": None, "gbsa": None}
        cls = bound["cls"]
        wrappers = bound["wrappers"]
        return {
            "bound": True,
            "class": f"{getattr(cls, '__module__', '?')}.{getattr(cls, '__name__', '?')}",
            "lightning": getattr(cls, "_prepare_lightning", None) is wrappers.get("_prepare_lightning"),
            "gbsa": getattr(cls, "_prepare_gbsa", None) is wrappers.get("_prepare_gbsa"),
        }
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a dump
        return {"bound": False, "error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------------------------
# mutual exclusion against ``step.prep.qsa`` seam 2 (design §7.4)
# --------------------------------------------------------------------------------------------

def _step_prep_conflict_reason() -> Optional[str]:
    """Why ``meta_fuse`` must not bind because ``step.prep.qsa`` is armed for the same code.

    Two implementations of the same target must never both be installed (design §7.4): the
    later binder would silently replace the earlier one, the counters would belong to the wrong
    seam, and the A/B would measure neither.  The check is deliberately conservative -- an
    **armed** ``TILEINFER_STEP_PREP_QSA`` counts as a conflict even if that install has not run
    yet, so "both switches on" fails closed regardless of import order.

    "Armed" means *explicitly* enabled, not merely on by default: step-prep became default-on in
    R103, and if the default counted as armed this seam could never be installed at all.  The
    *bound* branch above still catches the production ordering, where the bring-up pass installs
    step-prep first and it owns ``_prepare_gbsa`` by the time meta-fuse runs.  Arming meta-fuse
    for an A/B therefore requires ``TILEINFER_STEP_PREP_QSA=0`` (or the rollback switch), which
    is exactly what an A/B of the two must do anyway.
    """
    try:
        from . import qwen4_step_prep as SP

        sp = SP.state()
    except Exception:  # noqa: BLE001 - an unavailable neighbour is not a conflict
        return None
    if sp.get("gbsa_seam"):
        return "conflict: step_prep gbsa seam already owns _prepare_gbsa"
    armed = SP.configure_from_env().get("explicit") and sp.get("enabled")
    if armed:
        return (
            "conflict: TILEINFER_STEP_PREP_QSA is armed and its seam 2 shares "
            "_prepare_gbsa (design §7.4)"
        )
    return None


# --------------------------------------------------------------------------------------------
# runtime toggle: same-process A/B on a control file (design §7.2)
# --------------------------------------------------------------------------------------------

def _read_toggle_file(path: str) -> Optional[bool]:
    """``1|on`` -> fused, ``0|off`` -> vendor, unreadable or illegal -> ``None`` (keep the arm).

    ``None`` is not an arm: it means "no new information".  An unreadable or half-written file
    must never move the measurement to the other arm, or the paired difference would be polluted
    by a flip nobody recorded.  Both failure modes are counted in
    ``meta_fuse_toggle_errors`` and kept in ``last_error`` so a null run is distinguishable from
    a broken instrument; neither raises.
    """
    global _TOGGLE_SEEN, _TOGGLE_LAST, _TOGGLE_LAST_ERROR
    try:
        with open(path, "r", encoding="utf-8") as handle:
            body = handle.read(64).strip().lower()
    except (OSError, UnicodeError) as exc:
        _COUNTERS["meta_fuse_toggle_errors"] += 1
        _TOGGLE_LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return None
    _TOGGLE_SEEN = True
    _TOGGLE_LAST = body[:32]
    if body in ("1", "on"):
        return True
    if body in ("0", "off"):
        return False
    _COUNTERS["meta_fuse_toggle_errors"] += 1
    _TOGGLE_LAST_ERROR = f"illegal control content {body[:32]!r}"
    return None


def _set_arm(arm: str) -> bool:
    """Bind ``arm`` for the whole class: both data methods change in this one call.

    Atomicity is what makes the A/B legible: a step that ran ``_prepare_lightning`` fused and
    ``_prepare_gbsa`` on the vendor path would still be bitwise correct (the two arms agree by
    construction) but the counters would be split across two arms, and a paired difference could
    not be attributed.  The two ``setattr`` calls cannot fail (plain class attributes); the loop
    is still guarded so that a *partial* assignment is restored rather than left behind.
    """
    global _TOGGLE_ARM
    if arm == _TOGGLE_ARM:
        return False
    cls = _BOUND.get("cls")
    wrappers = _BOUND.get("wrappers") or {}
    originals = _BOUND.get("originals") or {}
    if cls is None or not wrappers or not originals:
        return False
    target = wrappers if arm == "fused" else originals
    names = tuple(wrappers)
    previous = {name: getattr(cls, name) for name in names}
    try:
        for name in names:
            setattr(cls, name, target[name])
    except Exception as exc:  # noqa: BLE001 - never leave a mixed class behind
        for name, function in previous.items():
            setattr(cls, name, function)
        _COUNTERS["meta_fuse_toggle_errors"] += 1
        _TOGGLE_LAST_ERROR = f"setattr failed: {type(exc).__name__}: {exc}"
        return False
    _TOGGLE_ARM = arm
    _STATE["current_arm"] = arm
    _COUNTERS["meta_fuse_switches"] += 1
    logger.info("TileInfer meta_fuse: runtime toggle -> %s arm", arm)
    return True


def _poll_toggle() -> str:
    """Tick the per-step anchor and, every ``_TOGGLE_EVERY`` calls, read the control file.

    Called only from the bound poll wrapper, which is only bound when the control env was set, so
    the default path never enters this function.  One ``open`` per N steps, not per step.
    """
    global _TOGGLE_TICK
    if _TOGGLE_PATH is None:
        return _TOGGLE_ARM
    _TOGGLE_TICK += 1
    if _TOGGLE_TICK % _TOGGLE_EVERY:
        return _TOGGLE_ARM
    _TOGGLE_TICK = 0
    _COUNTERS["meta_fuse_toggle_polls"] += 1
    state = _read_toggle_file(_TOGGLE_PATH)  # type: ignore[arg-type]
    if state is not None:
        _set_arm("fused" if state else "vendor")
    return _TOGGLE_ARM


def _toggle_verdict() -> str:
    """One word for "did the instrument fire", never raises."""
    if _TOGGLE_PATH is None:
        return "not-armed"
    switches = int(_COUNTERS.get("meta_fuse_switches", 0))
    polls = int(_COUNTERS.get("meta_fuse_toggle_polls", 0))
    errors = int(_COUNTERS.get("meta_fuse_toggle_errors", 0))
    if _TOGGLE_SEEN and switches == 0:
        return "toggle-never-fired"
    if errors:
        return "toggle-errors"
    if polls == 0:
        return "armed-no-poll-yet"
    return "toggling"


def toggle_state() -> Dict[str, Any]:
    """The runtime toggle's own report block.  Never raises."""
    try:
        return {
            "armed": _TOGGLE_PATH is not None,
            "env": _TOGGLE_ENV,
            "poll_env": _TOGGLE_POLL_ENV,
            "path": _TOGGLE_PATH or "",
            "poll_every": int(_TOGGLE_EVERY),
            "tick": int(_TOGGLE_TICK),
            "current_arm": _TOGGLE_ARM,
            "switches": int(_COUNTERS.get("meta_fuse_switches", 0)),
            "polls": int(_COUNTERS.get("meta_fuse_toggle_polls", 0)),
            "errors": int(_COUNTERS.get("meta_fuse_toggle_errors", 0)),
            "file_seen": bool(_TOGGLE_SEEN),
            "last_value": _TOGGLE_LAST,
            "last_error": _TOGGLE_LAST_ERROR,
            "verdict": _toggle_verdict(),
        }
    except Exception as exc:  # noqa: BLE001 - a diagnostic must never break a dump
        return {"armed": False, "verdict": "state-failed",
                "error": f"{type(exc).__name__}: {exc}"}


def _arm_toggle_from_env(cls: Any) -> None:
    """Read the control switches once, at install time, and bind the per-step poll anchor.

    Deliberately not part of ``configure_from_env``: that function is the *install* decision.
    The toggle is an instrument that can only exist on top of a bound seam, so it is armed after
    a successful bind and can never turn a not-installed seam on.  With the env unset nothing
    here runs: no wrapper, no file access, no global compare beyond the install itself.
    """
    global _TOGGLE_PATH, _TOGGLE_EVERY, _TOGGLE_TICK, _TOGGLE_ARM, _TOGGLE_SEEN
    path = (os.environ.get(_TOGGLE_ENV) or "").strip()
    if not path:
        _TOGGLE_PATH = None
        return
    original = getattr(cls, _TOGGLE_METHOD, None)
    if not callable(original):
        _STATE["toggle"] = f"unavailable: {cls.__name__}.{_TOGGLE_METHOD} is missing"
        logger.warning("TileInfer meta_fuse: runtime toggle unavailable (%s)", _STATE["toggle"])
        return
    try:
        every = int(os.environ.get(_TOGGLE_POLL_ENV, "") or TOGGLE_POLL_DEFAULT)
    except ValueError:
        every = TOGGLE_POLL_DEFAULT

    def _prepare_attention_metadata_ours(
        self: Any,
        metadata: Dict[str, Any],
        *,
        full_graph: bool,
    ) -> None:
        _COUNTERS["meta_fuse_steps"] += 1
        if _MANIFEST_EVERY:
            _maybe_periodic_manifest()
        # The compare against ``None`` is unreachable here (the wrapper is only bound when the
        # toggle is armed) but keeps the function safe if the class is reused after a reset.
        if _TOGGLE_PATH is not None:
            _poll_toggle()
        return original(self, metadata, full_graph=full_graph)

    functools.update_wrapper(_prepare_attention_metadata_ours, original)
    setattr(cls, _TOGGLE_METHOD, _prepare_attention_metadata_ours)
    _BOUND["toggle_site"] = _prepare_attention_metadata_ours
    _BOUND["toggle_original"] = original
    _TOGGLE_PATH = path
    _TOGGLE_EVERY = max(1, every)
    _TOGGLE_TICK = 0
    _TOGGLE_ARM = "fused"
    _TOGGLE_SEEN = False
    _STATE.update(control=_TOGGLE_PATH, poll_every=_TOGGLE_EVERY, current_arm=_TOGGLE_ARM)
    logger.info(
        "TileInfer meta_fuse: runtime toggle armed on %s (poll every %d steps)",
        _TOGGLE_PATH, _TOGGLE_EVERY,
    )


# --------------------------------------------------------------------------------------------
# self-proof: counters, health, metrics, manifest, state
# --------------------------------------------------------------------------------------------

def health() -> Dict[str, Any]:
    """The verdict on the *install*, not on the speed-up.  Never raises.

    Design §7.3: ``hits > 0`` and ``hits/calls >= 0.85`` with ``fallbacks == 0``.  An install
    that never hit is a failed install -- either the seam is not on the executed path
    (``calls == 0``) or the layers stopped sharing a signature (``calls > 0, hits == 0``).
    """
    counters = dict(_COUNTERS)
    calls = int(counters.get("meta_fuse_calls", 0))
    hits = int(counters.get("meta_fuse_hits", 0))
    fallbacks = int(counters.get("meta_fuse_fallbacks", 0))
    installed = bool(_STATE.get("installed"))
    ratio = (hits / calls) if calls else 0.0
    if not installed:
        verdict = "not-installed"
    elif calls == 0:
        verdict = "installed-but-never-called"
    elif hits == 0:
        verdict = "installed-without-hits"
    elif fallbacks > 0:
        verdict = "fallbacks>0"
    elif ratio < HIT_RATIO_MIN:
        verdict = "hit-ratio-below-band"
    else:
        verdict = "installed"
    toggle = toggle_state()
    return {
        "ok": verdict == "installed",
        "verdict": verdict,
        "toggle": toggle,
        "toggle_verdict": toggle.get("verdict"),
        # The instrument's own health: "never fired" is an invalid A/B, not a slow seam.
        "toggle_ok": toggle.get("verdict") not in ("toggle-never-fired", "toggle-errors"),
        "installed": installed,
        "calls": calls,
        "hits": hits,
        "misses": int(counters.get("meta_fuse_misses", 0)),
        "dupes_skipped": int(counters.get("meta_fuse_dupes_skipped", 0)),
        "fallbacks": fallbacks,
        "hit_ratio": round(ratio, 4),
        "hit_ratio_min": HIT_RATIO_MIN,
        "installed_where": _installed_where(),
    }


def metrics() -> Dict[str, Any]:
    """This seam's block for a metrics dump.  Never raises."""
    return {
        "state": {
            "installed": bool(_STATE.get("installed")),
            "reason": _STATE.get("reason"),
            "transform": _STATE.get("transform"),
            "installed_where": _installed_where(),
            "anchors": dict(_STATE.get("anchors") or {}),
        },
        "counters": dict(_COUNTERS),
        "health": health(),
        "identity": _identity(),
        "toggle": toggle_state(),
        "toggle_env": _TOGGLE_ENV,
        "toggle_path": _TOGGLE_PATH or "",
        "switches": int(_COUNTERS.get("meta_fuse_switches", 0)),
        "current_arm": _TOGGLE_ARM,
    }


def _manifest_payload(kind: str = "exit") -> Dict[str, Any]:
    """The JSON object on the manifest line.  Pure; never raises on its own fields."""
    try:
        from ..providers.capability.qwen4_meta_fuse import numeric_contract_lines

        contract = list(numeric_contract_lines())
    except Exception:  # noqa: BLE001 - the manifest must still print without the provider
        contract = []
    return {
        "seam": "meta_fuse",
        "kind": kind,
        "counters": dict(_COUNTERS),
        "state": {
            "installed": bool(_STATE.get("installed")),
            "reason": _STATE.get("reason"),
            "transform": _STATE.get("transform"),
            "installed_where": _installed_where(),
            "anchors": dict(_STATE.get("anchors") or {}),
        },
        "health": health(),
        "identity": _identity(),
        "toggle": toggle_state(),
        "toggle_env": _TOGGLE_ENV,
        "toggle_path": _TOGGLE_PATH or "",
        "switches": int(_COUNTERS.get("meta_fuse_switches", 0)),
        "current_arm": _TOGGLE_ARM,
        "numeric_contract": contract,
    }


def _write_manifest(kind: str = "exit") -> None:
    """Emit one manifest line on stderr (the B2 teardown reads stderr, not the log)."""
    try:
        payload = _manifest_payload(kind)
        sys.stderr.write(
            "TILEINFER_QWEN4_META_FUSE_MANIFEST " + json.dumps(payload, sort_keys=True) + "\n"
        )
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - a dump must never break shutdown
        pass


def _dump_manifest() -> None:
    """Write the manifest exactly once per process (``SIGTERM`` *and* ``atexit``)."""
    global _MANIFEST_DUMPED
    if _MANIFEST_DUMPED:
        return
    _MANIFEST_DUMPED = True
    _write_manifest("exit")


def _maybe_periodic_manifest() -> None:
    """Belt for the SIGTERM suspenders: one line every ``MANIFEST_EVERY`` seam calls."""
    every = _MANIFEST_EVERY
    if every > 0 and _COUNTERS["meta_fuse_calls"] % every == 0:
        _write_manifest("periodic")


def _on_sigterm(signum, frame):
    """Dump once, then hand the signal back to whoever owned it before us."""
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
    """Arm the manifest dump for both exit paths.  Idempotent; never raises."""
    global _SIGTERM_PREV
    try:
        on_main_thread = threading.current_thread() is threading.main_thread()
        if on_main_thread and signal.getsignal(signal.SIGTERM) is _on_sigterm:
            return
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        on_main_thread = False
    try:
        atexit.register(_dump_manifest)
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        pass
    if not on_main_thread:
        return
    try:
        previous = signal.getsignal(signal.SIGTERM)
        if previous is _on_sigterm:
            return
        _SIGTERM_PREV = previous
        signal.signal(signal.SIGTERM, _on_sigterm)
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        pass


def _publish() -> None:
    """Publish the metrics column, but only for a run that asked for the seam.

    Default off (or explicitly disabled) publishes **nothing**: a zero-filled column cannot be
    told apart from "installed and measured nothing", which is the failure mode the column
    exists to expose (same rule as ``host_attr``).
    """
    try:
        from . import metrics as metrics_mod

        env = configure_from_env()
        if env["enabled"] and not env["disabled"]:
            metrics_mod.record_meta_fuse(metrics)
        else:
            metrics_mod.record_meta_fuse(None)
    except Exception:  # noqa: BLE001 - metrics must never break installation
        pass


def state() -> Dict[str, Any]:
    """Self-report block: requested vs actually bound, plus the run's hit ledger.

    Written from this module's own state and counters.  Never raises and never imports vendor
    code, so ``selfreport`` can render before/without the install.  The reason carries
    ``installed`` / ``hits`` / ``dupes_skipped`` / ``installed_where`` -- the four fields design
    §7.3 requires to be printed -- because that one line is what a service log keeps.
    """
    try:
        env = configure_from_env()
        counters = dict(_COUNTERS)
        health_block = health()
        hits = int(counters.get("meta_fuse_hits", 0))
        calls = int(counters.get("meta_fuse_calls", 0))
        dupes = int(counters.get("meta_fuse_dupes_skipped", 0))
        where = _installed_where()
        installed = bool(_STATE.get("installed"))
        if installed:
            if calls == 0:
                reason = (
                    f"hits={hits} calls={calls} dupes_skipped={dupes} "
                    f"installed_where={where} (not exercised yet; verdict=installed-but-never-"
                    "called)"
                )
            elif hits == 0:
                reason = (
                    f"hits={hits} calls={calls} dupes_skipped={dupes} "
                    f"installed_where={where} (installed but never hit -> FAILED install; "
                    "verdict=installed-without-hits)"
                )
            else:
                reason = (
                    f"hits={hits} calls={calls} dupes_skipped={dupes} installed_where={where} "
                    f"hit_ratio={health_block['hit_ratio']} verdict={health_block['verdict']}"
                )
        else:
            reason = str(_STATE.get("reason") or "not attempted")
        toggle = toggle_state()
        if toggle.get("armed"):
            reason = (
                f"{reason} toggle={toggle.get('verdict')} arm={toggle.get('current_arm')} "
                f"switches={toggle.get('switches')} polls={toggle.get('polls')} "
                f"errors={toggle.get('errors')}"
            )
        return {
            "enabled": bool(env["enabled"]) and not bool(env["disabled"]),
            "disabled": bool(env["disabled"]),
            "installed": installed,
            "verified": bool(health_block.get("ok")),
            "reason": reason,
            "transform": _STATE.get("transform"),
            "installed_where": where,
            "anchors": dict(_STATE.get("anchors") or {}),
            "counters": counters,
            "health": health_block,
            "identity": _identity(),
            "toggle": toggle,
        }
    except Exception as exc:  # noqa: BLE001 - a diagnostic must not break start-up
        return {
            "installed": False,
            "verified": False,
            "reason": f"state() failed: {type(exc).__name__}: {exc}",
            "counters": {},
            "health": {"ok": False, "verdict": "state-failed"},
        }


# --------------------------------------------------------------------------------------------
# install
# --------------------------------------------------------------------------------------------

def _announce(installed: bool, reason: str = "") -> None:
    """Print the four required fields once, on stderr, at install time.

    ``hits`` is necessarily 0 here (no step has run yet); the line says so and points at the
    manifest/metrics/self-report, so the number is never mistaken for a measurement.  An install
    that never produces ``hits > 0`` is a failed install -- ``health()`` and the manifest apply
    that rule, and the self-report says ``installed-without-hits``.
    """
    try:
        counters = _COUNTERS
        fields = (
            f"installed={int(bool(installed))} hits={int(counters['meta_fuse_hits'])} "
            f"dupes_skipped={int(counters['meta_fuse_dupes_skipped'])} "
            f"installed_where={_installed_where() or '-'}"
        )
        if _TOGGLE_PATH is not None:
            fields += f" control={_TOGGLE_PATH} arm={_TOGGLE_ARM}"
        if reason:
            fields += f" reason={reason}"
        sys.stderr.write(
            "TILEINFER_QWEN4_META_FUSE " + fields
            + (" (hits counted from the first decode step; see the manifest/metrics)\n"
               if installed else "\n")
        )
        sys.stderr.flush()
    except Exception:  # noqa: BLE001 - a diagnostic must not break start-up
        pass


def install(report: Optional[Any] = None) -> Dict[str, Any]:
    """Bind the seam on the vendor adapter class.  Idempotent; never raises.

    ``report`` is only passed on the ``impl_bind``/plan path; the bring-up hook calls it with no
    arguments.  Every failure mode returns a state dict with a ``reason`` and binds **nothing**.
    """
    env = configure_from_env()

    if _STATE["installed"]:
        result = _state_view()
        if report is not None:
            report.installed.append("meta_fuse")
        return result

    if env["disabled"]:
        _STATE.update(installed=False, disabled=True, transform="skipped(disabled)",
                      reason=f"disabled by {_DISABLE_ENV}")
        _publish()
        logger.info("TileInfer meta_fuse: %s", _STATE["reason"])
        if report is not None:
            report.disabled.append("meta_fuse")
        return _state_view()

    if not env["enabled"]:
        # Default off, deliberately: the device judgement (design §8) has not been run, so the
        # gain is unmeasured and the seam must not be on.  Nothing is imported or bound.
        _STATE.update(installed=False, disabled=False, transform="not attempted",
                      reason=f"disabled by default: set {_ENABLE_ENV}=1 to opt in")
        _publish()
        logger.info("TileInfer meta_fuse: %s", _STATE["reason"])
        if report is not None:
            report.disabled.append("meta_fuse")
        return _state_view()

    # Armed only when the seam is opted in: a manifest line for a run that never installed
    # anything is an all-zero line a reader mistakes for evidence (R71 §1.7).
    global _MANIFEST_EVERY
    if env["manifest"]:
        _install_manifest_dump()
        _MANIFEST_EVERY = int(env.get("manifest_every") or 0)

    _publish()

    conflict = _step_prep_conflict_reason()
    if conflict is not None:
        _STATE.update(installed=False, transform="skipped(conflict)", reason=f"fail-closed: {conflict}")
        _announce(False, _STATE["reason"])
        logger.warning("TileInfer meta_fuse: not installed (%s)", _STATE["reason"])
        if report is not None:
            report.failed["meta_fuse"] = _STATE["reason"]
        return _state_view()

    try:
        import vllm_ascend.models.qwen4_exp.input_adapter as IA
    except Exception as exc:  # noqa: BLE001 - vendor absent: the vendor path just keeps running
        _STATE.update(
            installed=False,
            transform="failed",
            reason=f"fail-closed: cannot import {_VENDOR_INPUT_ADAPTER}: "
                   f"{type(exc).__name__}: {exc}",
        )
        _announce(False, _STATE["reason"])
        logger.warning("TileInfer meta_fuse: not installed (%s)", _STATE["reason"])
        if report is not None:
            report.failed["meta_fuse"] = _STATE["reason"]
        return _state_view()

    cls = getattr(IA, _VENDOR_CLASS, None)
    try:
        anchors = _bind(cls, vars(IA))
    except Exception as exc:  # noqa: BLE001 - fail closed: no attribute may be half-moved
        _STATE.update(
            installed=False,
            transform="failed",
            reason=f"fail-closed: {type(exc).__name__}: {exc}",
        )
        _announce(False, _STATE["reason"])
        logger.warning("TileInfer meta_fuse: not installed (%s)", _STATE["reason"])
        if report is not None:
            report.failed["meta_fuse"] = _STATE["reason"]
        return _state_view()

    try:
        _arm_toggle_from_env(cls)
    except Exception as exc:  # noqa: BLE001 - an instrument must never fail the install
        _STATE["toggle"] = f"arm failed: {type(exc).__name__}: {exc}"
        logger.warning("TileInfer meta_fuse: runtime toggle arm failed: %s", exc)

    _STATE.update(
        installed=True,
        disabled=False,
        transform="ok",
        anchors=anchors,
        reason=f"installed({_installed_where()}; anchors={anchors})",
    )
    _announce(True)
    logger.info("TileInfer meta_fuse: %s", _STATE["reason"])
    if report is not None:
        report.installed.append("meta_fuse")
    return _state_view()


def reset_state() -> None:
    """Test helper: restore any bound class attribute, forget the bind, zero the counters.

    Restoring matters: the anchors are cut from ``inspect.getsource``, and a class left carrying a
    generated method has no source file to read (``OSError: could not get source code``).  A
    second install in the same process would also wrap the wrapper.  ``_BOUND["originals"]`` is
    exactly what the atomic swap kept, so putting it back is the inverse of ``_set_arm``.
    """
    global _TOGGLE_PATH, _TOGGLE_EVERY, _TOGGLE_TICK, _TOGGLE_ARM, _TOGGLE_SEEN
    global _TOGGLE_LAST, _TOGGLE_LAST_ERROR
    _STATE.update(installed=False, reason="not attempted", disabled=False,
                  transform="not attempted", anchors={})
    for key in _COUNTERS:
        _COUNTERS[key] = 0
    cls = _BOUND.get("cls")
    originals = _BOUND.get("originals") or {}
    if cls is not None and originals:
        for name, function in originals.items():
            try:
                setattr(cls, name, function)
            except Exception:  # noqa: BLE001 - a test helper must not raise
                pass
    _BOUND.clear()
    _TOGGLE_PATH = None
    _TOGGLE_EVERY = TOGGLE_POLL_DEFAULT
    _TOGGLE_TICK = 0
    _TOGGLE_ARM = "fused"
    _TOGGLE_SEEN = False
    _TOGGLE_LAST = ""
    _TOGGLE_LAST_ERROR = ""


__all__ = [
    "HIT_RATIO_MIN",
    "TOGGLE_POLL_DEFAULT",
    "configure_from_env",
    "health",
    "install",
    "metrics",
    "reset_state",
    "state",
    "toggle_state",
    "transform_gbsa_source",
    "transform_lightning_source",
]
