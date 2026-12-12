"""Counters for the one thing that must not be inferred: did the graph actually run?

The acceptance criterion is "captures > 0 and steady-state fallbacks == 0".  Neither number
is visible in stock vLLM logs, so the bridge counts them at the only two places that know:
the dispatcher that maps a batch to a graph, and the capture entry point.

Design constraints:

* the hot path only increments integers - no logging, no allocation, no device sync;
* the counters are dumped to JSON at most every ``dump_every`` decode steps (a file write
  every 500 steps is noise), on ``SIGUSR1``, and at process exit, so an A/B run can read
  them without instrumenting a second time;
* a fallback is only counted for a *uniform decode* step whose allowed modes included a
  graph mode - a prefill over 32 tokens is outside the captured range by design, not a
  regression.
"""

from __future__ import annotations

import atexit
import json
import os
import signal
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class Counters:
    """Process-local graph counters.  Plain ints; safe to increment from one thread."""

    capture_calls: int = 0
    captured_graphs: int = 0
    capture_keys: Dict[str, int] = field(default_factory=dict)
    cudagraph_mode: str = ""
    capture_done: bool = False
    decode_calls: int = 0
    decode_graph_hits: int = 0
    decode_fallbacks: int = 0
    # Diagnostic only: a NONE dispatch after capture.  It is a fallback only when the
    # dispatcher also said this is a uniform decode with graph mode allowed.
    none_after_capture: int = 0
    attention_backend: str = ""
    plan_id: str = ""
    started_at: float = field(default_factory=time.time)
    last_dump: float = 0.0
    errors: int = 0

    def snapshot(self) -> Dict[str, Any]:
        return {
            "pid": os.getpid(),
            "plan_id": self.plan_id,
            "capture_calls": self.capture_calls,
            "captured_graphs": self.captured_graphs,
            "capture_keys": dict(self.capture_keys),
            "cudagraph_mode": self.cudagraph_mode,
            "capture_done": self.capture_done,
            "decode_calls": self.decode_calls,
            "decode_graph_hits": self.decode_graph_hits,
            "decode_fallbacks": self.decode_fallbacks,
            "none_after_capture": self.none_after_capture,
            "attention_backend": self.attention_backend,
            "errors": self.errors,
            "uptime_s": round(time.time() - self.started_at, 3),
            "hc_mix": _HC_MIX_PROVIDER() if _HC_MIX_PROVIDER is not None else {},
            "gbsa": _GBSA_PROVIDER() if _GBSA_PROVIDER is not None else {},
            "moe_down": _MOE_DOWN_PROVIDER() if _MOE_DOWN_PROVIDER is not None else {},
            #: The ``[G,2]`` sparse group-list arm.  Its own block, not folded into ``moe_down``:
            #: the two bridges patch different statements and can be on at the same time, so a
            #: shared slot would report one arm's counters under the other's name.
            "gmm_kv": _GMM_KV_PROVIDER() if _GMM_KV_PROVIDER is not None else {},
            "moe_init": _MOE_INIT_PROVIDER() if _MOE_INIT_PROVIDER is not None else {},
            "moe_finalize": _MOE_FINALIZE_PROVIDER() if _MOE_FINALIZE_PROVIDER is not None else {},
            "hc_combine": _HC_COMBINE_PROVIDER() if _HC_COMBINE_PROVIDER is not None else {},
            #: The third TileLang default flip.  It used to have **no block at all**, so
            #: "ACTIVE" was code-derived only; ``calls`` / ``tl_calls`` / ``tl_fired`` and the
            #: observed ``rows`` histogram are what make the claim artifact-level (P9).
            "step_prep": _STEP_PREP_PROVIDER() if _STEP_PREP_PROVIDER is not None else {},
            "cann_sig": _CANN_SIG_PROVIDER() if _CANN_SIG_PROVIDER is not None else {},
            "moe_expert_hit": (
                _MOE_EXPERT_HIT_PROVIDER() if _MOE_EXPERT_HIT_PROVIDER is not None else {}
            ),
            "moe_probe": _MOE_PROBE_PROVIDER() if _MOE_PROBE_PROVIDER is not None else {},
            "host_attr": _HOST_ATTR_PROVIDER() if _HOST_ATTR_PROVIDER is not None else {},
            "meta_fuse": _META_FUSE_PROVIDER() if _META_FUSE_PROVIDER is not None else {},
            "collectives": (
                _COLLECTIVE_PROVIDER() if _COLLECTIVE_PROVIDER is not None else {}
            ),
            #: The dead-zero A/B arm (element_kernel_waste).  Registered by the bridge in *both*
            #: arms so the dump always says which one ran; the counters inside are eager-only,
            #: and ``counter_scope`` in the block says so instead of leaving 0 to be read as
            #: "armed and fired nothing".
            "element_waste": (
                _ELEMENT_WASTE_PROVIDER() if _ELEMENT_WASTE_PROVIDER is not None else {}
            ),
            #: G2 (``TILEINFER_QWEN4_MOE_SLOT_CACHE``): the persistent compact expert cache's
            #: hit/miss account, per-layer hit distribution and the pre-registered gates.  The
            #: block carries ``slot_cache_calls`` / ``..._hits`` / ``..._misses`` /
            #: ``..._bytes_copied`` / ``..._capacity`` plus ``slot_cache_hit_min|median|max``, so
            #: the process gate ("per-layer hit median < 0.60 => stop") is checkable from a dump.
            #: Empty when the switch is off: an off arm publishes no column at all.
            "slot_cache": _SLOT_CACHE_PROVIDER() if _SLOT_CACHE_PROVIDER is not None else {},
            #: P1 (``TILEINFER_QWEN4_INDEXER_BYPASS``): the two launch eliminations of the
            #: sparse-selection chain.  ``calls`` / ``bypassed`` / ``skipped_reason`` is the
            #: contract; ``bypassed`` counts *steps where LI/prepare/pack did not launch*, and
            #: ``reason_hist`` says why the rest did not.  ``calls > 0 and bypassed == 0`` is the
            #: "switch on, nothing happened" failure this block exists to make visible (P9).
            "indexer_bypass": (
                _INDEXER_BYPASS_PROVIDER() if _INDEXER_BYPASS_PROVIDER is not None else {}
            ),
            #: P3 (``TILEINFER_QWEN4_COMPRESS_SKIP``): the compress launch dropped on steps that
            #: complete no compression group.  Separate block on purpose: it is a separate
            #: switch, a separate kernel and a separate reason to fail closed.
            "compress_skip": (
                _COMPRESS_SKIP_PROVIDER() if _COMPRESS_SKIP_PROVIDER is not None else {}
            ),
        }


COUNTERS = Counters()
#: Optional provider for the ``hc_mix`` block (set by the Qwen4 bridge).  Kept as a callable so
#: the snapshot always reflects the live bridge state instead of a copy that can go stale.
_HC_MIX_PROVIDER = None
#: Optional provider for the ``gbsa`` block (P2: compress / store replacement counters).
_GBSA_PROVIDER = None
#: Optional provider for the ``indexer_bypass`` block (P1).
_INDEXER_BYPASS_PROVIDER = None
#: Optional provider for the ``compress_skip`` block (P3).
_COMPRESS_SKIP_PROVIDER = None
#: Optional provider for the ``moe_down`` block (P3: decode-band down GMM replacement).
_MOE_DOWN_PROVIDER = None
_GMM_KV_PROVIDER = None
#: Optional provider for the ``moe_init`` block (P4i: decode-band ``MoeInitRoutingV3``).
_MOE_INIT_PROVIDER = None
#: Optional provider for the ``moe_finalize`` block (P4f: decode-band ``MoeFinalizeRoutingV2``).
_MOE_FINALIZE_PROVIDER = None
#: Optional provider for the ``hc_combine`` block (P7: final-injection write-back replacement).
_HC_COMBINE_PROVIDER = None
#: Optional provider for the ``step_prep`` block (``step.prep.qsa``: visible/counts +
#: metadata).  It publishes the TileLang decision *and* launch counters plus the observed
#: row histogram; before this block existed the third default flip had no dump column.
_STEP_PREP_PROVIDER = None
#: Optional provider for the ``cann_sig`` block (CANN op signature compat hook).
_CANN_SIG_PROVIDER = None
#: Optional provider for the ``moe_expert_hit`` block (E_hit routing census, measurement only).
_MOE_EXPERT_HIT_PROVIDER = None
#: Optional provider for the ``moe_probe`` block (which MoE entry point is actually used).
_MOE_PROBE_PROVIDER = None
#: Optional provider for the ``host_attr`` block (host-function attribution of one step in N).
#: It never publishes anything by default: an off probe leaves no column in the dump.
_HOST_ATTR_PROVIDER = None
#: Optional provider for the ``element_waste`` block (the two dead zero-fills of the c=1 decode
#: step: per-site decisions + eager-only counters).  The bridge registers it in **both** arms, so
#: a reader can always tell "arm was off" from "block was never wired"; ``uninstall`` clears it.
_ELEMENT_WASTE_PROVIDER = None
#: Optional provider for the ``meta_fuse`` block (Qwen4 per-step dedup move: calls / hits /
#: dupes_skipped / fallbacks / installed_where).  Like ``host_attr``, an off seam publishes
#: nothing: a zero-filled column cannot be told apart from "installed and measured nothing".
_META_FUSE_PROVIDER = None
#: Optional provider for the ``collectives`` block (application-side all_reduce census:
#: calls / bytes / (shape, dtype, group) histogram / per-capture-session counts).  ``None``
#: when ``TILEINFER_COLLECTIVE_COUNT`` is unset, so an off probe leaves no column behind.
_COLLECTIVE_PROVIDER = None
#: Optional provider for the ``slot_cache`` block (G2: per-layer LRU hits/misses, bytes copied,
#: capacity and the per-layer hit distribution).  ``None`` when the switch is off, so a normal run
#: publishes no column and the byte-identical default path stays byte-identical.
_SLOT_CACHE_PROVIDER = None
#: Callables run once when graph capture completes.  G2 registers :func:`freeze` here so the layer
#: set is sealed at capture time: a cache created *after* capture would be an allocation inside a
#: captured graph, so it is counted (``slot_cache_late_layers``) instead of silently appearing.
_ON_CAPTURE: list = []
_LOCK = threading.Lock()
_PATH: Optional[str] = None
_DUMP_EVERY = 500
_HOOKED = False


def configure(path: Optional[str], dump_every: int = 500) -> None:
    global _PATH, _DUMP_EVERY
    _PATH = path
    _DUMP_EVERY = max(0, int(dump_every))
    if path:
        _install_hooks()


def path() -> Optional[str]:
    return _PATH


def dump(force: bool = False) -> Optional[str]:
    """Write a snapshot atomically.  Never raises: counters must not break serving.

    The API-server process installs the bridge too, but never captures a graph.  Without this
    guard its ``atexit`` dump overwrites the EngineCore's counters with zeros - which is
    exactly the "capture=0" false negative the acceptance report must not contain.  An
    explicit ``SIGUSR1`` (``force=True``) always writes, even from an idle process.
    """
    target = _PATH
    if not target:
        return None
    if not force and COUNTERS.capture_calls == 0 and COUNTERS.decode_calls == 0:
        return None
    try:
        snapshot = COUNTERS.snapshot()
        tmp = f"{target}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(snapshot, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        os.replace(tmp, target)
        COUNTERS.last_dump = time.time()
        return target
    except Exception:
        COUNTERS.errors += 1
        return None


def maybe_dump() -> None:
    if _DUMP_EVERY and COUNTERS.decode_calls and COUNTERS.decode_calls % _DUMP_EVERY == 0:
        dump()


def reset() -> None:
    """Test helper: clear counters without touching hooks."""
    fresh = Counters(plan_id=COUNTERS.plan_id)
    COUNTERS.__dict__.update(fresh.__dict__)


def _install_hooks() -> None:
    global _HOOKED
    if _HOOKED:
        return
    _HOOKED = True
    atexit.register(dump)

    def _on_usr1(_signum: int, _frame: Any) -> None:  # pragma: no cover - signal path
        dump(force=True)

    try:
        signal.signal(signal.SIGUSR1, _on_usr1)
    except Exception:
        pass


def record_hc_mix(provider) -> None:
    """Publish the Qwen4 ``HC.mix`` view (mode / probe_status / counters) in every dump."""
    global _HC_MIX_PROVIDER
    _HC_MIX_PROVIDER = provider


def record_gbsa(provider) -> None:
    """Publish the P2 GBSA view (compress/store replacement counters) in every dump."""
    global _GBSA_PROVIDER
    _GBSA_PROVIDER = provider


def record_moe_down(provider) -> None:
    """Publish the P3 view (down-GMM replacement counters) in every dump."""
    global _MOE_DOWN_PROVIDER
    _MOE_DOWN_PROVIDER = provider


def record_gmm_kv(provider) -> None:
    """Publish the sparse group-list view (``[G,2]`` arm counters) in every dump."""
    global _GMM_KV_PROVIDER
    _GMM_KV_PROVIDER = provider


def record_moe_init(provider) -> None:
    """Publish the P4i view (init-routing replacement counters) in every dump."""
    global _MOE_INIT_PROVIDER
    _MOE_INIT_PROVIDER = provider


def record_moe_finalize(provider) -> None:
    """Publish the P4f view (finalize/unpermute replacement counters) in every dump."""
    global _MOE_FINALIZE_PROVIDER
    _MOE_FINALIZE_PROVIDER = provider


def record_element_waste(provider) -> None:
    """Publish the dead-zero A/B arm's per-site decisions and counters in every dump."""
    global _ELEMENT_WASTE_PROVIDER
    _ELEMENT_WASTE_PROVIDER = provider


def record_hc_combine(provider) -> None:
    """Publish the P7 view (``HC.combine`` replacement counters + install verdict) in every dump."""
    global _HC_COMBINE_PROVIDER
    _HC_COMBINE_PROVIDER = provider


def record_cann_sig(provider) -> None:
    """Publish the CANN signature-adapter view (installed / padded / trimmed / passthrough)."""
    global _CANN_SIG_PROVIDER
    _CANN_SIG_PROVIDER = provider


def record_attention_backend(backend: str) -> None:
    COUNTERS.attention_backend = backend


def record_capture(keys: Dict[str, int], mode: str) -> None:
    COUNTERS.capture_keys = dict(keys)
    COUNTERS.cudagraph_mode = mode


def record_capture_done(graphs: int) -> None:
    COUNTERS.capture_calls += 1
    if graphs > 0:
        COUNTERS.captured_graphs = graphs
    COUNTERS.capture_done = True
    dump()


def record_dispatch(uniform_decode: bool, mode: str, graph_allowed: bool) -> None:
    """Count one dispatcher decision after capture.

    A non-``NONE`` mode is an observable graph replay: count it even when the vendor did
    not set ``uniform_decode``.  Ascend's runner can report a graph replay while its
    ``uniform_decode`` flag is false; requiring the flag made the old counter stay at zero
    on exactly the path we need to prove.  A *fallback* is still the stricter event:
    ``NONE`` + uniform decode + graph mode allowed.
    """
    # Only steady state counts: before capture completes, `NONE` is expected and must not be
    # reported as a fallback.
    if not COUNTERS.capture_done:
        return
    if mode == "NONE":
        if not graph_allowed:
            return
        COUNTERS.none_after_capture += 1
        if uniform_decode:
            COUNTERS.decode_calls += 1
            COUNTERS.decode_fallbacks += 1
        return
    COUNTERS.decode_calls += 1
    COUNTERS.decode_graph_hits += 1
    maybe_dump()

def record_step_prep(provider) -> None:
    """Publish the ``step.prep.qsa`` view (counters + TileLang decision/launch counts).

    Registered by ``bridge/qwen4_step_prep.install()``.  The block carries ``calls`` /
    ``tl_calls`` / ``tl_fired`` and the observed ``rows`` histogram (``rows_min`` /
    ``rows_max`` / ``rows_hist``), so a dump can answer "did the default flip actually fire at
    c=1 / c=8 / c=16" for the one carrier that has no provider-level metrics dump of its own.
    """
    global _STEP_PREP_PROVIDER
    _STEP_PREP_PROVIDER = provider


def register_indexer_bypass(provider) -> None:
    """Publish the ``indexer_bypass`` view (P1: selection-is-the-whole-set launch skips).

    Registered by ``bridge/qwen4_indexer_bypass.install()`` in both arms, so an off arm still
    shows whether the switch was requested, and ``skipped_reason`` can distinguish "off" from
    "on but the gate never certified a step".
    """
    global _INDEXER_BYPASS_PROVIDER
    _INDEXER_BYPASS_PROVIDER = provider


def register_compress_skip(provider) -> None:
    """Publish the ``compress_skip`` view (P3: no-compression-group launch skips)."""
    global _COMPRESS_SKIP_PROVIDER
    _COMPRESS_SKIP_PROVIDER = provider


def record_moe_expert_hit(provider) -> None:
    """Publish the ``E_hit`` routing census (measurement only: it syncs the device per call)."""
    global _MOE_EXPERT_HIT_PROVIDER
    _MOE_EXPERT_HIT_PROVIDER = provider


def record_moe_probe(provider) -> None:
    """Publish the MoE entry-point probe (counts only: no tensor read, no device sync)."""
    global _MOE_PROBE_PROVIDER
    _MOE_PROBE_PROVIDER = provider


def record_host_attr(provider) -> None:
    """Publish the host-attribution probe (cProfile ranking; no tensor read, no device sync).

    ``None`` removes the block entirely: a probe that was never armed must not leave a
    zero-filled column behind, because a reader cannot tell "installed and measured nothing"
    from "not installed" once it is there.
    """
    global _HOST_ATTR_PROVIDER
    _HOST_ATTR_PROVIDER = provider


def record_meta_fuse(provider) -> None:
    """Publish the Qwen4 meta-fuse seam (A0: per-step dedup moved ahead of the integer chain).

    The block carries the four fields design §7.3 makes mandatory — ``installed``, ``hits``,
    ``dupes_skipped`` and ``installed_where`` — plus the health verdict, so a dump alone can
    answer "did it install, and did it ever hit".  ``None`` removes the block: a seam that was
    never asked for must not leave a zero-filled column that reads as a measured zero.
    """
    global _META_FUSE_PROVIDER
    _META_FUSE_PROVIDER = provider


def record_collectives(provider) -> None:
    """Publish the application-side collective census (calls / bytes / histogram / sessions).

    ``None`` removes the block: an armed counter that wrapped nothing must not look like a
    measured zero, and a normal run must be byte-identical to one without this module.
    """
    global _COLLECTIVE_PROVIDER
    _COLLECTIVE_PROVIDER = provider


