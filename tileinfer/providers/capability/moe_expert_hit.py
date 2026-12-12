"""``E_hit``: the number of **unique experts** one MoE router output hits - measurement only.

Why this number decides the MoE headroom
----------------------------------------
Decode is weight-bandwidth bound, and the biggest recoverable item is the MoE
``aclnnGroupedMatmulV5``: ``exposed 3.423 ms/step``, ``occupancy 4.104 ms/step``,
``%P_peak 0.53%``, bottleneck ``dma`` (``mte2_ratio 0.85``).  Its headroom cannot be written
down without one quantity: **how many distinct experts a decode step actually touches**.  The
grouped matmul reads ``E_hit x per_expert_bytes`` of weights, so

* small ``E_hit`` (say <= 48)  -> weights are a small read, the time is HBM-bound and the
  predicted time (``bytes / (1.22 TB/s x efficiency)``) gives an explicit headroom;
* ``E_hit`` near 256          -> every expert's weights are read once, i.e. the algorithm is
  already at its floor and there is nothing to recover.

The 20.6%-82% range the reports carried came from not having this count; the upper bound
(165%) was arithmetically impossible.  This module produces the missing number.

**This is a measurement mode, not a serving feature.**
-------------------------------------------------------
``hit_count`` calls ``torch.unique(...).numel()``, which forces a **device -> host
synchronisation** once per MoE call (once per layer per step, ~32 times per decode step at
Qwen4's geometry).  A synchronisation inside a decode step:

* serialises the device with the host, so the step's latency includes the count and the
  measurement perturbs exactly the quantity it is trying to explain;
* is **illegal inside a captured ACLGraph** (``Synchronous memory copy failed``), which is why
  the bridge wrapper skips counting while a stream is capturing and counts the skip instead.

Therefore: enable it for an **analysis run** (``--enforce-eager``, or a dedicated profiling
run), never in the same process as an A/B whose latency you intend to report.  The switch is
off by default and the bridge installs **no wrapper** when it is off, so the served path is
byte-for-byte the vendor path.

Layering: this file is L4 (``providers/``) and stays engine-free - torch only.  It declares
the env names and owns the counting/percentile arithmetic; ``tileinfer/bridge/moe_expert_hit.py``
owns installation at the vendor call site, the manifest line and the metrics block.

What is recorded per MoE call
-----------------------------
* ``tokens`` - the row count of ``topk_ids`` (1..32 for decode, more for prefill);
* ``top_k`` - the router's width;
* ``routed`` - ``tokens x top_k``, the number of routed slots;
* ``e_hit`` - the unique expert count (dropped ``-1`` slots excluded, for expert parallelism);
* ``e_hit / num_experts`` - the fraction of the expert table the call reads;
* a **histogram** of ``E_hit`` over calls (exact integer keys, one bucket per observed value);
* per-step p50 / p90 / max over the last :data:`MAX_SAMPLES` calls (a bounded ring, so a long
  prefill cannot grow the process).

``snapshot()`` returns ``{}`` unless the collector is enabled, so a disabled process publishes
no block at all rather than a block of zeros that could be mistaken for a measured run.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

import torch

__all__ = [
    "DEFAULT_NUM_EXPERTS",
    "DISABLE_ENV",
    "ENABLE_ENV",
    "MANIFEST_ENV",
    "MANIFEST_EVERY_ENV",
    "MAX_SAMPLES",
    "configure",
    "enabled",
    "hit_count",
    "observe",
    "percentile",
    "reset_for_tests",
    "snapshot",
]

#: The switch.  Unset (the default) means "install nothing, record nothing".
ENABLE_ENV = "TILEINFER_MOE_EXPERT_HIT"
#: Explicit "do not install", which wins over :data:`ENABLE_ENV` (the rollback arm).
DISABLE_ENV = "TILEINFER_DISABLE_MOE_EXPERT_HIT"
#: Print one JSON manifest line with the counters at exit (and periodically if asked).
MANIFEST_ENV = "TILEINFER_MOE_EXPERT_HIT_MANIFEST"
#: Write one manifest line every N recorded calls; ``0`` (default) = exit/SIGTERM only.
MANIFEST_EVERY_ENV = "TILEINFER_MOE_EXPERT_HIT_MANIFEST_EVERY"
#: Qwen4-35B-A3B's expert table size, used when the call site does not report one.
DEFAULT_NUM_EXPERTS = 256
#: Per-call samples kept for the percentile estimate.  The histogram is unbounded (one key per
#: distinct ``E_hit``) and exact; the ring only bounds the p50/p90 scratch.
MAX_SAMPLES = 4096

_TRUTHY = {"1", "true", "yes", "on"}

_ENABLED = False
_NUM_EXPERTS = DEFAULT_NUM_EXPERTS

_COUNTERS: Dict[str, int] = {
    "calls": 0,
    "tokens": 0,
    "routed": 0,
    "errors": 0,
}
_HIST: Dict[int, int] = {}
_SAMPLES: List[int] = []
_SAMPLE_HEAD = 0
_LAST = 0
_LAST_TOKENS = 0
_LAST_TOP_K = 0


def enabled() -> bool:
    """Whether the collector is armed.  The hot path reads this single bool."""
    return _ENABLED


def configure(value: bool) -> None:
    """Arm/disarm the collector.  The bridge calls this once at install time, so the trace
    surface never touches ``os.environ``."""
    global _ENABLED
    _ENABLED = bool(value)


def hit_count(topk_ids: Any) -> int:
    """Unique expert ids in one ``[tokens, top_k]`` router output.

    **One device -> host synchronisation** (``numel()`` after ``unique``): this is measurement
    mode, not a serving primitive.  ``-1`` slots (the expert-parallel "not on this rank"
    marker, and padded rows) are removed before counting because they route no expert; the
    mask is applied on the device, so it adds no second synchronisation.

    Returns ``0`` for an empty routing table (nothing was routed, so no expert weight is read).
    """
    if topk_ids is None or not torch.is_tensor(topk_ids):
        return 0
    flat = topk_ids.detach().reshape(-1)
    if flat.numel() == 0:
        return 0
    if flat.dtype != torch.int64:
        flat = flat.to(torch.int64)
    flat = flat[flat >= 0]
    if flat.numel() == 0:
        return 0
    # ``E_hit`` - the only fetch from the device in this whole module.
    return int(torch.unique(flat).numel())


def percentile(values: Iterable[int], q: float) -> int:
    """Nearest-rank percentile of integer samples (``q`` in ``0..100``).

    Nearest-rank, not interpolation: every input is an integer expert count, and an
    interpolated 11.6 would be a number that cannot occur.  ``values`` empty -> ``0``.
    """
    data = sorted(int(v) for v in values)
    if not data:
        return 0
    if q <= 0:
        return data[0]
    if q >= 100:
        return data[-1]
    rank = int(-(-q * len(data) // 100))  # ceil(q/100 * n), integer arithmetic
    return data[min(len(data) - 1, max(0, rank - 1))]


def _push_sample(value: int) -> None:
    global _SAMPLE_HEAD
    if len(_SAMPLES) < MAX_SAMPLES:
        _SAMPLES.append(value)
        return
    _SAMPLES[_SAMPLE_HEAD] = value
    _SAMPLE_HEAD = (_SAMPLE_HEAD + 1) % MAX_SAMPLES


def observe(topk_ids: Any, num_experts: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Count one MoE call and update the histogram/percentile window.

    Returns the per-call record, or ``None`` when the collector is disabled (then **nothing**
    is touched: no counter, no histogram, no tensor op) or when the input cannot be read (then
    ``errors`` is incremented and the caller's MoE call is unaffected).

    The call is cheap in Python (a handful of int updates) and expensive on the device (one
    synchronisation) - by design, and only when :data:`ENABLE_ENV` was set at install time.
    """
    global _LAST, _LAST_TOKENS, _LAST_TOP_K, _NUM_EXPERTS
    if not _ENABLED:
        return None
    if topk_ids is None or not torch.is_tensor(topk_ids) or topk_ids.dim() != 2:
        _COUNTERS["errors"] += 1
        return None
    try:
        tokens = int(topk_ids.shape[0])
        top_k = int(topk_ids.shape[1])
        total = tokens * top_k
        e_hit = hit_count(topk_ids)
        experts_total = (
            int(num_experts) if num_experts and int(num_experts) > 0 else DEFAULT_NUM_EXPERTS
        )
    except Exception:  # noqa: BLE001 - a measurement must never break the MoE call
        _COUNTERS["errors"] += 1
        return None

    _COUNTERS["calls"] += 1
    _COUNTERS["tokens"] += tokens
    _COUNTERS["routed"] += total
    _HIST[e_hit] = _HIST.get(e_hit, 0) + 1
    _push_sample(e_hit)
    _LAST = e_hit
    _LAST_TOKENS = tokens
    _LAST_TOP_K = top_k
    # The ratio is against the call site's own expert table (``global_num_experts`` under
    # expert parallelism), which is what the grouped matmul would read if every expert were hit.
    _NUM_EXPERTS = experts_total
    return {
        "tokens": tokens,
        "top_k": top_k,
        "routed": total,
        "e_hit": e_hit,
        "e_hit_ratio": round(e_hit / experts_total, 4) if experts_total else 0.0,
    }


def _histogram() -> Dict[str, int]:
    return {str(key): int(_HIST[key]) for key in sorted(_HIST)}


def snapshot() -> Dict[str, Any]:
    """A JSON-serialisable summary, or ``{}`` when the collector is disabled.

    ``sample_window`` says how many calls the percentiles were computed over, because a p90
    over 4 calls and a p90 over 4000 are different evidence and the field must make that
    difference visible.
    """
    if not _ENABLED:
        return {}
    num_experts = _NUM_EXPERTS
    samples = list(_SAMPLES)
    calls = _COUNTERS["calls"]
    ratio = (round(_LAST / num_experts, 4) if num_experts else 0.0)
    mean = round(sum(samples) / len(samples), 3) if samples else 0.0
    return {
        "mode": "moe-expert-hit",
        # The caveat travels with the numbers so a dump cannot be quoted as a perf result.
        "measurement_only": True,
        "device_syncs_per_call": 1,
        "num_experts": num_experts,
        "calls": calls,
        "steps": calls,  # M2 vocabulary: one MoE call == one (layer, step) observation
        "tokens": _COUNTERS["tokens"],
        "tokens_last": _LAST_TOKENS,
        "top_k": _LAST_TOP_K,
        "routed_slots": _COUNTERS["routed"],
        "e_hit": _LAST,
        "e_hit_ratio": ratio,
        "e_hit_mean": mean,
        "e_hit_p50": percentile(samples, 50),
        "e_hit_p90": percentile(samples, 90),
        "e_hit_max": max(samples) if samples else 0,
        "sample_window": len(samples),
        "sample_window_limit": MAX_SAMPLES,
        "histogram": _histogram(),
        "errors": _COUNTERS["errors"],
    }


def summary_line(stats: Optional[Dict[str, Any]] = None) -> str:
    """One short, single-line reason for the self-report (counts first, caveat last)."""
    data = snapshot() if stats is None else stats
    if not data:
        return "no calls recorded"
    return (
        f"measurement steps={data['steps']} p50={data['e_hit_p50']} "
        f"p90={data['e_hit_p90']} max={data['e_hit_max']} "
        f"e/{data['num_experts']}={data['e_hit_ratio']}"
    )


def reset_for_tests() -> None:
    """Forget everything, including the armed flag (the default state)."""
    global _ENABLED, _NUM_EXPERTS, _SAMPLE_HEAD, _LAST, _LAST_TOKENS, _LAST_TOP_K
    _ENABLED = False
    _NUM_EXPERTS = DEFAULT_NUM_EXPERTS
    _SAMPLE_HEAD = 0
    _LAST = 0
    _LAST_TOKENS = 0
    _LAST_TOP_K = 0
    _COUNTERS.update({"calls": 0, "tokens": 0, "routed": 0, "errors": 0})
    _HIST.clear()
    _SAMPLES.clear()
