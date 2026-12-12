#!/usr/bin/env python3
"""Turn an ``E_hit`` census into a grouped-matmul headroom verdict.

Why this file exists
--------------------
The MoE ``aclnnGroupedMatmulV5`` is the largest recoverable item on the decode critical path
(``exposed 3.423 ms/step``, ``occupancy 4.104 ms/step``, ``%P_peak 0.53%``, bottleneck ``dma``),
but its headroom could not be written down: the one missing quantity was **how many distinct
experts a step actually reads** (256 choose 8, 1..32 tokens).  Without it the reported range was
20.6%-82%, and the 165% upper bound was arithmetically impossible.

This tool closes that loop.  Given

* the ``E_hit`` histogram collected by ``TILEINFER_MOE_EXPERT_HIT=1`` (see
  ``tileinfer/providers/capability/moe_expert_hit.py`` and ``docs/notes/moe-expert-hit.md``),
* one expert's weight bytes from the model config
  (``hidden x moe_intermediate x 2`` for gate/up + ``hidden x moe_intermediate`` for down,
  ``x dtype bytes``; Qwen4-35B-A3B: 2048 x 512 x 3 x 2 B = 6,291,456 B),
* the measured ``GroupedMatmulV5`` exposed and occupancy,

it computes::

    predicted_bytes = E_hit x per_expert_bytes
    predicted_ms    = predicted_bytes / (1.22 TB/s x efficiency)
    headroom_ms     = measured_exposed_ms - predicted_ms

and classifies the result in three bands:

============================  =====================================================
``E_hit <= 48``               **worth doing** - the weight read is small; the measured
                              time is not at the bandwidth floor, so there is headroom
``48 < E_hit <= 128``         **marginal** - less than half the table is read; measure
                              again before committing
``E_hit > 128``               **not worth** - most of the table is read every step and
                              the operator is already near its algorithmic floor
============================  =====================================================

The verdict is evaluated at p50, p90 and max; the **headline uses p90** because a larger
``E_hit`` predicts a larger read and therefore a smaller headroom - p90 is the conservative
claim.  ``--e-hit`` can carry explicit per-step samples instead of a histogram.

Caveat on the measurement
-------------------------
The collector forces one device -> host synchronisation per MoE call.  Its numbers describe
*routing*, and a latency measured with the switch on is **not** a performance result.  Pass the
``exposed``/``occupied`` numbers from a normal (switch-off) profiled run, and the histogram from
a separate census run.

Example
-------
::

    tools/moe_headroom.py --histogram /tmp/e_hit.json --exposed-ms 3.423 --occupied-ms 4.104
    tools/moe_headroom.py --e-hit 8 8 9 12 16 --exposed-ms 3.423 --occupied-ms 4.104 --json
    tools/moe_headroom.py --selftest
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: Weight bytes per element for the dtypes a Qwen-class checkpoint is shipped in.
DTYPE_BYTES: Dict[str, float] = {
    "bf16": 2.0,
    "bfloat16": 2.0,
    "fp16": 2.0,
    "float16": 2.0,
    "fp32": 4.0,
    "float32": 4.0,
    "fp8": 1.0,
    "int8": 1.0,
}

#: Three-band thresholds on ``E_hit`` (expert count, not a fraction of the table).
WORTH_MAX_E_HIT = 48
EDGE_MAX_E_HIT = 128

#: Ascend 950PR HBM: 1.22 TB/s.  ``efficiency`` is the fraction of it a real grouped matmul
#: reaches; 0.85 is the default, and the value used must be printed with the result.
DEFAULT_BANDWIDTH_TBPS = 1.22
DEFAULT_EFFICIENCY = 0.85

VERDICT_WORTH = "worth"
VERDICT_MARGINAL = "marginal"
VERDICT_NOT_WORTH = "not-worth"

_MEASUREMENT_NOTE = (
    "E_hit census is measurement-only (1 device sync per MoE call); pass exposed/occupied "
    "from a switch-off profiled run"
)


# ------------------------------------------------------------------------------------- arithmetic
def dtype_bytes(dtype: str) -> float:
    """Bytes per element for ``dtype``; raises on an unknown spelling rather than guessing."""
    key = str(dtype).strip().lower()
    if key not in DTYPE_BYTES:
        raise ValueError(f"unknown dtype {dtype!r}; known: {sorted(DTYPE_BYTES)}")
    return DTYPE_BYTES[key]


def per_expert_bytes(hidden: int, moe_intermediate: int, bytes_per_element: float) -> int:
    """One routed expert's weight bytes: gate/up (2 matrices) + down (1), no scales/bias.

    At Qwen4-35B-A3B's config (``hidden=2048``, ``moe_intermediate=512``, bf16) this is
    ``2048*512*3*2 = 6,291,456`` bytes = 6 MiB.  The dense shared expert is *not* included:
    it is read by every token and is not part of the routed grouped matmul.
    """
    for name, value in (("hidden", hidden), ("moe_intermediate", moe_intermediate)):
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    if bytes_per_element < 0:
        raise ValueError("bytes_per_element must be non-negative")
    return int(round(hidden * moe_intermediate * 3 * float(bytes_per_element)))


def config_moe_geometry(config: Mapping[str, Any]) -> Dict[str, Any]:
    """``(hidden, moe_intermediate, dtype)`` from a checkpoint ``config.json`` mapping.

    Qwen4 nests the text model under ``text_config``; a flat config is accepted too.  Missing
    keys stay ``None`` so the caller can fall back to an explicit CLI value or the documented
    default instead of silently using 0.
    """
    node: Mapping[str, Any] = config
    text = config.get("text_config")
    if isinstance(text, Mapping):
        node = text
    dtype = node.get("dtype") or node.get("torch_dtype") or config.get("torch_dtype")
    hidden = node.get("hidden_size")
    inter = node.get("moe_intermediate_size") or node.get("intermediate_size")
    return {
        "hidden_size": int(hidden) if isinstance(hidden, int) and hidden > 0 else None,
        "moe_intermediate_size": int(inter) if isinstance(inter, int) and inter > 0 else None,
        "dtype": str(dtype) if isinstance(dtype, str) else None,
    }


def load_config_geometry(path: str) -> Dict[str, Any]:
    """Read ``path`` as JSON and return :func:`config_moe_geometry` of it."""
    with open(path, encoding="utf-8") as fh:
        return config_moe_geometry(json.load(fh))


def predicted_ms(
    e_hit: int,
    expert_bytes: int,
    bandwidth_tbps: float = DEFAULT_BANDWIDTH_TBPS,
    efficiency: float = DEFAULT_EFFICIENCY,
    moe_layers: int = 1,
) -> float:
    """``E_hit x bytes / (bandwidth x efficiency)``, in ms (``moe_layers`` per-step multiplier).

    ``bandwidth_tbps`` is in TB/s (10^12 B/s), so ``1.22`` is 1.22e12 B/s.  ``moe_layers``
    exists because the measured ``exposed`` is a **per-step** number summed over every MoE layer
    while this formula is per call; the default is 1 (the literal formula), and a per-step
    comparison must pass the layer count explicitly instead of hiding a multiplier.
    """
    if e_hit < 0:
        raise ValueError(f"e_hit must be non-negative, got {e_hit}")
    if bandwidth_tbps <= 0:
        raise ValueError("bandwidth_tbps must be positive")
    if not 0.0 < efficiency <= 1.0:
        raise ValueError("efficiency must be in (0, 1]")
    if moe_layers < 1:
        raise ValueError("moe_layers must be >= 1")
    total_bytes = int(e_hit) * int(expert_bytes) * int(moe_layers)
    return total_bytes / (float(bandwidth_tbps) * 1e12 * float(efficiency)) * 1e3


def verdict(e_hit: int) -> str:
    """The three-band decision for one ``E_hit`` (boundaries are inclusive on the lower band)."""
    if e_hit <= WORTH_MAX_E_HIT:
        return VERDICT_WORTH
    if e_hit <= EDGE_MAX_E_HIT:
        return VERDICT_MARGINAL
    return VERDICT_NOT_WORTH


def evaluate(
    e_hit: int,
    expert_bytes: int,
    measured_exposed_ms: float,
    measured_occupied_ms: Optional[float] = None,
    *,
    bandwidth_tbps: float = DEFAULT_BANDWIDTH_TBPS,
    efficiency: float = DEFAULT_EFFICIENCY,
    moe_layers: int = 1,
) -> Dict[str, Any]:
    """One row: bytes, predicted ms, measured/predicted ratio, headroom and the verdict.

    ``ratio`` is ``None`` when nothing was predicted (``predicted_ms == 0``: ``E_hit == 0`` or
    a zero-byte expert).  That is *not* an error - a zero read cannot be divided by - and it is
    reported as ``null`` so a JSON consumer does not receive an infinity.
    """
    bytes_ = int(e_hit) * int(expert_bytes) * int(moe_layers)
    pred = predicted_ms(e_hit, expert_bytes, bandwidth_tbps, efficiency, moe_layers)
    ratio = None if pred <= 0 else round(float(measured_exposed_ms) / pred, 3)
    headroom = None if measured_exposed_ms is None else round(
        float(measured_exposed_ms) - pred, 6
    )
    return {
        "e_hit": int(e_hit),
        "e_hit_fraction": None,
        "per_expert_bytes": int(expert_bytes),
        "moe_layers": int(moe_layers),
        "predicted_bytes": bytes_,
        "predicted_ms": round(pred, 6),
        "measured_exposed_ms": measured_exposed_ms,
        "measured_occupied_ms": measured_occupied_ms,
        "measured_over_predicted": ratio,
        "headroom_ms": headroom,
        "verdict": verdict(int(e_hit)),
    }


# ------------------------------------------------------------------------------------- histogram
def histogram_from_samples(samples: Iterable[int]) -> Dict[int, int]:
    hist: Dict[int, int] = {}
    for value in samples:
        e = int(value)
        if e < 0:
            raise ValueError(f"E_hit sample must be non-negative, got {e}")
        hist[e] = hist.get(e, 0) + 1
    return hist


def weighted_percentile(hist: Mapping[int, int], q: float) -> int:
    """Nearest-rank percentile of a **histogram** without expanding it.

    Same definition as ``tileinfer.providers.capability.moe_expert_hit.percentile``: rank
    ``ceil(q/100 * n)`` over the sorted samples, 1-based.  Empty histogram -> 0.
    """
    total = int(sum(int(v) for v in hist.values()))
    if total <= 0:
        return 0
    keys = sorted(int(k) for k in hist)
    if q <= 0:
        return keys[0]
    if q >= 100:
        return keys[-1]
    rank = int(-(-q * total // 100))  # ceil without float error
    seen = 0
    for key in keys:
        seen += int(hist[key])
        if seen >= rank:
            return key
    return keys[-1]


def histogram_stats(hist: Mapping[int, int]) -> Dict[str, Any]:
    total = int(sum(int(v) for v in hist.values()))
    mean = (sum(int(k) * int(v) for k, v in hist.items()) / total) if total else 0.0
    return {
        "calls": total,
        "e_hit_p50": weighted_percentile(hist, 50),
        "e_hit_p90": weighted_percentile(hist, 90),
        "e_hit_max": max((int(k) for k in hist), default=0),
        "e_hit_mean": round(mean, 3),
        "histogram": {str(k): int(hist[k]) for k in sorted(hist)},
    }


def parse_histogram(payload: Any) -> Dict[int, int]:
    """Accept the shapes the collector actually emits, and refuse anything else loudly.

    Supported (all reduce to ``{e_hit: calls}``):

    * a bare histogram ``{"8": 12, "16": 3}``;
    * ``{"histogram": {...}}`` (``snapshot()``);
    * ``{"stats": {"histogram": {...}}}`` (``TILEINFER_MOE_EXPERT_HIT_MANIFEST`` payload);
    * ``{"moe_expert_hit": {"histogram": {...}}}`` (metrics dump);
    * a list of per-step integers (``[8, 8, 12, ...]``).
    """
    node = payload
    if isinstance(node, Mapping):
        for key in ("moe_expert_hit", "stats", "install"):
            inner = node.get(key)
            if isinstance(inner, Mapping) and "histogram" in inner:
                node = inner
                break
        if isinstance(node, Mapping) and "histogram" in node:
            node = node["histogram"]
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes, bytearray)):
        return histogram_from_samples(node)
    if isinstance(node, Mapping):
        hist: Dict[int, int] = {}
        for key, count in node.items():
            e = int(key)
            n = int(count)
            if e < 0 or n < 0:
                raise ValueError(f"histogram entries must be non-negative, got {key!r}: {count!r}")
            if n:
                hist[e] = hist.get(e, 0) + n
        return hist
    raise ValueError(
        "histogram must be a JSON object {E_hit: calls}, a list of E_hit samples, or one of "
        "the collector payloads (snapshot/manifest/metrics)"
    )


# -------------------------------------------------------------------------------------- report
def build_report(
    hist: Mapping[int, int],
    expert_bytes: int,
    measured_exposed_ms: float,
    measured_occupied_ms: Optional[float] = None,
    *,
    bandwidth_tbps: float = DEFAULT_BANDWIDTH_TBPS,
    efficiency: float = DEFAULT_EFFICIENCY,
    moe_layers: int = 1,
    num_experts: int = 256,
    geometry: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    stats = histogram_stats(hist)
    rows = {}
    for label, e_hit in (
        ("p50", stats["e_hit_p50"]),
        ("p90", stats["e_hit_p90"]),
        ("max", stats["e_hit_max"]),
    ):
        row = evaluate(
            e_hit, expert_bytes, measured_exposed_ms, measured_occupied_ms,
            bandwidth_tbps=bandwidth_tbps, efficiency=efficiency, moe_layers=moe_layers,
        )
        row["e_hit_fraction"] = round(e_hit / num_experts, 4) if num_experts > 0 else None
        rows[label] = row
    headline = rows["p90"]
    return {
        "tool": "moe_headroom",
        "inputs": {
            "per_expert_bytes": int(expert_bytes),
            "geometry": dict(geometry) if geometry else {
                "hidden": None, "moe_intermediate": None, "dtype": None,
            },
            "bandwidth_tbps": bandwidth_tbps,
            "efficiency": efficiency,
            "moe_layers": int(moe_layers),
            "num_experts": int(num_experts),
            "measured_exposed_ms": measured_exposed_ms,
            "measured_occupied_ms": measured_occupied_ms,
        },
        "stats": stats,
        "rows": rows,
        "headline": {
            "basis": "p90",
            "e_hit": headline["e_hit"],
            "verdict": headline["verdict"],
            "headroom_ms": headline["headroom_ms"],
            "predicted_ms": headline["predicted_ms"],
        },
        "thresholds": {"worth_max_e_hit": WORTH_MAX_E_HIT,
                       "marginal_max_e_hit": EDGE_MAX_E_HIT},
        "note": _MEASUREMENT_NOTE,
    }


def _gb(value: float) -> str:
    if value >= 1024 ** 3:
        return f"{value / (1024 ** 3):.3f} GiB"
    return f"{value / (1024 ** 2):.3f} MiB"


def format_report(report: Mapping[str, Any]) -> str:
    inputs = report["inputs"]
    stats = report["stats"]
    geom = inputs["geometry"]
    lines = ["MoE grouped-matmul headroom (E_hit census -> predicted bytes)"]
    if geom.get("hidden") is not None:
        lines.append(
            f"  geometry hidden={geom['hidden']} moe_intermediate={geom['moe_intermediate']}"
            f" dtype={geom['dtype']}"
        )
    lines += [
        f"  per_expert_bytes = {inputs['per_expert_bytes']:,} B ({_gb(inputs['per_expert_bytes'])})"
        f"   bandwidth = {inputs['bandwidth_tbps']} TB/s x {inputs['efficiency']}"
        f"   moe_layers = {inputs['moe_layers']}",
        f"  measured     exposed = {inputs['measured_exposed_ms']:.3f} ms"
        + (
            f"   occupied = {inputs['measured_occupied_ms']:.3f} ms"
            if inputs["measured_occupied_ms"] is not None
            else ""
        ),
        f"  E_hit        calls={stats['calls']} p50={stats['e_hit_p50']} "
        f"p90={stats['e_hit_p90']} max={stats['e_hit_max']} mean={stats['e_hit_mean']}",
        "",
        f"  {'basis':<6}{'E_hit':>7}{'bytes':>16}{'predicted_ms':>15}"
        f"{'measured/pred':>15}{'headroom_ms':>13}  verdict",
    ]
    for label in ("p50", "p90", "max"):
        row = report["rows"][label]
        ratio = (
            "n/a" if row["measured_over_predicted"] is None
            else f"{row['measured_over_predicted']:.2f}x"
        )
        head = "n/a" if row["headroom_ms"] is None else f"{row['headroom_ms']:.3f}"
        lines.append(
            f"  {label:<6}{row['e_hit']:>7}{row['predicted_bytes']:>16,}"
            f"{row['predicted_ms']:>15.4f}{ratio:>15}{head:>13}  {row['verdict']}"
        )
    head = report["headline"]
    lines += [
        "",
        f"  headline (p90): {head['verdict'].upper()}  headroom = {head['headroom_ms']} ms"
        f"  (E_hit={head['e_hit']} -> predicted {head['predicted_ms']:.4f} ms)",
        f"  thresholds: E_hit <= {WORTH_MAX_E_HIT} worth | <= {EDGE_MAX_E_HIT} marginal |"
        f" > {EDGE_MAX_E_HIT} not worth",
        f"  NOTE: {report['note']}",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------------------------- selftest
def _selftest() -> int:
    """Verify the byte arithmetic and all three bands, including the edges asked for."""
    checks: List[Tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append((name, bool(ok), detail))

    # --- byte arithmetic (Qwen4-35B-A3B bf16) -------------------------------------------------
    one = per_expert_bytes(2048, 512, dtype_bytes("bf16"))
    check("per_expert_bytes == 3*hidden*inter*2", one == 3 * 2048 * 512 * 2, f"got {one}")
    check("per_expert_bytes == 6291456", one == 6_291_456, f"got {one}")
    check("dtype fp32 doubles bf16",
          per_expert_bytes(2048, 512, dtype_bytes("fp32")) == 2 * one)
    check("dtype fp8 halves bf16",
          per_expert_bytes(2048, 512, dtype_bytes("fp8")) == one // 2)
    try:
        dtype_bytes("bogus")
        check("unknown dtype is refused", False)
    except ValueError:
        check("unknown dtype is refused", True)

    # --- predicted_ms formula, literal -------------------------------------------------------
    e48 = 48
    expect = (e48 * one) / (1.22e12 * 0.85) * 1e3
    got = predicted_ms(e48, one, 1.22, 0.85, 1)
    check("predicted_ms formula", math.isclose(got, expect, rel_tol=1e-12), f"{got} vs {expect}")
    check("predicted_ms linear in E_hit",
          math.isclose(predicted_ms(96, one), 2 * predicted_ms(48, one), rel_tol=1e-12))
    check("moe_layers multiplies the bytes",
          math.isclose(predicted_ms(48, one, moe_layers=32),
                       32 * predicted_ms(48, one), rel_tol=1e-12))

    # --- three bands, both sides of both boundaries ------------------------------------------
    bands = {
        0: VERDICT_WORTH, 1: VERDICT_WORTH, 48: VERDICT_WORTH,
        49: VERDICT_MARGINAL, 100: VERDICT_MARGINAL, 128: VERDICT_MARGINAL,
        129: VERDICT_NOT_WORTH, 256: VERDICT_NOT_WORTH,
    }
    for e, expected in bands.items():
        check(f"verdict({e}) == {expected}", verdict(e) == expected, f"got {verdict(e)}")

    # --- boundary: E_hit = 0 (nothing routed -> zero bytes, all exposure is headroom) --------
    zero = evaluate(0, one, 3.423, 4.104)
    check("E_hit=0 -> 0 bytes", zero["predicted_bytes"] == 0)
    check("E_hit=0 -> 0 ms", zero["predicted_ms"] == 0.0)
    check("E_hit=0 -> headroom == measured", zero["headroom_ms"] == 3.423)
    check("E_hit=0 -> ratio null", zero["measured_over_predicted"] is None)
    check("E_hit=0 -> worth", zero["verdict"] == VERDICT_WORTH)

    # --- boundary: E_hit = 256 (whole table -> no headroom) ----------------------------------
    full = evaluate(256, one, 3.423, 4.104)
    check("E_hit=256 -> 256 experts of bytes", full["predicted_bytes"] == 256 * one)
    check("E_hit=256 -> not worth", full["verdict"] == VERDICT_NOT_WORTH)
    # Negative headroom is a *comparison* property, not a tier property: it must appear when
    # the measured time is below the whole-table prediction (the "already at the floor" case).
    below = evaluate(256, one, 1.0, 4.104)
    check("measured < predicted -> negative headroom",
          below["headroom_ms"] < 0, f"headroom {below['headroom_ms']}")

    # --- boundary: per_expert_bytes = 0 (no division by zero, no crash) ----------------------
    empty = evaluate(64, 0, 3.423, 4.104)
    check("per_expert_bytes=0 -> 0 bytes", empty["predicted_bytes"] == 0)
    check("per_expert_bytes=0 -> 0 ms", empty["predicted_ms"] == 0.0)
    check("per_expert_bytes=0 -> ratio null", empty["measured_over_predicted"] is None)
    check("per_expert_bytes=0 -> headroom == measured", empty["headroom_ms"] == 3.423)
    check("per_expert_bytes=0 -> band still from E_hit",
          empty["verdict"] == VERDICT_MARGINAL, f"got {empty['verdict']}")
    try:
        predicted_ms(8, one, efficiency=0.0)
        check("efficiency 0 is refused", False)
    except ValueError:
        check("efficiency 0 is refused", True)

    # --- config geometry (Qwen4 nests the text model under ``text_config``) --------------------
    geom = config_moe_geometry({"text_config": {"hidden_size": 2048, "moe_intermediate_size": 512,
                                                "dtype": "bfloat16"}})
    check("config text_config geometry", geom == {"hidden_size": 2048,
                                                  "moe_intermediate_size": 512,
                                                  "dtype": "bfloat16"}, f"got {geom}")
    flat = config_moe_geometry({"hidden_size": 1024, "moe_intermediate_size": 256,
                                "torch_dtype": "float16"})
    check("config flat geometry", flat["hidden_size"] == 1024 and flat["dtype"] == "float16")
    empty = config_moe_geometry({})
    check("config missing keys stay None",
          empty == {"hidden_size": None, "moe_intermediate_size": None, "dtype": None})

    # --- histogram parsing + weighted percentiles --------------------------------------------
    hist = parse_histogram({"histogram": {"8": 3, "16": 1}})
    check("parse snapshot payload", hist == {8: 3, 16: 1}, f"got {hist}")
    stats = histogram_stats(hist)
    check("histogram p50", stats["e_hit_p50"] == 8, f"got {stats['e_hit_p50']}")
    check("histogram p90", stats["e_hit_p90"] == 16, f"got {stats['e_hit_p90']}")
    check("histogram max", stats["e_hit_max"] == 16)
    check("histogram calls", stats["calls"] == 4)
    nested = parse_histogram(
        {"stats": {"histogram": {"12": 2}}, "counters": {"calls": 2}}
    )
    check("parse manifest payload", nested == {12: 2}, f"got {nested}")
    samples = parse_histogram([8, 8, 12, 16])
    check("parse sample list", samples == {8: 2, 12: 1, 16: 1}, f"got {samples}")
    check("empty histogram -> 0", histogram_stats({})["e_hit_p50"] == 0)

    # --- a full report end-to-end ------------------------------------------------------------
    report = build_report(
        {8: 20, 24: 15, 64: 4, 200: 1}, one, 3.423, 4.104, num_experts=256,
        geometry={"hidden": 2048, "moe_intermediate": 512, "dtype": "bf16"},
    )
    check("report headline uses p90", report["headline"]["basis"] == "p90")
    check("report has all three rows", set(report["rows"]) == {"p50", "p90", "max"})
    check("report row is JSON-serialisable",
          isinstance(json.dumps(report), str))

    failed = [c for c in checks if not c[1]]
    for name, ok, detail in checks:
        suffix = f"  ({detail})" if detail and not ok else ""
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}{suffix}")
    print(f"\nselftest: {len(checks) - len(failed)}/{len(checks)} passed")
    return 0 if not failed else 1


# ------------------------------------------------------------------------------------------ cli
def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="E_hit census -> predicted grouped-matmul bytes/ms + three-band verdict",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--histogram", metavar="JSON",
                    help="collector JSON (snapshot / manifest line payload / metrics dump), "
                         "a bare {E_hit: calls} object, or a file containing one")
    ap.add_argument("--e-hit", type=int, nargs="+", default=None,
                    help="explicit per-step E_hit samples (alternative to --histogram)")
    ap.add_argument("--config", metavar="PATH", default=None,
                    help="checkpoint config.json to derive hidden / moe_intermediate / dtype "
                         "from (explicit flags still win)")
    ap.add_argument("--hidden", type=int, default=None,
                    help="model hidden size (default: --config, else 2048)")
    ap.add_argument("--moe-intermediate", type=int, default=None,
                    help="routed expert intermediate size (default: --config, else 512)")
    ap.add_argument("--dtype", default=None,
                    help=f"weight dtype {sorted(DTYPE_BYTES)} (default: --config, else bf16)")
    ap.add_argument("--per-expert-bytes", type=int, default=None,
                    help="override the per-expert byte count instead of deriving it from "
                         "the model config")
    ap.add_argument("--exposed-ms", type=float, required=False,
                    help="measured GroupedMatmulV5 exposed time (what can be won)")
    ap.add_argument("--occupied-ms", type=float, default=None,
                    help="measured GroupedMatmulV5 occupancy (for the ratio only)")
    ap.add_argument("--bandwidth-tbps", type=float, default=DEFAULT_BANDWIDTH_TBPS,
                    help="HBM bandwidth in TB/s")
    ap.add_argument("--efficiency", type=float, default=DEFAULT_EFFICIENCY,
                    help="fraction of bandwidth a real grouped matmul reaches (0, 1]")
    ap.add_argument("--num-experts", type=int, default=256,
                    help="expert table size, for the E_hit/num_experts fraction")
    ap.add_argument("--moe-layers", type=int, default=1,
                    help="multiply predicted bytes by this many MoE layers, to compare with a "
                         "per-step exposed number (Qwen4-35B-A3B has 32 routed-MoE layers)")
    ap.add_argument("--json", action="store_true", help="print the report as JSON")
    ap.add_argument("--selftest", action="store_true", help="verify arithmetic + bands, then exit")
    args = ap.parse_args(argv)

    if args.selftest:
        return _selftest()

    if not args.histogram and not args.e_hit:
        ap.error("one of --histogram / --e-hit is required (or --selftest)")
    if args.exposed_ms is None:
        ap.error("--exposed-ms is required (the measured GroupedMatmulV5 exposed time)")

    geometry: Dict[str, Any] = {"hidden_size": None, "moe_intermediate_size": None,
                                "dtype": None}
    if args.config is not None:
        try:
            geometry = load_config_geometry(args.config)
        except (OSError, ValueError) as exc:
            ap.error(f"cannot read --config {args.config!r}: {exc}")
    hidden = args.hidden or geometry["hidden_size"] or 2048
    intermediate = args.moe_intermediate or geometry["moe_intermediate_size"] or 512
    dtype = args.dtype or geometry["dtype"] or "bf16"
    try:
        if args.per_expert_bytes is not None:
            expert_bytes = int(args.per_expert_bytes)
        else:
            expert_bytes = per_expert_bytes(hidden, intermediate, dtype_bytes(dtype))
    except ValueError as exc:
        ap.error(str(exc))
    try:
        if args.e_hit:
            hist = histogram_from_samples(args.e_hit)
        else:
            raw = args.histogram
            if os.path.exists(raw):
                with open(raw, encoding="utf-8") as fh:
                    payload: Any = json.load(fh)
            else:
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError as exc:
                    ap.error(
                        f"--histogram is neither an existing file nor inline JSON: {exc}"
                    )
            hist = parse_histogram(payload)
    except OSError as exc:
        ap.error(f"cannot read --histogram {args.histogram!r}: {exc}")
    except ValueError as exc:
        ap.error(f"invalid --histogram: {exc}")

    report = build_report(
        hist, expert_bytes, args.exposed_ms, args.occupied_ms,
        bandwidth_tbps=args.bandwidth_tbps, efficiency=args.efficiency,
        moe_layers=args.moe_layers, num_experts=args.num_experts,
        geometry={"hidden": hidden, "moe_intermediate": intermediate, "dtype": dtype},
    )
    print(json.dumps(report, indent=2, sort_keys=True) if args.json else format_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
