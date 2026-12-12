#!/usr/bin/env python3
"""Can skipping the 256-group structure move MoE's two GMMs below 12 us?

===============================================================================
VERDICT CRITERIA -- FIXED BEFORE THE RUN (do not tune after seeing numbers)
===============================================================================
Decode geometry (Qwen4-35B-A3B MoE, batch=8, real hit experts ``E_hit ~ 3-4``):

    gate_up : x=[8,2048]      weight=[256,2048,512]  bf16
    down    : x=[8,256]       weight=[256,256,2048]  bf16

Measured baseline to reproduce (+-20%), from a real device trace, 27.1/20.3 us:

    gate_up  27.1 us  (aic_mte2 5.5 us, ratio 0.207, aic_mac_ratio 0.095)
    down     20.3 us  (aic_mte2 3.7 us, ratio 0.184)
    80 calls/step (40 layers x 2), exposed 3.423 ms/step

The question: if we *bypass* ``aclnnGroupedMatmulV5`` and its 256-group dispatch
(gather the ``E_hit`` hit experts' weights into one contiguous slab and call a
plain dense matmul), can the two GMMs get under 12 us / 8 us?

Criteria, evaluated at ``E_hit = 4`` (the measured operating point):

  GO         some path has gate_up <= 12.0 us AND down <= 8.0 us
             -> expected saving 1.0-2.0 ms/step
  MARGINAL   best path only reaches gate_up <= 20.0 us AND down <= 14.0 us
             -> expected saving 0.4-0.8 ms/step
  NO-GO      every path is > 22.0 us, OR the gather alone costs > 15.0 us
             -> the direction is dead; stop spending device time on it

The gather bound is checked *first* and independently: the gather is pure
unavoidable work on the dense path, so if it alone blows the budget no
downstream matmul can rescue the direction.

Scope of this probe: it measures *kernels*. It deliberately does not start a
server and does not modify vLLM / vllm-ascend.  ``docs/notes/moe-dense-probe.md``
is the report; ``--json out.json`` makes every number reproducible.

Bitwise question (``--bitwise``)
-------------------------------
Separately from the timing, one question decides whether this path can ship at all:
is ``gather + dense mm`` *bitwise* the same as ``aclnnGroupedMatmulV5``?  ``--bitwise``
answers it and nothing else (a few seconds):

    measured: True for gate_up and down, E_hit in {1,2,4,8}, max|diff| = 0, 0/4096 and
    0/16384 elements differ, max ULP 0.  Reordering the hit experts (which requires
    permuting the weight tensor -- expert id IS the weight position) and shrinking 256
    groups to E_hit groups are both bitwise identical too.  A negative control (expert 0
    vs expert 1) shows ~500 ULP, so the equality is not a degenerate test.
    => Gate W: acceptance is torch.equal, no dPPL needed.  See docs/notes/moe-dense-probe.md.

Usage
-----
    tools/device_lane.py --cards 1 --wait-min 10 -- bash /tmp/gmm_run.sh tools/moe_dense_probe.py
    python tools/moe_dense_probe.py --json /tmp/moe_dense.json
    python tools/moe_dense_probe.py --bitwise --e-hits 1,2,4,8 --json /tmp/bitwise.json
    python tools/moe_dense_probe.py --selftest     # verdict logic, no NPU needed
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

# --------------------------------------------------------------------------- geometry
#: Number of routed experts in the checkpoint (the GMM's group axis).
NUM_EXPERTS = 256
#: Decode activation rows that enter the routed GMM (batch=8, top_k collapsed by
#: the all-gather dispatch: the trace shows x=[8,2048]).
ROWS = 8
#: gate_up: x[8,2048] @ w[256,2048,512] -> [8,512]; 512 = gate(256) | up(256).
HIDDEN = 2048
GU_N = 512
#: down: x[8,256] @ w[256,256,2048] -> [8,2048]; 256 is the silu_and_mul output width.
DOWN_K = 256
DOWN_N = 2048

DTYPE = "bfloat16"

#: The trace's measured per-call durations, the thing step 1 has to reproduce.
BASELINE_GATE_UP_US = 27.1
BASELINE_DOWN_US = 20.3
#: Allowed deviation when reproducing the baseline.
BASELINE_TOLERANCE = 0.20

# --------------------------------------------------------------------------- verdict
E_HIT_FOR_VERDICT = 4
GO_GATE_UP_US = 12.0
GO_DOWN_US = 8.0
MARGINAL_GATE_UP_US = 20.0
MARGINAL_DOWN_US = 14.0
NO_GO_US = 22.0
GATHER_NO_GO_US = 15.0

VERDICT_GO = "GO"
VERDICT_MARGINAL = "MARGINAL"
VERDICT_NO_GO = "NO-GO"


# ============================================================== verdict arithmetic
def classify_path(gate_up_us: float, down_us: float) -> str:
    """Band one candidate path by the fixed criteria (GO beats MARGINAL beats NO-GO)."""
    if gate_up_us <= GO_GATE_UP_US and down_us <= GO_DOWN_US:
        return VERDICT_GO
    if gate_up_us <= MARGINAL_GATE_UP_US and down_us <= MARGINAL_DOWN_US:
        return VERDICT_MARGINAL
    return VERDICT_NO_GO


def verdict(
    paths: Dict[str, Dict[str, float]],
    gather_gate_up_us: float,
) -> Dict[str, Any]:
    """Overall verdict from ``{path: {"gate_up_us": .., "down_us": ..}}`` at E_hit=4.

    ``paths`` must not contain the gather-only row: that is a bound, not a path.
    Two independent NO-GO overrides are checked first, exactly as written in the
    module docstring.
    """
    ranked = sorted(paths.items(), key=lambda kv: max(kv[1]["gate_up_us"] / GO_GATE_UP_US,
                                                      kv[1]["down_us"] / GO_DOWN_US))
    best_name = ranked[0][0] if ranked else None
    bands = {name: classify_path(v["gate_up_us"], v["down_us"]) for name, v in paths.items()}
    order = {VERDICT_GO: 0, VERDICT_MARGINAL: 1, VERDICT_NO_GO: 2}
    best_band = min(bands.values(), key=lambda b: order[b]) if bands else VERDICT_NO_GO

    reasons: List[str] = []
    if gather_gate_up_us > GATHER_NO_GO_US:
        best_band = VERDICT_NO_GO
        reasons.append(
            f"gather alone costs {gather_gate_up_us:.1f} us > {GATHER_NO_GO_US} us "
            "(the dense path's unavoidable floor)"
        )
    if paths and all(v["gate_up_us"] > NO_GO_US for v in paths.values()):
        best_band = VERDICT_NO_GO
        reasons.append(f"every path is > {NO_GO_US} us at E_hit={E_HIT_FOR_VERDICT}")
    if not reasons and best_band != VERDICT_NO_GO:
        reasons.append(
            f"best path {best_name}: gate_up {paths[best_name]['gate_up_us']:.1f} us, "
            f"down {paths[best_name]['down_us']:.1f} us"
        )
    return {
        "verdict": best_band,
        "best_path": best_name,
        "bands": bands,
        "gather_gate_up_us": gather_gate_up_us,
        "reasons": reasons,
    }


# ============================================================== timing helpers
def _events(torch_mod, npu_mod):
    """Return ``(record_pair)`` producing an elapsed-ms measurement, or None."""
    try:
        return lambda: (npu_mod.Event(enable_timing=True), npu_mod.Event(enable_timing=True))
    except Exception:
        return None


def bench_us(
    fn: Callable[[], Any],
    npu_mod,
    iters: int = 30,
    warmup: int = 8,
    rounds: int = 3,
) -> Dict[str, float]:
    """Time ``fn`` on the device.

    Two numbers, both in microseconds per call:

    * ``loop_us`` -- events around ``iters`` back-to-back calls, best of ``rounds``.
      The device is never idle waiting for the host, so this is *device busy time*
      and is the number comparable to a profiler's kernel duration (the 27.1 us).
    * ``single_us`` -- median of per-call event pairs with a sync each time, i.e.
      latency including launch gap.  Reported for honesty, not for the verdict.
    """
    for _ in range(warmup):
        fn()
    npu_mod.synchronize()

    loop_us = float("inf")
    for _ in range(rounds):
        start, end = _events(None, npu_mod)()
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        npu_mod.synchronize()
        loop_us = min(loop_us, start.elapsed_time(end) * 1000.0 / iters)

    singles: List[float] = []
    for _ in range(min(iters, 25)):
        start, end = _events(None, npu_mod)()
        start.record()
        fn()
        end.record()
        npu_mod.synchronize()
        singles.append(start.elapsed_time(end) * 1000.0)
    return {"loop_us": round(loop_us, 3), "single_us": round(statistics.median(singles), 3)}


# ============================================================== device fixtures
def build_fixtures(torch, dev: str) -> Dict[str, Any]:
    """Allocate the checkpoint-sized weights and the activation rows.

    ``w1``/``w2`` are the layouts the *grouped* op wants (``[E,K,N]``).  ``w1t``/``w2t``
    are the same weights pre-transposed to ``[E,N,K]`` -- the dense path needs
    ``[E_hit*N, K]`` contiguous, and pre-transposing once at load time is the only
    way that gather stays a single ``index_select`` instead of gather+transpose.
    """
    dt = getattr(torch, DTYPE)
    w1 = torch.empty((NUM_EXPERTS, HIDDEN, GU_N), dtype=dt, device=dev).normal_(0.0, 0.02)
    w2 = torch.empty((NUM_EXPERTS, DOWN_K, DOWN_N), dtype=dt, device=dev).normal_(0.0, 0.02)
    w1t = w1.transpose(1, 2).contiguous()
    w2t = w2.transpose(1, 2).contiguous()
    x_gu = torch.empty((ROWS, HIDDEN), dtype=dt, device=dev).normal_(0.0, 1.0)
    x_dn = torch.empty((ROWS, DOWN_K), dtype=dt, device=dev).normal_(0.0, 1.0)
    return {"w1": w1, "w2": w2, "w1t": w1t, "w2t": w2t, "x_gu": x_gu, "x_dn": x_dn}


def group_slots(e_hit: int, rows_requested: int = ROWS) -> Dict[str, Any]:
    """Split ``rows`` tokens over the first ``e_hit`` experts, as evenly as possible.

    A hit expert must own at least one slot, so ``E_hit > rows`` forces the row count
    up to ``E_hit``; the sweep records that per row instead of hiding it.  Only
    ``E_hit in (16, 32)`` are padded -- ``E_hit <= 8`` is exactly the traced geometry.
    """
    rows = max(rows_requested, e_hit)
    base, rem = divmod(rows, e_hit)
    counts = [base + (1 if i < rem else 0) for i in range(e_hit)]
    return {"rows": rows, "counts": counts, "padded": rows != rows_requested}


def make_group_list(torch, dev: str, counts: Sequence[int], kind: int,
                    length: int = NUM_EXPERTS):
    """``group_list`` of length 256 for ``group_list_type`` ``kind``.

    Per the op contract (``torch_npu.npu_grouped_matmul`` docstring):
      * ``kind == 0`` -> values are the **cumsum** of each group's size on the split axis;
      * ``kind == 1`` -> values are each group's **size**.
    Both are legal with a length-256 int64 tensor, so both are exercised; the real
    vLLM path is ``kind == 1`` (``token_dispatcher.py``: ``group_list_type = 1``).
    """
    if kind == 0:
        running = 0
        values = []
        for i in range(length):
            running += counts[i] if i < len(counts) else 0
            values.append(running)
        return torch.tensor(values, dtype=torch.int64, device=dev)
    if kind == 1:
        values = [counts[i] if i < len(counts) else 0 for i in range(length)]
        return torch.tensor(values, dtype=torch.int64, device=dev)
    raise ValueError(f"group_list_type must be 0 or 1, got {kind}")


def gmm(torch_npu, x, weight, group_list, group_list_type: int):
    """The exact call shape from vllm-ascend ``routed_experts.py:231/294``."""
    return torch_npu.npu_grouped_matmul(
        x=[x],
        weight=[weight],
        bias=None,
        split_item=2,
        group_list_type=group_list_type,
        group_type=0,
        group_list=group_list,
    )[0]


def reference_blocks(x, weight, counts: Sequence[int], torch):
    """Ground truth for the grouped op: one plain matmul per expert, concatenated.

    Row order is the grouped op's contract -- expert 0's ``counts[0]`` rows first, etc.
    Only used for the one-off numerical check, never timed.
    """
    out, start = [], 0
    for e, n in enumerate(counts):
        if n:
            out.append(torch.matmul(x[start:start + n], weight[e]))
        start += n
    return torch.cat(out, dim=0)


# ============================================================== candidate paths
def measure_e_hit(torch, torch_npu, f: Dict[str, Any], e_hit: int, gl_type: int,
                  iters: int) -> Dict[str, Any]:
    """Every path for one ``E_hit``, on both projections.  Units: microseconds/call."""
    dev = f["x_gu"].device
    slots = group_slots(e_hit)
    counts, rows = slots["counts"], slots["rows"]

    gl_gu = make_group_list(torch, dev, counts, gl_type)
    gl_dn = make_group_list(torch, dev, counts, gl_type)

    # gate_up enters [rows,2048]; down enters the silu_and_mul width.  When rows are
    # padded past 8 the extra rows are sliced views of the same buffer, so the row
    # count is the only thing that changes between cells.
    x_gu = f["x_gu"] if rows == ROWS else f["x_gu"].new_empty((rows, HIDDEN)).normal_()
    x_dn = f["x_dn"] if rows == ROWS else f["x_dn"].new_empty((rows, DOWN_K)).normal_()

    idx = torch.arange(e_hit, dtype=torch.int64, device=dev)

    result: Dict[str, Any] = {
        "e_hit": e_hit,
        "rows": rows,
        "rows_padded_from": None if not slots["padded"] else ROWS,
        "counts_head": counts[:8],
        "paths": {},
        "errors": {},
    }

    def record(name: str, proj: str, fn: Callable[[], Any], bucket: str) -> None:
        try:
            t = bench_us(fn, torch.npu, iters=iters)
            result[bucket].setdefault(name, {})[proj] = t
        except Exception as exc:  # keep the matrix going, report the failure verbatim
            result["errors"].setdefault(name, {})[proj] = f"{type(exc).__name__}: {exc}"[:400]

    # ---- (0) baseline: the grouped op, exactly as vLLM calls it
    for proj, x, w, gl in (("gate_up", x_gu, f["w1"], gl_gu), ("down", x_dn, f["w2"], gl_dn)):
        record("gmm", proj, lambda x=x, w=w, gl=gl: gmm(torch_npu, x, w, gl, gl_type), "paths")

    # ---- (c) gather only: the dense path's unavoidable floor
    for proj, w_t in (("gate_up", f["w1t"]), ("down", f["w2t"])):
        record("gather_only", proj,
               lambda w_t=w_t: torch.index_select(w_t, 0, idx), "paths")
    # gather from the *untransposed* layout: what you pay if the checkpoint cannot be
    # pre-transposed at load time (index_select + a full transpose copy).
    for proj, w in (("gate_up", f["w1"]), ("down", f["w2"])):
        record("gather_transpose", proj,
               lambda w=w: torch.index_select(w, 0, idx).transpose(1, 2).contiguous(), "paths")

    # ---- (a) dense: gather -> one matmul -> keep each token's own expert columns
    # The three stages are timed in isolation (so each cost is attributable) *and* as
    # one composed callable (so the derived total can be checked against reality --
    # separate timing rounds do not capture allocator reuse across stages).
    col_index: Dict[str, Any] = {}
    slab: Dict[str, Any] = {}
    gemm_out: Dict[str, Any] = {}
    for proj, w_t, x, n_out in (("gate_up", f["w1t"], x_gu, GU_N),
                                ("down", f["w2t"], x_dn, DOWN_N)):
        wg = torch.index_select(w_t, 0, idx).reshape(e_hit * n_out, x.shape[1])
        slab[proj] = wg
        gemm_out[proj] = torch.matmul(x, wg.transpose(0, 1))
        owner = torch.repeat_interleave(
            torch.arange(e_hit, dtype=torch.int64, device=dev),
            torch.tensor(counts, dtype=torch.int64, device=dev),
        )[:rows]
        col_index[proj] = owner.unsqueeze(1) * n_out + torch.arange(n_out, device=dev).unsqueeze(0)

        record("dense_gather", proj, lambda w_t=w_t: torch.index_select(w_t, 0, idx), "paths")
        record("dense_mm", proj,
               lambda x=x, wg=wg: torch.matmul(x, wg.transpose(0, 1)), "paths")
        record("dense_select", proj,
               lambda proj=proj: gemm_out[proj].gather(1, col_index[proj]), "paths")
        record("dense_full", proj,
               lambda w_t=w_t, x=x, n_out=n_out, proj=proj: torch.matmul(
                   x,
                   torch.index_select(w_t, 0, idx).reshape(e_hit * n_out, x.shape[1]).transpose(0, 1),
               ).gather(1, col_index[proj]),
               "paths")

    # ---- (b) one plain mm per hit expert, in group order
    def per_expert(w_t, x, n_out):
        out = []
        start = 0
        for e in range(e_hit):
            n = counts[e]
            if n:
                out.append(torch.matmul(x[start:start + n], w_t[e].transpose(0, 1)))
            start += n
        return torch.cat(out, dim=0)

    for proj, w_t, x, n_out in (("gate_up", f["w1t"], x_gu, GU_N),
                                ("down", f["w2t"], x_dn, DOWN_N)):
        record("loop_mm", proj, lambda w_t=w_t, x=x, n_out=n_out: per_expert(w_t, x, n_out), "paths")

    # ---- derived totals (gather + mm is the dense path's real cost)
    p = result["paths"]
    if "dense_gather" in p and "dense_mm" in p:
        result["paths"]["dense_total"] = {
            proj: {
                "loop_us": round(p["dense_gather"][proj]["loop_us"] + p["dense_mm"][proj]["loop_us"], 3),
                "single_us": round(p["dense_gather"][proj]["single_us"] + p["dense_mm"][proj]["single_us"], 3),
            }
            for proj in p["dense_gather"]
        }
    if "dense_total" in p and "dense_select" in p:
        result["paths"]["dense_total_sel"] = {
            proj: {
                "loop_us": round(p["dense_total"][proj]["loop_us"] + p["dense_select"][proj]["loop_us"], 3),
                "single_us": round(p["dense_total"][proj]["single_us"] + p["dense_select"][proj]["single_us"], 3),
            }
            for proj in p["dense_total"]
        }
    return result


# ============================================================== correctness check
def check_semantics(torch, torch_npu, f: Dict[str, Any]) -> Dict[str, Any]:
    """Which ``group_list_type`` is which, verified against a per-expert reference.

    The brief said 1 = cumsum, 0 = counts; the op's own contract says the opposite, and
    the real path passes 1 with counts.  This settles it numerically once.
    """
    dev = f["x_gu"].device
    e_hit = 4
    counts = group_slots(e_hit)["counts"]
    out: Dict[str, Any] = {"reference": "per-expert cat(x_block @ W[e])", "types": {}}
    try:
        ref = reference_blocks(f["x_gu"], f["w1"], counts, torch)
    except Exception as exc:
        out["reference_error"] = f"{type(exc).__name__}: {exc}"[:300]
        return out
    for kind in (0, 1):
        try:
            gl = make_group_list(torch, dev, counts, kind)
            got = gmm(torch_npu, f["x_gu"], f["w1"], gl, kind)
            torch.npu.synchronize()
            err = (got.float() - ref.float()).abs().max().item()
            out["types"][str(kind)] = {
                "ok": True,
                "semantics": "cumsum" if kind == 0 else "per-expert count",
                "max_abs_err": round(err, 6),
                "matches_reference": bool(err < 0.05),
                # Same op, same shapes: the two spellings must cost the same, and the
                # report can then say "only one of them is what vLLM does".
                "gmm_gate_up_us": bench_us(
                    lambda gl=gl, kind=kind: gmm(torch_npu, f["x_gu"], f["w1"], gl, kind),
                    torch.npu, iters=20)["loop_us"],
            }
        except Exception as exc:
            out["types"][str(kind)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    return out


# ============================================================== bitwise equality
#: The decisive question for shipping this path: is ``gather + dense mm`` *bitwise*
#: the same as the vendor grouped matmul?  Bitwise => Gate W (acceptance = torch.equal);
#: not bitwise => U band, which needs a dPPL before it can be considered at all.
#: Two things are measured per ``E_hit``: (1) GMM vs dense on identical inputs, and
#: (2) whether the order of the hit experts inside the slab changes either result.

def _bf16_ulp(torch, a, b) -> Dict[str, Any]:
    """Diff in bf16 ULP units.  bf16 has 7 explicit mantissa bits, so inside the binade
    ``[2**(e-1), 2**e)`` the spacing is ``2**(e-8)``.  ``frexp`` gives ``v = m*2**exp``
    with ``m`` in ``[0.5,1)``, hence ``e = exp - 1`` and ``ulp = 2**(exp-8)``."""
    af, bf = a.float(), b.float()
    diff = (af - bf).abs()
    mag = torch.maximum(af.abs(), bf.abs())
    _, exp = torch.frexp(mag.clamp_min(1e-38))
    ulp = torch.exp2((exp - 8).float())
    mult = diff / ulp
    return {
        "equal": bool(torch.equal(a, b)),
        "max_abs_diff": float(diff.max()) if diff.numel() else 0.0,
        "n_diff": int((diff > 0).sum()),
        "n_total": int(diff.numel()),
        "max_ulp": float(mult.max()) if mult.numel() else 0.0,
        "n_ulp_gt1": int((mult > 1.0).sum()),
    }


def _row_blocks(counts: Sequence[int]) -> List[tuple]:
    """Per-group ``(start, stop)`` row slices, in group order."""
    out, start = [], 0
    for n in counts:
        out.append((start, start + n))
        start += n
    return out


def _layout_run(torch, torch_npu, f, order: Sequence[int], counts_by_expert: Dict[int, int],
                weight, w_t, gl_type: int, x=None) -> Dict[str, Any]:
    """One routing layout through both implementations, keyed by **expert id**.

    ``expert id == position in the weight tensor`` -- that is the grouped op's contract
    (group ``i`` uses ``weight[i]``), so "reordering the hit experts" is only meaningful
    as *also* permuting the weight tensor.  ``order`` is that order, and the tokens move
    with their expert, so the routing is identical in every layout.
    """
    dev = f["x_gu"].device
    x = f["x_gu"] if x is None else x
    e_hit = len(order)
    canon = _row_blocks([counts_by_expert[e] for e in sorted(counts_by_expert)])
    x_of = {e: x[canon[e][0]:canon[e][1]] for e in counts_by_expert}

    counts = [counts_by_expert[e] for e in order]
    x_cat = torch.cat([x_of[e] for e in order], dim=0)
    # Hard constraint (hit on device): len(group_list) must equal weight.shape[0].
    gl = make_group_list(torch, dev, counts, gl_type, length=int(weight.shape[0]))

    out_gmm = gmm(torch_npu, x_cat, weight, gl, gl_type)
    slab = torch.index_select(w_t, 0, torch.tensor(order, dtype=torch.int64, device=dev))
    n_out = slab.shape[1]
    flat = slab.reshape(e_hit * n_out, slab.shape[2])
    out_dense = torch.matmul(x_cat, flat.transpose(0, 1))
    out_dense_c = torch.matmul(x_cat, flat.transpose(0, 1).contiguous())
    torch.npu.synchronize()

    per_expert: Dict[int, Dict[str, Any]] = {}
    start = 0
    for p, e in enumerate(order):
        n = counts[p]
        per_expert[e] = {
            "gmm": out_gmm[start:start + n],
            "dense": out_dense[start:start + n, p * n_out:(p + 1) * n_out],
            "dense_contig": out_dense_c[start:start + n, p * n_out:(p + 1) * n_out],
        }
        start += n
    return {"per_expert": per_expert, "shape": tuple(out_gmm.shape)}


def bitwise_check(torch, torch_npu, f, e_hits: Sequence[int], gl_type: int = 1,
                  proj: str = "gate_up") -> Dict[str, Any]:
    """GMM vs gather+dense mm, bitwise, plus whether expert order / group count matters."""
    x, weight, w_t = {
        "gate_up": (f["x_gu"], f["w1"], f["w1t"]),
        "down": (f["x_dn"], f["w2"], f["w2t"]),
    }[proj]
    out: Dict[str, Any] = {
        "note": f"{proj}: x={tuple(x.shape)} w={tuple(weight.shape)} {DTYPE}; "
                "expert id == weight position",
        "e_hits": {},
    }
    for e_hit in e_hits:
        counts_list = group_slots(e_hit)["counts"]
        counts_by_expert = {e: counts_list[e] for e in range(e_hit)}
        ids = sorted(counts_by_expert)
        row: Dict[str, Any] = {"counts": counts_list, "expert_ids": ids}

        def cat_blocks(res: Dict[str, Any], key: str):
            return torch.cat([res["per_expert"][e][key] for e in ids], dim=0)

        # (1) the decisive comparison: 256-group GMM vs gather + one dense mm.
        full = _layout_run(torch, torch_npu, f, ids, counts_by_expert, weight, w_t, gl_type, x)
        full_again = _layout_run(torch, torch_npu, f, ids, counts_by_expert, weight, w_t, gl_type, x)
        row["gmm_vs_dense"] = _bf16_ulp(torch, cat_blocks(full, "gmm"), cat_blocks(full, "dense"))
        row["gmm_vs_dense_contig"] = _bf16_ulp(
            torch, cat_blocks(full, "gmm"), cat_blocks(full, "dense_contig"))
        row["gmm_deterministic"] = _bf16_ulp(
            torch, cat_blocks(full, "gmm"), cat_blocks(full_again, "gmm"))
        # Negative control: two different experts' blocks MUST differ, otherwise the
        # equality test above is degenerate (aliasing / wrong slicing) and proves nothing.
        if e_hit > 1:
            row["control_diff_expert"] = _bf16_ulp(
                torch, full["per_expert"][ids[0]]["gmm"], full["per_expert"][ids[1]]["gmm"])

        # (2) can the implementation reorder experts, or shrink 256 groups to E_hit?
        # Only a permuted *weight tensor* reorders anything; this is that call.
        if e_hit > 1:
            perm = [2, 0, 3, 1] if e_hit == 4 else list(ids)[::-1]
            if sorted(perm) != ids:
                perm = list(ids)[::-1]
            w_p = torch.index_select(weight, 0, torch.tensor(perm, dtype=torch.int64,
                                                             device=x.device))
            permuted = _layout_run(torch, torch_npu, f, perm, counts_by_expert, w_p, w_t, gl_type, x)
            o: Dict[str, Any] = {"permutation": perm, "weight_groups": e_hit}
            o["dense_order_invariant"] = _bf16_ulp(
                torch, cat_blocks(full, "dense"), cat_blocks(permuted, "dense"))
            o["gmm_compact_permuted_vs_full"] = _bf16_ulp(
                torch, cat_blocks(full, "gmm"), cat_blocks(permuted, "gmm"))
            o["dense_vs_gmm_under_shuffle"] = _bf16_ulp(
                torch, cat_blocks(permuted, "gmm"), cat_blocks(permuted, "dense"))
            row["order"] = o
        out["e_hits"][str(e_hit)] = row
    return out


def print_bitwise(payload: Dict[str, Any]) -> None:
    print(f"\n== bitwise: {payload['note']} ==")
    print(f"{'E_hit':>5} {'gmm==dense':>11} {'max|d|':>10} {'#diff/total':>14} "
          f"{'maxULP':>8} {'ulp>1':>6} {'det':>4} {'perm(gmm)':>11} {'perm(dense)':>12}")
    for e_hit, row in payload["e_hits"].items():
        a = row["gmm_vs_dense"]
        o = row.get("order", {})
        det = row["gmm_deterministic"]["equal"]

        def flag(d: Dict[str, Any]) -> str:
            if not d:
                return "n/a"
            return "equal" if d["equal"] else f"{d['max_ulp']:.1f}ULP"

        print(f"{e_hit:>5} {str(a['equal']):>11} {a['max_abs_diff']:>10.6f} "
              f"{a['n_diff']:>6}/{a['n_total']:<7} {a['max_ulp']:>8.2f} {a['n_ulp_gt1']:>6} "
              f"{str(det):>4} {flag(o.get('gmm_compact_permuted_vs_full')):>11} "
              f"{flag(o.get('dense_order_invariant')):>12}")


# ============================================================== report
def print_table(sweep: Sequence[Dict[str, Any]]) -> None:
    names = ["gmm", "gather_only", "gather_transpose", "dense_gather", "dense_mm",
             "dense_select", "dense_total", "dense_full", "dense_total_sel", "loop_mm"]
    for proj in ("gate_up", "down"):
        print(f"\n== {proj} (us/call, loop-of-N device busy time) ==")
        head = f"{'E_hit':>5} {'rows':>4} " + " ".join(f"{n[:13]:>13}" for n in names)
        print(head)
        for row in sweep:
            cells = []
            for n in names:
                v = row["paths"].get(n, {}).get(proj, {}).get("loop_us")
                cells.append(f"{v:13.2f}" if isinstance(v, (int, float)) else f"{'-':>13}")
            print(f"{row['e_hit']:>5} {row['rows']:>4} " + " ".join(cells))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", default="", help="write every measurement here")
    ap.add_argument("--e-hits", default="1,2,4,8,16,32", help="comma separated E_hit sweep")
    ap.add_argument("--iters", type=int, default=30, help="calls per timing round")
    ap.add_argument("--gl-type", type=int, default=1, choices=(0, 1),
                    help="group_list_type for the sweep (vLLM uses 1 = counts)")
    ap.add_argument("--bitwise", action="store_true",
                    help="only answer the equality question: GMM vs gather+dense mm, bitwise")
    ap.add_argument("--selftest", action="store_true",
                    help="exercise the verdict arithmetic on synthetic numbers, no NPU")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    import torch  # noqa: PLC0415  (heavy; skipped for --selftest)
    import torch_npu  # noqa: F401,PLC0415

    # Deliberately NOT torch.npu.init(): that walks an initialisation path which does
    # not match the container's driver and fails on libstdc++ after aclInit.
    if not torch.npu.is_available():
        print("no NPU visible; check that run_env_cannimage.sh was sourced", file=sys.stderr)
        return 2
    torch.npu.set_device("npu:0")
    dev = "npu:0"
    print(f"torch {torch.__version__} torch_npu {torch_npu.__version__} device {dev}")

    f = build_fixtures(torch, dev)
    torch.npu.synchronize()

    payload: Dict[str, Any] = {
        "meta": {
            "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "host": platform.node(),
            "torch": torch.__version__,
            "torch_npu": torch_npu.__version__,
            "dtype": DTYPE,
            "geometry": {"num_experts": NUM_EXPERTS, "rows": ROWS, "hidden": HIDDEN,
                         "gate_up_n": GU_N, "down_k": DOWN_K, "down_n": DOWN_N},
            "baseline_target_us": {"gate_up": BASELINE_GATE_UP_US, "down": BASELINE_DOWN_US},
            "criteria": {
                "go": {"gate_up_us": GO_GATE_UP_US, "down_us": GO_DOWN_US},
                "marginal": {"gate_up_us": MARGINAL_GATE_UP_US, "down_us": MARGINAL_DOWN_US},
                "no_go_all_paths_over_us": NO_GO_US,
                "no_go_gather_over_us": GATHER_NO_GO_US,
                "evaluated_at_e_hit": E_HIT_FOR_VERDICT,
            },
            "argv": sys.argv,
        },
        "semantics": check_semantics(torch, torch_npu, f),
    }

    sweep: List[Dict[str, Any]] = []
    if args.bitwise:
        # Only the equality question -- no timing sweep, so a re-check is a few seconds.
        payload["bitwise"] = {
            proj: bitwise_check(torch, torch_npu, f,
                                [int(v) for v in args.e_hits.split(",") if v.strip()],
                                args.gl_type, proj)
            for proj in ("gate_up", "down")
        }
        for proj in ("gate_up", "down"):
            print_bitwise(payload["bitwise"][proj])
        if args.json:
            with open(args.json, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, indent=2)
            print(f"\nwrote {args.json}")
        return 0

    for e_hit in [int(v) for v in args.e_hits.split(",") if v.strip()]:
        print(f"-- E_hit={e_hit}", flush=True)
        sweep.append(measure_e_hit(torch, torch_npu, f, e_hit, args.gl_type, args.iters))
    payload["sweep"] = sweep
    payload["group_list_type_used"] = args.gl_type

    at4 = next((r for r in sweep if r["e_hit"] == E_HIT_FOR_VERDICT), None)
    if at4:
        paths = {name: {"gate_up_us": v["gate_up"]["loop_us"], "down_us": v["down"]["loop_us"]}
                 for name, v in at4["paths"].items()
                 if name not in ("gather_only", "gather_transpose", "dense_gather",
                                 "dense_mm", "dense_select", "dense_total_sel")}
        gather_gu = at4["paths"].get("gather_only", {}).get("gate_up", {}).get("loop_us", float("inf"))
        payload["verdict"] = verdict(paths, gather_gu)
        base = {"gate_up": at4["paths"]["gmm"]["gate_up"]["loop_us"],
                "down": at4["paths"]["gmm"]["down"]["loop_us"]}
        payload["baseline_reproduced"] = {
            "gate_up_us": base["gate_up"], "down_us": base["down"],
            "gate_up_dev_pct": round((base["gate_up"] - BASELINE_GATE_UP_US) / BASELINE_GATE_UP_US * 100, 1),
            "down_dev_pct": round((base["down"] - BASELINE_DOWN_US) / BASELINE_DOWN_US * 100, 1),
            "within_tolerance": bool(
                abs(base["gate_up"] - BASELINE_GATE_UP_US) <= BASELINE_TOLERANCE * BASELINE_GATE_UP_US
                and abs(base["down"] - BASELINE_DOWN_US) <= BASELINE_TOLERANCE * BASELINE_DOWN_US
            ),
        }

    print_table(sweep)
    print("\n== semantics ==")
    print(json.dumps(payload["semantics"], ensure_ascii=False, indent=2))
    print("\n== verdict ==")
    print(json.dumps(payload.get("verdict", {}), ensure_ascii=False, indent=2))
    print("\n== baseline reproduction ==")
    print(json.dumps(payload.get("baseline_reproduced", {}), ensure_ascii=False, indent=2))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"\nwrote {args.json}")

    bad = [r for r in sweep if r["errors"]]
    if bad:
        print("\n== errors (kept, not swallowed) ==", file=sys.stderr)
        for r in bad:
            print(f"  E_hit={r['e_hit']}: {json.dumps(r['errors'], ensure_ascii=False)}", file=sys.stderr)
    return 0


def selftest() -> int:
    """Verdict arithmetic on synthetic numbers; must not need a device."""
    cases = [
        # (paths, gather, expected)
        ({"a": {"gate_up_us": 11.0, "down_us": 7.0}}, 6.0, VERDICT_GO),
        ({"a": {"gate_up_us": 19.0, "down_us": 13.0}}, 9.0, VERDICT_MARGINAL),
        ({"a": {"gate_up_us": 24.0, "down_us": 18.0}}, 9.0, VERDICT_NO_GO),
        ({"a": {"gate_up_us": 11.0, "down_us": 7.0}}, 16.0, VERDICT_NO_GO),   # gather override
        ({"a": {"gate_up_us": 11.0, "down_us": 7.0},
          "b": {"gate_up_us": 23.0, "down_us": 20.0}}, 6.0, VERDICT_GO),      # best of two
        ({"a": {"gate_up_us": 13.0, "down_us": 6.0}}, 6.0, VERDICT_MARGINAL),  # one axis out of GO
    ]
    failures = 0
    for paths, gather, expect in cases:
        got = verdict(paths, gather)
        ok = got["verdict"] == expect
        failures += 0 if ok else 1
        print(f"{'ok  ' if ok else 'FAIL'} expect={expect:8} got={got['verdict']:8} "
              f"gather={gather:5.1f} {got['reasons']}")
    # boundary: exactly on the GO line counts as GO
    boundary = verdict({"a": {"gate_up_us": 12.0, "down_us": 8.0}}, 15.0)
    if boundary["verdict"] != VERDICT_GO:
        failures += 1
        print(f"FAIL boundary at (12.0, 8.0): {boundary}")
    print(f"selftest {'FAILED' if failures else 'passed'} ({failures} failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
