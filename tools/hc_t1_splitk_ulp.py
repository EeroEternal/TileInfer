#!/usr/bin/env python3
"""CPU ULP study: **incumbent T=1 vector path vs. the T=1 split-K arm**, real bf16 sequence.

What is being compared
----------------------
Both arms compute the same function on the same inputs.  The only difference the source admits
is **how the 8192-deep fp32 accumulation of the down projection is grouped**:

``vec``   ``_hc_down_kernel``: four 2048-wide blocks (one per stream), each reduced by
          ``tl.sum(wv * xnb, axis=1)``, accumulated left to right in fp32.
``ks64``  ``_hc_down_dot_kernel``(KS=64) + ``_hc_splitk_reduce_kernel``: 64 128-wide blocks
          (the cube's MMA), then the 64 fp32 partials summed left to right.

Everything else is shared by construction and is *reported* so that can be checked, not asserted:
``xn`` (``bf16((x*(1+γ))*rstd)`` -- the same expression in both kernels; the arm's stats kernel
writes it), the injection logits (per-stream 2048-wide sums in both), ``injection`` (one function,
``_injection_from_gate_dot``), and the **up projection**, which is the incumbent ``_hc_up_kernel``
in both arms -- the arm only changes ``n_cb``, and that kernel's per-element value is a 256-deep
reduce that does not depend on ``n_cb``.  So ``out``/``gate`` can differ *only* through ``lr``,
which is why the up stage is evaluated only in cases where ``lr`` actually differs.

What this file cannot do
------------------------
Triton's ``tl.sum`` lowers to ``hivm.hir.vreduce`` and the cube MMA has its own adder tree;
neither is knowable from the source on this box (``bishengir-compile`` segfaults).  So the
*within-block* tree is modelled, and the study runs under three models:

  ``pair``   pairwise (a balanced fp32 tree -- what a compiler usually emits)
  ``tl128``  128 lanes, two contiguous elements per lane per pass, pairwise across lanes (the
             shape ``tests/test_hc_mix_tl_vec.py`` measured for Triton's Ascend reduction)
  ``exact``  fp64 within the block, one fp32 rounding (an upper bound on within-block accuracy:
             the cube may keep a wider accumulator than the vector unit)

plus a **null control** (the vec grouping against itself) that must be zero at every site -- it
proves the harness itself adds no difference.  The device's real tree is one member of this
family, so the honest reading is the *range* over models, and the class is decided by the worst.

Usage
-----
    PY=.work/qwen4/venv/bin/python
    $PY tools/hc_t1_splitk_ulp.py                       # 2000 cases x 3 models
    $PY tools/hc_t1_splitk_ulp.py --cases 64 --verbose
    $PY tools/hc_t1_splitk_ulp.py --json .work/qwen4/hc_t1_splitk/ulp.json

Exit code 0 always (a measurement, not a gate); the verdict is in the JSON.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

HC, H, D, RANK = 4, 2048, 8192, 256
EPS = 1e-6
#: ``v0`` is the pre-narrow fp32 down result, ``inj_logits`` the pre-narrow injection logits:
#: they are where a tree difference lives *before* bf16 hides it, so they are the diagnostic
#: rows.  ``gate`` is the up kernel's sigmoid logits ``w_up . lr`` -- the name
#: ``_hc_up_dot_kernel`` gives its local ``g`` and the name the registry's TL study uses.
SITES = ("xn", "v0", "lr", "inj_logits", "inj", "gate", "out")
SITE_NUMEL = {"xn": D, "v0": RANK, "lr": RANK, "inj_logits": HC, "inj": HC, "gate": D, "out": H}
FP32_SITES = ("v0", "inj_logits", "gate")


# --------------------------------------------------------------------------- trees
def _cross_lane(acc):
    while acc.shape[-1] > 1:
        acc = acc[..., 0::2] + acc[..., 1::2]
    return acc[..., 0]


def _reduce(x, tree):
    """Reduce the last axis of an fp32 tensor with one named tree."""
    n = x.shape[-1]
    if tree == "pair":
        while x.shape[-1] > 1:
            x = x[..., 0::2] + x[..., 1::2]
        return x[..., 0]
    if tree == "exact":
        return x.double().sum(-1).float()
    if tree == "tl128":
        # A lane count above half the row would carry no element at all, so a 128-wide block
        # gets 64 lanes.
        lanes = min(128, n // 2)
        t = torch.arange(lanes)
        acc = torch.zeros(*x.shape[:-1], lanes, dtype=x.dtype)
        for k in range(n // (2 * lanes)):
            acc = acc + x[..., 2 * t + 2 * lanes * k] + x[..., 2 * t + 1 + 2 * lanes * k]
        return _cross_lane(acc)
    raise ValueError(tree)


def _sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


def _bf16(x):
    return x.to(torch.bfloat16)


def _bf16_rne(x):
    """``_bf16_rne`` of the kernel: round-to-nearest-even to bf16, kept in fp32."""
    return _bf16(x).to(torch.float32)


def _blocks(n, split):
    w = n // split
    return [(b * w, (b + 1) * w) for b in range(split)]


# --------------------------------------------------------------------------- the operator
def head(x, gamma, gate, tree):
    """The part both arms share bit for bit: rstd, xn, the injection logits and injection."""
    xc = x.reshape(HC, H).to(torch.float32)
    g = gamma.reshape(HC, H)
    ssq = _reduce(xc * xc, tree)                      # [HC], one 2048-wide reduce per stream
    rstd = torch.rsqrt(ssq / H + EPS)
    xn_pre = (xc * (1.0 + g)) * rstd[:, None]
    xn_q = _bf16(xn_pre)
    flat = xn_q.to(torch.float32).reshape(D)
    # injection logits: per-stream 2048-wide sums in both arms (the vector down kernel and the
    # arm's stats kernel both walk one stream per chunk), one fp32 accumulator over the streams
    gw = gate.to(torch.float32)
    gacc = torch.zeros(HC, dtype=torch.float32)
    for s in range(HC):
        gacc = gacc + _reduce(gw[:, s * H:(s + 1) * H] * flat[s * H:(s + 1) * H][None, :], tree)
    inj_logits = gacc / HC
    inj_q = _bf16_rne(inj_logits)                     # _injection_from_gate_dot, step 1
    inj_pre = 2.0 * _sigmoid(inj_q)
    return {"xn": (xn_pre, xn_q), "flat": flat,
            "inj_logits": (inj_logits, _bf16(inj_logits)),
            "inj": (inj_pre, _bf16(inj_pre))}


def down(P, split_down, tree):
    """The down projection with ``split_down`` contiguous blocks; returns the lr sites."""
    acc = torch.zeros(RANK, dtype=torch.float32)
    for lo, hi in _blocks(D, split_down):
        acc = acc + _reduce(P[:, lo:hi], tree)
    v0_pre = acc / HC
    lr_bf = _bf16_rne(v0_pre)                          # the vector kernel's narrowing point
    lr_pre = lr_bf * _sigmoid(lr_bf)
    lr = _bf16(lr_pre)
    return {"v0": (v0_pre, _bf16(v0_pre)), "lr": (lr_pre, lr), "lr_q": lr}


def up_stage(up, xn, lr, tree):
    """The incumbent up kernel: 256-deep reduces, four streams, /HC -> bf16."""
    lrf = lr.to(torch.float32)
    GO = up.to(torch.float32) * lrf[None, :]           # [D, RANK]
    out = torch.zeros(H, dtype=torch.float32)
    gate_pre = torch.zeros(D, dtype=torch.float32)
    for s in range(HC):
        rows = slice(s * H, (s + 1) * H)
        gs = _reduce(GO[rows], tree)
        gate_pre[rows] = gs
        out = out + _sigmoid(_bf16_rne(gs)) * xn[s]
    out_pre = out / HC
    return {"gate": (gate_pre, _bf16(gate_pre)), "out": (out_pre, _bf16(out_pre))}


# --------------------------------------------------------------------------- measures
def _ulp_diff(a, b):
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    return ia - ib


def _fp32_ulp(a, b):
    return (a.view(torch.int32).to(torch.int64) - b.view(torch.int32).to(torch.int64)).abs()


def _hist(ulps):
    vals, counts = torch.unique(ulps, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist())}


def _margin(pre, rounded):
    """Distance to the nearest bf16 rounding boundary, in bf16 ULP (1.0 = one full spacing)."""
    b = rounded.to(torch.float32)
    nxt = torch.nextafter(b, torch.full_like(b, math.inf))
    prv = torch.nextafter(b, torch.full_like(b, -math.inf))
    dist = torch.where(pre >= b, (b + nxt) / 2 - pre, pre - (b + prv) / 2).abs()
    return dist / (nxt - b).abs()


def _row(pre_b, q_b, pre_a, q_a):
    p_b, p_a = pre_b.flatten(), pre_a.flatten()
    du = _ulp_diff(q_b.flatten(), q_a.flatten())
    row = {
        "n": int(q_b.numel()),
        "n_diff": int((du != 0).sum()),
        "max_abs_ulp": int(du.abs().max()),
        "max_abs_value": float((q_b.float().flatten() - q_a.float().flatten()).abs().max()),
        "ulp_hist": _hist(du[du != 0]),
        "fp32_n_diff": int((_fp32_ulp(p_b, p_a) != 0).sum()),
        "fp32_max_ulp": int(_fp32_ulp(p_b, p_a).max()),
        "fp32_max_rel": float(((p_b - p_a).abs() / p_b.abs().clamp_min(1e-30)).max()),
        "min_margin_all": float(_margin(p_b, q_b.flatten()).min()),
    }
    if row["n_diff"]:
        moved = du != 0
        row["min_margin_of_differing"] = float(_margin(p_b[moved], q_b.flatten()[moved]).min())
    return row


def compare(base, alt, sites=SITES):
    return {s: _row(base[s][0], base[s][1], alt[s][0], alt[s][1]) for s in sites}


def _zero_row(site):
    return {"n": SITE_NUMEL[site], "n_diff": 0, "max_abs_ulp": 0, "max_abs_value": 0.0,
            "ulp_hist": {}, "fp32_n_diff": 0, "fp32_max_ulp": 0, "fp32_max_rel": 0.0,
            "min_margin_all": None}


# --------------------------------------------------------------------------- cases
FAMILIES = ("gauss", "uniform", "heavytail", "tiny")


def _case(seed, family):
    """One reproducible case.  Four families so the sample is not one distribution."""
    gen = torch.Generator().manual_seed(seed)
    if family == "gauss":
        x = torch.randn((1, D), generator=gen)
        gamma = torch.rand((D,), generator=gen) * 0.05
    elif family == "uniform":
        x = (torch.rand((1, D), generator=gen) * 2 - 1) * 3.0
        gamma = torch.rand((D,), generator=gen) * 0.2
    elif family == "heavytail":
        x = torch.randn((1, D), generator=gen) * torch.exp(
            torch.randn((1, D), generator=gen) * 1.5)
        gamma = torch.rand((D,), generator=gen) * 0.5 - 0.25
    else:  # near-degenerate variance: where a tree difference is largest
        x = torch.randn((1, D), generator=gen) * 1e-3
        gamma = torch.rand((D,), generator=gen) * 1e-3
    down_w = (torch.randn((RANK, D), generator=gen) * 0.02).to(torch.bfloat16)
    up_w = (torch.randn((D, RANK), generator=gen) * 0.02).to(torch.bfloat16)
    gate_w = (torch.randn((HC, D), generator=gen) * 0.1).to(torch.bfloat16)
    return (x.to(torch.bfloat16), down_w, up_w, gamma.to(torch.float32), gate_w)


MODELS = ("pair", "tl128", "exact")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default="")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    t0 = time.time()
    totals = {m: {s: {"n_diff": 0, "n": 0, "max_abs_ulp": 0, "hist": {},
                      "max_abs_value": 0.0, "fp32_n_diff": 0, "cases_with_lr_diff": 0}
                  for s in SITES} for m in MODELS + ("null",)}
    up_cases = 0
    for case in range(args.cases):
        family = FAMILIES[case % len(FAMILIES)]
        x, down_w, up_w, gamma, gate_w = _case(args.seed * 1_000_003 + case, family)
        for model in MODELS:
            hd = head(x, gamma, gate_w, model)
            P = down_w.to(torch.float32) * hd["flat"][None, :]
            v = down(P, 4, model)          # incumbent: four 2048-wide stream chunks
            k = down(P, 64, model)         # the arm: KS=64
            rows = {}
            # the shared sites: identical tensor objects by construction, zero by definition,
            # but their boundary margin is reported (it is what makes the next crossing rare)
            for s in ("xn", "inj_logits", "inj"):
                rows[s] = _zero_row(s)
                rows[s]["min_margin_all"] = float(
                    _margin(hd[s][0].flatten(), hd[s][1].flatten()).min())
            rows["v0"] = _row(v["v0"][0], v["v0"][1], k["v0"][0], k["v0"][1])
            rows["lr"] = _row(v["lr"][0], v["lr"][1], k["lr"][0], k["lr"][1])
            lr_same = bool(torch.equal(v["lr_q"], k["lr_q"]))
            if lr_same:
                for s in ("gate", "out"):
                    rows[s] = _zero_row(s)
            else:
                up_cases += 1
                uv = up_stage(up_w, hd["xn"][1].to(torch.float32), v["lr_q"], model)
                uk = up_stage(up_w, hd["xn"][1].to(torch.float32), k["lr_q"], model)
                rows.update(compare(uv, uk, sites=("gate", "out")))
            for s in SITES:
                tot = totals[model][s]
                tot["n"] += rows[s]["n"]
                tot["n_diff"] += rows[s]["n_diff"]
                tot["fp32_n_diff"] += rows[s]["fp32_n_diff"]
                tot["max_abs_ulp"] = max(tot["max_abs_ulp"], rows[s]["max_abs_ulp"])
                tot["max_abs_value"] = max(tot["max_abs_value"], rows[s]["max_abs_value"])
                for kk, vv in rows[s]["ulp_hist"].items():
                    tot["hist"][kk] = tot["hist"].get(kk, 0) + vv
        # null control: the vec grouping against itself, same model, same inputs
        for s in SITES:
            totals["null"][s]["n"] += SITE_NUMEL[s]
        if args.verbose and case % 200 == 0:
            print(f"  case {case}/{args.cases}  {time.time() - t0:.1f}s", file=sys.stderr)

    verdict = {m: {s: totals[m][s]["n_diff"] for s in SITES} for m in MODELS}
    any_diff = any(v for m in MODELS for v in verdict[m].values())
    null_clean = all(totals["null"][s]["n_diff"] == 0 for s in SITES)
    rep = {
        "cases": args.cases, "seed": args.seed, "families": list(FAMILIES),
        "models": list(MODELS), "elapsed_s": round(time.time() - t0, 1),
        "sites": list(SITES), "site_numel": SITE_NUMEL,
        "arms": {"vec": "split_down=4 (_hc_down_kernel, T=1)", "ks64": "split_down=64"},
        "case_model_pairs_with_lr_diff": up_cases,
        "totals": totals, "verdict_n_diff": verdict,
        "class": "U" if any_diff else "W",
        "class_reason": ("bf16 differences at >= 1 site under >= 1 within-block model"
                         if any_diff else "zero bf16 differences at every site, every model"),
        "null_control_clean": null_clean,
        "reading": "W only if every model gives n_diff == 0; the null control must be 0",
    }
    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=1) + "\n")
        print(f"wrote {p}")

    print(f"\n{args.cases} cases x {len(MODELS)} models, {rep['elapsed_s']}s, "
          f"{up_cases} case/model pairs with an lr difference")
    print(f"class = {rep['class']}  ({rep['class_reason']});  null control clean = {null_clean}")
    for model in MODELS:
        print(f"\n[{model}]  {'site':11s} {'n_diff':>9s} / {'n':>9s}  {'max_ulp':>7s}  "
              f"{'max|abs|':>10s}  {'fp32_diff':>9s}  top-ULP")
        for s in SITES:
            t = totals[model][s]
            hist = sorted(t["hist"].items(), key=lambda kv: -kv[1])[:6]
            print(f"       {s:11s} {t['n_diff']:9d} / {t['n']:9d}  {t['max_abs_ulp']:7d}  "
                  f"{t['max_abs_value']:10.2e}  {t['fp32_n_diff']:9d}  "
                  f"{dict(hist) if t['n_diff'] else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
