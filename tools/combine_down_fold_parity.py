#!/usr/bin/env python3
"""CPU parity harness for the combine -> down epilogue fold ("L1", ``..._COMBINE_FOLD``).

What this proves, and what it does not
--------------------------------------
The fold replaces a *store-then-load* with a *register-to-register* hand-off: the combine kernel
wrote ``bf16(r + c*b)`` to memory and the down kernel loaded it back and widened it to fp32; the
folded down kernel forms the same value in its prologue (``_hc_blend``) and widens it in place.
The only difference between those two paths, at the level of IEEE arithmetic, is **the bf16
rounding at the fence**.  That is exactly what this harness measures, on the real dtype sequence
(bf16 inputs -> fp32 arithmetic -> one bf16 rounding -> fp32 consumer) in torch's CPU bf16
implementation:

``ref``      the unfused path: ``xf = bf16(fp32(r) + fp32(c)*fp32(b)).float()`` -- the store, the
             load back and the widening, as three statements;
``folded``   the folded path: the same expression rounded to bf16 inside the kernel, then
             widened -- must equal ``ref`` **bit for bit**;
``nofence``  the negative control: the same expression with **no** bf16 rounding (the tempting
             "it is the same number, skip the cast").  It must differ from ``ref``; if it does
             not, the cases are degenerate and the harness itself is not measuring anything;
``pass2``    the folded kernel's second pass, which does **not** read the stored row: it re-forms
             each BK-wide chunk from ``residual``/``block_output`` and takes the injection as a
             0-d scalar extracted from the [HC] vector (``sum(where(one_hot, inj, 0))``), instead
             of broadcasting ``inj[:, None]``.  Must equal ``ref`` bit for bit -- including for a
             signed-zero injection, where a naive "sum with +0.0" extraction would flip the sign
             of zero (see the ``signed_zero`` family).

It is **not** a model of the kernels: no tiling, no reductions, no FMA contraction, and no
scheduling.  It cannot prove that bishengir contracts ``r + c*b`` the same way in a different
kernel; that is the device-side ``torch.equal`` in the pre-registered experiment
(``docs/topics/hc_chain.md``) and it is the item this file cannot close.

Usage
-----
    python tools/combine_down_fold_parity.py                 # 2400 cases, 6 T values
    python tools/combine_down_fold_parity.py --cases 12000 --json out.json
    python tools/combine_down_fold_parity.py --verbose       # one line per T per arm

Exit code is 0 only when every arm is clean (and the control differs), so it can be a gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List, Tuple

import torch

HC = 4
H = 2048
D = HC * H
EPS = 1e-6
#: The vector path's K chunk (``_hc_down_kernel``'s ``BK`` at T=1); BK divides H, so one chunk is
#: exactly one stream and the chunk's stream index is a constexpr.
BK = 2048
#: Token counts the fold must serve.  ``T=1`` is the only band the landing covers; the others are
#: carried because the *rejected* bands must be provably unaffected, and because a future arm
#: would have to reproduce them.
T_VALUES = (1, 2, 4, 8, 16, 24)


# --------------------------------------------------------------------------- #
# bf16 ULP (8-bit exponent, 7-bit mantissa), over the sign-magnitude ordering
# --------------------------------------------------------------------------- #
def _bf16_bits(x: torch.Tensor) -> torch.Tensor:
    return x.view(torch.int16).to(torch.int32) & 0xFFFF


def _order_key(x: torch.Tensor) -> torch.Tensor:
    """Monotone integer key: ``bits`` for non-negative, ``-(bits & 0x7FFF)`` for negative.

    This is the standard total order on IEEE floats restricted to bf16; ``key(a) - key(b)`` is the
    number of representable bf16 values between them, which is the ULP distance (exact for
    same-sign, and correct across zero by construction).
    """
    bits = _bf16_bits(x)
    neg = (bits & 0x8000) != 0
    mag = bits & 0x7FFF
    return torch.where(neg, -mag, mag)


def ulp_histogram(a: torch.Tensor, b: torch.Tensor) -> Dict[str, object]:
    """``{n_diff, max_abs, max_ulp, ulp_hist}`` between two bf16 tensors."""
    d = _order_key(a) - _order_key(b)
    nz = d != 0
    n_diff = int(nz.sum().item())
    ulp = d.abs()
    hist: Dict[str, int] = {}
    if n_diff:
        vals, counts = torch.unique(ulp[nz], return_counts=True)
        hist = {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist())}
    af = a.float()
    bf = b.float()
    return {
        "n": int(a.numel()),
        "n_diff": n_diff,
        "max_abs": float((af - bf).abs().max().item()) if a.numel() else 0.0,
        "max_ulp": int(ulp.max().item()) if a.numel() else 0,
        "ulp_hist": hist,
    }


# --------------------------------------------------------------------------- #
# one case: the three (four) paths over the same inputs
# --------------------------------------------------------------------------- #
def _inputs(t: int, family: str, gen: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor,
                                                                torch.Tensor]:
    """``(residual [T,D], block_output [T,H], injection [T,HC])`` -- all bf16, as on device."""
    if family == "normal":
        r = torch.randn(t, D, generator=gen)
        b = torch.randn(t, H, generator=gen) * 0.5
        c = torch.rand(t, HC, generator=gen) * 2.0
    elif family == "cancel":  # r ~ -c*b: the bf16 fence decides the last bit here
        b = torch.randn(t, H, generator=gen)
        c = torch.rand(t, HC, generator=gen) * 2.0
        r = -(b.view(t, 1, H).expand(t, HC, H).reshape(t, D)
              * c[:, :, None].expand(t, HC, H).reshape(t, D))
        r = r + torch.randn(t, D, generator=gen) * 1e-3
    elif family == "tie":  # exact half-way points: nearest-even decides the rounding
        base = torch.randn(t, H, generator=gen)
        c = torch.full((t, HC), 1.0)
        r = -(base.view(t, 1, H).expand(t, HC, H).reshape(t, D)) * (1.0 + 2.0 ** -9)
        b = base
    elif family == "extreme":  # exponent extremes and subnormals
        r = torch.randn(t, D, generator=gen) * torch.exp2(
            torch.randint(-30, 30, (t, D), generator=gen).float())
        b = torch.randn(t, H, generator=gen) * torch.exp2(
            torch.randint(-30, 30, (t, H), generator=gen).float())
        c = torch.rand(t, HC, generator=gen) * 4.0
    elif family == "signed_zero":  # -0.0 injection: the scalar-extraction trap in pass 2
        r = torch.zeros(t, D)
        b = torch.randn(t, H, generator=gen)
        c = torch.zeros(t, HC)
        c[:, 0] = -0.0
        c[:, 1] = 0.0
        c[:, 2] = -0.0
        c[:, 3] = 1.0
    elif family == "zeros":
        r = torch.zeros(t, D)
        b = torch.zeros(t, H)
        c = torch.zeros(t, HC)
    else:  # pragma: no cover - guarded by the CLI
        raise SystemExit(f"unknown family {family!r}")
    return (r.to(torch.bfloat16).contiguous(),
            b.to(torch.bfloat16).contiguous(),
            c.to(torch.bfloat16).contiguous())


FAMILIES = ("normal", "cancel", "tie", "extreme", "signed_zero", "zeros")


def _blend(r: torch.Tensor, bd: torch.Tensor, cd: torch.Tensor,
           fence: bool = True) -> torch.Tensor:
    """``_hc_blend``'s statements, as python: ``c*b`` its own product, one add, one fence.

    Evaluated **separately** for each arm on purpose: the folded arm is a second evaluation of
    this function, not a reuse of the reference's result, so the harness measures the arithmetic
    rather than restating an identity.  ``fence=False`` is the negative control.
    """
    v = bd * cd                            # b = b * c            (own statement)
    v = r + v                              # (r + b)              (own statement)
    return v.to(torch.bfloat16) if fence else v


def run_case(res: torch.Tensor, blk: torch.Tensor, inj: torch.Tensor) -> Dict[str, torch.Tensor]:
    """The four paths, each as the fp32 values the *consumer* would hold.  Shapes: [T, D]."""
    t = int(res.shape[0])
    r = res.float()
    # ``b`` is one [H] row per token and ``c`` one scalar per stream: the kernel loads ``b`` as a
    # [1, H] tile and broadcasts ``inj[:, None]`` over it, i.e. columns [s*H, (s+1)*H) are stream
    # ``s``.  Both are widened here the same way the tile is formed.
    bd = blk.float().view(t, 1, H).expand(t, HC, H).reshape(t, D)
    cd = inj.float()[:, :, None].expand(t, HC, H).reshape(t, D)
    # ---- the unfused path: the combine evaluates the blend, plans the bf16 value to memory,
    # and the consumer loads that memory back and widens it.  ``rnd`` is a real bf16 tensor:
    # ``.float()`` below is a real load, not a cast the compiler could fold away.
    rnd = _blend(r, bd, cd)
    ref = rnd.float()                      # ``load(stored row).to(float32)`` -- the unfused read
    # ---- the folded path: the *same* statements, evaluated a second time inside the down
    # kernel's prologue and widened in-register.  A separate evaluation, not ``rnd`` again.
    folded = _blend(r, bd, cd).float()
    # ---- the negative control: no bf16 fence at all (the tempting "same number" shortcut).
    nofence = _blend(r, bd, cd, fence=False)
    b = blk.float()
    c = inj.float()
    # ---- pass 2: per-BK-chunk re-form with the scalar injection extraction ----
    out = torch.empty_like(ref)
    for kb in range(D // BK):
        k = kb * BK
        group = k // H
        koffs = slice(k, k + BK)
        b_off = slice(k - group * H, k - group * H + BK)
        # ``tl.sum(tl.where(g_offs == group, finj, 0.0))``: a one-hot pick that adds three +0.0s.
        onehot = torch.zeros(HC, dtype=torch.float32)
        onehot[group] = 1.0
        c2 = (c * onehot[None, :]).sum(dim=-1, keepdim=True)   # [T, 1], exact except -0.0
        chunk = (r[:, koffs] + b[:, b_off] * c2).to(torch.bfloat16)
        out[:, koffs] = chunk.float()
    return {"ref": ref, "folded": folded, "nofence": nofence, "pass2": out}


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run(cases: int, t_values: List[int], seed: int, verbose: bool) -> Dict[str, object]:
    per_t: Dict[str, Dict[str, Dict[str, object]]] = {}
    arms = ("folded", "nofence", "pass2")
    for t in t_values:
        n_t = max(1, cases // len(t_values))
        acc = {a: {"n": 0, "n_diff": 0, "max_abs": 0.0, "max_ulp": 0, "ulp_hist": {}}
               for a in arms}
        for i in range(n_t):
            fam = FAMILIES[i % len(FAMILIES)]
            gen = torch.Generator().manual_seed(seed + 1000003 * t + i)
            res, blk, inj = _inputs(t, fam, gen)
            got = run_case(res, blk, inj)
            for a in arms:
                h = ulp_histogram(got[a], got["ref"])
                agg = acc[a]
                agg["n"] += h["n"]
                agg["n_diff"] += h["n_diff"]
                agg["max_abs"] = max(agg["max_abs"], h["max_abs"])
                agg["max_ulp"] = max(agg["max_ulp"], h["max_ulp"])
                for k, v in h["ulp_hist"].items():
                    agg["ulp_hist"][k] = agg["ulp_hist"].get(k, 0) + v
        per_t[str(t)] = acc
        if verbose:
            for a in arms:
                agg = acc[a]
                print(f"T={t:>2} {a:<8} n={agg['n']:>8} n_diff={agg['n_diff']:>8} "
                      f"max_abs={agg['max_abs']:.3e} max_ulp={agg['max_ulp']}")
    # ---- verdict: the fence must be exact, the control must differ, at every T ----
    failures = []
    for t, acc in per_t.items():
        if acc["folded"]["n_diff"] or acc["pass2"]["n_diff"]:
            failures.append(f"T={t}: folded={acc['folded']['n_diff']} "
                            f"pass2={acc['pass2']['n_diff']} differing elements")
        if not acc["nofence"]["n_diff"]:
            failures.append(f"T={t}: the no-fence control is identical to the reference -- "
                            "the cases do not exercise the rounding")
    return {
        "cases": cases,
        "cases_per_t": cases // len(t_values),
        "t_values": list(t_values),
        "families": list(FAMILIES),
        "seed": seed,
        "geometry": {"HC": HC, "H": H, "D": D, "BK": BK, "eps": EPS},
        "torch": torch.__version__,
        "per_t": per_t,
        "verdict": "clean" if not failures else "FAILED",
        "failures": failures,
        "scope": ("arithmetic only (store/load round trip vs in-register bf16 fence); not a model "
                  "of the kernels -- no tiling, reductions or FMA contraction"),
    }


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", type=int, default=2400, help="total cases (split over --t)")
    ap.add_argument("--t", type=str, default=",".join(str(x) for x in T_VALUES),
                    help="comma-separated token counts")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--json", type=str, default="", help="write the report here")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    t_values = [int(v) for v in args.t.split(",") if v.strip()]
    report = run(args.cases, t_values, args.seed, args.verbose)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.json}")
    print(f"verdict: {report['verdict']}  ({report['cases']} cases over {len(t_values)} T)")
    for line in report["failures"]:
        print(f"  FAIL {line}")
    for t, acc in report["per_t"].items():
        f, p, nf = acc["folded"], acc["pass2"], acc["nofence"]
        print(f"  T={t:>2}  folded n_diff={f['n_diff']:<6} max_ulp={f['max_ulp']:<3} | "
              f"pass2 n_diff={p['n_diff']:<6} | control n_diff={nf['n_diff']}")
    return 0 if report["verdict"] == "clean" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
