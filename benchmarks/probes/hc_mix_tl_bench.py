"""Isolated 3-arm microbench: CANN ``text_gated_residual`` vs the Triton ``hc_mix`` vs the
four-phase TileLang ``hc_mix_tl`` (``stats``/``down``/``reduce``/``up``).

Same weights (layer 0 of the real checkpoint), same inputs, adjacent runs, one process.

    .work/qwen4/venv/bin/python benchmarks/probes/hc_mix_tl_bench.py --ts 8,64

Verdict rule from the立项 note: T=8 <= 18.7 us -> go; 18.7-21.98 -> do not migrate;
> 21.98 -> dead.  (32.93 us = the vendor operator, 21.98 us = the two Triton kernels.)

The TileLang arm is handed the real ``x`` (``T`` rows).  The rewrite's token dimension is
symbolic and every phase's grid is ``ceil(T / block) * k``, so there is no pad buffer and no
pad copy: the phase launches are the operator's cost, measured directly.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import torch

ROOT = pathlib.Path("/home/userlist/zxs/TileInfer")
sys.path.insert(0, str(ROOT))

MODEL = "/home/models/Qwen4-35B-A3B"
NS = "model.language_model.layers.0.attn_hyper_connection"
HC, H, RANK, D = 4, 2048, 256, 8192


def load_weights():
    from safetensors import safe_open
    import json as _json

    index = _json.load(open(f"{MODEL}/model.safetensors.index.json"))["weight_map"]
    wanted = {
        "gamma": f"{NS}.hc_norm.weight",
        "down": f"{NS}.input_mix_weight_down.weight",
        "up": f"{NS}.input_mix_weight_up.weight",
        "gate": f"{NS}.block_inject_weight.weight",
    }
    files: dict = {}
    for key, name in wanted.items():
        files.setdefault(index[name], []).append((key, name))
    out = {}
    for shard, items in files.items():
        with safe_open(f"{MODEL}/{shard}", framework="pt") as f:
            for key, name in items:
                out[key] = f.get_tensor(name)
    return out


def _load_cann_op():
    from cann_ops_transformer.ops.mhc.text_gated_residual.text_gated_residual import (  # noqa: F401
        text_gated_residual_op_builder,
    )

    return torch.ops.cann_ops_transformer.text_gated_residual


def cann_mix(x, down, up, gamma, gate, eps):
    outputs = torch.ops.cann_ops_transformer.text_gated_residual(
        x.unsqueeze(0), down, up, w_gate=gate, channels=HC, gamma=gamma, eps=eps,
        need_backward=False,
    )
    return outputs[0].squeeze(0), (outputs[1].squeeze(0) if gate is not None else None)


def _flat_pair(a: torch.Tensor, b: torch.Tensor):
    """Flatten to 1-D of equal length; the operators disagree about padding widths."""
    a = a.contiguous().flatten()
    b = b.contiguous().flatten()
    n = min(a.numel(), b.numel())
    return a[:n], b[:n]


def ulp_stats(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = _flat_pair(a, b)
    cast = a.dtype != b.dtype
    if cast:   # the CANN operator returns the injection in fp32
        a, b = a.to(torch.bfloat16), b.to(torch.bfloat16)
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    ak = torch.where(ai >= 0, ai, 0x8000 - ai)
    bk = torch.where(bi >= 0, bi, 0x8000 - bk) if False else torch.where(bi >= 0, bi, 0x8000 - bi)
    d = (ak - bk).abs()
    total = d.numel()
    hist = {str(k): int((d == k).sum().item()) for k in (0, 1, 2, 4, 8, 16)}
    hist[">16"] = int((d > 16).sum().item())
    hist["max"] = int(d.max().item())
    hist["mean"] = float(d.float().mean().item())
    hist["exact_frac"] = hist["0"] / total
    hist["le1_frac"] = (hist["0"] + hist["1"]) / total
    hist["dtype_cast"] = bool(cast)
    return hist


def diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    af, bf = _flat_pair(a.float(), b.float())
    absd = (af - bf).abs()
    rel = absd / bf.abs().clamp_min(1e-30)
    cos = torch.nn.functional.cosine_similarity(
        af.flatten().unsqueeze(0), bf.flatten().unsqueeze(0)).item()
    q = torch.quantile(rel.flatten().float().clamp_max(1e4),
                       torch.tensor([0.5, 0.999], device=rel.device, dtype=torch.float32))
    return {
        "max_abs": float(absd.max().item()),
        "mean_abs": float(absd.mean().item()),
        "rel_p50": float(q[0].item()),
        "rel_p99_9": float(q[1].item()),
        "cosine": cos,
    }


def time_calls(fn, iters=50, warmup=15):
    for _ in range(warmup):
        fn()
    torch.npu.synchronize()
    s = torch.npu.Event(enable_timing=True)
    e = torch.npu.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.npu.synchronize()
    return s.elapsed_time(e) * 1000.0 / iters


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ts", default="8,64")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--json", default="")
    ap.add_argument("--gated", action="store_true", default=True)
    ap.add_argument("--no-gate", dest="gated", action="store_false")
    args = ap.parse_args()

    _load_cann_op()
    import tileinfer.providers.capability.hc_mix as tri_mod
    from tileinfer.providers.capability import hc_mix_tl as tl_mod
    from tileinfer.models.qwen4_hc import hc_mix_torch

    w = load_weights()
    down = w["down"].to("npu:0").contiguous()
    up = w["up"].to("npu:0").contiguous()
    gamma = w["gamma"].to("npu:0").float().contiguous()
    gate = w["gate"].to("npu:0").contiguous() if args.gated else None
    print(f"weights down{tuple(down.shape)} up{tuple(up.shape)} gamma{tuple(gamma.shape)} "
          f"gate{tuple(gate.shape) if gate is not None else None}", flush=True)
    print(f"triton available={tri_mod.available()} {tri_mod.unavailable_reason()}", flush=True)
    print(f"tilelang available={tl_mod.available()} {tl_mod.unavailable_reason()}", flush=True)

    eps = 1e-6
    report = {"gated": args.gated, "rows": []}
    for t in [int(v) for v in args.ts.split(",")]:
        torch.manual_seed(1234 + t)
        x = torch.randn(t, D, dtype=torch.bfloat16, device="npu:0")
        cfg = tl_mod.cfg_for(t, narrow=False, has_gate=gate is not None)
        srow: dict = {"T": t, "cfg": cfg.__dict__, "bm": cfg.bm}

        # ---------------- build every arm and check it agrees ----------------
        out = {}
        out["vendor"] = cann_mix(x, down, up, gamma, gate, eps)
        out["triton"] = tri_mod.hc_mix(x, down, up, gamma, eps, gate)
        out["tilelang"] = tl_mod.hc_mix_tl(x, down, up, gamma, eps, gate, narrow=False)
        print(f"[T={t}] injection shapes: " + ", ".join(
            f"{k}={tuple(v[1].shape) if v[1] is not None else None}"
            for k, v in out.items()), flush=True)
        out["torch_fp32"] = hc_mix_torch(
            x, down, up, gamma, eps, gate, HC, style="fp32")
        torch.npu.synchronize()
        for arm, (mix, inj) in out.items():
            assert not torch.isnan(mix.float()).any(), f"{arm} produced NaN at T={t}"

        # Output coverage: hand the carrier a NaN-filled ``out`` through the public
        # buffer-reuse path; every element must come back written.  A clean ``torch.empty``
        # output cannot prove that (the garbage it starts with is usually not NaN).
        # (The old "poison every cross-phase temporary" stress belonged to the fused
        # barrier-era kernel.  The rewrite has no cross-phase temporary and its phases are
        # separate launches ordered by the stream, so that check cannot be expressed
        # through this entry point -- it is not silently dropped, it no longer applies.)
        poisoned_out = torch.full((t, H), float("nan"), dtype=torch.bfloat16,
                                  device="npu:0")
        tl_mod.hc_mix_tl(x, down, up, gamma, eps, gate, out=poisoned_out, narrow=False)
        torch.npu.synchronize()
        nan_mix = int(torch.isnan(poisoned_out.float()).sum().item())
        srow["out_nan"] = nan_mix
        srow["out_matches"] = bool(torch.equal(poisoned_out, out["tilelang"][0]))
        print(f"[T={t}] output coverage: nan={nan_mix} "
              f"identical_to_clean={srow['out_matches']}", flush=True)
        assert nan_mix == 0, f"T={t}: {nan_mix} output elements were never written"
        assert srow["out_matches"], (
            f"T={t}: the run writing into a caller-supplied buffer differs from the "
            "clean run")

        for arm, (mix, inj) in out.items():
            assert not torch.isnan(mix.float()).any(), f"{arm} produced NaN"
            if inj is not None:
                assert not torch.isnan(inj.float()).any(), f"{arm} injection NaN"

        # ---------------- precision, on the valid rows only ----------------
        prec = {}
        for a in ("vendor", "triton", "tilelang"):
            for b in ("vendor", "triton", "torch_fp32"):
                if a == b:
                    continue
                ma, mb = out[a][0][:t], out[b][0][:t]
                d = diff(ma, mb)
                d["bitwise"] = bool(torch.equal(ma, mb))
                d["ulp"] = ulp_stats(ma, mb) if ma.dtype == mb.dtype else None
                prec[f"{a}_vs_{b}"] = d
                if out[a][1] is not None and out[b][1] is not None:
                    ia, ib = out[a][1][:t], out[b][1][:t]
                    if ia.shape != ib.shape:
                        # the CANN operator returns the injection with a padded width;
                        # compare the real columns only and say so in the report
                        k = min(ia.shape[1], ib.shape[1])
                        srow.setdefault("inj_shape_note", {})[f"{a}_vs_{b}"] = [
                            list(ia.shape), list(ib.shape)]
                        ia, ib = ia[:, :k], ib[:, :k]
                    di = diff(ia, ib)
                    di["bitwise"] = bool(torch.equal(ia, ib))
                    di["ulp"] = ulp_stats(ia, ib)
                    prec[f"inj_{a}_vs_{b}"] = di
        srow["precision"] = prec
        for key in ("tilelang_vs_vendor", "tilelang_vs_triton", "triton_vs_vendor"):
            d = prec[key]
            u = d["ulp"]
            print(f"[T={t}] {key:24s} max_abs={d['max_abs']:.4e} rel_p50={d['rel_p50']:.3e} "
                  f"rel_p99.9={d['rel_p99_9']:.3e} cos={d['cosine']:.8f} "
                  f"bitwise={d['bitwise']} ULP mean={u['mean']:.2f} max={u['max']} "
                  f"exact={u['exact_frac']*100:.2f}% <=1={u['le1_frac']*100:.2f}%", flush=True)

        # ---------------- perf ----------------
        # Interleaved rounds, min-of-rounds: this box is shared with other tenants and a
        # single round can be 3-6x off (the reference script measured the same Triton arm
        # at 16.8 us and 103.3 us in two consecutive rounds).  Round-robin keeps
        # contention common to all arms; the min is the least-contended estimate.
        fns = {
            "vendor": lambda: cann_mix(x, down, up, gamma, gate, eps),
            "triton": lambda: tri_mod.hc_mix(x, down, up, gamma, eps, gate),
            "tilelang": lambda: tl_mod.hc_mix_tl(x, down, up, gamma, eps, gate,
                                                narrow=False),
        }
        rounds = {k: [] for k in fns}
        for _ in range(args.rounds):
            for k, fn in fns.items():
                rounds[k].append(time_calls(fn, args.iters, warmup=5))
        perf = {k: min(v) for k, v in rounds.items()}
        srow["perf_rounds_us"] = {k: [round(v, 2) for v in vs] for k, vs in rounds.items()}
        srow["perf_us"] = {k: round(v, 2) for k, v in perf.items()}
        srow["vs_triton_pct"] = round((perf["tilelang"] / perf["triton"] - 1) * 100, 2)
        srow["vs_vendor_pct"] = round((perf["tilelang"] / perf["vendor"] - 1) * 100, 2)
        print(f"[T={t}] us: vendor={perf['vendor']:.2f} triton={perf['triton']:.2f} "
              f"tilelang={perf['tilelang']:.2f}  (tl vs triton {srow['vs_triton_pct']:+.1f}%, "
              f"vs vendor {srow['vs_vendor_pct']:+.1f}%)", flush=True)
        for k, vs in rounds.items():
            print(f"        {k:9s} rounds: " + " ".join(f"{v:7.2f}" for v in vs), flush=True)
        report["rows"].append(srow)

    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
