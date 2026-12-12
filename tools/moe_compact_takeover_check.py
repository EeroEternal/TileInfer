#!/usr/bin/env python
"""Bitwise check of the MoE compact takeover against the vendor's own GEMM methods.

This exercises the *real* takeover functions (guards, workspace, pad, unpad) rather than
the ad-hoc kernels: a stub ``self`` supplies exactly the four attributes the vendor's
``apply_gmm1`` / ``apply_gmm2`` touch (``moe.has_bias``, ``get_mlp_weights``,
``_maybe_transpose``, ``_lora_routing``), so no vLLM engine is needed.

Run on device with, e.g.::

    tools/device_lane.py --cards 1 -- bash -c 'source ./run_env_cannimage.sh && \
        .work/qwen4/venv/bin/python tools/moe_compact_takeover_check.py'
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import torch
import torch_npu

# The takeover lives in the research tree on purpose: commit 6b8f9cb made the production
# package forbid any dependency on ``research/``.  ``research/src/tileinfer`` is a *namespace*
# portion without ``__init__.py``, and the installed ``tileinfer`` is a regular package, so
# PEP 420 makes the regular package win no matter the sys.path order -- ``import
# tileinfer.integrations`` can never resolve.  Load the module by path instead; that keeps the
# "production never imports research" rule intact while leaving this check reproducible.
_RESEARCH_MODULE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "research",
    "src",
    "tileinfer",
    "integrations",
    "moe_compact.py",
)
if not os.path.exists(_RESEARCH_MODULE):
    raise SystemExit(f"missing research takeover module: {_RESEARCH_MODULE}")
_spec = importlib.util.spec_from_file_location("_ti_moe_compact", _RESEARCH_MODULE)
mc = importlib.util.module_from_spec(_spec)
sys.modules["_ti_moe_compact"] = mc
_spec.loader.exec_module(mc)

E, H, I = 256, 2048, 256
LAYERS = 40


class _Moe:
    has_bias = False


class _Layer:
    def __init__(self, w1, w2):
        self.w13_weight = w1
        self.w2_weight = w2


class _Stub:
    """Minimal stand-in for ``AscendUnquantizedFusedMoEMethod``."""

    def __init__(self, w1, w2):
        self.moe = _Moe()
        self._lora_routing = None
        self.lora_context = None
        self._layer = _Layer(w1, w2)

    def get_mlp_weights(self, layer):
        return layer.w13_weight, layer.w2_weight

    @staticmethod
    def _maybe_transpose(weight, need_trans: bool):
        # The kernel indexes the *stored* [E, N, K] layout, which is what the vendor keeps
        # on the layer; the vendor transposes only for its own GMM call.
        return weight.transpose(1, 2) if need_trans else weight


def _mlp_input(stub, x, group_list, rows):
    from vllm_ascend.ops.fused_moe.dataclass.moe_mlp import MoEMlpComputeInput

    return MoEMlpComputeInput(
        hidden_states=x,
        group_list=group_list,
        group_list_type=1,
        dynamic_scale=None,
        topk_scales=None,
        weights=object(),
        quant=object(),
        fusion=False,
        layer=stub._layer,
        need_trans=True,
    )


def _bench(f, n=20):
    for _ in range(5):
        f()
    torch.npu.synchronize()
    best = 1e9
    for _ in range(5):
        a = torch.npu.Event(enable_timing=True)
        b = torch.npu.Event(enable_timing=True)
        a.record()
        for _ in range(n):
            f()
        b.record()
        torch.npu.synchronize()
        best = min(best, a.elapsed_time(b) / n * 1000)
    return best


def _per_call_graph(f):
    """Cost per call with launch overhead amortised: (T(20) - T(1)) / 19."""
    times = {}
    for n in (1, 20):
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            for _ in range(n):
                f()
        torch.npu.synchronize()
        best = 1e9
        for _ in range(5):
            a = torch.npu.Event(enable_timing=True)
            b = torch.npu.Event(enable_timing=True)
            a.record()
            for _ in range(10):
                g.replay()
            b.record()
            torch.npu.synchronize()
            best = min(best, a.elapsed_time(b) / 10 * 1000)
        times[n] = best
    return (times[20] - times[1]) / 19.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--pool", type=int, default=0, help="distinct experts to draw from")
    args = ap.parse_args()

    dev = "npu"
    torch.manual_seed(0)
    w1 = (torch.randn((E, H, 2 * I), dtype=torch.float32) * 0.02).to(dev).to(torch.bfloat16)
    w2 = (torch.randn((E, I, H), dtype=torch.float32) * 0.02).to(dev).to(torch.bfloat16)
    # By the time apply_gmm1 runs, the layer holds the *post-loading* layout [E, N, K]
    # (process_weights_after_loading transposes the checkpoint's [E, K, N]); need_trans
    # then turns it back into [E, K, N] for the vendor GMM, while this kernel indexes the
    # stored [E, N, K] directly.
    stub = _Stub(w1.transpose(1, 2).contiguous(), w2.transpose(1, 2).contiguous())
    vendor_gmm1, vendor_gmm2 = stub.__class__.__dict__.get("apply_gmm1"), None

    # The vendor implementations live on the vllm-ascend class; borrow the unbound
    # functions so both arms run the *same* code shape.
    from vllm_ascend.ops.fused_moe.routed_experts import AscendUnquantizedFusedMoEMethod as U

    vendor_gmm1 = U.apply_gmm1
    vendor_gmm2 = U.apply_gmm2
    # install() so the takeover functions have their saved originals; the vendor
    # references above are captured *before* the patch, which is what lets both arms run.
    import os

    os.environ.setdefault("TILEINFER_OPS", "moe")
    if not mc.install():
        print(f"install failed: {mc.status()['disabled_reason']}")
        return 2

    ok = True
    for rows in args.rows:
        pool = args.pool or max(4, rows // 2)
        ids = torch.randint(0, pool, (rows,), dtype=torch.int64, device=dev)
        cnt = torch.bincount(ids, minlength=E)
        r = int(cnt.sum())
        group_list = cnt  # vendor GMM requires int64; the takeover casts internally
        x = (torch.randn((r, H), dtype=torch.float32) * 0.1).to(dev).to(torch.bfloat16)

        report = mc.prewarm([(r, H, I, E)])
        if report["failed"]:
            print(f"prewarm failed: {report['failed']}")
            return 2

        inp = _mlp_input(stub, x, group_list, r)
        ref1 = vendor_gmm1(stub, inp)
        got1 = mc._takeover_apply_gmm1(stub, inp)
        eq1 = torch.equal(ref1, got1)

        a = torch_npu.npu_swiglu(ref1.unsqueeze(0)).squeeze(0)
        inp2 = _mlp_input(stub, a, group_list, r)
        ref2 = vendor_gmm2(stub, inp2, a, None)
        got2 = mc._takeover_apply_gmm2(stub, inp2, a, None)
        eq2 = torch.equal(ref2, got2)

        ok = ok and eq1 and eq2
        print(f"rows={r:3d} E_hit={int((cnt > 0).sum()):3d} | gmm1 bitwise {eq1} "
              f"(max|d|={float((ref1.float() - got1.float()).abs().max()):.2e}) | "
              f"gmm2 bitwise {eq2} (max|d|={float((ref2.float() - got2.float()).abs().max()):.2e})")

        t_v1 = _per_call_graph(lambda: vendor_gmm1(stub, inp))
        t_b1 = _per_call_graph(lambda: mc._takeover_apply_gmm1(stub, inp))
        t_v2 = _per_call_graph(lambda: vendor_gmm2(stub, inp2, a, None))
        t_b2 = _per_call_graph(lambda: mc._takeover_apply_gmm2(stub, inp2, a, None))
        save = (t_v1 - t_b1 + t_v2 - t_b2) * LAYERS / 1000.0
        print(f"          gmm1 {t_v1:6.2f} vs {t_b1:6.2f} | gmm2 {t_v2:6.2f} vs {t_b2:6.2f} "
              f"us => {save:.3f} ms/step")

    st = mc.status()
    # A fallback would still compare "bitwise" (it *is* the vendor), so the head count must
    # be checked too: every call in this loop must have been a real takeover.
    took = st["took_over"] == st["calls"] and st["calls"] > 0
    print(f"SUM takeover bitwise ok={ok} | every call taken over: {took} | status={st}")
    ok = ok and took
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
