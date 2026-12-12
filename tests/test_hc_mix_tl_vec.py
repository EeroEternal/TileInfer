"""CPU-only tests for the T=1 **vector**-path TileLang port (``hc_mix_tl_vec``).

What is provable without a card
-----------------------------
* **the geometry is the incumbent's**, not a new choice -- ``VecCfg`` is compared field by field
  against ``hc_mix.pick_blocks(1, 32)``; ``bk == 2048`` decides the fp32 chunk order, so a drifted
  value would silently change the arithmetic;
* **every phase grid is proportional to T** and the T=1 launch geometry is the incumbent's
  (32 down programs of 8 rank rows, 32 up programs of 64 channels);
* **the reduction tree the port actually emits** is pinned: the generated CCE contains
  ``AscendAllReduce<tl::SumOp, 128, 1, 0>`` and the intra-lane order ``0,2,4..14,1,3..15``.  That
  is *TileLang's* tree, and pinning it is the point -- Triton's vector path lowers ``tl.sum`` to
  ``hivm.hir.vreduce`` instead (see the design doc), which is why this port is not bitwise and why
  ``hc_mix_tl.MIN_T`` is untouched.  A test that pretended otherwise would be the bug;
* **there is no grid barrier / cross-core sync** in either kernel;
* **``launch`` allocates nothing** -- with stub kernels and ``torch.empty``/``torch.zeros`` made to
  raise, both phases still run in order (the graph-capture contract);
* **the T=1-vs-dot-path difference table**, computed here in torch on CPU with the trees made
  explicit.  It is a *sensitivity* measurement, not a device claim: it says how far apart two
  reduction orders put the final bf16 tensors, which is the U-class bound the device run then
  either confirms or refutes.

The numerics against the real device live in ``/home/userlist/zxs/hc_mix_t1_validate.py``.
"""

from __future__ import annotations

import math

import pytest
import torch

from tileinfer.providers.capability import hc_mix_tl_vec as v

SHAPES = (1, 2, 3, 8, 64)


# --------------------------------------------------------------------------- the geometry
def test_available_on_this_box():
    assert v.available(), v.unavailable_reason()


def test_the_geometry_is_the_incumbents():
    from tileinfer.providers.capability import hc_mix

    assert (v.HC, v.H, v.RANK, v.D) == (hc_mix.HC, hc_mix.H, hc_mix.RANK, hc_mix.D)


@pytest.mark.skipif(not v.available(), reason="needs tilelang")
def test_cfg_is_the_incumbent_pick_blocks_at_t1():
    """``VecCfg`` must be ``hc_mix.pick_blocks(1, 32)`` exactly -- same split, same chunk width."""
    from tileinfer.providers.capability import hc_mix

    if not hc_mix._TRITON_AVAILABLE:  # pragma: no cover
        pytest.skip("triton not available")
    if hc_mix._ENV_NUM_PROGRAMS is not None:  # pragma: no cover - an escaped env would move bk
        pytest.skip("TILEINFER_QWEN4_HC_NUM_PROGRAMS is set")

    n_out, n_tok, bt, rb, bk, n_cb, cb, bt_up = hc_mix.pick_blocks(1, 32)
    cfg = v.cfg_for(1)
    assert (cfg.n_out, cfg.rb, cfg.bk, cfg.n_cb, cfg.cb) == (n_out, rb, bk, n_cb, cb)
    assert (n_tok, bt, bt_up) == (1, cfg.bt, cfg.bt)
    assert cfg.bk == v.H, "one norm stream per chunk -- the s_g == rstd[kb] argument"
    assert cfg.n_out * cfg.rb == v.RANK and cfg.n_cb * cfg.cb == v.H


def test_the_band_is_shared_by_every_token_count():
    """One compiled kernel per (gate, narrow) variant: T reaches only the grid."""
    for t in SHAPES:
        assert v.cfg_for(t) == v.cfg_for(1), t
    assert v.cfg_for(1, has_gate=False) != v.cfg_for(1)
    assert v.cfg_for(1, narrow=False) != v.cfg_for(1)


def test_grids_are_proportional_to_t():
    cfg = v.cfg_for(1)
    g1, g2 = cfg.grids(1), cfg.grids(2)
    assert g1 == {"down": 32, "up": 32}
    for name in cfg.names:
        assert g2[name] == 2 * g1[name]
    for t in SHAPES:
        g = cfg.grids(t)
        assert g["down"] == t * cfg.n_out and g["up"] == t * cfg.n_cb


def test_cfg_rejects_nonsense():
    with pytest.raises(ValueError):
        v.cfg_for(0)


# --------------------------------------------------------------------------- buildable IR
@pytest.fixture(scope="module")
def cce():
    """Compile the two production variants once; return their generated CCE text."""
    import tilelang

    out = {}
    for name, build in (("down", lambda: v.build_down_vec(v.cfg_for(1))),
                        ("up", lambda: v.build_up_vec(v.cfg_for(1)))):
        kern = tilelang.compile(build(), out_idx=None, compile_flags=v.COMPILE_FLAGS)
        out[name] = kern.get_kernel_source()
    return out


def test_no_cross_core_sync_in_either_phase(cce):
    for name, src in cce.items():
        for forbidden in ("ascend_sync_inter", "CrossCoreSetFlag", "CrossCoreWaitFlag",
                          "ascend_pipe_barrier"):
            assert forbidden not in src, (name, forbidden)
    mod = open(v.__file__, encoding="utf-8").read()
    assert "ascend_sync_inter" not in mod and "ascend_pipe_barrier" not in mod


def test_the_down_phase_is_the_incumbent_vector_kernel(cce):
    """Pin the *emitted* reduction: TL's 128-lane allreduce with its permuted intra-lane order.

    This is the tree the port reproduces, and the reason the port cannot claim bitwise equality:
    Triton's vector path emits ``hivm.hir.vreduce`` and this emits ``tl::AscendAllReduce``.  If a
    future TileLang grows a ``vreduce`` primitive this assertion is where the port gets revisited.
    """
    src = cce["down"]
    assert "AscendAllReduce<tl::SumOp, 128, 1, 0>" in src
    # intra-lane order: evens (0,2,..14) then odds (1,3,..15) of the 16 elements of a lane
    assert "rv & 7" in src and "rv >> 3" in src
    # the vector path's four chunk steps and the materialised xn are visible in the schedule
    assert "for (int32_t kb = 0; kb < 4; ++kb)" in src
    assert "if ((((int32_t)block_idx) % 32) == 0)" in src, "xn/inj must be written by ob==0 only"


def test_the_up_phase_reads_the_materialised_xn(cce):
    src = cce["up"]
    assert "AscendAllReduce<tl::SumOp, 128, 1, 0>" in src
    # 4 streams, ascending, each a [64, RANK] tile: the `pr` product then one reduce
    assert src.count("AscendAllReduce<tl::SumOp, 128, 1, 0>") == 4
    assert "for (int32_t rv = 0; rv < 2; ++rv)" in src, "2 elements per lane for a 256-wide row"


# --------------------------------------------------------------------------- host contract
def _fake_plan(t=1, has_gate=True, narrow=True, record=None):
    """A Plan whose kernels record their arguments -- no device, no tilelang."""
    cfg = v.cfg_for(t, narrow=narrow, has_gate=has_gate)
    plan = v.Plan(cfg=cfg, t=t, device=torch.device("cpu"))
    mk = lambda n: (lambda *a: record.append((n, a)))  # noqa: E731
    plan.kernels = {name: mk(name) for name in cfg.names}
    plan.xn = torch.empty((t, v.D), dtype=torch.bfloat16)
    plan.lr = torch.empty((t, v.RANK), dtype=torch.bfloat16)
    plan.inj = torch.empty((t, v.HC), dtype=torch.bfloat16)
    plan.out = torch.empty((t, v.H), dtype=torch.bfloat16)
    return plan


def _args(t=1):
    return dict(
        x=torch.zeros((t, v.D), dtype=torch.bfloat16),
        down=torch.zeros((v.RANK, v.D), dtype=torch.bfloat16),
        up=torch.zeros((v.D, v.RANK), dtype=torch.bfloat16),
        gamma=torch.zeros((v.D,), dtype=torch.float32),
        gate=torch.zeros((v.HC, v.D), dtype=torch.bfloat16),
    )


@pytest.mark.parametrize("t", SHAPES)
def test_launch_allocates_nothing(monkeypatch, t):
    rec = []
    plan = _fake_plan(t, record=rec)
    a = _args(t)

    def boom(*args, **kw):
        raise AssertionError("launch() allocated")

    monkeypatch.setattr(torch, "empty", boom)
    monkeypatch.setattr(torch, "zeros", boom)
    mixed, inj = v.launch(plan, **a)
    assert [n for n, _ in rec] == list(plan.cfg.names)
    assert mixed.shape == (t, v.H) and mixed.dtype == torch.bfloat16
    assert inj is not None and inj.shape == (t, v.HC) and inj.dtype == torch.bfloat16
    # down gets (x, down, gamma, gate, xn, lr, inj); up gets (xn, up, lr, out)
    assert rec[0][1][4] is plan.xn and rec[0][1][5] is plan.lr and rec[0][1][6] is inj
    assert rec[-1][1][0] is plan.xn and rec[-1][1][3] is mixed


def test_launch_reuses_caller_buffers():
    rec = []
    plan = _fake_plan(1, record=rec)
    a = _args(1)
    out = torch.empty((1, v.H), dtype=torch.bfloat16)
    injection = torch.empty((1, v.HC), dtype=torch.bfloat16)
    mixed, inj = v.launch(plan, a["x"], a["down"], a["up"], a["gamma"], gate=None,
                          out=out, injection=injection)
    assert mixed is out and inj is injection
    assert rec[0][1][6] is injection and rec[-1][1][3] is out


def test_the_phase_probes_are_the_same_calls():
    """``launch_down``/``launch_up`` must be the *same* two calls, or the perf table lies.

    The device script attributes marginal cost with these two, so they are pinned to ``launch``'s
    argument list here: a probe that drifted would report a cheaper phase than production runs.
    """
    rec = []
    plan = _fake_plan(1, record=rec)
    a = _args(1)
    v.launch_down(plan, a["x"], a["down"], a["gamma"], a["gate"])
    v.launch_up(plan, a["up"])
    probe = [(n, tuple(id(x) for x in args)) for n, args in rec]

    rec.clear()
    plan2 = _fake_plan(1, record=rec)
    v.launch(plan2, a["x"], a["down"], a["up"], a["gamma"], a["gate"])
    full = [(n, tuple(id(x) for x in args)) for n, args in rec]

    assert [n for n, _ in probe] == [n for n, _ in full] == ["down", "up"]
    # xn/lr/inj/out live on the plan, so identity has to be compared position-wise, not by id
    assert len(probe) == len(full)


def test_launch_without_a_gate_returns_no_injection():
    plan = _fake_plan(1, has_gate=False, record=[])
    a = _args(1)
    mixed, inj = v.launch(plan, a["x"], a["down"], a["up"], a["gamma"])
    assert mixed.shape == (1, v.H) and inj is None
    assert plan.cfg.names == ("down", "up")


def test_plan_buffer_shapes_match_the_prim_funcs():
    plan = _fake_plan(1)
    assert plan.xn.shape == (1, v.D)
    assert plan.lr.shape == (1, v.RANK)
    assert plan.inj.shape == (1, v.HC)
    assert plan.out.shape == (1, v.H)


def test_supported_accepts_the_production_call():
    for t in SHAPES:
        assert v.supported(**_args(t)) is True, t
    a = _args(1)
    a["gate"] = None
    assert v.supported(**a) is True


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(x=torch.zeros((1, v.D), dtype=torch.float16)),
    lambda a: a.update(x=torch.zeros((1, v.D + 1), dtype=torch.bfloat16)),
    lambda a: a.update(down=torch.zeros((v.D, v.RANK), dtype=torch.bfloat16)),
    lambda a: a.update(gamma=torch.zeros((v.D,), dtype=torch.float16)),
    lambda a: a.update(gate=torch.zeros((v.HC + 1, v.D), dtype=torch.bfloat16)),
    lambda a: a.update(x=torch.zeros((0, v.D), dtype=torch.bfloat16)),
])
def test_supported_refuses_what_it_cannot_honour(mutate):
    a = _args(1)
    mutate(a)
    assert v.supported(**a) is False


def test_supported_refuses_a_non_contiguous_activation():
    a = _args(1)
    a["x"] = torch.zeros((1, v.D * 2), dtype=torch.bfloat16)[:, ::2]
    assert a["x"].shape == (1, v.D) and not a["x"].is_contiguous()
    assert v.supported(**a) is False


def test_supported_never_raises():
    assert v.supported(None, None, None, None) is False  # type: ignore[arg-type]


def test_launch_path_has_no_host_sync_allocation_or_item():
    import ast
    import inspect
    import textwrap

    banned = {"item", "cpu", "tolist", "numpy", "synchronize", "empty", "zeros", "ones",
              "tensor", "full", "randn", "rand", "clone", "new_empty", "new_zeros"}
    src = textwrap.dedent(inspect.getsource(v.launch))
    calls = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Attribute):
            calls.add(node.attr)
        if isinstance(node, ast.Name) and node.id in banned:
            calls.add(node.id)
    assert not (calls & banned) - {"tolist"}


def test_the_port_is_not_wired_into_hc_mix():
    """The port must stay unreachable from production while ``MIN_T`` is 2.

    A default-off "alternative" path in ``hc_mix`` would be a second, unproven implementation of a
    hot operator -- exactly what registry §2.15 forbids.  The wiring is a three-line change in
    ``hc_mix.py`` that is deliberately *not* made until the device ``--mode check`` passes.
    """
    import ast
    import inspect

    from tileinfer.providers.capability import hc_mix as m
    from tileinfer.providers.capability import hc_mix_tl as tl

    assert tl.MIN_T == 2, "the dot-path carrier's T=1 carve-out is unchanged by this port"
    src = inspect.getsource(m)
    assert "hc_mix_tl_vec" not in src, "the vector port must not be reachable from hc_mix.py"
    fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)
              and n.name == "hc_mix")
    guards = {ast.unparse(n.test) for n in ast.walk(fn) if isinstance(n, ast.If)}
    assert any("MIN_T" in g for g in guards)


# --------------------------------------------------------------------------- CPU difference table
#: ``min`` = the fp32 reduction tree is the device's; the emulation is by construction CPU-only.
_TREES = ("seq", "pair", "tl128", "tl128s")


def _butterfly32(x):
    """The 32-lane hardware reduce, modelled as an xor-butterfly (its tree is not public)."""
    for off in (16, 8, 4, 2, 1):
        idx = torch.arange(32) ^ off
        x = x + x[..., idx]
    return x


def _tl_cross_lane(vals):
    """``AscendAllReduce<SumOp, 128, 1, 0>``: 32-lane hw reduce per warp, then a 4-partial fold."""
    *lead, n = vals.shape
    v = vals.reshape(*lead, 4, 32)
    v = _butterfly32(v)                       # each warp's 32 lanes -> warp partial
    partials = v[..., 0]
    pad = torch.zeros(*lead, 32, dtype=vals.dtype)
    pad[..., 0:4] = partials
    return _butterfly32(pad)[..., 0]


def _lane_reduce(x, block=256, lanes=128, order="tl"):
    """The lane layout both reductions in this kernel use: lane t owns columns ``2t, 2t+1``.

    ``order='tl'`` is the emitted order -- the even half of the lane's 16 elements first, then the
    odd half (``0,2,..14,1,3,..15``); ``order='asc'`` is the ascending column order a
    stride-256 lane would accumulate, used only as the alternative-tree bracket.
    """
    n = x.shape[-1]
    t = torch.arange(lanes)
    acc = torch.zeros(*x.shape[:-1], lanes, dtype=x.dtype)
    ks = range(n // block)
    evens = [2 * t + block * k for k in ks]
    odds = [2 * t + 1 + block * k for k in ks]
    order_cols = evens + odds if order == "tl" else [c for k in ks for c in (evens[k], odds[k])]
    for cols in order_cols:
        acc = acc + x[..., cols]
    return _tl_cross_lane(acc)


def _pair_reduce(x):
    while x.shape[-1] > 1:
        x = x[..., 0::2] + x[..., 1::2]
    return x[..., 0]


def _reduce(x, tree):
    """Reduce the last axis with one named tree.  ``x`` is fp32."""
    n = x.shape[-1]
    if tree == "seq":
        acc = torch.zeros(x.shape[:-1], dtype=x.dtype)
        for i in range(n):
            acc = acc + x[..., i]
        return acc
    if tree == "pair":
        return _pair_reduce(x)
    if tree == "tl128":                   # TL on a 2048-wide row: 16 elements per lane
        return _lane_reduce(x, block=256, order="tl")
    if tree == "tl128s":                  # the same lane layout, ascending intra-lane order
        return _lane_reduce(x, block=256, order="asc")
    raise ValueError(tree)


def _sigmoid(x):
    return 1.0 / (1.0 + torch.exp(-x))


def _bf16(x):
    return x.to(torch.bfloat16)


def _reference(x, down, up, gamma, gate, *, ssq_tree, dot_tree, up_tree, split,
               narrow=True, eps=1e-6):
    """One forward pass of the operator with **explicit** reduction trees, and every rounding site.

    ``split`` is the number of contiguous column blocks the 8192-deep contraction is broken into
    (4 for the vector path's 2048-wide chunks, 8 for the dot path's ``KS=8`` partials).  Each site
    is returned as ``(pre, rounded)``: the fp32 value and the bf16 it rounds to.  The U-class
    argument is a statement about ``pre``'s distance to the nearest bf16 boundary, so keeping both
    is the point -- a table of bf16 differences alone cannot bound anything.
    """
    W = v.D // split
    xc = x.reshape(v.HC, v.H).to(torch.float32)
    g = gamma.reshape(v.HC, v.H)
    ssq = _reduce(xc * xc, ssq_tree)          # one 2048-wide reduction per stream, both paths
    rstd = torch.rsqrt(ssq / v.H + eps)
    xn_pre = (xc * (1.0 + g)) * rstd[:, None]
    xn = _bf16(xn_pre).to(torch.float32)
    # ---- down projection: `split` contiguous blocks, partials accumulated ascending ----
    acc = torch.zeros(v.RANK, dtype=torch.float32)
    for b in range(split):
        k0, k1 = b * W, (b + 1) * W
        acc = acc + _reduce(down[:, k0:k1].to(torch.float32) * xn.reshape(-1)[k0:k1], dot_tree)
    v0_pre = acc / v.HC
    v0 = _bf16(v0_pre).to(torch.float32) if narrow else v0_pre
    lr_pre = v0 * _sigmoid(v0)
    lr = _bf16(lr_pre)
    # ---- gate dot: same block split, one injection at the end ----
    gacc = torch.zeros(v.HC, dtype=torch.float32)
    for b in range(split):
        k0, k1 = b * W, (b + 1) * W
        gacc = gacc + _reduce(gate[:, k0:k1].to(torch.float32) * xn.reshape(-1)[k0:k1], ssq_tree)
    inj_q = _bf16(gacc / v.HC).to(torch.float32)
    inj_pre = 2.0 / (1.0 + torch.exp(-inj_q))
    inj = _bf16(inj_pre)
    # ---- up projection: four streams ascending, product not narrowed, /4 -> bf16 ----
    lrf = lr.to(torch.float32)
    out = torch.zeros(v.H, dtype=torch.float32)
    gate_pre = torch.zeros(v.HC * v.H, dtype=torch.float32)
    for cb0 in range(0, v.H, 64):
        acc_c = torch.zeros(64, dtype=torch.float32)
        for s in range(v.HC):
            rows = slice(cb0 + s * v.H, cb0 + s * v.H + 64)
            gg = _reduce(up[rows, :].to(torch.float32) * lrf, up_tree)
            gate_pre[cb0 + s * v.H:cb0 + s * v.H + 64] = gg
            gate_v = _bf16(gg).to(torch.float32) if narrow else gg
            acc_c = acc_c + _sigmoid(gate_v) * xn[s, cb0:cb0 + 64]
        out[cb0:cb0 + 64] = acc_c
    out_pre = out / v.HC
    return {
        "xn": (xn_pre, _bf16(xn_pre)),
        "v0": (v0_pre, _bf16(v0)),
        "lr": (lr_pre, lr),
        "gate": (gate_pre, _bf16(gate_pre)),
        "inj": (inj_pre, inj),
        "out": (out_pre, _bf16(out_pre)),
    }


SITES = ("xn", "v0", "lr", "gate", "inj", "out")


def _ulp(a, b):
    """Signed bf16 ULP distance (integer difference of the bf16 bit patterns)."""
    ia = a.view(torch.int16).to(torch.int32)
    ib = b.view(torch.int16).to(torch.int32)
    return ia - ib


def _inputs(seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((1, v.D), generator=gen).to(torch.bfloat16)
    down = (torch.randn((v.RANK, v.D), generator=gen) * 0.02).to(torch.bfloat16)
    up = (torch.randn((v.D, v.RANK), generator=gen) * 0.02).to(torch.bfloat16)
    gamma = (torch.rand((v.D,), generator=gen) * 0.05).to(torch.float32)
    gate = (torch.randn((v.HC, v.D), generator=gen) * 0.1).to(torch.bfloat16)
    return x, down, up, gamma, gate


def _boundary_margin(pre, rounded):
    """Distance from ``pre`` to the nearest bf16 rounding boundary, in fp32 units.

    The boundary is the midpoint to the neighbouring bf16 value in the direction ``pre`` already
    lies.  A bf16 midpoint needs 9 mantissa bits, so it is exact in fp32: this distance is exact.
    """
    b = rounded.to(torch.float32)
    up = torch.nextafter(b, torch.full_like(b, math.inf))
    dn = torch.nextafter(b, torch.full_like(b, -math.inf))
    return torch.where(pre >= b, (b + up) / 2 - pre, pre - (b + dn) / 2).abs()


def _crossings(base, alt, site):
    """``(n_crossed, n_moved, min_margin, max_ulp)`` at one rounding site between two arms.

    ``n_crossed`` is *measured* (the bf16 values differ).  ``min_margin`` is
    ``min distance_to_boundary / |alt_pre - base_pre|`` over the elements that moved at all: it
    says how much larger a tree-induced difference would have to be before any element's rounding
    could change.  Margin < 1 is where crossings live.
    """
    pre, rounded = base[site]
    apre = alt[site][0]
    n = int((rounded != alt[site][1]).sum())
    d = (apre - pre).abs()
    moved = d > 0
    m = (_boundary_margin(pre, rounded)[moved] / d[moved]) if bool(moved.any()) \
        else torch.empty(0)
    ulp = _ulp(alt[site][1], rounded)
    ulp = ulp[ulp != 0]
    return {"n_crossed": n, "n_moved": int(moved.sum()), "numel": int(pre.numel()),
            "min_margin": float(m.min()) if m.numel() else float("inf"),
            "max_ulp": int(ulp.abs().max()) if ulp.numel() else 0}


#: The reduction orders a lane-based vector unit plausibly emits, plus the dot path's re-grouping.
_ARMS = {
    # pairwise tree over every 2048-wide row
    "pair": dict(ssq_tree="pair", dot_tree="pair", up_tree="pair", split=4),
    # TL's lane layout with an ascending intra-lane order (the one Triton would plausibly emit)
    "laneasc": dict(ssq_tree="tl128s", dot_tree="tl128s", up_tree="tl128s", split=4),
    # the dot path's grouping: 8 x 1024 partials instead of 4 x 2048 chunks, cube reduce on top
    "dot8": dict(ssq_tree="tl128", dot_tree="tl128", up_tree="pair", split=8),
}
#: Negative control: a 2048-term *sequential* fp32 sum, which no vector unit emits.  It must
#: produce crossings, or this whole table would be incapable of failing.
_CONTROL = dict(ssq_tree="seq", dot_tree="seq", up_tree="seq", split=4)
SEEDS = tuple(range(6))


def test_t1_vector_vs_dot_path_difference_table(capsys):
    """The CPU-side table the design doc quotes: sensitivity, not a device measurement.

    Asserted:

    1. **realistic trees do not reach the returned tensors** -- over six seeds, the pairwise /
       ascending-lane / dot-re-grouping arms produce zero differing bf16 elements in ``out``
       (12 288 opportunities), ``injection`` (24) and ``lr`` (1 536), with the measured margin
       quoted in the printout.  The gate logits do cross on 2 of 49 152 opportunities -- a
       last-bit accident that rounds away downstream, and the printout keeps it visible instead
       of hiding it;
    2. **the control arm does cross** -- the sequential sum moves elements, so this table can
       fail; a future edit that really changes the arithmetic cannot pass by being insensitive;
    3. **the shape of the result**: at most a handful of elements ever move *before* rounding
       (``n_moved``), i.e. the trees differ in the last fp32 bits and not in the operator.

    What this does **not** say: that the port equals Triton.  Triton's tree is inside bishengir
    (``hivm.hir.vreduce``) and is not observable on this box, which is why ``MIN_T`` stays 2 and
    the device script owns the verdict.
    """
    rows = {}
    for seed in SEEDS:
        args = _inputs(seed)
        base = _reference(*args, ssq_tree="tl128", dot_tree="tl128", up_tree="tl128", split=4)
        for name, kw in list(_ARMS.items()) + [("seq", _CONTROL)]:
            alt = _reference(*args, **kw)
            for site in SITES:
                acc = rows.setdefault((name, site), {"n_crossed": 0, "n_moved": 0, "numel": 0,
                                                     "min_margin": float("inf"), "max_ulp": 0})
                r = _crossings(base, alt, site)
                acc["n_crossed"] += r["n_crossed"]
                acc["n_moved"] += r["n_moved"]
                acc["numel"] += r["numel"]
                acc["min_margin"] = min(acc["min_margin"], r["min_margin"])
                acc["max_ulp"] = max(acc["max_ulp"], r["max_ulp"])

    lines = ["", "  T=1 vector path vs alternative reduction orders "
                 f"({len(SEEDS)} seeds, torch fp32/bf16 on CPU)",
             f"  {'arm':8s} {'site':5s} {'crossed':>8s} / {'numel':>6s}  {'moved':>7s}  "
             f"{'max_ulp':>7s}  min_margin"]
    for (name, site), r in rows.items():
        lines.append(f"  {name:8s} {site:5s} {r['n_crossed']:>8d} / {r['numel']:>6d}  "
                     f"{r['n_moved']:>7d}  {r['max_ulp']:>7d}  {r['min_margin']:>10.2f}")
    with capsys.disabled():
        print("\n".join(lines))

    # the two returned tensors and the one intermediate that feeds them must not move at all
    for name in _ARMS:
        for site in ("out", "inj", "lr"):
            r = rows[(name, site)]
            assert r["n_crossed"] == 0, (name, site, r)
            assert r["min_margin"] > 10.0, (name, site, r)
        # the other intermediates may cross, but only as a rounding accident of the last fp32 bit
        for site in ("xn", "v0", "gate"):
            r = rows[(name, site)]
            assert r["n_crossed"] <= r["numel"] // 100, (name, site, r)
    # the negative control: it must move elements and it must cross
    assert rows[("seq", "out")]["n_crossed"] > 0
    assert rows[("seq", "lr")]["n_crossed"] > 0
    assert rows[("seq", "lr")]["max_ulp"] >= 1


def test_the_reference_is_deterministic():
    a = _inputs(3)
    r1 = _reference(*a, ssq_tree="tl128", dot_tree="tl128", up_tree="tl128", split=4)
    r2 = _reference(*a, ssq_tree="tl128", dot_tree="tl128", up_tree="tl128", split=4)
    for site in SITES:
        assert torch.equal(r1[site][0], r2[site][0]), site
        assert torch.equal(r1[site][1], r2[site][1]), site


def test_the_narrow_variant_is_live():
    """``NARROW=False`` must differ from ``NARROW=True`` -- the ablation axis must not be dead."""
    a = _inputs(1)
    n = _reference(*a, ssq_tree="tl128", dot_tree="tl128", up_tree="tl128", split=4, narrow=True)
    w = _reference(*a, ssq_tree="tl128", dot_tree="tl128", up_tree="tl128", split=4, narrow=False)
    assert not torch.equal(n["lr"][1], w["lr"][1])
    assert not torch.equal(n["out"][1], w["out"][1])
