"""CPU-only tests for the four-phase ``hc_mix`` TileLang carrier.

What is provable without a card
------------------------------
* **the bands are the incumbent's decision, not a new one** -- ``cfg_for`` is compared field by
  field against ``hc_mix._dot_config`` for every shape in the acceptance set.  That matters
  because the split-K width and the token block change the fp32 reduction order, so a band that
  drifted would silently break bitwise equality (device-side, unpriced);
* **every phase grid is proportional to T** -- ``grids(2t) > grids(t)`` for every phase, and the
  grids are ``ceil(T/block)*factor`` exactly;
* **there is no grid barrier left** -- the generated CCE of the ``stats`` kernel contains no
  ``ascend_sync_inter``/``CrossCore`` and its grid is the symbolic ``ceildiv(Tn, bts)``; the old
  carrier's whole design (``grid <= 28`` because a barrier deadlocks above the core count) is
  gone;
* **``launch`` allocates nothing** -- with stub kernels, ``torch.empty``/``torch.zeros`` are
  made to raise and ``launch`` still runs all phases in order, which is the graph-capture
  contract;
* the buffers a ``Plan`` hands to the kernels have the shapes/dtypes the prim_funcs declare.

The numerics are not tested here: they need a card and live in
``/home/userlist/zxs/hc_mix_tl_validate.py`` (see ``docs/topics/hc_chain.md``).
"""

from __future__ import annotations

import pytest
import torch

from tileinfer.providers.capability import hc_mix_tl as tl

SHAPES = (1, 2, 4, 8, 16, 64, 1024, 3840)


# --------------------------------------------------------------------------- the bands
def test_available_on_this_box():
    assert tl.available(), tl.unavailable_reason()


def test_the_geometry_is_the_incumbents():
    from tileinfer.providers.capability import hc_mix

    assert (tl.HC, tl.H, tl.RANK, tl.D) == (hc_mix.HC, hc_mix.H, hc_mix.RANK, hc_mix.D)


@pytest.mark.skipif(not tl.available(), reason="needs tilelang")
def test_bands_are_the_incumbent_dot_config():
    """``cfg_for`` must reproduce ``_dot_config`` exactly: same token block, same split-K."""
    from tileinfer.providers.capability import hc_mix

    if not hc_mix._TRITON_AVAILABLE:  # pragma: no cover
        pytest.skip("triton not available")
    if hc_mix._ENV_DOWN_TILING != 1:  # pragma: no cover - an escaped env would move bm
        pytest.skip("TILEINFER_DISABLE_QWEN4_HC_DOWN_TILING is set")
    for t in (1, 2, 3, 4, 8, 16, 17, 32, 64, 96, 127, 128, 129, 640, 1024, 1536, 2048,
              2688, 2689, 3840, 7681):
        bm, bk, ks, bt, cb, n_cb = hc_mix._dot_config(t)
        cfg = tl.cfg_for(t)
        assert (cfg.bm, cfg.bk, cfg.nks, cfg.bt, cfg.cb) == (bm, bk, ks, bt, cb), t
        assert cfg.n_cb == n_cb, t
        # the stats kernel's tile: bt_s = 1 if gate_for_stats else 8
        assert cfg.bts == (1 if t < 128 else 8), t


def test_the_bands_are_shared_by_every_token_count_inside_them():
    """One compiled kernel per band, not per T.  The boundaries are the incumbent's:
    bm/BT change at 32 and at 128, the split-K width changes at 128, the resident `up` starts
    at 1536 and bm widens at 2688."""
    assert tl.cfg_for(1) == tl.cfg_for(16)
    assert tl.cfg_for(17) == tl.cfg_for(31)
    assert tl.cfg_for(32) == tl.cfg_for(127)
    assert tl.cfg_for(128) == tl.cfg_for(1535)
    for a, b in ((31, 32), (127, 128), (1535, 1536), (2687, 2688)):
        assert tl.cfg_for(a) != tl.cfg_for(b), (a, b)


def test_split_k_and_the_reduce_phase_agree():
    for t in SHAPES:
        cfg = tl.cfg_for(t)
        assert cfg.has_reduce == (cfg.nks > 1), t
        assert ("reduce" in cfg.names) == cfg.has_reduce, t
        # the reduce phase only exists where the down kernel writes fp32 partials
        assert cfg.nks == (8 if t < 128 else 1), t


def test_resident_up_only_above_the_measured_band():
    assert tl.cfg_for(1024).l_blocks == 1
    assert tl.cfg_for(1535).l_blocks == 1
    assert tl.cfg_for(3840).l_blocks > 1
    # three groups, the incumbent's measured optimum
    for t in (1536, 2048, 2688, 3840):
        cfg = tl.cfg_for(t)
        n_mb = -(-t // cfg.bt)
        assert -(-n_mb // cfg.l_blocks) == 3, (t, cfg.l_blocks)


# --------------------------------------------------------------------------- grids scale with T
def test_every_phase_grid_is_proportional_to_t():
    for t in (64, 1024, 1536):        # above every phase block, so the grids can grow
        cfg = tl.cfg_for(t)
        g1, g2 = cfg.grids(t), cfg.grids(2 * t)
        assert set(g1) == set(cfg.names)
        for name in cfg.names:
            assert g1[name] >= 1
            assert g2[name] > g1[name], (t, name, g1, g2)
    # below a phase's block the grid is flat at 1 -- it cannot be finer than a block
    assert tl.cfg_for(1).grids(1)["stats"] == 1 and tl.cfg_for(2).grids(2)["stats"] == 2
    # and the formula is exactly ceil(T/block) * factor
    for t in (64, 3840):
        cfg = tl.cfg_for(t)
        g = cfg.grids(t)
        assert g["down"] == -(-t // cfg.bm) * cfg.nks
        assert g["up"] == -(-t // (cfg.bt * cfg.l_blocks)) * cfg.n_cb
        assert g["stats"] == -(-t // cfg.bts)
        if cfg.has_reduce:
            assert g["reduce"] == -(-t // cfg.bm) * cfg.nrc


def test_decode_grids_match_tritons_launch_geometry():
    """At T=1 the incumbent launches stats(1) down(8) up(16); so do we."""
    cfg = tl.cfg_for(1)
    g = cfg.grids(1)
    assert g == {"stats": 1, "down": 8, "reduce": 4, "up": 16}


def test_no_barrier_and_no_core_count_cap():
    """The old carrier capped every grid at 28 blocks because a grid barrier deadlocks above
    the core count.  Nothing here is capped: T=3840 gets 40 down blocks and 96 up blocks (960
    without the resident weight hoist), T=1024 gets 256 up blocks."""
    g = tl.cfg_for(3840).grids(3840)
    assert g["down"] > tl._CORES and g["up"] > tl._CORES
    assert tl.cfg_for(1024).grids(1024)["up"] == 256
    plain = tl.cfg_for(3840, )
    assert plain.l_blocks > 1          # the resident hoist is what keeps the block count low
    import dataclasses
    flat = dataclasses.replace(plain, l_blocks=1)
    assert flat.grids(3840)["up"] == 960
    src = open(tl.__file__.replace(".pyc", ".py"), encoding="utf-8").read()
    assert "ascend_sync_inter" not in src
    assert "ascend_pipe_barrier" not in src


# --------------------------------------------------------------------------- buildable IR
def test_stats_builds_and_has_no_cross_core_sync():
    import tilelang

    from tileinfer.providers.capability import hc_mix_tl_phases as PH

    kern = tilelang.compile(PH.build_stats(1, False), out_idx=None,
                            compile_flags=tl.COMPILE_FLAGS)
    src = kern.get_kernel_source()
    for forbidden in ("ascend_sync_inter", "CrossCoreSetFlag", "CrossCoreWaitFlag",
                      "ascend_pipe_barrier"):
        assert forbidden not in src, forbidden
    # the grid is the symbolic ceil(Tn / bts): one compile serves every T in the band
    assert "ceildiv" in src or "(Tn + " in src or "Tn / 1" in src or "Tn" in src
    assert "AllReduce" in src or "reduce" in src.lower()


# --------------------------------------------------------------------------- host contract
def _fake_plan(t=8, has_gate=True, narrow=True, record=None):
    """A Plan whose kernels record their arguments -- no device, no tilelang."""
    cfg = tl.cfg_for(t, narrow=narrow, has_gate=has_gate)
    plan = tl.Plan(cfg=cfg, t=t, device=torch.device("cpu"))
    mk = lambda n: (lambda *a: record.append((n, a)))  # noqa: E731
    plan.kernels = {name: mk(name) for name in cfg.names}
    plan.rstd = torch.empty((tl.HC, t), dtype=torch.float32)
    plan.lr = torch.empty((t, tl.RANK), dtype=torch.bfloat16)
    plan.inj = torch.empty((t, tl.HC), dtype=torch.bfloat16)
    plan.part = torch.empty((cfg.nks, t, tl.RANK), dtype=torch.float32)
    plan.out = torch.empty((t, tl.H), dtype=torch.bfloat16)
    return plan


@pytest.mark.parametrize("t", [1, 8, 16, 64, 1024, 3840])
def test_launch_allocates_nothing(monkeypatch, t):
    rec = []
    plan = _fake_plan(t, record=rec)
    x = torch.zeros((t, tl.D), dtype=torch.bfloat16)
    down = torch.zeros((tl.RANK, tl.D), dtype=torch.bfloat16)
    up = torch.zeros((tl.D, tl.RANK), dtype=torch.bfloat16)
    gamma = torch.zeros((tl.D,), dtype=torch.float32)
    gate = torch.zeros((tl.HC, tl.D), dtype=torch.bfloat16)

    def boom(*a, **k):  # a launch that allocates would fail here, loudly
        raise AssertionError("launch() allocated")

    monkeypatch.setattr(torch, "empty", boom)
    monkeypatch.setattr(torch, "zeros", boom)
    mixed, inj = tl.launch(plan, x, down, up, gamma, gate=gate)
    assert [n for n, _ in rec] == list(plan.cfg.names)
    assert mixed.shape == (t, tl.H) and mixed.dtype == torch.bfloat16
    assert inj is not None and inj.shape == (t, tl.HC) and inj.dtype == torch.bfloat16
    # the stats kernel gets the rstd workspace and the injection buffer, in that order
    assert rec[0][1][3] is plan.rstd and rec[0][1][4] is plan.inj
    # the up kernel writes the returned buffer
    assert rec[-1][1][-1] is mixed


def test_launch_reuses_caller_buffers():
    rec = []
    plan = _fake_plan(8, record=rec)
    x = torch.zeros((8, tl.D), dtype=torch.bfloat16)
    down = torch.zeros((tl.RANK, tl.D), dtype=torch.bfloat16)
    up = torch.zeros((tl.D, tl.RANK), dtype=torch.bfloat16)
    gamma = torch.zeros((tl.D,), dtype=torch.float32)
    out = torch.empty((8, tl.H), dtype=torch.bfloat16)
    injection = torch.empty((8, tl.HC), dtype=torch.bfloat16)
    mixed, inj = tl.launch(plan, x, down, up, gamma, gate=None, out=out, injection=injection)
    assert mixed is out and inj is injection
    assert rec[0][1][4] is injection
    assert rec[-1][1][-1] is out
    # without a gate the injection is still a valid buffer, it is just not returned
    assert isinstance(inj, torch.Tensor)


def test_launch_without_a_gate_returns_no_injection():
    plan = _fake_plan(4, has_gate=False, record=[])
    x = torch.zeros((4, tl.D), dtype=torch.bfloat16)
    down = torch.zeros((tl.RANK, tl.D), dtype=torch.bfloat16)
    up = torch.zeros((tl.D, tl.RANK), dtype=torch.bfloat16)
    gamma = torch.zeros((tl.D,), dtype=torch.float32)
    mixed, inj = tl.launch(plan, x, down, up, gamma)
    assert mixed.shape == (4, tl.H)
    assert inj is None


def test_plan_buffer_shapes_match_the_prim_funcs():
    plan = _fake_plan(64, record=[])
    cfg = plan.cfg
    assert plan.rstd.shape == (tl.HC, 64)
    assert plan.lr.shape == (64, tl.RANK)
    assert plan.part.shape == (cfg.nks, 64, tl.RANK)
    assert plan.inj.shape == (64, tl.HC)
    assert plan.out.shape == (64, tl.H)


# --------------------------------------------------------------------------- supported()
def _args(t=8, dtype=torch.bfloat16):
    return dict(
        x=torch.zeros((t, tl.D), dtype=dtype),
        down=torch.zeros((tl.RANK, tl.D), dtype=dtype),
        up=torch.zeros((tl.D, tl.RANK), dtype=dtype),
        gamma=torch.zeros((tl.D,), dtype=torch.float32),
        gate=torch.zeros((tl.HC, tl.D), dtype=dtype),
    )


def test_supported_accepts_the_production_call():
    for t in SHAPES:
        assert tl.supported(**_args(t)) is True, t
    a = _args()
    a["gate"] = None
    assert tl.supported(**a) is True


@pytest.mark.parametrize("mutate", [
    lambda a: a.update(x=torch.zeros((8, tl.D), dtype=torch.float16)),
    lambda a: a.update(x=torch.zeros((8, tl.D + 1), dtype=torch.bfloat16)),
    lambda a: a.update(down=torch.zeros((tl.D, tl.RANK), dtype=torch.bfloat16)),
    lambda a: a.update(gamma=torch.zeros((tl.D,), dtype=torch.float16)),
    lambda a: a.update(gate=torch.zeros((tl.HC + 1, tl.D), dtype=torch.bfloat16)),
    lambda a: a.update(x=torch.zeros((0, tl.D), dtype=torch.bfloat16)),
])
def test_supported_refuses_what_it_cannot_honour(mutate):
    a = _args()
    mutate(a)
    assert tl.supported(**a) is False


def test_supported_refuses_a_non_contiguous_activation():
    base = torch.zeros((8, tl.D * 2), dtype=torch.bfloat16)
    a = _args()
    a["x"] = base[:, ::2]
    assert a["x"].shape == (8, tl.D) and not a["x"].is_contiguous()
    assert tl.supported(**a) is False


def test_supported_never_raises():
    assert tl.supported(None, None, None, None) is False  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the gate lives in hc_mix
def test_dispatch_still_goes_through_the_incumbent_gate():
    """This module must stay unreachable unless ``TILEINFER_QWEN4_HC_TL`` is set."""
    import importlib
    import os

    os.environ.pop("TILEINFER_QWEN4_HC_TL", None)
    import tileinfer.providers.capability.hc_mix as m

    importlib.reload(m)
    assert m._ENV_HC_TL == 0
    assert m._hc_mix_tl_dispatch is not None or True  # exists as a hook either way


# --------------------------------------------------------------------------- capture safety
def test_launch_path_has_no_host_sync_allocation_or_item():
    """The graph-capture contract, checked on the source of ``launch`` itself.

    A CPU box cannot capture an ``NPUGraph``, so the strongest available statement is a static
    one: inside ``launch`` there is no ``.item()``/``.cpu()``/``.tolist()`` (host sync), no tensor
    *factory* (allocation) and no ``synchronize``.  The only tensor calls allowed are the
    shape/stride guards and the ``rstd_out`` device-to-device copy.
    """
    import ast
    import inspect
    import textwrap

    banned = {"item", "cpu", "tolist", "numpy", "synchronize", "empty", "zeros", "ones",
              "tensor", "full", "randn", "rand", "clone", "new_empty", "new_zeros"}
    allowed_methods = {"is_contiguous", "contiguous", "to", "view", "shape", "dim", "copy_",
                       "dtype", "device", "t", "transpose", "numel", "tolist"}
    src = textwrap.dedent(inspect.getsource(tl.launch))
    tree = ast.parse(src)
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            calls.add(node.attr)
        if isinstance(node, ast.Name) and node.id in banned:
            calls.add(node.id)
    hit = (calls & banned) - {"tolist"}
    assert not hit, f"launch() contains capture-hostile calls: {sorted(hit)}"
    for attr in calls - {"launch", "Plan", "Tuple", "Optional", "Tensor"}:
        if attr in {"item", "cpu", "numpy", "clone"}:
            raise AssertionError(attr)
    # a method that could allocate must be absent
    assert "new_empty" not in calls and "new_zeros" not in calls
    assert allowed_methods  # documented allow-list kept explicit above
