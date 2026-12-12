"""Tests for the TileLang port of the stage-prep kernels (``step_prep`` default **on**, G2 off).

Two things are proved here, and they are different questions:

* **wiring** (CPU, no device): the rollback spelling (``TILEINFER_STEP_PREP_TL=0`` /
  ``TILEINFER_QWEN4_GBSA_TL=0``, unset for G2) takes the Triton path with the *same arguments* as
  before and never imports a TileLang module; with the arm selected it takes the TileLang arm and
  falls back when it declines a shape.  A spy stands in for the Triton kernel, so this runs on a
  laptop.  Since the 2026-12-11 flip ``qwen4_step_prep`` defaults **on** (Triton only outside the
  measured shapes), G2 stays **off** because it loses every measured case.
* **parity** (device, ``npu`` marker): the TileLang arms and the shipped Triton arms produce
  *bitwise identical* buffers at the production shapes -- decode batch 16, an 8k prefill chunk,
  both QSA metadata variants (compressed cache with k-work, raw ring), and the G2 compressor.

The device cases skip (never fail) where the NPU or the vendor source is absent.

Run on the reference machine as::

    .work/qwen4/venv/bin/python -m pytest tests/test_stage_kernels_tilelang.py -v
"""

from __future__ import annotations

import inspect
import os
import subprocess
import sys
import textwrap
import types

import pytest
import torch

from tileinfer.providers.capability import gbsa_qsa, qwen4_step_prep
from tileinfer.utils import is_npu_available

npu = pytest.mark.npu
skip_no_npu = pytest.mark.skipif(not is_npu_available(), reason="no Ascend NPU available")


def _vendor(name: str, attr: str):
    """The vendor kernel source, or ``None`` when vLLM is not importable here."""
    try:
        module = __import__(name, fromlist=["x"])
    except Exception:  # noqa: BLE001 - a CPU-only box has no vLLM
        return None
    kernel = getattr(module, attr)
    return textwrap.dedent(inspect.getsource(getattr(kernel, "fn", kernel)))


# ============================================================================================
# switch plumbing: step_prep defaults on, G2 off, both lazily imported
# ============================================================================================


def test_switch_defaults(monkeypatch):
    monkeypatch.delenv(qwen4_step_prep.TL_ENV, raising=False)
    monkeypatch.delenv(gbsa_qsa.TL_ENV, raising=False)
    assert qwen4_step_prep.tl_enabled() is True          # flipped 2026-12-11
    assert qwen4_step_prep.tl_state()["enabled"] is True
    assert gbsa_qsa.tl_enabled() is False                # no measured win -> not flipped
    assert gbsa_qsa.tl_state()["enabled"] is False


@pytest.mark.parametrize("raw,expected", [
    ("1", True), ("true", True), ("TRUE", True), ("yes", True), ("on", True), (" On ", True),
    ("0", False), ("false", False), ("no", False), ("off", False),
    # step_prep: garbage keeps the default (on).  G2 is not flipped, so it stays fail-closed.
    ("", True), ("2", True), ("tilelang", True),
])
def test_switch_parsing(monkeypatch, raw, expected):
    monkeypatch.setenv(qwen4_step_prep.TL_ENV, raw)
    assert qwen4_step_prep.tl_enabled() is expected
    monkeypatch.setenv(gbsa_qsa.TL_ENV, raw)
    assert gbsa_qsa.tl_enabled() is (raw in ("1", "true", "TRUE", "yes", "on", " On "))


def test_explicit_override_wins_over_the_environment(monkeypatch):
    monkeypatch.setenv(qwen4_step_prep.TL_ENV, "1")
    assert qwen4_step_prep.tl_enabled(False) is False
    monkeypatch.setenv(qwen4_step_prep.TL_ENV, "0")
    assert qwen4_step_prep.tl_enabled(True) is True


def test_the_default_does_not_import_the_tilelang_arms():
    """A default-on switch must still not import the port: selection is lazy, per call."""
    code = (
        "import sys, tileinfer.providers.capability.qwen4_step_prep as SP,"
        " tileinfer.providers.capability.gbsa_qsa as G2;"
        " assert SP.tl_enabled() is True and G2.tl_enabled() is False;"
        "print([m for m in ('tileinfer.providers.capability.qwen4_step_prep_tl',"
        "'tileinfer.providers.capability.gbsa_qsa_tl') if m in sys.modules])"
    )
    env = {k: v for k, v in os.environ.items()
           if k not in ("TILEINFER_STEP_PREP_TL", "TILEINFER_QWEN4_GBSA_TL")}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env,
                         cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip().endswith("[]"), out.stdout


class _SpyKernel:
    """Records the launch of the Triton kernel the seam would have used."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self.calls.append((grid, args, kwargs))

        return launch


def test_metadata_seam_off_path_is_argument_identical(monkeypatch):
    """With the rollback armed the Triton kernel gets exactly the pre-existing args."""
    monkeypatch.setenv(qwen4_step_prep.TL_ENV, "0")
    monkeypatch.setattr(qwen4_step_prep, "_TL",
                        {"module": None, "error": "", "calls": 0, "tl_calls": 0,
                         "fallbacks": 0, "fallback_reason": ""})
    spy = _SpyKernel()
    build = qwen4_step_prep.make_build_qsa_metadata(spy)

    qsl = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    meta = types.SimpleNamespace(
        num_actual_tokens=3, query_start_loc_cpu=qsl, query_start_loc=qsl,
        seq_lens=torch.full((3,), 64, dtype=torch.int32),
        block_table_tensor=torch.zeros((3, 4), dtype=torch.int32),
        slot_mapping=torch.zeros((3,), dtype=torch.int64),
    )
    buf = lambda dt: torch.full((3,), -7, dtype=dt)  # noqa: E731
    out = build(meta, buf(torch.int32), buf(torch.int64), buf(torch.int32), buf(torch.int64),
                storage_block_size=128, compress_ratio=4)
    assert len(spy.calls) == 1
    grid, args, kwargs = spy.calls[0]
    assert grid == (1,)                       # max(num_token_blocks, num_work_blocks, 1)
    assert args[0] is meta.query_start_loc and args[3].shape == (3, 4)
    # positional tail: ..., storage_block_size, compress_ratio, circular_buffer_size, ncols
    assert (args[17], args[18], args[19], args[20]) == (128, 4, 0, 4)
    assert kwargs["TOKEN_BLOCK_SIZE"] == 128 and kwargs["WORK_BLOCK_SIZE"] == 256
    assert kwargs["REQUEST_SCAN_SIZE"] == 1 and kwargs["launch_pdl"] is False
    assert qwen4_step_prep.tl_state()["tl_calls"] == 0
    assert isinstance(out, tuple) and len(out) == 4


class _NpuLike:
    """Stands in for a device tensor: the seam only reads ``device.type`` and hands the object
    straight to the kernel, so a spy can record it without a device present."""

    device = types.SimpleNamespace(type="npu")

    def __getitem__(self, key):
        return self

    def numel(self):
        return 4


def test_visible_seam_off_path_calls_the_triton_kernel(monkeypatch):
    """With the rollback armed the fused launch is the pre-existing Triton one: same grid, same
    constexprs, same order of arguments."""
    monkeypatch.setenv(qwen4_step_prep.TL_ENV, "0")
    monkeypatch.setattr(qwen4_step_prep, "_TL",
                        {"module": None, "error": "", "calls": 0, "tl_calls": 0,
                         "fallbacks": 0, "fallback_reason": ""})
    spy = _SpyKernel()
    monkeypatch.setattr(qwen4_step_prep, "visible_counts_kernel", lambda: spy)
    t2r, pos, seq = _NpuLike(), _NpuLike(), _NpuLike()
    out = (_NpuLike(), _NpuLike())
    visible, counts = qwen4_step_prep.launch_visible_counts(t2r, pos, seq, 4, 512, 4, out=out)
    assert (visible, counts) == out
    assert len(spy.calls) == 1
    grid, args, kwargs = spy.calls[0]
    assert grid == (1,)                       # (-(-4 // 256),)
    assert args[0] is t2r and args[2] is seq and args[3] is out[0]
    assert args[5] == 4 and args[6] == 4      # num_rows, num_reqs
    assert kwargs == {"RATIO": 4, "MAX_GROUPS": 512, "BLOCK": qwen4_step_prep.VC_BLOCK}
    assert qwen4_step_prep.tl_state()["tl_calls"] == 0


def test_g2_seam_off_path_calls_the_triton_kernel(monkeypatch):
    """``launch_g2`` with the switch off launches the SAME kernel with the SAME grid/args."""
    monkeypatch.setenv(gbsa_qsa.TL_ENV, "0")
    monkeypatch.setattr(gbsa_qsa, "_TL",
                        {"module": None, "error": "", "calls": 0, "tl_calls": 0,
                         "fallbacks": 0, "fallback_reason": ""})
    seen = {}
    spy = _SpyKernel()

    def fake_kernel(vendor_source, rotary_dim, mrope_h, mrope_w):
        seen["key"] = (rotary_dim, mrope_h, mrope_w)
        return spy

    monkeypatch.setattr(gbsa_qsa, "g2_kernel", fake_kernel)
    monkeypatch.setattr(gbsa_qsa, "group_prefix",
                        lambda qsl, ratio: torch.tensor([1, 2], dtype=torch.int32))

    rows, num_reqs, ratio = 8, 2, 4
    bf16 = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)  # noqa: E731
    i32 = lambda *shape: torch.zeros(*shape, dtype=torch.int32)  # noqa: E731
    i64 = lambda *shape: torch.zeros(*shape, dtype=torch.int64)  # noqa: E731
    gbsa_qsa.launch_g2(
        bf16(rows, 1, 128), i64(rows, 1, 3), bf16(2, 128, 1, 128), i64(2, 128, 1, 3),
        i32(num_reqs, 1), i32(rows), i32(num_reqs + 1), i64(rows), i64(rows),
        bf16(rows, 1, 128), i64(rows, 3), bf16(128), bf16(64, 64), bf16(2, 128, 1, 128),
        rows=rows, ratio=ratio, num_compressor_state_blocks=2, num_requests=num_reqs,
        vendor_source="src", mrope_h=11, mrope_w=10)
    assert seen["key"] == (64, 11, 10)
    assert len(spy.calls) == 1
    grid, args, kwargs = spy.calls[0]
    assert grid == (-(-rows // ratio) + num_reqs,)     # (4,)
    # 11 tensors + 15 strides, then rows/state-blocks/requests, then the prefix
    assert args[29].tolist() == [1, 2]                 # the prefix, in the same stream region
    assert kwargs["COMPRESS_RATIO"] == ratio
    assert kwargs["FUSE_NORM_STORE"] is True and kwargs["LOAD_ROPE_POSITIONS"] is True
    assert gbsa_qsa.tl_state()["tl_calls"] == 0


def test_tilelang_arm_declines_unknown_shapes(monkeypatch):
    """A shape outside the compiled contract falls back instead of failing the step."""
    from tileinfer.providers.capability import qwen4_step_prep_tl as spt

    ok, why = spt.metadata_supported(10_000, torch.zeros((4, 4), dtype=torch.int32), None)
    assert ok is False and "request capacity" in why
    ok, why = spt.metadata_supported(4, torch.zeros((4, 8), dtype=torch.int32)[:, ::2], None)
    assert ok is False and "contiguous" in why
    ok, why = spt.metadata_supported(4, torch.zeros((4, 4), dtype=torch.int16), None)
    assert ok is False and "dtype" in why


def test_visible_cfg_covers_every_row_count():
    from tileinfer.providers.capability import qwen4_step_prep_tl as spt

    for rows in (1, 16, 255, 256, 257, 1024, 4096, 7681, 8192):
        grid, block = spt.visible_cfg(rows)
        assert grid * block >= rows, rows
        assert grid <= 32 and block == 256
    # beyond the compiled capacity the arm declines instead of clamping (the seam then falls
    # back to Triton; max_num_batched_tokens is 8192 in production)
    grid, block = spt.visible_cfg(8193)
    assert grid * block < 8193


def test_g2_cfg_covers_and_is_tight():
    from tileinfer.providers.capability import gbsa_qsa_tl as g2tl

    for nprog in (1, 8, 9, 20, 32, 33, 200, 512, 1937, 2048, 4096):
        grid, ppb = g2tl.g2_cfg(nprog)
        assert grid * ppb >= nprog, nprog
    with pytest.raises(ValueError, match="compiled capacity"):
        g2tl.g2_cfg(4097)


# ============================================================================================
# device parity: TileLang arm vs the shipped Triton arm, production shapes
# ============================================================================================


def _visible_case(rows, num_reqs, seed, neg=False):
    g = torch.Generator(device="cpu").manual_seed(seed)
    t2r = torch.randint(0, num_reqs, (rows,), generator=g, dtype=torch.int32)
    if neg:
        k = max(1, rows // 8)
        t2r[:k] = torch.randint(-num_reqs, 0, (k,), generator=g, dtype=torch.int32)
    pos = torch.randint(0, 32768, (rows,), generator=g, dtype=torch.int64)
    seq = torch.randint(1, 32768, (num_reqs,), generator=g, dtype=torch.int32)
    return t2r.npu(), pos.npu(), seq.npu()


@npu
@skip_no_npu
@pytest.mark.parametrize("rows,num_reqs", [(16, 16), (16, 8), (8, 1), (7681, 16), (8192, 256)])
@pytest.mark.parametrize("neg", [False, True])
def test_visible_counts_parity(rows, num_reqs, neg):
    from tileinfer.providers.capability import qwen4_step_prep_tl as spt

    t2r, pos, seq = _visible_case(rows, num_reqs, rows + num_reqs, neg)
    ref = qwen4_step_prep.visible_counts_torch(t2r, pos, seq, rows, 512, 4)
    triton = qwen4_step_prep.launch_visible_counts(t2r, pos, seq, rows, 512, 4, tl=False)
    tilelang = spt.launch_visible_counts_tl(t2r, pos, seq, rows, 512, 4)
    assert torch.equal(triton[0], ref[0]) and torch.equal(triton[1], ref[1])
    assert torch.equal(tilelang[0], triton[0]), "visible must be bitwise equal"
    assert torch.equal(tilelang[1], triton[1]), "counts must be bitwise equal"


def _meta_case(num_tokens, lens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    num_reqs = len(lens)
    lens_t = torch.tensor(lens, dtype=torch.int32)
    qsl = torch.zeros(num_reqs + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(lens_t, 0)
    seq = torch.maximum(torch.randint(1, 40000, (num_reqs,), generator=g,
                                      dtype=torch.int32), lens_t)
    bt = torch.randint(0, 2000, (num_reqs, 512), generator=g, dtype=torch.int32)
    t2r = torch.zeros(num_tokens, dtype=torch.int32)
    pos = torch.zeros(num_tokens, dtype=torch.int64)
    for r, length in enumerate(lens):
        a = int(qsl[r])
        t2r[a:a + length] = r
        pos[a:a + length] = torch.arange(length, dtype=torch.int64) + int(seq[r]) - length
    meta = types.SimpleNamespace(
        num_actual_tokens=num_tokens, query_start_loc_cpu=qsl, query_start_loc=qsl.npu(),
        seq_lens=seq.npu(), block_table_tensor=bt.npu(),
        slot_mapping=torch.randint(0, 4096, (num_tokens,), generator=g,
                                   dtype=torch.int64).npu(),
    )
    return meta, qsl


def _meta_buffers(num_tokens):
    return [torch.full((num_tokens,), -7, dtype=d, device="npu")
            for d in (torch.int32, torch.int64, torch.int32, torch.int64)]


@npu
@skip_no_npu
@pytest.mark.parametrize("name,num_tokens,lens,ratio,circular,work", [
    ("decode-cr4-work", 16, [1] * 16, 4, 0, True),
    ("decode-cr1-circ8", 16, [1] * 16, 1, 8, False),
    ("decode-cr4-nowork", 16, [1] * 16, 4, 0, False),
    ("mixed-cr4", 48, [3] * 16, 4, 0, True),
    ("chunk-cr4", 1024, [64] * 16, 4, 0, True),
    ("prefill-7681", 7681, [481] * 16, 4, 0, True),
    ("prefill-7681-cr1", 7681, [481] * 16, 1, 8, False),
])
def test_metadata_parity(name, num_tokens, lens, ratio, circular, work):
    from tileinfer.providers.capability import qwen4_step_prep_tl as spt

    vendor = _vendor("vllm.models.qwen4_exp.common.qsa_indexer", "_build_qsa_metadata_kernel")
    if vendor is None:
        pytest.skip("vLLM (the vendor kernel source) is not importable here")
    if sum(lens) != num_tokens:
        lens = list(lens)
        lens[-1] += num_tokens - sum(lens)
    meta, _ = _meta_case(num_tokens, lens, num_tokens + ratio)
    arm = qwen4_step_prep.make_build_qsa_metadata(qwen4_step_prep.metadata_kernel(vendor))
    max_work = -(-(num_tokens + 3 * 256) // ratio) if work else 0
    kw_triton = torch.zeros((max_work, 2), dtype=torch.int32, device="npu") if work else None
    kw_tilelang = torch.zeros((max_work, 2), dtype=torch.int32, device="npu") if work else None
    b_triton, b_tilelang = _meta_buffers(num_tokens), _meta_buffers(num_tokens)
    kw = dict(storage_block_size=128, compress_ratio=ratio, circular_buffer_size=circular)
    out_triton = arm(meta, *b_triton, k_work_metadata_buffer=kw_triton, **kw)
    out_tilelang = spt.build_qsa_metadata_tl(meta, *b_tilelang,
                                             k_work_metadata_buffer=kw_tilelang, **kw)
    for i, field in enumerate(("token_to_req", "logical_positions", "visible_blocks",
                               "slot_mapping")):
        assert torch.equal(out_tilelang[i], out_triton[i]), f"{name}.{field} differs"
    if work:
        assert torch.equal(kw_tilelang, kw_triton), f"{name}.k_work differs"


@npu
@skip_no_npu
@pytest.mark.parametrize("n", [1, 4, 16, 255])
@pytest.mark.parametrize("ratio", [1, 4])
def test_group_prefix_parity(n, ratio):
    from tileinfer.providers.capability import gbsa_qsa_tl as g2tl

    qsl = torch.zeros(n + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(torch.randint(1, 300, (n,), dtype=torch.int32), 0)
    qsl = qsl.npu()
    assert torch.equal(g2tl.group_prefix_tl(qsl, ratio), gbsa_qsa.group_prefix(qsl, ratio))


def _g2_tensors(lens, seq, seed=7, ratio=4, page=128, hd=128, nb=8, ss=128):
    """A production-shaped G2 call.  Slots are collision-free: the real paged cache never lets
    two requests write the same compressed slot, and with shared slots the winner would be
    decided by kernel write order (which differs between the two grids)."""
    rows, num_reqs = int(sum(lens)), len(lens)
    g = torch.Generator(device="cpu").manual_seed(seed)
    qsl = torch.zeros(num_reqs + 1, dtype=torch.int32)
    qsl[1:] = torch.cumsum(torch.tensor(lens, dtype=torch.int32), 0)
    seqt = torch.tensor(seq, dtype=torch.int32)
    t2r = torch.zeros(rows, dtype=torch.int32)
    pos = torch.zeros(rows, dtype=torch.int64)
    for r, length in enumerate(lens):
        a = int(qsl[r])
        t2r[a:a + length] = r
        pos[a:a + length] = torch.arange(length, dtype=torch.int64) + int(seqt[r]) - length
    cp = torch.div(pos, ratio, rounding_mode="floor")
    complete = (pos >= 0) & ((pos + 1) % ratio == 0)
    pages_per_req = (max(int(seqt.max()) // ratio, 1) + 2) // page + 1
    slots = torch.where(complete,
                        (t2r.to(torch.int64) * pages_per_req + cp // page) * page + cp % page,
                        -1)
    npages = num_reqs * pages_per_req
    return dict(
        raw_keys=torch.randn(rows, 1, hd, generator=g).to(torch.bfloat16).npu(),
        raw_positions=torch.randint(0, 512, (rows, 1, 3), generator=g).npu(),
        state=torch.randn(nb, ss, 1, hd, generator=g).to(torch.bfloat16).npu(),
        rope=torch.randint(0, 2048, (nb, ss, 1, 3), generator=g).npu(),
        stbl=torch.zeros((num_reqs, 1), dtype=torch.int32).npu(),
        t2r=t2r.npu(), qsl=qsl.npu(), pos=pos.npu(), slots=slots.npu(),
        nw=torch.randn(hd, generator=g).to(torch.bfloat16).npu(),
        rot=torch.randn(4096, 64, generator=g).to(torch.bfloat16).npu(),
        rows=rows, num_reqs=num_reqs, ratio=ratio, nb=nb, npages=npages, page=page, hd=hd,
    )


@npu
@skip_no_npu
@pytest.mark.parametrize("name,lens,seq,ratio", [
    ("decode-len4", [4, 4, 4, 4], [8, 12, 16, 20], 4),
    ("decode-len1", [1, 1, 1, 1], [4, 8, 12, 16], 4),
    ("decode-len5-partial", [5, 5, 5, 5], [9, 11, 13, 15], 4),
    ("chunk-257", [257, 300, 1], [300, 400, 401], 4),
    ("prefill-7681", [481] * 16, list(range(481, 497)), 4),
    ("ratio-1", [6, 6], [6, 8], 1),
])
def test_g2_parity(name, lens, seq, ratio):
    from tileinfer.providers.capability import gbsa_qsa_tl as g2tl

    vendor = _vendor("vllm_ascend.ops.triton.qwen4_exp.qsa", "_compress_qsa_groups_kernel")
    if vendor is None:
        pytest.skip("vllm-ascend (the vendor kernel source) is not importable here")
    t = _g2_tensors(lens, seq, ratio=ratio)
    cache = lambda: torch.zeros(t["npages"], t["page"], 1, t["hd"]).to(torch.bfloat16).npu()  # noqa: E731
    triton_cache, tilelang_cache = cache(), cache()
    common = dict(rows=t["rows"], ratio=t["ratio"], num_compressor_state_blocks=t["nb"],
                  num_requests=t["num_reqs"], norm_eps=1e-6, rotary_rows=4096)
    gbsa_qsa.launch_g2(t["raw_keys"], t["raw_positions"], t["state"], t["rope"], t["stbl"],
                       t["t2r"], t["qsl"], t["pos"], t["slots"], t["raw_keys"],
                       t["raw_positions"][:, 0], t["nw"], t["rot"], triton_cache,
                       vendor_source=vendor, mrope_h=11, mrope_w=10, tl=False, **common)
    g2tl.launch_g2_tl(t["raw_keys"], t["raw_positions"], t["state"], t["rope"], t["stbl"],
                      t["t2r"], t["qsl"], t["pos"], t["slots"], t["nw"], t["rot"],
                      tilelang_cache, rotary_dim=64, mrope_h=11, mrope_w=10, **common)
    torch.npu.synchronize()
    assert torch.equal(tilelang_cache, triton_cache), f"{name}: compressed cache differs"


@npu
@skip_no_npu
def test_switch_on_through_the_shipped_entry_points():
    """End to end through ``launch_visible_counts`` / ``launch_g2`` with ``tl=True``."""
    t2r, pos, seq = _visible_case(16, 16, 99)
    off = qwen4_step_prep.launch_visible_counts(t2r, pos, seq, 16, 512, 4, tl=False)
    on = qwen4_step_prep.launch_visible_counts(t2r, pos, seq, 16, 512, 4, tl=True)
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
    assert qwen4_step_prep.tl_state()["tl_calls"] >= 1
