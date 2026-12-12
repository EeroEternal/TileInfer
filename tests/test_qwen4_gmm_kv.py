"""Tests for the ``[G,2]`` sparse group-list arm (``bridge/qwen4_gmm_kv.py`` + builder).

Everything here runs on CPU: the vendor operator is replaced by a recorder, and the vendor module
(``vllm_ascend...routed_experts``) is a three-file fake package written into ``tmp_path``.  What is
asserted is what the e2e cannot easily assert: that **off** installs nothing at all, that **on**
patches exactly the two production methods and hands the operator ``[G,2]/int64/type=2``, that the
two projections of a layer share **one** construction, and that the builder contains no host-side
tensor read (the mechanical evidence for ACL-graph capture).
"""

from __future__ import annotations

import ast
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from tileinfer.bridge import qwen4_gmm_kv as bridge
from tileinfer.providers.capability import moe_kv_grouplist as kv_gl

E = 256
IDS = [3, 17, 42, 91, 128, 170, 205, 251]


# ---------------------------------------------------------------------------------------------
# fixtures: a recorder standing in for torch_npu, and a fake vendor module
# ---------------------------------------------------------------------------------------------
class _FakeVendor:
    def __init__(self) -> None:
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append(dict(kwargs))
        w = kwargs["weight"][0]
        x = kwargs["x"][0]
        return [torch.zeros((x.shape[0], w.shape[2]), dtype=x.dtype)]


@pytest.fixture()
def vendor(monkeypatch):
    fake = _FakeVendor()
    monkeypatch.setattr(bridge, "_VENDOR", fake, raising=True)
    bridge.reset_for_tests()
    monkeypatch.setattr(bridge, "_VENDOR", fake, raising=True)
    yield fake
    bridge.reset_for_tests()


FAKE_MODULE = '''
import torch
import torch_npu


class AscendUnquantizedFusedMoEMethod:
    def apply_gmm1(self, mlp_compute_input):
        hidden_states = mlp_compute_input.hidden_states
        w1 = mlp_compute_input.w1
        gate_up_out = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w1],
            bias=None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]
        return gate_up_out

    def apply_gmm2(self, mlp_compute_input, hidden_states, act_out_scale):
        w2 = mlp_compute_input.w2
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=[w2],
            bias=None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]
        return hidden_states
'''


@pytest.fixture()
def fake_vendor_module(tmp_path, monkeypatch):
    pkg = tmp_path / "vllm_ascend"
    (pkg / "ops" / "fused_moe").mkdir(parents=True)
    for p in (pkg, pkg / "ops", pkg / "ops" / "fused_moe"):
        (p / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "ops" / "fused_moe" / "routed_experts.py").write_text(
        textwrap.dedent(FAKE_MODULE), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(bridge, "_TARGET_MODULE", "vllm_ascend.ops.fused_moe.routed_experts")
    for name in [m for m in sys.modules if m.startswith("vllm_ascend")]:
        del sys.modules[name]
    yield "vllm_ascend.ops.fused_moe.routed_experts"
    for name in [m for m in sys.modules if m.startswith("vllm_ascend")]:
        del sys.modules[name]


class _Mci:
    def __init__(self, counts, rows=8):
        self.hidden_states = torch.randn((rows, 4), dtype=torch.bfloat16)
        self.w1 = torch.randn((E, 4, 3), dtype=torch.bfloat16)
        self.w2 = torch.randn((E, 3, 5), dtype=torch.bfloat16)
        self.group_list = counts
        self.group_list_type = 1


def _counts() -> torch.Tensor:
    c = torch.zeros(E, dtype=torch.int64)
    for e in IDS:
        c[e] = 1
    return c


# ---------------------------------------------------------------------------------------------
# 1. the switch: off means nothing at all
# ---------------------------------------------------------------------------------------------
def test_switch_off_installs_nothing_and_imports_nothing(monkeypatch):
    monkeypatch.delenv(kv_gl.ENV, raising=False)
    monkeypatch.delenv(kv_gl.ENV_DISABLE, raising=False)
    for name in [m for m in sys.modules if m.startswith("vllm_ascend")]:
        del sys.modules[name]
    report = bridge.install()
    assert report["installed"] is False
    assert report["reason"] == f"disabled by {kv_gl.ENV}"
    # the vendor module was never even imported: there is no residue to clean up
    assert "vllm_ascend" not in " ".join(sys.modules)
    assert bridge.state()["enabled"] is False


def test_disable_variable_wins_over_the_enable_variable(monkeypatch):
    monkeypatch.setenv(kv_gl.ENV, "1")
    monkeypatch.setenv(kv_gl.ENV_DISABLE, "1")
    assert bridge.configure_from_env()["enabled"] is False
    monkeypatch.delenv(kv_gl.ENV_DISABLE)
    assert bridge.configure_from_env()["enabled"] is True


# ---------------------------------------------------------------------------------------------
# 2. on: both methods patched, operator sees [G,2] int64 + type 2
# ---------------------------------------------------------------------------------------------
def test_install_patches_both_projection_methods(fake_vendor_module, vendor, monkeypatch):
    monkeypatch.setenv(kv_gl.ENV, "1")
    report = bridge.install()
    assert report["installed"] is True
    assert sorted(report["patched"]) == ["apply_gmm1", "apply_gmm2"]

    import importlib

    mod = importlib.import_module(fake_vendor_module)
    cls = mod.AscendUnquantizedFusedMoEMethod
    mci = _Mci(_counts())
    orig_gmm2 = cls.apply_gmm2.__wrapped__

    gate_up = cls().apply_gmm1(mci)
    down = cls().apply_gmm2(mci, gate_up, None)

    assert gate_up.shape == (8, 3) and down.shape == (8, 5)
    assert len(vendor.calls) == 2, "both projections must reach the vendor exactly once"
    for call in vendor.calls:
        assert call["group_list_type"] == 2
        assert call["group_list"].dtype == torch.int64
        assert list(call["group_list"].shape) == [E, 2]
        assert call["split_item"] == 2 and call["group_type"] == 0 and call["bias"] is None
    # one construction per layer, shared by the two projections
    assert vendor.calls[0]["group_list"] is vendor.calls[1]["group_list"]
    assert kv_gl.metrics()["builds"] == 1
    assert kv_gl.metrics()["reuses"] == 1
    assert bridge.metrics()["kv_calls"] == 2
    assert bridge.metrics()["shapes"] == {f"({E}, 2)": 2}
    # the counting gate: 2 calls for a one-layer window, right shape, no passthrough
    assert bridge.gate(expect_calls=2)["ok"] is True
    assert bridge.gate(expect_calls=3)["ok"] is False, "a short count must invalidate the window"

    # uninstall restores the original method objects, identity included
    bridge.uninstall()
    assert cls.apply_gmm2 is orig_gmm2
    assert not hasattr(mod, "_tileinfer_gmm_kv")
    assert kv_gl.enabled() is False


def test_patched_source_keeps_every_other_character(fake_vendor_module, monkeypatch):
    import importlib

    monkeypatch.setattr(bridge, "_TARGET_MODULE", fake_vendor_module)
    mod = importlib.import_module(fake_vendor_module)
    src = bridge._inspect_source(mod.AscendUnquantizedFusedMoEMethod.apply_gmm1)
    out = bridge._patched_source(src)["source"]
    assert out.count("_tileinfer_gmm_kv(") == 1
    assert "torch_npu.npu_grouped_matmul(" not in out
    assert out.replace("_tileinfer_gmm_kv(", "torch_npu.npu_grouped_matmul(") == textwrap.dedent(src)


def test_patched_source_fails_closed_on_two_anchors(monkeypatch):
    with pytest.raises(RuntimeError, match="expected exactly 1"):
        bridge._patched_source(
            "def f(self, m):\n"
            "    a = torch_npu.npu_grouped_matmul(x=[1])\n"
            "    b = torch_npu.npu_grouped_matmul(x=[2])\n")


# ---------------------------------------------------------------------------------------------
# 3. the builder: shape, row order, and the [G,2] contract
# ---------------------------------------------------------------------------------------------
def test_builder_emits_weight_ordered_pairs():
    kv_gl.reset_for_tests()
    counts = _counts()
    kv = kv_gl.build(counts, E)
    assert kv is not None
    assert kv.dtype == torch.int64 and list(kv.shape) == [E, 2]
    # groupedIdx is the group index, ascending: row i <-> weight group i (NOT 0 for empty rows)
    assert torch.equal(kv[:, 0], torch.arange(E, dtype=torch.int64))
    assert torch.equal(kv[:, 1], counts)
    # the eight non-empty rows carry their own (id, count), every other row has size 0
    nonempty = {int(i) for i in torch.nonzero(kv[:, 1]).flatten()}
    assert nonempty == set(IDS)
    assert [(int(kv[i, 0]), int(kv[i, 1])) for i in IDS] == [(i, 1) for i in IDS]
    assert int(kv[:, 1].sum()) == 8
    assert bool((kv[:, 1] >= 0).all())


def test_builder_is_idempotent_and_shared_by_identity():
    kv_gl.reset_for_tests()
    counts = _counts()
    a = kv_gl.cached(counts, E)
    b = kv_gl.cached(counts, E)
    assert a is b, "the second projection must reuse the same buffer object"
    assert kv_gl.metrics()["builds"] == 1 and kv_gl.metrics()["reuses"] == 1
    # a different counts tensor rebuilds (never serves a stale size column)
    other = _counts()
    other[7] = 2
    c = kv_gl.cached(other, E)
    assert c is a and torch.equal(a[:, 1], other)


def test_builder_refuses_mismatched_length():
    kv_gl.reset_for_tests()
    assert kv_gl.build(torch.zeros(8, dtype=torch.int64), E) is None
    assert kv_gl.metrics()["refusals"].get("bad_counts") == 1


def test_builder_casts_int32_without_extra_launch():
    kv_gl.reset_for_tests()
    counts = _counts().to(torch.int32)
    kv = kv_gl.build(counts, E)
    assert kv is not None and kv.dtype == torch.int64
    assert torch.equal(kv[:, 1], counts.to(torch.int64))


# ---------------------------------------------------------------------------------------------
# 4. capture-safety: no host-side value read may exist in the builder
# ---------------------------------------------------------------------------------------------
HOST_READS = {"item", "cpu", "tolist", "numpy", "to_local", "tolist"}


def test_builder_contains_no_host_tensor_read():
    src = Path(kv_gl.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    bad = sorted({n.attr for n in ast.walk(tree)
                  if isinstance(n, ast.Attribute) and n.attr in HOST_READS})
    assert bad == [], f"host-side tensor reads in the builder: {bad}"
    strings = [n.value for n in ast.walk(tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    assert not [s for s in strings if s.strip() in {'"cpu"', "cpu"}]
    # the four operations that make the construction capture-encodable, by name
    for required in ("copy_", "arange", "empty", "zero_"):
        assert required in src


def test_builder_does_not_read_the_environment():
    src = Path(kv_gl.__file__).read_text(encoding="utf-8")
    assert "os.environ" not in src and "import os" not in src, (
        "the switch belongs to the bridge: the builder must be pure torch")


# ---------------------------------------------------------------------------------------------
# 5. passthrough: anything unusual keeps the vendor semantics
# ---------------------------------------------------------------------------------------------
def test_serve_passes_through_when_group_list_is_already_type_2(vendor, monkeypatch):
    monkeypatch.setattr(bridge, "_OP", None)
    kw = dict(x=[torch.zeros((8, 4), dtype=torch.bfloat16)],
              weight=[torch.zeros((E, 4, 3), dtype=torch.bfloat16)],
              bias=None, split_item=2, group_list_type=2, group_type=0,
              group_list=torch.zeros((E, 2), dtype=torch.int64))
    out = bridge._serve(**kw)
    assert isinstance(out, list) and len(out) == 1
    assert vendor.calls[0]["group_list_type"] == 2
    assert bridge.metrics()["passthrough"].get("shape") == 1


def test_serve_passes_through_on_counts_length_mismatch(vendor, monkeypatch):
    monkeypatch.setattr(bridge, "_OP", None)
    out = bridge._serve(x=[torch.zeros((8, 4), dtype=torch.bfloat16)],
                        weight=[torch.zeros((E, 4, 3), dtype=torch.bfloat16)],
                        bias=None, split_item=2, group_list_type=1, group_type=0,
                        group_list=torch.ones(8, dtype=torch.int64))
    assert isinstance(out, list) and len(out) == 1
    assert vendor.calls[0]["group_list_type"] == 1
    assert bridge.metrics()["passthrough"].get("counts_len") == 1
