"""P3 CPU tests: the band rule, the one-statement substitution, fail-closed install, metrics.

Nothing here needs a card.  The device-side criteria (L1/L2/D, C1-C4, G1) live in
``.work/qwen4/design/raw/P3_impl_dev.py`` and ``P3_impl_c1.py``; their numbers are in
``P3_IMPL.md``.  What must be provable on CPU is the *shape* of the decisions:
S -> grid, one statement replaced, default off, counters published.
"""

from __future__ import annotations

import textwrap

import pytest

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_moe_down as qmd
from tileinfer.providers.capability import moe_down as md


@pytest.fixture(autouse=True)
def _clean():
    qmd.reset_for_tests()
    yield
    qmd.reset_for_tests()


# --------------------------------------------------------------------------- band rule
def test_band_main_is_p16_for_decode_one() -> None:
    """S=8 is the main case and must reproduce G0's chosen arm exactly: P=8x2, BN=1024."""
    b = md.band_for(8)
    assert (b["BN"], b["NS"], b["BK"], b["P"], b["kernel"]) == (1024, 2, 64, 16, "main")


def test_band_is_pure_integer_and_monotone_in_p() -> None:
    for s in range(1, 33):
        b = md.band_for(s)
        assert b["P"] == s * b["NS"]
        assert b["kernel"] in ("main", "wide")
        assert b["S"] == s
    # S <= 16 keeps one 16-row tile, so ROUNDS is implicitly 1 (BN=1024 fits the UB budget)
    for s in range(1, 17):
        assert md.band_for(s)["kernel"] == "main"
    # above 16 the wide shape halves BN so two accumulators still fit
    assert md.band_for(17)["BN"] == 512


def test_shipped_band_is_the_measured_one() -> None:
    """G1 (num_stages=2): only S=8 wins (11.389 vs 18.460 us); S=16 is a **tie**
    (21.073 vs 21.012, 1.001x) and S=32 loses 14.4 us (43.855 vs 29.437).

    The design shipped S<=32 on a cost model that predates G0's delta.  The band is narrowed
    on measurement, not on taste (plan 10.3), and the narrowing must stay visible here so a
    later widening has to argue with the numbers.
    """
    assert md.BAND_MAIN_S == 8
    assert md.BAND_WIDE_S == 8
    import torch

    def t(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype)

    # 9 rows is outside the shipped band: the plan agrees (the CPU device check also rejects)
    x = t((9, md.K))
    w = t((md.E, md.K, md.N))
    c = torch.zeros(md.E, dtype=torch.int64)
    assert md.plan(x, w, c) is None


def test_band_ub_budget_fits_the_950_unified_buffer() -> None:
    """Plan 10.1: acc + w tile + output tile + decode temporaries must fit 256 KiB."""
    UB = 256 * 1024
    for s in (8, 16, 17, 32):
        b = md.band_for(s)
        acc = 16 * b["BN"] * 4
        w = b["BK"] * b["BN"] * 2
        out = 16 * b["BN"] * 2
        assert acc + w + out <= UB, (s, b, acc + w + out)


def test_plan_rejects_everything_it_cannot_prove() -> None:
    import torch

    def t(shape, dtype=torch.bfloat16):
        return torch.empty(shape, dtype=dtype)

    x = t((8, md.K))
    w = t((md.E, md.K, md.N))
    c = torch.zeros(md.E, dtype=torch.int64)
    # a CPU tensor is never in band (the kernel only exists for npu)
    assert md.plan(x, w, c) is None
    # wrong width / wrong K / non-2D
    assert md.plan(t((8, md.K + 1)), w, c) is None
    assert md.plan(x, t((md.E, md.K, md.N + 1)), c) is None
    assert md.plan(t((8, 4, md.K)), w, c) is None
    # wrong dtype and wrong counts length
    assert md.plan(t((8, md.K), torch.float16), w, c) is None
    assert md.plan(x, w, torch.zeros(md.E - 1, dtype=torch.int64)) is None


def test_band_outside_is_delegated_not_raised() -> None:
    b = md.plan.__doc__ or ""
    assert "delegate" in b.lower()
    assert md.BAND_WIDE_S >= md.BAND_MAIN_S


# --------------------------------------------------------------------------- the patch
_VENDOR_LIKE = '''
    def apply_gmm2(self, mlp_compute_input: MoEMlpComputeInput, hidden_states, act_out_scale):
        layer = mlp_compute_input.layer
        assert layer is not None
        _, w2 = self.get_mlp_weights(layer)
        w2 = self._maybe_transpose(w2, mlp_compute_input.need_trans)
        w2_bias = layer.w2_bias if self.moe.has_bias else None
        silu_out = hidden_states
        hidden_states = torch_npu.npu_grouped_matmul(
            x=[hidden_states],
            weight=w2 if isinstance(w2, list) else [w2],
            bias=[w2_bias.to(dtype=torch.float32)] if w2_bias is not None else None,
            split_item=2,
            group_list_type=mlp_compute_input.group_list_type,
            group_type=0,
            group_list=mlp_compute_input.group_list,
        )[0]

        if self._lora_routing is not None:
            moe_lora_apply_w2(...)
            self._lora_routing = None
        return hidden_states
'''


def test_patched_source_replaces_exactly_one_statement() -> None:
    plan = qmd._patched_source(_VENDOR_LIKE)
    src = plan["source"]
    assert src.count("torch_npu.npu_grouped_matmul(") == 0
    assert src.count("_tileinfer_moe_down_gmm2(hidden_states, w2, w2_bias, mlp_compute_input)") == 1
    assert plan["removed_lines"] == 9
    # every other line survives byte-identically (this is the P2 "only the statement moves")
    before = textwrap.dedent(_VENDOR_LIKE).splitlines()
    after = src.splitlines()
    removed = plan["removed"].splitlines()
    rest_before = [ln for ln in before if ln not in removed]
    rest_after = [ln for ln in after if "_tileinfer_moe_down_gmm2" not in ln]
    assert rest_before == rest_after
    # the LoRA tail is untouched
    assert "moe_lora_apply_w2(...)" in src


def test_patched_source_fails_closed_on_two_anchors() -> None:
    twice = _VENDOR_LIKE + "\n        y = torch_npu.npu_grouped_matmul(x=[x], weight=[w])[0]\n"
    with pytest.raises(RuntimeError, match="exactly 1"):
        qmd._patched_source(twice)


def test_patched_source_fails_closed_without_the_closing_subscript() -> None:
    broken = _VENDOR_LIKE.replace("        )[0]", "        ]")
    with pytest.raises(RuntimeError, match=r"\)\[0\]"):
        qmd._patched_source(broken)


# --------------------------------------------------------------------------- install gate
def test_install_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_DOWN", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MOE_DOWN", raising=False)
    report = qmd.install()
    assert report["installed"] is False
    assert "disabled" in report["reason"]
    # nothing was imported from vllm and the provider never served a call
    assert md.metrics()["ours_calls"] == 0
    assert md.metrics()["enabled"] is False


def test_enable_flag_is_read_once_and_can_be_overridden(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_DOWN", "1")
    assert qmd.configure_from_env()["enabled"] is True
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_DOWN", "1")
    assert qmd.configure_from_env()["enabled"] is False


def test_out_of_band_call_is_delegated_and_counted(monkeypatch) -> None:
    """Fail-closed *and* visible: the delegation must move a counter, not just be silent."""
    import torch

    sentinel = torch.empty(1)
    monkeypatch.setattr(md, "vendor_grouped_matmul", lambda *a, **k: sentinel)
    x = torch.empty(8, md.K, dtype=torch.bfloat16)
    w = torch.empty(md.E, md.K, md.N, dtype=torch.bfloat16)
    c = torch.zeros(md.E, dtype=torch.int64)
    # disabled first: the env gate is checked before the shape gate
    assert md.serve(x, w, c) is sentinel
    assert md.metrics()["fallback_disabled"] == 1
    # plan() returns None on CPU, so enabling it exercises the shape gate
    md.configure(True)
    assert md.serve(x, w, c) is sentinel
    assert md.metrics()["fallback_shape"] == 1
    assert md.metrics()["fallback_disabled"] == 1
    assert md.metrics()["ours_calls"] == 0


# --------------------------------------------------------------------------- retirement
def test_retire_is_sticky_and_loud() -> None:
    md.retire("unit test")
    md.retire("second reason must not overwrite")
    m = md.metrics()
    assert m["retired_reason"] == "unit test"
    assert m["retired"] == 1
    assert m["mode"] == "vendor"


def test_metrics_snapshot_carries_the_down_block() -> None:
    metrics.record_moe_down(md.metrics)
    snap = metrics.COUNTERS.snapshot()
    assert "moe_down" in snap
    assert set(snap["moe_down"]) >= {"ours_calls", "delegated_calls", "fallback_shape",
                                     "fallback_disabled", "mode", "band", "retired_reason"}


def test_bridge_metrics_include_the_install_report(monkeypatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_DOWN", raising=False)
    qmd.install()
    m = qmd.metrics()
    assert "install" in m and m["install"]["installed"] is False
    assert m["band"] == {"main_s": md.BAND_MAIN_S, "wide_s": md.BAND_WIDE_S}


# --------------------------------------------------------------------------- delegation
def test_out_of_band_moves_both_the_reason_and_the_total(monkeypatch) -> None:
    """F1: ``delegated_calls`` must be a live count, not a declared field.

    The C4 c=8 criterion is "``delegated_calls`` > 0" - a counter that never moves makes that
    criterion pass-or-fail for the wrong reason.  Here the shape gate is the trigger, so the
    *reason* (``fallback_shape``) and the *total* (``delegated_calls``) must move together.
    """
    import torch

    sentinel = torch.empty(1)
    monkeypatch.setattr(md, "vendor_grouped_matmul", lambda *a, **k: sentinel)
    md.configure(True)
    x = torch.empty(9, md.K, dtype=torch.bfloat16)        # outside the band
    w = torch.empty(md.E, md.K, md.N, dtype=torch.bfloat16)
    c = torch.zeros(md.E, dtype=torch.int64)
    assert md.serve(x, w, c) is sentinel
    m = md.metrics()
    assert (m["fallback_shape"], m["delegated_calls"], m["ours_calls"]) == (1, 1, 0)


def test_disabled_call_also_counts_as_delegated(monkeypatch) -> None:
    """The total is a superset of every reason: disabled delegates too."""
    import torch

    sentinel = torch.empty(1)
    monkeypatch.setattr(md, "vendor_grouped_matmul", lambda *a, **k: sentinel)
    x = torch.empty(8, md.K, dtype=torch.bfloat16)
    w = torch.empty(md.E, md.K, md.N, dtype=torch.bfloat16)
    c = torch.zeros(md.E, dtype=torch.int64)
    assert md.serve(x, w, c) is sentinel
    m = md.metrics()
    assert (m["fallback_disabled"], m["delegated_calls"], m["fallback_shape"]) == (1, 1, 0)


def test_retired_call_delegates_without_a_shape_event(monkeypatch) -> None:
    """Retirement is a reason the shape gate cannot see: the total must still move.

    The shape gate is evaluated first on purpose (an out-of-band call was never eligible, so
    reporting it as a probe failure would mislabel it); this test therefore forces an in-band
    plan so the retired branch is the one that answers.
    """
    import torch

    sentinel = torch.empty(1)
    monkeypatch.setattr(md, "vendor_grouped_matmul", lambda *a, **k: sentinel)
    monkeypatch.setattr(md, "plan", lambda *a: {"S": 8, "BN": 1024, "NS": 2, "BK": 64,
                                               "kernel": "main", "P": 16})
    monkeypatch.setattr(md, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("must not launch")))
    md.configure(True)
    md.retire("unit test")
    x = torch.empty(8, md.K, dtype=torch.bfloat16)
    w = torch.empty(md.E, md.K, md.N, dtype=torch.bfloat16)
    c = torch.zeros(md.E, dtype=torch.int64)
    assert md.serve(x, w, c) is sentinel
    m = md.metrics()
    assert (m["fallback_probe"], m["delegated_calls"], m["fallback_shape"]) == (1, 1, 0)


def test_uninstall_stands_down_and_says_so(monkeypatch) -> None:
    """①: after uninstall the metrics must not still claim ``mode=ours``."""
    md.configure(True)
    monkeypatch.setattr(qmd, "_ORIG", object())
    monkeypatch.setattr(qmd, "_INSTALLED", True, raising=False)
    qmd._REPORT = {"installed": True, "reason": "ok"}
    # uninstall() re-imports the vendor module; stub it out so the CPU test stays offline
    import sys
    import types

    fake = types.ModuleType("vllm_ascend.ops.fused_moe.routed_experts")

    class _Cls:
        @staticmethod
        def apply_gmm2(*a, **k):  # pragma: no cover - never called here
            return None

    fake.AscendUnquantizedFusedMoEMethod = _Cls
    fake._tileinfer_moe_down_gmm2 = lambda *a, **k: None
    sys.modules.setdefault("vllm_ascend", types.ModuleType("vllm_ascend"))
    sys.modules.setdefault("vllm_ascend.ops", types.ModuleType("vllm_ascend.ops"))
    sys.modules.setdefault("vllm_ascend.ops.fused_moe", types.ModuleType("vllm_ascend.ops.fused_moe"))
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.routed_experts", fake)

    qmd.uninstall()
    m = qmd.metrics()
    assert m["installed"] is False
    assert m["enabled"] is False
    assert m["mode"] == "vendor"
    assert m["install"]["reason"] == "uninstalled"
