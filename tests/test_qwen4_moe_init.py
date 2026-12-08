"""P4i CPU tests: the band rule, the one-token substitution, fail-closed install, metrics.

Nothing here needs a card.  The device-side criteria -- bitwise rows / `expanded_row_idx` /
`counts` over T=1/2/4/8/16 and four expert distributions, the two "eri written the wrong way"
negative controls, the same-process A/B latency, graph capture/replay and both fallback paths --
live in ``.work/qwen4/design/raw/p4i_selftest.py`` and its numbers are in ``p4i_selftest.json``.

What must be provable on CPU is the *shape* of the decisions (P3's split, same reasoning):
band -> kernel, one callee renamed with the arguments untouched, default off, every unprovable
call delegated and counted.
"""

from __future__ import annotations

import textwrap

import pytest
import torch

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_moe_init as qmi
from tileinfer.providers.capability import moe_init as mi


@pytest.fixture(autouse=True)
def _clean():
    qmi.reset_for_tests()
    yield
    qmi.reset_for_tests()


# --------------------------------------------------------------------------- band rule
def test_band_is_the_measured_decode_band() -> None:
    """P4i measured T=1 at 0.18x and T=8 at 0.49x of the vendor; T=16 is the slot ceiling."""
    assert mi.BAND_T == 16
    assert mi.MAX_SLOTS == 128
    assert mi.BAND_T * mi.K == mi.MAX_SLOTS


def test_band_for_is_pure_integer_and_power_of_two() -> None:
    for s in range(1, 129):
        b = mi.band_for(s)
        assert b["S"] == s and b["P"] == s
        # the rank step loads all slot ids in one tl.arange block, so SP must be a power of two
        assert b["SP"] >= s and b["SP"] & (b["SP"] - 1) == 0
    assert mi.band_for(8)["SP"] == 8
    assert mi.band_for(24)["SP"] == 32


def test_bands_coincide_for_topk8_but_not_for_a_narrow_topk() -> None:
    """`auto` is a *token* band, `plan` is a *slot* limit: with top_k=8 they meet at T=16.

    A narrower top_k separates them, which is the reason the two limits are spelled apart at
    all: a future top_k=1 model must not silently take an unmeasured 20-token shape.
    """
    mi.configure("auto")
    assert mi.in_band(16) and not mi.in_band(17)
    mi.configure("vendor")
    assert not mi.in_band(8)          # mode vendor never claims a shape
    mi.configure("ours")
    assert mi.in_band(16)


def test_plan_rejects_everything_it_cannot_prove() -> None:
    import torch

    mi.configure("ours")
    x = torch.empty(1, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(1, mi.K, dtype=torch.int32)
    # a CPU tensor is never in band (the kernel only exists for npu)
    assert mi.plan(x, ids, mi.K, mi.E) is None
    # wrong dtype / wrong expert count / active_num not the slot count
    assert mi.plan(x.to(torch.float16), ids, mi.K, mi.E) is None
    assert mi.plan(x, ids.to(torch.int64), mi.K, mi.E) is None
    assert mi.plan(x, ids, mi.K + 1, mi.E) is None
    assert mi.plan(x, ids, mi.K, mi.E + 1) is None
    # hidden must be a power of two (one tl.arange tile per row)
    assert mi.plan(torch.empty(1, mi.H + 1, dtype=torch.bfloat16), ids, mi.K, mi.E) is None
    # topk_ids must have one row per token
    assert mi.plan(x, torch.empty(2, mi.K, dtype=torch.int32), mi.K, mi.E) is None


def test_histogram_chunks_fit_the_narrowest_grid() -> None:
    """``E // NBC`` chunks are run by the first programs, so they must fit the smallest grid."""
    assert mi.E % mi.NBC == 0
    assert mi.E // mi.NBC <= mi.K          # 4 chunks <= 8 slots at T=1


# --------------------------------------------------------------------------- the kernel source
def test_kernel_rank_is_slot_to_dest_and_ties_ascend() -> None:
    """Both documented inversions are static properties of this 12-line kernel: pin them.

    ``expanded_row_idx`` is **slot -> dest** (``ERI[pid] = dest``, not ``ERI[dest] = pid``) and
    the tie-break inside one expert is **ascending slot index** (``idx < pid``).  Getting either
    backwards still produces a correct finalize output -- all top_k rows of a token hold the same
    token -- so nothing downstream catches it.  ``p4i_proto.py`` had the first inversion and
    ``P4_verify.py`` the second; this test is the cheap half of the guard, the device probe's
    ``eri`` comparison is the other half.
    """
    if not mi._TRITON_AVAILABLE:  # pragma: no cover - a triton-less box still imports the module
        pytest.skip("triton not importable: no kernel source to inspect")
    import inspect

    src = textwrap.dedent(inspect.getsource(mi._decode_init.fn))
    assert "tl.store(ERI + pid, dest)" in src          # slot -> dest
    assert "tl.store(ERI + dest" not in src            # never dest -> slot
    assert "(e == mine) & (idx < pid)" in src          # stable: earlier slot wins the tie
    assert "idx > pid" not in src


def test_probe_covers_the_three_required_distributions() -> None:
    names = {name for name, _ in mi._PROBE_CASES}
    assert {"alldup", "twocluster", "uniform"} <= names
    # every case is one token per row and exactly top_k slots wide
    for _, ids in mi._PROBE_CASES:
        assert len(ids) == mi.K
    # "twocluster" interleaves experts, which is what makes the direction error observable:
    # on a monotone distribution the permutation is the identity and inverting it is a no-op
    ids = dict(mi._PROBE_CASES)["twocluster"]
    assert ids != sorted(ids)
    assert mi._PROBE_SHAPES[0] == 1


# --------------------------------------------------------------------------- the patch
_VENDOR_LIKE = '''
    def token_dispatch(self, token_dispatch_input):
        restore_shape = hidden_states.shape
        first_expert_idx = 0
        last_expert_idx = self.num_experts_local
        global_num_experts = self.num_experts_local
        sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = DeviceOperator.npu_moe_init_routing(
            hidden_states,
            topk_ids,
            scale=dynamic_scale,
            active_num=num_tokens * self.top_k,
            expert_num=global_num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[first_expert_idx, last_expert_idx],
            quant_mode=quant_mode,
            act_quant_type=act_quant_type,
        )
        expert_tokens = expert_tokens.to(torch.int64)
        return sorted_hidden_states
'''


def test_patched_source_renames_the_callee_and_nothing_else() -> None:
    plan = qmi._patched_source(_VENDOR_LIKE)
    src = plan["source"]
    assert src.count("DeviceOperator.npu_moe_init_routing(") == 0
    assert src.count("_tileinfer_moe_init_routing(") == 1
    # the *arguments* are byte-identical: a vendor upgrade that adds one still patches correctly
    before = textwrap.dedent(_VENDOR_LIKE)
    after = src
    strip = lambda t: t.replace("DeviceOperator.npu_moe_init_routing(", "") \
        .replace("_tileinfer_moe_init_routing(", "")
    assert strip(before) == strip(after)
    # and the other lines are untouched
    rest = [ln for ln in textwrap.dedent(_VENDOR_LIKE).splitlines()
            if "npu_moe_init_routing" not in ln]
    assert rest == [ln for ln in src.splitlines() if "_tileinfer_moe_init_routing" not in ln]
    assert plan["removed_lines"] == 1


def test_patched_source_fails_closed_on_two_anchors() -> None:
    twice = _VENDOR_LIKE + (
        "\n        a, b, c, d = DeviceOperator.npu_moe_init_routing("
        "\n            x, ids, active_num=1, expert_num=256)\n")
    with pytest.raises(RuntimeError, match="exactly 1"):
        qmi._patched_source(twice)


def test_patched_source_fails_closed_when_the_return_arity_changes() -> None:
    """The assignment target is the upgrade alarm: a different arity must not be patched."""
    changed = _VENDOR_LIKE.replace(
        "sorted_hidden_states, expanded_row_idx, expert_tokens, dynamic_scale = ",
        "sorted_hidden_states, expanded_row_idx, expert_tokens = ")
    with pytest.raises(RuntimeError, match="4 expected names"):
        qmi._patched_source(changed)


def test_patched_source_refuses_to_patch_twice() -> None:
    once = qmi._patched_source(_VENDOR_LIKE)["source"]
    with pytest.raises(RuntimeError, match="already patched"):
        qmi._patched_source(once)


# --------------------------------------------------------------------------- install gate
def test_install_fails_closed_without_the_vendor_module(monkeypatch) -> None:
    """Default mode is ``auto``; a box that cannot reach the device patches nothing.

    The default moved from ``vendor`` to ``auto`` after the P4i service A/B (9.997 -> 9.774 ms
    TPOT).  What must *not* move is this: when the provider reports itself unavailable the
    install reports the reason and leaves ``_ORIG`` unset, so the vendor call is never replaced.
    The unavailability is forced here instead of relying on the box, because a full CI host
    *can* install (there the probe runs and passes, which is the other half of the gate).
    """
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_INIT_MODE", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", raising=False)
    monkeypatch.setattr(mi, "available", lambda: (False, "forced unavailable (test)"))
    report = qmi.install()
    assert report["mode"] == "auto"
    assert report["installed"] is False
    assert "forced unavailable" in report["reason"]
    assert qmi._ORIG is None
    assert mi.metrics()["ours_calls"] == 0


def test_the_auto_default_installs_when_provider_and_probe_agree(monkeypatch) -> None:
    """The shipped ``auto`` default really does reach the patch step when both gates say yes.

    This is the assertion that would have caught "the default was flipped but the installer still
    short-circuits".  The three gates are forced (provider, probe, patcher) instead of read from
    the box, for two reasons: on a host whose cards are busy the *probe* fails while
    ``available()`` is still true -- a different, also valid, fail-closed path covered by the next
    test -- and the real patcher rewrites a process-global vendor class, which must not leak into
    other tests.
    """
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_INIT_MODE", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", raising=False)
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "ok", "groups": []})
    called = {}

    def _fake_patch():
        called["yes"] = True
        return {"installed": True, "reason": "patched", "targets": 1}

    monkeypatch.setattr(qmi, "_install_patch", _fake_patch)
    report = qmi.install()
    assert report["mode"] == "auto"
    assert called.get("yes") is True, "the auto default short-circuited before the patcher"
    assert report["installed"] is True


def test_the_auto_default_stays_fail_closed_when_the_probe_disagrees(monkeypatch) -> None:
    """A provider that is available but a probe that fails must still patch nothing."""
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_INIT_MODE", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", raising=False)
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "failed", "reason": "1 ulp"})
    patched = {"yes": False}

    def _fake_patch():
        patched["yes"] = True
        return {"installed": True, "reason": "patched"}

    monkeypatch.setattr(qmi, "_install_patch", _fake_patch)
    report = qmi.install()
    assert report["mode"] == "auto"
    assert report["installed"] is False
    assert patched["yes"] is False, "a failed probe must not reach the patcher"
    assert qmi._ORIG is None
    assert mi.metrics()["ours_calls"] == 0


def test_disable_still_reports_vendor(monkeypatch) -> None:
    """``TILEINFER_DISABLE_QWEN4_MOE_INIT=1`` wins over the new default and reports ``vendor``."""
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_INIT_MODE", raising=False)
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", "1")
    report = qmi.install()
    assert report["installed"] is False
    assert report["mode"] == "vendor"
    assert qmi._ORIG is None


def test_mode_and_disable_are_read_once(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "auto")
    assert qmi.configure_from_env()["mode"] == "auto"
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    assert qmi.configure_from_env()["mode"] == "ours"
    # an unknown value is the shipped default, never "yes" (the default is "auto" since P4i)
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "1")
    assert qmi.configure_from_env()["mode"] == "auto"
    # the kill switch wins over any mode
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", "1")
    env = qmi.configure_from_env()
    assert env["mode"] == "vendor" and env["disabled_by"] == "TILEINFER_DISABLE_QWEN4_MOE_INIT"


# --------------------------------------------------------------------------- the trace face
def _static_args(**kw):
    x = torch.empty(1, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(1, mi.K, dtype=torch.int32)
    args = dict(scale=None, active_num=mi.K, expert_num=mi.E, expert_tokens_num_type=1,
                expert_tokens_num_flag=True, active_expert_range=[0, mi.E], quant_mode=-1,
                act_quant_type=None)
    args.update(kw)
    return x, ids, args


@pytest.mark.parametrize("override", [
    {"quant_mode": 3},                     # a quant call keeps its own vendor operator
    {"scale": torch.ones(1, mi.H)},        # fused quantizer
    {"act_quant_type": torch.float8_e4m3fn},
    {"expert_tokens_num_type": 0},         # cumsum instead of per-expert count
    {"expert_tokens_num_flag": False},
    {"active_expert_range": [0, 128]},     # EP shard: counts semantics change
    {"active_expert_range": None},
    {"active_expert_range": "bad"},
])
def test_trace_face_declines_anything_it_cannot_prove(monkeypatch, override) -> None:
    called: list[str] = []

    class _Op:
        def __call__(self, *a, **k):
            called.append("op")
            raise AssertionError("the custom op must not be reached")

    sentinel = object()
    monkeypatch.setattr(qmi, "_OP", _Op())
    monkeypatch.setattr(qmi, "_VENDOR", lambda *a, **k: sentinel)
    monkeypatch.setattr(qmi, "_on_npu", lambda t: True)   # the device is not the reason here
    x, ids, args = _static_args(**override)
    assert qmi._serve_init(x, ids, **args) is sentinel
    assert called == []
    assert mi.metrics()["fallback_static"] >= 1
    # the vendor got the caller's own arguments, unchanged
    seen = {}
    monkeypatch.setattr(qmi, "_VENDOR", lambda *a, **k: seen.update(k) or sentinel)
    qmi._serve_init(x, ids, **args)
    assert seen == args


def test_trace_face_declines_a_non_bf16_or_cpu_input(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(qmi, "_OP", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setattr(qmi, "_VENDOR", lambda *a, **k: sentinel)
    monkeypatch.setattr(qmi, "_on_npu", lambda t: True)
    x, ids, args = _static_args()
    assert qmi._serve_init(x.to(torch.float16), ids, **args) is sentinel
    assert qmi._serve_init(x, ids.to(torch.int64), **args) is sentinel
    # ... and a genuinely CPU tensor is not the trace face of a device run (no seam patched)
    monkeypatch.undo()
    monkeypatch.setattr(qmi, "_VENDOR", lambda *a, **k: sentinel)
    assert qmi._serve_init(x, ids, **args) is sentinel


def test_trace_face_calls_the_op_in_band(monkeypatch) -> None:
    got = {}

    def fake_op(x, ids, active_num, expert_num, lo, hi):
        got.update(active_num=active_num, expert_num=expert_num, lo=lo, hi=hi)
        return ("sh", "eri", "cnt", "ds")

    monkeypatch.setattr(qmi, "_OP", fake_op)
    monkeypatch.setattr(qmi, "_VENDOR", lambda *a, **k: (_ for _ in ()).throw(AssertionError))
    monkeypatch.setattr(qmi, "_on_npu", lambda t: True)
    x, ids, args = _static_args()
    out = qmi._serve_init(x, ids, **args)
    assert out == ("sh", "eri", "cnt", "ds")
    assert got == {"active_num": mi.K, "expert_num": mi.E, "lo": 0, "hi": mi.E}
    assert mi.metrics()["fallback_static"] == 0


# --------------------------------------------------------------------------- fallbacks
def test_serve_delegates_and_counts_every_reason(monkeypatch) -> None:
    sentinel = ("v",)
    monkeypatch.setattr(mi, "vendor_init", lambda *a, **k: sentinel)
    x = torch.empty(1, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(1, mi.K, dtype=torch.int32)
    # disabled first: the mode gate is checked before the shape gate
    assert mi.serve(x, ids, mi.K, mi.E) is sentinel
    assert mi.metrics()["fallback_disabled"] == 1
    # enabled but on CPU: the shape gate answers
    mi.configure("ours")
    assert mi.serve(x, ids, mi.K, mi.E) is sentinel
    m = mi.metrics()
    assert (m["fallback_shape"], m["fallback_disabled"], m["delegated_calls"]) == (1, 1, 2)
    assert m["ours_calls"] == 0


def test_band_rejection_is_counted_apart_from_shape(monkeypatch) -> None:
    """``auto`` must decline an unmeasured token count *visibly*: a top_k=1 shape proves it."""
    sentinel = ("v",)
    monkeypatch.setattr(mi, "vendor_init", lambda *a, **k: sentinel)
    monkeypatch.setattr(mi, "plan", lambda *a: {"T": 20, "K": 1, "N": 2048, "NE": mi.E,
                                               "S": 20, "SP": 32, "P": 20})
    monkeypatch.setattr(mi, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    mi.configure("auto")
    x = torch.empty(20, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(20, 1, dtype=torch.int32)
    assert mi.serve(x, ids, 20, mi.E) is sentinel
    assert mi.metrics()["fallback_band"] == 1
    # the same shape under `ours` is taken (its limit is the slot count, not the token count)
    mi.configure("ours")
    monkeypatch.setattr(mi, "launch", lambda *a: ("ours",))
    monkeypatch.setattr(mi, "_PROBED", True)
    monkeypatch.setattr(mi, "_CAPTURE_SAFE", True)
    assert mi.serve(x, ids, 20, mi.E) == ("ours",)


def test_kernel_errors_retire_and_delegate(monkeypatch) -> None:
    sentinel = ("v",)
    monkeypatch.setattr(mi, "vendor_init", lambda *a, **k: sentinel)
    monkeypatch.setattr(mi, "plan", lambda *a: {"T": 1, "K": 8, "N": 2048, "NE": mi.E,
                                               "S": 8, "SP": 8, "P": 8})
    monkeypatch.setattr(mi, "launch", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(mi, "_PROBED", True)
    monkeypatch.setattr(mi, "_CAPTURE_SAFE", True)
    mi.configure("ours")
    x = torch.empty(1, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(1, mi.K, dtype=torch.int32)
    assert mi.serve(x, ids, mi.K, mi.E) is sentinel
    m = mi.metrics()
    assert (m["kernel_errors"], m["delegated_calls"], m["retired"]) == (1, 1, 1)
    assert "boom" in m["retired_reason"]
    # ``ours_calls`` counts *launches attempted* (same accounting as moe_down): the failed one
    # is visible, and that is the number that explains a missing win.
    assert m["ours_calls"] == 1
    # retired is sticky: the next call delegates without touching the kernel
    assert mi.serve(x, ids, mi.K, mi.E) is sentinel
    m = mi.metrics()
    assert (m["ours_calls"], m["delegated_calls"], m["fallback_probe"]) == (1, 2, 1)


def test_capture_before_the_probe_records_the_vendor(monkeypatch) -> None:
    """A capture that starts before the first real execution must not freeze an unproven op."""
    sentinel = ("v",)
    monkeypatch.setattr(mi, "vendor_init", lambda *a, **k: sentinel)
    monkeypatch.setattr(mi, "plan", lambda *a: {"T": 1, "K": 8, "N": 2048, "NE": mi.E,
                                               "S": 8, "SP": 8, "P": 8})
    monkeypatch.setattr(mi, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setattr(mi, "_is_capturing", lambda: True)
    monkeypatch.setattr(mi, "_PROBED", False)
    mi.configure("ours")
    x = torch.empty(1, mi.H, dtype=torch.bfloat16)
    ids = torch.empty(1, mi.K, dtype=torch.int32)
    assert mi.serve(x, ids, mi.K, mi.E) is sentinel
    m = mi.metrics()
    assert (m["fallback_capture"], m["retired"]) == (1, 0)   # delegated, not retired


def test_retire_is_sticky_and_loud() -> None:
    mi.retire("unit test")
    mi.retire("second reason must not overwrite")
    m = mi.metrics()
    assert m["retired_reason"] == "unit test"
    assert m["retired"] == 1
    assert m["mode"] == "vendor" or not m["enabled"]


# --------------------------------------------------------------------------- install wiring
class _FakeDeviceOperator:
    def __init__(self):
        self.calls = []

    def npu_moe_init_routing(self, *a, **k):
        self.calls.append((a, k))
        return ("v",)


def _fake_vendor_module(monkeypatch, src: str = _VENDOR_LIKE):
    """A stand-in ``vllm_ascend.ops.fused_moe.token_dispatcher`` with the vendor body.

    ``inspect.getsource`` needs a real file, so the installer's source reader is patched to
    return the same body.  Everything else - the anchor search, the exec, the namespace
    publication, the vendor capture - runs for real.
    """
    import sys
    import types

    for name in ("vllm_ascend", "vllm_ascend.ops", "vllm_ascend.ops.fused_moe"):
        sys.modules.setdefault(name, types.ModuleType(name))
    mod = types.ModuleType("vllm_ascend.ops.fused_moe.token_dispatcher")
    ns = {"DeviceOperator": _FakeDeviceOperator(), "torch": torch}
    exec(compile(textwrap.dedent(src), "<fake>", "exec"), ns)  # noqa: S102

    class _Cls:
        def token_dispatch(self, *a, **k):  # pragma: no cover - replaced by exec below
            return None

    _Cls.token_dispatch = ns["token_dispatch"]
    mod.TokenDispatcherWithAllGather = _Cls
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.token_dispatcher", mod)
    monkeypatch.setattr(qmi, "_inspect_source", lambda fn: textwrap.dedent(src))
    return mod, _Cls, ns


def test_install_patches_one_callee_and_publishes_the_shim(monkeypatch) -> None:
    mod, cls, ns = _fake_vendor_module(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "ok"})
    report = qmi.install()
    assert report["installed"] is True, report
    assert report["removed_lines"] == 1
    assert "DeviceOperator.npu_moe_init_routing(" in report["removed"]
    assert "_tileinfer_moe_init_routing(" in report["inserted"]
    # dynamo resolves globals through the vendor *module* namespace, so it must be there too
    assert mod._tileinfer_moe_init_routing is qmi._serve_init
    assert getattr(cls.token_dispatch, "__tileinfer_moe_init__", False)
    # the vendor entry point was captured from the same namespace the patched body uses
    assert qmi._VENDOR == ns["DeviceOperator"].npu_moe_init_routing
    # idempotent
    assert qmi.install()["reason"] == "already installed"


def test_install_refuses_when_the_probe_fails(monkeypatch) -> None:
    """A non-bitwise probe must leave the vendor path **completely** unwired."""
    mod, cls, _ = _fake_vendor_module(monkeypatch)
    original = cls.token_dispatch
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "failed", "cases": {}})
    report = qmi.install()
    assert report["installed"] is False
    assert "probe failed" in report["reason"]
    assert cls.token_dispatch is original          # nothing was patched
    assert not hasattr(mod, "_tileinfer_moe_init_routing")
    assert qmi._ORIG is None


def test_install_reports_a_patch_that_cannot_be_found(monkeypatch) -> None:
    _fake_vendor_module(monkeypatch, src=_VENDOR_LIKE.replace(
        "DeviceOperator.npu_moe_init_routing(", "DeviceOperator.something_else("))
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "ok"})
    report = qmi.install()
    assert report["installed"] is False
    assert "exactly 1" in report["reason"]


def test_uninstall_stands_down_and_says_so(monkeypatch) -> None:
    mod, cls, _ = _fake_vendor_module(monkeypatch)
    original = cls.token_dispatch
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_INIT_MODE", "ours")
    monkeypatch.setattr(mi, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mi, "probe", lambda *a, **k: {"verdict": "ok"})
    qmi.install()
    qmi.uninstall()
    m = qmi.metrics()
    assert m["installed"] is False
    assert m["enabled"] is False
    assert m["mode"] == "vendor"
    assert m["install"]["reason"] == "uninstalled"
    assert cls.token_dispatch is original
    assert not hasattr(mod, "_tileinfer_moe_init_routing")


def test_metrics_snapshot_carries_the_init_block() -> None:
    metrics.record_moe_init(mi.metrics)
    snap = metrics.COUNTERS.snapshot()
    assert "moe_init" in snap
    assert set(snap["moe_init"]) >= {
        "ours_calls", "delegated_calls", "fallback_shape", "fallback_band",
        "fallback_static", "fallback_disabled", "fallback_capture", "kernel_errors",
        "probe_calls", "retired", "mode", "enabled", "probed", "capture_safe",
        "retired_reason", "band", "probe"}


def test_bridge_metrics_include_the_install_report(monkeypatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_INIT_MODE", raising=False)
    qmi.install()
    m = qmi.metrics()
    assert "install" in m and "installed" in m["install"]
    assert m["band"]["band_t"] == mi.BAND_T
    assert m["mode"] == "auto"


def test_the_disabled_provider_never_touches_the_vendor_module(monkeypatch) -> None:
    """``TILEINFER_DISABLE_QWEN4_MOE_INIT=1`` must not even import the vllm module."""
    import sys

    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_INIT", "1")
    sys.modules.pop("vllm_ascend.ops.fused_moe.token_dispatcher", None)
    report = qmi.install()
    assert report["installed"] is False
    assert "vllm_ascend.ops.fused_moe.token_dispatcher" not in sys.modules
