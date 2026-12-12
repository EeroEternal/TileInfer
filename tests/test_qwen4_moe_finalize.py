"""P4f CPU tests: the band rule, the one-token substitution, fail-closed install, metrics.

Nothing here needs a card.  The device-side criteria -- bitwise output over T=1 with four index
distributions and T=2/4/8/16, the descending / bf16-accumulator negative controls, the cancellation
case that measures the vendor's addition order, the same-process A/B latency, graph capture/replay
and the four fallback paths -- live in ``.work/qwen4/design/raw/p4f_selftest.py`` and their numbers
in ``p4f_selftest.json``.

What must be provable on CPU is the *shape* of the decisions (same split as P3/P4i): band ->
kernel, one callee renamed with the arguments untouched, default off, every unprovable call
delegated and counted, and the fp32 accumulation kept in ascending ``k`` order.
"""

from __future__ import annotations

import textwrap

import pytest
import torch

from tileinfer.bridge import metrics
from tileinfer.bridge import qwen4_moe_finalize as qmf
from tileinfer.providers.capability import moe_finalize as mf


@pytest.fixture(autouse=True)
def _clean():
    qmf.reset_for_tests()
    yield
    qmf.reset_for_tests()


# --------------------------------------------------------------------------- band rule
def test_band_is_the_measured_decode_band() -> None:
    """P4f measured T=1 at 0.55x and T=8 at 0.53x of the vendor; 16 is the `auto` token limit."""
    assert mf.BAND_T == 16
    assert mf.MAX_T == 64
    assert mf.MAX_T > mf.BAND_T          # `ours` reaches past the measured band on purpose


def test_band_for_is_pure_integer_and_respects_its_own_limits() -> None:
    for t in (1, 2, 4, 8, 16, 32, 64):
        b = mf.band_for(t, mf.H)
        assert b["T"] == t
        assert b["NB"] >= 1 and b["NB"] <= mf.MAX_NB and b["NB"] & (b["NB"] - 1) == 0
        assert b["P"] == t * b["NB"]                       # grid is one program per (token, block)
        assert b["W"] == mf.H // b["NB"] and b["W"] >= mf.MIN_W
        assert b["W"] & (b["W"] - 1) == 0 or b["W"] == mf.H // b["NB"]
    # the measured optimum at T=1: four 512-element blocks (grid=1 was 19% slower)
    assert mf.band_for(1, mf.H) == {"T": 1, "N": mf.H, "NB": 4, "W": mf.H // 4, "P": 4}
    # a wide T needs no split at all: more programs would only add work
    assert mf.band_for(64, mf.H)["NB"] == 1


def test_bands_separate_auto_from_ours() -> None:
    """`auto` is the *measured* token band, `ours` the kernel's own ceiling."""
    mf.configure("auto")
    assert mf.in_band(16) and not mf.in_band(17)
    mf.configure("vendor")
    assert not mf.in_band(8)          # mode vendor never claims a shape
    mf.configure("ours")
    assert mf.in_band(64) and not mf.in_band(65)
    # the prefill chunk (3840) is outside every band: P4 measured this kernel 18% slower there
    assert not mf.in_band(3840)


def test_plan_rejects_everything_it_cannot_prove() -> None:
    mf.configure("ours")
    x = torch.empty(mf.K, mf.H, dtype=torch.bfloat16)
    idx = torch.empty(mf.K, dtype=torch.int32)
    pr = torch.empty(1, mf.K, dtype=torch.bfloat16)
    # a CPU tensor is never in band (the kernel only exists for npu)
    assert mf.plan(x, idx, pr) is None
    # wrong dtypes: the measured ones are bf16 rows / bf16 probs / int32 indices
    assert mf.plan(x.to(torch.float16), idx, pr) is None
    assert mf.plan(x, idx.to(torch.int64), pr) is None
    assert mf.plan(x, idx, pr.to(torch.float32)) is None
    # hidden must be a power of two (one tl.arange tile per program)
    assert mf.plan(torch.empty(mf.K, mf.H + 1, dtype=torch.bfloat16), idx, pr) is None
    # one row per (token, k) slot, and one row of probs per token
    assert mf.plan(x, torch.empty(mf.K + 1, dtype=torch.int32), pr) is None
    assert mf.plan(torch.empty(mf.K + 1, mf.H, dtype=torch.bfloat16), idx, pr) is None
    assert mf.plan(x, idx, torch.empty(2, mf.K, dtype=torch.bfloat16)) is None
    assert mf.plan(x, idx, torch.empty(1, mf.K + 1, dtype=torch.bfloat16)) is None
    # a non-contiguous view is not the tensor the vendor was given
    assert mf.plan(x.view(mf.K, mf.H)[:, ::2], idx, pr) is None


# --------------------------------------------------------------------------- the kernel source
def test_kernel_accumulates_in_ascending_k_in_fp32() -> None:
    """The one bitwise-relevant property of this kernel is spelled in its source: pin it.

    bf16 x bf16 is exact in fp32, so **only the order of the adds** can move the result.  A kernel
    that reversed the loop (or rounded the accumulator to bf16 between adds) would still look
    plausible and would still be "close"; ``p4f_selftest.json`` section 2 has both as live negative
    controls.  This test is the cheap half of the guard.
    """
    if not mf._TRITON_AVAILABLE:  # pragma: no cover - a triton-less box still imports the module
        pytest.skip("triton not importable: no kernel source to inspect")
    import inspect

    src = textwrap.dedent(inspect.getsource(mf._decode_finalize.fn))
    assert "for k in tl.static_range(KK)" in src          # ascending, do not reverse
    assert "for kk in tl.static_range" not in src
    assert "KK - 1 - kk" not in src
    assert "acc = tl.zeros([W], tl.float32)" in src       # fp32 accumulator, not bf16
    assert "acc += v * w" in src
    assert ".to(tl.bfloat16)" in src                      # exactly one narrowing, on the store


def test_probe_covers_the_required_distributions_and_a_wide_shape() -> None:
    names = {name for name, _ in mf._PROBE_CASES}
    assert {"distinct", "alldup", "twocluster", "uniform"} <= names
    ids = dict(mf._PROBE_CASES)
    # every case reads exactly top_k rows of one token, and stays inside that token's K rows
    for _, pattern in mf._PROBE_CASES:
        assert len(pattern) == mf.K
        assert min(pattern) >= 0 and max(pattern) < mf.K
    # "alldup" is the case that would expose a "multiply once then add" shortcut: one row, 8 times
    assert len(set(ids["alldup"])) == 1
    # "uniform" is the only contiguous read pattern; "distinct" the only fully scattered one
    assert ids["uniform"] == list(range(mf.K))
    assert ids["distinct"] != sorted(ids["distinct"])
    # T=1 and a wide shape (the `auto` band's upper half) are both probed
    assert mf._PROBE_SHAPES[0] == 1
    assert max(mf._PROBE_SHAPES) <= mf.BAND_T
    # ... and the case list carries the two cases that random data cannot cover
    keys = [key for key, *_ in mf._probe_plan()]
    assert "T1/order_decisive" in keys
    assert any(key.endswith("/global_permutation") for key in keys)
    assert len(keys) == len(set(keys)) == 4 * len(mf._PROBE_SHAPES) + 2


def test_the_order_decisive_case_really_is_decisive() -> None:
    """``_CANCEL_TERMS`` must separate ascending from descending in **fp32**, not just on paper.

    This is what makes the probe (and the negative control in the device self-test) able to see an
    addition-order change at all: with terms ``[2^30, 1, -2^30, 1, ...]`` the ascending sum is 1.0
    and the descending sum is 0.0, both exactly representable in bf16 after one rounding.
    """
    terms = mf._CANCEL_TERMS
    assert terms[0] == 2.0 ** 30 and terms[2] == -(2.0 ** 30)
    assert terms[1] == 1.0 and terms[3] == 1.0

    def seq(order) -> float:
        acc = torch.zeros((), dtype=torch.float32)
        for value in order:
            acc = acc + torch.tensor(value, dtype=torch.float32)
        return float(acc)

    assert seq(terms) == 1.0
    assert seq(list(reversed(terms))) == 0.0
    # and both readings survive the single bf16 rounding (i.e. they are distinguishable in bf16)
    assert float(torch.tensor([seq(terms)], dtype=torch.float32).to(torch.bfloat16)) == 1.0
    assert float(torch.tensor([seq(list(reversed(terms)))], dtype=torch.float32)
                 .to(torch.bfloat16)) == 0.0


# --------------------------------------------------------------------------- the patch
_VENDOR_LIKE = '''
    def token_combine(self, hidden_states, combine_metadata, bias=None):
        final_hidden_states = DeviceOperator.npu_moe_token_unpermute(
            permuted_tokens=hidden_states,
            sorted_indices=combine_metadata.expanded_row_idx,
            probs=combine_metadata.topk_weights.to(hidden_states.dtype),
        )
        if len(combine_metadata.restore_shape) == 3:
            final_hidden_states = final_hidden_states.view(combine_metadata.restore_shape)
        return final_hidden_states
'''


def test_patched_source_renames_the_callee_and_nothing_else() -> None:
    plan = qmf._patched_source(_VENDOR_LIKE)
    src = plan["source"]
    assert src.count("DeviceOperator.npu_moe_token_unpermute(") == 0
    assert src.count("_tileinfer_moe_token_unpermute(") == 1
    # the *arguments* are byte-identical: a vendor upgrade that adds one still patches correctly
    before = textwrap.dedent(_VENDOR_LIKE)
    strip = lambda t: t.replace("DeviceOperator.npu_moe_token_unpermute(", "") \
        .replace("_tileinfer_moe_token_unpermute(", "")
    assert strip(before) == strip(src)
    # and the other lines are untouched
    rest = [ln for ln in before.splitlines() if "npu_moe_token_unpermute" not in ln]
    assert rest == [ln for ln in src.splitlines() if "_tileinfer_moe_token_unpermute" not in ln]
    assert plan["removed_lines"] == 1


def test_patched_source_fails_closed_on_two_anchors() -> None:
    twice = _VENDOR_LIKE + (
        "\n        out = DeviceOperator.npu_moe_token_unpermute("
        "\n            permuted_tokens=x, sorted_indices=i, probs=p)\n")
    with pytest.raises(RuntimeError, match="exactly 1"):
        qmf._patched_source(twice)


def test_patched_source_fails_closed_when_the_consumer_changes() -> None:
    """The assignment target is the upgrade alarm: a different consumer must not be patched."""
    changed = _VENDOR_LIKE.replace("final_hidden_states = ", "restored = ", 1)
    with pytest.raises(RuntimeError, match="final_hidden_states"):
        qmf._patched_source(changed)


def test_patched_source_refuses_to_patch_twice() -> None:
    once = qmf._patched_source(_VENDOR_LIKE)["source"]
    with pytest.raises(RuntimeError, match="already patched"):
        qmf._patched_source(once)


# --------------------------------------------------------------------------- install gate
def test_install_fails_closed_when_the_provider_is_unavailable(monkeypatch) -> None:
    """Default mode is ``auto``; an unavailable provider must leave the vendor call untouched."""
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_MOE_FINALIZE", raising=False)
    monkeypatch.setattr(mf, "available", lambda: (False, "forced unavailable (test)"))
    report = qmf.install()
    assert report["mode"] == "auto"
    assert report["installed"] is False
    assert "forced unavailable" in report["reason"]
    assert mf.metrics()["ours_calls"] == 0
    assert qmf._ORIG is None


def test_disable_still_reports_vendor(monkeypatch) -> None:
    """``TILEINFER_DISABLE_QWEN4_MOE_FINALIZE=1`` wins over the new default."""
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", raising=False)
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_FINALIZE", "1")
    report = qmf.install()
    assert report["installed"] is False
    assert report["mode"] == "vendor"
    assert qmf._ORIG is None


def test_mode_and_disable_are_read_once(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "auto")
    assert qmf.configure_from_env()["mode"] == "auto"
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    assert qmf.configure_from_env()["mode"] == "ours"
    # an unknown value is the shipped default, never "yes" (the default is "auto" since P4fv)
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "1")
    assert qmf.configure_from_env()["mode"] == "auto"
    # the kill switch wins over any mode
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_FINALIZE", "1")
    env = qmf.configure_from_env()
    assert env["mode"] == "vendor"
    assert env["disabled_by"] == "TILEINFER_DISABLE_QWEN4_MOE_FINALIZE"


# --------------------------------------------------------------------------- the trace face
def _static_args():
    x = torch.empty(mf.K, mf.H, dtype=torch.bfloat16)
    idx = torch.empty(mf.K, dtype=torch.int32)
    pr = torch.empty(1, mf.K, dtype=torch.bfloat16)
    return x, idx, pr


@pytest.mark.parametrize("which", ["rows_fp16", "idx_int64", "probs_fp32"])
def test_trace_face_declines_anything_it_cannot_prove(monkeypatch, which) -> None:
    called: list[str] = []

    class _Op:
        def __call__(self, *a, **k):
            called.append("op")
            raise AssertionError("the custom op must not be reached")

    sentinel = object()
    seen = {}
    monkeypatch.setattr(qmf, "_OP", _Op())
    monkeypatch.setattr(qmf, "_VENDOR", lambda *a, **k: seen.update(k) or sentinel)
    monkeypatch.setattr(qmf, "_on_npu", lambda t: True)
    x, idx, pr = _static_args()
    args = {"rows_fp16": (x.to(torch.float16), idx, pr),
            "idx_int64": (x, idx.to(torch.int64), pr),
            "probs_fp32": (x, idx, pr.to(torch.float32))}[which]
    assert qmf._serve_finalize(*args) is sentinel
    assert called == []
    assert mf.metrics()["fallback_static"] >= 1
    # the vendor got the caller's own tensors, unchanged (kwargs, as the adaptor takes them)
    assert seen == {"permuted_tokens": args[0], "sorted_indices": args[1], "probs": args[2]}


def test_trace_face_declines_a_cpu_tensor_and_accepts_in_band(monkeypatch) -> None:
    sentinel = object()
    monkeypatch.setattr(qmf, "_OP", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setattr(qmf, "_VENDOR", lambda *a, **k: sentinel)
    x, idx, pr = _static_args()
    assert qmf._serve_finalize(x, idx, pr) is sentinel        # real CPU tensors, no seam patched

    got = {}
    monkeypatch.setattr(qmf, "_OP", lambda *a: got.update(n=len(a)) or "ours")
    monkeypatch.setattr(qmf, "_on_npu", lambda t: True)
    assert qmf._serve_finalize(x, idx, pr) == "ours"
    assert got == {"n": 3} and mf.metrics()["fallback_static"] == 1


# --------------------------------------------------------------------------- fallbacks
def test_serve_delegates_and_counts_every_reason(monkeypatch) -> None:
    sentinel = ("v",)
    monkeypatch.setattr(mf, "vendor_finalize", lambda *a, **k: sentinel)
    x, idx, pr = _static_args()
    # disabled first: the mode gate is checked before the shape gate
    assert mf.serve(x, idx, pr) is sentinel
    assert mf.metrics()["fallback_disabled"] == 1
    # enabled but on CPU: the shape gate answers
    mf.configure("ours")
    assert mf.serve(x, idx, pr) is sentinel
    m = mf.metrics()
    assert (m["fallback_shape"], m["fallback_disabled"], m["delegated_calls"]) == (1, 1, 2)
    assert m["ours_calls"] == 0


def test_delegate_uses_the_platform_vendor_when_one_is_captured(monkeypatch) -> None:
    """``set_vendor`` is what keeps the delegate on the adaptor the model would have used."""
    calls = []

    def fake_platform_vendor(*a, **k):
        calls.append(sorted(k))
        return "platform"

    monkeypatch.setattr(mf, "vendor_finalize",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("hard-coded A5")))
    mf.set_vendor(fake_platform_vendor)
    x, idx, pr = _static_args()
    assert mf.serve(x, idx, pr) == "platform"
    assert calls == [["permuted_tokens", "probs", "sorted_indices"]]


def test_band_rejection_is_counted_apart_from_shape(monkeypatch) -> None:
    """``auto`` must decline an unmeasured token count *visibly*."""
    sentinel = ("v",)
    monkeypatch.setattr(mf, "vendor_finalize", lambda *a, **k: sentinel)
    monkeypatch.setattr(mf, "plan", lambda *a: {"T": 32, "K": 8, "N": mf.H, "NB": 1,
                                               "W": mf.H, "P": 32})
    monkeypatch.setattr(mf, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    mf.configure("auto")
    x = torch.empty(32 * mf.K, mf.H, dtype=torch.bfloat16)
    idx = torch.empty(32 * mf.K, dtype=torch.int32)
    pr = torch.empty(32, mf.K, dtype=torch.bfloat16)
    assert mf.serve(x, idx, pr) is sentinel
    assert mf.metrics()["fallback_band"] == 1
    # the same shape under `ours` is taken (its limit is the kernel ceiling, not the measured one)
    mf.configure("ours")
    monkeypatch.setattr(mf, "launch", lambda *a: ("ours",))
    monkeypatch.setattr(mf, "_PROBED", True)
    monkeypatch.setattr(mf, "_CAPTURE_SAFE", True)
    assert mf.serve(x, idx, pr) == ("ours",)


def test_kernel_errors_retire_and_delegate(monkeypatch) -> None:
    sentinel = ("v",)
    monkeypatch.setattr(mf, "vendor_finalize", lambda *a, **k: sentinel)
    monkeypatch.setattr(mf, "plan", lambda *a: {"T": 1, "K": 8, "N": mf.H, "NB": 4,
                                               "W": mf.H // 4, "P": 4})
    monkeypatch.setattr(mf, "launch", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    monkeypatch.setattr(mf, "_PROBED", True)
    monkeypatch.setattr(mf, "_CAPTURE_SAFE", True)
    mf.configure("ours")
    x, idx, pr = _static_args()
    assert mf.serve(x, idx, pr) is sentinel
    m = mf.metrics()
    assert (m["kernel_errors"], m["delegated_calls"], m["retired"]) == (1, 1, 1)
    assert "boom" in m["retired_reason"]
    # ``ours_calls`` counts *launches attempted* (same accounting as moe_down/moe_init)
    assert m["ours_calls"] == 1
    # retired is sticky: the next call delegates without touching the kernel
    assert mf.serve(x, idx, pr) is sentinel
    m = mf.metrics()
    assert (m["ours_calls"], m["delegated_calls"], m["fallback_probe"]) == (1, 2, 1)


def test_capture_before_the_probe_records_the_vendor(monkeypatch) -> None:
    """A capture that starts before the first real execution must not freeze an unproven op."""
    sentinel = ("v",)
    monkeypatch.setattr(mf, "vendor_finalize", lambda *a, **k: sentinel)
    monkeypatch.setattr(mf, "plan", lambda *a: {"T": 1, "K": 8, "N": mf.H, "NB": 4,
                                               "W": mf.H // 4, "P": 4})
    monkeypatch.setattr(mf, "launch", lambda *a: (_ for _ in ()).throw(AssertionError("no")))
    monkeypatch.setattr(mf, "_is_capturing", lambda: True)
    monkeypatch.setattr(mf, "_PROBED", False)
    mf.configure("ours")
    x, idx, pr = _static_args()
    assert mf.serve(x, idx, pr) is sentinel
    m = mf.metrics()
    assert (m["fallback_capture"], m["retired"]) == (1, 0)   # delegated, not retired


def test_retire_is_sticky_and_loud() -> None:
    mf.retire("unit test")
    mf.retire("second reason must not overwrite")
    m = mf.metrics()
    assert m["retired_reason"] == "unit test"
    assert m["retired"] == 1
    assert not m["enabled"]


# --------------------------------------------------------------------------- install wiring
class _FakeDeviceOperator:
    def __init__(self):
        self.calls = []

    def npu_moe_token_unpermute(self, *a, **k):
        self.calls.append((a, k))
        return ("v",)


def _fake_vendor_module(monkeypatch, src: str = _VENDOR_LIKE):
    """A stand-in ``vllm_ascend.ops.fused_moe.token_dispatcher`` with the vendor body."""
    import sys
    import types

    for name in ("vllm_ascend", "vllm_ascend.ops", "vllm_ascend.ops.fused_moe"):
        sys.modules.setdefault(name, types.ModuleType(name))
    mod = types.ModuleType("vllm_ascend.ops.fused_moe.token_dispatcher")
    ns = {"DeviceOperator": _FakeDeviceOperator(), "torch": torch}
    exec(compile(textwrap.dedent(src), "<fake>", "exec"), ns)  # noqa: S102

    class _Cls:
        def token_combine(self, *a, **k):  # pragma: no cover - replaced by exec below
            return None

    _Cls.token_combine = ns["token_combine"]
    mod.TokenDispatcherWithAllGather = _Cls
    mod.DeviceOperator = ns["DeviceOperator"]
    monkeypatch.setitem(sys.modules, "vllm_ascend.ops.fused_moe.token_dispatcher", mod)
    monkeypatch.setattr(qmf, "_inspect_source", lambda fn: textwrap.dedent(src))
    return mod, _Cls, ns


def test_install_patches_one_callee_and_publishes_the_shim(monkeypatch) -> None:
    mod, cls, ns = _fake_vendor_module(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    monkeypatch.setattr(mf, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mf, "probe", lambda *a, **k: {"verdict": "ok"})
    report = qmf.install()
    assert report["installed"] is True, report
    assert report["removed_lines"] == 1
    assert "DeviceOperator.npu_moe_token_unpermute(" in report["removed"]
    assert "_tileinfer_moe_token_unpermute(" in report["inserted"]
    # dynamo resolves globals through the vendor *module* namespace, so it must be there too
    assert mod._tileinfer_moe_token_unpermute is qmf._serve_finalize
    assert getattr(cls.token_combine, "__tileinfer_moe_finalize__", False)
    # the vendor entry point was captured from the platform adaptor and handed to the provider
    assert qmf._VENDOR == ns["DeviceOperator"].npu_moe_token_unpermute
    assert mf._VENDOR_FN is qmf._VENDOR
    # idempotent
    assert qmf.install()["reason"] == "already installed"


def test_install_refuses_when_the_probe_fails(monkeypatch) -> None:
    """A non-bitwise probe must leave the vendor path **completely** unwired."""
    mod, cls, _ = _fake_vendor_module(monkeypatch)
    original = cls.token_combine
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    monkeypatch.setattr(mf, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mf, "probe", lambda *a, **k: {"verdict": "failed", "cases": {}})
    report = qmf.install()
    assert report["installed"] is False
    assert "probe failed" in report["reason"]
    assert cls.token_combine is original           # nothing was patched
    assert not hasattr(mod, "_tileinfer_moe_token_unpermute")
    assert qmf._ORIG is None


def test_install_reports_a_patch_that_cannot_be_found(monkeypatch) -> None:
    _fake_vendor_module(monkeypatch, src=_VENDOR_LIKE.replace(
        "DeviceOperator.npu_moe_token_unpermute(", "DeviceOperator.something_else("))
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    monkeypatch.setattr(mf, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mf, "probe", lambda *a, **k: {"verdict": "ok"})
    report = qmf.install()
    assert report["installed"] is False
    assert "exactly 1" in report["reason"]


def test_uninstall_stands_down_and_says_so(monkeypatch) -> None:
    mod, cls, _ = _fake_vendor_module(monkeypatch)
    original = cls.token_combine
    monkeypatch.setenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", "ours")
    monkeypatch.setattr(mf, "available", lambda: (True, "ok"))
    monkeypatch.setattr(mf, "probe", lambda *a, **k: {"verdict": "ok"})
    qmf.install()
    qmf.uninstall()
    m = qmf.metrics()
    assert m["installed"] is False
    assert m["enabled"] is False
    assert m["mode"] == "vendor"
    assert m["install"]["reason"] == "uninstalled"
    assert cls.token_combine is original
    assert not hasattr(mod, "_tileinfer_moe_token_unpermute")
    assert mf._VENDOR_FN is None


def test_metrics_snapshot_carries_the_finalize_block() -> None:
    metrics.record_moe_finalize(mf.metrics)
    snap = metrics.COUNTERS.snapshot()
    assert "moe_finalize" in snap
    assert set(snap["moe_finalize"]) >= {
        "ours_calls", "delegated_calls", "fallback_shape", "fallback_band",
        "fallback_static", "fallback_disabled", "fallback_capture", "kernel_errors",
        "probe_calls", "retired", "mode", "enabled", "probed", "capture_safe",
        "retired_reason", "band", "probe", "tl_calls", "tl_fired"}
    assert snap["moe_finalize"]["tl"]["tl_calls"] == 0
    assert snap["moe_finalize"]["tl"]["tl_fired"] == 0


def test_bridge_metrics_include_the_install_report(monkeypatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_MOE_FINALIZE_MODE", raising=False)
    qmf.install()
    m = qmf.metrics()
    assert "install" in m and "installed" in m["install"]
    assert m["band"]["band_t"] == mf.BAND_T
    assert m["mode"] == "auto"


def test_the_disabled_provider_never_touches_the_vendor_module(monkeypatch) -> None:
    """``TILEINFER_DISABLE_QWEN4_MOE_FINALIZE=1`` must not even import the vllm module."""
    import sys

    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_MOE_FINALIZE", "1")
    sys.modules.pop("vllm_ascend.ops.fused_moe.token_dispatcher", None)
    report = qmf.install()
    assert report["installed"] is False
    assert "vllm_ascend.ops.fused_moe.token_dispatcher" not in sys.modules
