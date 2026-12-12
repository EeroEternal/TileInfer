"""CPU-only contract tests for the Qwen4 ``HC.mix`` replacement bridge.

No device, no vLLM: these pin the *dispatch* contract (design §7.2 D-a), not the numerics.
The point of each fail-closed case is that the saved original method object is called exactly
once and its return value is handed back unchanged - which is what makes "the switch returns
the vendor path bit for bit" constructive.
"""

from __future__ import annotations

import inspect

import types

import pytest

from tileinfer.bridge import qwen4_hc
from tileinfer.contracts.capabilities import Capability
from tileinfer.providers.candidates import CANDIDATES, QWEN4_HC_MIX
from tileinfer.providers.vendor import VENDOR_PROVIDERS


class _FakeResidual:
    """The subset of ``AscendTextGatedResidual`` ``mix`` touches."""

    def __init__(self, use_combine: bool = True, gamma: bool = True, width: int = 8192):
        import torch

        self.use_combine = use_combine
        self.config = types.SimpleNamespace(rms_norm_eps=1e-6)
        self._textgr_down = torch.zeros((256, width), dtype=torch.bfloat16)
        self._textgr_up = torch.zeros((width, 256), dtype=torch.bfloat16)
        self._textgr_gamma = (
            torch.zeros((width,), dtype=torch.float32) if gamma else None
        )
        self._textgr_gate = (
            torch.zeros((4, width), dtype=torch.bfloat16) if use_combine else None
        )


class _SpyOriginal:
    """Stand-in for the saved vendor method: counts calls, returns a unique object."""

    def __init__(self):
        self.calls = 0
        self.sentinel = object()

    def __call__(self, module, hidden_states):
        self.calls += 1
        return self.sentinel


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in (
        "TILEINFER_DISABLE_QWEN4_HC_MIX",
        "TILEINFER_QWEN4_HC_MIX_MODE",
        "TILEINFER_QWEN4_HC_MIX_T_MAX",
        "TILEINFER_QWEN4_HC_MIX_T_MIN",
    ):
        monkeypatch.delenv(name, raising=False)
    qwen4_hc.reset_for_tests()
    yield
    qwen4_hc.reset_for_tests()


@pytest.fixture(autouse=True)
def _ops_registered():
    """The trace surface calls ``torch.ops.tileinfer.*``; register them once per process."""
    qwen4_hc._register_ops()
    yield


@pytest.fixture(autouse=True)
def _vendor_spy(monkeypatch):
    """The vendor arm now lives in the op body; count it there instead of the saved method.

    The sentinels are tensors because a custom op validates its declared return types - an
    ``object()`` would be rejected before the test could assert on it.
    """
    import torch

    calls = {"n": 0}
    mixed_sentinel = torch.full((1, 2048), 7.0, dtype=torch.bfloat16)
    inj_sentinel = torch.full((1, 4), 9.0, dtype=torch.bfloat16)

    def fake_vendor(x, down, up, gamma, gate, eps):
        calls["n"] += 1
        return mixed_sentinel, inj_sentinel

    monkeypatch.setattr(qwen4_hc, "_vendor_mix_op", fake_vendor)
    yield types.SimpleNamespace(calls=calls, mixed=mixed_sentinel, inj=inj_sentinel)


def _call(module, x, original):
    return qwen4_hc._mix_impl(module, x, original)


def _tokens(t):
    import torch

    return torch.zeros((t, 8192), dtype=torch.bfloat16)


# --------------------------------------------------------------------------- #
# dispatch truth table
# --------------------------------------------------------------------------- #
def test_shipped_default_is_decode(monkeypatch) -> None:
    # 2026-12-11: the operator meets the industry precision bar (teacher-forced PPL +0.086 %
    # against a 1 % gate; task accuracy +1.00 pp at p=0.87) and the end-to-end gain is measured
    # at c=1/c=8/c=16, so the seam ships ON for the decode band only.  Prefill (t > 16) stays
    # on the vendor operator, which is what keeps the Triton compile set finite.
    assert qwen4_hc.dispatch_decision(1) == "ours"
    assert qwen4_hc.dispatch_decision(8) == "ours"
    assert qwen4_hc.dispatch_decision(16) == "ours"
    assert qwen4_hc.dispatch_decision(17) == "vendor"
    assert qwen4_hc.dispatch_decision(3840) == "vendor"
    assert qwen4_hc.state()["configured_mode"] == "decode"
    # ... and `vendor` still works as an escape hatch, which is what the A/B arms rely on.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "vendor")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"
    assert qwen4_hc.dispatch_decision(8) == "vendor"
    monkeypatch.delenv("TILEINFER_QWEN4_HC_MIX_MODE")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"


def test_band_is_the_measured_one_under_the_opt_in(monkeypatch) -> None:
    # Derived from raw/P1_sweep_T.json, not chosen: T<=8 and T>=3840 are the measured wins.
    # The band only decides anything when someone opts in with MODE=auto.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.DEFAULT_T_MAX == 16
    assert qwen4_hc.DEFAULT_T_MIN == 1024
    assert qwen4_hc.dispatch_decision(1) == "ours"
    assert qwen4_hc.dispatch_decision(8) == "ours"
    assert qwen4_hc.dispatch_decision(16) == "ours"
    assert qwen4_hc.dispatch_decision(17) == "vendor"      # below the 1.15 floor
    assert qwen4_hc.dispatch_decision(128) == "vendor"     # measured loss (0.64x)
    assert qwen4_hc.dispatch_decision(1023) == "vendor"
    assert qwen4_hc.dispatch_decision(1024) == "ours"
    assert qwen4_hc.dispatch_decision(8192) == "ours"


def test_mode_vendor_and_hard_disable_both_win(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "vendor")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_HC_MIX", "1")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"
    assert qwen4_hc.enabled() is False


def test_mode_ours_ignores_the_band(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "ours")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(128) == "ours"


def test_band_edges_are_read_from_env(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_T_MAX", "0")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_T_MIN", "3840")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"   # prefill-only plan (§9.5)
    assert qwen4_hc.dispatch_decision(3840) == "ours"


def test_capture_without_a_passing_probe_falls_back(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.state()["capture_safe"] is False
    assert qwen4_hc.dispatch_decision(1, capturing=True) == "vendor"
    assert qwen4_hc.dispatch_decision(1, capturing=False) == "ours"
    qwen4_hc._CAPTURE_SAFE = True
    try:
        assert qwen4_hc.dispatch_decision(1, capturing=True) == "ours"
    finally:
        qwen4_hc._CAPTURE_SAFE = False


# --------------------------------------------------------------------------- #
# D-a: every fail-closed path calls the saved original exactly once, identically
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "env,use_combine,gamma,t",
    [
        ({"TILEINFER_DISABLE_QWEN4_HC_MIX": "1"}, True, True, 1),   # hard off
        ({"TILEINFER_QWEN4_HC_MIX_MODE": "vendor"}, True, True, 1),  # A/B arm
        ({}, True, True, 128),                                       # out of band
        ({}, True, False, 1),                                        # weights not prepared
    ],
)
def test_fail_closed_paths_call_the_vendor_once(monkeypatch, _vendor_spy, env, use_combine,
                                                gamma, t) -> None:
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    qwen4_hc.configure_from_env()
    module = _FakeResidual(use_combine=use_combine, gamma=gamma)
    original = _SpyOriginal()
    out = _call(module, _tokens(t), original)
    import torch

    if not gamma:
        # The custom op cannot run without prepared weights: the saved vendor method is called
        # instead, exactly like today (this is the only "original object" path left).
        assert original.calls == 1 and out is original.sentinel
        assert _vendor_spy.calls["n"] == 0
        return
    # One vendor call is the answer itself.  Under the shipped `decode` default a *second*
    # one can precede it: the capture probe runs once per process before the band is
    # consulted (it is what proves graph safety), and its own call is the vendor's.  Tying the
    # expectation to the counter keeps the property ("the value handed back is the vendor's")
    # true under both defaults instead of freezing today's arithmetic.
    assert _vendor_spy.calls["n"] == 1 + qwen4_hc.counters()["probe_calls"]
    assert torch.equal(out[1], _vendor_spy.mixed)
    if use_combine and gamma:
        assert torch.equal(out[2], _vendor_spy.inj)


def test_shape_mismatch_falls_back_instead_of_raising(_vendor_spy) -> None:
    module = _FakeResidual()
    import torch

    bad = torch.zeros((2, 4096), dtype=torch.bfloat16)
    out = _call(module, bad, _SpyOriginal())
    import torch

    assert _vendor_spy.calls["n"] == 1
    assert torch.equal(out[1], _vendor_spy.mixed)
    assert qwen4_hc.counters()["fallback_shape"] == 1


def test_probe_is_skipped_on_the_fail_closed_paths(_vendor_spy) -> None:
    # The self check must not run when we already decided to use the vendor: one extra
    # vendor call at capture time would be a behaviour change on the fallback arm.
    # "Out of band" is *not* such a path under the shipped default -- the band is consulted
    # after the probe, because the probe is about the graph, not about the shape -- so this
    # uses a shape mismatch, which is a genuine fail-closed reason.
    module = _FakeResidual()
    import torch

    _call(module, torch.zeros((2, 4096), dtype=torch.bfloat16), _SpyOriginal())
    assert qwen4_hc.counters()["probe_calls"] == 0
    assert qwen4_hc.state()["probed"] is False


# --------------------------------------------------------------------------- #
# declaration wiring (acceptance §5: no capability with a single provider)
# --------------------------------------------------------------------------- #
def test_hc_mix_has_both_a_vendor_baseline_and_our_candidate() -> None:
    assert Capability.HC_MIX.value == "mix.hc"
    assert Capability.HC_MIX.value in [c.value for c in Capability]
    vendor = VENDOR_PROVIDERS[Capability.HC_MIX]
    assert vendor.source == "vendor"
    assert vendor.graphable and vendor.graph_safe
    assert vendor.impl == "torch.ops.cann_ops_transformer.text_gated_residual"
    assert QWEN4_HC_MIX in CANDIDATES
    assert QWEN4_HC_MIX.source == "tileinfer"
    assert QWEN4_HC_MIX.status == "candidate"
    assert QWEN4_HC_MIX.parallel == ("single", "tp")
    assert QWEN4_HC_MIX.install_actions[0].kind == "vendor_patch"
    assert QWEN4_HC_MIX.install_actions[0].hook == "qwen4_hc_mix"


def test_covers_matches_qwen4_only() -> None:
    from tileinfer.manifests.qwen4 import QWEN4

    assert QWEN4_HC_MIX.covers == {"model_type": "qwen4_moe"}
    assert QWEN4.model_type == "qwen4_moe"


def test_hook_is_declared_with_a_delete_condition_and_switch() -> None:
    from tileinfer.bridge.compat_hooks import HOOKS

    hook = HOOKS["qwen4_hc_mix"]
    assert hook.kind == "monkeypatch"
    assert hook.target.endswith("AscendTextGatedResidual.mix")
    assert hook.installer == "tileinfer.bridge.qwen4_hc:install"
    assert hook.disable_env == "TILEINFER_DISABLE_QWEN4_HC_MIX"
    assert hook.delete_when


def test_install_is_fail_closed_without_the_engine(monkeypatch) -> None:
    # A failed install must be reported as failed: compat_hooks reads ``False`` as "failed" and
    # anything else as success, so returning {"installed": False} used to print a green line.
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_HC_MIX", "1")
    assert qwen4_hc.install() is False

    from tileinfer.bridge.compat_hooks import install_compat_hook, reset_compat_hooks

    reset_compat_hooks()
    result = install_compat_hook("qwen4_hc_mix")  # the hook itself honours its disable_env
    assert result.ok is True and result.extra.get("disabled") is True


def test_a_failed_install_is_reported_as_failed(monkeypatch) -> None:
    # compat_hooks used to read any non-False return as success, so {"installed": False} printed
    # a green line item.  The installer must return bare False and the hook must propagate it.
    import tileinfer.bridge.qwen4_hc as mod
    from tileinfer.bridge.compat_hooks import install_compat_hook, reset_compat_hooks

    reset_compat_hooks()
    monkeypatch.setattr(mod, "install", lambda: False)
    result = install_compat_hook("qwen4_hc_mix")
    assert result.ok is False
    assert "returned False" in (result.detail or "")


def test_invalid_mode_is_vendor_not_auto(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "venodr")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "vendor"
    assert qwen4_hc.counters()["bad_mode"] == 1
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "OURS")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.dispatch_decision(1) == "ours"  # case-insensitive, not strict-case


def test_candidate_override_follows_vendor_coverage_not_the_policy_name() -> None:
    # ``vendor_first`` means "the vendor path" only where the vendor really implements the
    # capability.  HC.mix: covered -> vendor.  Nemotron's non-gated MoE: not covered (declared
    # on the vendor spec) -> the candidate may still take over under the same policy.
    from tileinfer.manifests.nemotron_3_5 import NEMOTRON_3_5_DRAFT
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.resolve.decide import decide, vendor_covers
    from tileinfer.resolve.probe import probe
    from tileinfer.contracts.capabilities import Capability

    env = probe()
    assert vendor_covers(Capability.HC_MIX, QWEN4) is True
    assert vendor_covers(Capability.MOE_ROUTED, NEMOTRON_3_5_DRAFT) is False
    plan, _ = decide(NEMOTRON_3_5_DRAFT, env, policy="vendor_first", allow_candidates=True)
    moe = plan.selection(Capability.MOE_ROUTED.value)
    assert moe is not None and moe.provider == "tileinfer.nemotron_moe"


def test_narrow_is_true_for_every_t() -> None:
    # The口径 is a correctness property, not a band: the vendor's five bf16 narrowing points for
    # every token count.  ``t < 128`` used to be the fp32 arm, and that is precisely the
    # configuration that failed the 2026-12-10 end-to-end campaign (3/4 prompts changed their
    # greedy tokens).  See docs/notes/hc_mix_bitwise_fix_20261210.md.
    for t in (1, 2, 8, 16, 127, 128, 1024, 3840):
        assert qwen4_hc.narrow_for(t) is True


def test_narrow_off_is_only_reachable_through_the_frozen_env(monkeypatch) -> None:
    # The escape exists only to re-run the old arm as a *performance control*; it is read once,
    # in configure_from_env, so a captured graph can never see two different paths.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_NARROW", "0")
    try:
        assert qwen4_hc.configure_from_env()["narrow"] is False
        assert qwen4_hc.narrow_for(1) is False
    finally:
        monkeypatch.delenv("TILEINFER_QWEN4_HC_MIX_NARROW", raising=False)
        qwen4_hc.reset_for_tests()
        qwen4_hc.configure_from_env()
    assert qwen4_hc.narrow_for(1) is True

    # Fail-closed: an unrecognised spelling must never mean "drop the narrowing points".
    for typo in ("nope", "", "2"):
        monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_NARROW", typo)
        assert qwen4_hc.configure_from_env()["narrow"] is True
        assert qwen4_hc.narrow_for(8) is True
    monkeypatch.delenv("TILEINFER_QWEN4_HC_MIX_NARROW", raising=False)
    qwen4_hc.configure_from_env()


def test_runtime_gate_is_constructively_loose() -> None:
    import torch

    torch.manual_seed(0)
    ref = (torch.rand(4, 8, dtype=torch.float32) + 1.0).to(torch.bfloat16)
    scale = torch.full((4, 8), 2.0)          # ulp_S = 2^(1-7) = 0.015625
    ok, info = qwen4_hc.runtime_gate(ref, ref, scale)
    assert ok and info["max_ulp_S"] == 0.0 and info["cosine"] > 0.9999

    # 3 ulp_S of noise is inside the runtime gate (it is not the L1 gate) ...
    got = (ref.float() + 3 * 0.015625).to(torch.bfloat16)
    ok, info = qwen4_hc.runtime_gate(ref, got, scale)
    assert ok, info

    # ... but a dropped/negated stream is not: it lands orders of magnitude outside.
    bad = ref.clone()
    bad[:, :4] = -bad[:, :4]
    ok, info = qwen4_hc.runtime_gate(ref, bad, scale)
    assert not ok and info["max_ulp_S"] > 8.0

    ok, info = qwen4_hc.runtime_gate(ref, torch.zeros_like(ref), scale)
    assert not ok


def test_runtime_gate_takes_a_per_row_scale_for_every_t() -> None:
    # Regression: the production self check hands ``term_row_scale`` output ([T]) to the gate
    # while the error is [T, H].  Dividing [T, H] by [T] raises for every T > 1, so the gate
    # used to pass only for T=1 and retired the replacement on the first prefill of a service.
    import torch

    torch.manual_seed(1)
    for t in (1, 2, 8, 33):
        ref = (torch.rand(t, 64, dtype=torch.float32) + 1.0).to(torch.bfloat16)
        scale = torch.full((t,), 2.0)
        ok, info = qwen4_hc.runtime_gate(ref, ref, scale)          # [T] must broadcast
        assert ok, (t, info)
        assert info["max_ulp_S"] == 0.0
        ok, info = qwen4_hc.runtime_gate(ref, ref, scale.view(t, 1))  # [T,1] stays valid
        assert ok, (t, info)
        bad = ref.clone()
        bad[:, :8] = -bad[:, :8]
        ok, info = qwen4_hc.runtime_gate(ref, bad, scale)
        assert not ok and info["max_ulp_S"] > 8.0

    # A genuinely wrong scale shape is a failure, not an exception.
    ok, info = qwen4_hc.runtime_gate(torch.zeros(2, 8), torch.zeros(2, 8), torch.ones(3))
    assert not ok and "shape" in info["reason"]


def test_capture_probe_requires_both_outputs_to_replay() -> None:
    src = inspect.getsource(qwen4_hc._probe_capture)
    assert 'torch.equal(holder["inj"], eager_inj)' in src
    assert "equal = mixed_equal and" in src
    assert "_CAPTURE_SAFE = bool(equal)" in src


def test_vendor_op_probe_is_not_negatively_cached() -> None:
    src = inspect.getsource(qwen4_hc.vendor_op_available)
    assert "_VENDOR_OP_READY = False" not in src


def test_kernel_exception_falls_back_to_the_vendor_op(monkeypatch, _vendor_spy) -> None:
    import torch

    from tileinfer.providers.capability import hc_mix as kernel

    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")  # the probe only runs on the opt-in path
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()
    qwen4_hc._JUDGED = True  # skip the probe: this test is about the kernel failing

    def boom(*args, **kwargs):
        raise RuntimeError("simulated device OOM")

    monkeypatch.setattr(kernel, "hc_mix", boom)
    module = _FakeResidual(use_combine=False)  # no gate -> the single-output op
    module._textgr_down = torch.zeros((256, 8192), dtype=torch.bfloat16)
    module._textgr_up = torch.zeros((8192, 256), dtype=torch.bfloat16)
    original = _SpyOriginal()
    out = _call(module, _tokens(1), original)
    import torch

    # The kernel raised, so the *vendor operator* serves this call (the op body falls back;
    # graph replay runs no Python, so this is eager/capture-only protection - see the docs).
    assert original.calls == 0
    assert torch.equal(out[1], _vendor_spy.mixed)
    assert qwen4_hc.counters()["fallback_exception"] == 1
    assert qwen4_hc.state()["mode"] == "vendor"          # sticky
    assert qwen4_hc.dispatch_decision(1) == "vendor"     # and it really stops trying
    assert qwen4_hc.metrics()["probe_status"] == "no_capture_evidence"


def _probe_inputs(t=2, scale=1.0, seed=0):
    import torch

    torch.manual_seed(seed)
    return (
        (torch.randn(t, 8192) * scale).to(torch.bfloat16),
        torch.randn(256, 8192).to(torch.bfloat16),
        torch.randn(8192, 256).to(torch.bfloat16),
        torch.zeros(8192),
        torch.randn(4, 8192).to(torch.bfloat16),
    )


def _arm_probe(monkeypatch, *, identical=True):
    """Vendor reference + a kernel that either matches it (pass) or is a dropped stream (fail)."""
    import torch

    ref = {"mixed": None, "inj": None}

    def _ref(t):
        # shaped by the call, like the real operators: a fixed (2, N) reference made the
        # T=16 shape unmixable with the T=1 one and turned a pass into "inconclusive"
        t = t or 2   # the empty-batch case still asks the vendor, which shapes (2, N)
        if ref["mixed"] is None or ref["mixed"].shape[0] != t:
            ref["mixed"] = torch.full((t, 2048), 0.5, dtype=torch.bfloat16)
            ref["inj"] = torch.full((t, 4), 0.25, dtype=torch.bfloat16)
        return ref["mixed"], ref["inj"]

    seen = {"capture": 0}

    def vendor(x, down, up, gamma, gate, eps):
        return _ref(int(x.shape[0]))

    # ``fold`` (epilogue fold, "L1", default off) is always passed by ``_serve`` since the fold
    # landed; a stub without it turns every call into a TypeError and retires the seam, which
    # would make this test pass for the wrong reason.
    def kernel(x, down, up, gamma, eps, gate, narrow=False, fold=None):
        mixed, inj = _ref(int(x.shape[0]))
        if identical:
            return mixed.clone(), inj.clone()
        return mixed * 0.0, inj.clone()

    monkeypatch.setattr(qwen4_hc, "_vendor_mix_op", vendor)
    monkeypatch.setattr(qwen4_hc._kernel, "hc_mix", kernel)
    def fake_capture(x, *a, **k):
        # the real one returns a dict; a stub returning None would only prove the stub is wrong
        seen["capture"] += 1
        seen.setdefault("shapes", []).append(int(x.shape[0]))
        return {"capture_ok": True, "replay_equals_eager": True}

    monkeypatch.setattr(qwen4_hc, "_probe_capture", fake_capture)
    return seen


def test_all_zero_warmup_input_is_inconclusive_not_fatal(monkeypatch) -> None:
    # vLLM's "Initial profiling/warmup run" executes the model on all-zero dummy data before any
    # request.  There S == 0, ulp == 0 and cosine is undefined; judging that "failed" retired the
    # replacement in every process that started a server, so the feature could never install.
    import torch

    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")  # the probe only runs on the opt-in path
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()
    seen = _arm_probe(monkeypatch)
    x, down, up, gamma, gate = _probe_inputs()
    x = torch.zeros_like(x)
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert qwen4_hc.state()["mode"] != "vendor"        # NOT retired
    assert qwen4_hc._JUDGED is False                   # NOT decided: retry later
    assert qwen4_hc.counters()["probe_inconclusive"] == 1
    assert qwen4_hc.counters()["probe_failed"] == 0
    assert seen["capture"] == 0                        # no capture probe on garbage data
    info = qwen4_hc.state()["capture_probe"]["self_check_inconclusive"]
    assert "all-zero" in info["reason"] and info["streak"] == 1
    assert qwen4_hc.metrics()["probe_status"] == "inconclusive"


def test_denormal_scale_input_is_inconclusive(monkeypatch) -> None:
    # Not exactly zero, but S <= 1e-30: ulp is 0 or denormal, so the ratio is still undefined.
    qwen4_hc.reset_for_tests()
    qwen4_hc._register_ops()
    _arm_probe(monkeypatch)
    x, down, up, gamma, gate = _probe_inputs(scale=1e-35)
    assert float(x.abs().max()) > 0.0                  # really not the all-zero branch
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert qwen4_hc._JUDGED is False
    assert qwen4_hc.counters()["probe_inconclusive"] == 1
    reason = qwen4_hc.state()["capture_probe"]["self_check_inconclusive"]["reason"]
    assert "S_max" in reason or "non-finite" in reason


def test_a_real_input_still_decides_after_inconclusive_ones(monkeypatch) -> None:
    import torch

    qwen4_hc.reset_for_tests()
    qwen4_hc._register_ops()
    seen = _arm_probe(monkeypatch)
    x, down, up, gamma, gate = _probe_inputs()
    qwen4_hc._self_check(torch.zeros_like(x), down, up, gamma, gate, 1e-6)
    assert qwen4_hc._JUDGED is False
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)      # the first real input
    assert qwen4_hc._JUDGED is True
    assert qwen4_hc.state()["capture_probe"]["self_check"]["ok"] is True
    assert seen["capture"] == 1
    assert qwen4_hc._INCONCLUSIVE_STREAK == 0


def test_self_check_runs_when_the_band_excludes_every_eager_call(monkeypatch) -> None:
    """The decode-only band (T_MIN above every prefill) must still prove the kernel.

    Measured failure this pins: with the band narrowed to T <= 16, a served process made 10 692
    eager HC.mix calls and none had t <= 16 (decode shapes only occur inside the graph), so a
    band-gated probe ran zero times (probe_calls=0, probe_status=capture_early) and the seam
    silently became the vendor.
    """
    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_T_MIN", "2048")
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()
    seen = _arm_probe(monkeypatch)
    module = _FakeResidual()
    # 1040 is the real measured prefill length and is *out of band* here.  The input is non-zero
    # on purpose: an all-zero warmup input is legitimately inconclusive (see the dedicated test),
    # and this test is about *reachability*, not about degenerate data.
    assert qwen4_hc.dispatch_decision(1040, capturing=False) == "vendor"
    import torch

    _call(module, torch.full((1040, 8192), 0.5, dtype=torch.bfloat16), _SpyOriginal())
    assert qwen4_hc.counters()["probe_calls"] >= 1
    assert qwen4_hc._JUDGED is True
    assert seen["capture"] >= 1
    assert qwen4_hc.metrics()["probe_status"] == "ok"


def test_self_check_proves_both_decode_endpoints(monkeypatch) -> None:
    """T=1 is the vector kernel, T=16 the dot kernel: one shape is not a proof of the other."""
    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()
    seen = _arm_probe(monkeypatch)
    x, down, up, gamma, gate = _probe_inputs(t=32)   # a real prefill is longer than both shapes
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert sorted(set(seen["shapes"])) == [1, 16]


def test_a_replay_that_differs_from_eager_fails_closed(monkeypatch) -> None:
    """The negative case: if graph replay is not the eager result, the arm must not be trusted.

    Without this test the probe is a function that always returns True and the change is worse
    than no change.
    """
    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()
    _arm_probe(monkeypatch)
    monkeypatch.setattr(
        qwen4_hc, "_probe_capture",
        lambda x, *a, **k: {"capture_ok": True, "replay_equals_eager": False,
                            "replay_max_abs": 0.0078125, "t": int(x.shape[0])})
    x, down, up, gamma, gate = _probe_inputs()
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert qwen4_hc._CAPTURE_SAFE is False          # never armed by a mismatching replay
    assert qwen4_hc.state()["mode"] == "vendor"      # retired for this process
    assert qwen4_hc.counters()["probe_failed"] == 1
    assert qwen4_hc.dispatch_decision(1, capturing=True) == "vendor"


def test_a_bad_result_on_a_real_input_still_retires(monkeypatch) -> None:
    # The whole point of not retiring on degenerate data is that the gate keeps its teeth on
    # data that can actually decide.
    qwen4_hc.reset_for_tests()
    qwen4_hc._register_ops()
    _arm_probe(monkeypatch, identical=False)   # "one stream dropped": mixed comes back zero
    x, down, up, gamma, gate = _probe_inputs()
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert qwen4_hc.state()["mode"] == "vendor"
    assert qwen4_hc.counters()["probe_failed"] == 1


def test_consecutive_inconclusive_attempts_hit_the_cap_and_retire(monkeypatch) -> None:
    import torch

    qwen4_hc.reset_for_tests()
    qwen4_hc._register_ops()
    _arm_probe(monkeypatch)
    x, down, up, gamma, gate = _probe_inputs()
    for _ in range(qwen4_hc.PROBE_MAX_INCONCLUSIVE):
        qwen4_hc._self_check(torch.zeros_like(x), down, up, gamma, gate, 1e-6)
    assert qwen4_hc.counters()["probe_inconclusive"] == qwen4_hc.PROBE_MAX_INCONCLUSIVE
    assert qwen4_hc.state()["mode"] == "vendor"     # never deciding is itself a failure
    assert qwen4_hc.counters()["probe_failed"] == 1


def test_empty_batch_never_reaches_the_kernel(monkeypatch) -> None:
    import torch

    qwen4_hc.reset_for_tests()
    qwen4_hc._register_ops()
    _arm_probe(monkeypatch)
    _, down, up, gamma, gate = _probe_inputs()
    out = qwen4_hc._serve(torch.zeros((0, 8192), dtype=torch.bfloat16), down, up, gamma, gate, 1e-6)
    assert out[0].shape[0] == 2          # the vendor's output, not a crash
    assert qwen4_hc.counters()["fallback_shape"] == 1


def test_p999_is_defined_for_the_memory_profile_dummy_shape() -> None:
    # vLLM's memory-profile dummy run calls the model with [16384, 2048] = 33.5M elements.
    # torch.quantile refuses > 2**24, that RuntimeError used to be counted as "probe failed"
    # and retired the process.  The gate must survive any size, and must say how it got p99.9.
    import torch

    ref = (torch.rand(16384, 2048) * 0.5).to(torch.bfloat16)
    got = ref.clone()
    scale = torch.ones(16384) * 0.5
    ok, info = qwen4_hc.runtime_gate(ref, got, scale)
    assert ok is True
    assert info["probe_numel"] == 16384 * 2048
    assert info["p999_subsampled"] is True
    assert info["p999_ulp_S"] == 0.0


def test_p999_is_exact_below_the_subsampling_threshold() -> None:
    import torch

    ref = torch.zeros(64, 2048, dtype=torch.bfloat16) + 0.5
    got = ref.clone()
    ok, info = qwen4_hc.runtime_gate(ref, got, torch.ones(64) * 0.5)
    assert ok is True
    assert info["p999_subsampled"] is False
    assert info["probe_numel"] == 64 * 2048


def test_a_broken_measurement_is_inconclusive_not_fatal(monkeypatch) -> None:
    # "The probe raised" != "the operator is wrong".  A measurement bug (the quantile overflow
    # above, a missing aux op, an OOM inside the probe) must not retire the replacement.
    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")  # the probe only runs on the opt-in path
    qwen4_hc.configure_from_env()
    qwen4_hc._register_ops()

    def boom(*args, **kwargs):
        raise RuntimeError("quantile() input tensor is too large")

    monkeypatch.setattr(qwen4_hc, "_vendor_mix_op", boom)
    x, down, up, gamma, gate = _probe_inputs()
    qwen4_hc._self_check(x, down, up, gamma, gate, 1e-6)
    assert qwen4_hc.state()["mode"] != "vendor"        # NOT retired
    assert qwen4_hc._JUDGED is False                   # NOT decided
    assert qwen4_hc.counters()["probe_error"] == 1
    assert qwen4_hc.counters()["probe_failed"] == 0
    payload = qwen4_hc.state()["capture_probe"]["self_check_inconclusive"]
    assert payload["stage"] == "vendor"
    assert "RuntimeError" in payload["reason"]
    assert "quantile() input tensor is too large" in payload["reason"]
    assert qwen4_hc.metrics()["probe_status"] == "inconclusive"


def test_metrics_dump_carries_the_hc_mix_block() -> None:
    # A serving log cannot answer "is this machine on ours or on vendor"; the metrics dump must.
    from tileinfer.bridge import metrics as M

    qwen4_hc.reset_for_tests()
    qwen4_hc.configure_from_env()
    M.record_hc_mix(qwen4_hc.metrics)
    block = M.COUNTERS.snapshot()["hc_mix"]
    for key in ("mode", "probe_status", "ours_calls", "vendor_calls", "fallback_mode",
                "fallback_shape", "fallback_capture", "fallback_exception"):
        assert key in block, key
    assert block["mode"] in ("ours", "vendor")
    assert block["probe_status"] in ("not_run", "ok", "failed", "capture_early",
                                     "no_capture_evidence")
    # the numbers are produced by eager/capture only; a replay runs no Python
    assert block["counts_are_static_in_graph"] is True


def test_a_disabled_hook_is_not_reported_as_failed() -> None:
    from tileinfer.bridge.results import InstallResult

    result = InstallResult(name="qwen4_hc_mix", ok=True, disabled=["qwen4_hc:mix"])
    assert result.as_dict()["disabled"] == ["qwen4_hc:mix"]
    assert result.as_dict()["failed"] == {}
    assert "0 failed" in result.summary()


def test_vendor_first_never_selects_a_candidate() -> None:
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.resolve.decide import decide
    from tileinfer.resolve.probe import probe

    plan, report = decide(QWEN4, probe(), policy="vendor_first", allow_candidates=True)
    hc = [s for s in plan.selections if s.capability == "mix.hc"]
    assert hc and hc[0].source == "vendor"
    assert hc[0].provider == "vllm_ascend.text_gated_residual"
    assert plan.servable is True

    plan2, report2 = decide(QWEN4, probe(), policy="tileinfer_first", allow_candidates=True)
    hc2 = [s for s in plan2.selections if s.capability == "mix.hc"]
    assert hc2[0].source == "tileinfer"
    assert plan2.servable is False
    gap = [g for g in report2.gaps if g.capability == "mix.hc"]
    assert gap and "the vendor covers this capability" in gap[0].reason


# --------------------------------------------------------------------------- MODE=decode
# The measured-best shape is "prefill goes back to the vendor, decode stays ours".  Until
# 2026-12-11 the only way to say it was ``T_MIN=1000000000`` -- a magic number that produced a
# false green (arm H1d: five metrics all zero, because a band of ``t <= 16 or t >= 1e9`` never
# let the capture probe run on a real prefill call).  ``MODE=decode`` names the intent.

def test_decode_mode_means_no_upper_band(monkeypatch):
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "decode")
    cfg = qwen4_hc.configure_from_env()
    assert cfg["mode"] == "auto", "decode is auto plus 'no upper band', not a fourth branch"
    assert cfg["t_max"] == 16
    assert cfg["t_min"] is None, "t_min must be null, not a large sentinel"


def test_decode_mode_routes_decode_to_ours_and_prefill_to_vendor(monkeypatch):
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "decode")
    qwen4_hc.configure_from_env()
    # decode shapes: ours
    assert qwen4_hc.dispatch_reason(1) == "ours"
    assert qwen4_hc.dispatch_reason(16) == "ours"
    # prefill shapes: the kernel sees T = max_num_batched_tokens (8192), not the prompt length,
    # so the two values that look like "prompt sizes" are the ones that must stay out
    assert qwen4_hc.dispatch_reason(8192) == "band"
    assert qwen4_hc.dispatch_reason(1024) == "band"


def test_decode_mode_ignores_an_explicit_t_min(monkeypatch, caplog):
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "decode")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_T_MIN", "1024")
    with caplog.at_level("WARNING"):
        cfg = qwen4_hc.configure_from_env()
    assert cfg["t_min"] is None, "decode must not silently keep a band"
    assert any("MODE=decode" in r.message for r in caplog.records), \
        "silently ignoring a user's T_MIN is the failure mode this warning exists for"


def test_vendor_mode_is_unchanged_by_the_new_spelling(monkeypatch):
    """The escape hatch is unchanged: `vendor` means the band is never consulted."""
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "vendor")
    cfg = qwen4_hc.configure_from_env()
    assert cfg["mode"] == "vendor" and cfg["t_min"] == 1024
    assert qwen4_hc.dispatch_reason(1) == "retired"


def test_default_config_is_decode_with_no_upper_band(monkeypatch):
    """No env at all: `decode` semantics -- decode band in, prefill out, no upper band."""
    cfg = qwen4_hc.configure_from_env()
    assert cfg["mode"] == "auto" and qwen4_hc.state()["configured_mode"] == "decode"
    assert cfg["t_max"] == 16 and cfg["t_min"] is None
    assert qwen4_hc.dispatch_reason(16) == "ours"
    assert qwen4_hc.dispatch_reason(17) == "band"


def test_decode_mode_is_reported_as_decode_not_auto(monkeypatch):
    """The report must name what the operator wrote, not what it was translated into.

    ``decode`` freezes as the effective mode ``auto`` with ``t_min=None``.  If the report only
    carried the effective mode, a ``decode`` process and a banded ``auto`` process would print
    the same ``configured_mode``, and the only remaining tell would be ``t_min`` -- the exact
    class of "two arms look identical in the report" that made arm H1d unreadable.
    """
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "decode")
    qwen4_hc.configure_from_env()
    st = qwen4_hc.state()
    assert st["mode"] == "auto", "effective mode"
    assert st["configured_mode"] == "decode", "raw spelling"
    assert st["env_mode"] == "decode"


def test_vendor_spelling_is_reported_verbatim(monkeypatch):
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "ours")
    qwen4_hc.configure_from_env()
    assert qwen4_hc.state()["configured_mode"] == "ours"
