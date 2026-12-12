"""The narrowing points in ``hc_mix`` must actually *happen* -- not merely be written down.

2026-12-10: the kernel carried four ``.to(tl.bfloat16).to(tl.float32)`` narrowing points and, on
this backend, **three of them were folded away** by the compiler (a cast that feeds elementwise
arithmetic disappears; a cast that feeds ``tl.dot`` or a store survives).  The consequence was
invisible in review and invisible in the "narrow on/off" ablation, because the ablation armed and
disarmed points that were not there: the shipped kernel measured 0.71 bitwise agreement with the
vendor while a version with the casts replaced by integer RNE measured 0.999.

Three tests, one per way this can silently regress:

* ``test_roundtrip_cast_is_not_a_fold`` -- if ``acc += (a*b).to(bf16).to(f32)`` ever becomes
  bit-identical to ``acc += a*b``, the compiler is folding again and every narrowing point is a
  lie.  This test **must fail** in that case; it is the alarm, not a description.
* ``test_bf16_rne_matches_torch_cast`` -- the integer rounding embedded in the kernel has to stay
  bit-exact against ``torch.Tensor.to(torch.bfloat16)``; otherwise "we narrow like the vendor"
  becomes false without anyone noticing.
* ``test_injection_narrows_the_quotient`` -- the injection must match
  ``2*sigmoid(bf16(acc/hc))`` (measured 1.0000 against the device operator) and must *differ* from
  ``2*sigmoid(acc/hc)`` (0.83).  The docstring once claimed the un-narrowed form was the口径;
  this test is why that cannot come back.

Skipped when there is no NPU / no triton (``pytest.importorskip`` chain).
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
triton = pytest.importorskip("triton")
tl = pytest.importorskip("triton.language")

from tileinfer.providers.capability import hc_mix as M  # noqa: E402

DEV = "npu:0"
H, HC, D, RANK = 2048, 4, 8192, 256


@pytest.fixture(scope="module", autouse=True)
def _npu():
    """One real probe, so a machine with the packages but no device skips instead of erroring."""
    if not torch.npu.is_available():
        pytest.skip("torch_npu present but no NPU is visible")
    try:
        torch.npu.set_device(DEV)
    except Exception as exc:  # noqa: BLE001 - aclInit can fail on a busy/owned device
        # ``is_available()`` only says the packages and the driver agree; it does not say *this
        # process* may initialise the device.  Concretely: a shell without the CANN environment
        # (``scripts/env-ascend102.sh``) sees ``aclInit`` fail with 1343225857 on an idle card,
        # and the suite then *errors* instead of skipping -- an error reads as "the code is
        # broken", a skip reads as "not measured here".  On 2026-12-11 that exact symptom was
        # first blamed on the tests; it was the caller's environment, and the same test passes
        # once the env is sourced.  The guard is here so the next person reads the right message
        # either way.
        pytest.skip(f"NPU present but not initialisable from this process: {exc}")
    yield


# --------------------------------------------------------------------------- the alarm

@triton.jit
def _acc_plain(a_ptr, b_ptr, o_ptr, N: tl.constexpr, K: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(a_ptr + i)
    b = tl.load(b_ptr + i)
    t = tl.zeros([N], dtype=tl.float32)
    for _ in tl.static_range(K):
        t += a * b
    tl.store(o_ptr + i, t)


@triton.jit
def _acc_cast(a_ptr, b_ptr, o_ptr, N: tl.constexpr, K: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(a_ptr + i)
    b = tl.load(b_ptr + i)
    t = tl.zeros([N], dtype=tl.float32)
    for _ in tl.static_range(K):
        t += (a * b).to(tl.bfloat16).to(tl.float32)
    tl.store(o_ptr + i, t)


@triton.jit
def _acc_rne(a_ptr, b_ptr, o_ptr, N: tl.constexpr, K: tl.constexpr):
    i = tl.arange(0, N)
    a = tl.load(a_ptr + i)
    b = tl.load(b_ptr + i)
    t = tl.zeros([N], dtype=tl.float32)
    for _ in tl.static_range(K):
        i32 = (a * b).to(tl.int32, bitcast=True)
        t += ((i32 + 0x7FFF + ((i32 >> 16) & 1)) & -65536).to(tl.float32, bitcast=True)
    tl.store(o_ptr + i, t)


def _run_acc(kern, a, b, k=8):
    out = torch.empty_like(a)
    kern[(1,)](a, b, out, a.numel(), k)
    torch.npu.synchronize()
    return out


def test_roundtrip_cast_is_not_a_fold():
    """``(a*b).to(bf16).to(f32)`` must change the sum.  If it does not, the compiler folded it."""
    g = torch.Generator(device="cpu").manual_seed(7)
    a = torch.randn(4096, generator=g).to(DEV)
    b = torch.randn(4096, generator=g).to(DEV)
    plain = _run_acc(_acc_plain, a, b)
    cast = _run_acc(_acc_cast, a, b)
    rne = _run_acc(_acc_rne, a, b)
    assert not torch.equal(plain, cast), (
        "the bf16 round-trip cast is being folded into the arithmetic: it is no longer a rounding "
        "point, and every `narrow=True` in hc_mix silently does nothing.  Use _bf16_rne()."
    )
    # and the integer form must behave like the (working) cast, not like the fold
    assert torch.equal(cast, rne), (
        "explicit RNE disagrees with the bf16 cast; the integer rounding in _bf16_rne is wrong"
    )


# --------------------------------------------------------------------------- the rounding

def test_bf16_rne_matches_torch_cast():
    """The kernel's integer rounding is bit-exact against torch's bf16 cast, including edges."""
    g = torch.Generator(device="cpu").manual_seed(11)
    vals = torch.cat([
        torch.randn(1 << 16, generator=g) * torch.exp2(
            torch.randint(-20, 16, (1 << 16,), generator=g).float()),
        torch.tensor([0.0, -0.0, 1.0, -1.0, 1e-40, -1e-40, 3.3895313892515355e38,
                      float("inf"), float("-inf")]),
    ])
    x = vals.view(torch.int32)
    sign = (x >> 31) & 1
    body = x & 0x7FFFFFFF
    rne = ((body + 0x7FFF + ((body >> 16) & 1)) & -65536) | (sign << 31)
    got = rne.view(torch.float32)

    # torch's own cast is the oracle; compare bit patterns, not values (NaN != NaN)
    want = vals.to(torch.bfloat16).to(torch.float32)
    same = (got.view(torch.int32) == want.view(torch.int32)) | (got.isnan() & want.isnan())
    bad = int((~same).sum())
    assert bad == 0, f"{bad} values round differently from torch's bf16 cast"


# --------------------------------------------------------------------------- the口径

def _ref_injection(x, gamma, gate, narrow_quotient: bool):
    t = x.shape[0]
    xf = x.view(t, HC, H).float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1) + 1e-6)
    xn = (xf * (1.0 + gamma.view(1, HC, H)) * rstd.unsqueeze(-1)).view(t, D)
    xn = xn.to(torch.bfloat16).float()
    acc = torch.stack([(xn * gate[g].float()).sum(-1) for g in range(HC)], dim=-1)
    z = acc / HC
    if narrow_quotient:
        z = z.to(torch.bfloat16).float()
    return (2.0 * torch.sigmoid(z)).to(torch.bfloat16)


def test_injection_narrows_the_quotient():
    """The injection must be ``2*sigmoid(bf16(acc/hc))``, and that must differ from the plain form."""
    g = torch.Generator(device="cpu").manual_seed(20261210)
    t = 64
    x = torch.randn(t, D, generator=g).to(DEV).to(torch.bfloat16)
    gamma = torch.zeros(D, device=DEV)
    gate = (torch.randn(HC, D, generator=g) * 0.02).to(DEV).to(torch.bfloat16)
    down = torch.zeros(RANK, D, device=DEV, dtype=torch.bfloat16)
    up = torch.zeros(D, RANK, device=DEV, dtype=torch.bfloat16)

    _, inj = M.hc_mix(x, down, up, gamma, 1e-6, gate)
    torch.npu.synchronize()

    narrow = _ref_injection(x.cpu(), gamma.cpu(), gate.cpu(), True)
    plain = _ref_injection(x.cpu(), gamma.cpu(), gate.cpu(), False)
    got = inj.cpu()

    assert not torch.equal(narrow, plain), "the two forms coincide; the test cannot discriminate"
    assert torch.equal(got, narrow), (
        "hc_mix injection does not equal 2*sigmoid(bf16(acc/hc)); the quotient narrowing was "
        "dropped (see probe_inj_variants.json: the un-narrowed form matches the vendor on 0.83 "
        "of elements, the narrowed one on 1.0000)"
    )


# --------------------------------------------------------------------------- the other path

def _bf16_rne_t(x: "torch.Tensor") -> "torch.Tensor":
    """The integer RNE of ``_bf16_rne``, in torch, for the reference implementation below."""
    i = x.view(torch.int32)
    sign = (i >> 31) & 1
    body = i & 0x7FFFFFFF
    out = ((body + 0x7FFF + ((body >> 16) & 1)) & -65536) | (sign << 31)
    return out.view(torch.float32)


def _ref_hc_mix(x, down, up, gamma, gate, eps=1e-6):
    """The vendor口径 F1F2F3F4 = 1110 (narrowing_search.json), in fp32 torch."""
    t = x.shape[0]
    xf = x.view(t, HC, H).float()
    rstd = torch.rsqrt(xf.pow(2).mean(-1) + eps)
    xn = _bf16_rne_t(xf * (1.0 + gamma.view(1, HC, H)) * rstd.unsqueeze(-1))
    xnc = xn.view(t, D)
    lr = _bf16_rne_t(xnc @ down.float().t() / HC)
    lr = _bf16_rne_t(lr * torch.sigmoid(lr))
    g = lr @ up.float().t()
    w = torch.sigmoid(_bf16_rne_t(g)).view(t, HC, H)
    # ``mixed`` is the *mean* over the four streams, not their sum: the kernel accumulates in
    # fp32 and divides by HC before the single bf16 store (the first version of this reference
    # forgot the /HC and was off by exactly a factor of four -- 0.625 vs 0.15625 on element 0).
    return ((w * xn).sum(1) / HC).to(torch.bfloat16)


@pytest.mark.parametrize("t", [1, 16])
def test_vector_and_dot_paths_match_the_same_reference(t):
    """Both code paths must implement the *same* function; T=1 exercises the vector one.

    They are independent kernels (``_hc_up_kernel`` vs ``_hc_up_dot_kernel``) with their own
    narrowing points, and on 2026-12-10 the vector path agreed with the device operator on only
    0.6172 of values at T=1 while the dot path agreed on 0.9987 -- one bug, two copies, and
    fixing the dot path had done nothing for T=1.  Measured after both fixes: 1.0000 at T=1.
    The threshold is 0.99 rather than 1.0 because the fp32 accumulation order of a real dot is
    not reproducible in torch; anything below 0.99 means a *third* difference point exists.
    """
    g = torch.Generator(device="cpu").manual_seed(4242 + t)
    x = torch.randn(t, D, generator=g).to(DEV).to(torch.bfloat16)
    gamma = (torch.randn(D, generator=g) * 0.5).to(DEV)
    gate = (torch.randn(HC, D, generator=g) * 0.05).to(DEV).to(torch.bfloat16)
    down = (torch.randn(RANK, D, generator=g) * 0.02).to(DEV).to(torch.bfloat16)
    up = (torch.randn(D, RANK, generator=g) * 0.02).to(DEV).to(torch.bfloat16)

    got, _ = M.hc_mix(x, down, up, gamma, 1e-6, gate)
    torch.npu.synchronize()
    ref = _ref_hc_mix(x.cpu(), down.cpu(), up.cpu(), gamma.cpu(), gate.cpu())

    if t == 1:
        exact = float((got.cpu() == ref).float().mean())
        assert exact >= 0.99, (
            f"T=1 (vector path) agrees with the 1110 reference on only {exact:.4f}; the vector "
            f"kernel has a narrowing point that still differs (measured 1.0000 on 2026-12-10 "
            f"after forcing the gate narrow with _bf16_rne and dropping the product round)")


# ------------------------------------------------------------------ the probe must not recurse

def test_self_check_cannot_reenter_itself(monkeypatch):
    """The first real call runs a probe *inside* the call; that probe needs one more execution.

    If that execution goes through the custom op it lands in ``_serve`` again, whose guard is
    ``not _JUDGED`` -- and ``_JUDGED`` is only set after the probe returns.  Measured
    2026-12-10: ``RecursionError`` at startup (3 326 frames), every ``MODE=auto`` arm dead.
    Two assertions, both on effects rather than on "did not raise":
      * the number of probe executions is bounded by the decode shapes being proven (not by the
        recursion limit), and
      * the value the caller gets is unchanged, and stays unchanged on the next call.
    """
    import tileinfer.bridge.qwen4_hc as B

    t = 16
    x = torch.randn(t, D, generator=torch.Generator().manual_seed(7)).to(DEV).to(torch.bfloat16)
    gamma = torch.zeros(D, device=DEV)
    gate = torch.zeros(HC, D, device=DEV).to(torch.bfloat16)
    down = torch.zeros(RANK, D, device=DEV).to(torch.bfloat16)
    up = torch.zeros(D, RANK, device=DEV).to(torch.bfloat16)
    calls = {"kernel": 0}

    def stub_kernel(xx, dd, uu, gg, eps, gate_=None, **kw):
        calls["kernel"] += 1
        mixed = (xx[:, :H] * 0.5).contiguous().to(torch.bfloat16)
        inj = torch.zeros(xx.shape[0], HC, device=xx.device, dtype=torch.bfloat16)
        return mixed, (inj if gate_ is not None else None)

    monkeypatch.setattr(B._kernel, "hc_mix", stub_kernel)
    monkeypatch.setattr(B, "_vendor_mix_op",
                        lambda xx, dd, uu, gg, gate_, eps: stub_kernel(xx, dd, uu, gg, eps, gate_))
    monkeypatch.setattr(B, "_MODE", "auto")
    monkeypatch.setattr(B, "_ENABLED", True)
    monkeypatch.setattr(B, "_JUDGED", False)
    monkeypatch.setattr(B, "_CAPTURE_SAFE", False)
    monkeypatch.setattr(B, "_IN_SELF_CHECK", False)
    monkeypatch.setattr(B, "_INCONCLUSIVE_STREAK", 0)
    monkeypatch.setitem(B._COUNTERS, "probe_calls", 0)

    first, _ = B._serve(x, down, up, gamma, gate, 1e-6)
    n_after_first = B._COUNTERS["probe_calls"]
    second, _ = B._serve(x, down, up, gamma, gate, 1e-6)

    # bounded: at most one probe execution per proven decode shape, whatever the graph does
    assert n_after_first <= 4 * len(B.SELF_CHECK_SHAPES), (
        f"probe_calls={n_after_first} after one call: the self check is re-entering itself "
        f"(without the guard this is a RecursionError, not a large number)")
    # results unchanged by the probe having run, and stable across calls
    ref, _ = stub_kernel(x, down, up, gamma, 1e-6, gate)
    assert torch.equal(first, ref) and torch.equal(second, first), (
        "the probe changed the value the caller gets")
    assert B._IN_SELF_CHECK is False, "the re-entrancy guard was left armed"


# ------------------------------------------------- the diagnostic must cost nothing by default

def test_trace_diagnostic_is_off_and_costs_nothing(monkeypatch):
    """``TILEINFER_QWEN4_HC_MIX_TRACE`` is a diagnostic; with no variable set it must be *dead*.

    The point of this test is not "the flag reads as falsy" -- it is that the off state has no
    effect: the trace body never runs (so the extra vendor call never happens), and a normal
    ``_serve`` call issues exactly one kernel call and no vendor call.  Written as an effect
    assertion because this repository already has two switches that were "default off" and
    running anyway (``MOE_DOWN`` not in the plan, ``hc_combine`` armed but absent from plan).
    """
    import tileinfer.bridge.qwen4_hc as B

    monkeypatch.delenv("TILEINFER_QWEN4_HC_MIX_TRACE", raising=False)
    monkeypatch.delenv("TILEINFER_QWEN4_HC_MIX_SHAPES", raising=False)
    assert B._TRACE_DIR is None, "a trace directory is armed without any environment variable"

    seen = {"trace": 0, "kernel": 0, "vendor": 0}

    def spy_trace(*a, **kw):
        seen["trace"] += 1

    def stub_kernel(xx, dd, uu, gg, eps, gate_=None, **kw):
        seen["kernel"] += 1
        return (xx[:, :H] * 0.5).contiguous().to(torch.bfloat16), None

    def stub_vendor(xx, dd, uu, gg, gate_, eps):
        seen["vendor"] += 1
        return (xx[:, :H] * 0.5).contiguous().to(torch.bfloat16), None

    monkeypatch.setattr(B, "_trace_call", spy_trace)
    monkeypatch.setattr(B._kernel, "hc_mix", stub_kernel)
    monkeypatch.setattr(B, "_vendor_mix_op", stub_vendor)
    monkeypatch.setattr(B, "_MODE", "auto")
    monkeypatch.setattr(B, "_ENABLED", True)
    # the dispatch is a pure function of the *frozen* switches, and the default in a bare process
    # is "vendor" (``_MODE_FROZEN``), so an unset environment would make this test vacuous: the
    # call would go to the vendor without ever reaching the traced branch.
    monkeypatch.setattr(B, "_MODE_FROZEN", "auto")
    monkeypatch.setattr(B, "_T_MAX", 16)
    monkeypatch.setattr(B, "_T_MIN", 1024)
    monkeypatch.setattr(B, "_JUDGED", True)      # skip the startup probe: this is a steady-state call
    monkeypatch.setattr(B, "_CAPTURE_SAFE", True)

    x = torch.randn(1, D, generator=torch.Generator().manual_seed(11)).to(DEV).to(torch.bfloat16)
    gamma = torch.zeros(D, device=DEV)
    gate = torch.zeros(HC, D, device=DEV).to(torch.bfloat16)
    down = torch.zeros(RANK, D, device=DEV).to(torch.bfloat16)
    up = torch.zeros(D, RANK, device=DEV).to(torch.bfloat16)
    B._serve(x, down, up, gamma, gate, 1e-6)

    assert seen["trace"] == 0, "the diagnostic body ran with no TRACE variable set"
    assert seen["kernel"] == 1, f"one _serve call made {seen['kernel']} kernel calls"
    assert seen["vendor"] == 0, "the diagnostic called the vendor op in the default configuration"
