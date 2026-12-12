"""Device tests for **P7 stage 2**: the fused ``rstd`` channel is bitwise, and it fails safe.

Everything here is a device assertion, because stage 2's two acceptance criteria are both
``torch.equal``:

1. **the fused combine still matches the vendor bit for bit** -- adding the sum must not perturb
   the write-back (the sum is computed from the stored bf16 value, after the store);
2. **a mix served from the channel matches a mix that computes ``rstd`` itself, bit for bit** --
   including ``injection``, because the gate dot lives in the down kernel at ``KS == 1``.

Plus the rule that makes the channel shippable at all (design R9): a stale / mismatched stamp
must fall back to the two-pass path, and the fallback must be *correct*, not just different.
Both directions are tested, and each acceptance criterion has a counterexample:

* poking the channel's ``rstd`` by **one ULP** must break ``torch.equal`` (a comparison that
  survives 1 ULP is not a bitwise test);
* a mismatched stamp **must** be refused (host shadow, device stamp, tensor identity).

Skipped on a box with no usable NPU; see ``test_qwen4_gbsa_device.py`` for the probe rationale.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_npu")
pytest.importorskip("triton")

from tileinfer.bridge import qwen4_hc_combine as bridge  # noqa: E402
from tileinfer.bridge import qwen4_hc_stats_channel as channel  # noqa: E402
from tileinfer.providers.capability import hc_combine as kernel  # noqa: E402
from tileinfer.providers.capability import hc_mix as mix_kernel  # noqa: E402

DEV = "npu:0"
T, HC, GD, H, RANK, D = 3840, 4, 2048, 2048, 256, 8192
EPS = 1e-6


@pytest.fixture(scope="module", autouse=True)
def _npu_backend():
    """Probe the backend for real: ``import torch_npu`` succeeding is not availability."""
    try:
        value = torch.zeros(4, dtype=torch.float32, device=DEV) + 1.0
        torch.npu.synchronize()
        if float(value.sum().item()) != 4.0:
            pytest.skip("torch_npu returned a wrong tiny result; skipping device tests")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torch_npu backend unavailable: {type(exc).__name__}: {str(exc)[:200]}")


@pytest.fixture(autouse=True)
def _clean():
    bridge.reset_for_tests()
    kernel.reset_for_tests()
    mix_kernel.reset_counters()
    yield
    bridge.reset_for_tests()
    kernel.reset_for_tests()
    mix_kernel.reset_counters()


def _vendor_combine():
    """The operator being replaced: the vendor's own Triton kernel (not the CANN wrapper)."""
    from vllm_ascend.ops.triton.qwen4_exp.hc import _hc_combine_final

    return _hc_combine_final


def _inputs(rows: int = T, seed: int = 20261208, device: str = DEV):
    gen = torch.Generator().manual_seed(seed)
    res = torch.randn((rows, D), dtype=torch.bfloat16, generator=gen).to(device)
    blk = torch.randn((rows, H), dtype=torch.bfloat16, generator=gen).to(device)
    inj = torch.randn((rows, HC), dtype=torch.bfloat16, generator=gen).to(device)
    return res, blk, inj


def _plan(rows: int = T) -> dict:
    rpp = kernel.rows_per_prog(rows)
    return {"T": rows, "D": D, "HC": HC, "GD": GD, "rpp": rpp,
            "grid": max(1, -(-rows // rpp))}


def _arm_stage1(with_channel: bool = True):
    """Put the provider on the ``ours`` arm with the probe already passed.

    ``serve`` skips the install-time probe only when ``_PROBED``/``_CAPTURE_SAFE`` are set, and
    the vendor entry point has to be injected for any delegated call to be able to run at all.
    """
    bridge._register_ops()          # ``torch.ops.tileinfer.hc_combine_final`` must exist
    kernel.configure("ours")
    kernel.set_vendor(_vendor_combine())
    kernel._PROBED = True
    kernel._CAPTURE_SAFE = True
    if with_channel:
        channel.arm(t_max=channel.DEFAULT_T_MAX)
        kernel.set_stats_channel(channel)
    else:
        kernel.set_stats_channel(None)


def _fused_combine(res, blk, inj, eps: float = EPS):
    """One real stage-2 combine through the channel: the same three steps ``serve`` does."""
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    rows = int(res.shape[0])
    info = channel.begin(_plan(rows), res.device, eps, False)
    assert info is not None, "the channel refused a prefill write before any capture"
    # A kernel launch belongs to the current device; set it to the tensors' device so a
    # cross-device test is real TP semantics rather than a pointer mix.
    with torch.npu.device(str(res.device)):
        out = kernel.launch(res, blk, inj, dict(_plan(rows), stats=info))
    channel.commit(info, out)
    return out, info


# --------------------------------------------------------------------------- #
# criterion 1: the fused combine is bitwise equal to the vendor
# --------------------------------------------------------------------------- #
def test_the_fused_combine_is_bitwise_equal_to_the_vendor() -> None:
    res, blk, inj = _inputs()
    ref = _vendor_combine()(res, blk, inj, HC)
    torch.npu.synchronize()
    out, info = _fused_combine(res, blk, inj)
    torch.npu.synchronize()
    assert torch.equal(ref, out), "the sum must not perturb the write-back"
    # ... and the device stamp really landed (this is what strict mode reads):
    assert int(channel.stamp(res.device)[0].item()) == int(info["seq"])
    assert channel.metrics()["fused_writes"] == 1


def test_noinjection_is_bitwise_too() -> None:
    res, blk, _ = _inputs()
    ref = _vendor_combine()(res, blk, None, HC)
    out, _ = _fused_combine(res, blk, None)
    torch.npu.synchronize()
    assert torch.equal(ref, out)


# --------------------------------------------------------------------------- #
# the channel's rstd is bitwise equal to the real stats kernel's
# --------------------------------------------------------------------------- #
def _stats_rstd(x: torch.Tensor, bt_s: int = 8, device: str = DEV) -> torch.Tensor:
    rows = int(x.shape[0])
    rstd = torch.zeros((rows, HC), dtype=torch.float32, device=device)
    # A Triton launch runs on the *current* device: set it explicitly so a two-card test is
    # real TP semantics, not a cross-device pointer mix.
    with torch.npu.device(device):
        mix_kernel._hc_stats_kernel[(triton_cdiv(rows, bt_s),)](
            x, torch.zeros((D,), dtype=torch.float32, device=device), x, rstd, x, rows,
            HAS_GATE=False, HAS_INJ=False, BT_S=bt_s, EPS=EPS,
            D_CONST=D, H_CONST=H, HC_CONST=HC,
        )
        torch.npu.synchronize()
    return rstd


def triton_cdiv(a: int, b: int) -> int:
    return max(1, -(-int(a) // int(b)))


def test_the_channel_rstd_is_bitwise_equal_to_the_stats_kernel() -> None:
    # ``_dot_config(3840)`` has KS=1, hence BT_S=8 in ``_launch_dot``: that is the tree whose
    # result the channel must reproduce, not a convenient one.
    assert mix_kernel._dot_config(T)[2] == 1
    res, blk, inj = _inputs()
    out, _ = _fused_combine(res, blk, inj)
    ref = _stats_rstd(out, bt_s=8)
    # Read the channel through the **real consumer path**, not ``_RSTD[:T]``: a slice/offset bug
    # in ``try_consume`` is invisible to a test that reads the buffer itself.
    got, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and got is not None
    assert tuple(got.shape) == (T, HC)
    assert torch.equal(ref, got), "the [HC, 2048] tile's tl.sum must equal the [8, 2048] tile's"
    # counterexample: a comparison that survives one ULP is not a bitwise comparison
    one_ulp = torch.nextafter(got, torch.full_like(got, float("inf")))
    assert not torch.equal(ref, one_ulp)
    assert int((ref != one_ulp).sum().item()) == ref.numel()


def test_a_one_ulp_channel_value_reaches_the_mix_output() -> None:
    # The 1-ULP counterexample at the level that matters: if the channel were off by one ULP,
    # the *mix output* must not be bitwise equal any more (it is a scaled bf16 narrowing, so a
    # flipped rounding shows up in the 31.4M-element comparison).
    res, blk, inj = _inputs()
    out, _ = _fused_combine(res, blk, inj)
    down = torch.randn((RANK, D), dtype=torch.bfloat16).to(DEV) * 0.02
    up = torch.randn((D, RANK), dtype=torch.bfloat16).to(DEV) * 0.02
    gamma = torch.randn((D,), dtype=torch.float32).to(DEV) * 0.1
    gate = torch.randn((HC, D), dtype=torch.bfloat16).to(DEV) * 0.1
    narrow = True
    good, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and good is not None
    good = good.clone()
    one_ulp = torch.nextafter(good, torch.full_like(good, float("inf")))
    mix_good, _ = mix_kernel.hc_mix(out, down, up, gamma, EPS, gate, narrow=narrow, rstd=good)
    mix_bad, _ = mix_kernel.hc_mix(out, down, up, gamma, EPS, gate, narrow=narrow, rstd=one_ulp)
    torch.npu.synchronize()
    # Not a strict requirement that *every* element moves (bf16 rounding can absorb 1 ULP), but
    # the comparison must not be blind to it.
    assert not torch.equal(mix_good, mix_bad), "a 1-ULP channel error must be visible"


# --------------------------------------------------------------------------- #
# criterion 2: a channel-served mix is bitwise equal to the two-pass mix
# --------------------------------------------------------------------------- #
def _mix_weights():
    gen = torch.Generator().manual_seed(4242)
    down = (torch.randn((RANK, D), dtype=torch.bfloat16, generator=gen) * 0.02).to(DEV)
    up = (torch.randn((D, RANK), dtype=torch.bfloat16, generator=gen) * 0.02).to(DEV)
    gamma = torch.randn((D,), dtype=torch.float32, generator=gen).to(DEV) * 0.1
    gate = (torch.randn((HC, D), dtype=torch.bfloat16, generator=gen) * 0.1).to(DEV)
    return down, up, gamma, gate


def test_a_channel_served_mix_is_bitwise_equal_to_the_two_pass_mix() -> None:
    res, blk, inj = _inputs()
    out, _ = _fused_combine(res, blk, inj)
    down, up, gamma, gate = _mix_weights()
    narrow = True                                   # narrow_for(3840) is True
    before = mix_kernel.metrics()
    ref_mixed, ref_inj = mix_kernel.hc_mix(out, down, up, gamma, EPS, gate, narrow=narrow)
    after_ref = mix_kernel.metrics()
    got_rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and got_rstd is not None
    got_mixed, got_inj = mix_kernel.hc_mix(out, down, up, gamma, EPS, gate, narrow=narrow,
                                           rstd=got_rstd)
    after_got = mix_kernel.metrics()
    torch.npu.synchronize()
    assert torch.equal(ref_mixed, got_mixed)
    assert torch.equal(ref_inj, got_inj), "injection must be untouched at KS == 1"
    assert after_ref["stats_kernel_calls"] - before["stats_kernel_calls"] == 1
    assert after_got["stats_kernel_calls"] == after_ref["stats_kernel_calls"]
    assert after_got["stats_kernel_skipped"] - after_ref["stats_kernel_skipped"] == 1
    assert after_got["rstd_hints"] == 1


def test_ku8_gate_shape_still_runs_the_stats_kernel() -> None:
    # T=8 has KS>1 with a gate: there the stats kernel also produces `injection`.  Offering it a
    # channel rstd must be refused by ``stats_is_rstd_only``, not silently accepted.
    rows = 8
    assert mix_kernel.stats_is_rstd_only(rows, True) is False
    down, up, gamma, gate = _mix_weights()
    x = torch.randn((rows, D), dtype=torch.bfloat16).to(DEV)
    rstd = torch.zeros((rows, HC), dtype=torch.float32, device=DEV)
    before = mix_kernel.metrics()
    a = mix_kernel.hc_mix(x, down, up, gamma, EPS, gate, narrow=False)
    b = mix_kernel.hc_mix(x, down, up, gamma, EPS, gate, narrow=False, rstd=rstd)
    torch.npu.synchronize()
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert mix_kernel.metrics()["rstd_hint_rejected"] - before["rstd_hint_rejected"] == 1
    assert mix_kernel.metrics()["rstd_hints"] == before["rstd_hints"]


# --------------------------------------------------------------------------- #
# device keying on two real cards: the TP=1 regression and two independent buffers
# --------------------------------------------------------------------------- #
def _two_devices():
    if int(torch.npu.device_count()) < 2:
        pytest.skip("two NPUs are needed for the per-device channel test")
    return torch.device("npu", 0), torch.device("npu", 1)


def test_prewarm_builds_one_slot_per_visible_device() -> None:
    dev0, dev1 = _two_devices()
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm() is True, "prewarm must not depend on the current-device guess"
    buf0, buf1 = channel.buffer(dev0), channel.buffer(dev1)
    assert buf0 is not None and buf1 is not None
    assert buf0.device == dev0 and buf1.device == dev1
    assert buf0.data_ptr() != buf1.data_ptr(), "each device owns its own buffer"
    assert channel.metrics()["fuse_devices"] >= 2
    assert set(channel.metrics()["fuse_device_list"]) >= {str(dev0), str(dev1)}


def test_a_first_write_on_the_device_the_prewarm_guess_missed_is_accepted() -> None:
    # The TP1 shape of P7S2_VERIFY §5.4: prewarm built npu:0, the residual lives on npu:1.
    # Before the fix this was refused forever (fused_grow_refused == attempts).
    dev0, dev1 = _two_devices()
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm(device=dev0) is True
    assert channel.buffer(dev1) is None
    res, blk, inj = _inputs(device=str(dev1))
    info = channel.begin(_plan(T), dev1, EPS, False)
    assert info is not None, "the first write on the real device must not be refused"
    assert channel.metrics()["fused_grow_refused"] == 0
    with torch.npu.device(str(dev1)):
        out = kernel.launch(res, blk, inj, dict(_plan(T), stats=info))
    channel.commit(info, out)
    rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    torch.npu.synchronize()
    assert why == "hit" and rstd is not None and rstd.device == dev1
    # ... and that device's second write reuses the slot and hits again (it is live, not one-shot)
    info2 = channel.begin(_plan(T), dev1, EPS, False)
    assert info2 is not None
    with torch.npu.device(str(dev1)):
        out2 = kernel.launch(res, blk, inj, dict(_plan(T), stats=info2))
    channel.commit(info2, out2)
    assert channel.try_consume(out2, T, HC, GD, EPS)[1] == "hit"
    # the prewarmed device was not disturbed
    assert channel.peek(dev0)["written_seq"] == 0
    assert channel.peek(dev1)["written_seq"] == 2
    assert channel.metrics()["fused_writes"] == 2
    assert channel.metrics()["fused_grow_refused"] == 0


def test_two_devices_keep_independent_rstd_and_each_consumes_its_own() -> None:
    # A "one big buffer, slice per device" fix would pass a one-device test and fail this one.
    dev0, dev1 = _two_devices()
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm() is True
    res0, blk0, inj0 = _inputs(seed=11, device=str(dev0))
    res1, blk1, inj1 = _inputs(seed=22, device=str(dev1))
    out0, _ = _fused_combine(res0, blk0, inj0)
    out1, _ = _fused_combine(res1, blk1, inj1)
    ref0 = _stats_rstd(out0, device=str(dev0))
    ref1 = _stats_rstd(out1, device=str(dev1))
    got0, why0 = channel.try_consume(out0, T, HC, GD, EPS)
    got1, why1 = channel.try_consume(out1, T, HC, GD, EPS)
    torch.npu.synchronize()
    assert why0 == "hit" and why1 == "hit"
    assert torch.equal(got0, ref0)
    assert torch.equal(got1, ref1)
    assert not torch.equal(got0.cpu(), got1.cpu()), (
        "the two devices must not share one rstd region")


def test_the_consumed_rstd_belongs_to_the_second_write_not_the_first() -> None:
    # Two layers, only the second is consumed.  Rows [T:2T] are poisoned, so a fix that slices
    # from a non-zero offset (or a shared multi-device buffer) cannot pass by accident.
    dev0, _ = _two_devices()
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm() is True
    res1, blk1, inj1 = _inputs(seed=31, device=str(dev0))
    out1, _ = _fused_combine(res1, blk1, inj1)
    first = channel.buffer(dev0)[:T].clone()
    tail = min(T, channel.buffer(dev0).shape[0] - T)
    channel.buffer(dev0)[T:T + tail] = 12345.0
    res2, blk2, inj2 = _inputs(seed=32, device=str(dev0))
    out2, _ = _fused_combine(res2, blk2, inj2)
    got, why = channel.try_consume(out2, T, HC, GD, EPS)
    torch.npu.synchronize()
    assert why == "hit" and got is not None
    assert torch.equal(got, _stats_rstd(out2, device=str(dev0)))
    assert not torch.equal(got, first), "a stale previous layer's rstd must never be served"
    assert not torch.equal(got, channel.buffer(dev0)[T:T + tail])


# --------------------------------------------------------------------------- #
# graph: capture + replay x2, bitwise
# --------------------------------------------------------------------------- #
def test_capture_and_two_replays_are_bitwise_and_keep_the_stamp() -> None:
    res, blk, inj = _inputs()
    _arm_stage1(with_channel=True)
    # Warm: the buffer must exist before the capture (nothing may allocate inside it).
    _fused_combine(res, blk, inj)
    torch.npu.synchronize()
    eager_out, eager_info = _fused_combine(res, blk, inj)
    eager_rstd = channel.buffer(res.device)[:T].clone()
    torch.npu.synchronize()

    holder = {}

    def one_call():
        holder["out"] = kernel.serve(res, blk, inj, HC, EPS, has_gate=True)

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        one_call()
    torch.npu.current_stream().wait_stream(stream)
    torch.npu.synchronize()

    NPUGraph = getattr(torch.npu, "NPUGraph", None)
    if NPUGraph is None:  # pragma: no cover - older torch_npu
        from torch_npu.npu.graphs import NPUGraph
    graph = NPUGraph()
    with torch.npu.stream(stream):
        graph.capture_begin()
        one_call()
        graph.capture_end()
    torch.npu.synchronize()
    captured_seq = int(channel.peek()["written_seq"])
    for replay in (1, 2):
        graph.replay()
        torch.npu.synchronize()
        assert torch.equal(holder["out"], eager_out), f"replay {replay} not bitwise"
        assert torch.equal(channel.buffer(res.device)[:T], eager_rstd), (
            f"replay {replay} rstd not bitwise")
        assert int(channel.stamp(res.device)[0].item()) == captured_seq, (
            f"replay {replay}: the device stamp must still name the capture-time seq")
    assert channel.peek()["capture_seen"] is True
    # The seq did not grow during replay: no python runs there, so a graph's stamp is frozen.
    assert channel.peek()["written_seq"] == captured_seq


def test_torch_compile_fullgraph_accepts_the_surface_and_stays_bitwise() -> None:
    res, blk, inj = _inputs()
    ref = _vendor_combine()(res, blk, inj, HC)
    torch.npu.synchronize()
    _arm_stage1(with_channel=True)

    fn = torch.compile(
        lambda r, b, i: torch.ops.tileinfer.hc_combine_final(r, b, i, HC, True, EPS),
        fullgraph=True, dynamic=False,
    )
    out = fn(res, blk, inj)
    torch.npu.synchronize()
    assert torch.equal(ref, out)
    # The channel was written *from inside* the compiled graph's op body.
    assert channel.metrics()["fused_writes"] >= 1


# --------------------------------------------------------------------------- #
# the stamp: a mismatch must fall back, and the fallback must be correct
# --------------------------------------------------------------------------- #
def test_a_mismatched_device_stamp_is_refused_in_strict_mode() -> None:
    res, blk, inj = _inputs()
    out, info = _fused_combine(res, blk, inj)
    # strict mode: the device stamp is the truth
    channel.arm(t_max=channel.DEFAULT_T_MAX, strict=True)
    rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and rstd is not None
    channel.arm(t_max=channel.DEFAULT_T_MAX, strict=True)
    out2, info2 = _fused_combine(res, blk, inj)
    channel.stamp(out2.device)[0] = int(info2["seq"]) - 1   # a stale graph's leftover
    rstd, why = channel.try_consume(out2, T, HC, GD, EPS)
    assert rstd is None and why.startswith("device_stamp(")
    assert channel.metrics()["fused_strict_mismatches"] == 1


def test_a_tensor_that_is_not_the_combine_output_is_refused() -> None:
    res, blk, inj = _inputs()
    out, _ = _fused_combine(res, blk, inj)
    impostor = out.clone()
    rstd, why = channel.try_consume(impostor, T, HC, GD, EPS)
    assert rstd is None and why == "not_the_writer_output"
    assert channel.metrics()["fused_misses_stale"] == 1


def test_the_fallback_after_a_miss_is_bitwise_correct() -> None:
    # The whole point of the double implementation: a miss must produce the *same bytes* as a
    # hit, not merely a plausible tensor.
    res, blk, inj = _inputs()
    out, _ = _fused_combine(res, blk, inj)
    down, up, gamma, gate = _mix_weights()
    # A stale consumer: the tensor is right, but it is not the tensor the writer produced.
    stale = out + 0
    rstd, why = channel.try_consume(stale, T, HC, GD, EPS)
    assert rstd is None, why
    ref_mixed, ref_inj = mix_kernel.hc_mix(out, down, up, gamma, EPS, gate, narrow=True)
    fb_mixed, fb_inj = mix_kernel.hc_mix(stale, down, up, gamma, EPS, gate, narrow=True,
                                         rstd=rstd)
    torch.npu.synchronize()
    assert torch.equal(ref_mixed, fb_mixed) and torch.equal(ref_inj, fb_inj)
    assert mix_kernel.metrics()["stats_kernel_calls"] == 2
    assert mix_kernel.metrics()["stats_kernel_skipped"] == 0


# --------------------------------------------------------------------------- #
# fuse off == stage 1, on the device
# --------------------------------------------------------------------------- #
def test_with_the_channel_dark_the_combine_is_the_stage_1_operator() -> None:
    res, blk, inj = _inputs()
    ref = _vendor_combine()(res, blk, inj, HC)
    torch.npu.synchronize()
    _arm_stage1(with_channel=False)                     # stage 1, no channel injected
    out = kernel.serve(res, blk, inj, HC, EPS, has_gate=True)
    torch.npu.synchronize()
    assert torch.equal(ref, out)
    assert kernel.metrics()["stats_written"] == 0
    assert channel.metrics()["fused_writes"] == 0
    assert channel.peek()["t_alloc"] == 0, "a dark channel does not even allocate"
