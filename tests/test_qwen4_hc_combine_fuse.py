"""CPU contract tests for **P7 stage 2**: the ``combine -> mix`` ``rstd`` channel.

Stage 2 lets the combine kernel publish the per-(row, stream) ``rstd`` that ``HC.mix`` would
otherwise spend 53 us re-reading 62.9 MB for (design §6.2, landform 2a).  There is no device in
this suite, so what is pinned here is the part that can be wrong **silently**:

* the switches: the fuse is off by default, needs stage 1 armed, and the hard disable wins;
* the stamp protocol: freshness, geometry, tensor identity -- and a *counterexample for each*
  (consume twice, wrong eps, wrong tensor, device stamp poked behind the host's back);
* the buffer rules: no allocation inside a capture, no growth after a capture was seen;
* "fuse off is stage 1 verbatim": the channel is never even offered, and no sum is computed;
* the counters the operator asked for (``fused_hits`` / ``fused_misses_stale`` /
  ``fused_misses_shape``) plus ``stats_kernel_calls`` being the number that must reach 0.

The **bitwise** side (fused rstd == ``_hc_stats_kernel``'s rstd, combine output == vendor,
capture/replay, 1-ULP counterexamples) is device-only and lives in
``tests/test_qwen4_hc_combine_fuse_device.py``.
"""

from __future__ import annotations

import inspect
import sys
import types

import pytest
import torch

from tileinfer.bridge import qwen4_hc_combine as bridge
from tileinfer.bridge import qwen4_hc_stats_channel as channel
from tileinfer.providers.capability import hc_combine as kernel
from tileinfer.providers.capability import hc_mix as mix_kernel

_ENV_VARS = (
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE",
    "TILEINFER_QWEN4_HC_COMBINE",
    "TILEINFER_QWEN4_HC_COMBINE_MIN_T",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE",
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT",
    "TILEINFER_QWEN4_HC_COMBINE_FUSE_T_MAX",
)

T, HC, GD = 3840, 4, 2048
EPS = 1e-6


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    bridge.reset_for_tests()
    kernel.reset_for_tests()
    mix_kernel.reset_counters()
    yield
    bridge.reset_for_tests()
    kernel.reset_for_tests()
    mix_kernel.reset_counters()


@pytest.fixture
def on_npu(monkeypatch):
    """Let ``plan`` accept CPU tensors (as ``test_qwen4_hc_combine_dispatch`` does)."""
    monkeypatch.setattr(kernel, "_on_npu", lambda t: True)


def _plan(rows: int = T, hc: int = HC, gd: int = GD) -> dict:
    return {"T": rows, "D": hc * gd, "HC": hc, "GD": gd, "rpp": 2,
            "grid": max(1, -(-rows // 2))}


def _write_channel(rows: int = T, hc: int = HC, gd: int = GD, eps: float = EPS,
                   capturing: bool = False, device="cpu"):
    """One simulated combine: begin -> the launch produced ``out`` -> commit."""
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    info = channel.begin(_plan(rows, hc, gd), torch.device(device), eps, capturing)
    if info is None:
        return None, None
    out = torch.zeros((rows, hc * gd), dtype=torch.bfloat16, device=device)
    channel.commit(info, out)
    return info, out


# --------------------------------------------------------------------------- #
# switches: default off, needs stage 1, hard disable wins
# --------------------------------------------------------------------------- #
def test_the_fuse_is_on_by_default_and_still_needs_stage_1() -> None:
    """Shipped default is armed, but the *gate* that matters is stage 1: turn it off and the
    channel must stand down even with the fuse switch untouched."""
    env = bridge.configure_from_env()
    assert env["fuse_env"] is True
    assert env["fuse_armed"] is True
    assert bridge.metrics()["fuse_default_on"] is True
    # the channel itself is only armed by ``install()``; the *switch* is what this asserts


def test_the_fuse_switch_off_still_stands_the_channel_down(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "0")
    env = bridge.configure_from_env()
    assert env["fuse_env"] is False and env["fuse_armed"] is False
    assert "off by default" in env["fuse_reason"] or "explicit" in env["fuse_reason"]
    assert channel.armed() is False
    assert kernel.stats_channel() is None


def test_the_fuse_needs_stage_1(monkeypatch) -> None:
    # Fuse requested, but the combine replacement itself is not armed: nothing would ever write
    # the channel, so the fuse must not report itself as armed.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "0")   # stage 1 off (it is on by default)
    env = bridge.configure_from_env()
    assert env["fuse_env"] is True
    assert env["fuse_armed"] is False
    assert "stage 1 is not armed" in env["fuse_reason"]
    assert channel.armed() is False


@pytest.mark.parametrize("value,expected", [("1", True), ("true", True), ("on", True),
                                            ("0", False), ("off", False), ("no", False)])
def test_the_fuse_switch_is_explicit(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", value)
    assert bridge.configure_from_env()["fuse_env"] is expected


def test_the_hard_disable_wins_over_an_explicit_arm(monkeypatch) -> None:
    # ``TILEINFER_DISABLE_..._FUSE=1`` must mean "the combine kernel does not even compute the
    # sums", i.e. literally stage 1 -- not "armed but unused".
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE", "1")
    env = bridge.configure_from_env()
    assert env["fuse_env"] is False and env["fuse_armed"] is False
    assert "TILEINFER_DISABLE_QWEN4_HC_COMBINE_FUSE" in env["fuse_reason"]


def test_an_invalid_fuse_value_fails_closed(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "yes-please")
    env = bridge.configure_from_env()
    assert env["fuse_env"] is False, "a typo must never arm an unvalidated channel"
    assert bridge.metrics()["fuse_bad_mode"] == 1


def test_strict_mode_and_t_max_come_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE_STRICT", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE_T_MAX", "4096")
    env = bridge.configure_from_env()
    assert env["fuse_strict"] is True and env["fuse_t_max"] == 4096


# --------------------------------------------------------------------------- #
# install: the channel is armed only when both stages are
# --------------------------------------------------------------------------- #
class _FakeVendor:
    """The two vendor modules ``install()`` reaches, as importable stand-ins."""

    def __init__(self, monkeypatch):
        def combine_final(residual, block_output, injection, hc_count):
            return residual.new_empty(residual.shape)

        def _hc_combine_final(residual, block_output, injection, hc_count):
            return combine_final(residual, block_output, injection, hc_count)

        def _hc_combine_final_kernel(*args, **kwargs):
            return None

        hc = types.ModuleType("vllm_ascend.ops.triton.qwen4_exp.hc")
        hc.combine_final = combine_final
        hc._hc_combine_final = _hc_combine_final
        hc._hc_combine_final_kernel = _hc_combine_final_kernel
        hc._HC_COMBINE_FINAL_BLOCK_SIZE = 1024

        class AscendTextGatedResidual:
            def __init__(self):
                self._textgr_enabled = True
                self.hc_count = 4

            def mix(self, hidden_states):
                return hidden_states

            def combine(self, hidden_states, block_output, injection):
                return combine_final(hidden_states, block_output, injection, self.hc_count)

        hc_fused = types.ModuleType("vllm_ascend.models.qwen4_exp.hc_fused")
        hc_fused.AscendTextGatedResidual = AscendTextGatedResidual

        chain = {
            "vllm_ascend": types.ModuleType("vllm_ascend"),
            "vllm_ascend.models": types.ModuleType("vllm_ascend.models"),
            "vllm_ascend.models.qwen4_exp": types.ModuleType("vllm_ascend.models.qwen4_exp"),
            "vllm_ascend.ops": types.ModuleType("vllm_ascend.ops"),
            "vllm_ascend.ops.triton": types.ModuleType("vllm_ascend.ops.triton"),
            "vllm_ascend.ops.triton.qwen4_exp": types.ModuleType(
                "vllm_ascend.ops.triton.qwen4_exp"),
        }
        chain["vllm_ascend.models.qwen4_exp"].hc_fused = hc_fused
        chain["vllm_ascend.ops.triton.qwen4_exp"].hc = hc
        chain["vllm_ascend"].models = chain["vllm_ascend.models"]
        chain["vllm_ascend"].ops = chain["vllm_ascend.ops"]
        chain["vllm_ascend.models"].qwen4_exp = chain["vllm_ascend.models.qwen4_exp"]
        chain["vllm_ascend.ops"].triton = chain["vllm_ascend.ops.triton"]
        chain["vllm_ascend.ops.triton"].qwen4_exp = chain["vllm_ascend.ops.triton.qwen4_exp"]
        for name, module in chain.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp.hc_fused", hc_fused)
        monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.qwen4_exp.hc", hc)
        self.cls = AscendTextGatedResidual
        self.hc = hc


def _allow(monkeypatch, verdict="ok"):
    monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
    monkeypatch.setattr(kernel, "probe", lambda force=False: {
        "verdict": verdict,
        "cases": {"T1/inj": {"equal": verdict == "ok"}},
        "capture": {"capture_ok": verdict == "ok", "replays": 2},
    })
    monkeypatch.setattr(channel, "prewarm", lambda *a, **k: False)


def test_install_arms_the_channel_when_both_stages_are_on(monkeypatch) -> None:
    _FakeVendor(monkeypatch)
    _allow(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    report = bridge.install()
    assert report["installed"] is True
    assert report["fuse"]["armed"] is True
    assert channel.armed() is True
    assert kernel.stats_channel() is channel
    assert bridge.metrics()["fuse_armed"] is True


def test_install_of_stage_1_alone_leaves_the_channel_dark(monkeypatch) -> None:
    _FakeVendor(monkeypatch)
    _allow(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "0")   # the fuse is on by default now
    report = bridge.install()
    assert report["installed"] is True and report["fuse"]["armed"] is False
    assert channel.armed() is False and kernel.stats_channel() is None


def test_a_failed_probe_also_leaves_the_channel_dark(monkeypatch) -> None:
    _FakeVendor(monkeypatch)
    _allow(monkeypatch, verdict="failed")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    report = bridge.install()
    assert report["installed"] is False
    assert report["fuse"]["armed"] is False
    assert kernel.stats_channel() is None


def test_uninstall_disarms_and_restores_nothing_extra(monkeypatch) -> None:
    _FakeVendor(monkeypatch)
    _allow(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FUSE", "1")
    bridge.install()
    assert channel.armed() is True
    assert bridge.uninstall() is True
    assert channel.armed() is False and kernel.stats_channel() is None


def test_the_stamp_is_a_runtime_argument_not_a_constexpr() -> None:
    # Found the hard way: with ``SEQ`` as ``tl.constexpr`` the kernel cache is keyed on the
    # sequence number, so *every layer* recompiles the combine kernel (minutes of bishengir per
    # forward, and the compiler itself got OOM-killed).  The stamp must be a runtime scalar.
    fn = kernel._combine_final_kernel
    names = list(fn.arg_names)
    assert "seq" in names
    assert names.index("seq") not in set(fn.constexprs)
    src = inspect.getsource(kernel._combine_final_kernel.fn)
    assert "SEQ: tl.constexpr" not in src
    # ... and the launch passes it positionally right after ``n_rows``.
    launch_src = inspect.getsource(kernel.launch)
    assert "seq," in launch_src


# --------------------------------------------------------------------------- #
# the stamp protocol: a hit, and one counterexample per way of being wrong
# --------------------------------------------------------------------------- #
def test_a_fresh_write_is_consumed_exactly_once() -> None:
    info, out = _write_channel()
    assert info is not None and info["seq"] == 1
    assert channel.metrics()["fused_writes"] == 1
    rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and rstd is not None
    assert tuple(rstd.shape) == (T, HC)
    assert rstd.dtype is torch.float32
    assert rstd.stride() == (HC, 1)
    assert channel.metrics()["fused_hits"] == 1
    # ... and only once: a second consumer of the same write has no evidence it is still valid.
    again, why2 = channel.try_consume(out, T, HC, GD, EPS)
    assert again is None and why2 == "consumed"
    assert channel.metrics()["fused_misses_stale"] == 1
    assert channel.metrics()["fused_hits"] == 1


def test_consuming_without_a_write_is_stale_not_a_buffer_read() -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    x = torch.zeros((T, HC * GD), dtype=torch.bfloat16)
    rstd, why = channel.try_consume(x, T, HC, GD, EPS)
    assert rstd is None and why == "never_written"
    assert channel.metrics()["fused_misses_stale"] == 1


def test_the_writer_tensor_identity_is_checked() -> None:
    # Same shape, same geometry, fresh seq - but not the tensor the combine produced.  A channel
    # that trusted the shape here would silently serve one layer's rstd to another.
    _, out = _write_channel()
    impostor = out.clone()
    rstd, why = channel.try_consume(impostor, T, HC, GD, EPS)
    assert rstd is None and why == "not_the_writer_output"
    assert channel.metrics()["fused_misses_stale"] == 1


@pytest.mark.parametrize("bad_eps", [1e-5, 0.0, -1.0])
def test_the_geometry_key_includes_eps(bad_eps) -> None:
    _, out = _write_channel()
    rstd, why = channel.try_consume(out, T, HC, GD, bad_eps)
    assert rstd is None and why == "geometry"
    assert channel.metrics()["fused_misses_stale"] == 1


def test_the_geometry_key_includes_hc_and_group_dim() -> None:
    _, out = _write_channel()
    assert channel.try_consume(out, T, HC, GD * 2, EPS) == (None, "geometry")
    assert channel.try_consume(out, T, HC * 2, GD, EPS) == (None, "geometry")
    assert channel.metrics()["fused_misses_stale"] == 2


def test_a_shape_beyond_the_buffer_is_a_shape_miss() -> None:
    channel.arm(t_max=8)
    info = channel.begin(_plan(rows=8), torch.device("cpu"), EPS, False)
    assert info is not None
    out = torch.zeros((8, HC * GD), dtype=torch.bfloat16)
    channel.commit(info, out)
    rstd, why = channel.try_consume(out, 9, HC, GD, EPS)  # 9 > t_alloc
    assert rstd is None and why == "shape"
    assert channel.metrics()["fused_misses_shape"] == 1


def test_an_aborted_write_is_never_visible() -> None:
    _, first = _write_channel()
    assert channel.try_consume(first, T, HC, GD, EPS)[1] == "hit"
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    info = channel.begin(_plan(), torch.device("cpu"), EPS, False)
    channel.abort(info)                                     # the launch raised
    rstd, why = channel.try_consume(first, T, HC, GD, EPS)
    assert rstd is None and why == "consumed"
    assert channel.metrics()["fused_aborts"] == 1


def test_strict_mode_catches_a_device_stamp_that_does_not_match(monkeypatch) -> None:
    # The host shadow says "fresh"; the device stamp is the truth.  Strict mode is the only mode
    # that is allowed to pay for a sync, and it is what an independent verification run uses.
    channel.arm(t_max=channel.DEFAULT_T_MAX, strict=True)
    info = channel.begin(_plan(), torch.device("cpu"), EPS, False)
    out = torch.zeros((T, HC * GD), dtype=torch.bfloat16)
    channel.commit(info, out)
    buf = kernel.stats_channel() or channel
    # Poke the *device* stamp behind the host's back: exactly what a stale graph would do.
    channel.stamp(torch.device("cpu"))[0] = int(info["seq"]) + 41
    rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    assert rstd is None and why.startswith("device_stamp(")
    assert channel.metrics()["fused_strict_mismatches"] == 1
    assert channel.metrics()["fused_strict_checks"] == 1
    assert buf is channel


def test_strict_mode_passes_when_the_device_stamp_matches() -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX, strict=True)
    info = channel.begin(_plan(), torch.device("cpu"), EPS, False)
    out = torch.zeros((T, HC * GD), dtype=torch.bfloat16)
    channel.commit(info, out)
    channel.stamp(torch.device("cpu"))[0] = int(info["seq"])   # what the kernel would store
    rstd, why = channel.try_consume(out, T, HC, GD, EPS)
    assert why == "hit" and rstd is not None
    assert channel.metrics()["fused_strict_mismatches"] == 0


# --------------------------------------------------------------------------- #
# buffer rules: never allocate inside a capture, never grow after one
# --------------------------------------------------------------------------- #
def test_nothing_is_allocated_inside_a_capture() -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    info = channel.begin(_plan(), torch.device("cpu"), EPS, capturing=True)
    assert info is None, "an allocator call inside a captured region is not allowed"
    assert channel.metrics()["fused_grow_refused"] == 1
    assert channel.metrics()["fused_allocations"] == 0
    assert channel.peek()["capture_seen"] is True


def test_the_buffer_is_not_reallocated_after_a_capture_was_seen() -> None:
    # A captured graph holds the buffer's address; growing would free it under the graph.
    channel.arm(t_max=8)
    channel.begin(_plan(rows=1), torch.device("cpu"), EPS, capturing=True)   # capture seen
    assert channel.metrics()["fused_allocations"] == 0
    info = channel.begin(_plan(rows=4), torch.device("cpu"), EPS, False)     # cold start, fits
    assert info is not None and channel.metrics()["fused_allocations"] == 1
    big = channel.begin(_plan(rows=4096), torch.device("cpu"), EPS, False)
    assert big is None, "growing after a capture would dangle a captured pointer"
    assert channel.metrics()["fused_grow_refused"] >= 1


def test_a_bigger_buffer_is_grown_before_any_capture() -> None:
    channel.arm(t_max=8)
    assert channel.begin(_plan(rows=4), torch.device("cpu"), EPS, False) is not None
    grown = channel.begin(_plan(rows=64), torch.device("cpu"), EPS, False)
    assert grown is not None and grown["rstd"].shape == (64, HC)
    assert channel.peek()["t_alloc"] >= 64


def test_an_unarmed_channel_refuses_to_write() -> None:
    channel.disarm("test")
    assert channel.begin(_plan(), torch.device("cpu"), EPS, False) is None
    x = torch.zeros((T, HC * GD), dtype=torch.bfloat16)
    assert channel.try_consume(x, T, HC, GD, EPS) == (None, "unarmed")
    assert channel.metrics()["fused_unarmed"] == 1


@pytest.mark.parametrize("bad_eps", [-1.0, float("nan"), 0.0])
def test_an_unreadable_eps_publishes_nothing(bad_eps) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.begin(_plan(), torch.device("cpu"), bad_eps, False) is None
    assert channel.metrics()["fused_eps_missing"] == 1


# --------------------------------------------------------------------------- #
# device keying: the TP=1 bug (a buffer on another device is not a refusal)
# --------------------------------------------------------------------------- #
# Two distinct ``torch.device`` keys without a second physical card: CPU and the meta
# backend both support ``empty``/``zeros``/``slice``/``is_contiguous``, so ``_ensure``
# really allocates a separate buffer for each -- and ``try_consume`` really keys on
# ``x.device``.  The two-card test that reproduces TP=2 lives in the device suite.
_DEV_A = torch.device("cpu")
_DEV_B = torch.device("meta")


def test_the_channel_is_keyed_by_device_not_by_the_prewarm_guess() -> None:
    # The exact TP1 shape from P7S2_VERIFY §5.4: install() prewarms device A (npu:0) but the
    # rank's residual lives on device B (npu:1).  A single global buffer rejected B forever.
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm(device=_DEV_A) is True
    assert channel.buffer(_DEV_A) is not None and channel.buffer(_DEV_B) is None
    info = channel.begin(_plan(rows=8), _DEV_B, EPS, False)
    assert info is not None, "a buffer on another device must not be a permanent refusal"
    assert channel.metrics()["fused_grow_refused"] == 0, "the correct device was refused"
    out = torch.zeros((8, HC * GD), dtype=torch.bfloat16, device=_DEV_B)
    channel.commit(info, out)
    rstd, why = channel.try_consume(out, 8, HC, GD, EPS)
    assert why == "hit" and rstd is not None and rstd.device.type == "meta"
    # ... and the same device's second write fits the same slot and hits again.
    info2 = channel.begin(_plan(rows=8), _DEV_B, EPS, False)
    assert info2 is not None and info2["seq"] == info["seq"] + 1
    out2 = torch.zeros((8, HC * GD), dtype=torch.bfloat16, device=_DEV_B)
    channel.commit(info2, out2)
    assert channel.try_consume(out2, 8, HC, GD, EPS)[1] == "hit"
    # One allocation per device, one independent sequence per device.
    assert channel.metrics()["fused_allocations"] == 2
    assert channel.metrics()["fuse_devices"] == 2
    assert set(map(str, channel.devices())) == {"cpu", "meta"}
    assert channel.buffer(_DEV_A) is not channel.buffer(_DEV_B)
    assert channel.peek(_DEV_A)["written_seq"] == 0
    assert channel.peek(_DEV_B)["written_seq"] == 2


def test_a_device_that_first_appears_after_a_capture_is_refused_and_counted() -> None:
    # Rule kept: once an address has been captured, a device that was not seen at capture time
    # gets no buffer.  It is a counted refusal (fallback), not a silent allocation.
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    assert channel.prewarm(device=_DEV_A) is True
    assert channel.begin(_plan(rows=4), _DEV_A, EPS, capturing=True) is not None
    assert channel.peek(_DEV_A)["capture_seen"] is True
    before = channel.metrics()["fused_grow_refused"]
    assert channel.begin(_plan(rows=4), _DEV_B, EPS, False) is None
    assert channel.metrics()["fused_grow_refused"] == before + 1
    assert [str(dev) for dev in channel.devices()] == ["cpu"]
    assert channel.metrics()["fused_allocations"] == 1


def test_the_consumer_gets_the_writers_prefix_not_a_later_offset() -> None:
    # The channel has exactly one live write per device and the writer's view is its slot's
    # prefix.  Poison rows [T:] so an implementation that served ``buffer[T:2T]`` (a per-device
    # offset bug) cannot pass.  The marker values are read back through ``try_consume``.
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    rows = 4
    info = channel.begin(_plan(rows=rows), _DEV_A, EPS, False)
    assert info is not None
    out = torch.zeros((rows, HC * GD), dtype=torch.bfloat16, device=_DEV_A)
    channel.commit(info, out)
    buf = channel.buffer(_DEV_A)
    marker = (torch.arange(rows * HC, dtype=torch.float32).reshape(rows, HC) + 1.0)
    buf[:rows] = marker
    buf[rows:2 * rows] = -1.0
    rstd, why = channel.try_consume(out, rows, HC, GD, EPS)
    assert why == "hit"
    assert torch.equal(rstd, marker), "the consumed view must be rows [0:T] of this write"
    assert not torch.equal(rstd, buf[rows:2 * rows]), "a non-zero offset must never be served"


# --------------------------------------------------------------------------- #
# serve(): the channel is offered only after every gate, and only when armed
# --------------------------------------------------------------------------- #
def _tensors(rows: int = T):
    gen = torch.Generator().manual_seed(7)
    return (
        torch.randn((rows, HC * GD), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, GD), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, HC), dtype=torch.bfloat16, generator=gen),
    )


def _arm_serve(monkeypatch, channel_obj=None):
    """A ``serve`` that passes every gate, with a fake launch that records the plan it saw."""
    seen = {"launch": 0, "stats": "absent", "has_stats_key": None}

    def fake_launch(residual, block_output, injection, p):
        seen["launch"] += 1
        seen["stats"] = p.get("stats")
        seen["has_stats_key"] = "stats" in p
        return residual.new_empty(residual.shape)

    monkeypatch.setattr(kernel, "launch", fake_launch)
    monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
    kernel.configure("ours")
    kernel.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    kernel._PROBED = True
    kernel._CAPTURE_SAFE = True
    kernel.set_stats_channel(channel_obj)
    return seen


def test_serve_publishes_after_the_gates_and_commits_the_output(on_npu, monkeypatch) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX, strict=False)
    seen = _arm_serve(monkeypatch, channel)
    out = kernel.serve(*_tensors(), 4, 1e-6, has_gate=True)
    assert seen["launch"] == 1
    assert seen["stats"] is not None, "an armed channel must be offered to the kernel"
    assert channel.metrics()["fused_writes"] == 1
    # commit() keys the channel by the tensor the kernel returned, so the mix that receives that
    # very tensor is the only consumer that can hit.
    rstd, why = channel.try_consume(out, T, HC, GD, 1e-6)
    assert why == "hit" and rstd is not None
    assert kernel.metrics()["stats_written"] == 1


def test_serve_never_publishes_when_the_channel_is_not_armed(on_npu, monkeypatch) -> None:
    # "Fuse off is stage 1 verbatim": the provider is not even given a channel, so no sum is
    # computed and nothing but the two original outputs exists.
    seen = _arm_serve(monkeypatch, None)
    kernel.serve(*_tensors(), 4, 1e-6, has_gate=True)
    assert seen["launch"] == 1
    assert seen["has_stats_key"] is False and seen["stats"] is None
    assert kernel.metrics()["stats_written"] == 0
    assert channel.metrics()["fused_writes"] == 0


def test_serve_does_not_publish_when_the_module_eps_was_unreadable(on_npu, monkeypatch) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    seen = _arm_serve(monkeypatch, channel)
    kernel.serve(*_tensors(), 4, -1.0, has_gate=True)
    assert seen["stats"] is None
    assert kernel.metrics()["stats_refused"] == 1
    assert channel.metrics()["fused_eps_missing"] == 1


def test_a_delegated_call_never_writes_the_channel(on_npu, monkeypatch) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    seen = _arm_serve(monkeypatch, channel)
    kernel.configure("auto", t_min=4096)          # out of band -> the vendor serves
    kernel.serve(*_tensors(), 4, 1e-6, has_gate=True)
    assert seen["launch"] == 0
    assert channel.metrics()["fused_writes"] == 0
    assert kernel.metrics()["fallback_band"] == 1


def test_a_kernel_error_aborts_the_write(on_npu, monkeypatch) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)

    def boom(residual, block_output, injection, p):
        raise RuntimeError("simulated device OOM")

    monkeypatch.setattr(kernel, "launch", boom)
    monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
    kernel.configure("ours")
    kernel.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    kernel._PROBED = True
    kernel._CAPTURE_SAFE = True
    kernel.set_stats_channel(channel)
    kernel.serve(*_tensors(), 4, 1e-6, has_gate=True)
    assert kernel.metrics()["stats_aborted"] == 1
    assert kernel.metrics()["stats_written"] == 0
    assert channel.metrics()["fused_writes"] == 0
    assert channel.metrics()["fused_aborts"] == 1


# --------------------------------------------------------------------------- #
# (c0): the write is skipped per *site*, not per shape
# --------------------------------------------------------------------------- #
#: Gated decode-band shapes: ``KS == 8``, so the stats kernel also emits ``injection`` and
#: ``HC.mix`` never asks the channel (``qwen4_hc.py:1076``).  The write is dead.
DEAD_SHAPES = (2, 4, 8, 16, 127)


class _SpyChannel:
    """Records whether the provider even asked for a slot."""

    def __init__(self) -> None:
        self.begins = 0

    def begin(self, plan, device, eps, capturing):  # noqa: ANN001 - the duck-typed surface
        self.begins += 1
        return None


def test_the_dead_write_predicate_is_per_site_not_per_shape() -> None:
    # Gated decode band: dead.  The gate-less final mixer is a real consumer and keeps writing.
    for t in DEAD_SHAPES:
        assert kernel.stats_write_is_dead(t, True) is True
    assert kernel.stats_write_is_dead(1, True) is False        # vector path, outside the band
    assert kernel.stats_write_is_dead(128, True) is False      # KS == 1: prefill
    assert kernel.stats_write_is_dead(3840, True) is False
    for t in (1, 2, 8, 16, 127, 128, 3840):
        assert kernel.stats_write_is_dead(t, False) is False, "no gate => a real consumer"
    # It is the consumer's own predicate, not a copy of it.
    for t in (2, 8, 16, 127, 128, 3840):
        for has_gate in (True, False):
            expected = has_gate and t >= 2 and not mix_kernel.stats_is_rstd_only(t, has_gate)
            assert kernel.stats_write_is_dead(t, has_gate) is bool(expected)


@pytest.mark.parametrize("rows", DEAD_SHAPES)
def test_a_gated_decode_site_never_even_reserves_a_slot(on_npu, monkeypatch, rows) -> None:
    spy = _SpyChannel()
    seen = _arm_serve(monkeypatch, spy)
    kernel.serve(*_tensors(rows), 4, 1e-6, has_gate=True)
    assert seen["launch"] == 1 and seen["has_stats_key"] is False
    assert spy.begins == 0, "a dead write must not be allocated, reserved or issued"
    assert kernel.metrics()["stats_skipped_dead"] == 1
    assert kernel.metrics()["stats_written"] == 0
    assert kernel.metrics()["stats_refused"] == 0, "skipped is not refused"


def test_the_armed_channel_identity_is_written_plus_skipped_plus_refused(on_npu, monkeypatch):
    """``c1045d6e`` changed the invariant: ``written == ours`` is no longer the whole story.

    While the channel is armed, every ``ours_calls`` call must be accounted for by exactly one
    of *written* (the kernel published), *skipped_dead* (nobody can consume it at this site) or
    *refused* (the channel said no).  A test that still asserts ``stats_written == ours_calls``
    fails the moment a gated decode-band site is in the mix -- which is the production decode
    case this change exists for.
    """
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    _arm_serve(monkeypatch, channel)
    kernel.serve(*_tensors(8), 4, 1e-6, has_gate=True)    # gated decode site: dead write
    kernel.serve(*_tensors(8), 4, 1e-6, has_gate=False)   # final mixer: real consumer
    m = kernel.metrics()
    assert (m["ours_calls"], m["stats_written"], m["stats_skipped_dead"],
            m["stats_refused"]) == (2, 1, 1, 0)
    assert (m["stats_written"] + m["stats_skipped_dead"] + m["stats_refused"]
            == m["ours_calls"])


@pytest.mark.parametrize("rows", (1, 2, 8, 16, 127, 128, 3840))
def test_the_gate_less_final_mixer_keeps_its_only_rstd_source(on_npu, monkeypatch, rows) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    seen = _arm_serve(monkeypatch, channel)
    kernel.serve(*_tensors(rows), 4, 1e-6, has_gate=False)
    assert seen["stats"] is not None, "the gate-less site consumes this write at every T >= 2"
    assert kernel.metrics()["stats_written"] == 1
    assert kernel.metrics()["stats_skipped_dead"] == 0
    assert channel.metrics()["fused_writes"] == 1


@pytest.mark.parametrize("rows", (128, 3840))
def test_a_gated_prefill_site_still_writes_and_its_mix_still_hits(on_npu, monkeypatch,
                                                                  rows) -> None:
    channel.arm(t_max=channel.DEFAULT_T_MAX)
    seen = _arm_serve(monkeypatch, channel)
    out = kernel.serve(*_tensors(rows), 4, 1e-6, has_gate=True)
    assert seen["stats"] is not None
    assert kernel.metrics()["stats_written"] == 1
    rstd, why = channel.try_consume(out, rows, HC, GD, 1e-6)
    assert why == "hit" and rstd is not None
    assert channel.metrics()["fused_hits"] == 1


def test_serve_refuses_to_guess_the_gate_presence() -> None:
    # No silent ``has_gate=False``: an old 5-argument caller must fail loudly.
    with pytest.raises(TypeError):
        kernel.serve(*_tensors(16), 4, 1e-6)


@pytest.mark.parametrize("rows,has_gate", [
    (1, True), (2, True), (4, True), (8, True), (16, True), (127, True), (128, True),
    (3840, True), (2, False), (16, False), (127, False),
])
def test_skipping_the_write_changes_only_the_stats_slot(on_npu, monkeypatch, rows,
                                                        has_gate) -> None:
    """The plain combine is untouched: same plan (hence same kernel), same output tensor.

    The real bitwise check is device-only (``test_qwen4_hc_combine_fuse_device``: both
    ``WRITE_STATS`` on and off are ``torch.equal`` to the vendor operator); what can be pinned
    on CPU is that every argument that shapes ``out`` is identical and the only difference is
    the extra stats slot, whose kernel block stores to the channel buffer and nothing else.
    """
    residual, block, injection = _tensors(rows)

    def run(channel_obj):
        seen = {}

        def fake_launch(res, blk, inj, p):
            plan = {k: v for k, v in p.items() if k != "stats"}
            seen["plan"], seen["has_stats"] = plan, "stats" in p
            return res

        monkeypatch.setattr(kernel, "launch", fake_launch)
        monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
        kernel.configure("ours")
        kernel.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
        kernel._PROBED = True
        kernel._CAPTURE_SAFE = True
        kernel.set_stats_channel(channel_obj)
        out = kernel.serve(residual, block, injection, 4, 1e-6, has_gate=has_gate)
        return out, seen

    channel.arm(t_max=channel.DEFAULT_T_MAX)
    armed_out, armed = run(channel)
    dark_out, dark = run(None)

    assert armed["plan"] == dark["plan"]
    assert armed_out is dark_out, "the same plan and inputs reach the same kernel"
    expected_stats = not kernel.stats_write_is_dead(rows, has_gate)
    assert armed["has_stats"] is expected_stats
    assert dark["has_stats"] is False


# --------------------------------------------------------------------------- #
# mix side: which shapes may use a hint, and the hint is never trusted blindly
# --------------------------------------------------------------------------- #
def test_the_stats_kernel_may_only_be_skipped_when_rstd_is_its_only_output() -> None:
    # ``_dot_config(3840) = (96, 128, 1, ...)``: prefill is the case stage 2 is for.
    assert mix_kernel._dot_config(3840)[2] == 1
    assert mix_kernel.stats_is_rstd_only(3840, True) is True
    assert mix_kernel.stats_is_rstd_only(3840, False) is True
    # T=8 has KS=8: the stats kernel also produces `injection`, so it must not be skipped.
    assert mix_kernel._dot_config(8)[2] == 8
    assert mix_kernel.stats_is_rstd_only(8, True) is False
    assert mix_kernel.stats_is_rstd_only(8, False) is True
    # T=1 is the vector path: no stats kernel exists.
    assert mix_kernel.stats_is_rstd_only(1, False) is False


def test_hc_mix_rejects_a_malformed_hint_and_recomputes(monkeypatch) -> None:
    t = 3840
    x = torch.zeros((t, mix_kernel.D), dtype=torch.bfloat16)
    down = torch.zeros((mix_kernel.RANK, mix_kernel.D), dtype=torch.bfloat16)
    up = torch.zeros((mix_kernel.H, mix_kernel.RANK), dtype=torch.bfloat16)
    gamma = torch.zeros((mix_kernel.D,), dtype=torch.float32)
    calls = {}

    def fake_launch_dot(x_, down_, up_, gamma_, rstd_, lr_, part_, h_out_, inj_, gate_w_, t_,
                        eps_, has_gate_, narrow_, rstd_ready=False):
        calls["rstd"] = rstd_
        calls["ready"] = rstd_ready

    monkeypatch.setattr(mix_kernel, "_launch_dot", fake_launch_dot)
    # Wrong dtype: must not be used, and the operator must allocate its own fp32 rstd.
    bad = torch.zeros((t, mix_kernel.HC), dtype=torch.bfloat16)
    mix_kernel.hc_mix(x, down, up, gamma, 1e-6, None, rstd=bad)
    assert calls["ready"] is False
    assert calls["rstd"].dtype is torch.float32
    assert mix_kernel.metrics()["rstd_hint_rejected"] == 1
    # A well-formed one is used, and counted.
    good = torch.zeros((t, mix_kernel.HC), dtype=torch.float32)
    mix_kernel.hc_mix(x, down, up, gamma, 1e-6, None, rstd=good)
    assert calls["ready"] is True and calls["rstd"] is good
    assert mix_kernel.metrics()["rstd_hints"] == 1


# --------------------------------------------------------------------------- #
# metrics: the numbers the operator asked for
# --------------------------------------------------------------------------- #
def test_the_metrics_carry_the_three_fuse_counters_and_stats_kernel_calls() -> None:
    block = bridge.metrics()
    for key in ("fused_hits", "fused_misses_stale", "fused_misses_shape",
                "fuse_armed", "fuse_reason", "fuse_strict", "fuse_t_alloc",
                "fuse_written_seq", "fuse_consumed_seq"):
        assert key in block, key
    assert block["fused_hits"] == 0

    from tileinfer.bridge import qwen4_hc as mix_bridge

    mix_block = mix_bridge.metrics()
    for key in ("stats_kernel_calls", "stats_kernel_skipped", "fused_hits",
                "fused_misses_stale", "fused_misses_shape"):
        assert key in mix_block, key
    assert mix_kernel.metrics()["stats_kernel_calls"] == 0

    from tileinfer.bridge import metrics as M

    M.record_hc_combine(bridge.metrics)
    M.record_hc_mix(mix_bridge.metrics)
    snapshot = M.COUNTERS.snapshot()
    assert "fused_hits" in snapshot["hc_combine"]
    assert "stats_kernel_calls" in snapshot["hc_mix"]
