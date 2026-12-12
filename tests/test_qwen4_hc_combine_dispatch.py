"""CPU-only contract tests for the Qwen4 ``HC.combine`` replacement (P7, capability 14).

No device, no vLLM: these pin the *dispatch* contract and the fail-closed rules, not the numerics.
The numerics live in ``.work/qwen4/design/P7_IMPL.md`` (``torch.equal`` on 31.4M elements) and in
the install-time probe this module gates everything on.

What each group is for:

* **switches** -- the default is off, an unknown value fails closed to the vendor, and
  ``TILEINFER_DISABLE_QWEN4_HC_COMBINE`` wins over an explicit opt-in;
* **band** -- ``t >= T_MIN`` with ``T_MIN = 1`` (decode does not lose), env-overridable;
* **shape gate** -- every shape the kernel cannot serve delegates instead of raising;
* **serve** -- each ``fallback_*`` counter is reachable and each one calls the vendor exactly once;
* **probe / install** -- a probe mismatch patches **nothing**, a passing probe patches both points,
  and the trace surface stays one opaque op call with no I/O;
* **declaration** -- capability 14 has a vendor baseline, a candidate, a hook and a metrics block.
"""

from __future__ import annotations

import inspect
import sys
import types

import pytest
import torch

from tileinfer.bridge import qwen4_hc_combine as bridge
from tileinfer.contracts.capabilities import CAPABILITIES, Capability
from tileinfer.providers.capability import hc_combine as kernel

_ENV_VARS = (
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE",
    "TILEINFER_QWEN4_HC_COMBINE",
    "TILEINFER_QWEN4_HC_COMBINE_MIN_T",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    bridge.reset_for_tests()
    kernel.reset_for_tests()
    yield
    bridge.reset_for_tests()
    kernel.reset_for_tests()


@pytest.fixture
def on_npu(monkeypatch):
    """Let ``plan`` accept CPU tensors so the *shape* branch is testable without a card."""
    monkeypatch.setattr(kernel, "_on_npu", lambda t: True)


class _VendorSpy:
    """Stand-in for ``hc.combine_final``: counts calls, returns a recognisable tensor."""

    def __init__(self):
        self.calls = 0
        self.args = None

    def __call__(self, residual, block_output, injection, hc_count):
        self.calls += 1
        self.args = (residual, block_output, injection, int(hc_count))
        out = residual.new_empty(residual.shape)
        out.fill_(7.0)
        return out


class _SpyOriginal:
    """Stand-in for the saved vendor **method**."""

    def __init__(self):
        self.calls = 0
        self.sentinel = object()

    def __call__(self, module, hidden_states, block_output, injection):
        self.calls += 1
        return self.sentinel


def _tensors(rows: int = 3840, dim: int = 8192, hc: int = 4, inj: bool = True):
    residual = torch.zeros((rows, dim), dtype=torch.bfloat16)
    block = torch.zeros((rows, dim // hc), dtype=torch.bfloat16)
    injection = torch.zeros((rows, hc), dtype=torch.bfloat16) if inj else None
    return residual, block, injection


def _arm(monkeypatch, *, mode="auto", t_min=1, probe_ok=True, capturing=False, launch=None,
         probed=True):
    """Arm the provider for a serve() test: device seam, vendor, probe and capture verdict."""
    monkeypatch.setattr(kernel, "_on_npu", lambda t: True)
    kernel.configure(mode, t_min=t_min, t_max=None)
    vendor = _VendorSpy()
    kernel.set_vendor(vendor)
    seen = {"probe": 0}

    def fake_probe(force=False):
        seen["probe"] += 1
        return {"verdict": "ok" if probe_ok else "failed", "cases": {}}

    monkeypatch.setattr(kernel, "probe", fake_probe)
    monkeypatch.setattr(kernel, "_is_capturing", lambda: capturing)
    kernel._PROBED = bool(probed)
    kernel._CAPTURE_SAFE = bool(probed)
    if launch is not None:
        monkeypatch.setattr(kernel, "launch", launch)
    return vendor, seen


# --------------------------------------------------------------------------- #
# switches: default off, explicit opt-in, unknown value = vendor
# --------------------------------------------------------------------------- #
def test_the_default_arms_it_and_install_still_fails_closed_without_a_device(monkeypatch) -> None:
    """The shipped default is ``auto``; what must not change is that a box that cannot probe
    patches nothing (``_ORIG_METHOD`` stays ``None``, both patch points untouched)."""
    assert bridge._DEFAULT_ON is True
    env = bridge.configure_from_env()
    assert env["mode"] == "auto" and env["enabled"] is True
    assert bridge.enabled() is True
    assert kernel.in_band(3840) is True

    # Force the *provider* gate shut instead of relying on the box: this suite can run on a
    # machine whose cards are free, in which case ``install()`` really patches the vendor class
    # and that process-global change would leak into every later test in the file.
    monkeypatch.setattr(kernel, "available", lambda: (False, "no device (test)"))
    report = bridge.install()
    assert report["mode"] == "auto"
    assert report["installed"] is False
    assert "no device (test)" in report["reason"]
    assert bridge._ORIG_METHOD is None and bridge._TARGET_CLS is None


def test_the_switch_off_reports_vendor_and_touches_nothing(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "0")
    env = bridge.configure_from_env()
    assert env["mode"] == "vendor" and env["enabled"] is False
    report = bridge.install()
    assert report["installed"] is False
    assert str(bridge._ENV) in report["reason"]
    assert bridge._ORIG_METHOD is None and bridge._TARGET_CLS is None


def test_explicit_opt_in_turns_the_replacement_on(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    env = bridge.configure_from_env()
    assert env["mode"] == "auto" and env["enabled"] is True
    assert bridge.enabled() is True
    assert bridge.metrics()["default_on"] is True


@pytest.mark.parametrize("value", ["0", "false", "no", "off", "FALSE"])
def test_explicit_off_spellings(monkeypatch, value) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", value)
    assert bridge.configure_from_env()["mode"] == "vendor"


@pytest.mark.parametrize("value", ["auto", "ours", "OURS"])
def test_mode_names_are_accepted(monkeypatch, value) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", value)
    assert bridge.configure_from_env()["mode"] in ("auto", "ours")


def test_an_invalid_value_fails_closed_to_the_vendor(monkeypatch) -> None:
    # A typo must never mean "on": a mis-spelled A/B arm would otherwise ship the path.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "ture")
    assert bridge.configure_from_env()["mode"] == "vendor"
    assert bridge.metrics()["bad_mode"] == 1
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "ture")
    bridge.configure_from_env()
    assert bridge.metrics()["bad_mode"] == 1, "counted once per process, not per read"


def test_the_hard_disable_wins_over_an_explicit_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_HC_COMBINE", "1")
    env = bridge.configure_from_env()
    assert env["mode"] == "vendor" and env["enabled"] is False
    assert env["disabled_by"] == "TILEINFER_DISABLE_QWEN4_HC_COMBINE"
    # ... and the report says *which* off it is: a rollback is not an unset default.
    report = bridge.install()
    assert report["installed"] is False
    assert report["reason"] == "disabled by TILEINFER_DISABLE_QWEN4_HC_COMBINE"


def test_a_disabled_install_never_imports_the_vendor_package() -> None:
    # "Any truthy value -> the vendor module is not even imported": the import is written *after*
    # the enabled check, and this asserts the order in the source (a behavioural test would need
    # a live engine; the thing that can regress is the ordering of two statements).
    src = inspect.getsource(bridge.install)
    assert src.index("if not _ENABLED:") < src.index("from vllm_ascend.models.qwen4_exp import")


# --------------------------------------------------------------------------- #
# band
# --------------------------------------------------------------------------- #
def test_band_default_is_t_min_1_so_decode_is_served() -> None:
    assert kernel.DEFAULT_T_MIN == 1
    assert kernel.T_MAX is None
    kernel.configure("auto")
    assert kernel.in_band(1) is True       # decode: 1.977 vs 1.988 us, i.e. no loss
    assert kernel.in_band(0) is False      # empty batch: nothing to compute, vendor handles it
    assert kernel.in_band(3840) is True
    assert kernel.in_band(65536) is True   # no upper edge measured, and none is invented


def test_band_is_env_overridable(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_MIN_T", "1024")
    env = bridge.configure_from_env()
    assert env["t_min"] == 1024
    assert kernel.in_band(64) is False
    assert kernel.in_band(1024) is True


@pytest.mark.parametrize("value", ["not-an-int", "10.5"])
def test_a_bad_band_value_keeps_the_default(monkeypatch, value) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_MIN_T", value)
    assert bridge.configure_from_env()["t_min"] == kernel.DEFAULT_T_MIN


def test_mode_ours_ignores_the_band(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "ours")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_MIN_T", "4096")
    bridge.configure_from_env()
    assert kernel.in_band(1) is True


# --------------------------------------------------------------------------- #
# the shape gate
# --------------------------------------------------------------------------- #
def test_plan_accepts_the_real_shape(on_npu) -> None:
    residual, block, injection = _tensors()
    p = kernel.plan(residual, block, injection, 4)
    assert p is not None
    assert (p["T"], p["D"], p["HC"], p["GD"]) == (3840, 8192, 4, 2048)
    assert p["rpp"] == 4 and p["grid"] == 960


@pytest.mark.parametrize("rows,rpp", [(1, 2), (2, 2), (1023, 2), (1024, 4), (3840, 4)])
def test_the_tiling_rule_is_a_pure_function_of_rows(on_npu, rows, rpp) -> None:
    assert kernel.rows_per_prog(rows) == rpp == kernel.plan(*_tensors(rows=rows), 4)["rpp"]


def test_plan_accepts_non_contiguous_rows(on_npu) -> None:
    # The vendor only requires unit *inner* strides; a .contiguous() would add a 63 MB copy.
    big = torch.zeros((3840, 2, 8192), dtype=torch.bfloat16)
    residual = big[:, 0, :]
    assert residual.stride(0) == 16384
    big_b = torch.zeros((3840, 2, 2048), dtype=torch.bfloat16)
    block = big_b[:, 0, :]
    p = kernel.plan(residual, block, torch.zeros((3840, 4), dtype=torch.bfloat16), 4)
    assert p is not None and p["T"] == 3840


@pytest.mark.parametrize(
    "case",
    ["ndim", "dim_not_divisible", "block_shape", "inj_shape", "inj_dtype", "residual_fp32",
     "block_dtype", "hc_not_pow2", "group_dim_not_pow2", "tile_too_large", "inner_stride",
     "injection_none_ok"],
)
def test_plan_gate(on_npu, case) -> None:
    residual, block, injection = _tensors()
    if case == "ndim":
        residual = residual[0]
    elif case == "dim_not_divisible":
        residual, block = (_tensors(dim=8192)[0][:, :8190], _tensors(dim=8192)[1][:, :2045])
    elif case == "block_shape":
        block = block[:, :1024]
    elif case == "inj_shape":
        injection = injection[:, :2]
    elif case == "inj_dtype":
        injection = torch.zeros((3840, 4), dtype=torch.int32)
    elif case == "residual_fp32":
        residual = residual.float()
    elif case == "block_dtype":
        block = block.float()
    elif case == "hc_not_pow2":
        residual = torch.zeros((3840, 12288), dtype=torch.bfloat16)
        block = torch.zeros((3840, 4096), dtype=torch.bfloat16)
        injection = torch.zeros((3840, 3), dtype=torch.bfloat16)
        assert kernel.plan(residual, block, injection, 3) is None
        return
    elif case == "group_dim_not_pow2":
        residual = torch.zeros((3840, 8196), dtype=torch.bfloat16)
        block = torch.zeros((3840, 2049), dtype=torch.bfloat16)
        injection = torch.zeros((3840, 4), dtype=torch.bfloat16)
        assert kernel.plan(residual, block, injection, 4) is None
        return
    elif case == "tile_too_large":
        residual = torch.zeros((2, 65536), dtype=torch.bfloat16)
        block = torch.zeros((2, 16384), dtype=torch.bfloat16)
        injection = torch.zeros((2, 4), dtype=torch.bfloat16)
        assert kernel.plan(residual, block, injection, 4) is None
        assert 4 * 16384 > kernel.MAX_TILE_ELEMS
        return
    elif case == "inner_stride":
        residual = torch.zeros((8192, 3840), dtype=torch.bfloat16).t()   # stride(1) = 3840
        block = torch.zeros((2048, 3840), dtype=torch.bfloat16).t()
        assert residual.stride(1) != 1
        assert kernel.plan(residual, block, torch.zeros((3840, 4), dtype=torch.bfloat16), 4) is None
        return
    elif case == "injection_none_ok":
        assert kernel.plan(residual, block, None, 4) is not None
        return
    assert kernel.plan(residual, block, injection, 4) is None


def test_plan_rejects_a_cpu_tensor_without_the_device_seam() -> None:
    residual, block, injection = _tensors()
    assert kernel.plan(residual, block, injection, 4) is None


def test_launch_of_an_empty_batch_never_reaches_the_kernel(on_npu, monkeypatch) -> None:
    class _MustNotLaunch:
        def __getitem__(self, key):  # pragma: no cover - the assert is the point
            raise AssertionError("the kernel must not be launched for 0 rows")

    monkeypatch.setattr(kernel, "_combine_final_kernel", _MustNotLaunch())
    residual, block, injection = _tensors(rows=0)
    p = kernel.plan(residual, block, injection, 4)
    assert p is not None and p["T"] == 0
    out = kernel.launch(residual, block, injection, p)
    assert out.shape == residual.shape and out.dtype is torch.bfloat16


# --------------------------------------------------------------------------- #
# serve(): every fail-closed path calls the vendor exactly once
# --------------------------------------------------------------------------- #
def test_serve_delegates_when_disabled(monkeypatch) -> None:
    vendor, _ = _arm(monkeypatch, mode="vendor")
    residual, block, injection = _tensors()
    out = kernel.serve(residual, block, injection, 4, has_gate=True)
    assert vendor.calls == 1 and float(out.max()) == 7.0
    assert kernel.metrics()["fallback_disabled"] == 1
    assert kernel.metrics()["delegated_calls"] == 1
    assert kernel.metrics()["ours_calls"] == 0


def test_serve_delegates_out_of_band(monkeypatch) -> None:
    vendor, _ = _arm(monkeypatch, t_min=1024)
    kernel.serve(*_tensors(rows=64), 4, has_gate=True)
    assert vendor.calls == 1
    assert kernel.metrics()["fallback_band"] == 1


def test_serve_delegates_on_a_shape_it_cannot_serve(monkeypatch) -> None:
    vendor, _ = _arm(monkeypatch)
    residual, block, injection = _tensors()
    kernel.serve(residual, block[:, :1024], injection, 4, has_gate=True)
    assert vendor.calls == 1
    assert kernel.metrics()["fallback_shape"] == 1


def test_serve_delegates_inside_a_capture_that_starts_before_the_probe(monkeypatch) -> None:
    vendor, seen = _arm(monkeypatch, capturing=True, probed=False)
    kernel.serve(*_tensors(), 4, has_gate=True)
    assert vendor.calls == 1
    assert kernel.metrics()["fallback_capture"] == 1
    assert seen["probe"] == 0, "a capture must not freeze an unproven decision"


def test_serve_delegates_when_the_probe_says_failed(monkeypatch) -> None:
    vendor, seen = _arm(monkeypatch, probe_ok=False, probed=False)
    kernel.serve(*_tensors(), 4, has_gate=True)
    assert vendor.calls == 1 and seen["probe"] == 1
    assert kernel.metrics()["fallback_probe"] == 1


def test_serve_uses_the_kernel_once_the_probe_passed(monkeypatch) -> None:
    sentinel = torch.ones((3840, 8192), dtype=torch.bfloat16)
    calls = {"n": 0}

    def fake_launch(residual, block, injection, p):
        calls["n"] += 1
        return sentinel

    vendor, _ = _arm(monkeypatch, launch=fake_launch)
    out = kernel.serve(*_tensors(), 4, has_gate=True)
    assert out is sentinel and calls["n"] == 1 and vendor.calls == 0
    assert kernel.metrics()["ours_calls"] == 1
    assert kernel.metrics()["delegated_calls"] == 0


def test_a_kernel_error_retires_the_replacement(monkeypatch) -> None:
    def boom(residual, block, injection, p):
        raise RuntimeError("simulated device OOM")

    vendor, _ = _arm(monkeypatch, launch=boom)
    out = kernel.serve(*_tensors(), 4, has_gate=True)
    assert float(out.max()) == 7.0 and vendor.calls == 1
    assert kernel.metrics()["kernel_errors"] == 1
    assert kernel.metrics()["enabled"] is False                 # retired ...
    assert "simulated device OOM" in kernel.metrics()["retired_reason"]
    kernel.serve(*_tensors(), 4, has_gate=True)                                # ... and it stops trying
    assert vendor.calls == 2
    assert kernel.metrics()["fallback_probe"] == 1


# --------------------------------------------------------------------------- #
# the install-time probe: content and vocabulary
# --------------------------------------------------------------------------- #
def test_probe_covers_the_design_cases() -> None:
    rows = {c["rows"] for c in kernel._PROBE_CASES}
    assert {1, 64, 3840} <= rows
    assert any(c["inj"] is None for c in kernel._PROBE_CASES), "injection=None is mandatory"
    assert any(c["inj"] == "fp32" for c in kernel._PROBE_CASES), "an fp32 injection is mandatory"
    assert any(c["strided"] for c in kernel._PROBE_CASES), "a non-contiguous stride is mandatory"
    assert len({c["name"] for c in kernel._PROBE_CASES}) == len(kernel._PROBE_CASES)


def test_the_probe_verdict_is_torch_equal_not_a_ulp_gate() -> None:
    src = inspect.getsource(kernel._probe_one)
    assert "torch.equal" in src
    for forbidden in ("allclose", "ulp", "rtol", "atol"):
        assert forbidden not in src, forbidden


def test_the_probe_records_the_strides_it_was_given() -> None:
    """The recorded stride must be the tensor's own, not a constant.

    Pinned on the CPU through ``case_report`` (the pure record builder), because a test that only
    greps the probe source for the string ``"stride0"`` passes even when the field is hard-coded
    to ``0`` -- an independent review mutated exactly that and the old assertion stayed green.
    """
    rows, dim, hc = 8, 64, 4
    packed = torch.randn(rows, dim, dtype=torch.bfloat16)
    padded = torch.randn(rows, 2 * dim, dtype=torch.bfloat16)[:, :dim]   # stride(0) == 2*dim
    assert packed.stride(0) == dim and padded.stride(0) == 2 * dim
    ref = torch.zeros(rows, dim, dtype=torch.bfloat16)

    r_packed = kernel.case_report(packed, ref, ref.clone())
    r_padded = kernel.case_report(padded, ref, ref.clone())
    assert r_packed["stride0"] == packed.stride(0) == dim
    assert r_padded["stride0"] == padded.stride(0) == 2 * dim
    assert r_packed["stride0"] != r_padded["stride0"], "the field must distinguish two layouts"
    # the rest of the record is still the bitwise verdict, and it still catches a real difference
    same = kernel.case_report(packed, ref, ref.clone())
    assert same["equal"] is True and same["n_diff"] == 0 and same["max_abs"] == 0.0
    one_ulp = ref.clone()
    one_ulp.view(torch.int16)[0, 0] += 1
    bad = kernel.case_report(packed, ref, one_ulp)
    assert bad["equal"] is False and bad["n_diff"] == 1


def test_the_probe_defers_without_a_device(monkeypatch) -> None:
    # ``torch_npu`` is not importable in the CPU suite, and an unusable device is "deferred",
    # never "failed": a process that cannot measure must not claim a verdict (install then keeps
    # the vendor until a real call re-probes).
    info = kernel.probe()
    assert info["verdict"] == "deferred"
    assert kernel.metrics()["probe_failed"] == 0
    assert kernel.metrics()["probed"] is False


def test_an_uninjected_vendor_entry_point_defers(monkeypatch) -> None:
    kernel.set_vendor(None)
    monkeypatch.setitem(sys.modules, "torch_npu", types.ModuleType("torch_npu"))
    graphs = types.ModuleType("torch_npu.npu.graphs")
    graphs.NPUGraph = object
    monkeypatch.setitem(sys.modules, "torch_npu.npu.graphs", graphs)
    monkeypatch.setitem(sys.modules, "torch_npu.npu", types.ModuleType("torch_npu.npu"))
    info = kernel.probe()
    assert info["verdict"] == "deferred"
    assert "vendor entry point" in info["reason"]


# --------------------------------------------------------------------------- #
# install(): probe failure patches nothing; a pass patches both points
# --------------------------------------------------------------------------- #
class _FakeVendor:
    """The two vendor modules ``install()`` reaches, as importable stand-ins."""

    def __init__(self, monkeypatch):
        def combine_final(residual, block_output, injection, hc_count):
            return residual.new_empty(residual.shape)

        def _hc_combine_final(residual, block_output, injection, hc_count):
            return combine_final(residual, block_output, injection, hc_count)

        def _hc_combine_final_kernel(*args, **kwargs):  # only ``_vendor_meta`` reads it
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
        chain["vllm_ascend.models"] = chain["vllm_ascend.models"]
        for name, module in chain.items():
            monkeypatch.setitem(sys.modules, name, module)
        monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp.hc_fused", hc_fused)
        monkeypatch.setitem(sys.modules, "vllm_ascend.ops.triton.qwen4_exp.hc", hc)
        chain["vllm_ascend"].models = chain["vllm_ascend.models"]
        chain["vllm_ascend"].ops = chain["vllm_ascend.ops"]
        chain["vllm_ascend.models"].qwen4_exp = chain["vllm_ascend.models.qwen4_exp"]
        chain["vllm_ascend.ops"].triton = chain["vllm_ascend.ops.triton"]
        chain["vllm_ops_note"] = None
        chain["vllm_ascend.ops.triton"].qwen4_exp = chain[
            "vllm_ascend.ops.triton.qwen4_exp"]

        self.cls = AscendTextGatedResidual
        self.hc = hc
        self.original_combine = AscendTextGatedResidual.combine
        self.original_mix = AscendTextGatedResidual.mix
        self.original_hc_func = _hc_combine_final


def _fake_vendor(monkeypatch):
    return _FakeVendor(monkeypatch)


def _allow(monkeypatch, verdict="ok"):
    monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
    monkeypatch.setattr(kernel, "probe", lambda force=False: {
        "verdict": verdict,
        "cases": {"T1/inj": {"equal": verdict == "ok"}},
        "capture": {"capture_ok": verdict == "ok", "replays": 2},
    })


def test_install_patches_both_points_and_uninstall_restores_them(monkeypatch) -> None:
    vendor = _fake_vendor(monkeypatch)
    _allow(monkeypatch)
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")

    report = bridge.install()
    assert report["installed"] is True
    assert report["patches"] == {"method": True, "module_func": True, "errors": {}}
    assert report["vendor"]["block_size"] == 1024
    assert len(report["vendor"]["kernel_sha256"]) == 64
    assert vendor.cls.combine is not vendor.original_combine
    assert vendor.hc._hc_combine_final is not vendor.original_hc_func
    # ``mix`` belongs to the other capability: it must not be touched by this install.
    assert vendor.cls.mix is vendor.original_mix
    assert bridge.metrics()["installed"] is True
    assert bridge.state()["patched"] is True

    # Idempotent: a second install reports the same state and does not re-patch.
    patched_combine = vendor.cls.combine
    again = bridge.install()
    assert again["idempotent"] is True and vendor.cls.combine is patched_combine

    assert bridge.uninstall() is True
    assert vendor.cls.combine is vendor.original_combine
    assert vendor.hc._hc_combine_final is vendor.original_hc_func
    assert bridge.metrics()["installed"] is False
    assert bridge.state()["mode"] == "vendor"        # stood down, not "off but reporting on"


def test_install_patches_nothing_when_the_probe_fails(monkeypatch) -> None:
    vendor = _fake_vendor(monkeypatch)
    _allow(monkeypatch, verdict="failed")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    report = bridge.install()
    assert report["installed"] is False
    assert "FAILED" in report["reason"]
    assert report["probe"]["verdict"] == "failed"
    assert vendor.cls.combine is vendor.original_combine
    assert vendor.hc._hc_combine_final is vendor.original_hc_func


def test_a_deferred_probe_still_patches_and_says_so(monkeypatch) -> None:
    # No device in this process (the API server): nothing was measured, so nothing is claimed --
    # the op body re-probes on the first real call and delegates until it passes.
    vendor = _fake_vendor(monkeypatch)
    _allow(monkeypatch, verdict="deferred")
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    report = bridge.install()
    assert report["installed"] is True and "probe_note" in report
    assert vendor.cls.combine is not vendor.original_combine


def test_install_without_a_usable_backend_is_not_installed(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setattr(kernel, "available", lambda: (False, "triton not importable: simulated"))
    report = bridge.install()
    assert report["installed"] is False
    assert "triton not importable" in report["reason"]


def test_a_missing_vendor_module_is_reported_not_raised(monkeypatch) -> None:
    # ``sys.modules[name] = None`` makes the import raise ImportError; this is the CPU-suite
    # shape of "vllm-ascend is not installed", and it must leave the vendor path untouched
    # without an exception escaping into a start-up.
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE", "1")
    monkeypatch.setattr(kernel, "available", lambda: (True, "ok"))
    monkeypatch.setitem(sys.modules, "vllm_ascend.models.qwen4_exp.hc_fused", None)
    report = bridge.install()
    assert report["installed"] is False
    assert "cannot import" in report["reason"]
    assert bridge._TARGET_CLS is None and bridge._ORIG_METHOD is None


# --------------------------------------------------------------------------- #
# the trace surface: one opaque op call, no I/O, no device query
# --------------------------------------------------------------------------- #
def test_the_trace_surface_is_one_op_call(monkeypatch) -> None:
    bridge._register_ops()
    seen = {}
    sentinel = torch.ones((2, 8192), dtype=torch.bfloat16)

    # ``defer`` joined the op signature with the epilogue fold ("L1", default off): the plain
    # ``combine`` path always passes False, and the pair head (``combine_and_mix``) passes True.
    def fake_serve(residual, block_output, injection, hc_count, eps=-1.0, *, has_gate,
                   defer=False):
        seen["hc"] = int(hc_count)
        seen["has_gate"] = has_gate
        seen["eps"] = float(eps)
        seen["defer"] = bool(defer)
        return sentinel

    monkeypatch.setattr(kernel, "serve", fake_serve)
    bridge._ENABLED = True
    bridge._MODE_FROZEN = "auto"
    module = types.SimpleNamespace(_textgr_enabled=True, hc_count=4,
                                   config=types.SimpleNamespace(rms_norm_eps=1e-5))
    original = _SpyOriginal()
    out = bridge._combine_impl(module, torch.zeros((2, 8192), dtype=torch.bfloat16),
                               torch.zeros((2, 2048), dtype=torch.bfloat16),
                               torch.zeros((2, 4), dtype=torch.bfloat16), original)
    assert out is sentinel and seen["hc"] == 4
    assert seen["defer"] is False, "a bare combine() is never a pair head: it must not defer"
    # The site's gate presence is read from the module itself (``_textgr_gate``), the same
    # attribute ``_mix_impl`` reads; a module without one is the gate-less final mixer.
    assert seen["has_gate"] is False
    module._textgr_gate = torch.zeros((4, 8192), dtype=torch.bfloat16)
    bridge._combine_impl(module, torch.zeros((2, 8192), dtype=torch.bfloat16),
                         torch.zeros((2, 2048), dtype=torch.bfloat16),
                         torch.zeros((2, 4), dtype=torch.bfloat16), original)
    assert seen["has_gate"] is True
    # P7 stage 2: the module's own ``rms_norm_eps`` is what the combine op is told, i.e. the same
    # number ``_mix_impl`` later reads from the same attribute - the channel's rstd uses it.
    assert seen["eps"] == 1e-5
    assert original.calls == 0, "the vendor method must not also run"


def test_a_module_without_config_reports_no_eps_so_nothing_is_published() -> None:
    # Fail-closed: no ``config`` (or no ``rms_norm_eps``) must not guess an epsilon, because a
    # wrong eps would make the channel's rstd differ from the one the stats kernel computes.
    assert bridge._module_eps(types.SimpleNamespace()) == -1.0
    assert bridge._module_eps(types.SimpleNamespace(config=object())) == -1.0
    assert bridge._module_eps(
        types.SimpleNamespace(config=types.SimpleNamespace(rms_norm_eps=None))
    ) == -1.0


def test_the_textgr_early_out_is_preserved() -> None:
    # ``_textgr_enabled=False`` means the module fell back to **upstream vLLM**, a different
    # numeric path; it must reach the saved method, never our kernel.
    bridge._ENABLED = True
    bridge._MODE_FROZEN = "auto"
    module = types.SimpleNamespace(_textgr_enabled=False, hc_count=4)
    original = _SpyOriginal()
    out = bridge._combine_impl(module, object(), object(), None, original)
    assert out is original.sentinel and original.calls == 1


def test_the_vendor_arm_returns_the_saved_method() -> None:
    bridge._ENABLED = True
    bridge._MODE_FROZEN = "vendor"
    module = types.SimpleNamespace(_textgr_enabled=True, hc_count=4)
    original = _SpyOriginal()
    assert bridge._combine_impl(module, object(), object(), None, original) is original.sentinel
    assert original.calls == 1


def test_the_trace_surface_has_no_io_no_device_query_and_no_shape_read() -> None:
    # The docstring names the forbidden things (that is the documentation), so it is stripped
    # before the check - what matters is the executable body dynamo inlines.
    src = inspect.getsource(bridge._combine_impl).replace(bridge._combine_impl.__doc__, "")
    for forbidden in ("os.environ", "logger", "is_current_stream_capturing", ".item(",
                      "torch.equal", "print(", "synchronize", "new_empty", "counter"):
        assert forbidden not in src, forbidden


def test_the_kernel_inputs_are_never_made_contiguous() -> None:
    # A .contiguous() would add a 63 MB copy; the row stride is passed to the kernel instead.
    src = inspect.getsource(kernel.launch)
    assert ".contiguous()" not in src
    assert "stride(0)" in src


def test_the_kernel_branches_on_rows_only() -> None:
    # The tiling must never depend on a device value or on ``injection is None``: a captured
    # graph has to record one operator per shape.
    src = inspect.getsource(kernel.rows_per_prog)
    assert "RPP_BIG_AT" in src
    serve_src = inspect.getsource(kernel.serve)
    assert "is_current_stream_capturing" not in serve_src.replace("_is_capturing()", "")


# --------------------------------------------------------------------------- #
# declaration wiring (acceptance §5: no capability with a single provider)
# --------------------------------------------------------------------------- #
def test_hc_combine_is_the_fourteenth_capability() -> None:
    # HC.combine was the 14th.  R57 appended ``step.prep.qsa`` as the 15th, the MTP round
    # appended ``spec.mtp`` as the 16th, and the v2 region round appended
    # ``region.qwen4_layer`` as the 17th (a region anchor, optional and opt-in only, appended
    # under the same rule), so the closed set is four longer and HC.combine is no longer last
    # -- the pin stays here because "the vocabulary is closed" is only meaningful if a new
    # entry has to come past this test.
    assert Capability.HC_COMBINE.value == "hc.combine"
    assert len(CAPABILITIES) == 17
    assert Capability.STEP_PREP_QSA.value == "step.prep.qsa"
    assert CAPABILITIES[-3] is Capability.STEP_PREP_QSA
    assert CAPABILITIES[-2] is Capability.SPEC_MTP
    assert CAPABILITIES[-1] is Capability.REGION_QWEN4_LAYER


def test_hc_combine_has_a_vendor_baseline_and_our_candidate() -> None:
    from tileinfer.providers.candidates import CANDIDATES, QWEN4_HC_COMBINE
    from tileinfer.providers.vendor import VENDOR_PROVIDERS

    vendor = VENDOR_PROVIDERS[Capability.HC_COMBINE]
    assert vendor.source == "vendor"
    assert vendor.graphable and vendor.graph_safe
    # A module path, not a ``"module:Class"`` locator: outside bridge/ a locator string is an
    # engine import in disguise (tests/test_layer_deps.py).
    assert vendor.impl == "vllm_ascend.ops.triton.qwen4_exp.hc"
    assert QWEN4_HC_COMBINE in CANDIDATES
    assert QWEN4_HC_COMBINE.source == "tileinfer"
    assert QWEN4_HC_COMBINE.status == "candidate"
    assert QWEN4_HC_COMBINE.capability is Capability.HC_COMBINE
    assert QWEN4_HC_COMBINE.parallel == ("single", "tp")
    assert QWEN4_HC_COMBINE.graph_safe is True
    assert QWEN4_HC_COMBINE.install_actions[0].kind == "vendor_patch"
    assert QWEN4_HC_COMBINE.install_actions[0].hook == "qwen4_hc_combine"


def test_the_hook_is_declared_with_a_disable_switch_and_a_delete_condition() -> None:
    from tileinfer.bridge.compat_hooks import BRINGUP_HOOKS, HOOKS

    hook = HOOKS["qwen4_hc_combine"]
    assert hook.kind == "monkeypatch"
    assert hook.target.endswith("AscendTextGatedResidual.combine")
    assert hook.installer == "tileinfer.bridge.qwen4_hc_combine:install"
    assert hook.disable_env == "TILEINFER_DISABLE_QWEN4_HC_COMBINE"
    assert hook.delete_when
    # An env-gated feature that no plan selects is dead unless the bring-up pass calls it.
    assert "qwen4_hc_combine" in BRINGUP_HOOKS


def test_covers_matches_qwen4_only() -> None:
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.providers.candidates import QWEN4_HC_COMBINE

    assert QWEN4_HC_COMBINE.covers == {"model_type": "qwen4_moe"}
    assert QWEN4.model_type == "qwen4_moe"
    # It is not required by the manifest: requiring it would make the default (all-vendor) plan
    # depend on a capability the vendor entry alone can serve, for no measured service win yet.
    assert "hc.combine" not in QWEN4.required_capabilities


def test_the_capability_does_not_change_the_qwen4_plan() -> None:
    from tileinfer.manifests.qwen4 import QWEN4
    from tileinfer.resolve.decide import decide
    from tileinfer.resolve.probe import Environment

    env = Environment(vllm="0.23.0", vllm_ascend="0.23.0", torch="2.10.0+cpu",
                      python="3.12.14", device_type="A5", has_vendor=True)
    plan, report = decide(QWEN4, env, policy="vendor_first", allow_candidates=True)
    assert report.servable is True
    assert [s.capability for s in plan.selections] == list(QWEN4.required_capabilities)
    assert "hc.combine" not in [s.capability for s in plan.selections]


def test_the_metrics_dump_carries_the_hc_combine_block() -> None:
    from tileinfer.bridge import metrics as M

    bridge.configure_from_env()
    M.record_hc_combine(bridge.metrics)
    block = M.COUNTERS.snapshot()["hc_combine"]
    for key in ("installed", "mode", "default_on", "band", "probe", "ours_calls",
                "delegated_calls", "fallback_shape", "fallback_band", "fallback_capture",
                "kernel_errors", "tl_calls", "tl_fired"):
        assert key in block, key
    assert block["default_on"] is True                 # the bridge (Triton) stays default-on
    assert block["tl"]["default_on"] is False          # the TL carrier is A/B-only (reverted)
    assert block["tl"]["mode"] == "off"
    assert block["tl"]["tl_calls"] == 0 and block["tl"]["tl_fired"] == 0
    assert block["band"]["t_min"] == 1


def test_the_self_report_always_names_it() -> None:
    from tileinfer.bridge import selfreport

    rows = selfreport.feature_states()
    names = [r["feature"] for r in rows]
    assert "hc_combine" in names
    row = next(r for r in rows if r["feature"] == "hc_combine")
    assert row["env"] == "TILEINFER_QWEN4_HC_COMBINE"
    assert row["installed"] is False            # nothing is installed by default
    assert "disabled by default" in row["reason"]
