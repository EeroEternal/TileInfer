"""CPU-only tests for the *capture-time* attribution of the Qwen4 ``HC.mix`` bridge.

Why these exist
---------------
On the 2026-12-09 R35 c=1 arm the bridge reported ``capture_ours_calls=811`` against
``capture_vendor_calls=7452`` (9.8%): 90% of the mix calls frozen into the ACL graphs were
still the vendor's ``aclnnTextGatedResidual``.  The obvious question is "why does the hook miss
them?"; the answer is that it misses nothing - every captured call reaches the op body (the
arithmetic below is exact: ``2 phases x 51 sizes x 81 call sites = 8262``, plus the capture
probe's own recorded call), and 7452 of them are refused by the *band* because T in [17, 1023]
is exactly where our kernel is slower than the vendor (``raw/P1_sweep_T.json``).

So what is tested here is (a) the decision really is the band and not a bypass, and (b) the
metrics can now say that by themselves, without re-deriving it from five files
(``docs/design/textgated_residual.md`` §7.5).  Pure CPU: ``_serve`` is called directly with
shape-only stand-ins, the same way ``tests/test_qwen4_hc_mix_dispatch.py`` pins the dispatch
table.
"""

from __future__ import annotations

import pytest

import torch

from tileinfer.bridge import qwen4_hc


#: The decode request sizes vLLM-Ascend froze in the R35 run - ``cudagraph_capture_sizes`` in
#: the engine config dump (``.work/qwen4/raw/R35_serve_B_on.log:357``), 51 points.
CAPTURE_SIZES = (
    1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152,
    160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 256, 272, 288, 304, 320,
    336, 352, 368, 384, 400, 416, 432, 448, 464, 480, 496, 512,
)

#: 40 decoder layers x 2 HC modules + the final mixer = 81 mix call sites per forward.
#: Established independently from the profiler in
#: ``.work/qwen4/design/P6_DECODE_RESIDUAL_DESIGN.md`` §1.2 (81 ``aclnnTextGatedResidual`` calls
#: per forward, 80 of them carrying a gate).
MIX_SITES_PER_FORWARD = 81

#: ``cudagraph_mode=FULL_AND_PIECEWISE`` captures two graphs per size - the run log has
#: ``Capturing CUDA graphs (PIECEWISE): 51/51`` followed by ``(FULL): 51/51``.
CAPTURE_PHASES = 2

#: The exact numbers the R35 metrics dump reported (``.work/qwen4/raw/R35_metrics_B_on.json``).
#: R35 measured 811 on 2026-12-10: 5 in-band capture sizes x 2 phases x 81 sites = 810 of real
#: traffic, **plus** one call made by the probe itself, which used to go through ``_serve`` and
#: bump the counters.  The probe now calls the kernel directly (through ``_serve`` it re-enters
#: the self check and recurses), so its call is not traffic and is not counted: the same
#: measurement reads 810 + 1 un-counted probe execution.  See the assertion below, which pins
#: exactly that split.
R35_CAPTURE_OURS = 810
R35_CAPTURE_VENDOR = 7452


class _Shape:
    """A tensor stand-in with only what ``_check_args``/``_serve`` read.

    Using real tensors would allocate up to 8 MB per call and put a device-sized workload in a
    unit test for no added coverage: the operator body only reads ``shape``, ``dtype`` and
    ``is_contiguous`` before it hands the call to the (stubbed) kernel.
    """

    def __init__(self, shape, dtype=torch.bfloat16):
        self.shape = tuple(shape)
        self.dtype = dtype

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return True


def _args(t: int, width: int = 8192):
    """The four weights + gate for a ``t``-token call, in the module's own convention."""
    return (
        _Shape((t, width)),
        _Shape((256, width)),
        _Shape((width, 256)),
        _Shape((width,), torch.float32),
        _Shape((4, width)),
    )


@pytest.fixture(autouse=True)
def _clean_state(monkeypatch):
    # These scenarios are all about the auto/capture attribution, which since 2026-12-10 is an
    # opt-in: the shipped default is MODE=vendor (the seam calls the vendor method every time).
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    qwen4_hc.reset_for_tests()
    monkeypatch.setenv("TILEINFER_QWEN4_HC_MIX_MODE", "auto")
    qwen4_hc.configure_from_env()
    monkeypatch.setattr(qwen4_hc, "_is_capturing", lambda: True)
    monkeypatch.setattr(qwen4_hc._fuse_channel, "armed", lambda: False)
    monkeypatch.setattr(qwen4_hc._kernel, "hc_mix",
                        lambda x, *a, **k: ("mixed", "inj"))
    monkeypatch.setattr(qwen4_hc, "_vendor_mix_op",
                        lambda x, *a, **k: ("vendor_mixed", "vendor_inj"))
    # The probe already passed in every scenario below unless a test says otherwise.
    qwen4_hc._JUDGED = True
    qwen4_hc._CAPTURE_SAFE = True
    yield
    qwen4_hc.reset_for_tests()


def _serve(t: int, width: int = 8192):
    x, down, up, gamma, gate = _args(t, width)
    return qwen4_hc._serve(x, down, up, gamma, gate, 1e-6)


def _reasons_sum() -> int:
    """The five captured-vendor reasons; they must add up to ``capture_vendor_calls``."""
    keys = tuple(qwen4_hc._CAPTURE_VENDOR_COUNTER.values())
    return sum(qwen4_hc.counters()[k] for k in keys)


# --------------------------------------------------------------------------- #
# 1. the decision is the band, for exactly the sizes the engine captures
# --------------------------------------------------------------------------- #
def test_every_captured_size_is_decided_by_the_band_alone() -> None:
    # The captured T *is* the request count of the graph: one token per request in decode, so
    # ``num_tokens == len(capture_sizes)``.  With capture_safe=True and mode=auto, the band is
    # the only remaining term - and it is the same answer the R35 counters imply.
    in_band = [t for t in CAPTURE_SIZES if qwen4_hc.dispatch_reason(t, capturing=True) == "ours"]
    out_of_band = [t for t in CAPTURE_SIZES
                   if qwen4_hc.dispatch_reason(t, capturing=True) == "band"]
    assert in_band == [1, 2, 4, 8, 16]
    assert len(out_of_band) == 46 and out_of_band[0] == 24 and out_of_band[-1] == 512
    # No other reason is reachable in this state: not the probe gate, not a shape, not a mode.
    assert all(qwen4_hc.dispatch_reason(t, capturing=True) == "ours" for t in in_band)
    assert qwen4_hc.dispatch_decision(512, capturing=True) == "vendor"
    assert qwen4_hc.dispatch_decision(512, capturing=False) == "vendor"   # eager is the same


def test_dispatch_decision_is_literally_the_reason() -> None:
    # The refactor that made the attribution readable must not be able to drift from the
    # decision.  Sweep the reachable states and compare both answers.
    for t in (0, 1, 16, 17, 24, 512, 1023, 1024, 8192):
        for capturing in (False, True):
            for safe in (False, True):
                qwen4_hc._CAPTURE_SAFE = safe
                reason = qwen4_hc.dispatch_reason(t, capturing)
                decision = qwen4_hc.dispatch_decision(t, capturing)
                assert decision == ("ours" if reason == "ours" else "vendor"), (t, capturing, safe)


# --------------------------------------------------------------------------- #
# 2. the R35 numbers are reproduced by band rejection, not by a missed hook
# --------------------------------------------------------------------------- #
def test_capture_arithmetic_reproduces_the_r35_counters() -> None:
    # The probe's own execution must not look like service traffic.  It is one extra call in
    # R35's 811; since the probe calls the kernel directly it is not counted here at all, and
    # this assertion is what keeps it that way (a probe that leaks into ``ours_calls`` would
    # silently inflate every attribution built on these counters).
    before = qwen4_hc.counters()
    qwen4_hc._PROBE_ACTIVE = True
    try:
        _serve(8)
    finally:
        qwen4_hc._PROBE_ACTIVE = False
    after = qwen4_hc.counters()
    for key in ("ours_calls", "capture_ours_calls", "vendor_calls", "fallback_mode"):
        assert after[key] == before[key], (
            f"the probe's own call changed {key}: it must not look like service traffic")

    for t in CAPTURE_SIZES:                       # 51 graphs ...
        for _ in range(CAPTURE_PHASES * MIX_SITES_PER_FORWARD):   # ... 2 phases x 81 sites
            _serve(t)

    c = qwen4_hc.counters()
    assert c["capture_ours_calls"] == R35_CAPTURE_OURS
    assert c["capture_vendor_calls"] == R35_CAPTURE_VENDOR
    assert c["capture_vendor_out_of_band"] == R35_CAPTURE_VENDOR
    assert _reasons_sum() == c["capture_vendor_calls"]      # nothing unattributed
    assert c["capture_before_probe"] == 0
    assert c["capture_vendor_probe_gate"] == 0
    assert c["capture_vendor_shape"] == 0
    assert c["capture_vendor_mode"] == 0
    assert qwen4_hc.metrics()["capture_ours_share"] == pytest.approx(
        R35_CAPTURE_OURS / (R35_CAPTURE_OURS + R35_CAPTURE_VENDOR)
    )
    # The share is 5 sizes of 51, which is what "9.5%" always meant: 10 of 102 captured
    # forwards (plus the probe's one call) went to our kernels.
    assert 0.09 < qwen4_hc.metrics()["capture_ours_share"] < 0.10

    # The histogram names the 46 graph sizes that froze the vendor op, 2 x 81 calls each, and
    # contains none of the in-band sizes (those graphs recorded our op).
    histogram = qwen4_hc.metrics()["capture_vendor_t"]
    assert set(histogram) == {str(t) for t in CAPTURE_SIZES if t > 16}
    assert set(histogram.values()) == {CAPTURE_PHASES * MIX_SITES_PER_FORWARD}
    assert "16" not in histogram and "8" not in histogram


def test_a_zero_band_hook_coverage_would_not_change_the_share() -> None:
    # Negative control: the *only* way the 90% moves without touching the band is by breaking
    # the hook, which would show up as fewer captured calls in total (none reach ``_serve``).
    for t in (24, 128, 512):
        _serve(t)
    c = qwen4_hc.counters()
    assert c["capture_vendor_calls"] == 3
    assert c["capture_vendor_out_of_band"] == 3
    assert c["ours_calls"] == 0 and c["capture_ours_calls"] == 0
    # ... and with the same sizes made in-band (env override, no code change) they are ours -
    # which is the experiment that would prove the band is the cause on a device.
    qwen4_hc._T_MIN = 1024
    qwen4_hc._T_MAX = 512
    for t in (24, 128, 512):
        _serve(t)
    c = qwen4_hc.counters()
    assert c["capture_ours_calls"] == 3
    assert c["capture_vendor_calls"] == 3                      # unchanged by the second pass


# --------------------------------------------------------------------------- #
# 3. every fallback reason is attributed, and none of them can be a KeyError
# --------------------------------------------------------------------------- #
def test_capture_before_the_probe_is_counted_instead_of_raising() -> None:
    # Regression: ``capture_before_probe`` was incremented at qwen4_hc.py:724 but never declared
    # in ``_COUNTERS``, so the first capture that started before a real execution raised
    # ``KeyError`` *inside the custom-op body* - which aborts the very capture this counter is
    # supposed to explain.
    qwen4_hc._JUDGED = False
    qwen4_hc._CAPTURE_SAFE = False                   # the probe never got to prove itself
    qwen4_hc._COUNTERS["probe_inconclusive"] = 1     # the degenerate-warmup arm: record and go on
    _serve(16)
    c = qwen4_hc.counters()
    assert c["capture_before_probe"] == 1
    assert c["capture_vendor_probe_gate"] == 1
    assert _reasons_sum() == c["capture_vendor_calls"] == 1
    assert qwen4_hc.metrics()["probe_status"] == "capture_early"


def test_capture_before_the_probe_without_a_degenerate_run_retires_and_counts() -> None:
    qwen4_hc._JUDGED = False
    _serve(16)                                        # no probe ever ran -> retire
    c = qwen4_hc.counters()
    assert c["capture_before_probe"] == 1             # the ordering diagnostic fired ...
    assert qwen4_hc.state()["mode"] == "vendor"       # ... and the process is retired
    assert c["capture_vendor_mode"] == 1              # the call itself is a mode fallback
    assert _reasons_sum() == c["capture_vendor_calls"] == 1


def test_a_capture_before_the_probe_passed_is_the_probe_gate() -> None:
    qwen4_hc._CAPTURE_SAFE = False
    _serve(8)                                          # in band, but the probe has not passed
    c = qwen4_hc.counters()
    assert c["capture_vendor_probe_gate"] == 1
    assert c["capture_vendor_out_of_band"] == 0
    assert _reasons_sum() == c["capture_vendor_calls"] == 1


def test_shape_fallback_during_capture_is_attributed_separately() -> None:
    _serve(8, width=4096)                              # wrong hidden width
    c = qwen4_hc.counters()
    assert c["capture_vendor_shape"] == 1
    assert c["capture_vendor_out_of_band"] == 0
    assert c["fallback_shape"] == 1
    assert _reasons_sum() == c["capture_vendor_calls"] == 1


def test_a_kernel_exception_during_capture_moves_the_call_to_the_vendor_side(monkeypatch) -> None:
    def boom(*args, **kwargs):
        raise RuntimeError("simulated device OOM")

    monkeypatch.setattr(qwen4_hc._kernel, "hc_mix", boom)
    _serve(8)
    c = qwen4_hc.counters()
    # The call was counted as ours before the kernel ran; the fallback must take it back, or
    # capture_ours_calls would claim a kernel that never produced the recorded graph.
    assert c["capture_ours_calls"] == 0
    assert c["capture_vendor_exception"] == 1
    assert _reasons_sum() == c["capture_vendor_calls"] == 1
    assert c["fallback_exception"] == 1
    assert qwen4_hc.state()["mode"] == "vendor"


# --------------------------------------------------------------------------- #
# 4. the metrics carry the attribution (this is the device check)
# --------------------------------------------------------------------------- #
def test_metrics_carry_the_capture_attribution() -> None:
    _serve(8)
    _serve(128)
    block = qwen4_hc.metrics()
    for key in ("capture_ours_calls", "capture_vendor_calls", "capture_vendor_out_of_band",
                "capture_vendor_probe_gate", "capture_vendor_shape", "capture_vendor_exception",
                "capture_vendor_mode", "capture_vendor_t", "capture_ours_share"):
        assert key in block, key
    assert block["capture_vendor_t"] == {"128": 1}
    assert block["capture_ours_share"] == 0.5
    assert qwen4_hc.state()["capture_ours_share"] == 0.5
    # A replay runs no Python: the counters are static in graph mode, which the block says.
    assert block["counts_are_static_in_graph"] is True
    assert block["capture_vendor_out_of_band"] + block["capture_vendor_probe_gate"] \
        + block["capture_vendor_shape"] + block["capture_vendor_exception"] \
        + block["capture_vendor_mode"] == block["capture_vendor_calls"]


def test_no_capture_yet_reports_none_not_zero() -> None:
    # ``0.0`` would read as "the capture was all vendor"; ``None`` says "no capture happened".
    assert qwen4_hc.metrics()["capture_ours_share"] is None
    assert qwen4_hc.state()["capture_ours_share"] is None
