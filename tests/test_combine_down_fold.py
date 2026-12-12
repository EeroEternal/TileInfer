"""The combine -> down epilogue fold ("L1"): CPU contract tests.

What the fold is: with ``TILEINFER_QWEN4_HC_COMBINE_FOLD=1`` the ``combine`` half of a
``combine_and_mix`` pair stops launching ``_combine_final``.  It allocates the output buffer,
returns it **unwritten**, and the ``T == 1`` vector ``_hc_down`` kernel forms
``bf16(residual + injection*block_output)`` in its prologue -- with ``_hc_blend``, the same
function ``hc_combine``'s own kernel stores -- and writes it from program ``ob == 0``.

There is no device here, so this file pins what can be wrong *silently*:

* **the switch**: default off, ``=0`` off, an unparseable value off (and counted), ``=1`` on;
* **the band**: ``T == 1`` only; every other shape must take today's path and be *counted* so the
  rejected band is visible rather than inferred;
* **the precedence rule**: a forced ``..._COMBINE_TL`` arm wins and the fold stands down, so the
  two A/B arms can never both own one call (no double-counted work);
* **one-shot identity**: the descriptor is popped by tensor identity, exactly once, and a
  descriptor the mix does not own is materialised instead of served;
* **fail-closed**: every mix path that is not the folded kernel writes the buffer *first*
  (vendor, capture, shape, mode, probe, 2 <= T, and the folded launch raising);
* **the stats channel is untouched**: ``written + skipped_dead + refused == ours_calls`` still
  holds with the fold on, and a folded call never probes the channel;
* **the dispatch**: ``hc_mix`` gets ``FOLD=True``/``FOLD_INJECTION`` and the descriptor's three
  tensors, and refuses a fold at ``T != 1`` outright;
* **the pair head**: the patched ``combine_and_mix`` is the vendor body plus a ``defer=True``
  literal, it is installed only when *both* hooks are ours, and it is undone by ``uninstall``;
* **the arithmetic**: the CPU parity harness's folded arm is bitwise at every T and its no-fence
  control differs (the harness is what the design doc's parity table quotes).

The bitwise-on-device half (``torch.equal`` with the real kernels, capture/replay, the fused
kernel's own duration) is the pre-registered experiment in
``docs/topics/hc_chain.md`` and needs a card.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from tileinfer.bridge import qwen4_hc as mix_bridge
from tileinfer.bridge import qwen4_hc_combine as bridge
from tileinfer.providers.capability import hc_combine
from tileinfer.providers.capability import hc_mix as hc_mix_module
from tileinfer.providers.capability import hc_mix as mix_kernel

HC, H, D = hc_combine.HC, hc_combine.H, hc_combine.D
EPS = 1e-6

_ENV_VARS = (
    "TILEINFER_QWEN4_HC_COMBINE_FOLD",
    "TILEINFER_QWEN4_HC_COMBINE",
    "TILEINFER_QWEN4_HC_COMBINE_TL",
    "TILEINFER_DISABLE_QWEN4_HC_COMBINE",
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in _ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    bridge.reset_for_tests()
    mix_bridge.reset_for_tests()      # ``fold_consumed`` lives here, not in the mix provider
    hc_combine.reset_for_tests()
    mix_kernel.reset_counters()
    yield
    bridge.reset_for_tests()
    mix_bridge.reset_for_tests()
    hc_combine.reset_for_tests()
    mix_kernel.reset_counters()


@pytest.fixture
def on_npu(monkeypatch):
    """Let ``plan`` accept CPU tensors (as the other combine suites do)."""
    monkeypatch.setattr(hc_combine, "_on_npu", lambda t: True)
    monkeypatch.setattr(hc_combine, "_is_capturing", lambda: False)


def _tensors(rows: int = 1, inject: bool = True):
    gen = torch.Generator().manual_seed(11)
    return (
        torch.randn((rows, D), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, H), dtype=torch.bfloat16, generator=gen),
        torch.randn((rows, HC), dtype=torch.bfloat16, generator=gen) if inject else None,
    )


def _arm_serve(monkeypatch, fold: str = "on", tl: str = ""):
    """A ``serve`` that reaches the kernel, with a fake launch that records its arguments."""
    seen = {"launch": 0, "out": [], "stats": []}

    def fake_launch(residual, block_output, injection, p, out=None):
        seen["launch"] += 1
        seen["out"].append(out)
        seen["stats"].append(p.get("stats"))
        target = out if out is not None else residual.new_empty(residual.shape)
        return target

    monkeypatch.setattr(hc_combine, "launch", fake_launch)
    monkeypatch.setattr(hc_combine, "available", lambda: (True, "ok"))
    monkeypatch.setattr(hc_combine, "_is_capturing", lambda: False)
    hc_combine.configure("ours")
    hc_combine.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    hc_combine._PROBED = True
    hc_combine._CAPTURE_SAFE = True
    hc_combine.set_fold_for_tests(fold)
    # the bridge's own frozen view of "is the replacement armed" (the pair head reads it)
    bridge._ENABLED = True
    bridge._MODE_FROZEN = "auto"
    if tl:
        monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_TL", tl)
        hc_combine._TL_MODE = None
    return seen


# --------------------------------------------------------------------------- #
# 1. the switch: default off, explicit values, fail closed on a typo
# --------------------------------------------------------------------------- #
def test_the_fold_is_off_by_default() -> None:
    """No env var means **off** -- and the off arm launches exactly as before."""
    assert hc_combine.fold_mode() == "off"
    assert hc_combine.fold_enabled() is False
    assert hc_combine.metrics()["fold"]["mode"] == "off"
    assert hc_combine.metrics()["fold"]["switch"] == "TILEINFER_QWEN4_HC_COMBINE_FOLD"


@pytest.mark.parametrize("value,expected", [("1", "on"), ("true", "on"), ("on", "on"),
                                            ("0", "off"), ("false", "off"), ("off", "off")])
def test_the_switch_is_explicit(monkeypatch, value, expected) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FOLD", value)
    assert hc_combine.fold_mode() == expected


def test_an_unparseable_switch_value_means_off_and_is_counted(monkeypatch) -> None:
    """A typo must not arm a fold: fail closed, and leave a counter behind."""
    monkeypatch.setenv("TILEINFER_QWEN4_HC_COMBINE_FOLD", "flase")
    assert hc_combine.fold_enabled() is False
    assert hc_combine.metrics()["fold_bad_mode"] == 1


# --------------------------------------------------------------------------- #
# 2. the band: T == 1 defers, everything else launches and says so
# --------------------------------------------------------------------------- #
def test_the_fold_defers_only_on_the_vector_band(on_npu, monkeypatch) -> None:
    """``T == 1`` returns an unwritten buffer; ``T = 2/8/24`` launches, and is **counted**."""
    seen = _arm_serve(monkeypatch)
    res, blk, inj = _tensors(1)
    out = hc_combine.serve(res, blk, inj, HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 0, "the whole point: no standalone combine launch"
    assert out.shape == (1, D) and out.dtype is torch.bfloat16
    assert hc_combine.metrics()["fold_calls"] == 1
    pending = hc_combine.pending()
    assert pending is not None and pending["out"] is out
    assert pending["residual"] is res and pending["block_output"] is blk
    assert pending["injection"] is inj

    hc_combine.clear_pending()
    for i, rows in enumerate((2, 8, 24), start=1):
        res, blk, inj = _tensors(rows)
        hc_combine.serve(res, blk, inj, HC, EPS, has_gate=True, defer=True)
        assert hc_combine.metrics()["fold_rejected_band"] == i, f"T={rows} must not defer"
        assert hc_combine.pending() is None
    assert seen["launch"] == 3
    assert hc_combine.metrics()["fold_calls"] == 1


def test_a_padded_row_is_not_folded(on_npu, monkeypatch) -> None:
    """``plan`` accepts ``stride(0)`` wider than the row; the folded prologue cannot, so those
    calls keep their launch and are counted -- a wrong fold here would silently misalign rows."""
    seen = _arm_serve(monkeypatch)
    res = torch.zeros((1, 2 * D), dtype=torch.bfloat16)[:, :D]
    assert res.stride(0) == 2 * D
    hc_combine.serve(res, *_tensors(1)[1:], HC, EPS, has_gate=True, defer=True)
    assert hc_combine.metrics()["fold_rejected_layout"] == 1
    assert hc_combine.pending() is None and seen["launch"] == 1


def test_defer_twice_is_only_a_hint_without_the_switch(on_npu, monkeypatch) -> None:
    """``defer=True`` with the fold off must change nothing at all (the off arm)."""
    seen = _arm_serve(monkeypatch, fold="off")
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    assert seen["launch"] == 1
    assert hc_combine.pending() is None
    assert hc_combine.metrics()["fold_calls"] == 0


def test_a_delegated_call_can_never_defer(on_npu, monkeypatch) -> None:
    """A vendor call is *not* ours: it must launch, so ``defer`` is unreachable there."""
    monkeypatch.setattr(hc_combine, "available", lambda: (True, "ok"))
    hc_combine.configure("vendor")
    hc_combine.set_fold_for_tests("on")
    hc_combine.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    out = hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    assert out.shape == (1, D)
    assert hc_combine.pending() is None
    assert hc_combine.metrics()["fold_calls"] == 0


# --------------------------------------------------------------------------- #
# 3. precedence: the forced TileLang arm wins, so work is never double-counted
# --------------------------------------------------------------------------- #
def test_a_forced_tl_arm_stands_the_fold_down(on_npu, monkeypatch) -> None:
    """``..._TL=1`` owns the call: the fold declines (and says so), so neither arm is dead."""
    seen = _arm_serve(monkeypatch, tl="1")
    assert hc_combine.tl_mode() == "force"
    out = hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    assert hc_combine.metrics()["fold_rejected_tl"] == 1
    assert hc_combine.metrics()["fold_calls"] == 0
    assert hc_combine.pending() is None
    assert seen["launch"] == 1 or hc_combine.metrics()["tl_calls"] == 1
    assert out.shape == (1, D)


def test_the_tl_carrier_is_never_asked_to_fill_a_deferred_buffer(on_npu, monkeypatch) -> None:
    """The rollback launch with an explicit ``out`` must skip the carrier: the carrier allocates
    its own buffer, which would leave the caller's buffer unwritten."""
    seen = _arm_serve(monkeypatch)
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    desc = hc_combine.pending()
    before = hc_combine.metrics()["tl_calls"]
    assert hc_combine.materialize(desc) is True
    assert seen["launch"] == 1 and seen["out"][0] is desc["out"]
    assert hc_combine.metrics()["tl_calls"] == before
    assert hc_combine.metrics()["fold_materialized"] == 1


# --------------------------------------------------------------------------- #
# 4. one-shot identity, and the superseded path
# --------------------------------------------------------------------------- #
def test_the_descriptor_is_popped_by_identity_exactly_once(on_npu, monkeypatch) -> None:
    _arm_serve(monkeypatch)
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    out = hc_combine.pending()["out"]

    assert hc_combine.take_pending(torch.zeros((1, D), dtype=torch.bfloat16)) is None
    first = hc_combine.take_pending(out)
    assert first is not None and first["out"] is out
    assert hc_combine.pending() is None
    assert hc_combine.take_pending(out) is None, "a descriptor is consumable at most once"


def test_a_stale_descriptor_is_materialised_not_dropped(on_npu, monkeypatch) -> None:
    """Two combines without a mix between them: the older buffer must still be written."""
    seen = _arm_serve(monkeypatch)
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    stale = hc_combine.pending()
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    assert hc_combine.metrics()["fold_superseded"] == 1
    assert hc_combine.metrics()["fold_materialized"] == 1
    assert seen["out"][0] is stale["out"]
    assert hc_combine.pending() is not None and hc_combine.pending() is not stale


# --------------------------------------------------------------------------- #
# 5. the stats channel: the identity the c0 tests pin must survive the fold
# --------------------------------------------------------------------------- #
def test_the_stats_channel_identity_holds_with_the_fold_on(on_npu, monkeypatch) -> None:
    """``written + skipped_dead + refused == ours_calls``.  A deferred call reserves nothing
    (it writes no stats), and at ``T == 1`` the write was dead anyway: no consumer exists."""
    from tileinfer.bridge import qwen4_hc_stats_channel as channel

    channel.arm(t_max=channel.DEFAULT_T_MAX)
    _arm_serve(monkeypatch)
    hc_combine.set_stats_channel(channel)
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)     # folded
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)     # folded
    # ``has_gate=False`` is the final mixer: its T=8 write is live, so this is the one call in
    # the block that reserves a slot -- i.e. the counter cannot be right by accident.
    hc_combine.serve(*_tensors(8), HC, EPS, has_gate=False)                # unchanged path
    m = hc_combine.metrics()
    assert m["fold_calls"] == 2
    assert m["stats_skipped_dead"] == 2, "a folded call must not count as written or refused"
    assert m["stats_written"] == 1
    assert m["stats_written"] + m["stats_skipped_dead"] + m["stats_refused"] == m["ours_calls"]
    assert channel.metrics()["fused_writes"] == 1, "only the un-folded call published anything"


# --------------------------------------------------------------------------- #
# 6. hc_mix: the folded dispatch itself
# --------------------------------------------------------------------------- #
class _DownLog:
    """Stand-in for the ``@triton.jit`` kernel: records ``kernel[grid](*a, **kw)``."""

    def __init__(self) -> None:
        self.calls = []

    def __getitem__(self, grid):
        def _call(*args, **kwargs):
            self.calls.append((grid, args, kwargs))
        return _call


def _fold_desc(rows: int = 1, inject: bool = True):
    res, blk, inj = _tensors(rows, inject=inject)
    out = torch.zeros((rows, D), dtype=torch.bfloat16)
    return {"out": out, "residual": res, "block_output": blk, "injection": inj}, out


def _mix_weights():
    return (torch.zeros((mix_kernel.RANK, D), dtype=torch.bfloat16),
            torch.zeros((D, mix_kernel.RANK), dtype=torch.bfloat16),
            torch.zeros((D,), dtype=torch.float32))


def test_hc_mix_launches_the_folded_prologue(monkeypatch) -> None:
    log = _DownLog()
    monkeypatch.setattr(mix_kernel, "_hc_down_kernel", log)
    monkeypatch.setattr(mix_kernel, "_hc_up_kernel", _DownLog())
    desc, out = _fold_desc(1)
    down, up, gamma = _mix_weights()
    mix_kernel.hc_mix(out, down, up, gamma, EPS, None, fold=desc)
    grid, args, kw = log.calls[0]
    assert kw["FOLD"] is True and kw["FOLD_INJECTION"] is True
    assert args[0] is out, "the kernel forms ``x`` in place; it does not read it"
    assert args[7] is desc["residual"] and args[8] is desc["block_output"]
    assert args[9] is desc["injection"]
    assert mix_kernel.metrics()["fold_calls"] == 1
    assert mix_kernel.metrics()["fold_fired"] == 1


def test_hc_mix_folds_the_gate_less_final_mixer(monkeypatch) -> None:
    """The final mixer has no gate and no injection: same fold, no multiply, no dummy read."""
    log = _DownLog()
    monkeypatch.setattr(mix_kernel, "_hc_down_kernel", log)
    monkeypatch.setattr(mix_kernel, "_hc_up_kernel", _DownLog())
    desc, out = _fold_desc(1, inject=False)
    down, up, gamma = _mix_weights()
    mix_kernel.hc_mix(out, down, up, gamma, EPS, None, fold=desc)
    _grid, args, kw = log.calls[0]
    assert kw["FOLD"] is True and kw["FOLD_INJECTION"] is False
    assert kw["HAS_GATE"] is False
    assert args[6] is down, "the gate pointer is the usual dummy with no gate"


def test_hc_mix_refuses_a_fold_on_the_dot_path(monkeypatch) -> None:
    """``T != 1`` needs ``rstd`` from a combine that ran: a fold there is a bug, not a fallback."""
    monkeypatch.setattr(mix_kernel, "_hc_down_kernel", _DownLog())
    monkeypatch.setattr(mix_kernel, "_hc_up_kernel", _DownLog())
    desc, _out = _fold_desc(8)
    down, up, gamma = _mix_weights()
    with pytest.raises(ValueError, match="T == 1 only"):
        mix_kernel.hc_mix(desc["out"], down, up, gamma, EPS, None, fold=desc)


def test_hc_mix_refuses_a_descriptor_it_does_not_own(monkeypatch) -> None:
    monkeypatch.setattr(mix_kernel, "_hc_down_kernel", _DownLog())
    monkeypatch.setattr(mix_kernel, "_hc_up_kernel", _DownLog())
    desc, _out = _fold_desc(1)
    down, up, gamma = _mix_weights()
    with pytest.raises(ValueError, match="identity"):
        mix_kernel.hc_mix(torch.zeros((1, D), dtype=torch.bfloat16), down, up, gamma, EPS, None,
                          fold=desc)


# --------------------------------------------------------------------------- #
# 7. the consume side: every non-folded path writes the buffer first
# --------------------------------------------------------------------------- #
def _mix_serve(monkeypatch, dispatched: str = "ours", raises: bool = False):
    """A ``_serve`` that reaches the dispatch, with everything external recorded.

    ``order`` is shared with :func:`_pending` so a test can assert *that* the buffer was written
    before the reader ran, not merely that both happened.
    """
    order = []
    monkeypatch.setattr(mix_kernel, "hc_mix",
                        lambda *a, **kw: order.append(("hc_mix", kw.get("fold") is not None))
                        or (raises and (_ for _ in ()).throw(RuntimeError("kernel boom"))
                            or (torch.zeros((1, H), dtype=torch.bfloat16), None)))
    monkeypatch.setattr(mix_bridge, "_check_args", lambda *a: True)
    monkeypatch.setattr(mix_bridge, "dispatch_reason", lambda t, c: dispatched)
    monkeypatch.setattr(mix_bridge, "_is_capturing", lambda: False)
    monkeypatch.setattr(mix_bridge, "_JUDGED", True)
    monkeypatch.setattr(mix_bridge, "_ENABLED", True)
    monkeypatch.setattr(mix_bridge, "_MODE", "ours")
    monkeypatch.setattr(mix_bridge, "_vendor_call",
                        lambda *a, **kw: order.append("vendor") or (None, None))
    monkeypatch.setattr(mix_bridge, "_fuse_channel", type("C", (), {
        "armed": staticmethod(lambda: False),
        "try_consume": staticmethod(lambda *a: (None, "off")),
        "metrics": staticmethod(lambda: {"fused_hits": 0, "fused_misses_stale": 0,
                                          "fused_misses_shape": 0, "consumed": 0}),
    })())
    return order


def _pending(monkeypatch, order=None):
    """Create one deferred combine through the real ``serve``, recording its launch in ``order``."""
    monkeypatch.setattr(hc_combine, "available", lambda: (True, "ok"))
    monkeypatch.setattr(hc_combine, "_is_capturing", lambda: False)
    if order is None:
        monkeypatch.setattr(hc_combine, "launch",
                            lambda r, b, i, p, out=None: out if out is not None else r)
    else:
        monkeypatch.setattr(hc_combine, "launch",
                            lambda r, b, i, p, out=None: order.append("launch") or
                            (out if out is not None else r))
    hc_combine.configure("ours")
    hc_combine.set_vendor(lambda r, b, i, hc: r.new_empty(r.shape))
    hc_combine._PROBED = True
    hc_combine._CAPTURE_SAFE = True
    hc_combine.set_fold_for_tests("on")
    hc_combine.serve(*_tensors(1), HC, EPS, has_gate=True, defer=True)
    return hc_combine.pending()


def test_mix_serve_hands_the_descriptor_to_the_folded_kernel(on_npu, monkeypatch) -> None:
    order = _mix_serve(monkeypatch)
    desc = _pending(monkeypatch)
    out = desc["out"]
    down, up, gamma = _mix_weights()   # ``_serve(x, down, up, gamma, gate, eps)``
    mix_bridge._serve(out, down, up, gamma, None, EPS)
    assert order == [("hc_mix", True)], "folded: handled directly, neither vendor nor launch"
    assert mix_bridge.metrics()["fold_consumed"] == 1
    assert hc_combine.pending() is None


def test_mix_serve_materialises_before_the_vendor_when_the_dispatch_is_not_ours(
        on_npu, monkeypatch) -> None:
    order = _mix_serve(monkeypatch, dispatched="band")
    desc = _pending(monkeypatch, order)
    down, up, gamma = _mix_weights()
    mix_bridge._serve(desc["out"], down, up, gamma, None, EPS)
    assert order == ["launch", "vendor"], "the vendor must never read an unwritten buffer"
    assert hc_combine.metrics()["fold_materialized"] == 1


def test_mix_serve_materialises_before_the_vendor_when_the_folded_launch_raises(
        on_npu, monkeypatch) -> None:
    order = _mix_serve(monkeypatch, raises=True)
    desc = _pending(monkeypatch, order)
    down, up, gamma = _mix_weights()
    mix_bridge._serve(desc["out"], down, up, gamma, None, EPS)
    assert order == [("hc_mix", True), "launch", "vendor"]
    assert hc_combine.metrics()["fold_materialized"] == 1


def test_mix_serve_materialises_a_descriptor_from_a_wider_shape(on_npu, monkeypatch) -> None:
    """Defensive: a descriptor can only be created at ``T == 1``, but the mix must never serve an
    unwritten buffer even if a future caller creates one elsewhere."""
    order = _mix_serve(monkeypatch)
    desc = _pending(monkeypatch, order)
    down, up, gamma = _mix_weights()
    # pretend the pair ran with a wider shape: same objects, different ``x`` width
    wide = torch.zeros((2, D), dtype=torch.bfloat16)
    monkeypatch.setattr(hc_combine, "take_pending", lambda x: dict(desc, out=x))
    mix_bridge._serve(wide, down, up, gamma, None, EPS)
    assert order == ["launch", ("hc_mix", False)]
    assert hc_combine.metrics()["fold_materialized"] == 1


# --------------------------------------------------------------------------- #
# 8. the pair head: vendor body plus one literal, installed only when both hooks are ours
# --------------------------------------------------------------------------- #
class _FakeResidual:
    """The shape of the vendor module the pair head is defined on."""

    def __init__(self, gate: bool = True) -> None:
        self.hc_count = HC
        self._textgr_enabled = True
        self._textgr_gate = object() if gate else None
        self.combine_calls = []
        self.mix_calls = []

    def combine(self, hidden, block, injection):
        self.combine_calls.append((hidden, block, injection))
        return torch.zeros((1, D), dtype=torch.bfloat16)

    def mix(self, hidden):
        self.mix_calls.append(hidden)
        return (hidden, torch.zeros((1, H), dtype=torch.bfloat16), None)

    def combine_and_mix(self, hidden, block, injection):
        """The vendor method the fold patches: ``combine()`` then ``mix()``, nothing between."""
        return self.mix(self.combine(hidden, block, injection))


def test_the_pair_head_defers_and_then_mixes(on_npu, monkeypatch) -> None:
    """The patched method is the vendor's two statements, with ``defer=True`` baked in."""
    seen = _arm_serve(monkeypatch)
    bridge._register_ops()
    bridge._TARGET_CLS = _FakeResidual
    bridge._ORIG_METHOD = _FakeResidual.combine
    bridge._FOLD_ARMED = True
    wrapper = bridge._make_pair_wrapper()
    mod = _FakeResidual()
    wrapper(mod, torch.zeros((1, D), dtype=torch.bfloat16),
            torch.zeros((1, H), dtype=torch.bfloat16), torch.zeros((1, HC), dtype=torch.bfloat16))
    assert seen["launch"] == 0, "the pair deferred: no standalone launch"
    assert mod.mix_calls and hc_combine.metrics()["fold_calls"] == 1


def test_the_pair_head_is_the_vendor_body_when_the_module_opted_out(monkeypatch) -> None:
    """``_textgr_enabled`` false means the module fell back to upstream vLLM: verbatim call."""
    bridge._TARGET_CLS = _FakeResidual
    called = []
    bridge._ORIG_CAM = lambda self, h, b, i: called.append((h.shape[0], "orig"))
    wrapper = bridge._make_pair_wrapper()
    mod = _FakeResidual()
    mod._textgr_enabled = False
    wrapper(mod, torch.zeros((1, D), dtype=torch.bfloat16),
            torch.zeros((1, H), dtype=torch.bfloat16), torch.zeros((1, HC), dtype=torch.bfloat16))
    assert called == [(1, "orig")]


def test_arming_the_pair_needs_the_fold_switch(monkeypatch) -> None:
    bridge._TARGET_CLS = _FakeResidual
    bridge._INSTALLED = True
    hc_combine.set_fold_for_tests("off")
    info = bridge.install_pair_hook()
    assert info["armed"] is False and "off" in info["reason"]


def test_arming_the_pair_needs_the_mix_hook(monkeypatch) -> None:
    """With the fold requested but ``HC.mix`` not patched, nothing would write the buffer."""
    bridge._TARGET_CLS = _FakeResidual
    bridge._INSTALLED = True
    hc_combine.set_fold_for_tests("on")
    monkeypatch.setattr(mix_bridge, "state", lambda: {"patched": False})
    untouched = _FakeResidual.combine_and_mix
    info = bridge.install_pair_hook()
    assert info["armed"] is False and "HC.mix" in info["reason"]
    assert _FakeResidual.combine_and_mix is untouched


def test_arming_the_pair_needs_the_patch_point(monkeypatch) -> None:
    """An object without ``combine_and_mix`` must be reported, not crash the install."""

    class _Bare:
        pass

    bridge._TARGET_CLS = _Bare
    bridge._INSTALLED = True
    hc_combine.set_fold_for_tests("on")
    monkeypatch.setattr(mix_bridge, "state", lambda: {"patched": True})
    info = bridge.install_pair_hook()
    assert info["armed"] is False and "combine_and_mix" in info["reason"]


def test_arming_the_pair_patches_and_is_idempotent(monkeypatch) -> None:
    bridge._TARGET_CLS = _FakeResidual
    bridge._INSTALLED = True
    hc_combine.set_fold_for_tests("on")
    monkeypatch.setattr(mix_bridge, "state", lambda: {"patched": True})
    saved = _FakeResidual.combine_and_mix
    try:
        first = bridge.install_pair_hook()
        assert first["armed"] is True
        patched = _FakeResidual.combine_and_mix
        assert patched is not saved
        second = bridge.install_pair_hook()
        assert second["armed"] is True and second.get("idempotent") is True
        assert _FakeResidual.combine_and_mix is patched, "arming twice must not double-wrap"
    finally:
        _FakeResidual.combine_and_mix = saved


def test_uninstall_restores_the_vendor_pair_head(monkeypatch) -> None:
    original = _FakeResidual.combine
    saved = _FakeResidual.combine_and_mix
    bridge._TARGET_CLS = _FakeResidual
    bridge._INSTALLED = True
    bridge._ORIG_METHOD = original
    hc_combine.set_fold_for_tests("on")
    monkeypatch.setattr(mix_bridge, "state", lambda: {"patched": True})
    try:
        assert bridge.install_pair_hook()["armed"] is True
        assert _FakeResidual.combine_and_mix is not saved
        bridge.uninstall()
        assert _FakeResidual.combine_and_mix is saved, "the vendor method must come back"
    finally:
        _FakeResidual.combine_and_mix = saved


def test_the_default_install_reports_the_fold_without_touching_anything(monkeypatch) -> None:
    """The shipped default: the switch is off, so ``install`` says so and patches nothing."""
    bridge._TARGET_CLS = _FakeResidual
    bridge._INSTALLED = True
    untouched = _FakeResidual.combine_and_mix
    info = bridge.install_pair_hook()
    assert info["armed"] is False
    assert _FakeResidual.combine_and_mix is untouched, "the off arm is the vendor method"
    assert bridge.metrics()["fold"]["mode"] == "off"
    assert bridge.state()["fold"]["requested"] is False


# --------------------------------------------------------------------------- #
# 8b. the whole chain: pair head -> combine op -> mix op -> folded kernel
# --------------------------------------------------------------------------- #
def _chain(monkeypatch, gated: bool):
    """Wire the two bridges together the way a real install does, and record the down launch.

    This is the test that makes the two halves one mechanism: the *real* pair head calls the
    *real* ``hc_combine`` op body, which defers, and the *real* ``qwen4_hc._serve`` consumes the
    descriptor and hands it to ``hc_mix``.  Only the kernel itself is stubbed (there is no card).
    """
    bridge._register_ops()
    mix_bridge._register_ops()
    _arm_serve(monkeypatch)                       # combine side: armed, probe passed, fold on
    seen = {"fold": [], "x": []}

    def recorder(x, down, up, gamma, eps, gate=None, narrow=True, rstd=None, fold=None):
        seen["fold"].append(fold)
        seen["x"].append(x)
        inj = torch.zeros((x.shape[0], HC), dtype=torch.bfloat16) if gate is not None else None
        return torch.zeros((x.shape[0], H), dtype=torch.bfloat16), inj

    monkeypatch.setattr(hc_mix_module, "hc_mix", recorder)
    monkeypatch.setattr(mix_bridge, "_check_args", lambda *a: True)
    monkeypatch.setattr(mix_bridge, "_is_capturing", lambda: False)
    monkeypatch.setattr(mix_bridge, "_JUDGED", True)
    monkeypatch.setattr(mix_bridge, "_ENABLED", True)
    monkeypatch.setattr(mix_bridge, "_MODE", "ours")
    monkeypatch.setattr(mix_bridge, "_MODE_FROZEN", "auto")
    monkeypatch.setattr(mix_bridge, "_fuse_channel", type("C", (), {
        "armed": staticmethod(lambda: False),
        "try_consume": staticmethod(lambda *a: (None, "off")),
        "metrics": staticmethod(lambda: {}),
    })())

    class _Mod:
        hc_count = HC
        _textgr_enabled = True
        # a real ``[HC, D]`` tensor, like the module's: the op is typed, so ``object()`` would
        # be a cast error inside the dispatcher rather than the path under test
        _textgr_gate = (torch.zeros((HC, D), dtype=torch.bfloat16) if gated else None)
        use_combine = gated
        config = type("cfg", (), {"rms_norm_eps": EPS})()

        def __init__(self) -> None:
            self._textgr_down = torch.zeros((mix_kernel.RANK, D), dtype=torch.bfloat16)
            self._textgr_up = torch.zeros((D, mix_kernel.RANK), dtype=torch.bfloat16)
            self._textgr_gamma = torch.zeros((D,), dtype=torch.float32)

        def combine(self, hidden, block, injection):
            raise AssertionError("the vendor combine must not run while the fold is armed")

        def mix(self, hidden):
            # the ON body of the patched mix wrapper, minus the call-site tag
            return mix_bridge._mix_impl(self, hidden, self.combine)

    mod = _Mod()
    bridge._TARGET_CLS = _Mod
    bridge._ORIG_METHOD = _Mod.combine
    bridge._FOLD_ARMED = True
    pair = bridge._make_pair_wrapper()
    hidden = torch.zeros((1, D), dtype=torch.bfloat16)
    block = torch.zeros((1, H), dtype=torch.bfloat16)
    injection = torch.zeros((1, HC), dtype=torch.bfloat16) if gated else None
    out = pair(mod, hidden, block, injection)
    return seen, out


@pytest.mark.parametrize("gated", [True, False])
def test_the_whole_pair_folds_in_one_call(on_npu, monkeypatch, gated) -> None:
    """End to end: one run through both bridges must defer once and fold exactly once."""
    seen, out = _chain(monkeypatch, gated)
    assert out is not None
    assert hc_combine.metrics()["fold_calls"] == 1, "the pair head must defer the combine"
    assert hc_combine.metrics()["fold_materialized"] == 0, "nothing may fall back"
    assert len(seen["fold"]) == 1 and seen["fold"][0] is not None, "the mix must receive it"
    desc = seen["fold"][0]
    assert desc["out"] is seen["x"][0], "the folded kernel writes the combine's own buffer"
    assert (desc["injection"] is not None) is gated
    assert hc_combine.pending() is None, "the descriptor is one-shot"
    assert mix_bridge.metrics()["fold_consumed"] == 1
    # ``fold_fired`` belongs to the real ``hc_mix``; the kernel is the one thing stubbed here, so
    # that counter is asserted where the dispatch is (``test_hc_mix_launches_the_folded_prologue``).


# --------------------------------------------------------------------------- #
# 9. the arithmetic: the CPU parity harness is a gate, not a report
# --------------------------------------------------------------------------- #
def test_the_cpu_parity_harness_is_bitwise_at_every_t() -> None:
    """The folded arm must be exact and the no-fence control must differ at every ``T``.

    Cheap subset here (the full 2400-case table is ``tools/combine_down_fold_parity.py`` and is
    what the design doc quotes); this test is the regression gate that keeps the harness honest.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    try:
        import combine_down_fold_parity as parity
    finally:
        sys.path.pop(0)
    report = parity.run(cases=36, t_values=[1, 8], seed=7, verbose=False)
    assert report["verdict"] == "clean", report["failures"]
    for t, acc in report["per_t"].items():
        assert acc["folded"]["n_diff"] == 0, f"T={t}: the folded path is not bitwise"
        assert acc["pass2"]["n_diff"] == 0, f"T={t}: the second pass disagrees with the store"
        assert acc["nofence"]["n_diff"] > 0, f"T={t}: the control does not exercise the fence"
