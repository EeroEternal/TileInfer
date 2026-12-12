"""CPU-only tests for the HC call-site tags (``bridge/qwen4_hc_site.py``).

What is pinned here:

* the three dimensions resolve from the real call-site shape (decoder layer frame ->
  ``layer_idx`` / ``layer_type``; module identity -> ``attn`` / ``moe`` / ``final``);
* an unresolvable tag degrades to ``unknown`` and is cached, i.e. it never becomes a
  per-call ``inspect.stack``;
* the switch off is a no-op: no counters, no stack walk, and the old wrapper body verbatim;
* aggregation is top-N + ``other`` and the metrics block is merged where the dump expects it.
"""

from __future__ import annotations

import dis
import gc
import inspect
import types

import pytest

from tileinfer.bridge import qwen4_hc, qwen4_hc_combine
from tileinfer.bridge import qwen4_hc_site as site


# --------------------------------------------------------------------------- #
# fakes shaped like the real call site
# --------------------------------------------------------------------------- #
class _FakeHC:
    """The subset of ``AscendTextGatedResidual`` the tag resolver reads."""

    def __init__(self, use_combine: bool = True):
        self.use_combine = use_combine


class _FakeLayer:
    """``Qwen4ExpDecoderLayer``: owns the two HC modules and its own layer identity."""

    def __init__(self, layer_idx: int, layer_type: str, total: int = 40):
        self.layer_idx = layer_idx
        self.layer_type = layer_type
        self.config = types.SimpleNamespace(num_hidden_layers=total)
        self.attn_hyper_connection = _FakeHC()
        self.mlp_hyper_connection = _FakeHC()

    # The two call shapes the bridge patches: attn.mix / mlp.combine_and_mix.
    def mix_attn(self, t: int) -> None:
        site.arm(self.attn_hyper_connection, "mix")
        site.record("mix", t)

    def mix_moe(self, t: int) -> None:
        site.arm(self.mlp_hyper_connection, "mix")
        site.record("mix", t)

    def combine_moe(self, t: int) -> None:
        site.arm(self.mlp_hyper_connection, "combine")
        site.record("combine", t)


class _FakeResidualModule(_FakeHC):
    """A module carrying the buffers ``_mix_impl``/``_serve`` need to reach the fake kernel."""

    def __init__(self):
        import torch

        super().__init__(use_combine=True)
        self.config = types.SimpleNamespace(rms_norm_eps=1e-6, num_hidden_layers=40)
        self._textgr_down = torch.zeros((256, 8192), dtype=torch.bfloat16)
        self._textgr_up = torch.zeros((8192, 256), dtype=torch.bfloat16)
        self._textgr_gamma = torch.zeros((8192,), dtype=torch.float32)
        self._textgr_gate = torch.zeros((4, 8192), dtype=torch.bfloat16)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in (site.ENV, "TILEINFER_DISABLE_QWEN4_HC_MIX", "TILEINFER_QWEN4_HC_MIX_MODE",
                 "TILEINFER_QWEN4_HC_COMBINE", "TILEINFER_DISABLE_QWEN4_HC_COMBINE"):
        monkeypatch.delenv(name, raising=False)
    site.reset_for_tests()
    qwen4_hc.reset_for_tests()
    qwen4_hc_combine.reset_for_tests()
    yield
    site.reset_for_tests()


def _count_stack(monkeypatch) -> dict:
    """Count ``inspect.stack`` calls; the tag contract is "at most one per module"."""
    real = inspect.stack
    counter = {"n": 0}

    def counting(*args, **kwargs):
        counter["n"] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(inspect, "stack", counting)
    return counter


# --------------------------------------------------------------------------- #
# switch
# --------------------------------------------------------------------------- #
def test_switch_defaults_on(monkeypatch) -> None:
    monkeypatch.delenv(site.ENV, raising=False)
    assert site.configure_from_env()["site_tags"] is True
    assert site.enabled() is True


@pytest.mark.parametrize(
    "value,expected",
    [(None, True), ("", True), ("1", True), ("on", True), ("0", False), ("off", False),
     ("nonsense", True)],  # a typo keeps the default instead of silently blinding the dump
)
def test_switch_parses(monkeypatch, value, expected) -> None:
    monkeypatch.delenv(site.ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(site.ENV, value)
    assert site.configure_from_env()["site_tags"] is expected


def test_disabled_is_a_noop_and_never_walks_the_stack(monkeypatch) -> None:
    monkeypatch.setenv(site.ENV, "0")
    site.configure_from_env()
    counter = _count_stack(monkeypatch)
    layer = _FakeLayer(2, "linear_attention")
    for _ in range(50):
        layer.mix_attn(1)
    payload = site.metrics("mix")
    assert payload["tags_enabled"] is False
    assert payload["tagged_calls"] == 0
    assert payload["tag_stack_captures"] == 0
    assert counter["n"] == 0


# --------------------------------------------------------------------------- #
# label resolution
# --------------------------------------------------------------------------- #
def test_attn_calls_are_split_into_gdn_and_gbsa() -> None:
    gdn = _FakeLayer(3, "linear_attention")
    gbsa = _FakeLayer(7, "qwen_sparse_attention")
    gdn.mix_attn(1)
    gdn.mix_attn(128)          # prefill
    gbsa.mix_attn(1)
    payload = site.metrics("mix")
    assert payload["calls_by_site"] == {"gdn": 2, "gbsa": 1, "moe_boundary": 0, "unknown": 0}
    assert payload["calls_by_site_at"] == {"attn": 3, "moe": 0, "final": 0, "unknown": 0}
    assert payload["calls_by_phase"] == {"decode": 2, "prefill": 1}
    assert payload["calls_by_layer"] == {"L3": 2, "L7": 1}
    assert payload["tag_unknown_calls"] == 0


def test_mlp_calls_are_the_moe_boundary() -> None:
    layer = _FakeLayer(4, "linear_attention")
    layer.mix_moe(1)
    layer.mix_moe(8)
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["moe_boundary"] == 2
    assert payload["calls_by_site_at"]["moe"] == 2
    assert payload["calls_by_layer"] == {"L4": 2}


def test_final_mixer_is_moe_boundary_with_layer_minus_one() -> None:
    mixer = _FakeHC(use_combine=False)
    site.arm(mixer, "mix")
    site.record("mix", 1)
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["moe_boundary"] == 1
    assert payload["calls_by_site_at"]["final"] == 1
    assert payload["calls_by_layer"] == {}
    assert payload["tag_unknown_layer_calls"] == 1


def test_mtp_layer_outside_num_hidden_layers_is_layer_minus_one() -> None:
    # The MTP drafter builds a Qwen4ExpDecoderLayer with layer_idx == num_hidden_layers (40).
    # It must not masquerade as a main-model layer in the histogram.
    layer = _FakeLayer(40, "qwen_sparse_attention", total=40)
    layer.mix_attn(1)
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["gbsa"] == 1
    assert payload["calls_by_layer_distinct"] == 0
    assert payload["tag_unknown_layer_calls"] == 1


def test_unresolvable_site_is_unknown_and_cached(monkeypatch) -> None:
    module = _FakeHC()
    counter = _count_stack(monkeypatch)
    site.arm(module, "mix")
    site.record("mix", 1)
    site.arm(module, "mix")
    site.record("mix", 1)
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["unknown"] == 2
    assert payload["tag_unknown_calls"] == 2
    assert payload["calls_by_site_at"]["unknown"] == 2
    # First call resolves (and fails); the second must be a cache hit, not another stack walk.
    assert counter["n"] == 1
    assert payload["tag_stack_captures"] == 1


def test_kind_mismatch_is_unknown_instead_of_cross_attributed() -> None:
    layer = _FakeLayer(1, "linear_attention")
    site.arm(layer.attn_hyper_connection, "mix")
    site.record("combine", 1)  # a combine body must not inherit the armed mix module
    payload = site.metrics("combine")
    assert payload["calls_by_site"]["unknown"] == 1
    assert payload["calls_by_site"]["gdn"] == 0


def test_arm_is_consumed_once_and_never_reused() -> None:
    # Simulates torch.compile execution, where the wrapper's Python never runs but the op body
    # does: the second record has no fresh arm and must be ``unknown``, not the previous layer.
    layer = _FakeLayer(1, "linear_attention")
    layer.mix_attn(1)      # wrapper arm + op body record
    site.record("mix", 1)  # op body, no arm
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["gdn"] == 1
    assert payload["calls_by_site"]["unknown"] == 1


def test_resolver_failure_is_unknown_and_never_raises(monkeypatch) -> None:
    def boom(kind, module):
        raise RuntimeError("a broken frame must not fail the request")

    monkeypatch.setattr(site, "_resolve", boom)
    module = _FakeHC()
    site.arm(module, "mix")
    site.record("mix", 1)
    site.arm(module, "mix")
    site.record("mix", 1)  # cached unknown: the failure is not retried per call
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["unknown"] == 2


def test_one_stack_capture_per_module(monkeypatch) -> None:
    counter = _count_stack(monkeypatch)
    layers = [_FakeLayer(idx, "linear_attention") for idx in range(3)]
    for _ in range(5):
        for layer in layers:
            layer.mix_attn(1)
    payload = site.metrics("mix")
    assert payload["tagged_calls"] == 15
    assert payload["tag_stack_captures"] == 3
    assert counter["n"] == 3


def test_layer_histogram_is_top_n_plus_other() -> None:
    for idx in range(12):
        _FakeLayer(idx, "linear_attention").mix_attn(1)
    payload = site.metrics("mix")
    layers = payload["calls_by_layer"]
    assert len([key for key in layers if key.startswith("L")]) == site.TOP_N_LAYERS
    assert layers["other"] == 12 - site.TOP_N_LAYERS
    assert payload["calls_by_layer_distinct"] == 12


def test_reused_module_id_keeps_the_dead_modules_calls(monkeypatch) -> None:
    """``id`` reuse must not erase counters of calls that already happened.

    The cache is keyed by ``id(module)`` because a module may only pay one stack walk.  When a
    module is torn down (``inspect.stack`` leaves a frame cycle, so that takes a cyclic GC) the
    allocator can hand its address to the next module.  The dead bucket's counters are history:
    overwriting it under-counted ``tagged_calls`` and the layer histogram, which is the flake
    behind ``test_layer_histogram_is_top_n_plus_other`` (R37 §2).  Force the collision; waiting
    for the allocator/GC timing makes the test itself flaky.
    """
    import builtins

    dead = _FakeLayer(3, "linear_attention")
    dead_key = id(dead.attn_hyper_connection)
    dead.mix_attn(1)
    del dead
    gc.collect()                       # the frame cycle from _resolve keeps it alive until now
    assert site._CACHE["mix"][dead_key].ref() is None, "the first module must really be dead"

    live = _FakeLayer(4, "linear_attention")
    real_id = builtins.id
    monkeypatch.setitem(
        site.__dict__, "id",
        lambda obj: dead_key if obj is live.attn_hyper_connection else real_id(obj))

    live.mix_attn(1)                   # same ``id`` as the dead module: a fresh stack walk
    payload = site.metrics("mix")
    assert payload["tagged_calls"] == 2
    assert payload["calls_by_layer"] == {"L3": 1, "L4": 1}


def test_phase_boundary_is_t16() -> None:
    layer = _FakeLayer(0, "linear_attention")
    for t in (1, 16, 17, 3800):
        layer.mix_attn(t)
    payload = site.metrics("mix")
    assert payload["calls_by_phase"] == {"decode": 2, "prefill": 2}
    assert payload["tag_decode_t_max"] == 16


# --------------------------------------------------------------------------- #
# the patched wrappers: OFF is the old body, ON only adds the arming statement
# --------------------------------------------------------------------------- #
def test_off_wrapper_is_the_old_body_and_records_nothing(monkeypatch) -> None:
    monkeypatch.setenv(site.ENV, "0")
    site.configure_from_env()
    monkeypatch.setattr(qwen4_hc, "_mix_impl", lambda module, x, original: ("out", x))
    wrapper = qwen4_hc._make_mix_wrapper()
    text = dis.Bytecode(wrapper).dis()
    assert "is_compiling" not in text and "arm" not in text
    assert wrapper(_FakeHC(), "x") == ("out", "x")
    assert site.metrics("mix")["tagged_calls"] == 0


def test_on_wrapper_arms_before_the_impl(monkeypatch) -> None:
    site.configure_from_env()  # default on

    def fake_impl(module, x, original):
        site.record("mix", 1)  # what _serve does in production
        return ("out", x)

    monkeypatch.setattr(qwen4_hc, "_mix_impl", fake_impl)
    wrapper = qwen4_hc._make_mix_wrapper()
    text = dis.Bytecode(wrapper).dis()
    assert "is_compiling" in text and "arm" in text

    class _Layer(_FakeLayer):
        def call_mix(self, fn, x):
            return fn(self.attn_hyper_connection, x)

    layer = _Layer(2, "linear_attention")
    layer.call_mix(wrapper, "x")
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["gdn"] == 1
    assert payload["calls_by_layer"] == {"L2": 1}


def test_combine_wrapper_arms_and_the_op_body_records(monkeypatch) -> None:
    site.configure_from_env()
    layer = _FakeLayer(5, "linear_attention")

    def fake_impl(module, hidden, block, injection, original):
        site.record("combine", 1)  # the custom-op body in production
        return "ok"

    monkeypatch.setattr(qwen4_hc_combine, "_combine_impl", fake_impl)
    wrapper = qwen4_hc_combine._make_combine_wrapper()

    class _Layer(_FakeLayer):
        def call_combine(self, fn):
            return fn(self.mlp_hyper_connection, None, None, None)

    layer = _Layer(5, "linear_attention")
    assert layer.call_combine(wrapper) == "ok"
    payload = site.metrics("combine")
    assert payload["calls_by_site"]["moe_boundary"] == 1
    assert payload["calls_by_layer"] == {"L5": 1}


def test_mix_op_body_tags_the_layer_through_the_installed_wrapper(monkeypatch) -> None:
    """End to end through the real custom-op body: wrapper -> _mix_impl -> _serve -> record."""
    import torch

    site.configure_from_env()
    qwen4_hc._register_ops()
    qwen4_hc._JUDGED = True  # this test is about tagging, not the first-call probe
    qwen4_hc._MODE = qwen4_hc._MODE_FROZEN = "auto"
    monkeypatch.setattr(qwen4_hc._fuse_channel, "armed", lambda: False)

    # ``fold`` joined ``hc_mix``'s keyword list with the epilogue fold ("L1", default off): the
    # op body always passes it (``None`` when nothing was deferred), so the stub must accept it.
    def fake_kernel(x, down, up, gamma, eps, gate, narrow=False, rstd=None, fold=None):
        t = int(x.shape[0])
        return (
            torch.zeros((t, 2048), dtype=torch.bfloat16),
            torch.zeros((t, 4), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(qwen4_hc._kernel, "hc_mix", fake_kernel)

    wrapper = qwen4_hc._make_mix_wrapper()

    class _Residual(_FakeResidualModule):
        pass

    _Residual.mix = wrapper  # the class method ``install()`` would replace

    class _Layer(_FakeLayer):
        def forward(self, hidden_states):
            return self.attn_hyper_connection.mix(hidden_states)

    layer = _Layer(9, "linear_attention")
    layer.attn_hyper_connection = _Residual()

    x = torch.zeros((1, 8192), dtype=torch.bfloat16)
    out = layer.forward(x)
    assert out[0] is x  # handle identity: the operator contract
    payload = site.metrics("mix")
    assert payload["calls_by_site"]["gdn"] == 1
    assert payload["calls_by_layer"] == {"L9": 1}
    assert payload["calls_by_phase"] == {"decode": 1, "prefill": 0}


def test_metrics_blocks_expose_the_tag_view() -> None:
    for payload in (qwen4_hc.metrics(), qwen4_hc_combine.metrics()):
        assert {"calls_by_site", "calls_by_layer", "calls_by_phase", "tag_stack_captures",
                "tags_enabled", "tag_unknown_calls"} <= set(payload)
        assert payload["calls_by_site"] == {"gdn": 0, "gbsa": 0, "moe_boundary": 0,
                                            "unknown": 0}


def test_clear_arm_drops_a_stale_module() -> None:
    # The redundant combine entry point has no module: it clears the arm so its op body counts
    # ``unknown`` instead of inheriting the module of the previous call.
    site.arm(_FakeHC(), "combine")
    site.clear_arm("combine")
    site.record("combine", 1)
    payload = site.metrics("combine")
    assert payload["calls_by_site"]["unknown"] == 1
    assert payload["calls_by_site"]["moe_boundary"] == 0
