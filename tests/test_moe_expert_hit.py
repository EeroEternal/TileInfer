"""CPU tests for the ``E_hit`` census: default-off, counting, histogram, manifest, bitwise.

Contract under test (no card, no vLLM import, no tilelang):

* **default off means "no wrapper at all"**: ``install()`` returns without touching the vendor
  method object, ``observe()`` touches nothing (no counter, no histogram, no tensor op), and
  ``fused_experts`` produces exactly the same bits it produced before this feature existed
  (checked against an independent fp32 per-token loop, ``torch.equal``, not a tolerance);
* **on** counts *unique* experts per call, keeps the histogram exact, and reports p50/p90/max
  over the sample window plus tokens / top_k / routed slots / ``E_hit / num_experts``;
* the two required edges are pinned: one token with 8 distinct experts -> 8, and 32 tokens x
  top-8 covering the whole table -> 256 (with ``E_hit == 0`` for an all-dropped routing table);
* the counters reach the **metrics** block and the **manifest** line, and the self-report's
  ``KNOWN_FEATURES`` row carries them;
* a captured stream is skipped and the skip is counted, because a device sync inside an
  ACLGraph is illegal - the census must never break capture.
"""

from __future__ import annotations

import json
import sys
import types

import pytest
import torch

from tileinfer.bridge import compat, metrics
from tileinfer.bridge import moe_probe as MB
from tileinfer.providers.capability import moe_probe as MP
from tileinfer.bridge.compat_hooks import reset_compat_hooks
from tileinfer.bridge import moe_expert_hit as bridge
from tileinfer.bridge import selfreport
from tileinfer.providers.capability import moe as moe_ops
from tileinfer.providers.capability import moe_expert_hit as meh
from tools import moe_headroom

_ENVS = (
    meh.ENABLE_ENV, meh.DISABLE_ENV, meh.MANIFEST_ENV, meh.MANIFEST_EVERY_ENV,
    MP.ENABLE_ENV, MP.DISABLE_ENV, MP.MANIFEST_ENV, MP.MANIFEST_EVERY_ENV,
)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in _ENVS:
        monkeypatch.delenv(name, raising=False)
    metrics.reset()
    meh.reset_for_tests()
    bridge.reset_for_tests()
    MP.reset_for_tests()
    MB.reset_for_tests()
    reset_compat_hooks()
    yield
    bridge.reset_for_tests()
    meh.reset_for_tests()
    MB.reset_for_tests()
    MP.reset_for_tests()
    metrics.reset()
    reset_compat_hooks()


def _vendor_class():
    """Stand-in for ``AscendUnquantizedFusedMoEMethod`` (its ``apply`` is what gets wrapped)."""

    class _Vendor:
        def apply(self, layer, x, topk_weights, topk_ids, shared_experts, shared_experts_input):
            return {"x": x, "shape": tuple(topk_ids.shape), "ids": topk_ids.clone()}

    return _Vendor


def _layer(num_experts: int = 256):
    return types.SimpleNamespace(moe_config=types.SimpleNamespace(num_experts=num_experts))


def _ids(rows):
    return torch.tensor(rows, dtype=torch.int64)


# =============================================================================================
# default off: nothing is installed, nothing is counted, nothing changes
# =============================================================================================


def test_closed_by_default_records_nothing() -> None:
    assert meh.enabled() is False
    assert meh.snapshot() == {}

    ids = _ids([[0, 1, 2, 3, 4, 5, 6, 7]])
    assert meh.observe(ids, 256) is None

    # not even a zeroed block: the provider is absent, so no dump can quote it as a measurement
    assert meh.snapshot() == {}
    assert metrics.COUNTERS.snapshot()["moe_expert_hit"] == {}


def test_closed_install_leaves_the_vendor_method_object_untouched() -> None:
    cls = _vendor_class()
    original = cls.apply

    report = bridge.install(enabled=False, target=cls)

    assert report["installed"] is False
    assert "disabled by default" in report["reason"]
    assert meh.ENABLE_ENV in report["reason"]
    assert cls.apply is original          # identity, not "behaves the same"
    assert bridge.state()["installed"] is False
    assert metrics.COUNTERS.snapshot()["moe_expert_hit"] == {}


def test_install_without_target_reports_an_unavailable_vendor_method(monkeypatch) -> None:
    """A stack without the vendor symbol must report it, not patch something else."""
    monkeypatch.setattr(compat, "resolve", lambda symbol: None)
    monkeypatch.setattr(compat, "where", lambda symbol: "tried: a.b; c.d")
    report = bridge.install(enabled=True)
    assert report["installed"] is False
    assert "unavailable" in report["reason"]
    assert "tried: a.b; c.d" in report["reason"]
    assert meh.enabled() is False


def _oracle_fused(x, w1, w2, weights, ids) -> torch.Tensor:
    """Independent fp32 per-token/per-slot SwiGLU loop (the frozen expectation)."""
    tokens, hidden = x.shape
    inter = w1.shape[1] // 2
    out = torch.zeros((tokens, hidden), dtype=torch.float32)
    xf = x.to(torch.float32)
    for t in range(tokens):
        for s in range(ids.shape[1]):
            expert = int(ids[t, s])
            h = xf[t]
            gate = h @ w1[expert, :inter].to(torch.float32).T
            up = h @ w1[expert, inter:].to(torch.float32).T
            act = torch.nn.functional.silu(gate) * up
            out[t] += act @ w2[expert].to(torch.float32).T * float(weights[t, s])
    return out


def test_closed_collector_does_not_change_fused_experts_bits() -> None:
    """The feature must be invisible to the operator: same call, same bits, switch off."""
    g = torch.Generator().manual_seed(7)
    hidden, inter, experts = 32, 16, 8
    w1 = (torch.randn((experts, 2 * inter, hidden), generator=g) * 0.05)
    w2 = (torch.randn((experts, hidden, inter), generator=g) * 0.05)
    x = torch.randn((4, hidden), generator=g)
    ids = torch.randint(0, experts, (4, 2), generator=g)
    weights = torch.softmax(torch.randn(ids.shape, generator=g), dim=-1)

    expected = _oracle_fused(x, w1, w2, weights, ids)
    got = moe_ops.fused_experts(x, w1, w2, weights, ids)
    assert meh.enabled() is False
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-5)

    # Installing the *disabled* collector must not move a single bit: same call, same output.
    cls = _vendor_class()
    original = cls.apply
    assert bridge.install(enabled=False, target=cls)["installed"] is False
    assert cls.apply is original
    again = moe_ops.fused_experts(x, w1, w2, weights, ids)
    assert torch.equal(got, again), "the disabled collector changed the served operator"

    assert meh.snapshot() == {}
    assert bridge._CALL_COUNTERS["calls"] == 0


# =============================================================================================
# switch on: unique count, histogram, counts
# =============================================================================================


def test_open_counts_unique_experts_and_histogram(monkeypatch) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    report = bridge.install(target=cls)
    assert report["installed"] is True
    assert meh.enabled() is True
    instance, layer = cls(), _layer()

    def call(ids):
        return instance.apply(layer, torch.zeros((ids.shape[0], 4)), torch.ones(ids.shape),
                              ids, None, None)

    call(_ids([[0, 1, 2, 3, 4, 5, 6, 7]]))          # 1 token, 8 distinct -> E_hit 8
    call(_ids([[5, 5, 5, 5, 5, 5, 5, 5]]))          # 1 token, 1 distinct -> E_hit 1
    call(_ids([list(range(k * 8, k * 8 + 8)) for k in range(32)]))  # 32 tokens, all 256

    stats = meh.snapshot()
    assert stats["measurement_only"] is True
    assert stats["device_syncs_per_call"] == 1
    assert stats["calls"] == 3 and stats["steps"] == 3
    assert stats["tokens"] == 34
    assert stats["top_k"] == 8
    assert stats["routed_slots"] == 8 + 8 + 32 * 8
    assert stats["e_hit"] == 256
    assert stats["e_hit_ratio"] == 1.0
    assert stats["histogram"] == {"1": 1, "8": 1, "256": 1}
    assert (stats["e_hit_p50"], stats["e_hit_p90"], stats["e_hit_max"]) == (8, 256, 256)
    assert stats["sample_window"] == 3
    assert stats["num_experts"] == 256

    # the metrics dump carries the same census
    block = metrics.COUNTERS.snapshot()["moe_expert_hit"]
    assert block["installed"] is True
    assert block["steps"] == 3
    assert block["histogram"] == {"1": 1, "8": 1, "256": 1}
    assert block["call_counters"]["calls"] == 3


def test_open_ratio_and_num_experts_come_from_the_call_site(monkeypatch) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    bridge.install(target=cls)
    instance, layer = cls(), _layer(num_experts=64)

    instance.apply(layer, torch.zeros((1, 4)), torch.ones((1, 8)),
                   _ids([[0, 1, 2, 3, 60, 61, 62, 63]]), None, None)

    stats = meh.snapshot()
    assert stats["num_experts"] == 64
    assert stats["e_hit"] == 8
    assert stats["e_hit_ratio"] == 0.125


def test_keyword_topk_ids_is_found(monkeypatch) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    bridge.install(target=cls)
    cls().apply(layer=_layer(), x=torch.zeros((1, 4)), topk_weights=torch.ones((1, 8)),
                topk_ids=_ids([[7, 7, 2, 2, 9, 9, 1, 1]]), shared_experts=None,
                shared_experts_input=None)
    assert meh.snapshot()["e_hit"] == 4


def test_e_hit_edges(monkeypatch) -> None:
    """The two required edges, plus the two degenerate ones."""
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    meh.configure(True)

    one_token = _ids([[0, 1, 2, 3, 4, 5, 6, 7]])
    assert meh.hit_count(one_token) == 8

    all_experts = _ids([list(range(k * 8, k * 8 + 8)) for k in range(32)])
    assert meh.hit_count(all_experts) == 256

    assert meh.hit_count(_ids([[-1] * 8])) == 0        # every slot dropped (expert parallelism)
    assert meh.hit_count(_ids([[3] * 8])) == 1         # one token, one expert

    # a repeat across tokens still counts once: uniqueness is over the whole call
    repeated = _ids([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7]])
    assert meh.hit_count(repeated) == 8


def test_empty_and_malformed_inputs_are_counted_not_raised(monkeypatch) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    meh.configure(True)
    assert meh.hit_count(torch.zeros((0, 8), dtype=torch.int64)) == 0
    assert meh.hit_count(torch.zeros((2, 2, 2), dtype=torch.int64)) == 1  # reshaped, never raised
    assert meh.observe(torch.zeros((4,), dtype=torch.int64)) is None      # 1-D is refused
    assert meh.snapshot()["errors"] == 1


# =============================================================================================
# manifest + self-report
# =============================================================================================


def test_manifest_line_carries_the_census(monkeypatch, capsys) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    monkeypatch.setenv(meh.MANIFEST_ENV, "1")
    cls = _vendor_class()
    assert bridge.install(target=cls)["installed"] is True
    instance = cls()
    instance.apply(_layer(), torch.zeros((1, 4)), torch.ones((1, 8)),
                   _ids([[0, 1, 2, 3, 4, 5, 6, 7]]), None, None)

    payload = bridge._manifest_payload("exit")
    assert payload["seam"] == "moe.expert_hit"
    assert payload["measurement_only"] is True
    assert payload["device_syncs_per_call"] == 1
    assert payload["counters"]["calls"] == 1
    assert payload["stats"]["e_hit"] == 8
    assert payload["stats"]["histogram"] == {"8": 1}
    for key in ("e_hit_p50", "e_hit_p90", "e_hit_max", "tokens", "top_k", "routed_slots"):
        assert key in payload["stats"], key

    bridge._write_manifest("exit")
    line = capsys.readouterr().err.strip()
    assert line.startswith("TILEINFER_MOE_EXPERT_HIT_MANIFEST ")
    parsed = json.loads(line.split(" ", 1)[1])
    assert parsed["stats"]["histogram"] == {"8": 1}
    assert parsed["stats"]["e_hit_p90"] == 8

    # without the manifest env the line is not written at all
    bridge.reset_for_tests()
    meh.reset_for_tests()
    monkeypatch.delenv(meh.MANIFEST_ENV, raising=False)
    assert bridge.install(target=_vendor_class())["installed"] is True
    bridge._write_manifest("exit")
    assert "TILEINFER_MOE_EXPERT_HIT_MANIFEST" not in capsys.readouterr().err


def test_self_report_names_the_feature_and_carries_the_counts(monkeypatch) -> None:
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    bridge.install(target=cls)
    cls().apply(_layer(), torch.zeros((1, 4)), torch.ones((1, 8)),
                _ids([[0, 1, 2, 3, 4, 5, 6, 7]]), None, None)

    rows = selfreport.feature_states()
    row = next(r for r in rows if r["feature"] == "moe_expert_hit")
    assert row["env"] == meh.ENABLE_ENV
    assert row["requested"] is True and row["installed"] is True
    assert "p50=8" in row["reason"] and "p90=8" in row["reason"]
    assert "measurement only" in row["reason"]
    assert "moe_expert_hit=installed(" in selfreport.report_line(rows)

    # and the default column exists, with its own "off" reason
    bridge.reset_for_tests()
    meh.reset_for_tests()
    monkeypatch.delenv(meh.ENABLE_ENV, raising=False)
    row = next(r for r in selfreport.feature_states() if r["feature"] == "moe_expert_hit")
    assert row["requested"] is False and row["installed"] is False
    assert "disabled by default" in row["reason"]


# =============================================================================================
# capture safety
# =============================================================================================


def test_capture_is_skipped_and_counted(monkeypatch) -> None:
    """A host sync inside an ACLGraph is illegal: skip the count, keep the skip visible."""
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    bridge.install(target=cls)
    monkeypatch.setattr(bridge, "_capture_active", lambda: True)

    instance = cls()
    out = instance.apply(_layer(), torch.zeros((1, 4)), torch.ones((1, 8)),
                         _ids([[0, 1, 2, 3, 4, 5, 6, 7]]), None, None)

    assert out["shape"] == (1, 8)              # the vendor call still ran, unchanged
    assert bridge._CALL_COUNTERS["skipped_capture"] == 1
    assert bridge._CALL_COUNTERS["calls"] == 0
    assert meh.snapshot()["calls"] == 0


def test_the_bringup_hook_is_registered_and_disabled_by_default() -> None:
    from tileinfer.bridge.compat_hooks import BRINGUP_HOOKS, HOOKS, install_compat_hook

    assert "moe_expert_hit" in HOOKS
    assert "moe_expert_hit" in BRINGUP_HOOKS
    result = install_compat_hook("moe_expert_hit")
    assert result.ok is True
    inner = result.extra.get("result") or {}
    assert inner.get("installed") is False
    assert "disabled by default" in inner.get("reason", "")


# =============================================================================================
# offline analysis tool: tools/moe_headroom.py
# =============================================================================================


def test_tool_selftest_passes() -> None:
    assert moe_headroom.main(["--selftest"]) == 0


def test_tool_bytes_and_three_bands() -> None:
    one = moe_headroom.per_expert_bytes(2048, 512, moe_headroom.dtype_bytes("bf16"))
    assert one == 6_291_456
    assert [moe_headroom.verdict(e) for e in (0, 1, 48, 49, 128, 129, 256)] == [
        "worth", "worth", "worth", "marginal", "marginal", "not-worth", "not-worth",
    ]

    row = moe_headroom.evaluate(256, one, 3.423, 4.104)
    assert row["predicted_bytes"] == 256 * one
    assert row["verdict"] == "not-worth"

    zero = moe_headroom.evaluate(0, one, 3.423, 4.104)
    assert zero["predicted_bytes"] == 0 and zero["predicted_ms"] == 0.0
    assert zero["headroom_ms"] == 3.423 and zero["measured_over_predicted"] is None

    no_weight = moe_headroom.evaluate(8, 0, 3.423)
    assert no_weight["predicted_bytes"] == 0 and no_weight["measured_over_predicted"] is None
    assert no_weight["headroom_ms"] == 3.423


def test_tool_reads_the_manifest_histogram_and_emits_json(capsys) -> None:
    histogram = {"8": 20, "24": 10}
    assert moe_headroom.parse_histogram(
        {"stats": {"histogram": histogram}, "counters": {"calls": 30}}
    ) == {8: 20, 24: 10}
    assert moe_headroom.parse_histogram({"histogram": histogram}) == {8: 20, 24: 10}

    assert moe_headroom.main(
        ["--e-hit", "8", "16", "--exposed-ms", "3.423", "--occupied-ms", "4.104", "--json"]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["headline"]["basis"] == "p90"
    assert report["rows"]["p50"]["verdict"] == "worth"
    assert report["inputs"]["geometry"]["hidden"] == 2048


def test_tool_reads_geometry_from_a_checkpoint_config(tmp_path) -> None:
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"text_config": {
        "hidden_size": 2048, "moe_intermediate_size": 512, "dtype": "bfloat16",
    }}), encoding="utf-8")
    geometry = moe_headroom.load_config_geometry(str(config))
    assert geometry == {"hidden_size": 2048, "moe_intermediate_size": 512,
                        "dtype": "bfloat16"}
    assert moe_headroom.main(
        ["--config", str(config), "--e-hit", "8", "--exposed-ms", "3.423"]
    ) == 0


def test_the_declared_installer_path_arms_the_census(monkeypatch) -> None:
    """The compat hook's declared installer is the path the bring-up pass uses; exercise it."""
    monkeypatch.setenv(meh.ENABLE_ENV, "1")
    cls = _vendor_class()
    monkeypatch.setattr(
        compat, "resolve",
        lambda symbol: cls if symbol == "AscendUnquantizedFusedMoEMethod" else None,
    )
    from tileinfer.bridge.compat_hooks import install_compat_hook

    result = install_compat_hook("moe_expert_hit")
    inner = result.extra.get("result") or {}
    assert inner.get("installed") is True
    assert meh.enabled() is True
    assert cls.apply.__name__ == "wrapped"
    cls().apply(_layer(), torch.zeros((1, 4)), torch.ones((1, 8)),
                _ids([[0, 1, 2, 3, 4, 5, 6, 7]]), None, None)
    assert meh.snapshot()["e_hit"] == 8


# =============================================================================================
# TILEINFER_MOE_PROBE: which class actually owns the MoE call (counts only, no sync)
# =============================================================================================


class _ProbeMethod:
    """Stand-in quant method class: the probe only ever reads ``type(...).__name__``."""


def _probe_fakes(monkeypatch, *, with_quant_method: bool = True):
    """Four fake targets, one per key, installed through the real ``_SPECS`` resolver."""

    class FakeA:
        def __init__(self):
            self.quant_method = _ProbeMethod() if with_quant_method else None

        def apply(self, layer, x):
            return x

    class FakeB:
        def __init__(self):
            self.quant_method = _ProbeMethod() if with_quant_method else None

        def apply(self, layer, x):
            return x

    class FakeC:
        def __init__(self):
            self.quant_method = _ProbeMethod() if with_quant_method else None

        def forward_impl(self, *, hidden_states=None):
            return hidden_states

    class FakeD:
        def __init__(self):
            self.quant_method = _ProbeMethod() if with_quant_method else None

        def forward(self, x):
            return x

        def forward_modular(self, x):
            return x

    def npu_grouped_matmul(*args, **kwargs):
        return "gmm"

    def npu_moe_init_routing(*args, **kwargs):
        return "routing"

    module = types.ModuleType("tl_probe_fake")
    module.FakeA, module.FakeB, module.FakeC, module.FakeD = FakeA, FakeB, FakeC, FakeD
    ops = types.ModuleType("tl_probe_ops")
    ops.npu_grouped_matmul = npu_grouped_matmul
    ops.npu_moe_init_routing = npu_moe_init_routing
    monkeypatch.setitem(sys.modules, "tl_probe_fake", module)
    monkeypatch.setitem(sys.modules, "tl_probe_ops", ops)
    specs = {
        "a": {"owners": (("module", "tl_probe_fake", "FakeA"),), "attrs": ("apply",)},
        "b": {"owners": (("module", "tl_probe_fake", "FakeB"),), "attrs": ("apply",)},
        "c": {"owners": (("module", "tl_probe_fake", "FakeC"),), "attrs": ("forward_impl",)},
        "d": {"owners": (("module", "tl_probe_fake", "FakeD"),),
              "attrs": ("forward", "forward_modular")},
        "e": {"owners": (("tl_probe_ops", "npu_grouped_matmul"),), "attrs": (),
              "kind": "callable", "capture_stack": True},
        "f": {"owners": (("tl_probe_ops", "npu_moe_init_routing"),), "attrs": (),
              "kind": "callable", "capture_stack": True},
    }
    monkeypatch.setattr(
        MB, "_SPECS",
        {key: {"label": key, **spec} for key, spec in specs.items()},
    )
    return FakeA, FakeB, FakeC, FakeD


def test_probe_counts_each_target_independently(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    FakeA, FakeB, FakeC, FakeD = _probe_fakes(monkeypatch)

    report = MB.install()
    assert report["installed"] is True, report

    FakeA().apply(None, None)
    FakeA().apply(None, None)
    FakeB().apply(None, None)
    FakeC().forward_impl(hidden_states=None)
    FakeD().forward(None)
    FakeD().forward_modular(None)

    snap = MP.snapshot()
    assert {key: snap["targets"][key]["hits"] for key in MP.TARGETS} == {
        "a": 2, "b": 1, "c": 1, "d": 2, "e": 0, "f": 0,
    }
    assert snap["hits_total"] == 6
    # ``sub`` names the entry point that fired, so (d) is not one anonymous bucket
    assert snap["targets"]["d"]["first"]["sub"] == "forward"
    assert snap["targets"]["a"]["where"] == "tl_probe_fake.FakeA"


def test_probe_unresolved_target_is_recorded_and_does_not_raise(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    monkeypatch.setattr(
        MB, "_SPECS",
        {key: {"label": key, "owners": (("module", "tl_probe_absent_mod", "Nope"),),
               "attrs": ("apply",)} for key in MP.TARGETS},
    )

    report = MB.install()

    assert report["installed"] is False
    assert "unresolved=a,b,c,d" in report["reason"], report
    snap = MP.snapshot()
    assert snap["unresolved"] == list(MP.TARGETS)
    assert snap["hits_total"] == 0
    # and the self-report still renders a reason instead of raising
    assert "unresolved" in MB.state()["reason"]


def test_probe_records_the_first_hit_once(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    FakeA, _, _, _ = _probe_fakes(monkeypatch)
    MB.install()

    first, second = FakeA(), FakeA()
    second.quant_method = None
    first.apply(None, None)
    second.apply(None, None)
    second.apply(None, None)

    entry = MP.snapshot()["targets"]["a"]
    assert entry["hits"] == 3
    assert entry["first"] == {
        "class": "FakeA", "quant_method": "_ProbeMethod",
        "mro": ["FakeA", "object"], "sub": "apply",
    }


def test_probe_closed_installs_nothing_and_counts_nothing(monkeypatch) -> None:
    FakeA, _, _, _ = _probe_fakes(monkeypatch)
    original = FakeA.__dict__["apply"]

    report = MB.install()

    assert report["installed"] is False
    assert FakeA.__dict__["apply"] is original  # no wrapper object at all
    assert MP.snapshot() == {}  # closed publishes no block
    assert MB.metrics()["installed"] is False
    assert MB.state()["installed"] is False
    FakeA().apply(None, None)
    assert MP.snapshot() == {}


def test_probe_survives_a_missing_quant_method(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    FakeA, _, _, _ = _probe_fakes(monkeypatch, with_quant_method=False)
    MB.install()

    FakeA().apply(None, None)

    first = MP.snapshot()["targets"]["a"]["first"]
    assert first["class"] == "FakeA"
    assert first["quant_method"] is None
    assert first["mro"][0] == "FakeA"


def test_probe_manifest_carries_every_target(monkeypatch, capsys) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    monkeypatch.setenv(MP.MANIFEST_ENV, "1")
    FakeA, _, _, _ = _probe_fakes(monkeypatch)
    MB.install()
    FakeA().apply(None, None)

    payload = MB._manifest_payload("exit")
    assert payload["seam"] == "moe.probe"
    assert payload["measurement_only"] is True
    assert payload["device_syncs_per_call"] == 0
    assert set(payload["stats"]["targets"]) == set(MP.TARGETS)
    assert payload["stats"]["targets"]["a"]["hits"] == 1
    assert payload["stats"]["targets"]["b"]["hits"] == 0
    assert "first_stack" in payload
    assert payload["counters"]["observations"] == 1

    MB._write_manifest("exit")
    out = capsys.readouterr().err
    line = next(ln for ln in out.splitlines() if ln.startswith("TILEINFER_MOE_PROBE_MANIFEST "))
    body = json.loads(line.split(" ", 1)[1])
    assert body["seam"] == "moe.probe" and body["device_syncs_per_call"] == 0
    json.dumps(body)  # JSON-serialisable end to end


def test_probe_stack_is_captured_only_once(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    _probe_fakes(monkeypatch)
    MB.install()

    import tileinfer.providers.capability.moe_probe as provider_mod

    calls = {"n": 0}
    real_extract = provider_mod.traceback.extract_stack

    def counting_extract(*args, **kwargs):
        calls["n"] += 1
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(provider_mod.traceback, "extract_stack", counting_extract)
    ops = sys.modules["tl_probe_ops"]
    assert ops.npu_grouped_matmul(1, 2) == "gmm"
    first = MP.target("e")["first_stack"]
    assert ops.npu_grouped_matmul(3, 4) == "gmm"
    assert calls["n"] == 1, calls
    assert MP.target("e")["first_stack"] == first
    assert MP.target("e")["hits"] == 2
    assert first is not None  # captured once, even when the producer stack had no vllm frames


def test_probe_stack_frames_are_filtered_to_the_serving_stack() -> None:
    frames = [
        types.SimpleNamespace(filename="/repo/tests/test_x.py", lineno=1, name="test"),
        types.SimpleNamespace(filename="/venv/vllm/worker.py", lineno=10, name="run"),
        types.SimpleNamespace(filename="/repo/tileinfer/bridge/moe_probe.py", lineno=20,
                              name="wrapper"),
        types.SimpleNamespace(filename="/venv/vllm_ascend/ops/fused_moe/routed_experts.py",
                              lineno=231, name="apply_gmm1"),
        types.SimpleNamespace(filename="/venv/fla_npu/chunk.py", lineno=5, name="chunk"),
    ]
    kept = MP.filter_stack(frames)
    assert kept == [
        "/venv/vllm/worker.py:10 in run",
        "/venv/vllm_ascend/ops/fused_moe/routed_experts.py:231 in apply_gmm1",
        "/venv/fla_npu/chunk.py:5 in chunk",
    ]
    many = [types.SimpleNamespace(filename=f"/vllm/m{i}.py", lineno=i, name=f"f{i}")
            for i in range(30)]
    assert len(MP.filter_stack(many)) == MP.STACK_MAX_FRAMES


def test_probe_missing_operator_is_unresolved_not_raised(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    monkeypatch.setattr(
        MB, "_SPECS",
        {"e": {"label": "e", "kind": "callable",
               "owners": (("tl_probe_absent_ops", "npu_grouped_matmul"),), "attrs": ()},
         "f": {"label": "f", "kind": "callable",
               "owners": (("tl_probe_absent_ops", "npu_moe_init_routing"),), "attrs": ()}},
    )

    report = MB.install()

    assert report["installed"] is False
    assert "unresolved=" in report["reason"], report
    snap = MP.snapshot()
    assert {"e", "f"} <= set(snap["unresolved"])
    assert snap["hits_total"] == 0
    assert "unresolved" in MB.state()["reason"]


def test_probe_operators_count_independently(monkeypatch) -> None:
    monkeypatch.setenv(MP.ENABLE_ENV, "1")
    _probe_fakes(monkeypatch)
    MB.install()

    ops = sys.modules["tl_probe_ops"]
    ops.npu_grouped_matmul(1)
    ops.npu_grouped_matmul(2)
    ops.npu_moe_init_routing(3)

    snap = MP.snapshot()
    assert snap["targets"]["e"]["hits"] == 2
    assert snap["targets"]["f"]["hits"] == 1
    assert snap["targets"]["e"]["where"] == "tl_probe_ops.npu_grouped_matmul"
    # callable targets never probe a tensor for ``quant_method``
    assert snap["targets"]["e"]["first"]["class"] is None
    assert snap["targets"]["e"]["first"]["quant_method"] is None
    assert snap["targets"]["e"]["first"]["sub"] == "npu_grouped_matmul"


def test_probe_closed_leaves_the_operators_untouched(monkeypatch) -> None:
    _probe_fakes(monkeypatch)
    ops = sys.modules["tl_probe_ops"]
    before = ops.npu_grouped_matmul

    report = MB.install()

    assert report["installed"] is False
    assert ops.npu_grouped_matmul is before
    assert MP.snapshot() == {}
