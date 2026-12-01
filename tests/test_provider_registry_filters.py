"""Registry helpers filter by lifecycle, not just by origin."""

from __future__ import annotations

from tileinfer.contracts.capabilities import Capability, ProviderSpec
from tileinfer.providers.catalog import ROUTE_O_PROVIDERS
from tileinfer.providers.global_ import GLOBAL_PROVIDERS
from tileinfer.providers.registry import (
    candidate_providers,
    global_provider,
    records_for,
    route_providers,
    vendor_provider,
)


def _spec(name: str, status: str, capability: Capability = Capability.STATE_LINEAR) -> ProviderSpec:
    return ProviderSpec(
        capability=capability,
        name=name,
        impl="tileinfer.providers.capability.state.short_conv:ShortConvState",
        source="tileinfer",
        graphable=False,
        covers={"mixer": "short_conv"},
        status=status,
        evidence="unit-test-only",
        delete_when="test",
    )


def test_global_provider_only_returns_defaults(monkeypatch) -> None:
    candidate = _spec("test.candidate", "candidate")
    monkeypatch.setitem(GLOBAL_PROVIDERS, candidate.name, candidate)
    assert global_provider(Capability.STATE_LINEAR) is None

    default = _spec("test.default", "default")
    monkeypatch.setitem(GLOBAL_PROVIDERS, default.name, default)
    assert global_provider(Capability.STATE_LINEAR) is default


def test_route_providers_skip_candidate_entries(monkeypatch) -> None:
    monkeypatch.setitem(
        ROUTE_O_PROVIDERS,
        "test.route_candidate",
        _spec("test.route_candidate", "candidate"),
    )
    names = {provider.name for provider in route_providers(Capability.STATE_LINEAR)}
    assert "tileinfer.short_conv" in names
    assert "test.route_candidate" not in names


def test_candidates_are_visible_but_not_selectable() -> None:
    candidates = candidate_providers(Capability.STATE_LINEAR)
    assert candidates
    assert all(provider.status == "candidate" for provider in candidates)
    records = {record.name: record for record in records_for(Capability.STATE_LINEAR)}
    assert records["tileinfer.mamba2_state"].selectable is False


def test_vendor_provider_returns_the_baseline() -> None:
    provider = vendor_provider(Capability.ATTENTION_FULL)
    assert provider is not None
    assert provider.name == "vllm_ascend.attention"


def _attn_spec(name: str, head_dim: int, *, priority: int = 0) -> ProviderSpec:
    return ProviderSpec(
        capability=Capability.ATTENTION_FULL,
        name=name,
        impl="tileinfer.providers.capability.moe",
        source="tileinfer",
        graphable=True,
        covers={"head_dim": head_dim},
        priority=priority,
        evidence="unit-test-only",
        delete_when="test",
    )


def _env():
    from tileinfer.resolve.probe import Environment

    return Environment(
        vllm="0.23.0",
        vllm_ascend="0.23.0",
        python="3.12",
        torch="2.10.0",
        device_type="A5",
        has_vendor=True,
    )


def test_a_capability_can_have_several_global_defaults(monkeypatch) -> None:
    from tileinfer.providers.registry import global_providers

    narrow = _attn_spec("test.attn128", 128)
    wide = _attn_spec("test.attn256", 256)
    monkeypatch.setitem(GLOBAL_PROVIDERS, narrow.name, narrow)
    monkeypatch.setitem(GLOBAL_PROVIDERS, wide.name, wide)
    names = {provider.name for provider in global_providers(Capability.ATTENTION_FULL)}
    assert {"test.attn128", "test.attn256"} <= names


def test_shape_cover_selects_the_matching_provider_and_ignores_the_other(monkeypatch) -> None:
    from tileinfer.manifests import QWEN3_6
    from tileinfer.resolve.decide import decide

    # Qwen3.6 full attention has head_dim=256; the 128 provider must not match.
    wide = _attn_spec("test.attn256", 256)
    narrow = _attn_spec("test.attn128", 128, priority=99)
    monkeypatch.setitem(GLOBAL_PROVIDERS, wide.name, wide)
    monkeypatch.setitem(GLOBAL_PROVIDERS, narrow.name, narrow)
    plan, _ = decide(QWEN3_6, _env())
    selected = plan.selection(Capability.ATTENTION_FULL.value)
    assert selected is not None
    assert selected.provider == "test.attn256"


def test_priority_breaks_a_tie_between_matching_providers(monkeypatch) -> None:
    from tileinfer.manifests import QWEN3_6
    from tileinfer.resolve.decide import decide

    low = _attn_spec("test.attn_low", 256, priority=0)
    high = _attn_spec("test.attn_high", 256, priority=10)
    monkeypatch.setitem(GLOBAL_PROVIDERS, low.name, low)
    monkeypatch.setitem(GLOBAL_PROVIDERS, high.name, high)
    plan, _ = decide(QWEN3_6, _env())
    assert plan.selection(Capability.ATTENTION_FULL.value).provider == "test.attn_high"


def test_an_unmatched_shape_falls_back_to_the_vendor(monkeypatch) -> None:
    from tileinfer.manifests import QWEN3_6
    from tileinfer.resolve.decide import decide

    wrong = _attn_spec("test.attn512", 512)
    monkeypatch.setitem(GLOBAL_PROVIDERS, wrong.name, wrong)
    plan, _ = decide(QWEN3_6, _env())
    assert plan.selection(Capability.ATTENTION_FULL.value).source == "vendor"
