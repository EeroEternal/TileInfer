"""Qwen4 sampler bridge: CPU contract, tie set, fallback conditions, install gate."""

from __future__ import annotations

import pytest
import torch

from tileinfer.bridge import qwen4_sampler as qs


@pytest.fixture(autouse=True)
def _clean():
    qs.reset_for_tests()
    yield
    qs.reset_for_tests()


def _reference(logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor | None) -> torch.Tensor:
    """vLLM's top-k/top-p reference semantics (see topk_topp_sampler.py)."""
    sorted_logits, indices = logits.sort(dim=-1, descending=False)
    kth = sorted_logits.gather(1, (sorted_logits.size(1) - k.to(torch.long)).unsqueeze(1))
    sorted_logits.masked_fill_(sorted_logits < kth, -float("inf"))
    if p is not None:
        probs = sorted_logits.softmax(dim=-1)
        cumulative = torch.cumsum(probs, dim=-1, out=probs)
        top_p_mask = cumulative <= 1 - p.unsqueeze(1)
        top_p_mask[:, -1] = False
        sorted_logits.masked_fill_(top_p_mask, -float("inf"))
    return logits.scatter_(dim=-1, index=indices, src=sorted_logits)


def _same_finite_set(a: torch.Tensor, b: torch.Tensor) -> bool:
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if int(fa.sum()) != int(fb.sum()):
        return False
    av = torch.sort(a[fa]).values
    bv = torch.sort(b[fb]).values
    return bool(torch.equal(av, bv))


def test_partial_matches_reference_for_continuous_logits() -> None:
    torch.manual_seed(0)
    for vocab in (4096, 248320):
        logits = torch.randn(8, vocab)
        k = torch.full((8,), 20, dtype=torch.int32)
        p = torch.full((8,), 0.95)
        expected = _reference(logits.clone(), k, p)
        actual = qs.partial_top_k_top_p(logits, k, p, 20)
        assert actual is not None
        assert torch.equal(torch.isfinite(expected), torch.isfinite(actual))
        mask = torch.isfinite(expected)
        assert torch.equal(expected[mask], actual[mask])


def test_partial_preserves_the_kth_tie_set() -> None:
    """Exact indices differ by backend sort order; the finite multiset must not."""
    torch.manual_seed(1)
    vocab = 4096
    base = torch.randn(8, vocab // 64)
    logits = base.repeat_interleave(64, dim=1)
    k = torch.full((8,), 20, dtype=torch.int32)
    p = torch.full((8,), 0.95)
    expected = _reference(logits.clone(), k, p)
    actual = qs.partial_top_k_top_p(logits, k, p, 20)
    assert actual is not None
    assert int(torch.isfinite(expected).sum()) == int(torch.isfinite(actual).sum())
    assert _same_finite_set(expected, actual)


def test_partial_without_top_p_matches_reference() -> None:
    torch.manual_seed(2)
    logits = torch.randn(8, 4096)
    k = torch.randint(1, 21, (8,), dtype=torch.int32)
    expected = _reference(logits.clone(), k, None)
    actual = qs.partial_top_k_top_p(logits, k, None, int(k.max()))
    assert actual is not None
    assert torch.equal(torch.isfinite(expected), torch.isfinite(actual))


def test_partial_falls_back_outside_the_fast_path() -> None:
    logits = torch.randn(8, 4096)
    k = torch.full((8,), 20, dtype=torch.int32)
    p = torch.full((8,), 0.95)
    assert qs.partial_top_k_top_p(logits, k, p, 0) is None
    assert qs.partial_top_k_top_p(logits, k, p, 1024) is None
    assert qs.partial_top_k_top_p(torch.randn(7, 4096), k[:7], p[:7], 20) is None
    assert qs.partial_top_k_top_p(logits.to(torch.bfloat16), k, p, 20) is None
    assert qs.partial_top_k_top_p(logits[:, ::2], k, p, 20) is None


def test_install_is_off_by_default(monkeypatch) -> None:
    monkeypatch.delenv("TILEINFER_QWEN4_SAMPLER_TOPK", raising=False)
    monkeypatch.delenv("TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK", raising=False)
    report = qs.install()
    assert report["installed"] is False
    assert "disabled" in report["reason"]
    assert qs.state()["installed"] is False


def test_disable_wins_over_opt_in(monkeypatch) -> None:
    monkeypatch.setenv("TILEINFER_QWEN4_SAMPLER_TOPK", "1")
    monkeypatch.setenv("TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK", "1")
    env = qs.configure_from_env()
    assert env["enabled"] is False
    assert env["disabled_by"] == "TILEINFER_DISABLE_QWEN4_SAMPLER_TOPK"


def test_max_top_k_is_consumed_once() -> None:
    qs.note_max_top_k(20)
    assert qs._take_max_top_k() == 20
    assert qs._take_max_top_k() is None
