"""Tests for the generic MoE routing observer."""

from __future__ import annotations

import json

import torch

from tileinfer.observ import moestats


def test_observer_aggregates_routing_without_model_names(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(moestats, "_ENABLED", True)
    monkeypatch.setattr(moestats, "_PATH", str(tmp_path / "moe.json"))
    moestats.reset()
    topk = torch.tensor([[0, 1, 2], [0, 0, 3], [2, 2, 2]], dtype=torch.int64)
    moestats.observe(topk, 4)
    moestats.observe(torch.tensor([[1, 1, 1]], dtype=torch.int64), 4)

    data = moestats.snapshot()
    assert data["mode"] == "moe-routing"
    row = data["paths"][0]
    assert row["calls"] == 2
    assert row["tokens"] == 4
    assert row["slots"] == 12
    assert row["num_experts"] == 4
    assert row["active_experts"] == 4
    assert row["tokens_per_expert"] == [3, 4, 4, 1]
    assert row["active_experts_max_per_call"] == 4
    assert row["max_group_max_per_call"] == 4
    assert 0.0 <= row["top_k_share"] <= 1.0
    assert row["cv"] >= 0.0


def test_disabled_is_a_noop_and_dump_is_json(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(moestats, "_ENABLED", False)
    moestats.reset()
    moestats.observe(torch.tensor([[0, 1]]), 2)
    assert moestats.snapshot() == {}
    assert moestats.dump(force=True) is None

    monkeypatch.setattr(moestats, "_ENABLED", True)
    monkeypatch.setattr(moestats, "_PATH", str(tmp_path / "moe.json"))
    moestats.reset()
    moestats.observe(torch.tensor([[0, 1], [1, 0]]), 2)
    path = moestats.dump(force=True)
    assert path is not None
    payload = json.loads(open(path, encoding="utf-8").read())
    assert payload["paths"][0]["tokens"] == 2
    assert payload["paths"][0]["slots"] == 4


def test_negative_rank_ids_are_ignored(monkeypatch) -> None:
    monkeypatch.setattr(moestats, "_ENABLED", True)
    moestats.reset()
    moestats.observe(torch.tensor([[0, -1], [1, -1], [0, 2]], dtype=torch.int64), 3)
    row = moestats.snapshot()["paths"][0]
    assert row["tokens"] == 3
    assert row["slots"] == 4
    assert row["tokens_per_expert"] == [2, 1, 1]
