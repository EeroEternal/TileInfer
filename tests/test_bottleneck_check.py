"""Tests for tools/bottleneck_check.py (development-rules §0.5)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import bottleneck_check as bc  # noqa: E402

HEADER = (
    "| 瓶颈 | 占一步 | 状态 | 活动臂 | 负责人 | 下一次动作 | 判定线 "
    "| 预测收益(ms) | 设备读数(ms) | 已否证路径 |"
)
SEP = "|---|---:|---|---|---|---|---:|---|---|"


def table(*rows: str) -> str:
    return "\n".join([HEADER, SEP, *rows])


GOOD = (
    "| A | 20% | 上卡中 | 臂甲 | 某人 | 三臂上卡 | ≥0.30 立项 | 0.62 | 未测 | 无 |"
)


def test_a_live_row_passes() -> None:
    assert bc.evaluate(table(GOOD)) == []


def test_shelving_is_rejected() -> None:
    row = "| A | 20% | 搁置 | — | 某人 | 等下次 | ≥0.30 | 0.62 | 未测 | 无 |"
    errs = bc.evaluate(table(row))
    assert any("forbidden status" in e for e in errs)


def test_stalled_token_is_rejected() -> None:
    row = "| A | 20% | STALLED | 臂甲 | 某人 | 待定 | ≥0.30 | 0.62 | 未测 | 无 |"
    assert any("forbidden status" in e for e in bc.evaluate(table(row)))


def test_missing_arm_on_live_status_is_rejected() -> None:
    row = "| A | 20% | 设计中 | — | 某人 | 上卡 | ≥0.30 | 0.05 | 未测 | 无 |"
    assert any("no live arm" in e for e in bc.evaluate(table(row)))


def test_verified_without_reading_is_rejected() -> None:
    row = "| A | 20% | 已验证 | 臂甲 | 某人 | 无 | ≥0.30 | 0.62 | 未测 | 无 |"
    assert any("status 已验证" in e for e in bc.evaluate(table(row)))


def test_design_row_without_device_commitment_is_rejected() -> None:
    row = "| A | 20% | 设计中 | 臂甲 | 某人 | 继续想 | ≥0.30 | 0.62 | 未测 | 无 |"
    errs = bc.evaluate(table(row))
    assert any("V3" in e for e in errs)


def test_design_row_committing_to_device_run_passes() -> None:
    row = "| A | 20% | 设计中 | 臂甲 | 某人 | 先设计再上卡 | ≥0.30 | 0.62 | 未测 | 无 |"
    assert bc.evaluate(table(row)) == []


def test_repo_table_is_clean() -> None:
    root = Path(__file__).resolve().parents[1]
    text = (root / bc.DEFAULT_TABLE).read_text(encoding="utf-8")
    assert bc.evaluate(text) == []
