#!/usr/bin/env python3
"""Mechanical check for ``docs/topics/bottlenecks.md`` (development-rules §0.5).

Rule 0.5 says a large bottleneck may never be shelved: every row must carry a
live arm, the next action and an explicit acceptance line.  This script makes
that machine checkable so a stalled row cannot hide in prose.

Exit codes: 0 = clean, 1 = violations.

Checks
------
V1  every row has non-empty 活动臂 / 下一次动作 / 判定线
V2  status is one of 设计中 / 上卡中 / 验证中 / 已验证
    (搁置 / 暂缓 / 待定 / closed / STALLED are rejected outright)
V3  rows with 预测收益 >= 0.10 must have a 设备读数, or be in 上卡中/验证中
V4  rows with 状态 == 已验证 must have a 设备读数
V5  a row may not be blank for 占一步 / 负责人
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

DEFAULT_TABLE = "docs/topics/bottlenecks.md"

COLUMNS = (
    "瓶颈",
    "占一步",
    "状态",
    "活动臂",
    "负责人",
    "下一次动作",
    "判定线",
    "预测收益(ms)",
    "设备读数(ms)",
    "已否证路径",
)

LIVE_STATES = ("设计中", "上卡中", "验证中", "已验证")
FORBIDDEN_STATES = ("搁置", "暂缓", "待定", "closed", "STALLED", "已关闭")
STATES_NEEDING_ARM = ("设计中", "上卡中", "验证中")
NO_ARM = ("—", "-", "", "无", "n/a", "NA")

PREDICTED_GATE = 0.10


def split_row(line: str) -> list[str]:
    body = line.strip()
    if body.startswith("|"):
        body = body[1:]
    if body.endswith("|"):
        body = body[:-1]
    return [cell.strip() for cell in body.split("|")]


def parse_table(text: str) -> tuple[list[str], list[dict[str, str]]]:
    lines = [ln for ln in text.splitlines() if ln.strip().startswith("|")]
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for ln in lines:
        cells = split_row(ln)
        if header is None:
            header = cells
            continue
        if all(set(c) <= {"-", ":", " "} for c in cells):
            continue
        if len(cells) != len(header):
            continue
        rows.append(dict(zip(header, cells)))
    return header or [], rows


def as_float(cell: str) -> float | None:
    m = re.search(r"-?\d+(?:\.\d+)?", cell.replace(",", ""))
    return float(m.group()) if m else None


def evaluate(text: str) -> list[str]:
    errs: list[str] = []
    header, rows = parse_table(text)
    missing = [c for c in COLUMNS if c not in header]
    if missing:
        errs.append(f"V0 missing columns: {', '.join(missing)}")
        return errs
    if not rows:
        errs.append("V0 table has no data rows")
        return errs

    for row in rows:
        name = row.get("瓶颈", "<unnamed>")[:36]
        state = row.get("状态", "")
        arm = row.get("活动臂", "")
        predicted = as_float(row.get("预测收益(ms)", ""))
        measured = row.get("设备读数(ms)", "")

        if any(bad in state for bad in FORBIDDEN_STATES):
            errs.append(f"V2 {name}: forbidden status {state!r} (rule 0.5: no shelving)")
            continue
        if state not in LIVE_STATES:
            errs.append(f"V2 {name}: unknown status {state!r}")

        if not row.get("占一步"):
            errs.append(f"V5 {name}: empty 占一步")
        if not row.get("负责人"):
            errs.append(f"V5 {name}: empty 负责人")
        if not row.get("判定线"):
            errs.append(f"V1 {name}: empty 判定线")
        if not row.get("下一次动作"):
            errs.append(f"V1 {name}: empty 下一次动作")

        if state in STATES_NEEDING_ARM and arm in NO_ARM:
            errs.append(f"V1 {name}: status {state} but no live arm (活动臂 empty)")

        if predicted is not None and predicted >= PREDICTED_GATE:
            has_reading = measured not in NO_ARM and as_float(measured) is not None
            # A design-only row may live one round, but it must already commit to a
            # device run in its next action -- otherwise "设计中" becomes a shelf.
            committed = "上卡" in row.get("下一次动作", "")
            if not has_reading and state not in ("上卡中", "验证中") and not committed:
                errs.append(
                    f"V3 {name}: predicted {predicted} ms/step >= {PREDICTED_GATE} "
                    f"but no 设备读数, status is {state}, and 下一次动作 does not commit to 上卡"
                )
        if state == "已验证" and (measured in NO_ARM or as_float(measured) is None):
            errs.append(f"V4 {name}: status 已验证 but 设备读数 is empty")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--table", default=DEFAULT_TABLE)
    args = ap.parse_args(argv)
    path = Path(args.table)
    if not path.is_file():
        print(f"missing table: {path}", file=sys.stderr)
        return 1
    errs = evaluate(path.read_text(encoding="utf-8"))
    if errs:
        for e in errs:
            print(f"FAIL {e}", file=sys.stderr)
        return 1
    print("ok: every bottleneck row carries a live arm, next action and acceptance line")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
