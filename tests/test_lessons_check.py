"""Gate tests for ``tools/lessons_check.py``.

Every case builds its own ``docs/`` tree under ``tmp_path``: the checks must be provable
without depending on the current size or wording of the real rule table.  One test at the end
runs the checker against the **real** ``docs/development-rules.md`` -- that is the guard which
stops the tool from being tuned to fixtures while the actual table rots.

Each failing test names the failure it proves (missing id, empty cell, unreachable reference,
duplicate phenomenon, broken table); the passing tests pin the two escapes that keep the gate
usable: reference suffixes (``§0.6 第 3 条``) and human annotations in the landing column
(``任务目标 / 收缩政策``), the latter only when at least one reference resolves.
"""

from __future__ import annotations

import json
import re

from tools import lessons_check

HEADER = "| 编号 | 现象（一句话） | 规则 | 落点 |"
SEPARATOR = "|---|---|---|---|"

PRELUDE = """# 开发规范（测试夹具）

## 0.3 默认开关政策

### 0.3.1 两层门槛

## 0.6 机制成本必须与收益同价

## 0.7 每轮复盘

### 0.7.1 四问
"""

PROTOCOL = """# 测量协议（测试夹具）

## P1 身份断言

## P11 仪器匹配

## P12 实例间必须等设备真正释放
"""

CONTRACT = "# 性能改动设计契约（测试夹具）\n"

VALID_ROWS = [
    "| **L1** | 报了收益实际更慢 | **同形状同窗口** | §0.6 第 1 条 |",
    "| **L2** | 覆盖率百分百仍然净亏 | **覆盖率不是收益** | P11.4 |",
    "| **L3** | 以为预取就等于省时间 | **先量命中价** | §0.3.1 / 契约 |",
]

ANNOTATED_ROWS = [
    "| **L1** | 现象甲 | 规则甲 | §0.6 第 3 条 |",
    "| **L2** | 现象乙 | 规则乙 | 任务目标 / 收缩政策 |",
    "| **L3** | 现象丙 | 规则丙 | P11.1 / P12 / 契约 |",
]


def make_doc(
    tmp_path,
    rows=None,
    *,
    header: str = HEADER,
    separator: str = SEPARATOR,
    with_072: bool = True,
    with_073: bool = True,
    contract: bool = True,
):
    """Write a self-contained docs/ tree; return the rules path."""
    docs = tmp_path / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    (docs / "measurement-protocol.md").write_text(PROTOCOL, encoding="utf-8")
    if contract:
        (docs / "perf_design_contract.md").write_text(CONTRACT, encoding="utf-8")

    parts = [PRELUDE]
    if with_072:
        parts.append("### 0.7.2 规则索引\n")
    parts.append(header)
    if separator is not None:
        parts.append(separator)
    parts.extend(VALID_ROWS if rows is None else rows)
    parts.append("")
    if with_073:
        parts.append("### 0.7.3 机械检查\n")

    path = docs / "development-rules.md"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path


def run(path, capsys, *args):
    rc = lessons_check.main(["--path", str(path), *args])
    captured = capsys.readouterr()
    return rc, captured.out


def test_valid_table_passes(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path), capsys)
    assert rc == 0
    assert out.strip() == "ok: 3 条规则，编号连续、列齐全、落点可达"


def test_json_output_is_machine_readable(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path), capsys, "--json")
    payload = json.loads(out)
    assert rc == 0
    assert payload["ok"] is True
    assert payload["count"] == 3
    assert payload["violations"] == []


def test_missing_number_reports_the_gap(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "FAIL L2" in out
    assert "缺失" in out


def test_duplicate_number_reports_duplicate(tmp_path, capsys):
    rows = [f"| **L{n}** | 现象{n} | 规则{n} | §0.6 |" for n in (1, 2, 3, 4, 5, 5)]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "FAIL L5" in out
    assert "重复" in out


def test_out_of_order_number_reports_order(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |",
            "| **L2** | 现象乙 | 规则乙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "FAIL L2" in out
    assert "乱序" in out


def test_empty_rule_cell_reports_v2(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L2** | 现象乙 |  | P11.4 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V2]" in out
    assert "「规则」为空" in out


def test_empty_landing_cell_reports_v2(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L2** | 现象乙 | 规则乙 |  |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V2]" in out
    assert "「落点」为空" in out


def test_unknown_section_reference_reports_v3(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.99 |",
            "| **L2** | 现象乙 | 规则乙 | §0.6 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V3]" in out
    assert "§0.99" in out


def test_unknown_protocol_reference_reports_v3(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L2** | 现象乙 | 规则乙 | P11.1 / P99 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V3]" in out
    assert "P99" in out


def test_contract_reference_requires_the_file(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path, contract=False), capsys)
    assert rc == 1
    assert "[V3]" in out
    assert "契约" in out
    assert "不存在" in out


def test_duplicate_phenomenon_reports_v4(tmp_path, capsys):
    rows = ["| **L1** | 同一 现象！ | 规则甲 | §0.6 |",
            "| **L2** | 同一现象 | 规则乙 | §0.6 |",
            "| **L3** | 另一件事 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V4]" in out
    assert "需合并" in out


def test_row_with_wrong_column_count_reports_v5(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L2** | 现象乙 | 规则乙 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V5]" in out
    assert "列数" in out


def test_missing_072_heading_reports_v5(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path, with_072=False), capsys)
    assert rc == 1
    assert "[V5]" in out
    assert "0.7.2" in out


def test_missing_073_heading_reports_v5(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path, with_073=False), capsys)
    assert rc == 1
    assert "[V5]" in out
    assert "0.7.3" in out


def test_wrong_header_names_report_v5(tmp_path, capsys):
    path = make_doc(tmp_path, header="| 编号 | 现象 | 规则 | 落点 |")
    rc, out = run(path, capsys)
    assert rc == 1
    assert "[V5]" in out
    assert "表头" in out


def test_suffixes_and_annotations_are_accepted(tmp_path, capsys):
    rc, out = run(make_doc(tmp_path, ANNOTATED_ROWS), capsys)
    assert rc == 0
    assert out.startswith("ok: 3 条规则")


def test_annotation_only_landing_reports_v3(tmp_path, capsys):
    rows = ["| **L1** | 现象甲 | 规则甲 | §0.6 |",
            "| **L2** | 现象乙 | 规则乙 | 收缩政策 |",
            "| **L3** | 现象丙 | 规则丙 | §0.6 |"]
    rc, out = run(make_doc(tmp_path, rows), capsys)
    assert rc == 1
    assert "[V3]" in out
    assert "没有可识别的引用" in out


def test_strict_refs_flags_annotations(tmp_path, capsys):
    path = make_doc(tmp_path, ANNOTATED_ROWS)
    rc, out = run(path, capsys, "--strict-refs")
    assert rc == 1
    assert "[V3]" in out
    assert "无法解析" in out


def test_real_repository_table_passes(capsys):
    """The real table is the deliverable's subject; fixtures must not hide its breakage."""
    path = lessons_check.DEFAULT_RULES
    assert path.is_file(), f"missing {path}"
    rc, out = run(path, capsys)
    assert rc == 0, out
    assert out.startswith("ok: ")
    match = re.search(r"ok: (\d+) 条规则，编号连续、列齐全、落点可达", out)
    assert match, out
    assert int(match.group(1)) >= 1
