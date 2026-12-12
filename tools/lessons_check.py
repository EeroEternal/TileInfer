#!/usr/bin/env python3
"""机械校验 ``docs/development-rules.md`` §0.7.2 的「规则索引」表。

为什么存在
----------
§0.7 要求"每轮复盘"维护一张 L 编号的规则表，但一张靠人维护的表会在三处悄悄坏掉：
编号跳号/重号（规则被删但引用还在）、某一格留空（现象没写清楚就没法判断是否重复）、
落点指向一个不存在的章节（"已落盘"只是感觉）。这三件事都能由机器判定，所以不该靠自觉。

五类校验（每条违规输出 ``FAIL <编号或位置>: [Vn] <说明>``）：

V1 编号连续无重复   必须 L1, L2, ... 逐 1 递增、恰好一次；缺号会点名叫缺哪个号。
V2 每行四列非空     ``现象`` / ``规则`` / ``落点`` 三列（编号列以外）不得为空。
V3 落点可达         ``§x.y`` 必须命中本文档的 ``## 0.x`` / ``### 0.x.y`` 标题（按层
                    级精确匹配，允许 ``§0.6 第 3 条`` 这种后缀）；``P<数字>`` /
                    ``P<数字>.<数字>`` 必须命中 ``docs/measurement-protocol.md`` 的
                    ``## P<数字>``；``任务目标`` 合法；``契约`` 合法但
                    ``docs/perf_design_contract.md`` 必须存在。一行多个落点用 ``/``
                    或 ``、`` 分隔，逐个校验。
V4 现象不得重复      ``现象`` 去掉标点、空白、大小写、数字后相同 ⇒ 两条规则在讲同
                    一件事，必须合并。
V5 表格结构完整     §0.7.2 标题存在、表头列名正确、有分隔行、每行列数与表头一致、
                    表在 §0.7.2 与 §0.7.3 之间、至少一行数据。

落点里的**散文注记**（既不是 ``§`` 也不是 ``P`` 的裸中文短语，例如 L19 的
``任务目标 / 收缩政策``）默认按"对人说的补充说明"处理，不参与可达性判定；但整格
至少要有一个可识别的引用，否则同样报 V3（防止一个纯散文的落点蒙混过关）。需要把
每个片段都当引用时用 ``--strict-refs``，那时裸短语会被判为不可达。

用法::

    tools/lessons_check.py                      # 默认 docs/development-rules.md
    tools/lessons_check.py --path /tmp/x/docs/development-rules.md
    tools/lessons_check.py --json
    tools/lessons_check.py --strict-refs

退出码：0 全部通过；1 有违规；2 文件读不到（用法/IO 错误）。
只用标准库。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES = REPO_ROOT / "docs" / "development-rules.md"
PROTOCOL_NAME = "measurement-protocol.md"
CONTRACT_NAME = "perf_design_contract.md"

EXPECTED_HEADER = ["编号", "现象（一句话）", "规则", "落点"]

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
#: 章节号：``0.6``、``0.3.1``；``## 0.`` 这种"号后带点再空格"的写法也要认。
_NUMBER_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?(?:\s|$|[^\d.])")
_PROTOCOL_HEADING_RE = re.compile(r"^P\s*(\d+)(?=\s|$|[^\d])")
_SEPARATOR_CELL_RE = re.compile(r"^:?-{3,}:?$")
_REF_SPLIT_RE = re.compile(r"\s*[/／、]\s*")
_SECTION_REF_RE = re.compile(r"^§\s*(\d+(?:\.\d+)*)")
_PROTOCOL_REF_RE = re.compile(r"^P\s*(\d+)(?:\.\d+)?(?=\s|$|[（(、:：,，.。])")
_ID_RE = re.compile(r"^L\s*(\d+)$", re.IGNORECASE)


@dataclass
class Violation:
    """一条违规：``check`` 是 V1..V5，``where`` 是编号或位置。"""

    check: str
    where: str
    message: str
    line: int = 0

    def render(self) -> str:
        return f"FAIL {self.where}: [{self.check}] {self.message}"

    def as_dict(self) -> Dict[str, object]:
        return {
            "check": self.check,
            "where": self.where,
            "message": self.message,
            "line": self.line,
        }


@dataclass
class Report:
    path: str
    count: int
    violations: List[Violation] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations

    def ordered(self) -> List[Violation]:
        return sorted(self.violations, key=lambda v: (v.check, v.line, v.message))

    def ok_line(self) -> str:
        return f"ok: {self.count} 条规则，编号连续、列齐全、落点可达"

    def as_dict(self) -> Dict[str, object]:
        return {
            "ok": self.ok,
            "path": self.path,
            "count": self.count,
            "violations": [v.as_dict() for v in self.ordered()],
        }


# --------------------------------------------------------------------------- 解析


def _clean(cell: str) -> str:
    """去掉 Markdown 强调符/行内代码符与首尾空白（保留正文）。"""
    return re.sub(r"[*_`]+", "", cell).strip()


def split_row(line: str) -> List[str]:
    """把一行表格拆成单元格；支持 ``\\|`` 转义，去掉首尾竖线。"""
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|") and not text.endswith("\\|"):
        text = text[:-1]
    cells: List[str] = []
    current: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text) and text[i + 1] == "|":
            current.append("|")
            i += 2
            continue
        if ch == "|":
            cells.append("".join(current))
            current = []
            i += 1
            continue
        current.append(ch)
        i += 1
    cells.append("".join(current))
    return [cell.strip() for cell in cells]


def is_separator(line: str) -> bool:
    cells = split_row(line)
    return bool(cells) and all(_SEPARATOR_CELL_RE.match(cell.replace(" ", "")) for cell in cells)


def headings(lines: Sequence[str]) -> List[Tuple[int, int, str]]:
    """返回 ``(行下标, 层级, 标题文本)``。"""
    result = []
    for index, line in enumerate(lines):
        match = _HEADING_RE.match(line)
        if match:
            result.append((index, len(match.group(1)), match.group(2)))
    return result


def heading_number(text: str) -> Optional[str]:
    """标题开头的章节号（``0.6`` / ``0.3.1``），没有则 ``None``。"""
    match = _NUMBER_RE.match(text)
    return match.group(1) if match else None


def _section_offset(token: str) -> int:
    """``0`` → 2，``0.6`` → 2，``0.3.1`` → 3（与文档的 ## / ### 层级对齐）。"""
    return max(2, len(token.split(".")))


def _section_exists(token: str, available: Dict[str, set]) -> bool:
    return _section_offset(token) in available.get(token, set())


def _section_end(lines: Sequence[str], heading_index: int, all_headings) -> int:
    """返回该标题所辖内容的结束下标（下一个层级不高于它的标题）。"""
    level = next(
        (other_level for index, other_level, _ in all_headings if index == heading_index),
        6,
    )
    for index, other_level, _ in all_headings:
        if index > heading_index and other_level <= level:
            return index
    return len(lines)


def _find_heading(all_headings, number: str) -> Optional[int]:
    for index, _level, text in all_headings:
        if heading_number(text) == number:
            return index
    return None


@dataclass
class Table:
    header_line: int
    header: List[str]
    separator_line: Optional[int]
    rows: List[Tuple[int, List[str]]]  # (1-based 行号, 单元格)


def locate_table(lines, start: int, end: int) -> Optional[Table]:
    header_line = None
    for index in range(start + 1, end):
        stripped = lines[index].strip()
        if not stripped.startswith("|"):
            continue
        cells = [_clean(cell) for cell in split_row(lines[index])]
        if cells and cells[0] == "编号":
            header_line = index
            break
    if header_line is None:
        return None

    header = [_clean(cell) for cell in split_row(lines[header_line])]
    separator_line: Optional[int] = None
    data_start = header_line + 1
    if header_line + 1 < end and is_separator(lines[header_line + 1]):
        separator_line = header_line + 1
        data_start = header_line + 2

    rows: List[Tuple[int, List[str]]] = []
    index = data_start
    while index < end:
        stripped = lines[index].strip()
        if not stripped or not stripped.startswith("|"):
            break
        rows.append((index + 1, split_row(lines[index])))
        index += 1

    return Table(header_line=header_line, header=header,
                 separator_line=separator_line, rows=rows)


# --------------------------------------------------------------------------- 校验


def _normalize_phenomenon(text: str) -> str:
    """去掉标点、空白、大小写差异与数字，用于"同一现象"判定。"""
    normalized = _clean(text).lower()
    normalized = "".join(ch for ch in normalized if not ch.isdigit())
    normalized = re.sub(r"[^\w]+", "", normalized, flags=re.UNICODE)
    return normalized.replace("_", "")


def _resolve_refs(
    value: str,
    rules_sections: Dict[str, set],
    protocol_p_numbers: set,
    protocol_path: Path,
    contract_path: Path,
    strict: bool,
) -> List[str]:
    """返回该落点单元格里所有不可达引用的说明（空列表 = 全部可达）。"""
    problems: List[str] = []
    references = 0
    for segment in _REF_SPLIT_RE.split(_clean(value)):
        segment = segment.strip().strip("。；;，,")
        if not segment:
            continue

        section = _SECTION_REF_RE.match(segment)
        if section:
            references += 1
            token = section.group(1)
            if not _section_exists(token, rules_sections):
                problems.append(
                    f"落点「{segment}」不可达：没有编号为 {token} 的 ## 0.x / ### 0.x.y 标题"
                )
            continue

        protocol = _PROTOCOL_REF_RE.match(segment)
        if protocol:
            references += 1
            number = int(protocol.group(1))
            if not protocol_path.is_file():
                problems.append(
                    f"落点「{segment}」不可达：{protocol_path.name} 不存在"
                )
            elif number not in protocol_p_numbers:
                problems.append(
                    f"落点「{segment}」不可达：{protocol_path.name} 中没有 ## P{number} 标题"
                )
            continue

        if segment == "任务目标":
            references += 1
            continue

        if segment == "契约":
            references += 1
            if not contract_path.is_file():
                problems.append(
                    f"落点「契约」不可达：{contract_path.name} 不存在"
                )
            continue

        if strict:
            references += 1
            problems.append(
                f"落点「{segment}」无法解析（应为 §x.y / P<数字> / 任务目标 / 契约）"
            )

    if references == 0:
        problems.append(
            "落点列没有可识别的引用（应为 §x.y / P<数字> / 任务目标 / 契约）"
        )
    return problems


def check_text(text: str, rules_path: Path, strict_refs: bool = False) -> Report:
    lines = text.splitlines()
    all_headings = headings(lines)
    rules_sections: Dict[str, set] = {}
    for _index, level, heading_text in all_headings:
        number = heading_number(heading_text)
        if number is not None:
            rules_sections.setdefault(number, set()).add(level)

    protocol_path = rules_path.parent / PROTOCOL_NAME
    contract_path = rules_path.parent / CONTRACT_NAME
    protocol_p_numbers = set()
    if protocol_path.is_file():
        try:
            protocol_lines = protocol_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            protocol_lines = []
        for _index, _level, heading_text in headings(protocol_lines):
            match = _PROTOCOL_HEADING_RE.match(heading_text)
            if match:
                protocol_p_numbers.add(int(match.group(1)))

    violations: List[Violation] = []

    def add(check: str, where: str, message: str, line: int = 0) -> None:
        violations.append(Violation(check, where, message, line))

    h072 = _find_heading(all_headings, "0.7.2")
    h073 = _find_heading(all_headings, "0.7.3")
    if h072 is None:
        add("V5", "§0.7.2", "缺少「### 0.7.2 规则索引」标题")
        return Report(str(rules_path), 0, violations)
    if h073 is None:
        add("V5", "§0.7.3", "缺少「### 0.7.3」标题，无法界定表格范围")

    end = (h073 if h073 is not None
           else _section_end(lines, h072, all_headings))
    table = locate_table(lines, h072, end)
    if table is None:
        add("V5", "§0.7.2", "§0.7.2 与 §0.7.3 之间没有「编号/现象/规则/落点」表格",
            h072 + 1)
        return Report(str(rules_path), 0, violations)

    if table.header != EXPECTED_HEADER:
        add("V5", "表头",
            f"表头列名不符：期望 {EXPECTED_HEADER}，实际 {table.header}", table.header_line + 1)

    if table.separator_line is None:
        add("V5", "表头", "表头下缺少分隔行（|---|...|）", table.header_line + 1)
    else:
        separator_cells = split_row(lines[table.separator_line])
        if len(separator_cells) != len(table.header):
            add("V5", "分隔行",
                f"分隔行列数为 {len(separator_cells)}，表头为 {len(table.header)}",
                table.separator_line + 1)

    if not table.rows:
        add("V5", "§0.7.2", "表格没有数据行", table.header_line + 1)

    column_count = len(table.header)
    ids: List[Tuple[int, int]] = []  # (行号, 编号数字)
    parsed_rows: List[Tuple[int, Optional[int], List[str]]] = []
    for line_no, cells in table.rows:
        if len(cells) != column_count:
            add("V5", f"表第 {line_no} 行",
                f"列数为 {len(cells)}，表头为 {column_count}", line_no)
        padded = (cells + [""] * column_count)[:column_count]
        raw_id = _clean(padded[0]) if padded else ""
        match = _ID_RE.match(raw_id)
        value = int(match.group(1)) if match else None
        if match is None:
            add("V1", f"表第 {line_no} 行",
                f"编号「{raw_id}」不是 L<数字>", line_no)
        elif value == 0:
            add("V1", "L0", "编号必须从 L1 开始", line_no)
        else:
            ids.append((line_no, value))
        parsed_rows.append((line_no, value, padded))

    # V1 重号 + 缺号 + 乱序
    counts = Counter(value for _line, value in ids)
    for value in sorted(counts):
        if counts[value] > 1:
            line = next(line for line, v in ids if v == value)
            add("V1", f"L{value}",
                f"编号重复（出现 {counts[value]} 次），每个编号必须恰好一次", line)

    if ids:
        present = set(counts)
        largest = max(present)
        for number in range(1, largest + 1):
            if number in present:
                continue
            before = max((v for v in present if v < number), default=None)
            after = min((v for v in present if v > number), default=None)
            if before is not None and after is not None:
                detail = f"L{before} 与 L{after} 之间跳号"
            elif after is not None:
                detail = f"表从 L{after} 开始，必须从 L1 开始"
            else:
                detail = f"表止于 L{before}，缺尾号"
            add("V1", f"L{number}", f"编号缺失（{detail}）")

        unique_values: List[int] = []
        unique_lines: List[int] = []
        seen = set()
        for line, value in ids:
            if value not in seen:
                seen.add(value)
                unique_values.append(value)
                unique_lines.append(line)
        for index in range(1, len(unique_values)):
            if unique_values[index] < unique_values[index - 1]:
                value = unique_values[index]
                add("V1", f"L{value}",
                    f"编号乱序（L{value} 出现在 L{unique_values[index - 1]} 之后）",
                    unique_lines[index])
                break

    # V2 / V3 / V4
    phenomenon_groups: Dict[str, List[Tuple[int, str, str]]] = {}
    for line_no, value, cells in parsed_rows:
        where = f"L{value}" if value is not None else f"表第 {line_no} 行"
        for column in range(1, 4):
            cell = cells[column] if column < len(cells) else ""
            if not _clean(cell):
                add("V2", where, f"第 {column + 1} 列「{EXPECTED_HEADER[column]}」为空", line_no)

        references = cells[3] if column_count > 3 else ""
        if _clean(references):
            for problem in _resolve_refs(
                references, rules_sections, protocol_p_numbers,
                protocol_path, contract_path, strict_refs,
            ):
                add("V3", where, problem, line_no)

        phenomenon = _normalize_phenomenon(cells[1])
        if phenomenon:
            phenomenon_groups.setdefault(phenomenon, []).append((line_no, where, _clean(cells[1])))

    for group in phenomenon_groups.values():
        if len(group) < 2:
            continue
        _first_line, first_where, _first_text = group[0]
        for line_no, where, _text in group[1:]:
            add("V4", where,
                f"现象与 {first_where} 规范化后相同（同一现象不得对应两条规则），需合并",
                line_no)

    return Report(str(rules_path), len(table.rows), violations)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="校验 docs/development-rules.md §0.7.2 规则索引表")
    parser.add_argument("--path", default=str(DEFAULT_RULES),
                        help="rules 文件路径（默认 docs/development-rules.md）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    parser.add_argument("--strict-refs", action="store_true",
                        help="落点里的每个片段都必须是可解析引用（散文注记也报错）")
    args = parser.parse_args(argv)

    rules_path = Path(args.path)
    try:
        text = rules_path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"FAIL {rules_path}: 无法读取: {exc}", file=sys.stderr)
        return 2

    report = check_text(text, rules_path, strict_refs=args.strict_refs)
    if args.json:
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
    elif report.violations:
        for violation in report.ordered():
            print(violation.render())
    else:
        print(report.ok_line())
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
