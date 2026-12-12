#!/usr/bin/env python3
"""Keep the device-queue runbook honest: every listed experiment must be runnable-as-written.

The runbook (``docs/topics/open_experiments.md``) is the one document a person
reads when a card window opens.  Its failure mode is silent: a row keeps its number after its
design doc was renamed, its decision rule gets replaced by a summary, or its command decays
into a pointer to a file that no longer exists.  All three look fine at a glance and none of
them fails at run time -- they fail *after* the window, when the numbers cannot be judged.

So this checker re-derives the four properties the runbook promises, per row:

(a) ``文档``   the markdown link target resolves to a file that exists (anchor stripped);
(b) ``判决``   the cell carries a decision rule, and for a runnable row it carries a
               threshold (one of ``⇒ ≥ ≤``) -- a bare "按文档判" is not a rule;
(c) ``命令``   the cell carries something command-shaped (``python`` / ``bash`` /
               ``tools/`` / ``.work/`` / ``start_qwen4`` / ``pytest``);
(d) ``结果``   the results table has a ``实测`` column and a row keyed by every experiment's
               backticked token, so a number has exactly one place to land.

Two row kinds, both validated: ``可跑`` (all four required) and ``缺件`` (an explicitly blocked
row: doc and result row still required, rule/command may say ``缺件``).  Blocked rows are
*reported*, never hidden -- the point is that a reader can see which experiments cannot consume
the window and why.

Exit codes
----------
0  every row satisfies its kind's contract
1  at least one row violates it (each violation printed as ``MISSING[key] what``)
2  the document itself could not be parsed (no main table / no results table)

Usage::

    python tools/device_queue_check.py                       # the repository runbook
    python tools/device_queue_check.py path/to/runbook.md
    python tools/device_queue_check.py --quiet               # exit code only
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOC = "docs/topics/open_experiments.md"

RUNNABLE = "可跑"
BLOCKED = "缺件"
STATUSES = (RUNNABLE, BLOCKED)

#: Cell values that mean "nothing was written here".
PLACEHOLDERS = {"", "-", "—", "–", "n/a", "na", "tbd", "tbd.", "待定", "待填", "todo", "?"}

#: What makes a cell "command-shaped".  Deliberately coarse: this is a lint, not a shell parser.
COMMAND_HINTS = ("python", "pytest", "bash", "tools/", ".work/", "start_qwen4", "stop_qwen4")

#: A runnable row's rule must contain at least one of these: a threshold, not a pointer.
#: ``->`` is here because one registered rule is written in English (`moe_group_scaling.py`'s E0
#: bands); every other rule in the table is Chinese and uses one of the three arrows.
RULE_THRESHOLD = ("⇒", "≥", "≤", "->")

_CELL_SPLIT = "|"
_SEP_RE = re.compile(r"^:?-{2,}:?$")
_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
_TICK_RE = re.compile(r"`([^`]+)`")


@dataclass
class Row:
    key: str
    status: str
    doc: str
    rule: str
    command: str
    capture: str
    number: str


@dataclass
class Report:
    rows: list[Row] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def runnable(self) -> int:
        return sum(1 for r in self.rows if r.status == RUNNABLE)

    @property
    def blocked(self) -> int:
        return sum(1 for r in self.rows if r.status == BLOCKED)


# --------------------------------------------------------------------------- parsing
def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip(_CELL_SPLIT).split(_CELL_SPLIT)]


def _is_separator(cells: Sequence[str]) -> bool:
    return bool(cells) and all(_SEP_RE.match(c) for c in cells if c)


def find_table(
    lines: Sequence[str], required: Sequence[str]
) -> tuple[list[str] | None, list[list[str]]]:
    """First markdown table whose header contains every string in ``required``."""
    for i, line in enumerate(lines):
        if not line.lstrip().startswith(_CELL_SPLIT):
            continue
        header = _cells(line)
        if all(any(needle in h for h in header) for needle in required):
            body: list[list[str]] = []
            for nxt in lines[i + 1:]:
                if not nxt.lstrip().startswith(_CELL_SPLIT):
                    break
                cells = _cells(nxt)
                if _is_separator(cells):
                    continue
                body.append(cells)
            return header, body
    return None, []


def _column(header: Sequence[str], *needles: str) -> int | None:
    for i, name in enumerate(header):
        if any(needle in name for needle in needles):
            return i
    return None


def _get(cells: Sequence[str], index: int | None) -> str:
    if index is None or index >= len(cells):
        return ""
    return cells[index].strip()


def _blank(text: str) -> bool:
    return text.strip().strip("`*_ ").lower() in PLACEHOLDERS


def _resolve(target: str, doc_path: Path) -> bool | None:
    """``True`` exists, ``False`` missing, ``None`` not a local link."""
    clean = target.split("#", 1)[0].strip().strip("<>")
    if not clean:
        return None
    if clean.startswith(("http://", "https://", "mailto:")):
        return None
    for base in (doc_path.parent, ROOT):
        if (base / clean).resolve().exists():
            return True
    return False


# --------------------------------------------------------------------------- checking
def check(doc_path: Path) -> Report:
    doc_path = Path(doc_path)
    if not doc_path.is_absolute() and (ROOT / doc_path).exists():
        doc_path = ROOT / doc_path
    report = Report()
    if not doc_path.is_file():
        report.problems.append(f"document not found: {doc_path}")
        return report

    lines = doc_path.read_text(encoding="utf-8").splitlines()
    header, body = find_table(lines, ("实验", "命令", "状态"))
    if header is None:
        report.problems.append("main table not found: need a header row with 实验 / 命令 / 状态")
        return report

    index = {
        "number": _column(header, "#"),
        "experiment": _column(header, "实验"),
        "docs": _column(header, "文档"),
        "rule": _column(header, "判决"),
        "command": _column(header, "命令"),
        "capture": _column(header, "采集"),
        "status": _column(header, "状态"),
    }
    for name in ("experiment", "docs", "rule", "command", "status"):
        if index[name] is None:
            report.problems.append(f"main table has no {name} column")
    if report.problems:
        return report

    for cells in body:
        if len(cells) < len(header):
            report.problems.append(
                f"MISSING[?] cell count {len(cells)} < header {len(header)}: {' | '.join(cells)[:80]}"
            )
            continue
        experiment = _get(cells, index["experiment"])
        token = _TICK_RE.search(experiment)
        key = token.group(1).strip() if token else experiment.split()[0] if experiment else "?"
        link = _LINK_RE.search(_get(cells, index["docs"]))
        row = Row(
            key=key,
            status=_get(cells, index["status"]),
            doc=link.group(1).strip() if link else "",
            rule=_get(cells, index["rule"]),
            command=_get(cells, index["command"]),
            capture=_get(cells, index["capture"]),
            number=_get(cells, index["number"]),
        )
        report.rows.append(row)

        status = row.status
        if status not in STATUSES:
            report.problems.append(f"MISSING[{key}] 状态 must be one of {STATUSES}, got {status!r}")
            continue

        # (a) the owner document exists -- required for BOTH kinds: a blocked row still has
        # to point at the place that carries its numbers, otherwise the row is un-auditable.
        if not link:
            report.problems.append(f"MISSING[{key}] 文档 cell has no markdown link")
        else:
            resolved = _resolve(link.group(1), doc_path)
            if resolved is None:
                report.problems.append(f"MISSING[{key}] 文档 link is not a local file: {row.doc}")
            elif resolved is False:
                report.problems.append(f"MISSING[{key}] doc does not exist: {row.doc}")

        # (b) decision rule
        if _blank(row.rule):
            report.problems.append(f"MISSING[{key}] 判决 rule is empty")
        elif status == RUNNABLE and not any(ch in row.rule for ch in RULE_THRESHOLD):
            report.problems.append(
                f"MISSING[{key}] 判决 has no threshold (need one of {' '.join(RULE_THRESHOLD)})"
            )

        # (c) command
        if _blank(row.command):
            report.problems.append(f"MISSING[{key}] 命令 is empty")
        elif status == RUNNABLE and not any(h in row.command for h in COMMAND_HINTS):
            report.problems.append(
                f"MISSING[{key}] 命令 is not command-shaped (need one of {COMMAND_HINTS})"
            )

        # what to capture -- only demanded of a runnable row
        if status == RUNNABLE and _blank(row.capture):
            report.problems.append(f"MISSING[{key}] 采集 is empty")

    # (d) the results table: one landing place per experiment, and a 实测 column to fill.
    res_header, res_body = find_table(lines, ("候选", "实测"))
    if res_header is None:
        report.problems.append("results table not found: need a header row with 候选 / 实测")
    else:
        keys = {r[0].strip().strip("`").strip() for r in res_body if r}
        for row in report.rows:
            if row.key not in keys:
                report.problems.append(f"MISSING[{row.key}] no row in the results table")

    return report


# --------------------------------------------------------------------------- CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate the device-queue runbook table.")
    ap.add_argument("document", nargs="?", default=DEFAULT_DOC)
    ap.add_argument("--quiet", action="store_true", help="print nothing on success")
    args = ap.parse_args(argv)

    path = Path(args.document)
    if not path.is_absolute():
        path = (ROOT / path) if (ROOT / path).exists() else Path.cwd() / path
    report = check(path)

    if report.rows and not args.quiet:
        names = ", ".join(r.key for r in report.rows if r.status == BLOCKED)
        print(
            f"{path.name}: {len(report.rows)} rows "
            f"({report.runnable} 可跑 / {report.blocked} 缺件)"
        )
        if names:
            print(f"  blocked (not executable in this window): {names}")

    parse_failure = any(p.startswith(("document not found", "main table", "results table")) for p in report.problems)
    if report.problems:
        for problem in report.problems:
            print(problem, file=sys.stderr)
        print(f"FAIL {len(report.problems)} problem(s)", file=sys.stderr)
        return 2 if parse_failure else 1
    if not args.quiet:
        print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
