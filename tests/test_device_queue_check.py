"""The device-queue runbook checker: one case per way the runbook can quietly go stale.

Why these cases exist
---------------------
``tools/device_queue_check.py`` is the only thing standing between a card window and a table
whose numbers can no longer be judged.  Its four promises -- doc exists, rule has a threshold,
command is command-shaped, results table has a landing row -- are each violated here on purpose,
because a checker that only ever sees a good document is indistinguishable from one that returns
0 unconditionally.  One case also runs it against the *real* runbook: that is the regression
test for the deliverable itself.

Everything here is CPU-only: no NPU, no server, no vLLM.

Run: ``pytest tests/test_device_queue_check.py -q``.
"""

from __future__ import annotations

from pathlib import Path

from tools import device_queue_check as q

HEADER = "| # | 实验 | 卡 | 墙钟 | 命令 | 采集 | 判决（原文） | 文档 | 状态 |"
SEP = "|---|---|---|---|---|---|---|---|---|"
RES_HEADER = "| 候选 | 预测 | 实测 | 判决 | 落地? |"
RES_SEP = "|---|---|---|---|---|"

GOOD_ROW = (
    "| 1 | `A` 甲实验 | 1 | 3 min | `python tools/x.py` | /tmp/a.json | "
    "「`r ≤ 0.50` ⇒ 立项」 | [d](../design/d.md) | 可跑 |"
)
BLOCKED_ROW = (
    "| 2 | `B` 乙实验 | 1 | 5 min | 缺件：无 runner | /tmp/b.json | "
    "【非预注册】只有上界 0.84 | [d](../design/d.md) | 缺件 |"
)


def write_doc(
    tmp_path: Path, rows: list[str], results: list[str] | None = None, header: str = HEADER
) -> Path:
    """A minimal runbook: one main table, one results table, one existing design doc."""
    docs = tmp_path / "docs"
    (docs / "notes").mkdir(parents=True, exist_ok=True)
    (docs / "design").mkdir(parents=True, exist_ok=True)
    (docs / "design" / "d.md").write_text("# design\n", encoding="utf-8")

    if results is None:
        results = ["| `A` | 0.3 |  |  |  |", "| `B` | 0.1 |  |  |  |"]
    body = "\n".join([header, SEP, *rows, "", "## 结果", RES_HEADER, RES_SEP, *results, ""])
    path = docs / "notes" / "runbook.md"
    path.write_text(body, encoding="utf-8")
    return path


# --------------------------------------------------------------------- happy paths
def test_repository_runbook_passes():
    """The shipped runbook must satisfy its own contract (this is the deliverable's guard)."""
    report = q.check(Path(q.DEFAULT_DOC))
    assert report.problems == []
    assert len(report.rows) >= 8
    assert report.runnable >= 4
    assert report.blocked >= 1
    assert q.main([q.DEFAULT_DOC, "--quiet"]) == 0


def test_minimal_document_passes(tmp_path):
    report = q.check(write_doc(tmp_path, [GOOD_ROW, BLOCKED_ROW]))
    assert report.problems == []
    assert (report.runnable, report.blocked) == (1, 1)


def test_blocked_row_may_use_placeholders(tmp_path):
    """A 缺件 row keeps its doc and result row, but its rule/command may say 缺件."""
    report = q.check(write_doc(tmp_path, [BLOCKED_ROW]))
    assert report.problems == []


# --------------------------------------------------------------------- (a) document
def test_missing_document_link_fails(tmp_path):
    row = GOOD_ROW.replace("../design/d.md", "../design/nope.md")
    report = q.check(write_doc(tmp_path, [row]))
    assert len(report.problems) == 1
    assert "doc does not exist" in report.problems[0]
    assert "A" in report.problems[0]


def test_row_without_markdown_link_fails(tmp_path):
    row = GOOD_ROW.replace("[d](../design/d.md)", "docs/topics/moe.md")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("no markdown link" in p for p in report.problems)


# --------------------------------------------------------------------- (b) rule
def test_empty_rule_fails(tmp_path):
    row = GOOD_ROW.replace("「`r ≤ 0.50` ⇒ 立项」", "—")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("判决 rule is empty" in p for p in report.problems)


def test_rule_without_threshold_fails(tmp_path):
    row = GOOD_ROW.replace("「`r ≤ 0.50` ⇒ 立项」", "「按文档判」")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("no threshold" in p for p in report.problems)


def test_english_arrow_counts_as_a_threshold(tmp_path):
    row = GOOD_ROW.replace("「`r ≤ 0.50` ⇒ 立项」", "「HOLDS s in [0.07, 0.11] -> confirmed」")
    report = q.check(write_doc(tmp_path, [row]))
    assert report.problems == []


# --------------------------------------------------------------------- (c) command
def test_empty_command_fails(tmp_path):
    row = GOOD_ROW.replace("`python tools/x.py`", "—")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("命令 is empty" in p for p in report.problems)


def test_non_command_shaped_command_fails(tmp_path):
    row = GOOD_ROW.replace("`python tools/x.py`", "见设计文档 §5")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("not command-shaped" in p for p in report.problems)


def test_empty_capture_fails_for_runnable_row(tmp_path):
    row = GOOD_ROW.replace("/tmp/a.json", "—")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("采集 is empty" in p for p in report.problems)


# --------------------------------------------------------------------- (d) results
def test_missing_results_row_fails(tmp_path):
    report = q.check(write_doc(tmp_path, [GOOD_ROW, BLOCKED_ROW], results=["| `A` | 0.3 |  |  |  |"]))
    assert any("no row in the results table" in p and "B" in p for p in report.problems)


def test_results_table_without_measured_column_fails(tmp_path):
    path = write_doc(tmp_path, [GOOD_ROW])
    text = path.read_text(encoding="utf-8").replace("| 候选 | 预测 | 实测 | 判决 | 落地? |", "| 候选 | 预测 | 结论 |")
    path.write_text(text, encoding="utf-8")
    report = q.check(path)
    assert any("results table not found" in p for p in report.problems)
    assert q.main([str(path)]) == 2


# --------------------------------------------------------------------- schema / CLI
def test_unknown_status_fails(tmp_path):
    row = GOOD_ROW.replace("| 可跑 |", "| 待定 |")
    report = q.check(write_doc(tmp_path, [row]))
    assert any("状态 must be one of" in p for p in report.problems)


def test_column_count_mismatch_fails(tmp_path):
    row = GOOD_ROW.rsplit("|", 2)[0] + " |"  # drop the last cell
    report = q.check(write_doc(tmp_path, [row]))
    assert any("cell count" in p for p in report.problems)


def test_missing_main_table_is_a_parse_failure(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("# nothing here\n", encoding="utf-8")
    assert q.main([str(path)]) == 2


def test_cli_reports_problems_on_stderr(tmp_path, capsys):
    row = GOOD_ROW.replace("`python tools/x.py`", "—")
    path = write_doc(tmp_path, [row])
    rc = q.main([str(path)])
    captured = capsys.readouterr()
    assert rc == 1
    assert "MISSING[A]" in captured.err
    assert "FAIL 1 problem(s)" in captured.err
    assert "1 rows (1 可跑 / 0 缺件)" in captured.out
