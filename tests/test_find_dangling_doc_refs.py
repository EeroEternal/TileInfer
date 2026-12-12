"""Tests for ``tools/find_dangling_doc_refs.py``.

Every fixture lives in ``tmp_path`` so this module never adds a reference to the
real checkout.  Document paths are assembled from ``DOCS`` instead of being
written literally: the tool scans ``tests/`` too, and a literal path here would
show up in its own report.
"""

from __future__ import annotations

import json
import pathlib
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))

import find_dangling_doc_refs as m  # noqa: E402

DOCS = "docs"


def rel(*parts: str) -> str:
    """Build a repository-relative document path without a literal prefix."""
    return "/".join((DOCS, *parts))


def write(root: pathlib.Path, name: str, text: str) -> pathlib.Path:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def scan(root: pathlib.Path) -> list[m.Row]:
    return m.scan(root, roots=(DOCS,))


def statuses(rows: list[m.Row]) -> list[tuple[str, str]]:
    return [(row.status, row.detail) for row in rows]


def test_existing_document_is_ok(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\ntwo\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}`\n")

    rows = scan(tmp_path)

    assert [(row.status, row.ref, row.suffix) for row in rows] == [
        ("ok", rel("topics", "alive.md"), "")
    ]


def test_missing_document_is_dangling(tmp_path):
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('design', 'gone.md')}`\n")

    rows = scan(tmp_path)

    assert statuses(rows) == [("dangling", "not-in-archive-index")]


def test_line_anchor_in_range_is_ok(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\ntwo\nthree\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}:2-3`\n")

    rows = scan(tmp_path)

    assert [(row.status, row.suffix) for row in rows] == [("ok", "2-3")]


def test_line_out_of_range_is_bad_line(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\ntwo\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}:99999`\n")

    rows = scan(tmp_path)

    assert statuses(rows) == [("bad-line", "line 99999 out of range (file has 2 lines)")]


def test_inverted_range_is_bad_line(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\ntwo\nthree\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}:3-2`\n")

    rows = scan(tmp_path)

    assert statuses(rows) == [("bad-line", "range 3-2 is inverted")]


def test_line_zero_is_bad_line(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}:0`\n")

    rows = scan(tmp_path)

    assert rows[0].status == "bad-line"
    assert "out of range" in rows[0].detail


def test_line_anchor_on_blank_line_is_reported(tmp_path):
    """A line number that lands on blank text points at the wrong content.

    Full semantic matching is not decidable, but a blank line is the structural
    subset that can be caught, so it must never be reported as ``ok``.
    """
    write(tmp_path, rel("topics", "alive.md"), "one\n\nthree\n")
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('topics', 'alive.md')}:2`\n")

    rows = scan(tmp_path)

    assert statuses(rows) == [("bad-line", "line 2 (and its range) is blank")]


def test_target_listed_in_archive_index_is_tombstone(tmp_path):
    write(
        tmp_path,
        rel("archive-index.md"),
        "| path | sha |\n|---|---|\n| `%s` | abc123 |\n" % rel("notes", "gone.md"),
    )
    write(tmp_path, rel("notes", "ref.md"), f"see `{rel('notes', 'gone.md')}:12`\n")

    rows = scan(tmp_path)

    assert ("tombstone", "target-in-archive-index") in statuses(rows)


def test_occurrence_inside_archive_index_is_tombstone(tmp_path):
    write(
        tmp_path,
        rel("archive-index.md"),
        f"The retired `{rel('notes', 'gone.md')}:12` is fetched with git show.\n",
    )

    rows = scan(tmp_path)

    assert statuses(rows) == [("tombstone", "occurrence-in-archive-index")]


def test_occurrence_inside_decisions_mapping_is_tombstone(tmp_path):
    write(
        tmp_path,
        rel("topics", "decisions.md"),
        "## §9 原文件 → 新位置\n\n"
        f"| `{rel('notes', 'gone.md')}` | `decisions.md` §1 |\n\n"
        f"a live pointer elsewhere: `{rel('notes', 'still-gone.md')}`\n",
    )

    rows = scan(tmp_path)

    assert statuses(rows) == [
        ("tombstone", "occurrence-in-decisions-§9"),
        ("tombstone", "occurrence-in-decisions-§9"),
    ]


def test_occurrence_inside_verbatim_appendix_is_tombstone(tmp_path):
    write(
        tmp_path,
        rel("topics", "platform_facts.md"),
        f"## 附录 P7：原文存档\n\n`{rel('design', 'gone.md')}`\n",
    )

    rows = scan(tmp_path)

    assert statuses(rows) == [("tombstone", "verbatim-archive-appendix")]


def test_archived_note_is_tombstone(tmp_path):
    write(
        tmp_path,
        rel("notes", "ref.md"),
        f"原 `{rel('notes', 'gone.md')}:6`，已归档\n",
    )

    rows = scan(tmp_path)

    assert statuses(rows) == [("tombstone", "archived-note")]


def test_inline_marker_skips_only_the_named_path(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\n")
    write(
        tmp_path,
        rel("notes", "ref.md"),
        "`%s` <!-- doc-ref: ignore %s --> and `%s`\n"
        % (rel("design", "fake.md"), rel("design", "fake.md"), rel("topics", "alive.md")),
    )

    rows = scan(tmp_path)

    assert statuses(rows) == [("ignored", "doc-ref-ignore-marker"), ("ok", "")]


def test_ignore_next_marker_skips_exactly_one_line(tmp_path):
    write(
        tmp_path,
        rel("notes", "ref.md"),
        f"# doc-ref: ignore-next\n`{rel('design', 'fixture.md')}`\n"
        f"`{rel('design', 'real.md')}`\n",
    )

    rows = scan(tmp_path)

    assert [(row.line, row.status) for row in rows] == [(3, "dangling")]


def test_main_returns_zero_when_only_tombstones(tmp_path, capsys):
    write(
        tmp_path,
        rel("archive-index.md"),
        "| path | sha |\n|---|---|\n| `%s` | abc |\n" % rel("notes", "gone.md"),
    )
    write(tmp_path, rel("notes", "ref.md"), f"`{rel('notes', 'gone.md')}`\n")

    code = m.main(["--root", str(tmp_path), "--roots", DOCS])

    assert code == 0
    out = capsys.readouterr().out
    assert "dangling=0" in out and "tombstone=" in out


def test_main_returns_one_on_dangling(tmp_path, capsys):
    write(tmp_path, rel("notes", "ref.md"), f"`{rel('design', 'gone.md')}`\n")

    code = m.main(["--root", str(tmp_path), "--roots", DOCS])

    assert code == 1
    assert "dangling=1" in capsys.readouterr().out


def test_json_output_records_summary_and_rows(tmp_path):
    write(tmp_path, rel("topics", "alive.md"), "one\n")
    write(
        tmp_path,
        rel("notes", "ref.md"),
        f"`{rel('topics', 'alive.md')}` and `{rel('design', 'gone.md')}`\n",
    )
    out = tmp_path / "rows.json"

    code = m.main(["--root", str(tmp_path), "--roots", DOCS, "--json", str(out)])

    assert code == 1
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["summary"] == {
        "ok": 1, "bad-line": 0, "tombstone": 0, "dangling": 1, "ignored": 0,
    }
    assert {row["status"] for row in data["rows"]} == {"ok", "dangling"}
