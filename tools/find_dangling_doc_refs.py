#!/usr/bin/env python3
"""Report references to markdown documents that are no longer on disk.

The tree keeps a lot of prose and code comments that point at design notes by path,
sometimes with a line anchor (``path:123`` or ``path:123-130``).  When documents are
merged or retired those pointers rot silently: the text still reads as if the file
exists.  This tool walks the code/document roots, extracts every path that looks like
a repository document, and classifies it:

    ok          the file exists (a line anchor, if present, is in range and not blank)
    bad-line    the file exists but the anchor is out of range, inverted, or blank
    tombstone   the file is gone, but the reference is intentionally archival:
                  * it sits in the tombstone table (the archive index) or in the
                    "where did the merged documents go" table, or
                  * it sits in a verbatim archive appendix (``## 附录 P7``), or
                  * its target is one of the tracked documents recorded in the
                    archive index -- those are resolved through their sha, not by
                    opening the path.
    dangling    the file is gone and nothing records where it went.  These are the
                ones to fix.

Exit code is 0 only when there is no ``dangling`` and no ``bad-line`` row.

Usage::

    .work/qwen4/venv/bin/python tools/find_dangling_doc_refs.py
    .work/qwen4/venv/bin/python tools/find_dangling_doc_refs.py --all
    .work/qwen4/venv/bin/python tools/find_dangling_doc_refs.py --json /tmp/refs.json

A line carrying the marker ``doc-ref: ignore`` is skipped; it exists for synthetic
paths used by unit tests of *other* tools (a deliberately missing file is a fixture
there, not a rotten pointer).  A standalone line carrying ``doc-ref: ignore-next``
skips only the line after it, which is how a claim block keeps its ``source:`` line
syntactically clean.

A reference kept next to an explicit ``已归档`` (archived) note is a tombstone as
well: that is the prescribed fallback when a line-anchored pointer cannot be mapped
onto the merged document -- keep the original path and line, and say it is archived.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass, asdict

ROOT = pathlib.Path(__file__).resolve().parents[1]

DEFAULT_ROOTS = ("docs", "tileinfer", "tools", "tests", "benchmarks")
TEXT_SUFFIXES = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".txt", ".toml",
                 ".cfg", ".ini", ".rst"}
IGNORE_MARKER = "doc-ref: ignore"
IGNORE_NEXT = "doc-ref: ignore-next"
# ``doc-ref: ignore docs/x.md`` ignores just that one path on the line, so a real
# pointer sharing the line is still checked.
IGNORE_ONE_RE = re.compile(r"doc-ref:\s*ignore\s+(docs/[A-Za-z0-9_./\-]*\.md)")

# A document path, optionally followed by ``:line`` or ``:start-end``.  The leading
# look-behind keeps ``xdocs/...`` and ``./docs/...`` from being chopped into a false
# positive while still allowing the path to start a sentence or sit in backticks.
REF_RE = re.compile(
    r"(?<![\w./-])(docs/[A-Za-z0-9_./\-]*\.md)(?::(\d+)(?:-(\d+))?)?"
)

ARCHIVE_INDEX = "docs/archive-index.md"
DECISIONS = "docs/topics/decisions.md"
ARCHIVE_HEADING = re.compile(r"^##\s*附录\s*P7[:：]")
DECISIONS_MAPPING_HEADING = re.compile(r"^##\s*§9\b")


@dataclass
class Row:
    file: str
    line: int
    ref: str
    suffix: str
    status: str
    detail: str


def iter_text_files(root: pathlib.Path, roots: tuple[str, ...]):
    for rel in roots:
        base = root / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if not path.is_file():
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            parts = set(path.parts)
            if "__pycache__" in parts or ".git" in parts:
                continue
            if ".work" in parts:
                continue
            yield path


def archive_tombstones(root: pathlib.Path) -> set[str]:
    """Paths recorded in the archive index table (the 153 ``git rm`` tombstones)."""
    out: set[str] = set()
    path = root / ARCHIVE_INDEX
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\|\s*`(docs/[^`]+)`\s*\|", line)
        if m:
            out.add(m.group(1))
    return out


def archival_lines(root: pathlib.Path, rel: str, lines: list[str]) -> set[int]:
    """1-based lines whose content is an intentional archival record."""
    if rel == ARCHIVE_INDEX:
        return set(range(1, len(lines) + 1))
    marks: set[int] = set()
    if rel == DECISIONS:
        start = None
        for number, line in enumerate(lines, 1):
            if DECISIONS_MAPPING_HEADING.match(line):
                start = number
                break
        if start is not None:
            marks.update(range(start, len(lines) + 1))
    # A verbatim appendix restores a retired document inside the live tree.  Its
    # body is quoted history, not a live pointer; it must not be edited.
    in_archive = False
    for number, line in enumerate(lines, 1):
        if ARCHIVE_HEADING.match(line):
            in_archive = True
        if in_archive:
            marks.add(number)
    return marks


def line_problem(target: pathlib.Path, start: int, end: int | None) -> str | None:
    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:  # pragma: no cover - permissions are the only realistic case
        return f"cannot read: {exc}"
    count = len(lines)
    if start < 1 or start > count:
        return f"line {start} out of range (file has {count} lines)"
    if end is not None:
        if end < start:
            return f"range {start}-{end} is inverted"
        if end > count:
            return f"range end {end} out of range (file has {count} lines)"
        span = range(start, end + 1)
    else:
        span = (start,)
    if all(not lines[n - 1].strip() for n in span):
        return f"line {start} (and its range) is blank"
    return None


def _classify(root: pathlib.Path, rel: str, number: int, line: str,
              match: re.Match, archival: set[int],
              tombstones: set[str]) -> Row:
    ref = match.group(1)
    start = int(match.group(2)) if match.group(2) else None
    end = int(match.group(3)) if match.group(3) else None
    suffix = match.group(2) or ""
    if match.group(3):
        suffix = f"{suffix}-{match.group(3)}"
    target = root / ref
    if target.is_file():
        problem = line_problem(target, start, end) if start is not None else None
        if problem:
            return Row(rel, number, ref, suffix, "bad-line", problem)
        return Row(rel, number, ref, suffix, "ok", "")
    if number in archival:
        detail = {
            ARCHIVE_INDEX: "occurrence-in-archive-index",
            DECISIONS: "occurrence-in-decisions-§9",
        }.get(rel, "verbatim-archive-appendix")
        return Row(rel, number, ref, suffix, "tombstone", detail)
    if "已归档" in line:
        return Row(rel, number, ref, suffix, "tombstone", "archived-note")
    if ref in tombstones:
        return Row(rel, number, ref, suffix, "tombstone", "target-in-archive-index")
    return Row(rel, number, ref, suffix, "dangling", "not-in-archive-index")


def scan(root: pathlib.Path, roots: tuple[str, ...] = DEFAULT_ROOTS) -> list[Row]:
    tombstones = archive_tombstones(root)
    rows: list[Row] = []
    for path in iter_text_files(root, roots):
        rel = path.relative_to(root).as_posix()
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        lines = text.splitlines()
        archival = archival_lines(root, rel, lines)
        skip_next = False
        for number, line in enumerate(lines, 1):
            if skip_next:
                skip_next = False
                continue
            if IGNORE_NEXT in line:
                skip_next = True
                continue
            matches = list(REF_RE.finditer(line))
            if IGNORE_MARKER in line:
                only = set(IGNORE_ONE_RE.findall(line))
                if not only:
                    for match in matches:
                        rows.append(Row(rel, number, match.group(1),
                                        match.group(2) or "", "ignored",
                                        "doc-ref-ignore-marker"))
                    continue
                for match in matches:
                    if match.group(1) in only:
                        rows.append(Row(rel, number, match.group(1),
                                        match.group(2) or "", "ignored",
                                        "doc-ref-ignore-marker"))
                    else:
                        rows.append(_classify(root, rel, number, line, match,
                                              archival, tombstones))
                continue
            for match in matches:
                rows.append(_classify(root, rel, number, line, match,
                                      archival, tombstones))
    # A marker that names its own path is scanned twice (prose + marker); keep one.
    seen: set[tuple] = set()
    unique: list[Row] = []
    for row in rows:
        key = (row.file, row.line, row.ref, row.suffix, row.status, row.detail)
        if key not in seen:
            seen.add(key)
            unique.append(row)
    return unique


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=pathlib.Path, default=ROOT,
                        help="repository root to scan (default: the checkout)")
    parser.add_argument("--roots", default=",".join(DEFAULT_ROOTS),
                        help="comma-separated subdirectories to scan")
    parser.add_argument("--all", action="store_true", help="also print ok rows")
    parser.add_argument("--json", type=pathlib.Path, default=None,
                        help="write every row as JSON")
    args = parser.parse_args(argv)

    roots = tuple(part.strip() for part in args.roots.split(",") if part.strip())
    rows = scan(args.root.resolve(), roots)
    for row in rows:
        if row.status == "ok" and not args.all:
            continue
        tail = f" ({row.detail})" if row.detail else ""
        print(f"{row.file}:{row.line} | {row.ref}{':' + row.suffix if row.suffix else ''}"
              f" | {row.status}{tail}")

    counts = {name: 0 for name in ("ok", "bad-line", "tombstone", "dangling", "ignored")}
    for row in rows:
        counts[row.status] += 1
    files = len({row.file for row in rows})
    print(f"summary: ok={counts['ok']} bad-line={counts['bad-line']} "
          f"tombstone={counts['tombstone']} dangling={counts['dangling']} "
          f"ignored={counts['ignored']} rows={len(rows)} files={files}")
    if args.json:
        args.json.write_text(
            json.dumps({"summary": counts, "rows": [asdict(r) for r in rows]},
                       ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8",
        )
    return 0 if counts["dangling"] == 0 and counts["bad-line"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
