#!/usr/bin/env python3
"""Reject commits that cannot be reviewed: too many files, mixed review units, undeclared paths.

Why this exists
---------------
The same reliability problem as an unverified number appears at the version-control layer:
a 97-file diff (``7b04de4``: +35973 lines across docs, tests, bridge and notes) cannot be
verified by a human, so nobody verified it.  A commit is reviewable when it answers exactly
one question.  That is a property of *the set of files in it*, which is mechanical, so it can
be checked by a machine instead of by resolve.

The hook in ``tools/git_hooks/pre-commit`` enforced the opposite habit (code + tests + docs +
a measured figure in one commit, doc-only commits rejected).  Both rules come from the same
observation -- "a commit must carry one change you can judge" -- but the hook measured the
presence of doc/test files rather than the size of the change, so a stage that accumulated
fifteen notes passed.  This tool measures the review unit.

Gates
-----
G1 size        changed files > ``--max-files`` (20).  A pure-deletion commit is capped by
               ``--max-deletions`` (200) instead: deleting is one question ("is each of these
               really unused?"), and no code can hide in a deletion.
G2 mixed unit  at most one review unit per commit.  ``production`` + ``artefacts`` and
               ``docs`` + ``artefacts`` always fail; ``production`` + ``docs`` fails unless the
               documentation is *coupled* -- at most ``--max-doc-files`` (2) files and
               ``--max-doc-lines`` (200) added lines, i.e. the registry row / rules paragraph
               that the change forces.  Bulk design or measurement prose is its own commit.
G3 declaration every changed path must match an entry of the commit message's ``Files:``
               block.  No block at all is a failure: the file list is part of the review.
G4 corpus      a **dated** corpus file (``data/prompts/*_<8 digits>.jsonl``) may be added but
               never overwritten in place: a fixed accuracy corpus whose bytes change silently
               makes every past accuracy number incomparable, and nothing in the commit would
               look wrong.  Editing one is a failure; add a new dated file instead.
G5 corpus sha  if a corpus file or its generator / frozen text is touched, the message must
               carry a ``Corpus: <64-hex>`` line naming the **content** sha (the sha computed
               with the ``source`` fields excluded).  The full-file sha also moves when a doc
               path is renamed, so it cannot tell a real corpus change from a cosmetic one.

Usage
-----
    tools/check_commit_scope.py HEAD                 # audit one commit
    tools/check_commit_scope.py --staged             # audit the staged diff (.git/COMMIT_EDITMSG)
    tools/check_commit_scope.py --staged --message-file /tmp/msg
    tools/check_commit_scope.py HEAD --json
    tools/check_commit_scope.py --print-classes --staged   # just show the classification

Exit codes: 0 the commit is in scope, 1 at least one gate failed, 2 usage/git error.

The core (``Change`` / ``classify`` / ``parse_declared`` / ``evaluate``) takes plain data and
never shells out, so ``tests/test_check_commit_scope.py`` exercises every gate without a
repository.  Dependency-free, CPU-only.

Message format
--------------
::

    fix(bridge): 拔掉 SHM reader 的忙轮询

    ...prose...

    Files:
      tileinfer/bridge/qwen4_shm_no_spin.py
      tests/test_qwen4_shm_no_spin.py

    Test: pytest tests/test_qwen4_shm_no_spin.py -q  (0 failed, was 0)
    Plan: 1fa2827ab06e73fb

``Files:`` also accepts a comma/space separated list on one line, and ``*``/``?`` globs
(``docs/notes/*.md``).  A ``Files:`` block runs until the first non-indented, non-bullet line.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import posixpath
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Iterable, Sequence

# --------------------------------------------------------------------------- classification
#
# The six review units.  ``tests/`` sits inside production on purpose: a code change and the
# test that pins it are one unit (there is no way to review either alone).  ``tooling`` and
# ``config`` are auxiliary -- they may ride along with one unit, because a runner or an ignore
# pattern is part of the change it serves, and neither can change shipped behaviour.

PRODUCTION = "production"
DOCS = "docs"
ARTEFACTS = "artefacts"
TOOLING = "tooling"
REFERENCE = "reference"
CONFIG = "config"

CLASSES = (PRODUCTION, DOCS, ARTEFACTS, TOOLING, REFERENCE, CONFIG)

#: Units that each deserve their own commit.  ``artefacts`` is in here because a measurement
#: dump is provenance for a claim, not a side effect of a code edit.
UNITS = (PRODUCTION, DOCS, ARTEFACTS)

#: Extensions whose appearance outside ``docs/``/``data/`` means "this is a measurement dump".
ARTEFACT_SUFFIXES = (".json", ".jsonl", ".csv", ".tsv", ".npy", ".npz", ".png", ".jpg",
                     ".svg", ".log", ".txt", ".prof", ".trace", ".sqlite", ".db", ".bin")

PRODUCTION_PREFIXES = ("tileinfer/", "tests/", "data/", "examples/")

#: The P7 corpus generator; touching it can change the bytes an accuracy run fed on.
CORPUS_GENERATOR = "tools/build_p7_prompts.py"
_DATED_CORPUS_RE = re.compile(r"^data/prompts/[A-Za-z0-9_.-]+_\d{8}\.jsonl$")
_CORPUS_SHA_RE = re.compile(r"^Corpus:\s*([0-9a-fA-F]{64})\b", re.MULTILINE)
TOOLING_PREFIXES = ("tools/", "scripts/", "benchmarks/")
REFERENCE_PREFIXES = ("reference/",)
DOCS_PREFIXES = ("docs/",)
CONFIG_PREFIXES = (".github/",)

#: Files with no directory component.  Packaging and the test session are production; the
#: licence, ignore rules and CI wiring are configuration; README is documentation.
ROOT_CLASS = {
    "pyproject.toml": PRODUCTION,
    "setup.py": PRODUCTION,
    "setup.cfg": PRODUCTION,
    "MANIFEST.in": PRODUCTION,
    "conftest.py": PRODUCTION,
    "pytest.ini": PRODUCTION,
    "tox.ini": PRODUCTION,
    "Makefile": TOOLING,
    "README.md": DOCS,
    "LICENSE": CONFIG,
    ".gitignore": CONFIG,
    ".gitattributes": CONFIG,
}


def _norm(path: str) -> str:
    """Normalise a diff path: ``/`` separators, no ``./`` or ``..``, no leading slash.

    ``posixpath.normpath`` alone is not enough: it would turn an empty path into ``"."``, so
    the empty case is handled first.
    """
    p = path.replace("\\", "/").strip()
    if not p:
        return ""
    p = posixpath.normpath(p).lstrip("/")
    return "" if p == "." else p


def classify(path: str) -> str:
    """Return the review unit a tracked path belongs to.

    ``docs/`` wins over the artefact-suffix rule on purpose: a PNG or JSON that a document
    embeds is documentation, and deleting the doc is the only way it stops being read.
    """
    p = _norm(path)
    if not p:
        return CONFIG
    if p.startswith(DOCS_PREFIXES):
        return DOCS
    if p.startswith(PRODUCTION_PREFIXES):
        return PRODUCTION
    if p.startswith(TOOLING_PREFIXES):
        return TOOLING
    if p.startswith(REFERENCE_PREFIXES):
        return REFERENCE
    if p.startswith(CONFIG_PREFIXES):
        return CONFIG
    head = p.split("/", 1)[0]
    if "/" not in p and p in ROOT_CLASS:
        return ROOT_CLASS[p]
    if p.startswith("artifacts/"):
        return ARTEFACTS
    if p.lower().endswith(ARTEFACT_SUFFIXES):
        return ARTEFACTS
    return CONFIG if head.startswith(".") else PRODUCTION


# --------------------------------------------------------------------------- data model


@dataclass(frozen=True)
class Change:
    """One path in a diff.

    ``status`` is git's name-status letter: ``A`` added, ``M`` modified, ``D`` deleted,
    ``R`` renamed (``old_path`` names the source), ``T`` type change.  ``added``/``deleted``
    are line counts, used only for the coupled-documentation budget.
    """

    path: str
    status: str = "M"
    old_path: str = ""
    added: int = 0
    deleted: int = 0

    @property
    def removed(self) -> bool:
        return self.status == "D"

    @property
    def cls(self) -> str:
        return classify(self.path)


@dataclass
class Finding:
    gate: str
    detail: str

    def __str__(self) -> str:
        return f"{self.gate}: {self.detail}"


@dataclass
class Report:
    changes: list[Change] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    declared: list[str] = field(default_factory=list)
    undeclared: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.findings

    def by_class(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for c in self.changes:
            out.setdefault(c.cls, []).append(c.path)
        return {k: sorted(v) for k, v in sorted(out.items())}

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "files": len(self.changes),
            "deletions": sum(1 for c in self.changes if c.removed),
            "classes": self.by_class(),
            "declared": self.declared,
            "undeclared": self.undeclared,
            "notes": self.notes,
            "findings": [{"gate": f.gate, "detail": f.detail} for f in self.findings],
        }


# ------------------------------------------------------------------ message declaration

_DECL_HEAD = re.compile(r"^\s*(?:Files|文件)\s*[:：]\s*(?P<rest>.*)$", re.IGNORECASE)
_BULLET = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+(?P<path>\S.*)$")
_STOP_WORDS = re.compile(r"^[A-Z][A-Za-z-]*\s*[:：]")


def is_dated_corpus(path: str) -> bool:
    """A fixed corpus is a *dated* artefact: ``data/prompts/<name>_<YYYYMMDD>.jsonl``."""
    return bool(_DATED_CORPUS_RE.match(path))


def is_corpus_surface(path: str) -> bool:
    """Anything whose change can alter the bytes an accuracy run fed on."""
    return (
        is_dated_corpus(path)
        or path.startswith("data/prompts/frozen/")
        or path == "data/prompts/PROVENANCE.md"
        or path == CORPUS_GENERATOR
    )


def parse_corpus_sha(message: str) -> Optional[str]:
    """The ``Corpus: <sha256>`` line, if present.  Lower-cased for comparison."""
    m = _CORPUS_SHA_RE.search(message or "")
    return m.group(1).lower() if m else None


def parse_declared(message: str) -> list[str]:
    """Extract the declared file list from a commit message.

    Accepts ``Files: a.py, b.py`` on one line, a bulleted block under ``Files:``, and bare
    indented lines under it.  The block ends at the first line that is neither indented nor a
    bullet (so a following ``Test:`` line is not swallowed).
    """
    lines = message.splitlines()
    declared: list[str] = []
    for i, line in enumerate(lines):
        m = _DECL_HEAD.match(line)
        if not m:
            continue
        rest = m.group("rest").strip()
        if rest:
            declared.extend(_split_inline(rest))
            continue
        # block form: consume following indented / bulleted lines
        for follow in lines[i + 1:]:
            if not follow.strip():
                if declared:
                    break
                continue
            bullet = _BULLET.match(follow)
            indented = follow[:1].isspace()
            if not indented and not bullet:
                break
            if _STOP_WORDS.match(follow.strip()) and not bullet:
                break
            text = (bullet.group("path") if bullet else follow).strip()
            text = text.strip("`'\"").rstrip(",")
            if text:
                declared.extend(_split_inline(text))
        break
    # de-duplicate, keep order
    seen: set[str] = set()
    out = []
    for d in declared:
        key = _norm(d)
        if key and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _split_inline(text: str) -> list[str]:
    parts = re.split(r"[,\s]+", text)
    return [p.strip("`'\"") for p in parts if p.strip("`'\"")]


def matches_declaration(path: str, declared: Iterable[str]) -> bool:
    p = _norm(path)
    base = p.rsplit("/", 1)[-1]
    for entry in declared:
        e = _norm(entry)
        if not e:
            continue
        if e == p or e == base:
            return True
        if any(ch in e for ch in "*?[") and (fnmatch.fnmatch(p, e) or fnmatch.fnmatch(base, e)):
            return True
        if e.endswith("/") and p.startswith(e):
            return True
    return False


# --------------------------------------------------------------------------- the gates


def evaluate(
    changes: Sequence[Change],
    message: str = "",
    *,
    max_files: int = 20,
    max_deletions: int = 200,
    max_doc_files: int = 2,
    max_doc_lines: int = 200,
) -> Report:
    """Apply G1/G2/G3 to a diff.  Pure function: no git, no filesystem."""
    report = Report(changes=list(changes))
    if not report.changes:
        report.notes.append("empty diff: nothing to review")
        return report

    removed = [c for c in report.changes if c.removed]
    pure_removal = len(removed) == len(report.changes)

    # --- G1 size
    if pure_removal:
        if len(report.changes) > max_deletions:
            report.findings.append(
                Finding("G1-size", f"{len(report.changes)} deletions exceeds --max-deletions "
                                   f"{max_deletions}")
            )
        report.notes.append(f"pure removal of {len(report.changes)} files")
    elif len(report.changes) > max_files:
        report.findings.append(
            Finding("G1-size", f"{len(report.changes)} changed files exceeds --max-files "
                               f"{max_files}")
        )

    # --- G2 mixed review unit
    touched = {c.cls for c in report.changes}
    units = sorted(touched & set(UNITS))
    doc_changes = [c for c in report.changes if c.cls == DOCS]
    doc_lines = sum(c.added for c in doc_changes)
    coupled_docs = (
        PRODUCTION in touched
        and DOCS in touched
        and len(doc_changes) <= max_doc_files
        and doc_lines <= max_doc_lines
    )
    if ARTEFACTS in touched and (PRODUCTION in touched or DOCS in touched):
        report.findings.append(
            Finding(
                "G2-mixed",
                "measurement artefacts belong to the commit that claims them, not to a code "
                "or doc change: " + ", ".join(report.by_class().get(ARTEFACTS, [])),
            )
        )
    elif PRODUCTION in touched and DOCS in touched:
        if coupled_docs:
            report.notes.append(
                f"coupled documentation: {len(doc_changes)} file(s), +{doc_lines} line(s) "
                "travels with the code change"
            )
        else:
            report.findings.append(
                Finding(
                    "G2-mixed",
                    f"production change carries {len(doc_changes)} doc file(s) / +{doc_lines} "
                    f"doc line(s) (budget {max_doc_files} files, {max_doc_lines} lines); "
                    "split the design/measurement prose into its own commit",
                )
            )
    elif len(units) > 1:
        report.findings.append(
            Finding("G2-mixed", "mixed review units: " + ", ".join(units))
        )

    # --- G3 declaration
    report.declared = parse_declared(message)
    if not report.declared:
        report.findings.append(
            Finding("G3-declaration", "commit message has no 'Files:' block declaring the paths")
        )
    else:
        missing = [c.path for c in report.changes
                   if not matches_declaration(c.path, report.declared)]
        report.undeclared = missing
        if missing:
            shown = ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else "")
            report.findings.append(
                Finding("G3-declaration",
                        f"{len(missing)} changed file(s) not declared in 'Files:': {shown}")
            )

    # --- G4 corpus immutability / G5 corpus sha
    dated = [c for c in report.changes if is_dated_corpus(c.path)]
    overwritten = [c.path for c in dated if c.status not in ("A", "R")]
    if overwritten:
        report.findings.append(
            Finding("G4-corpus",
                    "dated corpus file(s) modified in place -- a fixed accuracy corpus must "
                    "be append-only: add a new dated file, keep the old bytes: "
                    + ", ".join(overwritten[:4]))
        )
    touched = [c.path for c in report.changes if is_corpus_surface(c.path)]
    if touched:
        sha = parse_corpus_sha(message)
        if sha is None:
            report.findings.append(
                Finding("G5-corpus-sha",
                        f"{len(touched)} corpus surface file(s) changed but the message has no "
                        "'Corpus: <64-hex>' line naming the content sha")
            )
    return report


# --------------------------------------------------------------------------- git plumbing


class GitError(RuntimeError):
    pass


def _git(args: Sequence[str], cwd: str | None = None) -> str:
    try:
        proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              check=False)
    except OSError as exc:  # no git, or cwd does not exist: a usage error, never a pass
        raise GitError(f"cannot run git {' '.join(args)}: {exc}") from exc
    if proc.returncode != 0:
        raise GitError(f"git {' '.join(args)}: {proc.stderr.strip() or proc.returncode}")
    return proc.stdout


def parse_name_status(text: str) -> list[Change]:
    """Parse ``git diff --name-status`` output (``-M`` renames included)."""
    changes: list[Change] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0].strip()
        if status.startswith("R") and len(parts) >= 3:
            changes.append(Change(path=parts[2].strip(), status="R",
                                  old_path=parts[1].strip()))
        elif len(parts) >= 2:
            changes.append(Change(path=parts[1].strip(), status=status[:1]))
    return changes


def parse_numstat(text: str) -> dict[str, tuple[int, int]]:
    """Map path -> (added, deleted) from ``git diff --numstat`` (``-`` means binary)."""
    out: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        add, dele, path = parts[0], parts[1], parts[2].strip()
        try:
            out[path] = (int(add), int(dele))
        except ValueError:
            out[path] = (0, 0)  # binary
    return out


def _apply_numstat(changes: list[Change], numstat: dict[str, tuple[int, int]]) -> list[Change]:
    out = []
    for c in changes:
        added, deleted = numstat.get(c.path, (c.added, c.deleted))
        out.append(Change(path=c.path, status=c.status, old_path=c.old_path,
                          added=added, deleted=deleted))
    return out


def diff_staged(cwd: str | None = None) -> list[Change]:
    changes = parse_name_status(_git(["diff", "--cached", "--name-status", "-M"], cwd))
    numstat = parse_numstat(_git(["diff", "--cached", "--numstat", "-M"], cwd))
    return _apply_numstat(changes, numstat)


def diff_commit(rev: str, cwd: str | None = None) -> list[Change]:
    base = ["show", "--format=", "-M", rev]
    changes = parse_name_status(_git([*base, "--name-status"], cwd))
    numstat = parse_numstat(_git([*base, "--numstat"], cwd))
    return _apply_numstat(changes, numstat)


def message_of(rev: str, cwd: str | None = None) -> str:
    return _git(["log", "-1", "--format=%B", rev], cwd)


def default_staged_message(cwd: str | None = None) -> str:
    """The message a commit *would* have: ``.git/COMMIT_EDITMSG`` or ``$GIT_EDITOR`` output."""
    try:
        root = _git(["rev-parse", "--show-toplevel"], cwd).strip()
    except GitError:
        return ""
    path = Path(root) / ".git" / "COMMIT_EDITMSG"
    if path.is_file():
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


# --------------------------------------------------------------------------- reporting


def render(report: Report, stream=sys.stdout) -> None:
    units = report.by_class()
    print(f"files: {len(report.changes)}  deletions: "
          f"{sum(1 for c in report.changes if c.removed)}", file=stream)
    for cls in CLASSES:
        items = units.get(cls)
        if not items:
            continue
        print(f"  {cls:<11} {len(items):3d}  " + ", ".join(items[:5])
              + (" ..." if len(items) > 5 else ""), file=stream)
    for note in report.notes:
        print(f"  note: {note}", file=stream)
    if report.ok:
        print("scope: OK", file=stream)
    else:
        print("scope: REJECTED", file=stream)
        for finding in report.findings:
            print(f"  {finding}", file=stream)


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="check_commit_scope.py",
        description="Fail when a commit is too large, mixes review units, or hides a path "
                    "from its own message.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit codes: 0 in scope, 1 gate failed, 2 usage or git error.\n"
            "gates: G1-size (file count), G2-mixed (one review unit per commit), "
            "G3-declaration (Files: block covers every path)."
        ),
    )
    parser.add_argument("rev", nargs="*", help="commit-ish to audit (default: --staged)")
    parser.add_argument("--staged", action="store_true", help="audit the staged diff")
    parser.add_argument("--message-file", help="read the commit message from this file")
    parser.add_argument("--message", help="commit message text (for scripts/tests)")
    parser.add_argument("--max-files", type=int, default=20, help="G1: file budget (default 20)")
    parser.add_argument("--max-deletions", type=int, default=200,
                        help="G1: file budget for a pure-deletion commit (default 200)")
    parser.add_argument("--max-doc-files", type=int, default=2,
                        help="G2: doc files allowed beside a code change (default 2)")
    parser.add_argument("--max-doc-lines", type=int, default=200,
                        help="G2: added doc lines allowed beside a code change (default 200)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--print-classes", action="store_true",
                        help="print the classification and exit 0 (no gates)")
    parser.add_argument("--root", default=None, help="git working tree (default: cwd)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cwd = args.root
    try:
        if args.staged:
            changes = diff_staged(cwd)
            message = args.message
            if message is None and args.message_file:
                message = Path(args.message_file).read_text(encoding="utf-8", errors="replace")
            if message is None:
                message = default_staged_message(cwd)
        else:
            rev = args.rev[0] if args.rev else "HEAD"
            changes = diff_commit(rev, cwd)
            message = args.message
            if message is None and args.message_file:
                message = Path(args.message_file).read_text(encoding="utf-8", errors="replace")
            if message is None:
                message = message_of(rev, cwd)
    except GitError as exc:
        print(f"check_commit_scope: {exc}", file=sys.stderr)
        return 2

    if args.print_classes:
        report = Report(changes=changes)
        for cls, paths in report.by_class().items():
            for path in paths:
                print(f"{cls}\t{path}")
        return 0

    report = evaluate(
        changes,
        message,
        max_files=args.max_files,
        max_deletions=args.max_deletions,
        max_doc_files=args.max_doc_files,
        max_doc_lines=args.max_doc_lines,
    )
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        render(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
