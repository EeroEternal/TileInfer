#!/usr/bin/env python3
"""Audit commit hygiene over a range, using the same four gates as the pre-commit hook.

The hook can only look forward.  This tool answers the question the hook cannot: *how much
of the existing history would the hook have rejected, and why*.  It is also the hook's own
verification -- a gate that has never rejected anything is not a gate.

    tools/commit_hygiene.py                 # audit the last 20 commits
    tools/commit_hygiene.py --range origin/main..HEAD
    tools/commit_hygiene.py --range HEAD~50..HEAD --show 40

Gates (identical to tools/git_hooks/pre-commit):
    H1  doc-only commit
    H3  code changed without tests and without docs
    H4  message cites no measured figure and names no verdict/rule word

H2 is a naming placeholder in the hook; it has no separate condition there either, so it is
not counted here.  Keeping the numbering aligned matters more than having a gate for every
number.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from typing import List, NamedTuple

DOC = re.compile(r"^(docs/|.*\.md$)")
CODE = re.compile(r"^(tileinfer/|tools/|benchmarks/)")
TEST = re.compile(r"^(tests/|.*/?test_.*\.py$|.*_test\.py$)")
EVIDENCE = re.compile(
    r"[0-9]+([.][0-9]+)?\s*(ms|us|µs|%|x|X|倍|TK?FLOPs?|TB/s|GB/s|tokens?/s|ms/步)"
)
VERDICT = re.compile(r"(判死|no-go|NO-GO|REJECT|逐位|INVALID|口径|契约|规则|纪律)")


class Commit(NamedTuple):
    sha: str
    subject: str
    body: str
    files: List[str]


def _git(*args: str) -> str:
    return subprocess.run(("git",) + args, capture_output=True, text=True,
                          check=True).stdout


def commits(spec: str) -> List[Commit]:
    raw = _git("log", "--format=@@%H%x01%s%x01%b%x02", "--name-only", spec)
    out: List[Commit] = []
    for chunk in raw.split("@@"):
        chunk = chunk.strip()
        if not chunk:
            continue
        head, _, rest = chunk.partition("\x02")
        parts = head.split("\x01")
        if len(parts) < 3:
            continue
        sha, subject, body = parts[0], parts[1], parts[2]
        files = [line.strip() for line in rest.splitlines() if line.strip()]
        out.append(Commit(sha, subject, body, files))
    return out


def judge(commit: Commit) -> List[str]:
    problems: List[str] = []
    files = commit.files
    if not files:
        return problems  # merge or empty commit: nothing to judge
    n_doc = sum(1 for f in files if DOC.match(f))
    n_code = sum(1 for f in files if CODE.match(f))
    n_test = sum(1 for f in files if TEST.match(f))

    if n_doc == len(files):
        problems.append("H1 doc-only")
    if n_code and not n_test and not n_doc:
        problems.append("H3 code without test or doc")
    text = commit.subject + "\n" + commit.body
    if not EVIDENCE.search(text) and not VERDICT.search(text):
        problems.append("H4 no evidence in message")
    return problems


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--range", dest="spec", default="HEAD~20..HEAD")
    parser.add_argument("--show", type=int, default=25,
                        help="how many rejected commits to print")
    args = parser.parse_args(argv[1:])

    try:
        rows = commits(args.spec)
    except subprocess.CalledProcessError as exc:
        print(f"commit_hygiene: git log failed: {exc}", file=sys.stderr)
        return 4
    if not rows:
        print(f"commit_hygiene: no commits in {args.spec}", file=sys.stderr)
        return 4

    rejected = [(c, judge(c)) for c in rows]
    bad = [(c, p) for c, p in rejected if p]
    counts: dict[str, int] = {}
    for _, problems in bad:
        for gate in problems:
            counts[gate.split()[0]] = counts.get(gate.split()[0], 0) + 1

    print(f"range {args.spec}: {len(rows)} commits, {len(bad)} would be rejected "
          f"({len(bad) / len(rows) * 100:.0f}%)")
    for gate in sorted(counts):
        print(f"  {gate}: {counts[gate]}")
    if bad:
        print()
        for commit, problems in bad[: args.show]:
            print(f"  {commit.sha[:8]}  {', '.join(problems):<32s} {commit.subject[:60]}")
        if len(bad) > args.show:
            print(f"  ... {len(bad) - args.show} more")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
