#!/usr/bin/env python3
"""删代码后的符号完整性检查 —— 本轮 `record_capture_done` 事故的机械化防线。

用法:
    python3 tools/symbol_gone_check.py <git-ref>

语义: 对 `<ref>` 中存在、工作树中仍存在的每个 `tileinfer/**.py`，比较顶层符号
(`def` / `class` / 大写常量) 集合；凡"删后消失、但本文件之外仍有引用"的名字一律列出。
**忽略** 常见词（`build` / `main` / `run` 等）——它们在别的文件里是普通词，不是引用。

退出码: 0 无问题；1 有"消失但仍被引用"的符号。
"""
from __future__ import annotations

import re
import subprocess
import sys
import pathlib

GENERIC = {
    "build", "main", "run", "get", "set", "load", "save", "test", "init", "setup",
    "forward", "update", "apply", "reset", "start", "stop", "check", "parse", "make",
}
SYM = re.compile(r"^(?:def|class)\s+(\w+)|^([A-Z_][A-Z0-9_]*)\s*[:=]", re.M)


def names(src: str) -> set[str]:
    return {m.group(1) or m.group(2) for m in SYM.finditer(src)}


def show(ref: str, path: str) -> str | None:
    r = subprocess.run(["git", "show", f"{ref}:{path}"], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else None


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    ref = sys.argv[1]
    tree = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", ref, "tileinfer/"],
        capture_output=True, text=True,
    ).stdout.split()
    corpus = {}
    for p in pathlib.Path(".").rglob("*.py"):
        if ".work" in str(p) or "__pycache__" in str(p):
            continue
        corpus[str(p)] = p.read_text(errors="ignore")

    problems = {}
    for f in [x for x in tree if x.endswith(".py")]:
        cur = pathlib.Path(f)
        if not cur.exists():
            continue
        before = show(ref, f)
        if before is None:
            continue
        lost = {n for n in names(before) - names(cur.read_text()) if n not in GENERIC}
        stem = pathlib.Path(f).stem
        for n in lost:
            # Only *qualified* use counts: `module.name`, or `from ... import name`.
            # A bare `name` is not evidence -- `_DUMMY` / `_kernel` are reused as private
            # locals and aliases across modules, which is exactly the false positive that
            # made the first version of this check useless.
            qual = re.compile(r"\b" + re.escape(stem) + r"\." + re.escape(n) + r"\b")
            imp = re.compile(r"from\s+\S+\s+import\s+[^\n]*?(?<!as )\b" + re.escape(n) + r"\b")
            outside = sum(len(qual.findall(t)) + len(imp.findall(t))
                          for path, t in corpus.items() if path != f)
            if outside:
                problems[f"{f}:{n}"] = outside

    if problems:
        print("符号消失但仍被引用（删多了）:")
        for k, v in sorted(problems.items()):
            print(f"  {k}  ({v} 处引用)")
        return 1
    print(f'ok: {ref} 之后没有「消失但仍被引用」的顶层符号')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
