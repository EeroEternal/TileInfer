#!/usr/bin/env python3
"""Check machine-readable numeric claims embedded in markdown documents.

A document carries a claim in a fenced block::

    ```claim
    id: hc_mix.t1_cost
    expr: 81 * 19.65 us
    equals: 1.59 ms +/- 0.02
    percent_of: {numerator: 81 * 19.65 us, denominator: 9.42 ms} == 16.9% +/- 0.2
    direction: lower_is_better
    source: docs/topics/hc_chain.md:16
    code: tileinfer/providers/capability/hc_mix.py@06b93170
    artifact: .work/qwen4/exec_decomp/1211_134655/summary.json#1/period_ms
    ```

The block is parsed line by line (``key: value``); there is deliberately no YAML
dependency.  ``expr`` and every other arithmetic field go through a small
tokenizer/recursive-descent evaluator over numbers, the unit table below,
``+ - * /`` and parentheses.  ``eval`` is never called.

Sections
--------
1. grammar / parser     -- ``parse_claim_block``
2. units + evaluator    -- ``evaluate`` / ``Quantity``
3. provenance           -- ``verify_ref`` (file, line range, JSON pointer, sha256)
4. direction guard      -- ``check_convention``
5. reporting / CLI      -- ``main``

Exit codes
----------
0  every claim reproduced, no drift
1  at least one *unexpected* arithmetic/direction/unit failure
2  usage or grammar error (a claim block could not be parsed)
3  documented findings only: every ``expect: fail`` claim fails as expected
4  a claim marked ``expect: fail`` now passes (stale finding -- update the doc)
5  provenance drift: missing file, out-of-range line, unresolvable JSON pointer,
   or a ``code:`` sha256 prefix that no longer matches the file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DOCS = (
    "docs/topics/*.md",
    "docs/optimization-registry.md",
)

# --------------------------------------------------------------------------- units
#
# Canonical magnitude per dimension: time -> seconds, percent -> percentage points,
# count -> items, ratio -> a plain factor (1.0 == 100 %), scalar -> no unit written,
# bytes -> bytes, rate -> bytes per second.
# ``%`` is kept as percentage *points* (16.9 % -> 16.9) so that an expression such as
# ``(1.0879 - 1) * 100`` can be compared against ``8.8%`` without a hidden /100.
#
# Byte units are strictly *two families*, never mixed:
#   decimal  KB = 1000 B, MB = 10^6 B, GB = 10^9 B, TB = 10^12 B
#   binary   KiB = 1024 B, MiB = 1024^2 B, GiB = 1024^3 B
# ``KB`` vs ``KiB`` is a real 2.4 % difference; the repo's ledgers use decimal
# ``GB``/``TB`` for measured bandwidth and binary ``MiB``/``GiB`` for allocation
# sizes, so both spellings are accepted but are *not* synonyms.

_BYTE_SCALE: dict[str, int] = {
    "B": 1,
    "KiB": 1024,
    "MiB": 1024**2,
    "GiB": 1024**3,
    "KB": 1000,
    "MB": 1000**2,
    "GB": 1000**3,
    "TB": 1000**4,
}

UNITS: dict[str, tuple[str, float]] = {
    "us": ("time", 1e-6),
    "ms": ("time", 1e-3),
    "s": ("time", 1.0),
    "count": ("count", 1.0),
    "x": ("ratio", 1.0),
    "%": ("percent", 1.0),
    "": ("scalar", 1.0),
}
for _byte_unit, _byte_scale in _BYTE_SCALE.items():
    UNITS[_byte_unit] = ("bytes", float(_byte_scale))
    UNITS[f"{_byte_unit}/s"] = ("rate", float(_byte_scale))
del _byte_unit, _byte_scale

DIM_LABEL = {
    "time": "a duration",
    "count": "a count",
    "ratio": "a ratio (x)",
    "percent": "a percentage",
    "scalar": "a bare number",
    "bytes": "a byte count",
    "rate": "a byte rate (bytes/s)",
}

DIRECTIONS = ("lower_is_better", "higher_is_better", "neutral")
READINGS = ("faster", "slower", "same", "neutral")
VERDICTS = ("pass", "fail")


class ClaimError(ValueError):
    """A claim is malformed or cannot be evaluated."""


# --------------------------------------------------------------------- evaluator


@dataclass(frozen=True)
class Quantity:
    mag: float  # canonical magnitude (see UNITS)
    dim: str
    unit: str  # display unit of the literal that produced it ("" for scalar)

    def shown(self, unit: str | None = None) -> str:
        unit = self.unit if unit is None else unit
        scale = UNITS[unit][1]
        return f"{_fmt(self.mag / scale)} {unit}".rstrip()


def _fmt(x: float) -> str:
    if x == 0:
        return "0"
    if abs(x) >= 1e5 or abs(x) < 1e-4:
        return f"{x:.6g}"
    text = f"{x:.6f}".rstrip("0").rstrip(".")
    return text or "0"


_NUM_RE = re.compile(r"(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?")
# Longest first so ``MiB/s`` wins over ``MiB`` and ``MiB`` over ``B``.
_UNIT_RE = re.compile(
    "|".join(re.escape(unit) for unit in sorted((u for u in UNITS if u), key=len, reverse=True))
)
_OPS = set("+-*/()")


def tokenize(src: str) -> list[tuple[str, str]]:
    """Split an expression into ('num'|'unit'|'op', text) tokens.

    Anything outside ``numbers + units + - * / ( )`` is rejected, which is what keeps
    this from being an ``eval``: there is no name lookup and no call syntax.
    """
    toks: list[tuple[str, str]] = []
    i, n = 0, len(src)
    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        if ch in _OPS:
            toks.append(("op", ch))
            i += 1
            continue
        m = _NUM_RE.match(src, i)
        if m:
            toks.append(("num", m.group(0)))
            i = m.end()
            continue
        m = _UNIT_RE.match(src, i)
        if m and (m.end() >= n or not (src[m.end()].isalnum() or src[m.end()] == "_")):
            toks.append(("unit", m.group(0)))
            i = m.end()
            continue
        raise ClaimError(
            f"unsupported token at {src!r}[{i}]: {ch!r} "
            "(only numbers; units us/ms/s/count/x/% and B/KiB/MiB/GiB/KB/MB/GB/TB "
            "plus their '/s' rate forms; + - * / and parentheses)"
        )
    if not toks:
        raise ClaimError("empty expression")
    return toks


class _Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = tokenize(src)
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self) -> tuple[str, str]:
        tok = self.peek()
        if tok is None:
            raise ClaimError(f"unexpected end of expression {self.src!r}")
        self.pos += 1
        return tok

    def parse(self) -> Quantity:
        value = self.expr()
        if self.peek() is not None:
            kind, text = self.peek()  # type: ignore[misc]
            raise ClaimError(f"trailing {kind} {text!r} in expression {self.src!r}")
        return value

    def expr(self) -> Quantity:
        value = self.term()
        while True:
            tok = self.peek()
            if tok is None or tok[0] != "op" or tok[1] not in "+-":
                return value
            self.take()
            value = _combine(value, self.term(), tok[1])
            if value is None:  # pragma: no cover - _combine raises
                raise ClaimError("unreachable")

    def term(self) -> Quantity:
        value = self.unary()
        while True:
            tok = self.peek()
            if tok is None or tok[0] != "op" or tok[1] not in "*/":
                return value
            self.take()
            value = _combine(value, self.unary(), tok[1])

    def unary(self) -> Quantity:
        tok = self.peek()
        if tok is not None and tok[0] == "op" and tok[1] in "+-":
            self.take()
            inner = self.unary()
            if tok[1] == "+":
                return inner
            return Quantity(-inner.mag, inner.dim, inner.unit)
        return self.atom()

    def atom(self) -> Quantity:
        tok = self.take()
        if tok[0] == "num":
            value = float(tok[1])
            nxt = self.peek()
            unit = ""
            if nxt is not None and nxt[0] == "unit":
                unit = self.take()[1]
            dim, scale = UNITS[unit]
            return Quantity(value * scale, dim, unit)
        if tok[0] == "op" and tok[1] == "(":
            inner = self.expr()
            closing = self.take()
            if closing != ("op", ")"):
                raise ClaimError(f"missing ')' in expression {self.src!r}")
            return inner
        raise ClaimError(f"unexpected {tok[0]} {tok[1]!r} in expression {self.src!r}")


def _combine(a: Quantity, b: Quantity, op: str) -> Quantity:
    if op in "+-":
        if a.dim == b.dim:
            dim = a.dim
        elif {a.dim, b.dim} <= {"scalar", "count"}:
            dim = "count"
        elif {a.dim, b.dim} <= {"scalar", "percent"}:
            dim = "percent"
        else:
            raise ClaimError(
                f"cannot {op} {DIM_LABEL[a.dim]} and {DIM_LABEL[b.dim]} "
                f"(units must match: {a.unit or 'scalar'} vs {b.unit or 'scalar'})"
            )
        mag = a.mag + b.mag if op == "+" else a.mag - b.mag
        unit = a.unit if a.dim != "scalar" else b.unit
        return Quantity(mag, dim, unit)

    if op == "/":
        if b.mag == 0:
            raise ClaimError("division by zero")
        if b.dim == "scalar":
            return Quantity(a.mag / b.mag, a.dim, a.unit)
        if a.dim == "bytes":
            if b.dim == "time":
                return Quantity(a.mag / b.mag, "rate", "B/s")
            if b.dim == "bytes":
                return Quantity(a.mag / b.mag, "ratio", "x")
            if b.dim == "rate":
                return Quantity(a.mag / b.mag, "time", "s")
            raise ClaimError(f"cannot divide a byte count by {DIM_LABEL[b.dim]}")
        if a.dim == "rate":
            if b.dim == "rate":
                return Quantity(a.mag / b.mag, "ratio", "x")
            raise ClaimError(f"cannot divide a byte rate by {DIM_LABEL[b.dim]}")
        if a.dim == "time":
            if b.dim in ("time", "count", "ratio"):
                dim = "ratio" if b.dim == "time" else "time"
                return Quantity(a.mag / b.mag, dim, "x" if dim == "ratio" else "s")
            raise ClaimError(f"cannot divide a duration by {DIM_LABEL[b.dim]}")
        if a.dim == "count":
            if b.dim == "count":
                return Quantity(a.mag / b.mag, "ratio", "x")
            if b.dim == "ratio":
                return Quantity(a.mag / b.mag, "count", "count")
            raise ClaimError(f"cannot divide a count by {DIM_LABEL[b.dim]}")
        if a.dim == "ratio":
            if b.dim in ("ratio", "percent", "count"):
                return Quantity(a.mag / b.mag, "ratio", "x")
            raise ClaimError(f"cannot divide a ratio by {DIM_LABEL[b.dim]}")
        if a.dim == "percent":
            if b.dim == "percent":
                return Quantity(a.mag / b.mag, "ratio", "x")
            if b.dim in ("count", "ratio"):
                return Quantity(a.mag / b.mag, "percent", "%")
            raise ClaimError(f"cannot divide a percentage by {DIM_LABEL[b.dim]}")
        if a.dim == "scalar":
            if b.dim in ("time", "bytes", "rate"):
                raise ClaimError(f"cannot divide a bare number by {DIM_LABEL[b.dim]}")
            return Quantity(a.mag / b.mag, b.dim, b.unit)
        raise ClaimError(f"cannot divide {DIM_LABEL[a.dim]} by {DIM_LABEL[b.dim]}")

    # multiplication
    if a.dim == "scalar":
        return Quantity(a.mag * b.mag, b.dim, b.unit)
    if b.dim == "scalar":
        return Quantity(a.mag * b.mag, a.dim, a.unit)
    if {a.dim, b.dim} == {"time", "rate"}:
        return Quantity(a.mag * b.mag, "bytes", "B")
    if a.dim == "time" and b.dim == "time":
        raise ClaimError("cannot multiply two durations (no time^2 in this unit table)")
    if b.dim == "time":
        return _combine(b, a, "*")
    if a.dim == "time":
        if b.dim == "percent":
            raise ClaimError(
                "a percentage cannot scale a duration; write the factor as 'x' "
                "(e.g. 0.84 x) so the /100 does not sneak in twice"
            )
        if b.dim in ("bytes", "rate"):
            raise ClaimError(
                f"cannot multiply a duration by {DIM_LABEL[b.dim]} "
                "(no byte-seconds in this unit table)"
            )
        return Quantity(a.mag * b.mag, "time", "s")
    if "bytes" in (a.dim, b.dim) or "rate" in (a.dim, b.dim):
        raise ClaimError(f"cannot multiply {DIM_LABEL[a.dim]} and {DIM_LABEL[b.dim]}")
    if a.dim == "percent" and b.dim == "percent":
        raise ClaimError("cannot multiply two percentages")
    if "percent" in (a.dim, b.dim):
        return Quantity(a.mag * b.mag, "percent", "%")
    if a.dim == "count" and b.dim == "count":
        return Quantity(a.mag * b.mag, "count", "count")
    if "ratio" in (a.dim, b.dim):
        return Quantity(a.mag * b.mag, "ratio", "x")
    return Quantity(a.mag * b.mag, "count", "count")


def evaluate(src: str) -> Quantity:
    return _Parser(src).parse()


def _align(computed: Quantity, stated: Quantity) -> tuple[float, float, str]:
    """Bring two quantities into one comparison space.

    Returns ``(computed_mag, stated_mag, display_unit)``.  ``scalar`` is allowed to
    stand in for ``count`` and for ``percent`` (people write ``8.79`` next to
    ``8.8%``); ``ratio`` and ``percent`` convert by exactly 100.  Byte and byte-rate
    claims must state their unit: a bare number is not silently treated as bytes.
    """
    if computed.dim == stated.dim:
        return computed.mag, stated.mag, stated.unit
    pair = {computed.dim, stated.dim}
    if pair <= {"scalar", "count"} or pair <= {"scalar", "percent"}:
        return computed.mag, stated.mag, stated.unit
    if pair == {"ratio", "percent"}:
        if computed.dim == "ratio":
            return computed.mag * 100.0, stated.mag, "%"
        return computed.mag / 100.0, stated.mag, "x"
    raise ClaimError(
        f"unit mismatch: expression is {DIM_LABEL[computed.dim]}, "
        f"stated is {DIM_LABEL[stated.dim]}"
    )


def _tolerance(raw: str, stated: Quantity) -> float:
    tol = evaluate(raw)
    if tol.mag < 0:
        raise ClaimError("tolerance must be >= 0")
    if tol.dim == "scalar":
        # A bare tolerance is written in the stated value's display unit
        # ("1.59 ms +/- 0.02" means 0.02 ms, not 0.02 s).
        return tol.mag * UNITS[stated.unit][1]
    pair = {tol.dim, stated.dim}
    if tol.dim == stated.dim or pair <= {"scalar", "count"} or pair <= {"scalar", "percent"}:
        return tol.mag
    if pair == {"ratio", "percent"}:
        return tol.mag * 100.0 if tol.dim == "ratio" else tol.mag / 100.0
    raise ClaimError(
        f"tolerance unit mismatch: {DIM_LABEL[tol.dim]} vs stated {DIM_LABEL[stated.dim]}"
    )


# ------------------------------------------------------------------ claim records


@dataclass
class Ref:
    kind: str  # "source" | "code" | "artifact"
    raw: str
    path: str
    start: int | None = None
    end: int | None = None
    sha: str = ""
    pointer: str = ""
    status: str = "ok"
    detail: str = ""


@dataclass
class Expectation:
    """One ``equals`` / ``percent_of`` assertion attached to a claim."""

    label: str
    stated: float  # canonical
    computed: float  # canonical, in the same space as ``stated``
    unit: str  # display unit
    tolerance: float  # canonical
    low: float | None = None  # interval lower bound (canonical)
    high: float | None = None
    ok: bool = False
    error: str = ""

    def render(self) -> tuple[str, str, str]:
        scale = UNITS[self.unit][1]
        if self.low is not None and self.high is not None:
            stated = (
                f"{_fmt(self.low / scale)}..{_fmt(self.high / scale)} {self.unit}"
                f" \u00b1{_fmt(self.tolerance / scale)}"
            )
            computed = f"{_fmt(self.computed / scale)} {self.unit}"
            if self.low - self.tolerance <= self.computed <= self.high + self.tolerance:
                delta = "0"
            else:
                edge = self.low if self.computed < self.low else self.high
                delta = _fmt((self.computed - edge) / scale)
        else:
            stated = f"{_fmt(self.stated / scale)} {self.unit} \u00b1{_fmt(self.tolerance / scale)}"
            computed = f"{_fmt(self.computed / scale)} {self.unit}"
            delta = _fmt((self.computed - self.stated) / scale)
        return stated, computed, delta


@dataclass
class Claim:
    path: Path
    doc: str
    line: int
    id: str
    fields: dict[str, Any]
    refs: list[Ref] = field(default_factory=list)
    checks: list[Expectation] = field(default_factory=list)
    error: str = ""
    verdict: str = "PASS"

    @property
    def expect_fail(self) -> bool:
        return str(self.fields.get("expect", "pass")).lower() == "fail"


ALLOWED_KEYS = {
    "id",
    "expr",
    "equals",
    "percent_of",
    "direction",
    "reading",
    "source",
    "code",
    "artifact",
    "expect",
    "le",
    "ge",
    "note",
}
MULTI_KEYS = {"source", "code", "artifact", "percent_of"}
REQUIRED_KEYS = ("id", "expr", "equals", "source", "direction")

_FENCE_OPEN = re.compile(r"^\s*```+\s*claim\s*$")
_FENCE_ANY = re.compile(r"^\s*```+\s*$")


def _strip_comment(value: str) -> str:
    """Drop a trailing ``# ...`` comment (space before the hash, not a JSON pointer)."""
    for i, ch in enumerate(value):
        if ch == "#" and (i == 0 or value[i - 1].isspace()):
            return value[:i].rstrip()
    return value


def _split_tolerance(raw: str) -> tuple[str, str]:
    if "+/-" not in raw:
        raise ClaimError(
            "missing mandatory '+/- tolerance' (every float comparison needs one, "
            "e.g. 'equals: 1.59 ms +/- 0.02')"
        )
    rhs, tol = raw.split("+/-", 1)
    rhs, tol = rhs.strip(), tol.strip()
    if not rhs or not tol:
        raise ClaimError("tolerance needs both a value and a width: '<value> +/- <width>'")
    return rhs, tol


_SOURCE_GRAMMAR = "'<path>:<start>-<end>' or '<path>:<line>'"


def _parse_source(raw: str) -> Ref:
    """Parse a ``source:`` ref; a bare path (no line range) is a grammar error.

    A whole-file citation is deliberately *not* accepted: the checker exists to tie a
    number to the lines that support it, and a range-less ref used to reach
    ``Provenance.verify`` with ``start is None`` and raise ``TypeError``.
    """
    m = re.fullmatch(r"(?P<path>.+):(?P<start>\d+)(?:-(?P<end>\d+))?", raw)
    if m:
        path = m.group("path")
        start = int(m.group("start"))
        end = int(m.group("end")) if m.group("end") is not None else start
        if start < 1:
            raise ClaimError(
                f"source line {start} is not 1-based; expected {_SOURCE_GRAMMAR}"
            )
        if end < start:
            raise ClaimError(
                f"source line range {m.group('start')}-{m.group('end')} is inverted "
                f"(end < start); expected {_SOURCE_GRAMMAR}"
            )
        return Ref("source", raw, path, start=start, end=end)

    if not raw:
        raise ClaimError(f"source value is empty; expected {_SOURCE_GRAMMAR}")
    if ":" not in raw:
        raise ClaimError(
            f"a bare path is not accepted (no line range); expected {_SOURCE_GRAMMAR} "
            "-- cite the lines that support the number"
        )
    path, _, rng = raw.rpartition(":")
    if not path:
        raise ClaimError(f"source has no path before the line range; expected {_SOURCE_GRAMMAR}")
    if not rng:
        raise ClaimError(f"source line range is empty; expected {_SOURCE_GRAMMAR}")
    if rng.startswith("-") or rng.endswith("-"):
        raise ClaimError(
            f"source line range {rng!r} is incomplete; expected {_SOURCE_GRAMMAR}"
        )
    raise ClaimError(
        f"source line range {rng!r} is not '<start>' or '<start>-<end>' "
        f"(digits only); expected {_SOURCE_GRAMMAR}"
    )


def _parse_code(raw: str) -> Ref:
    path, sep, sha = raw.rpartition("@")
    if not sep:
        raise ClaimError(
            "code must be '<path>@<sha256-prefix>' (8-64 hex chars); "
            "got no '@<sha256-prefix>' suffix"
        )
    if not path:
        raise ClaimError(
            "code must be '<path>@<sha256-prefix>'; got no path before '@'"
        )
    if not re.fullmatch(r"[0-9a-fA-F]{8,64}", sha):
        raise ClaimError(
            f"code sha256 prefix {sha!r} is not 8-64 hex chars; "
            "expected '<path>@<sha256-prefix>'"
        )
    return Ref("code", raw, path, sha=sha.lower())


def _parse_artifact(raw: str) -> Ref:
    if "#" not in raw:
        raise ClaimError(
            "artifact must be '<json-path>#<json-pointer>' (use '#/' for the whole "
            "document); got a path with no '#' pointer"
        )
    path, _, pointer = raw.partition("#")
    if not path.strip():
        raise ClaimError(
            "artifact must be '<json-path>#<json-pointer>'; got no path before '#'"
        )
    pointer = pointer.strip()
    if pointer.startswith("/"):
        pointer = pointer[1:]
    return Ref("artifact", raw, path.strip(), pointer=pointer)


def _parse_percent_of(raw: str) -> tuple[str, str, str, str]:
    m = re.match(
        r"^\{\s*numerator\s*:\s*(?P<n>.+?)\s*,\s*denominator\s*:\s*(?P<d>.+?)\s*\}"
        r"\s*==\s*(?P<r>.+)$",
        raw,
    )
    if not m:
        raise ClaimError(
            "percent_of must look like "
            "'{numerator: <expr>, denominator: <expr>} == <pct> +/- <tol>'"
        )
    rhs, tol = _split_tolerance(m.group("r"))
    return m.group("n").strip(), m.group("d").strip(), rhs, tol


def parse_claim_block(lines: list[str], path: Path, doc: str, fence_line: int) -> Claim:
    fields: dict[str, Any] = {}
    for raw_line in lines:
        line = raw_line.rstrip()
        if not line.strip():
            continue
        if line.lstrip().startswith("#"):
            continue
        key, sep, value = line.partition(":")
        if not sep:
            raise ClaimError(f"line {line!r} is not 'key: value'")
        key = key.strip().lower()
        if key not in ALLOWED_KEYS:
            raise ClaimError(f"unknown key {key!r} (allowed: {', '.join(sorted(ALLOWED_KEYS))})")
        value = value.strip()
        if key not in ("artifact", "note"):
            value = _strip_comment(value)
        if key in MULTI_KEYS:
            fields.setdefault(key, []).append(value)
        else:
            if key in fields:
                raise ClaimError(f"duplicate key {key!r}")
            fields[key] = value

    missing = [k for k in REQUIRED_KEYS if k not in fields]
    if missing:
        raise ClaimError(f"missing required key(s): {', '.join(missing)}")

    cid = fields["id"]
    if not re.fullmatch(r"[A-Za-z0-9_.\-]+", cid):
        raise ClaimError(f"bad id {cid!r}: use letters, digits, '_', '.', '-'")

    claim = Claim(
        path=path,
        doc=doc,
        line=fence_line,
        id=cid,
        fields=fields,
    )
    # Everything below knows the block id, so every grammar error can name both the
    # block and the offending field: a malformed claim must read as "this claim is
    # malformed", not as a traceback that looks like a broken tree.
    try:
        direction = fields["direction"]
        if direction not in DIRECTIONS:
            raise ClaimError(f"field 'direction': must be one of {DIRECTIONS}, got {direction!r}")
        expect = str(fields.get("expect", "pass")).lower()
        if expect not in VERDICTS:
            raise ClaimError(f"field 'expect': must be 'pass' or 'fail', got {expect!r}")

        # Validate the arithmetic *syntax* here so a malformed block is a grammar error
        # (exit 2) rather than a claim that merely fails to reproduce.
        try:
            evaluate(fields["expr"])
        except ClaimError as exc:
            raise ClaimError(f"field 'expr' value {fields['expr']!r}: {exc}") from None
        try:
            _split_tolerance(fields["equals"])
            if ".." in fields["equals"].split("+/-", 1)[0]:
                lo, hi = fields["equals"].split("+/-", 1)[0].split("..", 1)
                evaluate(lo.strip())
                evaluate(hi.strip())
        except ClaimError as exc:
            raise ClaimError(f"field 'equals' value {fields['equals']!r}: {exc}") from None
        for raw in fields.get("percent_of", []):
            try:
                num_raw, den_raw, pct_raw, pct_tol_raw = _parse_percent_of(raw)
                evaluate(num_raw)
                evaluate(den_raw)
                evaluate(pct_raw)
                evaluate(pct_tol_raw)
            except ClaimError as exc:
                raise ClaimError(f"field 'percent_of' value {raw!r}: {exc}") from None
        reading = fields.get("reading")
        if reading is not None and reading not in READINGS:
            raise ClaimError(f"field 'reading': must be one of {READINGS}, got {reading!r}")
        for key in ("le", "ge"):
            if key in fields:
                try:
                    evaluate(fields[key])
                except ClaimError as exc:
                    raise ClaimError(f"field {key!r} value {fields[key]!r}: {exc}") from None

        for key, parse in (
            ("source", _parse_source),
            ("code", _parse_code),
            ("artifact", _parse_artifact),
        ):
            for raw in fields.get(key, []):
                try:
                    claim.refs.append(parse(raw))
                except ClaimError as exc:
                    raise ClaimError(f"field {key!r} value {raw!r}: {exc}") from None
    except ClaimError as exc:
        raise ClaimError(f"claim {cid!r}: {exc}") from None
    return claim


# ------------------------------------------------------------------- evaluation


def evaluate_claim(claim: Claim) -> None:
    """Fill ``claim.checks``; raise ClaimError on a malformed/incoherent claim."""
    fields = claim.fields
    computed = evaluate(fields["expr"])

    # --- equals
    rhs, tol_raw = _split_tolerance(fields["equals"])
    if ".." in rhs:
        lo_raw, hi_raw = rhs.split("..", 1)
        low = evaluate(lo_raw.strip())
        high = evaluate(hi_raw.strip())
        # "0.62..0.76 x": the bare endpoint inherits the other endpoint's unit
        if low.dim == "scalar" and high.dim != "scalar":
            low = Quantity(low.mag * UNITS[high.unit][1], high.dim, high.unit)
        elif high.dim == "scalar" and low.dim != "scalar":
            high = Quantity(high.mag * UNITS[low.unit][1], low.dim, low.unit)
        stated = high
        comp_mag, stated_mag, unit = _align(computed, high)
        low_mag, _, _ = _align(low, high)
        if low_mag > stated_mag:
            raise ClaimError(f"interval is inverted: {rhs!r}")
    else:
        stated = evaluate(rhs)
        comp_mag, stated_mag, unit = _align(computed, stated)
        low = high = None
    eq_tol = _tolerance(tol_raw, stated)
    check = Expectation("equals", stated_mag, comp_mag, unit, eq_tol)
    if low is not None and high is not None:
        check.low = low.mag
        check.high = high.mag
        check.ok = (low.mag - eq_tol) <= comp_mag <= (high.mag + eq_tol)
        if not check.ok:
            check.error = "value outside the stated interval"
    else:
        check.ok = abs(comp_mag - stated_mag) <= eq_tol
        if not check.ok:
            check.error = "value outside the stated tolerance"
    claim.checks.append(check)

    # --- percent_of (0..n)
    for raw in fields.get("percent_of", []):
        num_raw, den_raw, pct_raw, pct_tol_raw = _parse_percent_of(raw)
        num, den = evaluate(num_raw), evaluate(den_raw)
        if den.mag == 0:
            raise ClaimError("percent_of denominator is zero")
        if num.dim != den.dim and {num.dim, den.dim} != {"ratio", "percent"}:
            raise ClaimError(
                f"percent_of numerator/denominator dimensions differ: "
                f"{DIM_LABEL[num.dim]} / {DIM_LABEL[den.dim]}"
            )
        ratio = Quantity(num.mag / den.mag, "ratio", "x")
        pct = evaluate(pct_raw)
        if pct.dim not in ("percent", "ratio", "scalar"):
            raise ClaimError(f"percent_of result must be a percentage, got {pct.unit!r}")
        comp_pct = ratio.mag * 100.0
        stated_pct = pct.mag * 100.0 if pct.dim == "ratio" else pct.mag
        unit = "%"
        pct_tol = _tolerance(pct_tol_raw, Quantity(stated_pct, "percent", "%"))
        pcheck = Expectation(f"percent_of#{len(claim.checks)}", stated_pct, comp_pct, unit, pct_tol)
        pcheck.ok = abs(comp_pct - stated_pct) <= pct_tol
        if not pcheck.ok:
            pcheck.error = "percentage outside the stated tolerance"
        claim.checks.append(pcheck)

    # --- inequality bounds ('le' = must stay below, 'ge' = must stay above)
    for key in ("le", "ge"):
        if key not in fields:
            continue
        bound = evaluate(fields[key])
        comp_mag, bound_mag, unit = _align(computed, bound)
        if key == "le":
            ok = comp_mag <= bound_mag + eq_tol
        else:
            ok = comp_mag >= bound_mag - eq_tol
        bcheck = Expectation(key, bound_mag, comp_mag, unit, eq_tol)
        bcheck.ok = ok
        if not ok:
            bcheck.error = f"bound {key} violated"
        claim.checks.append(bcheck)


def check_convention(claim: Claim) -> None:
    """Direction guard: the stated direction must not contradict the value/inequality."""
    fields = claim.fields
    direction = fields["direction"]
    # An upper bound is only meaningful for a lower-is-better metric, and vice versa.
    if claim.checks and fields.get("le") is not None and direction == "higher_is_better":
        raise ClaimError(
            "direction contradiction: 'le:' (must stay below) on a higher_is_better claim"
        )
    if claim.checks and fields.get("ge") is not None and direction == "lower_is_better":
        raise ClaimError(
            "direction contradiction: 'ge:' (must stay above) on a lower_is_better claim"
        )

    reading = fields.get("reading")
    if reading is None:
        return
    if reading not in READINGS:
        raise ClaimError(f"reading must be one of {READINGS}, got {reading!r}")
    stated = claim.checks[0]
    unit = stated.unit
    if unit not in ("x", "%"):
        raise ClaimError(
            f"reading is only defined for ratio/percent claims (unit x or %), "
            f"this claim states {unit!r}"
        )
    if stated.low is not None and stated.high is not None:
        value = stated.computed  # interval: judge the measured value, not the bounds
    else:
        value = stated.stated
    scale = UNITS[unit][1]
    tol = stated.tolerance

    if direction == "neutral":
        if reading != "neutral":
            raise ClaimError(
                f"direction contradiction: direction is neutral but reading is {reading!r}"
            )
        return
    if unit == "x":
        delta = (value - 1.0) / scale
    else:
        delta = (value - 0.0) / scale
    if abs(delta) * scale <= tol:
        expected = "same"
    elif direction == "lower_is_better":
        expected = "faster" if delta < 0 else "slower"
    else:
        expected = "faster" if delta > 0 else "slower"
    if reading != expected:
        raise ClaimError(
            f"direction contradiction: value {_fmt(value / scale)} {unit} with "
            f"direction {direction} reads {expected!r}, not {reading!r}"
        )


# ------------------------------------------------------------------- provenance


class Provenance:
    def __init__(self, root: Path):
        self.root = root
        self._text: dict[Path, list[str]] = {}
        self._json_cache: dict[Path, Any] = {}
        self.checked = {"source": 0, "code": 0, "artifact": 0}
        self.drift: list[tuple[str, str]] = []

    def _resolve(self, p: str) -> Path:
        path = Path(p)
        if path.is_absolute():
            return path
        return self.root / path

    def _lines(self, path: Path) -> list[str]:
        if path not in self._text:
            self._text[path] = path.read_text(encoding="utf-8").splitlines()
        return self._text[path]

    def _load_json(self, path: Path) -> Any:
        if path not in self._json_cache:
            self._json_cache[path] = json.loads(path.read_text(encoding="utf-8"))
        return self._json_cache[path]

    def verify(self, claim: Claim) -> None:
        for ref in claim.refs:
            target = self._resolve(ref.path)
            if ref.kind != "artifact" and not target.is_file():
                ref.status = "drift"
                ref.detail = f"{ref.kind} file not found: {ref.path}"
            elif ref.kind == "source":
                # Defensive: the parser rejects range-less sources, but a Ref can be
                # built by another caller.  Never let ``None``/a non-int reach the
                # comparisons below -- report it as drift instead of raising TypeError.
                if not isinstance(ref.start, int) or not isinstance(ref.end, int):
                    ref.status = "drift"
                    ref.detail = (
                        f"source ref {ref.raw!r} has no usable line range "
                        f"(start={ref.start!r}, end={ref.end!r}); expected "
                        f"'{ref.path}:<start>-<end>' or '{ref.path}:<line>'"
                    )
                else:
                    try:
                        n = len(self._lines(target))
                    except OSError as exc:  # pragma: no cover - is_file() already checked
                        ref.status = "drift"
                        ref.detail = f"cannot read {ref.path}: {exc}"
                    else:
                        if ref.start >= 1 and ref.end <= n and ref.start <= ref.end:
                            ref.status = "ok"
                            ref.detail = f"lines {ref.start}-{ref.end} of {n}"
                        else:
                            ref.status = "drift"
                            ref.detail = f"line range {ref.start}-{ref.end} out of bounds (file has {n})"
            elif ref.kind == "code":
                if not target.is_file():
                    ref.status = "drift"
                    ref.detail = f"code file not found: {ref.path}"
                else:
                    digest = hashlib.sha256(target.read_bytes()).hexdigest()
                    if digest.startswith(ref.sha):
                        ref.status = "ok"
                        ref.detail = f"sha256 {digest[:12]}"
                    else:
                        ref.status = "drift"
                        ref.detail = (
                            f"sha256 drift in {ref.path}: cited {ref.sha}, "
                            f"current {digest[:12]} ({digest[:64]})"
                        )
            else:  # artifact
                if not target.is_file():
                    ref.status = "drift"
                    ref.detail = f"artifact not found: {ref.path}"
                else:
                    try:
                        obj = self._load_json(target)
                        value = _resolve_pointer(obj, ref.pointer)
                    except (OSError, json.JSONDecodeError) as exc:
                        ref.status = "drift"
                        ref.detail = f"artifact is not valid JSON: {ref.path}: {exc}"
                    except (KeyError, IndexError, TypeError) as exc:
                        ref.status = "drift"
                        ref.detail = f"JSON pointer {ref.pointer!r} does not resolve: {exc}"
                    else:
                        ref.status = "ok"
                        ref.detail = f"{ref.pointer or '#/':} = {_short(value)}"
            self.checked[ref.kind] += 1
            if ref.status == "drift":
                self.drift.append((claim.id, ref.detail))


def _short(value: Any, limit: int = 60) -> str:
    if isinstance(value, float):
        text = f"{value:.6g}"
    else:
        try:
            text = json.dumps(value, ensure_ascii=False)
        except TypeError:  # pragma: no cover
            text = repr(value)
    return text if len(text) <= limit else text[: limit - 1] + "\u2026"


def _resolve_pointer(obj: Any, pointer: str) -> Any:
    if not pointer:
        return obj
    for part in pointer.split("/"):
        if not part:
            continue
        part = part.replace("~1", "/").replace("~0", "~")
        if isinstance(obj, list):
            if not re.fullmatch(r"-?\d+", part):
                raise KeyError(f"{part!r} is not a list index")
            obj = obj[int(part)]
        elif isinstance(obj, dict):
            if part not in obj:
                raise KeyError(part)
            obj = obj[part]
        else:
            raise KeyError(f"cannot descend into {type(obj).__name__} with {part!r}")
    return obj


# ---------------------------------------------------------------------- scanning


def scan_doc(path: Path, root: Path) -> tuple[list[Claim], list[str]]:
    """Extract claim blocks; returns (claims, errors) where errors are fatal grammar errors."""
    text = path.read_text(encoding="utf-8").splitlines()
    try:
        doc = str(path.resolve().relative_to(root))
    except ValueError:
        doc = str(path)
    claims: list[Claim] = []
    errors: list[str] = []
    i = 0
    while i < len(text):
        if not _FENCE_OPEN.match(text[i]):
            i += 1
            continue
        fence_line = i + 1
        body: list[str] = []
        i += 1
        closed = False
        while i < len(text):
            if _FENCE_ANY.match(text[i]):
                closed = True
                break
            body.append(text[i])
            i += 1
        if not closed:
            errors.append(f"{doc}:{fence_line}: ```claim fence is never closed")
            break
        try:
            claims.append(parse_claim_block(body, path, doc, fence_line))
        except ClaimError as exc:
            errors.append(f"{doc}:{fence_line}: {exc}")
        i += 1
    return claims, errors


def collect_docs(paths: list[str], root: Path) -> tuple[list[Path], list[str]]:
    docs: list[Path] = []
    missing: list[str] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            candidate = Path.cwd() / p
            p = candidate if candidate.exists() else root / raw
        matches = sorted(p.parent.glob(p.name)) if any(ch in raw for ch in "*?[") else [p]
        for match in matches:
            if match.is_file():
                docs.append(match)
            else:
                missing.append(raw)
    # keep order, drop duplicates
    seen: set[Path] = set()
    unique = []
    for doc in docs:
        resolved = doc.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(doc)
    return unique, missing


# --------------------------------------------------------------------- reporting


def run(
    docs: list[Path], root: Path, do_provenance: bool = True
) -> tuple[list[Claim], list[str], Provenance]:
    all_claims: list[Claim] = []
    errors: list[str] = []
    for doc in docs:
        claims, doc_errors = scan_doc(doc, root)
        all_claims.extend(claims)
        errors.extend(doc_errors)

    seen_ids: dict[str, str] = {}
    for claim in all_claims:
        if claim.id in seen_ids:
            errors.append(
                f"duplicate claim id {claim.id!r} "
                f"({seen_ids[claim.id]} and {claim.doc}:{claim.line})"
            )
        else:
            seen_ids[claim.id] = f"{claim.doc}:{claim.line}"

    provenance = Provenance(root)
    for claim in all_claims:
        try:
            evaluate_claim(claim)
            check_convention(claim)
        except ClaimError as exc:
            claim.error = str(exc)
        if do_provenance:
            provenance.verify(claim)

        failed = [c for c in claim.checks if not c.ok]
        if claim.error or failed:
            if claim.expect_fail:
                claim.verdict = "FINDING"
            else:
                claim.verdict = "FAIL"
        elif claim.expect_fail:
            claim.verdict = "STALE"
        else:
            claim.verdict = "PASS"

    return all_claims, errors, provenance


def exit_code(claims: list[Claim], errors: list[str], drift: list[tuple[str, str]]) -> int:
    if errors:
        return 2
    verdicts = [c.verdict for c in claims]
    if "FAIL" in verdicts:
        return 1
    if "STALE" in verdicts:
        return 4
    if drift:
        return 5
    if "FINDING" in verdicts:
        return 3
    return 0


EXIT_MEANING = {
    0: "all claims reproduced, provenance clean",
    2: "grammar/usage error -- a claim block could not be parsed",
    1: "unexpected numeric failure -- at least one claim does not reproduce",
    3: "documented findings only (expect: fail claims fail as expected)",
    4: "stale finding -- a claim marked expect: fail now passes; update the doc",
    5: "provenance drift -- a cited file/line/pointer/sha no longer matches",
}


def _rows(claim: Claim) -> list[tuple[str, str, str, str, str]]:
    rows = []
    if claim.error and not claim.checks:
        rows.append((claim.id, "-", "-", "-", claim.verdict))
        return rows
    for i, check in enumerate(claim.checks):
        stated, computed, delta = check.render()
        label = claim.id if i == 0 else f"{claim.id}.{check.label}"
        if i == 0 and check.label != "equals":
            label = claim.id
        verdict = claim.verdict if i == 0 else ("PASS" if check.ok else "FAIL")
        rows.append((label, stated, computed, delta, verdict))
    return rows


def print_report(claims: list[Claim], errors: list[str], provenance: Provenance, root: Path) -> None:
    rows: list[tuple[str, str, str, str, str]] = []
    for claim in claims:
        rows.extend(_rows(claim))
    header = ("id", "stated", "computed", "delta", "verdict")
    widths = [len(h) for h in header]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(header))
    print(line)
    print("  ".join("-" * widths[i] for i in range(len(header))))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))

    notes = [c for c in claims if c.verdict in ("FAIL", "FINDING", "STALE")]
    if notes:
        print("\nnotes")
        for claim in notes:
            why = claim.error or "; ".join(
                c.error for c in claim.checks if not c.ok and c.error
            )
            print(f"  {claim.verdict:<7} {claim.id}  ({claim.doc}:{claim.line})  {why}")
            note = claim.fields.get("note")
            if note:
                print(f"          {note}")

    print("\nprovenance")
    for claim in claims:
        if not claim.refs:
            continue
        parts = []
        for kind in ("source", "code", "artifact"):
            refs = [r for r in claim.refs if r.kind == kind]
            if not refs:
                continue
            bad = [r for r in refs if r.status != "ok"]
            if bad:
                parts.append(f"{kind}:DRIFT")
            else:
                parts.append(f"{kind}:ok({len(refs)})")
        status = " ".join(parts)
        print(f"  {'DRIFT' if 'DRIFT' in status else 'ok   '}  {claim.id:<32} {status}")
        for ref in claim.refs:
            if ref.status != "ok":
                print(f"         {ref.kind}: {ref.detail}")

    counts = {v: sum(1 for c in claims if c.verdict == v) for v in ("PASS", "FAIL", "FINDING", "STALE")}
    print(
        f"\nclaims: {len(claims)} "
        f"(pass {counts['PASS']}, fail {counts['FAIL']}, finding {counts['FINDING']}, stale {counts['STALE']})"
        f"   docs: {len({c.doc for c in claims})}"
    )
    print(
        f"provenance: source {provenance.checked['source']}, code {provenance.checked['code']}, "
        f"artifact {provenance.checked['artifact']}, drift {len(provenance.drift)}"
    )
    if errors:
        for err in errors:
            print(f"parse error: {err}")
    if counts["FINDING"]:
        ids = ", ".join(c.id for c in claims if c.verdict == "FINDING")
        print(f"findings: {ids}")
    if provenance.drift:
        for cid, detail in provenance.drift:
            print(f"drift: {cid}: {detail}")


def to_json(claims: list[Claim], errors: list[str], provenance: Provenance) -> dict[str, Any]:
    def quant(check: Expectation) -> dict[str, Any]:
        scale = UNITS[check.unit][1]
        out = {
            "label": check.label,
            "statement": f"{_fmt(check.stated / scale)} {check.unit} +/- {_fmt(check.tolerance / scale)}",
            "stated": check.stated / scale,
            "computed": check.computed / scale,
            "delta": (check.computed - check.stated) / scale,
            "tolerance": check.tolerance / scale,
            "unit": check.unit,
            "ok": check.ok,
            "error": check.error,
        }
        if check.low is not None:
            out["low"] = check.low / scale
            out["high"] = check.high / scale
        return out

    return {
        "claims": [
            {
                "id": c.id,
                "doc": c.doc,
                "line": c.line,
                "verdict": c.verdict,
                "expect": "fail" if c.expect_fail else "pass",
                "error": c.error,
                "direction": c.fields.get("direction"),
                "checks": [quant(ch) for ch in c.checks],
                "source": [{"raw": r.raw, "status": r.status, "detail": r.detail} for r in c.refs if r.kind == "source"],
                "code": [{"raw": r.raw, "status": r.status, "detail": r.detail} for r in c.refs if r.kind == "code"],
                "artifact": [{"raw": r.raw, "status": r.status, "detail": r.detail} for r in c.refs if r.kind == "artifact"],
            }
            for c in claims
        ],
        "errors": errors,
        "summary": {
            "claims": len(claims),
            "pass": sum(1 for c in claims if c.verdict == "PASS"),
            "fail": sum(1 for c in claims if c.verdict == "FAIL"),
            "finding": sum(1 for c in claims if c.verdict == "FINDING"),
            "stale": sum(1 for c in claims if c.verdict == "STALE"),
            "docs": len({c.doc for c in claims}),
            "drift": len(provenance.drift),
            "provenance": dict(provenance.checked),
        },
        "drift": [{"id": cid, "detail": detail} for cid, detail in provenance.drift],
        "exit": exit_code(claims, errors, provenance.drift),
    }


# --------------------------------------------------------------------------- CLI


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="claim_check.py",
        description="Check ```claim blocks in markdown: arithmetic, units, direction, provenance.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit codes: 0 ok, 1 numeric failure, 2 grammar error, "
            "3 documented findings, 4 stale finding, 5 provenance drift"
        ),
    )
    parser.add_argument("docs", nargs="*", help="markdown files or globs (default: the retrofit set)")
    parser.add_argument("--root", default=str(REPO_ROOT), help="repo root for relative paths")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument("--no-provenance", action="store_true", help="skip file/line/pointer/sha checks")
    parser.add_argument("--allow-empty", action="store_true", help="do not fail when no claim blocks are found")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    root = Path(args.root).resolve()
    requested = args.docs or [str(root / p) for p in DEFAULT_DOCS]
    docs, missing = collect_docs(list(requested), root)

    problems = [f"no such document: {m}" for m in missing]
    if not docs and not args.allow_empty:
        problems.append("no documents to scan")
    if problems:
        for p in problems:
            print(f"claim_check: {p}", file=sys.stderr)
        return 2

    claims, errors, provenance = run(docs, root, do_provenance=not args.no_provenance)
    if not claims and not args.allow_empty:
        errors.append("no ```claim blocks found in " + ", ".join(str(d) for d in docs))

    if args.json:
        payload = to_json(claims, errors, provenance)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return payload["exit"]

    print_report(claims, errors, provenance, root)
    code = exit_code(claims, errors, provenance.drift)
    print(f"exit: {code} ({EXIT_MEANING.get(code, 'unknown')})")
    return code


if __name__ == "__main__":
    sys.exit(main())
