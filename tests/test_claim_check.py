"""Tests for the numeric-claim checker (``tools/claim_check.py`` + ``tools/claim_check.sh``).

These are the meta-tests: they prove that the checker actually catches the error classes
the repo has shipped before (wrong invocation count, double count, wrong denominator,
stale plan id / stale sha, unit slip, and the ratio direction convention), and that the
retrofit blocks embedded in the docs still reproduce.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / "tools" / "claim_check.py"
WRAPPER = ROOT / "tools" / "claim_check.sh"
CONTROLS = ROOT / "docs" / "notes" / "claim_check_controls.md"

sys.path.insert(0, str(ROOT / "tools"))
import claim_check  # the module-level guard test below needs it

RETROFIT_DOCS = [
    ROOT / "docs" / "topics" / "hc_chain.md",
    ROOT / "docs" / "topics" / "moe.md",
    ROOT / "docs" / "topics" / "decisions.md",
    ROOT / "docs" / "optimization-registry.md",
]


def run_check(*docs: Path | str, json_out: bool = True) -> tuple[int, str, str]:
    cmd = [sys.executable, str(TOOL), *map(str, docs)]
    if json_out:
        cmd.append("--json")
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    return proc.returncode, proc.stdout, proc.stderr


def payload(*docs: Path | str) -> dict:
    code, out, err = run_check(*docs)
    assert out, f"no stdout (stderr={err!r})"
    data = json.loads(out)
    assert data["exit"] == code
    return data


def claim_text(body: str) -> str:
    return "```claim\n" + body.strip() + "\n```\n"


def assert_grammar_error(path: Path, *needles: str, cid: str, field_name: str) -> str:
    """A malformed block must exit 2 with a message naming block + field, never crash."""
    code, out, err = run_check(path, json_out=False)
    text = out + err
    assert code == 2, f"expected exit 2, got {code}\n{text}"
    assert "Traceback" not in text, f"checker crashed instead of rejecting:\n{text}"
    assert cid in text, f"message does not name block id {cid!r}:\n{text}"
    assert field_name in text, f"message does not name field {field_name!r}:\n{text}"
    for needle in needles:
        assert needle in text, f"message lacks {needle!r}:\n{text}"
    return text


@pytest.fixture
def doc(tmp_path: Path):
    def make(body: str, name: str = "claim.md") -> Path:
        path = tmp_path / name
        path.write_text("# fixture\n\n" + claim_text(body) + "\n", encoding="utf-8")
        return path

    return make


# --------------------------------------------------------------------- retrofit set


def test_retrofit_set_reproduces_without_findings():
    data = payload()
    summary = data["summary"]
    assert summary["claims"] >= 12, data
    assert summary["docs"] >= 5, data
    # every claim must reproduce; the three F-1/F-2/F-3 findings have been fixed
    assert summary["fail"] == 0, [c for c in data["claims"] if c["verdict"] == "FAIL"]
    assert summary["stale"] == 0
    assert summary["drift"] == 0, data["drift"]
    findings = {c["id"] for c in data["claims"] if c["verdict"] == "FINDING"}
    assert findings == set(), findings
    by_id = {c["id"]: c for c in data["claims"]}
    for cid in ("g2.ratio_forecast", "g2.prefix_net_lower_bound", "hc_mix.t1_estimate_ratio"):
        assert by_id[cid]["verdict"] == "PASS", by_id[cid]
    assert data["exit"] == 0


def test_retrofit_blocks_live_in_the_docs_not_only_in_fixtures():
    for path in RETROFIT_DOCS:
        assert path.is_file(), path
        assert "```claim" in path.read_text(encoding="utf-8"), f"{path} lost its claim block"


def test_retrofit_ids_are_unique_and_cover_the_required_numbers():
    data = payload(*RETROFIT_DOCS)
    ids = [c["id"] for c in data["claims"]]
    assert len(ids) == len(set(ids))
    for required in (
        "hc_mix.calls_per_step",  # 81 vs 83 base
        "hc_mix.t1_cost",  # 1.59 ms = 16.9 %
        "ledger15.c1_delta",  # -1.62 ms/headline
        "comm.collective_budget",  # 1.0475 ms = 11.1 % of 9.42 ms
        "g2.prefix_share_per_step",  # +0.014 ms
        "g2.prefix_net_per_step",  # -0.019..-0.021 ms
        "g2.ratio_forecast",  # 1.433 -> 1.18..1.20
        "hc_combine.decode_range",  # 0.62-0.76x with direction
    ):
        assert required in ids, f"missing retrofit claim {required}"


def test_control_claim_fails_so_the_failure_path_is_demonstrated():
    data = payload(CONTROLS)
    assert data["exit"] == 1, data
    assert data["summary"]["fail"] == 1
    assert data["claims"][0]["id"] == "control.double_count_prefix"
    # the double count is 0.0492 ms, the row total is 0.036 ms
    check = data["claims"][0]["checks"][0]
    assert check["computed"] == pytest.approx(0.0492, abs=1e-9)
    assert check["stated"] == pytest.approx(0.036, abs=1e-9)


def test_wrapper_treats_documented_findings_as_non_blocking_and_controls_as_selftest(doc):
    # The live retrofit set is now clean: no documented findings on the default scan.
    proc = subprocess.run([str(WRAPPER)], capture_output=True, text=True, cwd=str(ROOT), timeout=120)
    assert proc.returncode == 0, proc.stderr
    assert "documented findings" not in proc.stderr

    # The non-blocking path is exercised with a fixture that really carries a finding.
    finding = doc(
        """
id: t.documented_finding
expr: 1 + 1
equals: 3 +/- 0.1
direction: neutral
source: docs/notes/claim_check_controls.md:1
expect: fail
note: deliberate fixture: 2 != 3
""",
        name="finding.md",
    )
    proc = subprocess.run(
        [str(WRAPPER), str(finding)], capture_output=True, text=True, cwd=str(ROOT), timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "documented findings" in proc.stderr

    proc = subprocess.run(
        [str(WRAPPER), "--strict", str(finding)], capture_output=True, text=True, cwd=str(ROOT), timeout=120
    )
    assert proc.returncode == 3, proc.stderr

    proc = subprocess.run(
        [str(WRAPPER), "--controls"], capture_output=True, text=True, cwd=str(ROOT), timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert "failed as expected" in proc.stderr


# ------------------------------------------------------------------ arithmetic / units


def test_us_vs_ms_slip_fails(doc):
    path = doc(
        """
id: t.ms_slip
expr: 81 * 19.65 ms
equals: 1.59 ms +/- 0.02
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 1
    assert data["claims"][0]["verdict"] == "FAIL"
    assert data["claims"][0]["checks"][0]["computed"] == pytest.approx(1591.65, rel=1e-6)


def test_dimension_mismatch_time_vs_count_fails(doc):
    path = doc(
        """
id: t.dim
expr: 81 * 19.65 us
equals: 1.59 count +/- 0.1
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 1
    assert "unit mismatch" in data["claims"][0]["error"]


def test_us_and_ms_are_converted_before_comparison(doc):
    path = doc(
        """
id: t.convert
expr: 1591.65 us
equals: 1.59165 ms +/- 0.00001
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    assert data["claims"][0]["verdict"] == "PASS"


def test_wrong_percent_denominator_fails(doc):
    path = doc(
        """
id: t.denominator
expr: 81 * 19.65 us
equals: 1.59 ms +/- 0.02
percent_of: {numerator: 81 * 19.65 us, denominator: 11.08 ms} == 16.9% +/- 0.2
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 1
    assert data["claims"][0]["verdict"] == "FAIL"
    pct = [c for c in data["claims"][0]["checks"] if c["label"].startswith("percent_of")]
    assert pct and pct[0]["ok"] is False


def test_missing_tolerance_is_a_grammar_error(doc):
    path = doc(
        """
id: t.notol
expr: 81 * 19.65 us
equals: 1.59 ms
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    code, out, _ = run_check(path, json_out=False)
    assert code == 2
    assert "tolerance" in out


def test_arbitrary_python_is_not_evaluated(doc):
    path = doc(
        """
id: t.eval
expr: __import__("os").system("true")
equals: 0 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    code, out, _ = run_check(path, json_out=False)
    assert code == 2
    assert "unsupported token" in out


def test_missing_direction_is_a_grammar_error(doc):
    path = doc(
        """
id: t.nodir
expr: 1 + 1
equals: 2 count +/- 0
source: docs/topics/decisions.md:38
"""
    )
    code, _, _ = run_check(path, json_out=False)
    assert code == 2


# ---------------------------------------------------------------- direction convention


def test_ratio_above_one_with_lower_is_better_must_read_slower(doc):
    path = doc(
        """
id: t.misread
expr: 1.0879 x
equals: 1.0879 x +/- 0.0001
direction: lower_is_better
reading: faster
source: docs/optimization-registry.md:1177
"""
    )
    data = payload(path)
    assert data["exit"] == 1
    assert "direction contradiction" in data["claims"][0]["error"]


def test_ratio_below_one_with_lower_is_better_reads_faster(doc):
    path = doc(
        """
id: t.read_ok
expr: 0.7526 x
equals: 0.7526 x +/- 0.0001
direction: lower_is_better
reading: faster
source: docs/topics/hc_chain.md:214
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data


def test_upper_bound_on_a_higher_is_better_claim_is_rejected(doc):
    path = doc(
        """
id: t.ineq
expr: 0.9 x
equals: 0.9 x +/- 0.01
direction: higher_is_better
le: 1.00 x
source: docs/topics/hc_chain.md:214
"""
    )
    data = payload(path)
    assert data["exit"] == 1
    assert "direction contradiction" in data["claims"][0]["error"]


# ------------------------------------------------------------------------ provenance


def test_missing_source_file_is_drift(doc):
    path = doc(
        """
id: t.nosource
expr: 1 count
equals: 1 count +/- 0
direction: neutral
# doc-ref: ignore-next
source: docs/notes/does-not-exist-20261211.md:3
"""
    )
    data = payload(path)
    assert data["exit"] == 5
    assert data["drift"] and "not found" in data["drift"][0]["detail"]


def test_source_line_range_out_of_bounds_is_drift(doc):
    path = doc(
        """
id: t.oob
expr: 1 count
equals: 1 count +/- 0
direction: neutral
# doc-ref: ignore-next
source: docs/topics/decisions.md:99999
"""
    )
    data = payload(path)
    assert data["exit"] == 5
    assert "out of bounds" in data["drift"][0]["detail"]


def test_unresolvable_artifact_pointer_is_drift(doc):
    path = doc(
        """
id: t.pointer
expr: 1 count
equals: 1 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
artifact: .work/qwen4/tl_port/bench_stage_kernels.json#rows/999
"""
    )
    data = payload(path)
    assert data["exit"] == 5
    assert "does not resolve" in data["drift"][0]["detail"]


def test_stale_code_sha_is_drift_not_a_silent_pass(doc):
    path = doc(
        """
id: t.sha
expr: 1 count
equals: 1 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
code: tools/claim_check.py@deadbeef
"""
    )
    data = payload(path)
    assert data["exit"] == 5
    assert "sha256 drift" in data["drift"][0]["detail"]


def test_cited_sha_matches_and_pointer_resolves():
    """The real retrofit refs are verified, not just syntactically accepted."""
    data = payload(*RETROFIT_DOCS)
    for claim in data["claims"]:
        for ref in claim["source"] + claim["code"] + claim["artifact"]:
            assert ref["status"] == "ok", (claim["id"], ref)


# ------------------------------------------------------------------------ expectations


def test_expect_fail_that_passes_is_reported_stale(doc):
    path = doc(
        """
id: t.stale
expr: 1 + 1
equals: 2 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
expect: fail
"""
    )
    data = payload(path)
    assert data["exit"] == 4
    assert data["claims"][0]["verdict"] == "STALE"


def test_malformed_percent_of_is_a_grammar_error(doc):
    path = doc(
        """
id: t.pct_grammar
expr: 1 count
equals: 1 count +/- 0
percent_of: {numerator: 1 count} == 100% +/- 0.1
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    code, out, _ = run_check(path, json_out=False)
    assert code == 2
    assert "percent_of" in out


def test_duplicate_claim_ids_are_a_grammar_error(tmp_path: Path):
    body = """
id: t.dup
expr: 1 + 1
equals: 2 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
"""
    path = tmp_path / "dup.md"
    path.write_text(claim_text(body) + "\n" + claim_text(body), encoding="utf-8")
    code, out, _ = run_check(path, json_out=False)
    assert code == 2
    assert "duplicate claim id" in out


# ------------------------------------------------------- malformed input: grammar
#
# Contract: a malformed field is a *grammar* error (exit 2) that names the block id
# and the field.  It must never be a traceback -- a checker that dies on bad input
# makes "this claim is malformed" look like "the tree is broken".
#
# `source:` grammar decision (2026-12-11): a bare path with no line range is
# deliberately NOT legal, not even as "whole file".  The checker's job is to tie a
# number to the lines that support it; a range-less ref is unverifiable (and used to
# reach Provenance.verify with start=None and raise TypeError).  Use `path:12` or
# `path:12-34`.


def _bad_field(doc, cid: str, field_line: str, *, keep_source: bool = True):
    source = "source: docs/topics/decisions.md:38" if keep_source else ""
    body = f"""
id: {cid}
expr: 1 count
equals: 1 count +/- 0
direction: neutral
{source}
{field_line}
"""
    return doc(body, name=f"{cid}.md")


def test_bare_source_path_is_a_grammar_error(doc):
    # The chosen bare-path behaviour: rejected, not treated as "whole file".
    path = _bad_field(
        doc, "t.bare_source", "source: docs/topics/decisions.md",
        keep_source=False,
    )
    assert_grammar_error(
        path,
        "bare path",
        "<path>:<start>-<end>",
        "docs/topics/decisions.md",
        cid="t.bare_source",
        field_name="source",
    )


def test_bare_source_path_to_a_missing_file_is_still_a_grammar_error(doc):
    # Must be exit 2, not exit 5: parse first, provenance later.
    path = _bad_field(
        doc, "t.bare_missing", "source: .work/qwen4/hc_round2/t1_ledger.py",
        keep_source=False,
    )
    text = assert_grammar_error(path, "bare path", cid="t.bare_missing", field_name="source")
    assert "not found" not in text


def test_source_with_empty_end_line_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.source_empty_end", "source: docs/topics/decisions.md:12-",
        keep_source=False,
    )
    assert_grammar_error(path, "incomplete", "12-", cid="t.source_empty_end", field_name="source")


def test_source_with_empty_start_line_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.source_empty_start", "source: docs/topics/decisions.md:-12",
        keep_source=False,
    )
    assert_grammar_error(path, "incomplete", "-12", cid="t.source_empty_start", field_name="source")


def test_source_range_end_before_start_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.source_inverted", "source: docs/topics/decisions.md:12-5",  # doc-ref: ignore
        keep_source=False,
    )
    assert_grammar_error(path, "inverted", "12-5", cid="t.source_inverted", field_name="source")


def test_source_non_numeric_line_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.source_alpha", "source: docs/topics/decisions.md:abc",
        keep_source=False,
    )
    assert_grammar_error(path, "'abc'", "digits", cid="t.source_alpha", field_name="source")


def test_source_line_zero_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.source_zero", "source: docs/topics/decisions.md:0",  # doc-ref: ignore
        keep_source=False,
    )
    assert_grammar_error(path, "1-based", cid="t.source_zero", field_name="source")


def test_empty_source_value_is_a_grammar_error(doc):
    path = _bad_field(doc, "t.source_empty", "source:", keep_source=False)
    assert_grammar_error(path, "empty", cid="t.source_empty", field_name="source")


def test_code_without_sha_is_a_grammar_error(doc):
    path = _bad_field(doc, "t.code_no_at", "code: tools/claim_check.py")
    assert_grammar_error(path, "@", "sha256", cid="t.code_no_at", field_name="code")


def test_code_sha_that_is_not_hex_is_a_grammar_error(doc):
    path = _bad_field(doc, "t.code_bad_sha", "code: tools/claim_check.py@deadbeefx")
    assert_grammar_error(path, "deadbeefx", "hex", cid="t.code_bad_sha", field_name="code")


def test_artifact_without_pointer_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.artifact_no_hash",
        "artifact: .work/qwen4/exec_decomp/1211_134655/summary.json",
    )
    assert_grammar_error(
        path, "'#'", "json-pointer", cid="t.artifact_no_hash", field_name="artifact"
    )


def test_artifact_without_path_is_a_grammar_error(doc):
    path = _bad_field(doc, "t.artifact_no_path", "artifact: #/a")
    assert_grammar_error(path, "no path", cid="t.artifact_no_path", field_name="artifact")


def test_percent_of_missing_denominator_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.pct_no_den", "percent_of: {numerator: 1 count} == 100% +/- 0.1"
    )
    assert_grammar_error(path, "denominator", cid="t.pct_no_den", field_name="percent_of")


def test_percent_of_missing_tolerance_is_a_grammar_error(doc):
    path = _bad_field(
        doc, "t.pct_no_tol",
        "percent_of: {numerator: 1 count, denominator: 1 count} == 100%",
    )
    assert_grammar_error(path, "tolerance", cid="t.pct_no_tol", field_name="percent_of")


def test_valid_single_line_source_form_is_accepted(doc):
    # The other half of the grammar decision: `path:line` is the accepted short form.
    path = doc(
        """
id: t.source_single_line
expr: 1 count
equals: 1 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    assert data["claims"][0]["verdict"] == "PASS"


def test_verify_ref_without_line_range_is_drift_not_typeerror():
    """Defence in depth: a Ref built outside the parser must not crash verify()."""
    provenance = claim_check.Provenance(ROOT)
    claim = claim_check.Claim(
        path=ROOT / "docs" / "topics" / "decisions.md",
        doc="fixture",
        line=1,
        id="t.guard_no_range",
        fields={},
    )
    for start, end in ((None, None), (3, None), (None, 5)):
        claim.refs.append(
            claim_check.Ref(
                "source",
                "docs/topics/decisions.md",
                "docs/topics/decisions.md",
                start=start,
                end=end,
            )
        )
    provenance.verify(claim)  # raises TypeError before the guard
    assert [r.status for r in claim.refs] == ["drift", "drift", "drift"]
    assert all("no usable line range" in r.detail for r in claim.refs)
    assert [cid for cid, _ in provenance.drift] == ["t.guard_no_range"] * 3


# ------------------------------------------------------- bytes / byte-rate units
#
# Byte units are deliberately two families: decimal KB/MB/GB/TB (powers of 1000)
# and binary KiB/MiB/GiB (powers of 1024).  ``B`` is a byte count, never a call
# count; ``B/s`` etc. are rates (bytes per second).  ``bytes / time`` -> rate,
# ``bytes / rate`` -> time, ``rate * time`` -> bytes.

BYTE_CASES = [
    ("B", 1),
    ("KB", 1000),
    ("MB", 1000**2),
    ("GB", 1000**3),
    ("TB", 1000**4),
    ("KiB", 1024),
    ("MiB", 1024**2),
    ("GiB", 1024**3),
]

RATE_CASES = [(f"{unit}/s", scale) for unit, scale in BYTE_CASES]


@pytest.mark.parametrize(("unit", "scale"), BYTE_CASES)
def test_byte_unit_multipliers(unit, scale):
    q = claim_check.evaluate(f"1 {unit}")
    assert q.dim == "bytes"
    assert q.mag == scale


@pytest.mark.parametrize(("unit", "scale"), RATE_CASES)
def test_rate_unit_multipliers(unit, scale):
    q = claim_check.evaluate(f"1 {unit}")
    assert q.dim == "rate"
    assert q.mag == scale


def test_kib_is_2_4_percent_larger_than_kb():
    kib = claim_check.evaluate("1 KiB")
    kb = claim_check.evaluate("1 KB")
    assert kib.mag / kb.mag == pytest.approx(1.024)
    assert kib.mag != kb.mag


def test_count_and_bytes_are_distinct_dimensions():
    assert claim_check.evaluate("1 count").dim != claim_check.evaluate("1 B").dim


def test_kib_vs_kb_mismatch_is_a_numeric_failure_not_a_grammar_error(doc):
    path = doc(
        """
id: t.kib_vs_kb
expr: 1 KiB
equals: 1 KB +/- 1 B
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 1, data
    check = data["claims"][0]["checks"][0]
    assert check["unit"] == "KB"
    # 1024 B computed, 1000 B stated: a 2.4 % miss that must stay a FAIL, not a slip
    assert check["computed"] == pytest.approx(1.024)
    assert check["stated"] == pytest.approx(1.0)


def test_bytes_per_time_yields_a_rate():
    q = claim_check.evaluate("1048576 B / 0.8546 us")
    assert q.dim == "rate"
    assert q.mag == pytest.approx(1.227e12, rel=1e-4)


def test_rate_times_time_yields_bytes():
    q = claim_check.evaluate("1.227 TB/s * 0.8546 us")
    assert q.dim == "bytes"
    assert q.mag == pytest.approx(1048576, rel=1e-4)
    # commutative
    q2 = claim_check.evaluate("0.8546 us * 1.227 TB/s")
    assert q2.dim == "bytes"
    assert q2.mag == pytest.approx(q.mag)


def test_bytes_over_rate_yields_a_time():
    q = claim_check.evaluate("1048576 B / (1.227 TB/s)")
    assert q.dim == "time"
    assert q.mag == pytest.approx(0.8546e-6, rel=1e-4)


def test_real_moe_g2_bound_expression_parses_and_reproduces(doc):
    """The real `moe_round2` form: bytes / rate -> time, in microseconds."""
    path = doc(
        """
id: t.moe2_b_residency
expr: 1048576 B / (1.227 TB/s)
equals: 0.8546 us +/- 0.01
direction: lower_is_better
source: docs/topics/moe.md:1
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    check = data["claims"][0]["checks"][0]
    assert check["computed"] == pytest.approx(0.8546, abs=0.001)
    assert check["unit"] == "us"


@pytest.mark.parametrize("expr", ["1 B + 1 count", "1 B + 1 us", "1 B + 1 TB/s"])
def test_mixing_bytes_with_other_dimensions_is_a_grammar_error(doc, expr):
    path = doc(
        f"""
id: t.byte_mix
expr: {expr}
equals: 1 B +/- 0
direction: neutral
source: docs/topics/decisions.md:38
""",
        name="byte_mix.md",
    )
    assert_grammar_error(path, "cannot +", cid="t.byte_mix", field_name="expr")


def test_bytes_percent_of_is_supported(doc):
    path = doc(
        """
id: t.bytes_pct
expr: 4194304 B
equals: 4194304 B +/- 0
percent_of: {numerator: 4194304 B, denominator: 12673572 B} == 33.1% +/- 0.1
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    pct = [c for c in data["claims"][0]["checks"] if c["label"].startswith("percent_of")]
    assert pct and pct[0]["ok"] is True
    assert pct[0]["computed"] == pytest.approx(33.0949, abs=0.01)


def test_rate_percent_of_is_supported(doc):
    path = doc(
        """
id: t.rate_pct
expr: 1.227 TB/s
equals: 1.227 TB/s +/- 0.001
percent_of: {numerator: 1.227 TB/s, denominator: 2.454 TB/s} == 50% +/- 0.1
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    pct = [c for c in data["claims"][0]["checks"] if c["label"].startswith("percent_of")]
    assert pct and pct[0]["ok"] is True
    assert pct[0]["computed"] == pytest.approx(50.0)


def test_rate_tolerance_inherits_the_display_unit(doc):
    """`+/- 0.01` after `TB/s` means 0.01 TB/s (1e10 B/s), not 0.01 B/s."""
    path = doc(
        """
id: t.rate_tol
expr: 1.232 TB/s
equals: 1.227 TB/s +/- 0.01
direction: lower_is_better
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    check = data["claims"][0]["checks"][0]
    assert check["unit"] == "TB/s"
    assert check["tolerance"] == pytest.approx(0.01)  # rendered in TB/s
    assert check["delta"] == pytest.approx(0.005)


def test_byte_tolerance_inherits_the_display_unit(doc):
    path = doc(
        """
id: t.byte_tol
expr: 1048576 B
equals: 1 MiB +/- 0.01
direction: neutral
source: docs/topics/decisions.md:38
"""
    )
    data = payload(path)
    assert data["exit"] == 0, data
    check = data["claims"][0]["checks"][0]
    assert check["unit"] == "MiB"
    assert check["tolerance"] == pytest.approx(0.01)  # rendered in MiB


@pytest.mark.parametrize("expr", ["1 TB/s * 1 TB/s", "1 TB/s / 1 us", "1 B * 1 B"])
def test_invalid_byte_rate_products_are_grammar_errors(doc, expr):
    path = doc(
        f"""
id: t.bad_rate_product
expr: {expr}
equals: 1 count +/- 0
direction: neutral
source: docs/topics/decisions.md:38
""",
        name="bad_rate_product.md",
    )
    assert_grammar_error(path, "cannot", cid="t.bad_rate_product", field_name="expr")
