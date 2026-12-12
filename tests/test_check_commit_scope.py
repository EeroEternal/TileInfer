"""Gate tests for ``tools/check_commit_scope.py``.

Every case is plain data: no repository, no subprocess, no device.  The point of these tests
is the same as ``tools/verify_run.py --selftest`` -- a gate that cannot be shown to reject
anything is not a gate.  Each test therefore names the failure it proves, and the positive
cases pin the *escape* that keeps the gate usable (coupled docs, glob declarations, pure
deletions).
"""

from __future__ import annotations

import json

import pytest

from tools.check_commit_scope import (
    ARTEFACTS,
    CONFIG,
    DOCS,
    PRODUCTION,
    REFERENCE,
    TOOLING,
    Change,
    classify,
    evaluate,
    main,
    matches_declaration,
    parse_declared,
    parse_name_status,
    parse_numstat,
    render,
    Report,
)


def msg(*paths: str, extra: str = "") -> str:
    body = "\n".join(f"  {p}" for p in paths)
    return f"fix(bridge): 一件可评审的事\n\n{extra}\n\nFiles:\n{body}\n\nTest: pytest -q\n"


# --------------------------------------------------------------------------- classify


@pytest.mark.parametrize(
    "path,expect",
    [
        ("tileinfer/bridge/qwen4_hc.py", PRODUCTION),
        ("tests/test_qwen4_hc_mix.py", PRODUCTION),
        ("data/prompts/p7_natural_20261211.jsonl", PRODUCTION),
        ("pyproject.toml", PRODUCTION),
        ("conftest.py", PRODUCTION),
        ("docs/notes/kernel-table-20261211.md", DOCS),
        ("docs/assets/arch-layers.png", DOCS),
        ("README.md", DOCS),
        ("artifacts/nemotron/mtp/m5-4way-mtp.json", ARTEFACTS),
        ("docs/../bench_out/tpot.json", ARTEFACTS),
        ("tools/check_commit_scope.py", TOOLING),
        ("benchmarks/probes/h26_gm_addr_probe.py", TOOLING),
        ("Makefile", TOOLING),
        ("reference/vllm-0.23/vllm__config__vllm.py", REFERENCE),
        (".gitignore", CONFIG),
        (".github/workflows/ci.yml", CONFIG),
    ],
)
def test_classify_every_review_unit(path, expect):
    assert classify(path) == expect


def test_classify_measurement_dump_is_an_artefact_not_production():
    # A stray JSON at the repository root is a dump; a JSON under data/ is an input.
    assert classify("stub_reg.log") == ARTEFACTS
    assert classify("bench_out/tpot.json") == ARTEFACTS
    assert classify("data/prompts/fixed.json") == PRODUCTION
    assert classify("docs/notes/m5-nemotron-config.json") == DOCS


# --------------------------------------------------------------------- declaration parse


def test_parse_declared_block_stops_at_next_directive():
    message = (
        "perf(hc): combine 默认翻 on\n\n"
        "案据见 docs/topics/moe.md。\n\n"
        "Files:\n"
        "  tileinfer/bridge/qwen4_hc_combine.py\n"
        "  - tests/test_qwen4_hc_combine_fuse.py\n\n"
        "Test: python -m pytest tests/test_qwen4_hc_combine_fuse.py -q\n"
        "Plan: 1fa2827ab06e73fb\n"
    )
    assert parse_declared(message) == [
        "tileinfer/bridge/qwen4_hc_combine.py",
        "tests/test_qwen4_hc_combine_fuse.py",
    ]


def test_parse_declared_inline_list_and_globs():
    message = "wip\n\nFiles: tools/*.py, docs/development-rules.md .gitignore\n"
    assert parse_declared(message) == [
        "tools/*.py",
        "docs/development-rules.md",
        ".gitignore",
    ]


def test_parse_declared_absent():
    assert parse_declared("fix: no declaration here\n") == []


def test_matches_declaration_glob_and_basename():
    declared = ["tools/*.py", "docs/development-rules.md", "conftest.py"]
    assert matches_declaration("tools/check_commit_scope.py", declared)
    assert matches_declaration("docs/development-rules.md", declared)
    assert matches_declaration("./conftest.py", declared)
    assert not matches_declaration("tileinfer/bridge/install.py", declared)


# ------------------------------------------------------------------------------ the gates


def test_g1_small_production_commit_passes():
    changes = [
        Change("tileinfer/bridge/qwen4_hc.py", "M", added=12, deleted=3),
        Change("tests/test_qwen4_hc_combine_fuse.py", "M", added=30, deleted=0),
    ]
    report = evaluate(changes, msg(changes[0].path, changes[1].path))
    assert report.ok, [str(f) for f in report.findings]
    assert report.by_class() == {PRODUCTION: sorted(c.path for c in changes)}


def test_g1_twenty_one_files_is_rejected():
    changes = [Change(f"tileinfer/bridge/mod_{i}.py", "M", added=1) for i in range(21)]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert not report.ok
    assert any(f.gate == "G1-size" for f in report.findings)
    assert "exceeds --max-files 20" in str(report.findings[0])


def test_g1_exactly_twenty_files_passes():
    changes = [Change(f"tileinfer/bridge/mod_{i}.py", "M", added=1) for i in range(20)]
    assert evaluate(changes, msg(*[c.path for c in changes])).ok


def test_g2_production_plus_artefacts_is_rejected():
    changes = [
        Change("tileinfer/bridge/qwen4_hc.py", "M", added=4),
        Change("artifacts/tilelang_hc_fuse_20261210/run.json", "A", added=900),
    ]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert not report.ok
    assert [f.gate for f in report.findings] == ["G2-mixed"]
    assert "measurement artefacts belong to the commit that claims them" in str(report.findings[0])


def test_g2_docs_plus_artefacts_is_rejected():
    changes = [
        Change("docs/topics/moe.md", "M", added=40),
        Change("artifacts/ub_gather_1210/bench.json", "A", added=200),
    ]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert not report.ok
    assert any(f.gate == "G2-mixed" for f in report.findings)


def test_g2_coupled_documentation_rides_with_the_code_change():
    changes = [
        Change("tileinfer/providers/capability/hc_mix.py", "M", added=8),
        Change("tests/test_qwen4_hc_mix_dispatch.py", "M", added=20),
        Change("docs/optimization-registry.md", "M", added=60),
    ]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert report.ok, [str(f) for f in report.findings]
    assert any("coupled documentation" in n for n in report.notes)


def test_g2_doc_churn_beside_code_is_rejected():
    changes = [Change("tileinfer/bridge/install.py", "M", added=5)]
    changes += [Change(f"docs/notes/note_{i}.md", "A", added=120) for i in range(3)]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert not report.ok
    assert any("split the design/measurement prose" in str(f) for f in report.findings)


def test_g2_one_huge_doc_beside_code_is_rejected_by_line_budget():
    changes = [
        Change("tileinfer/bridge/install.py", "M", added=5),
        Change("docs/design/moe_compact.md", "A", added=1300),
    ]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert not report.ok
    assert any("+1300 doc line(s)" in str(f) for f in report.findings)


def test_g3_undeclared_path_is_rejected():
    changes = [
        Change("tileinfer/bridge/install.py", "M", added=5),
        Change("tileinfer/bridge/seams.py", "M", added=1),
    ]
    report = evaluate(changes, msg("tileinfer/bridge/install.py"))
    assert not report.ok
    assert [f.gate for f in report.findings] == ["G3-declaration"]
    assert report.undeclared == ["tileinfer/bridge/seams.py"]


def test_g3_missing_block_is_rejected():
    report = evaluate([Change("tileinfer/bridge/install.py", "M", added=1)], "fix: nothing")
    assert not report.ok
    assert "no 'Files:' block" in str(report.findings[0])


def test_g3_glob_declaration_covers_a_directory():
    changes = [Change(f"tools/t_{i}.py", "M", added=1) for i in range(4)]
    assert evaluate(changes, msg("tools/*.py")).ok


def test_pure_deletion_commit_is_one_question_and_has_its_own_cap():
    changes = [Change(f"benchmarks/probes/h{i}_old.py", "D") for i in range(50)]
    report = evaluate(changes, msg("benchmarks/probes/*.py"))
    assert report.ok, [str(f) for f in report.findings]
    assert any("pure removal of 50 files" in n for n in report.notes)


def test_pure_deletion_above_the_deletion_cap_is_rejected():
    changes = [Change(f"legacy/v2/tests/test_{i}.py", "D") for i in range(201)]
    report = evaluate(changes, msg("legacy/v2/tests/*.py"))
    assert not report.ok
    assert any("--max-deletions 200" in str(f) for f in report.findings)


# ------------------------------------------------------------------------- git plumbing


def test_parse_name_status_handles_rename_and_delete():
    text = "M\ttileinfer/bridge/install.py\nA\ttests/test_new.py\nD\tlegacy/old.py\n" \
           "R100\tlegacy/a.py\tlegacy/b.py\n"
    changes = parse_name_status(text)
    assert [c.path for c in changes] == [
        "tileinfer/bridge/install.py", "tests/test_new.py", "legacy/old.py", "legacy/b.py",
    ]
    assert changes[2].removed and not changes[3].removed
    assert changes[3].old_path == "legacy/a.py"


def test_parse_numstat_ignores_binary_marker():
    assert parse_numstat("12\t0\ta.py\n-\t-\tb.bin\n") == {"a.py": (12, 0), "b.bin": (0, 0)}


# ---------------------------------------------------------------------------------- CLI


def test_cli_uses_staged_message_and_exit_codes(tmp_path, capsys):
    # The CLI cannot be exercised without git, so drive evaluate+render the way main() does
    # and assert the two user-visible things: the JSON payload and the exit convention.
    changes = [
        Change("tileinfer/bridge/install.py", "M", added=3),
        Change("artifacts/x/run.json", "A", added=10),
    ]
    report = evaluate(changes, msg(*[c.path for c in changes]))
    assert report.to_dict()["ok"] is False
    render(report, stream=open(tmp_path / "out.txt", "w"))
    text = (tmp_path / "out.txt").read_text()
    assert "scope: REJECTED" in text and "G2-mixed" in text
    assert json.loads(json.dumps(Report(changes=changes).to_dict()))["files"] == 2
    assert callable(main)


def test_cli_main_rejects_on_git_error(capsys):
    # A nonexistent revision must be a usage error (2), never a silent pass.
    assert main(["--root", "/nonexistent/definitely-not-a-repo", "HEAD"]) == 2


# --------------------------------------------------------------------------- G4/G5 corpus gates
def _corpus_report(paths, statuses, message):
    from tools.check_commit_scope import Change, evaluate
    changes = [Change(path=p, status=s, added=3, deleted=0) for p, s in zip(paths, statuses)]
    return evaluate(changes, message)


def test_g4_dated_corpus_may_be_added():
    r = _corpus_report(["data/prompts/p7_natural_20261212.jsonl"], ["A"],
                       "Add new corpus.\n\nFiles: data/prompts/p7_natural_20261212.jsonl\n"
                       "Corpus: " + "a" * 64 + "\n")
    assert not [f for f in r.findings if f.gate.startswith("G4")]


def test_g4_dated_corpus_must_not_be_overwritten():
    r = _corpus_report(["data/prompts/p7_natural_20261211.jsonl"], ["M"],
                       "Tweak corpus.\n\nFiles: data/prompts/p7_natural_20261211.jsonl\n"
                       "Corpus: " + "a" * 64 + "\n")
    assert [f for f in r.findings if f.gate == "G4-corpus"]


def test_g5_corpus_change_needs_content_sha():
    r = _corpus_report(["tools/build_p7_prompts.py"], ["M"],
                       "Freeze the corpus.\n\nFiles: tools/build_p7_prompts.py\n")
    assert [f for f in r.findings if f.gate == "G5-corpus-sha"]


def test_g5_corpus_sha_line_satisfies_the_gate():
    r = _corpus_report(["data/prompts/frozen/x.txt"], ["A"],
                       "Freeze one prompt.\n\nFiles: data/prompts/frozen/x.txt\n"
                       "Corpus: " + "b" * 64 + "\n")
    assert not [f for f in r.findings if f.gate.startswith("G5")]
