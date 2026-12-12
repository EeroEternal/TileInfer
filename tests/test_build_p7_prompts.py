"""Freeze tests for the P7 corpus (``data/prompts/p7_natural_20261211.jsonl``).

P7 fixes the input of the accuracy gate, so the corpus is a *record*: a document edit must
not change it silently while the generator still exits 0 with 24 rows.  These tests pin the
four properties that make the record trustworthy:

* ``--check`` (the default) regenerates from the live tree and refuses on any difference;
* ``--write`` only runs with an explicit ``--i-know`` and a ``--why``, and it appends a
  history entry to ``PROVENANCE.md``;
* every row's ``text_sha256``/``tokens``/``source`` in the artifact equals the row in
  ``PROVENANCE.md`` -- this is the anti-drift assertion;
* the one frozen cell (``p7-zh-table-medium``) is byte-identical to the archived text and
  the rest of the corpus is textually identical to commit 96c22f9.

The negative cases use a temporary copy: the real artifact is never mutated here.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import build_p7_prompts as builder  # noqa: E402

BUILDER = ROOT / "tools" / "build_p7_prompts.py"
PROMPTS = ROOT / "data/prompts/p7_natural_20261211.jsonl"
ANSWERS = ROOT / "data/prompts/p7_fixed_answers_20261211.jsonl"
PROVENANCE = ROOT / "data/prompts/PROVENANCE.md"
FROZEN = ROOT / "data/prompts/frozen/p7-zh-table-medium.txt"

PYTHON = ROOT / ".work/qwen4/venv/bin/python"
if not PYTHON.exists():  # pragma: no cover - other environments
    PYTHON = Path(sys.executable)

FROZEN_ID = "p7-zh-table-medium"
FROZEN_SHA = "de3a3237272758ceb015fd34a0ecacf74368e5a13140e19963dce15467690613"
LEGACY_SHA = "9383b44ee54015d1bd38ad099abcc6159e82dd9253100a0f7802398a2c525b87"
LEGACY_BLOB = "527a284c712a025674ee48a077f3b79afa293456"


# --------------------------------------------------------------------------- fixtures


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return read_rows(PROMPTS)


@pytest.fixture(scope="module")
def prov_text() -> str:
    return PROVENANCE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def table(prov_text: str) -> dict[str, dict]:
    parsed = builder.parse_prompt_table(prov_text)
    assert parsed, "PROVENANCE.md has no machine-readable prompt table"
    return parsed


@pytest.fixture(scope="module")
def fingerprint(prov_text: str) -> dict[str, str]:
    parsed = builder.parse_fingerprint(prov_text)
    assert parsed, "PROVENANCE.md has no fingerprint block"
    return parsed


@pytest.fixture(scope="module")
def generated():
    """Build the corpus once (tokenizer load dominates the cost)."""
    if not Path(builder.MODEL).exists():
        pytest.skip(f"served tokenizer checkpoint {builder.MODEL} is not available")
    try:
        label, enc = builder.load_tokenizer(builder.MODEL)
    except SystemExit as exc:  # pragma: no cover - environment without the tokenizer
        pytest.skip(f"tokenizer unavailable: {exc}")
    return builder.build_prompts(enc, label)


@pytest.fixture
def sandbox(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Writable copies of the artifact, the answer set and the provenance file."""
    prompts = tmp_path / "p7_natural.jsonl"
    answers = tmp_path / "p7_answers.jsonl"
    provenance = tmp_path / "PROVENANCE.md"
    shutil.copy2(PROMPTS, prompts)
    shutil.copy2(ANSWERS, answers)
    shutil.copy2(PROVENANCE, provenance)
    return prompts, answers, provenance


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([str(PYTHON), str(BUILDER), *args], cwd=ROOT,
                          capture_output=True, text=True, timeout=600)


def output_of(proc: subprocess.CompletedProcess[str]) -> str:
    return proc.stdout + proc.stderr


def rewrite(path: Path, mutate) -> None:
    rows = read_rows(path)
    mutate(rows)
    path.write_text(builder.serialize_jsonl(rows), encoding="utf-8")


def git_blob(rev: str) -> str:
    proc = subprocess.run(["git", "cat-file", "-p", rev], cwd=ROOT,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        pytest.skip(f"git object {rev} is not in this clone")
    return proc.stdout


# --------------------------------------------------------------------------- the record


def test_artifact_is_tracked():
    """The corpus is a tracked record; an untracked JSONL would be a build output."""
    proc = subprocess.run(["git", "ls-files", "--error-unmatch",
                           "data/prompts/p7_natural_20261211.jsonl"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, "data/prompts/p7_natural_20261211.jsonl is not tracked"


def test_check_is_clean_on_the_real_tree():
    """No argument means --check, and a frozen tree must pass it."""
    proc = run_cli()
    assert proc.returncode == 0, output_of(proc)[-3000:]
    assert "P7 prompt set: OK" in proc.stdout
    assert "content_sha256" in proc.stdout


def test_provenance_table_freezes_every_text(rows: list[dict], table: dict[str, dict]):
    """The core assertion: 24 rows, and each row's text sha/tokens/source equals the table."""
    assert len(table) == len(rows) == 24
    assert set(table) == {row["id"] for row in rows}
    for row in rows:
        record = table[row["id"]]
        assert record["order"] == row["order"], row["id"]
        assert record["text_sha256"] == row["text_sha256"], row["id"]
        assert record["tokens"] == row["tokens"], row["id"]
        assert record["bytes"] == len(row["text"].encode("utf-8")), row["id"]
        assert record["source"] == row["source"], row["id"]


def test_provenance_pins_the_artifact_bytes(rows: list[dict], fingerprint: dict[str, str]):
    data = PROMPTS.read_bytes()
    assert fingerprint["sha256_full"] == hashlib.sha256(data).hexdigest()
    assert fingerprint["bytes"] == str(len(data))
    assert fingerprint["rows"] == "24"
    assert fingerprint["sha256_content"] == builder.content_sha256(rows)
    assert fingerprint["legacy_full"] == LEGACY_SHA
    # recorded, not enforced: a refactor of the generator that leaves the corpus alone must
    # not fail the corpus check, so this is only pinned as a well-formed hash.
    assert re.fullmatch(r"[0-9a-f]{64}", fingerprint["generator_sha"])


def test_provenance_records_the_change_history(prov_text: str):
    history = builder.read_history(prov_text)
    assert history.strip()
    for marker in ("**理由**", "**变更条目**", "**全文 sha256**", "**内容 sha256**"):
        assert marker in history


def test_table_medium_is_restored_to_the_archived_bytes(rows: list[dict]):
    row = {item["id"]: item for item in rows}[FROZEN_ID]
    assert row["text_sha256"] == FROZEN_SHA
    assert row["tokens"] == 1143
    assert row["text"] == FROZEN.read_text(encoding="utf-8")
    assert hashlib.sha256(row["text"].encode("utf-8")).hexdigest() == FROZEN_SHA
    # the drift that started this: 1142 tokens / a shorter caption path
    assert row["tokens"] != 1142


def test_frozen_archive_is_pinned_and_explained(table: dict[str, dict], prov_text: str):
    assert hashlib.sha256(FROZEN.read_bytes()).hexdigest() == FROZEN_SHA
    assert table[FROZEN_ID]["text_origin"] == f"frozen:{FROZEN.relative_to(ROOT)}"
    assert table[FROZEN_ID]["origin_sha256"] == FROZEN_SHA
    assert "冻结于归档文本" in prov_text
    assert str(FROZEN.relative_to(ROOT)) in prov_text


def test_frozen_row_still_has_a_resolvable_source(rows: list[dict]):
    """Freezing the bytes must not orphan the pointer: the live anchor stays unique."""
    row = {item["id"]: item for item in rows}[FROZEN_ID]
    assert row["source"].startswith("repo:docs/optimization-registry.md#")
    rel, _, anchor = row["source"][len("repo:"):].partition("#")
    path = ROOT / rel
    assert path.is_file()
    assert anchor == "## §2.7.3 扁平 grid 实验"
    assert path.read_text(encoding="utf-8", errors="replace").count(anchor) == 1


def test_every_source_resolves_with_a_unique_anchor(rows: list[dict]):
    for row in rows:
        source = row["source"]
        if source.startswith("repo:"):
            rel, _, anchor = source[len("repo:"):].partition("#")
            path = ROOT / rel
            assert path.is_file(), f"{row['id']}: {rel} does not exist"
            assert anchor, f"{row['id']}: empty anchor"
            assert path.read_text(encoding="utf-8", errors="replace").count(anchor) == 1, \
                f"{row['id']}: anchor {anchor!r} is not unique"
        elif source.startswith("authored:"):
            assert row["id"] in builder.DIALOGUES, row["id"]
        else:
            pytest.fail(f"{row['id']}: unrecognised source {source!r}")


def test_current_corpus_is_the_96c22f9_corpus(rows: list[dict]):
    """text/tokens are unchanged; only ``source`` moved -- so the legacy sha is reproducible."""
    legacy = [json.loads(line) for line in git_blob(LEGACY_BLOB).splitlines() if line.strip()]
    legacy_by = {item["id"]: item for item in legacy}
    assert [item["id"] for item in legacy] == [row["id"] for row in rows]
    for row in rows:
        old = legacy_by[row["id"]]
        assert row["text"] == old["text"], row["id"]
        assert row["tokens"] == old["tokens"], row["id"]
        assert row["text_sha256"] == old["text_sha256"], row["id"]
    rebuilt = [dict(row, source=legacy_by[row["id"]]["source"]) for row in rows]
    body = "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rebuilt)
    assert hashlib.sha256(body.encode("utf-8")).hexdigest() == LEGACY_SHA


def test_regeneration_is_byte_identical(generated):
    rows, _ = generated
    assert builder.serialize_jsonl(rows).encode("utf-8") == PROMPTS.read_bytes()


# --------------------------------------------------------------------------- --check


def test_check_rejects_a_single_byte_edit(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items[0].__setitem__("text", items[0]["text"] + "x"))
    proc = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "TEXT" in out and "text_sha256" in out and "bytes" in out
    assert "p7-zh-code-short" in out
    assert "refusing to overwrite" in out


def test_check_rejects_a_missing_row(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items.pop())
    proc = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "MISSING" in out and "p7-en-dialogue-long" in out


def test_check_rejects_an_extra_row(sandbox):
    prompts, answers, provenance = sandbox
    def inject(items):
        extra = dict(items[0])
        extra["id"] = "p7-injected-extra"
        extra["order"] = len(items)
        items.append(extra)
    rewrite(prompts, inject)
    proc = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "EXTRA" in out and "p7-injected-extra" in out


def test_check_rejects_an_unresolvable_source(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items[0].__setitem__(
        "source", "repo:docs/does_not_exist_20261211.md### gap"))  # doc-ref: ignore
    proc = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "does not exist" in out
    assert "p7-zh-code-short" in out


def test_check_rejects_a_stale_provenance(sandbox):
    prompts, answers, provenance = sandbox
    provenance.write_text(provenance.read_text(encoding="utf-8").replace(FROZEN_SHA, "0" * 64),
                          encoding="utf-8")
    proc = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "PROVENANCE" in out
    assert FROZEN_ID in out


# --------------------------------------------------------------------------- --write


def test_write_without_i_know_refuses_and_lists_the_change(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items[0].__setitem__("note", items[0]["note"] + "（试改）"))
    before = prompts.read_bytes()
    before_prov = provenance.read_bytes()
    proc = run_cli("--write", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance), "--why", "test: 无 i-know")
    out = output_of(proc)
    assert proc.returncode != 0
    assert "p7-zh-code-short" in out and "NOTE" in out
    assert "refused" in out
    assert prompts.read_bytes() == before, "a refused --write must not touch the artifact"
    assert provenance.read_bytes() == before_prov


def test_write_without_why_refuses(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items[0].__setitem__("note", items[0]["note"] + "（试改）"))
    before = prompts.read_bytes()
    proc = run_cli("--write", "--i-know", "--prompts", str(prompts), "--answers", str(answers),
                   "--provenance", str(provenance))
    out = output_of(proc)
    assert proc.returncode != 0
    assert "--why" in out
    assert prompts.read_bytes() == before


def test_write_applies_and_records_history(sandbox):
    prompts, answers, provenance = sandbox
    rewrite(prompts, lambda items: items[0].__setitem__("note", items[0]["note"] + "（试改）"))
    proc = run_cli("--write", "--i-know", "--why", "test: 故意改一条 note",
                   "--who", "pytest-agent", "--prompts", str(prompts),
                   "--answers", str(answers), "--provenance", str(provenance))
    assert proc.returncode == 0, output_of(proc)[-3000:]
    text = provenance.read_text(encoding="utf-8")
    assert "pytest-agent" in text
    assert "test: 故意改一条 note" in text
    assert "p7-zh-code-short" in text
    # the rewritten artifact must now pass the same byte-for-byte check
    check = run_cli("--check", "--prompts", str(prompts), "--answers", str(answers),
                    "--provenance", str(provenance))
    assert check.returncode == 0, output_of(check)[-3000:]


# --------------------------------------------------------------------------- unit level


def test_content_sha_ignores_source_but_the_full_sha_does_not():
    left = [{"id": "p", "source": "repo:old.md#a", "text": "hello", "tokens": 1}]
    right = [{"id": "p", "source": "repo:new.md#a", "text": "hello", "tokens": 1}]
    assert builder.content_sha256(left) == builder.content_sha256(right)
    assert builder.sha256_bytes(builder.serialize_jsonl(left).encode("utf-8")) != \
        builder.sha256_bytes(builder.serialize_jsonl(right).encode("utf-8"))


def test_diff_reports_both_text_shas_and_the_byte_delta():
    old = [{"id": "p", "text": "abc", "text_sha256": hashlib.sha256(b"abc").hexdigest(),
            "tokens": 1}]
    new = [{"id": "p", "text": "abcd", "text_sha256": hashlib.sha256(b"abcd").hexdigest(),
            "tokens": 2}]
    diffs = builder.diff_rows(old, new)
    assert len(diffs) == 1 and diffs[0].field == "text"
    rendered = diffs[0].render()
    assert old[0]["text_sha256"][:16] in rendered
    assert new[0]["text_sha256"][:16] in rendered
    assert "bytes 3 → 4" in rendered
    assert "tokens 1 → 2" in rendered


# --------------------------------------------------------------------------- negative CLI


def test_duplicate_anchor_is_rejected(sandbox, monkeypatch, capsys):
    prompts, answers, provenance = sandbox
    entry = next(item for item in builder.SOURCES if "frozen_file" not in item)
    monkeypatch.setitem(entry, "anchor", "def ")  # occurs many times in that file
    code = builder.main(["--check", "--prompts", str(prompts), "--answers", str(answers),
                         "--provenance", str(provenance)])
    captured = capsys.readouterr()
    assert code != 0
    assert "occurs" in captured.err
    assert entry["id"] in captured.err


def test_missing_source_file_is_rejected(sandbox, monkeypatch, capsys):
    prompts, answers, provenance = sandbox
    entry = builder.SOURCES[0]
    monkeypatch.setitem(entry, "file", "tools/does_not_exist_20261211.py")
    code = builder.main(["--check", "--prompts", str(prompts), "--answers", str(answers),
                         "--provenance", str(provenance)])
    captured = capsys.readouterr()
    assert code != 0
    assert "does not exist" in captured.err
    assert entry["id"] in captured.err
