"""Cooperative preemption and pause/resume for the fair device queue.

Two real incidents are frozen here as regression cases:

* the queue head (``mtp_decision``, priority 10) waited eight minutes because a *running*
  priority-20 holder kept opening new phases -- the gate guarded the lock, not the holder;
* the same head left the line for a few minutes to fix a runner bug, and a priority-20 job
  legitimately took the cards -- leaving the line used to mean losing the slot.

Everything runs against a scratch directory: ``TILEINFER_LANE_DIR`` (or ``--lane-dir``) moves
the queue, preempt marker and lock files, while the defaults stay ``/tmp/tileinfer-device-lane.*``.
No NPU, no server, no signals: the lane module itself never calls ``kill`` for the new logic,
never reads ``/dev`` and never probes a process beyond the pre-existing liveness check.

Run: ``pytest tests/test_device_lane_preempt.py -q``.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import threading

import pytest

from tools import device_lane as lane

#: The rows below must look alive to the queue's liveness probe, so they carry our own pid.
ALIVE = os.getpid()
ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture()
def lane_dir(tmp_path, monkeypatch) -> pathlib.Path:
    """Redirect all four coordination paths; nothing may escape into the real /tmp."""
    d = tmp_path / "lane"
    d.mkdir()
    monkeypatch.setattr(lane, "LANE_DIR", d)
    monkeypatch.setattr(lane, "LOCK", d / "tileinfer-device-lane.lock")
    monkeypatch.setattr(lane, "QUEUE", d / "tileinfer-device-lane.queue")
    monkeypatch.setattr(lane, "PREEMPT", d / "tileinfer-device-lane.preempt")
    monkeypatch.setattr(lane, "LEDGER", d / "tileinfer-device-lane.jsonl")
    return d


def qrow(priority: int, seq: int, job: str, state: str | None = None, pid: int = ALIVE) -> str:
    """One queue line; ``state=None`` writes the legacy 5-column format."""
    parts = [str(priority), str(seq), job, str(pid), "1000.000"]
    if state is not None:
        parts.append(state)
    return "\t".join(parts)


def write_queue(path: pathlib.Path, *lines: str) -> None:
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# =========================================================== (group 1) preemption
def test_head_waits_quietly_before_timeout(lane_dir):
    """A head waiter that has not reached --preempt-after must not publish anything."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(20, 100, "holder", "running"),
                qrow(10, 200, "head"))
    marker = lane.maybe_preempt("head", 10, 200, waited=119.9, preempt_after=120.0)
    assert marker is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_head_claims_after_timeout_with_correct_fields(lane_dir):
    """After the timeout the head writes exactly the documented four-field marker."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(20, 100, "holder", "running"),
                qrow(10, 200, "head"))
    marker = lane.maybe_preempt("head", 10, 200, waited=120.0, preempt_after=120.0)
    assert marker is not None
    on_disk = json.loads((lane_dir / "tileinfer-device-lane.preempt").read_text())
    assert on_disk == marker
    assert set(on_disk) == {"by_job", "by_priority", "holder_job", "ts"}
    assert (on_disk["by_job"], on_disk["by_priority"], on_disk["holder_job"]) == (
        "head", 10, "holder")


def test_not_head_never_claims(lane_dir):
    """Second in line stays silent however long it waits -- the head owns the claim."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(5, 100, "blocker"),
                qrow(10, 200, "second"),
                qrow(20, 300, "holder", "running"))
    assert lane._queue_head() is not None and lane._queue_head().job == "blocker"
    assert lane.maybe_preempt("second", 10, 200, waited=10**6) is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_no_claim_when_priority_not_more_urgent(lane_dir):
    """A larger priority number is less urgent: no claim against a priority-20 holder."""
    write_queue(lane_dir / "tileinfer-device-lane.queue", qrow(20, 100, "holder", "running"))
    assert lane.maybe_preempt("slow", 30, 100, waited=10**6) is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_no_preempt_flag_disables_claim(lane_dir):
    """--no-preempt must keep the waiter from ever writing the marker."""
    write_queue(lane_dir / "tileinfer-device-lane.queue", qrow(20, 100, "holder", "running"))
    assert lane.maybe_preempt("head", 10, 100, waited=10**6, enabled=False) is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_check_preempt_returns_2_when_more_urgent(lane_dir):
    lane._preempt_write({"by_job": "head", "by_priority": 10, "holder_job": "holder", "ts": 1.0})
    assert lane.check_preempt(20) == 2
    assert lane.check_preempt(10) == 0  # equal priority is not "smaller"


def test_check_preempt_returns_0_when_less_urgent(lane_dir):
    lane._preempt_write({"by_job": "head", "by_priority": 10, "holder_job": "holder", "ts": 1.0})
    assert lane.check_preempt(5) == 0
    assert lane.check_preempt(1000) == 2  # default priority: always the junior


def test_check_preempt_without_marker_returns_0(lane_dir):
    assert lane.check_preempt(10) == 0
    lane._preempt_write({"by_job": "x", "by_priority": "not-a-number", "holder_job": "h", "ts": 0})
    assert lane.check_preempt(10) == 0, "a garbled marker must never block a job"


def test_release_drops_row_and_marker_keeps_others(lane_dir):
    queue = lane_dir / "tileinfer-device-lane.queue"
    write_queue(queue,
                qrow(20, 100, "holder", "running"),
                qrow(30, 300, "bystander"))
    lane._preempt_write({"by_job": "head", "by_priority": 10, "holder_job": "holder", "ts": 2.0})
    removed, cleared = lane.release("holder")
    assert (removed, cleared) == (1, True)
    assert [r.job for r in lane._queue_read()] == ["bystander"]
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_preempt_write_is_atomic(lane_dir):
    """Readers of the marker always see either nothing or one complete JSON object."""
    path = lane_dir / "tileinfer-device-lane.preempt"
    stop = threading.Event()
    problems: list[str] = []

    def writer(n: int) -> None:
        for i in range(40):
            lane._preempt_write(
                {"by_job": f"w{n}", "by_priority": 10, "holder_job": f"h{i}", "ts": float(i)}, path)

    def reader() -> None:
        while not stop.is_set():
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                continue
            try:
                obj = json.loads(text)
            except ValueError:
                problems.append(f"half-written marker: {text!r}")
                continue
            if set(obj) != {"by_job", "by_priority", "holder_job", "ts"}:
                problems.append(f"incomplete marker: {obj!r}")

    threads = [threading.Thread(target=reader) for _ in range(2)]
    threads += [threading.Thread(target=writer, args=(n,)) for n in range(4)]
    for t in threads[:2]:
        t.start()
    for t in threads[2:]:
        t.start()
    for t in threads[2:]:
        t.join()
    stop.set()
    for t in threads[:2]:
        t.join()
    assert problems == []
    assert list(lane_dir.glob("*.tmp")) == [], "temp files must never be left behind"


def test_bad_queue_lines_are_skipped(lane_dir):
    """Short lines, non-numeric columns and seven-column lines are skipped, not fatal."""
    queue = lane_dir / "tileinfer-device-lane.queue"
    write_queue(queue,
                "garbage",
                f"10\tnotaseq\tshort\t{ALIVE}\t1000.000",
                f"10\t111\tshort\t{ALIVE}",
                f"x\t222\tbadprio\t{ALIVE}\t1000.000\tqueued",
                f"20\t333\tseven\t{ALIVE}\t1000.000\tqueued\textra",
                qrow(20, 444, "holder", "running"))
    rows = lane._queue_read()
    assert [(r.job, r.state) for r in rows] == [("holder", "running")]
    assert lane._queue_holder().job == "holder"


def test_cli_check_preempt_and_release_use_env_dir(tmp_path):
    """The three paths are redirectable from the environment; the CLI contract is rc-based."""
    d = tmp_path / "envdir"
    d.mkdir()
    queue = d / "tileinfer-device-lane.queue"
    write_queue(queue, qrow(20, 100, "holder", "running"), qrow(30, 200, "bystander"))
    env = dict(os.environ, TILEINFER_LANE_DIR=str(d))
    base = [sys.executable, str(ROOT / "tools" / "device_lane.py")]

    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(base + list(argv), cwd=ROOT, env=env, capture_output=True, text=True)

    assert run("--check-preempt", "--job", "holder", "--priority", "10").returncode == 0
    (d / "tileinfer-device-lane.preempt").write_text(
        json.dumps({"by_job": "head", "by_priority": 10, "holder_job": "holder", "ts": 1.0}))
    assert run("--check-preempt", "--job", "holder", "--priority", "20").returncode == 2
    assert run("--check-preempt", "--job", "holder", "--priority", "5").returncode == 0

    rel = run("--release", "--job", "holder")
    assert rel.returncode == 0
    assert [r.job for r in lane._queue_read(queue)] == ["bystander"]
    assert not (d / "tileinfer-device-lane.preempt").exists()


def test_acquisition_clears_satisfied_claim(lane_dir, monkeypatch):
    """Once the waiter holds the cards its claim is spent: no stale marker may nag the next holder."""
    monkeypatch.setattr(lane, "read_state", lambda: ({0: 0}, {}))
    lane._preempt_write({"by_job": "head", "by_priority": 10, "holder_job": "old", "ts": 1.0})
    assert lane.main(["--cards", "1", "--wait-min", "0.0005", "--poll-sec", "0.005",
                      "--job", "head", "--", "true"]) == 0
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_regression_head_acquires_without_marker(lane_dir, monkeypatch):
    """No preempt file: try_lock still lets the head take the cards and finish (rc 0)."""
    monkeypatch.setattr(lane, "read_state", lambda: ({0: 0}, {}))
    rc = lane.main(["--cards", "1", "--wait-min", "0.0005", "--poll-sec", "0.005",
                    "--job", "head", "--", "true"])
    assert rc == 0
    assert lane._queue_read() == [], "a finished run leaves no queue row"
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()
    assert (lane_dir / "tileinfer-device-lane.jsonl").is_file()


def test_regression_non_head_blocked_without_marker(lane_dir, monkeypatch):
    """No preempt file: a non-head waiter still may not lock, exactly as before the change."""
    monkeypatch.setattr(lane, "read_state", lambda: ({0: 0}, {}))
    queue = lane_dir / "tileinfer-device-lane.queue"
    write_queue(queue, qrow(1, 111, "blocker"))
    lane._preempt_write({"by_job": "late", "by_priority": 10, "holder_job": "holder", "ts": 1.0})
    rc = lane.main(["--cards", "1", "--wait-min", "0.0005", "--poll-sec", "0.005",
                    "--job", "late", "--priority", "1000", "--", "true"])
    assert rc == 3, "head gate must still refuse the lock to a non-head waiter"
    # Giving up must not leave a claim behind that would make a holder yield for nobody.
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()
    # The blocker is still the head and nothing ran; a timed-out waiter keeps its row until the
    # process exits (pre-existing rc=3 behaviour, deliberately not changed here).
    assert lane._queue_head().job == "blocker"
    assert not (lane_dir / "tileinfer-device-lane.jsonl").exists()


def test_regression_head_rule_matches_legacy_for_old_format(lane_dir):
    """For legacy rows (no state column) the head rule is byte-for-byte today's rule."""
    layouts = [
        [],
        [(10, 100, "a")],
        [(10, 100, "a"), (20, 50, "b")],
        [(20, 50, "b"), (10, 100, "a")],
        [(10, 100, "a"), (10, 50, "b"), (30, 10, "c")],
    ]
    for rows in layouts:
        write_queue(lane_dir / "tileinfer-device-lane.queue",
                    *(qrow(pr, seq, job) for pr, seq, job in rows))
        legacy = sorted(rows, key=lambda r: (r[0], r[1]))
        for _, seq, _ in rows:
            expected = (not legacy) or legacy[0][1] == seq
            assert lane._queue_is_head(seq) is expected
    # the empty queue still lets the only waiter through, as before
    (lane_dir / "tileinfer-device-lane.queue").unlink()
    assert lane._queue_is_head(12345) is True


# =========================================================== (group 2) pause/resume
def test_pause_lets_next_priority_become_head(lane_dir):
    """The incident: priority-10 head steps away, priority-20 job legally becomes the head."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(10, 100, "mtp_decision"),
                qrow(20, 200, "other"))
    assert lane._queue_head().job == "mtp_decision"
    assert lane.queue_set_state("mtp_decision", "paused") == 1
    assert lane._queue_head().job == "other"
    assert lane._queue_is_head(200) is True
    assert lane._queue_is_head(100) is False, "a paused row must not keep the lock gate"


def test_resume_restores_original_slot(lane_dir):
    """Resume puts the row back at its original (priority, seq) -- never at the tail."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(10, 100, "mtp_decision"),
                qrow(20, 200, "other"))
    lane.queue_set_state("mtp_decision", "paused")
    assert lane._queue_head().job == "other"
    assert lane.queue_set_state("mtp_decision", "queued") == 1
    head = lane._queue_head()
    assert (head.job, head.priority, head.seq) == ("mtp_decision", 10, 100)
    assert (head.seq, head.state) == (100, "queued")


def test_paused_rows_not_in_head_calculation(lane_dir):
    """A paused row is invisible to the head computation: it neither heads nor blocks."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(5, 50, "paused_head", "paused"),
                qrow(20, 200, "waiter"))
    assert lane._queue_head().job == "waiter"
    assert lane._queue_is_head(50) is False
    assert lane._queue_is_head(200) is True


def test_old_format_rows_default_to_queued(lane_dir):
    """Legacy 5-column rows read as queued, keep today's ordering, and never crash."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(10, 100, "old_head"),
                qrow(20, 200, "old_tail"))
    rows = lane._queue_read()
    assert [(r.job, r.state) for r in rows] == [("old_head", "queued"), ("old_tail", "queued")]
    assert lane._queue_head().job == "old_head"
    assert lane._queue_is_head(100) is True
    # legacy rows simply have no `running` state, so nothing is preempted -- conservative
    assert lane.maybe_preempt("old_tail", 5, 200, waited=10**6) is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_preempt_skips_paused_holder(lane_dir):
    """holder_job may only name a `running` row; a paused holder is invisible to preemption."""
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(20, 100, "paused_holder", "paused"),
                qrow(25, 150, "running_holder", "running"),
                qrow(10, 200, "head"))
    assert lane._queue_holder().job == "running_holder"
    marker = lane.maybe_preempt("head", 10, 200, waited=500)
    assert marker is not None and marker["holder_job"] == "running_holder"

    # only a paused row is left: no holder, hence no claim at all
    write_queue(lane_dir / "tileinfer-device-lane.queue",
                qrow(20, 100, "paused_holder", "paused"),
                qrow(10, 200, "head"))
    (lane_dir / "tileinfer-device-lane.preempt").unlink()
    assert lane._queue_holder() is None
    assert lane.maybe_preempt("head", 10, 200, waited=500) is None
    assert not (lane_dir / "tileinfer-device-lane.preempt").exists()


def test_cli_pause_resume_keeps_slot(tmp_path):
    """--pause/--resume are usable by a job script and keep priority and sequence."""
    d = tmp_path / "envdir"
    d.mkdir()
    queue = d / "tileinfer-device-lane.queue"
    write_queue(queue, qrow(10, 100, "mtp_decision"), qrow(20, 200, "other"))
    env = dict(os.environ, TILEINFER_LANE_DIR=str(d))
    base = [sys.executable, str(ROOT / "tools" / "device_lane.py")]

    def run(*argv: str) -> subprocess.CompletedProcess:
        return subprocess.run(base + list(argv), cwd=ROOT, env=env, capture_output=True, text=True)

    assert run("--pause", "--job", "mtp_decision").returncode == 0
    paused = next(r for r in lane._queue_read(queue) if r.job == "mtp_decision")
    assert (paused.priority, paused.seq, paused.state) == (10, 100, "paused")
    assert lane._queue_head(queue).job == "other"

    assert run("--resume", "--job", "mtp_decision").returncode == 0
    resumed = next(r for r in lane._queue_read(queue) if r.job == "mtp_decision")
    assert (resumed.priority, resumed.seq, resumed.state) == (10, 100, "queued")
    assert lane._queue_head(queue).job == "mtp_decision"

    assert run("--pause", "--job", "no-such-job").returncode == 1
