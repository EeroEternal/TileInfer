#!/usr/bin/env python3
"""One-entry device lane: wait for N really-free cards, take the lock, run one command.

Why this exists (three wasted attempts and two contaminated runs in R57/R58/R60):

* the host is shared with other experiments, and a card that looks free can be taken
  between the check and the launch -- the only reliable state is the one read *after*
  the wait, immediately before `exec`;
* two of our own measurement agents once ran on the same pair of cards, which silently
  inflates any delta of a few hundred microseconds;
* the launcher (`start_qwen4.sh`) only honours `ASCEND_RT_VISIBLE_DEVICES`, so an
  environment mistake there produces a *plausible* number for the wrong arm.

So the lane does three things and nothing else: pick cards by measured free HBM, hold a
process-wide lock for the whole run, and print the exact ceiling the caller must not
exceed.  It deliberately does not start servers -- that stays in the caller.

    tools/device_lane.py --cards 2 --wait-min 30 -- bash run_b2.sh

Two later additions keep the line honest, both pure file work: no signal is delivered, no
`/dev` is opened, and nothing inspects another process (the queue's pre-existing signal-0
liveness probe is unchanged and merely reaps rows whose owner has exited).

* **cooperative preemption** -- a head waiter that has waited `--preempt-after` seconds and is
  more urgent than the running holder leaves a marker; the holder's job script polls
  `--check-preempt` between phases and calls `--release` when told to yield.  `--release` only
  drops the queue row and the marker: a child cannot unlock the lane's POSIX record lock, which
  is freed when the lane process exits right after the job does.  Without such a marker every
  code path behaves exactly as before.
* **pause/resume** -- a row may be `paused` (temporarily off the line, keeping its priority and
  join sequence) so going away to fix a runner bug no longer costs the head slot.  Only
  `queued` rows compete for the head; `running` is the holder; old lines without a state
  column read as `queued`.

    tools/device_lane.py --pause  --job mtp_decision
    tools/device_lane.py --resume --job mtp_decision
    tools/device_lane.py --check-preempt --job mtp_decision --priority 10   # rc 2 => yield
    tools/device_lane.py --release --job mtp_decision
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import pathlib
import re
import subprocess
import sys
import time
from typing import Callable, NamedTuple

#: Every coordination file lives in one directory, so a test or a second lane on the same host
#: can be pointed at a scratch copy with ``TILEINFER_LANE_DIR`` (or ``--lane-dir``).  The default
#: stays exactly the historical ``/tmp/tileinfer-device-lane.*``.
LANE_DIR = pathlib.Path(os.environ.get("TILEINFER_LANE_DIR") or "/tmp")
LOCK = LANE_DIR / "tileinfer-device-lane.lock"
MAX_CARD = 15  # byte i of the lock file stands for card i
LEDGER = LANE_DIR / "tileinfer-device-lane.jsonl"
#: Fair-queue file: one line per waiter, `priority\tseq\tjob\tpid\tts[\tstate]`.  Without it the
#: lane is first-poll-wins, which lets a low-value waiter starve a high-value one.
QUEUE = LANE_DIR / "tileinfer-device-lane.queue"
#: Cooperative-preemption marker, written atomically by a head waiter and removed by the holder
#: when it yields.  Its absence is the normal case and keeps the lane's behaviour untouched.
PREEMPT = LANE_DIR / "tileinfer-device-lane.preempt"
#: A card with more than this much HBM in use is not free.  A released card keeps ~4.8 GB of
#: driver context on this platform (measured 17:41, no processes listed), so the HBM test is a
#: backstop, not the primary signal: `npu-smi`'s process table is authoritative for "free".
FREE_HBM_MB = 16384

_CARD_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*Ascend")
_HBM_RE = re.compile(r"(\d+)\s*/\s*(\d+)\s*\|")
_PROC_RE = re.compile(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|")


def read_state() -> tuple[dict[int, int], dict[int, list[int]]]:
    """Map card id -> HBM used in MB, and card id -> process ids, from `npu-smi info`."""
    out = subprocess.run(
        ["npu-smi", "info"], capture_output=True, text=True, check=False
    ).stdout
    used: dict[int, int] = {}
    procs: dict[int, list[int]] = {}
    in_proc_table = False
    for line in out.splitlines():
        if "Process id" in line:
            in_proc_table = True
            continue
        if in_proc_table:
            m = _PROC_RE.match(line)
            if m:
                procs.setdefault(int(m.group(1)), []).append(int(m.group(2)))
    cur: int | None = None
    for line in out.splitlines():
        m = _CARD_RE.match(line)
        if m:
            cur = int(m.group(1))
            continue
        if cur is None or cur in used:
            continue
        if "Ascend" in line or "NPU ID" in line:
            continue
        # The second line of a card block carries "... <util>   <mem> / <mem>   <hbm> / <hbm>".
        hbm = _HBM_RE.findall(line)
        if hbm:
            used[cur] = int(hbm[-1][0])
    return used, procs


def read_cards() -> dict[int, int]:
    """Backwards-compatible view: card -> HBM used in MB."""
    return read_state()[0]



#: Queue row states.  ``queued`` competes for the head, ``running`` holds the cards, ``paused``
#: keeps its (priority, seq) slot while blocking nobody -- the fix for "leave the line for three
#: minutes to fix a runner bug and lose the head slot".
QUEUE_STATES = ("queued", "paused", "running")


class QueueRow(NamedTuple):
    """One fair-queue line; a legacy 5-column line reads as ``state="queued"``."""

    priority: int
    seq: int
    job: str
    pid: int
    ts: float
    state: str = "queued"


def set_lane_dir(path: str | pathlib.Path) -> None:
    """Point every coordination file at ``path`` (``--lane-dir`` / ``TILEINFER_LANE_DIR``)."""
    global LANE_DIR, LOCK, QUEUE, PREEMPT, LEDGER
    LANE_DIR = pathlib.Path(path)
    LOCK = LANE_DIR / "tileinfer-device-lane.lock"
    QUEUE = LANE_DIR / "tileinfer-device-lane.queue"
    PREEMPT = LANE_DIR / "tileinfer-device-lane.preempt"
    LEDGER = LANE_DIR / "tileinfer-device-lane.jsonl"


def _parse_row(line: str) -> QueueRow | None:
    """Parse one queue line; unreadable lines (short, non-numeric) are skipped, never raised.

    Both formats are accepted: ``priority seq job pid ts`` (old) and the same plus a ``state``
    column (new).  An unknown state from a newer writer is treated as ``queued`` rather than
    dropping the waiter.
    """
    parts = line.split("\t")
    if len(parts) not in (5, 6):
        return None
    try:
        priority, seq, job, pid, ts = (
            int(parts[0]),
            int(parts[1]),
            parts[2],
            int(parts[3]),
            float(parts[4]),
        )
    except ValueError:
        return None
    state = parts[5].strip() if len(parts) == 6 else "queued"
    if state not in QUEUE_STATES:
        state = "queued"
    return QueueRow(priority, seq, job, pid, ts, state)


def _format_row(row: QueueRow) -> str:
    return "\t".join(
        (str(row.priority), str(row.seq), row.job, str(row.pid), f"{row.ts:.3f}", row.state)
    )


def _pid_alive(pid: int) -> bool:
    """Liveness probe used by the queue only; it never signals the process (``signal 0``)."""
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _queue_edit(path: pathlib.Path, mutate: Callable[[list[str]], list[str]]) -> list[str]:
    """Rewrite the queue under an exclusive lock so a concurrent joiner cannot be lost."""
    if not path.is_file():
        return []
    try:
        with path.open("r+", encoding="utf-8", errors="replace") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                lines = mutate(fh.read().splitlines())
                fh.seek(0)
                fh.truncate()
                fh.write("\n".join(lines) + ("\n" if lines else ""))
                fh.flush()
                os.fsync(fh.fileno())
                return lines
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
    except OSError:
        return []


def _queue_read(queue: pathlib.Path | None = None) -> list[QueueRow]:
    """Live queue entries, sorted by (priority, seq); dead pids and unreadable lines are skipped."""
    path = queue if queue is not None else QUEUE
    if not path.is_file():
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            fcntl.flock(fh, fcntl.LOCK_SH)
            raw = fh.read()
            fcntl.flock(fh, fcntl.LOCK_UN)
    except OSError:
        return []
    lines = raw.splitlines()
    rows: list[QueueRow] = []
    keep: list[str] = []
    for line in lines:
        row = _parse_row(line)
        if row is None or not _pid_alive(row.pid):
            continue
        keep.append(line)
        rows.append(row)
    if len(keep) != len(lines):  # prune dead waiters / drop unreadable lines, as before
        _queue_edit(path, lambda cur: [
            line
            for line in cur
            if (parsed := _parse_row(line)) is not None and _pid_alive(parsed.pid)
        ])
    rows.sort(key=lambda r: (r.priority, r.seq))
    return rows


def _queue_join(
    job: str,
    priority: int,
    state: str = "queued",
    queue: pathlib.Path | None = None,
) -> int:
    path = queue if queue is not None else QUEUE
    seq = time.monotonic_ns()
    with path.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(f"{priority}\t{seq}\t{job}\t{os.getpid()}\t{time.time():.3f}\t{state}\n")
        fh.flush()
        fcntl.flock(fh, fcntl.LOCK_UN)
    return seq


def _queue_leave(seq: int, queue: pathlib.Path | None = None) -> None:
    """Remove the row for ``seq`` (under the queue lock, rewriting in place)."""
    path = queue if queue is not None else QUEUE
    _queue_edit(path, lambda lines: [
        line for line in lines if (row := _parse_row(line)) is None or row.seq != seq
    ])


def _queue_head(queue: pathlib.Path | None = None) -> QueueRow | None:
    """First *waiting* row: the only one allowed to take the cards.

    ``paused`` rows keep their slot but never block anyone; ``running`` is the holder, which is
    already served and must not shield a less urgent job from preemption.
    """
    for row in _queue_read(queue):
        if row.state == "queued":
            return row
    return None


def _queue_is_head(seq: int, queue: pathlib.Path | None = None) -> bool:
    """Unchanged gate: only the head of the *waiting* line may lock (old format => queued)."""
    rows = _queue_read(queue)
    mine = next((r for r in rows if r.seq == seq), None)
    if mine is not None and mine.state == "paused":
        return False
    head = next((r for r in rows if r.state == "queued"), None)
    return head is None or head.seq == seq


def _queue_holder(queue: pathlib.Path | None = None) -> QueueRow | None:
    """The row that is actually holding the cards: ``state == running``, never a paused row.

    Should two holders run on disjoint card sets, the least urgent one (largest priority number,
    longest in place) is named, because that is the one a head waiter can reasonably ask to yield.
    """
    running = [r for r in _queue_read(queue) if r.state == "running"]
    if not running:
        return None
    return max(running, key=lambda r: (r.priority, -r.seq))


def _preempt_read(preempt: pathlib.Path | None = None) -> dict | None:
    """The marker on disk, or None when absent/unreadable (garbage never blocks a job)."""
    path = preempt if preempt is not None else PREEMPT
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    try:
        marker = json.loads(text)
    except ValueError:
        return None
    return marker if isinstance(marker, dict) else None


def _preempt_write(marker: dict, preempt: pathlib.Path | None = None) -> pathlib.Path:
    """Publish a marker atomically: temp file in the same directory, then ``os.replace``."""
    path = preempt if preempt is not None else PREEMPT
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(marker, fh, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    return path


def maybe_preempt(
    job: str,
    priority: int,
    seq: int,
    waited: float,
    preempt_after: float = 120.0,
    enabled: bool = True,
    queue: pathlib.Path | None = None,
    preempt: pathlib.Path | None = None,
) -> dict | None:
    """Head-of-line claim: after ``preempt_after`` seconds, ask the running holder to yield.

    Returns the marker now on disk, or None when nothing was (or needed to be) written.  Three
    conditions gate the write, and all three are required: I am the head *waiting* row, I have
    waited at least ``preempt_after`` seconds (a poll-time claim would flap), and my priority
    number is smaller than the running holder's.
    """
    if not enabled or not job:
        return None
    try:
        waited = float(waited)
        priority = int(priority)
        preempt_after = float(preempt_after)
    except (TypeError, ValueError):
        return None
    if waited < preempt_after:
        return None
    head = next((r for r in _queue_read(queue) if r.state == "queued"), None)
    if head is None or head.seq != seq:
        return None
    holder = _queue_holder(queue)
    if holder is None or priority >= holder.priority:
        return None
    marker = {
        "by_job": job,
        "by_priority": priority,
        "holder_job": holder.job,
        "ts": round(time.time(), 3),
    }
    existing = _preempt_read(preempt)
    if existing is not None and all(
        existing.get(key) == marker[key] for key in ("by_job", "by_priority", "holder_job")
    ):
        return existing  # same claim already published; refreshing `ts` would only churn
    _preempt_write(marker, preempt)
    return marker


def check_preempt(priority: int, preempt: pathlib.Path | None = None) -> int:
    """Exit-code contract for job scripts: 0 = carry on, 2 = finish this phase and yield."""
    marker = _preempt_read(preempt)
    if marker is None:
        return 0
    try:
        by_priority = int(marker.get("by_priority"))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0
    return 2 if by_priority < int(priority) else 0


def clear_preempt_claim(job: str, preempt: pathlib.Path | None = None) -> bool:
    """Remove a marker this job wrote as a waiter, once the claim is satisfied or abandoned."""
    marker = _preempt_read(preempt)
    if marker is None or marker.get("by_job") != job:
        return False
    path = preempt if preempt is not None else PREEMPT
    try:
        path.unlink()
        return True
    except OSError:
        return False


def clear_preempt(job: str, preempt: pathlib.Path | None = None) -> bool:
    """Remove a marker that is mine: I wrote it (``by_job``) or it names me (``holder_job``)."""
    marker = _preempt_read(preempt)
    if marker is None or job not in (marker.get("by_job"), marker.get("holder_job")):
        return False
    path = preempt if preempt is not None else PREEMPT
    try:
        path.unlink()
        return True
    except OSError:
        return False


def release(
    job: str,
    pid: int | None = None,
    queue: pathlib.Path | None = None,
    preempt: pathlib.Path | None = None,
) -> tuple[int, bool]:
    """Yield the cards: drop ``job``'s queue row(s) and delete the preemption marker.

    POSIX record locks belong to the process that took them (the lane), so they are freed when
    that process exits; what a job script can do from its own process is exactly this -- leave
    the line and clear the claim so the next waiter is not blocked behind a stale marker.
    ``pid`` narrows the removal to one lane process (default: every row carrying ``job``).
    Returns ``(rows_removed, marker_removed)``.  Pure file work, no signals.
    """
    removed = 0

    def _drop(lines: list[str]) -> list[str]:
        nonlocal removed
        out: list[str] = []
        for line in lines:
            row = _parse_row(line)
            if row is not None and row.job == job and (pid is None or row.pid == pid):
                removed += 1
                continue
            out.append(line)
        return out

    path = queue if queue is not None else QUEUE
    if path.is_file():
        _queue_edit(path, _drop)
    marker_path = preempt if preempt is not None else PREEMPT
    try:
        marker_path.unlink()
        marker_removed = True
    except OSError:
        marker_removed = False
    return removed, marker_removed


def queue_set_state(
    job: str,
    state: str,
    pid: int | None = None,
    queue: pathlib.Path | None = None,
) -> int:
    """Set ``job``'s row to ``state``, preserving ``(priority, seq)`` so a resume keeps its slot."""
    if state not in QUEUE_STATES:
        raise ValueError(f"unknown queue state {state!r}")
    changed = 0

    def _set(lines: list[str]) -> list[str]:
        nonlocal changed
        out: list[str] = []
        for line in lines:
            row = _parse_row(line)
            if row is None:
                out.append(line)  # unreadable line: keep it verbatim, never drop data
                continue
            if row.job == job and (pid is None or row.pid == pid) and row.state != state:
                out.append(_format_row(row._replace(state=state)))
                changed += 1
            else:
                out.append(line)
        return out

    path = queue if queue is not None else QUEUE
    if path.is_file():
        _queue_edit(path, _set)
    return changed


def pick(
    need: int, exclude: set[int], used: dict[int, int], procs: dict[int, list[int]] | None = None
) -> list[int] | None:
    procs = procs or {}
    free = [
        c
        for c in sorted(used)
        if c not in exclude and not procs.get(c) and used[c] <= FREE_HBM_MB
    ]
    return free[:need] if len(free) >= need else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", type=int, default=2)
    ap.add_argument("--wait-min", type=float, default=30.0)
    ap.add_argument("--poll-sec", type=float, default=20.0)
    ap.add_argument("--exclude", default="", help="comma separated card ids never to use")
    ap.add_argument("--free-hbm-mb", type=int, default=16384)
    ap.add_argument("--job", default="", help="fair-queue name; without it the waiter is lowest priority")
    ap.add_argument("--priority", type=int, default=1000, help="lower runs first among waiters")
    ap.add_argument(
        "--exclusive",
        action="store_true",
        help="own every card for the duration (latency probes that a neighbour would perturb)",
    )
    ap.add_argument(
        "--preempt-after",
        type=float,
        default=120.0,
        help="seconds the head waiter waits before asking a less urgent holder to yield",
    )
    ap.add_argument(
        "--no-preempt",
        action="store_true",
        help="never write the preemption marker (the waiter just keeps waiting)",
    )
    ap.add_argument(
        "--check-preempt",
        action="store_true",
        help="rc=2 when a more urgent waiter asked me to yield, else 0",
    )
    ap.add_argument(
        "--pause",
        action="store_true",
        help="mark --job paused: off the line, but its (priority, seq) slot is kept",
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help="put --job back on the line at its original slot",
    )
    ap.add_argument(
        "--release",
        action="store_true",
        help="drop --job's queue row(s) and delete the preemption marker",
    )
    ap.add_argument(
        "--lane-dir",
        default=None,
        help="directory holding lock/queue/preempt files (default $TILEINFER_LANE_DIR or /tmp)",
    )
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args(argv)
    if args.lane_dir:
        set_lane_dir(args.lane_dir)
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd

    # Cheap file-only subcommands, dispatched before the device path so a job script never
    # needs `npu-smi` (or a card) just to ask "should I yield?".
    if args.check_preempt:
        if not args.job:
            print("[lane] --check-preempt needs --job", file=sys.stderr, flush=True)
            return 3
        rc = check_preempt(args.priority)
        if rc == 2:
            print(json.dumps(_preempt_read() or {}, sort_keys=True), file=sys.stderr, flush=True)
        return rc
    if args.release:
        if not args.job:
            print("[lane] --release needs --job", file=sys.stderr, flush=True)
            return 3
        dropped, cleared = release(args.job)
        print(
            f"[lane] released {args.job!r}: dropped {dropped} queue row(s), "
            f"preempt marker {'removed' if cleared else 'absent'}",
            file=sys.stderr,
            flush=True,
        )
        return 0
    if args.pause or args.resume:
        if not args.job:
            print("[lane] --pause/--resume need --job", file=sys.stderr, flush=True)
            return 3
        state = "paused" if args.pause else "queued"
        changed = queue_set_state(args.job, state)
        known = any(r.job == args.job for r in _queue_read())
        print(
            f"[lane] {args.job!r} -> {state} ({changed} row(s) updated)",
            file=sys.stderr,
            flush=True,
        )
        return 0 if (changed or known) else 1

    if not cmd:
        ap.error("no command given")
    exclude = {int(x) for x in args.exclude.split(",") if x.strip()}

    global FREE_HBM_MB
    FREE_HBM_MB = args.free_hbm_mb

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    LOCK.touch(exist_ok=True)
    lock_fh = LOCK.open("r+")
    lock_fh.write("." * (MAX_CARD + 1))
    lock_fh.flush()

    # Per-card byte-range locks: byte i of the lock file stands for card i, so two
    # measurements can run at the same time as long as their card sets are disjoint.
    # `--exclusive` locks every byte, for experiments that must own the whole device
    # (e.g. latency probes that a neighbour's DMA would perturb).
    ALL_BYTES = range(0, MAX_CARD + 1)
    held: list[int] = []

    def _lock_bytes(indices) -> bool:
        try:
            for i in indices:
                fcntl.lockf(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, i, os.SEEK_SET)
                held.append(i)
        except OSError:
            for i in held:
                try:
                    fcntl.lockf(lock_fh, fcntl.LOCK_UN, 1, i, os.SEEK_SET)
                except OSError:
                    pass
            held.clear()
            return False
        return True

    def _unlock_bytes() -> None:
        for i in held:
            try:
                fcntl.lockf(lock_fh, fcntl.LOCK_UN, 1, i, os.SEEK_SET)
            except OSError:
                pass
        held.clear()

    _queued_at = time.time()
    _seq = _queue_join(args.job, args.priority) if args.job else 0
    if args.job:
        print(f"[lane] queued as {args.job!r} priority={args.priority} seq={_seq}", file=sys.stderr, flush=True)

    def _mark_state(state: str) -> None:
        """Bookkeeping for the queue: my own row only, matched by pid so names cannot collide."""
        if args.job:
            queue_set_state(args.job, state, pid=os.getpid())

    def try_lock() -> bool:
        """Claim the card set (or the whole device for --exclusive) without blocking."""
        # Fair queue: a waiter that is not at the head of the queue must not grab the
        # cards, otherwise the low-priority waiter that happens to poll first starves
        # the high-value experiment (this actually happened: four waiters, one 2-card
        # window, first-poll-wins).
        if args.job and not _queue_is_head(_seq):
            return False
        _unlock_bytes()
        ok = _lock_bytes(ALL_BYTES) if args.exclusive else _lock_bytes(sorted(chosen or []))
        if ok:
            _mark_state("running")  # the holder is the only `running` row; paused rows never are
            clear_preempt_claim(args.job)  # my claim is satisfied; it must not outlive this run
        return ok

    # The lock is taken only once a candidate window exists AND stays free after locking.
    # Taking it before the wait turns a 2-card waiter into a lane monopolist that can block
    # every other measurement for the whole --wait-min while using no device at all.
    deadline = time.time() + args.wait_min * 60
    chosen: list[int] | None = None
    _preempted: dict | None = None
    while True:
        used, procs = read_state()
        chosen = pick(args.cards, exclude, used, procs)
        stamp = time.strftime("%H:%M:%S")
        if chosen:
            if not try_lock():
                print(f"[lane {stamp}] window ready {chosen} but another holder owns {LOCK}", file=sys.stderr, flush=True)
                chosen = None
            else:
                # Re-read under the lock so the answer reflects the state we are about to use.
                again, again_procs = read_state()
                still = pick(args.cards, exclude, again, again_procs)
                if still:
                    chosen = still
                    print(f"[lane {stamp}] picked cards {chosen} (hbm used: {again}, procs: {again_procs})", flush=True)
                    break
                print(f"[lane {stamp}] cards changed while locking, releasing: {again}", file=sys.stderr, flush=True)
                _unlock_bytes()
                _mark_state("queued")
                chosen = None
        if args.job and not args.no_preempt:
            marker = maybe_preempt(
                args.job,
                args.priority,
                _seq,
                time.time() - _queued_at,
                args.preempt_after,
            )
            if marker is not None and marker != _preempted:
                print(
                    f"[lane {stamp}] preempt claim: {marker['by_job']!r} (priority "
                    f"{marker['by_priority']}) asked holder {marker['holder_job']!r} to yield; "
                    f"marker {PREEMPT}",
                    file=sys.stderr,
                    flush=True,
                )
                _preempted = marker
        if time.time() >= deadline:
            print(
                f"[lane {stamp}] no window: need {args.cards} cards with "
                f"<= {FREE_HBM_MB} MB, saw {used}",
                file=sys.stderr,
                flush=True,
            )
            if args.job:
                # Giving up: drop the claim I wrote, or a holder would yield for nobody.
                clear_preempt_claim(args.job)
            return 3
        print(f"[lane {stamp}] waiting; hbm used {used}, busy cards {sorted(procs)}", flush=True)
        time.sleep(args.poll_sec)

    # Re-read right before exec so the answer reflects the state we are about to use.
    again, again_procs = read_state()
    if any(again.get(c, 10**9) > FREE_HBM_MB or again_procs.get(c) for c in chosen):
        print(f"[lane] WARNING: cards {chosen} changed between check and exec: {again}", flush=True)

    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(c) for c in chosen)
    env["TILEINFER_LANE_CARDS"] = env["ASCEND_RT_VISIBLE_DEVICES"]
    print(f"[lane] ASCEND_RT_VISIBLE_DEVICES={env['ASCEND_RT_VISIBLE_DEVICES']}", flush=True)
    print(f"[lane] cmd: {' '.join(cmd)}", flush=True)

    t0 = time.time()
    rc = subprocess.run(cmd, env=env).returncode
    dur = time.time() - t0
    with LEDGER.open("a") as fh:
        fh.write(
            json.dumps(
                {
                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "cards": chosen,
                    "cmd": cmd,
                    "rc": rc,
                    "seconds": round(dur, 1),
                }
            )
            + "\n"
        )
    print(f"[lane] rc={rc} in {dur:.0f}s", flush=True)
    if args.job:
        _queue_leave(_seq)
        clear_preempt(args.job)  # my own claim or a stale one naming me; someone else's stays
    fcntl.flock(lock_fh, fcntl.LOCK_UN)
    return rc



if __name__ == "__main__":
    sys.exit(main())
