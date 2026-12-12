#!/usr/bin/env python3
"""Run one command and report the device processes' *main-thread* CPU use over its wall time.

Why: the root cause is a GIL-holding spin on the worker's main thread, and a GIL holder is
visible in CPU accounting even when no work is done.  ``py-spy`` is not installed on this host,
so the mechanism evidence for E2 is per-thread CPU: the worker's main thread should burn close
to one core for the whole run when it spins, and drop once it sleeps in ``poller.poll``.

Processes are taken from ``npu-smi``'s process table for the given cards (the lane guarantees
those cards are ours), so no process name matching is involved.  Thread CPU comes from
``/proc/<pid>/task/<tid>/stat`` fields 14/15 (utime/stime, 100 Hz).

    python tools/shm_nospin_cpu.py --cards 0,1 --label e1_c1_arm0 --stamp 20261210_1200 \
        -- .work/qwen4/venv/bin/python tools/bench_sweep.py ...

Writes ``<out>/cpu_<label>_<stamp>.json`` and prints one line.  The wrapped command's exit code
is returned unchanged; a failure to sample is reported as ``cores: null`` and never fails the
run (a CPU sample is evidence, not a gate).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

# /proc/<pid>/stat: fields 1-2 are pid/comm, so field 3 (state) is index 0 after the comm.
# utime is field 14 -> index 11, stime field 15 -> index 12.
FIELD_UTIME, FIELD_STIME = 11, 12
CLOCK = 100.0  # USER_HZ on Linux


def device_pids(cards: set[int]) -> list[int]:
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=False).stdout
    pids: list[int] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 4:
            continue
        card, pid = parts[1], parts[2]
        if card.isdigit() and pid.isdigit() and int(card) in cards:
            pids.append(int(pid))
    return sorted(set(pids))


def ctxt_switches(pid: int) -> tuple[int, int] | None:
    """(voluntary, involuntary) context switches of the main thread.

    This is the py-spy substitute: a thread spinning in a ``sched_yield`` loop makes almost no
    voluntary switches (it never gives up the CPU), while the same thread blocking in
    ``poller.poll`` makes one per wait.  CPU time alone cannot tell "busy" from "spinning".
    """
    try:
        with open(f"/proc/{pid}/task/{pid}/status") as fh:
            got = {}
            for line in fh:
                if line.startswith(("voluntary_ctxt_switches", "nonvoluntary_ctxt_switches")):
                    key, _, value = line.partition(":")
                    got[key] = int(value.strip())
        return got.get("voluntary_ctxt_switches", 0), got.get("nonvoluntary_ctxt_switches", 0)
    except Exception:  # noqa: BLE001
        return None


def main_thread_cpu(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/task/{pid}/stat") as fh:
            # The comm field may contain spaces/parentheses; everything after the last ')' is
            # positional, so split there instead of on whitespace.
            text = fh.read()
        rest = text[text.rindex(")") + 2 :].split()
        return (int(rest[FIELD_UTIME]) + int(rest[FIELD_STIME])) / CLOCK
    except Exception:  # noqa: BLE001 - a process that exited is not a failed measurement
        return None


def snapshot(cards: set[int]) -> dict[int, float]:
    return {pid: cpu for pid in device_pids(cards) if (cpu := main_thread_cpu(pid)) is not None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--out", default=".work/qwen4/design/raw/shm_nospin")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("no command given")
    cards = {int(c) for c in args.cards.split(",") if c.strip()}

    before = snapshot(cards)
    sw_before = {p: ctxt_switches(p) for p in before}
    load_before = open("/proc/loadavg").read().split()[0]
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    wall = time.time() - t0
    after = snapshot(cards)
    sw_after = {p: ctxt_switches(p) for p in before}
    load_after = open("/proc/loadavg").read().split()[0]

    shared = sorted(set(before) & set(after))
    used = sum(after[p] - before[p] for p in shared)
    per_pid = {str(p): round(after[p] - before[p], 3) for p in shared}
    record = {
        "label": args.label,
        "stamp": args.stamp,
        "cards": sorted(cards),
        "wall_s": round(wall, 3),
        "pids": shared,
        "cores": round(used / wall, 3) if wall > 0 and shared else None,
        "per_pid_s": per_pid,
        "voluntary_switches": {
            str(p): (None if sw_before.get(p) is None or sw_after.get(p) is None
                     else sw_after[p][0] - sw_before[p][0])
            for p in before
        },
        "loadavg_before": load_before,
        "loadavg_after": load_after,
        "rc": rc,
    }
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"cpu_{args.label}_{args.stamp}.json")
    with open(path, "w") as fh:
        json.dump(record, fh, indent=1)
    print(f"[cpu] {args.label}: main-thread {record['cores']} cores over {wall:.1f}s "
          f"({len(shared)} device pids, loadavg {load_before}->{load_after}) -> {path}",
          flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
