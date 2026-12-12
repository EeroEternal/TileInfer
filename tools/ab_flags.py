"""Seams, control-file naming and client command construction for the runtime-toggle A/B.

Why this module exists
----------------------
``tools/run_toggle_ab.sh`` used to spell both ``tools/ab_client.py`` invocations inline, so
"the default run is still the run we have been using" could only be checked by reading the
shell.  The commands are now built here and the driver executes exactly this argv, which makes
the default command line an ordinary unit test (``tests/test_ab_client_flags.py``).  The flag and
command helpers are pure (no clock, no network, no environment read); the atomic control-file
writer and the block-scheduled flip loop are the only I/O, and the tests exercise both.

Control-file convention (read from the implementation, not invented)
-------------------------------------------------------------------
``tileinfer/bridge/qwen4_step_prep.py:99-100`` ties the runtime toggle to the seam's env prefix:
``TILEINFER_STEP_PREP_QSA_CONTROL`` / ``TILEINFER_STEP_PREP_QSA_POLL_EVERY``, i.e. the seam name
``step.prep.qsa`` -> ``TILEINFER_`` + upper-case with ``.`` -> ``_``.  The second seam follows
the same rule in ``docs/design/qwen4_meta_fuse.md:417-422``: seam ``qwen4.meta_fuse`` ->
``TILEINFER_QWEN4_META_FUSE_CONTROL`` / ``..._POLL_EVERY`` / ``..._MANIFEST``.  The install,
control and poll switches are therefore mechanical.  The *manifest* switch is not: it is named
per bridge module, and ``qwen4_step_prep`` calls it ``TILEINFER_STEP_PREP_MANIFEST`` without the
``_QSA`` (``qwen4_step_prep.py:89,95``), so that one name is pinned in an override table rather
than derived (see ``_MANIFEST_ENV_OVERRIDES``).

The *file* is the driver's: the first seam keeps today's ``<base>`` path (``...toggle_<ts>.control``)
and every further seam gets ``<base>.<slug>``, so two seams are flipped independently and a
default run writes exactly the one file it wrote before.

The client never writes a control file -- the driver owns that, so the recorded arm cannot
disagree with the arm the engine polled -- but the same writer is used by the driver for every
seam, which is what the multi-seam test exercises.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import time

#: The seam that exists today; a run with no ``--seam`` is byte-for-byte the old run.
DEFAULT_SEAM = "step.prep.qsa"
#: ``tools/ab_client.py``'s own default, repeated here only so the driver can report the
#: effective value in the pre-registration meta without importing the client.
DEFAULT_CONCURRENCY = 8
#: The driver writes the first flip this far *before* the client's first block boundary.
FLIP_FIRST_MARGIN_S = 0.25
#: ... but never earlier than this (a short block must not make the flip land before block 0).
FLIP_MIN_FIRST_SLEEP_S = 0.5

_SEAM_RE = re.compile(r"^[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*$")

#: Alternative spellings that must resolve to the canonical seam name.
#:
#: ``docs/design/qwen4_meta_fuse.md:481`` names the switch ``SEAM=meta_fuse``, while the env vars
#: it defines are ``TILEINFER_QWEN4_META_FUSE_*`` (``:417-422``).  Accepting only the short form
#: would derive ``TILEINFER_META_FUSE_CONTROL``, arm nothing, and produce a clean-looking null
#: result -- the one failure mode this device exists to avoid.  So both spellings resolve to
#: ``qwen4.meta_fuse`` and the canonical name is what the JSONL records.
_SEAM_ALIASES = {"meta_fuse": "qwen4.meta_fuse"}

#: Env vars that do **not** follow the mechanical ``<prefix>_<SUFFIX>`` rule.
#:
#: ``qwen4_step_prep`` names its manifest switches ``TILEINFER_STEP_PREP_MANIFEST`` /
#: ``..._MANIFEST_EVERY`` (``tileinfer/bridge/qwen4_step_prep.py:89,95``) -- no ``_QSA`` -- because
#: the manifest is per bridge module, not per seam.  The meta-fuse design keeps the seam prefix
#: (``docs/design/qwen4_meta_fuse.md:421``), so this exception is exactly the one real seam; a new
#: seam that renames its manifest switch adds itself here, and the mechanical default is used
#: otherwise.  Guessing ``..._QSA_MANIFEST`` would silently arm nothing and the run would look
#: like a null result instead of a broken instrument.
_MANIFEST_ENV_OVERRIDES = {"step.prep.qsa": "TILEINFER_STEP_PREP_MANIFEST"}
_MANIFEST_EVERY_ENV_OVERRIDES = {"step.prep.qsa": "TILEINFER_STEP_PREP_MANIFEST_EVERY"}


# --------------------------------------------------------------------------------------------
# seams -> env vars
# --------------------------------------------------------------------------------------------

def positive_int(value: object) -> int:
    """argparse type: a strictly positive integer, with a message a reader can act on."""
    try:
        number = int(str(value).strip())
    except (TypeError, ValueError):
        raise ValueError(f"expected a positive integer, got {value!r}") from None
    if number < 1:
        raise ValueError(f"expected a positive integer (>= 1), got {number}")
    return number


def validate_seam(name: object) -> str:
    """Reject anything that is not a lower-case dotted seam name.

    The name becomes an environment variable (``TILEINFER_<NAME>_CONTROL``), so a typo that is
    silently accepted would arm nothing and the run would measure the default path twice.  A
    hard error at the flag is the only failure mode that cannot be mistaken for a null result.
    """
    text = str(name).strip()
    if not _SEAM_RE.match(text):
        raise ValueError(
            f"invalid seam name {text!r}: expected a lower-case dotted name such as "
            f"{DEFAULT_SEAM!r} or 'qwen4.meta_fuse'"
        )
    return text


def normalize_seams(values: object = None, default: str = DEFAULT_SEAM) -> list[str]:
    """Flatten ``--seam a --seam b`` and ``--seam a,b`` into one ordered, deduplicated list.

    Names are canonicalised through ``_SEAM_ALIASES``, so ``meta_fuse`` and ``qwen4.meta_fuse``
    are one seam and cannot produce two control files for the same toggle.
    """
    if isinstance(values, str):
        values = [values]
    out: list[str] = []
    for value in values or ():  # type: ignore[union-attr]
        for part in str(value).split(","):
            part = part.strip()
            if not part:
                continue
            seam = canonical_seam(part)
            if seam not in out:
                out.append(seam)
    return out or [default]


def canonical_seam(name: object) -> str:
    """Validate a seam name and resolve the documented aliases to the canonical spelling."""
    seam = validate_seam(name)
    return _SEAM_ALIASES.get(seam, seam)


def env_prefix(seam: str) -> str:
    """``step.prep.qsa`` -> ``TILEINFER_STEP_PREP_QSA`` (the prefix the bridge reads)."""
    return "TILEINFER_" + canonical_seam(seam).replace(".", "_").upper()


def install_env(seam: str) -> str:
    return env_prefix(seam)


def control_env(seam: str) -> str:
    return env_prefix(seam) + "_CONTROL"


def poll_env(seam: str) -> str:
    return env_prefix(seam) + "_POLL_EVERY"


def manifest_env(seam: str) -> str:
    seam = canonical_seam(seam)
    return _MANIFEST_ENV_OVERRIDES.get(seam, env_prefix(seam) + "_MANIFEST")


def manifest_every_env(seam: str) -> str:
    seam = canonical_seam(seam)
    return _MANIFEST_EVERY_ENV_OVERRIDES.get(seam, env_prefix(seam) + "_MANIFEST_EVERY")


def seam_slug(seam: str) -> str:
    return canonical_seam(seam).replace(".", "_")


def control_path(base: str, seam: str, seams: list[str] | None = None) -> str:
    """The control file one seam owns: the first seam keeps ``base``, the rest are suffixed."""
    ordered = normalize_seams(seams)
    seam = canonical_seam(seam)
    if ordered[0] == seam:
        return base
    return f"{base}.{seam_slug(seam)}"


def control_paths(base: str, seams: object) -> dict[str, str]:
    """Ordered ``seam -> path``; insertion order is the ``--seam`` order (it lands in the JSONL)."""
    ordered = normalize_seams(seams)
    return {seam: control_path(base, seam, ordered) for seam in ordered}


def seam_env_pairs(base: str, seams: object, poll_every: object = 16,
                   manifest: str = "1", manifest_every: object = 100,
                   install: str = "1") -> list[str]:
    """The ``VAR=value`` list the driver hands to ``env`` before starting the service.

    The default single seam produces exactly the five variables the driver has always set:
    install switch, control path, poll period, manifest switch, manifest period.
    """
    ordered = normalize_seams(seams)
    paths = control_paths(base, ordered)
    pairs: list[str] = []
    for seam in ordered:
        pairs.extend([
            f"{install_env(seam)}={install}",
            f"{control_env(seam)}={paths[seam]}",
            f"{poll_env(seam)}={poll_every}",
            f"{manifest_env(seam)}={manifest}",
            f"{manifest_every_env(seam)}={manifest_every}",
        ])
    return pairs


# --------------------------------------------------------------------------------------------
# command construction (the default argv is pinned by a test)
# --------------------------------------------------------------------------------------------

def client_argv(*, port: object, blocks: object, block_s: object, settle_s: object,
                control: str, jsonl: str, ready_file: str,
                concurrency: object = None, seams: object = None) -> list[str]:
    """The block-mode command the driver runs.

    With no ``concurrency`` and no ``seams`` this is exactly the command the driver passed
    before the flags existed -- the extra flags are appended only when the caller asked for
    them, never with their defaults.  That is what keeps a default run's JSONL field-for-field
    comparable with the runs already on disk.
    """
    argv = [
        "--port", str(port),
        "--blocks", str(blocks),
        "--block-s", str(block_s),
        "--settle-s", str(settle_s),
        "--control", control,
        "--jsonl", jsonl,
        "--ready-file", ready_file,
    ]
    if concurrency is not None:
        argv.extend(["--concurrency", str(concurrency)])
    if seams is not None:
        for seam in normalize_seams(seams):
            argv.extend(["--seam", seam])
    return argv


def warmup_argv(*, port: object, prompts: object, out: str,
                concurrency: object = None) -> list[str]:
    """The warm-up command; unchanged unless a concurrency was asked for explicitly."""
    argv = ["--port", str(port), "--prompts", str(prompts), "--out", out]
    if concurrency is not None:
        argv.extend(["--concurrency", str(concurrency)])
    return argv


# --------------------------------------------------------------------------------------------
# control-file flipping (driver side; atomic, one file per seam)
# --------------------------------------------------------------------------------------------

def write_control(path: str, state: str) -> None:
    """Atomic ``tmp`` + ``replace``: a poll must never observe a truncated file."""
    body = str(state).strip().lower()
    if body not in ("on", "off", "1", "0"):
        raise ValueError(f"control state must be on/off/1/0, got {state!r}")
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(body + "\n")
    os.replace(tmp, path)


def write_controls(base: str, seams: object, state: str) -> dict[str, str]:
    """Write ``state`` to every seam's own file and return the paths written."""
    paths = control_paths(base, seams)
    for path in paths.values():
        write_control(path, state)
    return paths


def flip_schedule(blocks: int) -> list[tuple[int, str]]:
    """``[(block, state)]`` the driver writes after the initial ``on``.

    Block 0 is the initial ``on`` block; block 1 flips to ``off`` and every later block
    alternates, which is exactly the loop the shell used before this was extracted.
    """
    schedule: list[tuple[int, str]] = []
    for k in range(1, int(blocks)):
        schedule.append((k, "off" if k % 2 == 1 else "on"))
    return schedule


def _append_flip_log(path: str | None, block: int, state: str, stamp: str | None = None) -> None:
    if not path:
        return
    line = f"{stamp or time.strftime('%H:%M:%S')} block={block} state={state}\n"
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(line)


def run_flips(base: str, seams: object, blocks: int, block_s: float,
              flips_log: str | None = None, *, sleeper=time.sleep) -> int:
    """Flip every seam's control file on the block schedule; return the number of flips.

    Runs as one background process (the shell used to sleep and ``printf`` in a subshell): the
    sleep/schedule is identical, and a process per flip would add tens of milliseconds of
    start-up to every boundary, which the 250 ms pre-boundary margin does not have to spare.
    """
    schedule = flip_schedule(blocks)
    if not schedule:
        return 0
    paths = control_paths(base, seams)
    sleeper(max(FLIP_MIN_FIRST_SLEEP_S, float(block_s) - FLIP_FIRST_MARGIN_S))
    for index, (block, state) in enumerate(schedule):
        # Every seam is written for the same arm; each writes its own file, so a later run that
        # flips one seam alone cannot be confused by the other seam's file having moved too.
        for path in paths.values():
            write_control(path, state)
        _append_flip_log(flips_log, block, state)
        if index + 1 < len(schedule):
            sleeper(float(block_s))
    return len(schedule)


# --------------------------------------------------------------------------------------------
# CLI used by tools/run_toggle_ab.sh (the driver must not re-implement any of this)
# --------------------------------------------------------------------------------------------

def _tokens(argv: list[str]) -> None:
    if argv:
        sys.stdout.write("\n".join(argv) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("seams", help="normalise --seam/SEAMS into one comma-separated list")
    p.add_argument("--seam", action="append", default=[])
    p.add_argument("--seams", default="")

    p = sub.add_parser("env-pairs", help="VAR=value lines for the service environment")
    p.add_argument("--control", required=True)
    p.add_argument("--seams", required=True)
    p.add_argument("--poll-every", default="16")
    p.add_argument("--manifest", default="1")
    p.add_argument("--manifest-every", default="100")

    p = sub.add_parser("client-argv", help="the block-mode ab_client command, one arg per line")
    p.add_argument("--port", default="18300")
    p.add_argument("--blocks", required=True)
    p.add_argument("--block-s", default="20")
    p.add_argument("--settle-s", default="2")
    p.add_argument("--control", required=True)
    p.add_argument("--jsonl", required=True)
    p.add_argument("--ready-file", required=True)
    p.add_argument("--concurrency", default=None)
    p.add_argument("--seam", action="append", default=None)

    p = sub.add_parser("warmup-argv", help="the warm-up ab_client command, one arg per line")
    p.add_argument("--port", default="18300")
    p.add_argument("--prompts", default="4")
    p.add_argument("--out", required=True)
    p.add_argument("--concurrency", default=None)

    p = sub.add_parser("write-state", help="write on/off to every seam's control file")
    p.add_argument("--state", required=True)
    p.add_argument("--control", required=True)
    p.add_argument("--seams", required=True)

    p = sub.add_parser("flip", help="background flip loop for every seam")
    p.add_argument("--control", required=True)
    p.add_argument("--seams", required=True)
    p.add_argument("--blocks", type=int, required=True)
    p.add_argument("--block-s", type=float, required=True)
    p.add_argument("--flips-log", default=None)

    args = ap.parse_args(argv)

    try:
        if args.command == "seams":
            print(",".join(normalize_seams(args.seam + [args.seams])))
            return 0
        if args.command == "env-pairs":
            _tokens(seam_env_pairs(args.control, args.seams, args.poll_every,
                                   args.manifest, args.manifest_every))
            return 0
        if args.command == "client-argv":
            _tokens(client_argv(
                port=args.port, blocks=args.blocks, block_s=args.block_s,
                settle_s=args.settle_s, control=args.control, jsonl=args.jsonl,
                ready_file=args.ready_file, concurrency=args.concurrency, seams=args.seam,
            ))
            return 0
        if args.command == "warmup-argv":
            _tokens(warmup_argv(port=args.port, prompts=args.prompts, out=args.out,
                                concurrency=args.concurrency))
            return 0
        if args.command == "write-state":
            write_controls(args.control, args.seams, args.state)
            return 0
        if args.command == "flip":
            return run_flips(args.control, args.seams, args.blocks, args.block_s, args.flips_log)
    except ValueError as exc:
        # A seam name, concurrency or control state that cannot be honoured must fail loudly:
        # a driver that armed nothing would otherwise look exactly like a null result.
        ap.error(str(exc))
    ap.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
