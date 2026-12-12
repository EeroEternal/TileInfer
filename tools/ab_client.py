"""Fixed-load client shared by the device A/Bs (step-prep B2, dual-stream D2b, R77 toggle).

Measures the decode step time from the client side at a configurable concurrency (default 8):
every token in a streamed completion is separated by exactly one engine step, so the median
inter-token interval is the step wall time as seen by the client.  It is deliberately
independent of ``vllm bench serve`` so the two arms share one client, one prompt, one arrival
pattern.

``--concurrency N`` (default 8, unchanged)
    Requests in flight.  ``--concurrency 1`` is the regime this repository's 1 ms-scale
    judgements use: high-concurrency end-to-end noise on this host is several milliseconds (the
    round that requested this flag measured a 0.73-3.28 ms spread; ``docs/perf_design_contract.md:223``
    records the same host drifting 12.515 -> 15.655 ms between arms), far above the effects being
    measured, while one request in flight removes the queueing term from the step time.  The
    default stays 8 so every existing caller and every JSONL already on disk keeps its meaning.

Two modes
---------
``--out <file>`` (default, one arm per process)
    One burst of ``--prompts`` requests, one JSON summary.  This is what
    ``tools/run_b2_step_prep.sh`` uses; its output fields are unchanged.

``--blocks N --block-s S --control <path> --jsonl <file>`` (R77 runtime toggle)
    Keep the same load running **continuously** while an external driver flips ``<path>``
    between ``on`` and ``off`` every ``S`` seconds, and summarise every block separately (one
    JSON object per line).  This exists because the arm-level A/B restarts the service between
    arms (about 3.5 minutes), and the host drifts by ~1 ms over that gap -- the same base code
    measured 12.515 and 15.655 ms eight minutes apart.  At sigma ~1 ms and a 900 us target, five
    paired arms have power 0.25, so a real win is called INCONCLUSIVE most of the time.  Two
    blocks of the *same* process twenty seconds apart share their host state, so the paired
    difference keeps only the within-process noise (~50 us).

    A request belongs to the block its **start** fell into, and only requests that started after
    the block's ``--settle-s`` and finished before its end are counted: a request that straddles
    a control-file flip would otherwise mix the two arms inside one number.  Each block also
    samples ``/proc/loadavg`` once a second (the judge's load-match gate) and reads the control
    file at the block's start *and* midpoint; if the two differ the block is recorded as
    ``state: unknown`` and the judge excludes it instead of guessing which arm it measured.

    ``--seam <name>`` (repeatable or comma separated, default ``step.prep.qsa``) names the seams
    whose control files are read.  The **first** seam owns ``--control`` (today's path) and every
    further seam gets ``<control>.<seam with dots as underscores>``, the same derivation
    ``tileinfer/bridge/qwen4_step_prep.py:99-100`` uses for its env vars (see
    ``tools/ab_flags.py``).  A block is attributed to an arm only when every seam's file agrees
    at the block start and again at its midpoint; a disagreement is ``unknown``, never a guess.
    With the default single seam the JSONL rows carry exactly the fields they always did.

    The client never writes the control file (the driver owns that): it only reports what it
    saw, so the recorded arm cannot disagree with the arm the engine actually ran.  It touches
    ``--ready-file`` at the first block's start; the driver uses that instant to schedule its
    flips just ahead of each block boundary instead of guessing the client's start-up latency.

    ``tools/run_toggle_ab.sh`` is the driver; ``tools/ab_analyze.py --toggle-blocks`` judges.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time

import urllib.request

try:  # imported as ``tools.ab_client`` (tests, other tools)
    from . import ab_flags
except ImportError:  # executed as ``python tools/ab_client.py``: tools/ is sys.path[0]
    import ab_flags  # type: ignore[no-redef]

PROMPT_TOKENS = 4096      # ISL, same as the history (c=8 / n=32 / ISL4096 / OSL128)
OUT_TOKENS = 128
CONCURRENCY = ab_flags.DEFAULT_CONCURRENCY
PROMPTS = 24

# A deterministic filler; the content does not matter, only the token count.  ~4 chars/token
# for English text, so 16 KiB of text lands close to 4096 tokens and is then trimmed by the
# server's own tokenizer -- every arm gets the identical prompt, which is what the A/B needs.
FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures the "
    "inter-token interval of a decode step on an accelerator. "
)


def make_prompt() -> str:
    reps = (PROMPT_TOKENS * 4) // len(FILLER) + 1
    return (FILLER * reps)[: PROMPT_TOKENS * 4]


def post_json(url: str, payload: dict):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(req, timeout=600)


def stream_once(base: str, model: str, prompt: str, sink: list, idx: int) -> None:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": OUT_TOKENS,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }
    ts = []
    with post_json(base + "/v1/completions", payload) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if chunk.get("choices") and chunk["choices"][0].get("text") is not None:
                ts.append(time.perf_counter())
    sink[idx] = ts


def _gap_stats(ts: list[float]) -> tuple[float | None, list[float]]:
    """Per-request median gap (ms) and its gaps, dropping the prefill/first-token boundary."""
    if not ts or len(ts) < 8:
        return None, []
    d = [b - a for a, b in zip(ts[2:-1], ts[3:])]
    return statistics.median(d) * 1000.0, [x * 1000.0 for x in d]


def _concurrency(args) -> int:
    """The requested in-flight count; a bad value is a hard error, never a silent fallback."""
    raw = getattr(args, "concurrency", None)
    value = CONCURRENCY if raw is None else int(raw)
    if value < 1:
        raise SystemExit(f"--concurrency must be a positive integer, got {value}")
    return value


def _positive_int_arg(value: str) -> int:
    """argparse wrapper: keep the actionable message instead of argparse's 'invalid type'."""
    try:
        return ab_flags.positive_int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


# --------------------------------------------------------------------------------------------
# single-arm mode (unchanged contract: run_b2_step_prep.sh reads these fields)
# --------------------------------------------------------------------------------------------

def run_single(args, model: str, prompt: str) -> int:
    base = f"http://127.0.0.1:{args.port}"
    concurrency = _concurrency(args)
    prompts = max(1, int(args.prompts))
    sink: list = [None] * prompts
    threads = []
    t0 = time.perf_counter()
    for i in range(prompts):
        th = threading.Thread(target=stream_once, args=(base, model, prompt, sink, i))
        th.start()
        threads.append(th)
        # Ramp to the target concurrency, then keep it saturated by replacing each finished
        # request; a burst of 24 would measure a cold KV cache instead of steady state.
        while sum(1 for t in threads if t.is_alive()) >= concurrency:
            time.sleep(0.01)
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0

    # Drop the first two intervals of each request: they contain the prefill/first-token
    # boundary and the tail of the ramp.
    gaps, per_req = [], []
    for ts in sink:
        med, d = _gap_stats(ts)
        if med is None:
            continue
        per_req.append(med)
        gaps.extend(d)

    out = {
        "per_req_ms": [round(x, 3) for x in per_req],
        "req_tokens": [len(t) for t in sink if t],
        "requests_ok": len(per_req),
        "wall_s": wall,
        "gaps": len(gaps),
        "tpot_p50_ms": statistics.median(gaps) if gaps else None,
        "tpot_mean_ms": statistics.fmean(gaps) if gaps else None,
        "per_req_p50_ms": statistics.median(per_req) if per_req else None,
        "per_req_p10_ms": sorted(per_req)[max(0, len(per_req) // 10)] if per_req else None,
        "per_req_p90_ms": sorted(per_req)[min(len(per_req) - 1, (len(per_req) * 9) // 10)]
        if per_req
        else None,
        "tokens": sum(len(t) for t in sink if t),
    }
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out))
    return 0


# --------------------------------------------------------------------------------------------
# block mode (R77 runtime toggle)
# --------------------------------------------------------------------------------------------

def _read_load() -> float:
    """Current 1-minute loadavg, or NaN when unreadable (the judge fails closed on missing)."""
    try:
        with open("/proc/loadavg", "r", encoding="utf-8") as fh:
            return float(fh.read().split()[0])
    except (OSError, ValueError, IndexError):
        return float("nan")


def _read_control(path: str) -> str:
    """The state the driver has written: on / off / unknown (never raises, never guesses)."""
    try:
        with open(path, "r", encoding="utf-8") as fh:
            body = fh.read().strip().lower()
    except (OSError, UnicodeError):
        return "unknown"
    if body in ("1", "on"):
        return "on"
    if body in ("0", "off"):
        return "off"
    return "unknown"


def read_seam_states(controls: dict[str, str]) -> dict[str, str]:
    """Read every seam's control file, in ``--seam`` order (the order lands in the JSONL)."""
    return {seam: _read_control(path) for seam, path in controls.items()}


def common_state(states: dict[str, str]) -> str:
    """One arm only when every seam's file agrees; disagreement is ``unknown``, never a guess.

    A run that flips one seam and not the other is not an A/B of "both seams on vs both off",
    so it must be excluded rather than attributed to one of the two arms.
    """
    values = set(states.values())
    return next(iter(values)) if len(values) == 1 else "unknown"


def run_blocks(args, model: str, prompt: str) -> int:
    base = f"http://127.0.0.1:{args.port}"
    concurrency = _concurrency(args)
    seams = ab_flags.normalize_seams(getattr(args, "seams", None))
    controls = ab_flags.control_paths(args.control, seams)
    multi_seam = len(seams) > 1
    results: list[dict] = []
    lock = threading.Lock()
    stop = threading.Event()

    def worker() -> None:
        while not stop.is_set():
            box: list = [None]
            t0 = time.perf_counter()
            error = None
            try:
                stream_once(base, model, prompt, box, 0)
            except Exception as exc:  # noqa: BLE001 - one failed request must not end a block
                error = f"{type(exc).__name__}: {exc}"
            t1 = time.perf_counter()
            ts = box[0] or []
            med, gaps = _gap_stats(ts)
            if med is None and error is None:
                error = f"short stream: {len(ts)} tokens"
            record = {"t0": t0, "t1": t1, "error": error,
                      "per_req_ms": med, "gaps_ms": gaps}
            with lock:
                results.append(record)
            if error is not None:
                time.sleep(0.5)          # do not hammer a server that is starting/stopping

    threads = [threading.Thread(target=worker, daemon=True, name=f"ab-block-{i}")
               for i in range(concurrency)]
    for th in threads:
        th.start()

    block_s = float(args.block_s)
    settle_s = max(0.0, float(args.settle_s))
    if block_s <= 0:
        raise SystemExit(f"--block-s must be positive, got {block_s}")
    if settle_s >= block_s:
        raise SystemExit(f"--settle-s {settle_s} must be smaller than --block-s {block_s}")
    blocks: list[dict] = []
    t0 = time.perf_counter()
    # Handshake for the driver: block 0 starts *now*, so the driver can schedule its control
    # flips relative to this instant instead of relative to its own spawn time (a client that
    # took a second longer to import would otherwise shift every block by that second).
    if args.ready_file:
        try:
            with open(args.ready_file, "w") as fh:
                fh.write(f"{t0:.9f}\n")
        except OSError:
            pass
    try:
        for k in range(int(args.blocks)):
            start = t0 + k * block_s
            while True:
                now = time.perf_counter()
                if now >= start:
                    break
                time.sleep(min(0.05, start - now))
            end = start + block_s
            seam_states = read_seam_states(controls)
            state = common_state(seam_states)
            mid_states = seam_states
            mid_state = state
            mid_done = False
            mid_at = start + block_s / 2.0
            loads: list[float] = []
            while True:
                now = time.perf_counter()
                if now >= end:
                    break
                if not mid_done and now >= mid_at:
                    mid_states = read_seam_states(controls)
                    mid_state = common_state(mid_states)
                    mid_done = True
                load = _read_load()
                if load == load:                     # NaN-safe: a missing sample is not a zero
                    loads.append(load)
                time.sleep(min(1.0, max(0.0, end - now)))
            blocks.append({"block_idx": k, "state": state, "state_mid": mid_state,
                           "control": str(args.control), "t_start": start, "t_end": end,
                           "seam_states": seam_states, "seam_states_mid": mid_states,
                           "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "loads": loads})
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=180)

    with lock:
        snapshot = list(results)

    rows: list[dict] = []
    for b in blocks:
        lo = b["t_start"] + settle_s
        hi = b["t_end"]
        per_req: list[float] = []
        gaps: list[float] = []
        seen = 0
        failed = 0
        for r in snapshot:
            if not (b["t_start"] <= r["t0"] < b["t_end"]):
                continue
            seen += 1
            if r["error"] is not None:
                failed += 1
            if r["per_req_ms"] is None:
                continue
            # Both conditions matter: after `lo` the control file has been in this state for
            # `settle_s`, and `r["t1"] <= hi` keeps a request from straddling the next flip.
            if r["t0"] >= lo and r["t1"] <= hi:
                per_req.append(r["per_req_ms"])
                gaps.extend(r["gaps_ms"])
        loads = b["loads"]
        mean_load = sum(loads) / len(loads) if loads else None
        row = {
            "block_idx": b["block_idx"],
            # A block whose control file changed between start and midpoint is *not* assigned to
            # either arm: "unknown" makes the judge exclude it (no evidence is not evidence).
            "state": b["state"] if b["state"] == b["state_mid"] else "unknown",
            "state_start": b["state"],
            "state_mid": b["state_mid"],
            "ts": b["ts"],
            "block_s": round(hi - b["t_start"], 3),
            "settle_s": settle_s,
            "control": b["control"],
            "per_req_p50_ms": statistics.median(per_req) if per_req else None,
            "per_req_p10_ms": sorted(per_req)[max(0, len(per_req) // 10)] if per_req else None,
            "per_req_p90_ms": sorted(per_req)[min(len(per_req) - 1, (len(per_req) * 9) // 10)]
            if per_req
            else None,
            "tpot_p50_ms": statistics.median(gaps) if gaps else None,
            "requests_ok": len(per_req),
            "requests_seen": seen,
            "requests_failed": failed,
            "gaps": len(gaps),
            "load": None if mean_load is None else round(mean_load, 3),
            "mean_load": None if mean_load is None else round(mean_load, 3),
            "max_load": None if not loads else round(max(loads), 3),
        }
        if multi_seam:
            # Extra fields only in a multi-seam run: a default run's rows keep exactly the
            # fields ab_analyze.py has been reading, so old and new JSONL stay comparable.
            row["seams"] = list(seams)
            row["controls"] = controls
            row["seam_states"] = b["seam_states"]
            row["seam_states_mid"] = b["seam_states_mid"]
        rows.append(row)
        with open(args.jsonl, "a") as fh:          # append-only: a rerun never eats history
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    summary = {
        "jsonl": args.jsonl,
        "blocks": len(rows),
        "block_s": block_s,
        "settle_s": settle_s,
        "control": str(args.control),
        "seams": list(seams),
        "concurrency": concurrency,
        "states": [r["state"] for r in rows],
        "requests_ok": [r["requests_ok"] for r in rows],
    }
    print(json.dumps(summary))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18300)
    ap.add_argument("--out", default=None, help="single-arm JSON summary (default mode)")
    ap.add_argument("--prompts", type=int, default=PROMPTS,
                    help="requests in single-arm mode (default 24; use a small number to warm up)")
    ap.add_argument("--blocks", type=int, default=0,
                    help="R77 runtime-toggle mode: number of measurement blocks")
    ap.add_argument("--block-s", type=float, default=20.0, help="seconds per block")
    ap.add_argument("--settle-s", type=float, default=2.0,
                    help="seconds after a control flip before requests count for the block")
    ap.add_argument("--control", default=None, help="control file the driver flips (on/off)")
    ap.add_argument("--jsonl", default=None, help="one JSON object per block, appended")
    ap.add_argument("--ready-file", default=None,
                    help="block mode: touched at the first block's start so the driver can "
                         "align its control flips")
    ap.add_argument("--concurrency", type=_positive_int_arg, default=CONCURRENCY,
                    help=f"requests in flight (default {CONCURRENCY}; c=1 is the low-noise "
                         "regime, see the module docstring)")
    ap.add_argument("--seam", action="append", default=None, metavar="NAME",
                    help="runtime-toggle seam whose control file is read (repeatable or comma "
                         f"separated; default {ab_flags.DEFAULT_SEAM})")
    args = ap.parse_args()
    try:
        args.seams = ab_flags.normalize_seams(args.seam)
    except ValueError as exc:
        ap.error(str(exc))

    base = f"http://127.0.0.1:{args.port}"
    model = json.load(urllib.request.urlopen(base + "/v1/models", timeout=30))["data"][0]["id"]
    prompt = make_prompt()

    if args.blocks > 0:
        if not args.control or not args.jsonl:
            ap.error("--blocks needs --control <path> and --jsonl <path>")
        return run_blocks(args, model, prompt)
    if not args.out:
        ap.error("--out is required without --blocks")
    return run_single(args, model, prompt)


if __name__ == "__main__":
    sys.exit(main())
