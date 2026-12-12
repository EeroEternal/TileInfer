#!/usr/bin/env python3
"""Qwen4-35B-A3B MTP speculative-decoding trial: TPOT gain + bitwise greedy identity.

Why this tool exists
--------------------
The claim under test is *not* "MTP is a new quantisation".  With ``temperature=0`` the
verifier either accepts the draft token or replaces it with the target model's argmax, so a
correct speculative implementation cannot change the greedy sequence.  The admission gate is
therefore empirical and byte-exact: the same eight prompts, ``temperature=0``,
``max_tokens=64``, must produce identical UTF-8 text (and identical token IDs) with MTP on
and off.  Speed only matters after that gate passes.

Arms (one server start each, always with the same load and prompt):
    baseline    no --speculative-config
    mtp1        {"method":"mtp","num_speculative_tokens":1}
    mtp2        {"method":"mtp","num_speculative_tokens":2}
    baseline2   closing control; if it disagrees with ``baseline`` the host drifted

Two deliberate constraints:

* **TileInfer is on for every arm** (the default; the start script bakes in a plan, the bridge
  installs, every seam reports).  The A/B is "same deployment, MTP on/off", which is the only
  comparison that answers "does MTP pay for itself *on this stack*".  ``--vendor`` sets
  ``TILEINFER_V3=0`` for the old pure-vendor arms (the first trial, §5 of the note); it is now
  the escape hatch, not the default.  With ``TILEINFER_V3=0`` the MTP arm still cannot start:
  the draft config needs ``TILEINFER_DISABLE_QWEN4_MTP_COMPAT``-gated bridge shim.
* **Only one server at a time**, started through ``start_qwen4.sh`` and stopped with
  ``kill -TERM $(cat .work/qwen4/serve.pid)`` followed by a 20 s quiet window, exactly as the
  runbook requires (otherwise the next start hits ``max_num_seqs exceeds Mamba cache blocks``
  or an NPU OOM).

The tool must run under ``tools/device_lane.py --cards 2`` (it checks ``TILEINFER_LANE_CARDS``),
which owns the cards and the process-wide lock for the whole three/four-arm run.

Definitions fixed here so numbers are comparable across arms:
    TTFT   request start -> first non-empty content chunk (client clock, ms), p50 over 32 req.
    TPOT   per request: (last content chunk - first content chunk) / (completion_tokens - 1);
           p50 over the 32 requests.  Token count comes from ``usage``, so an MTP delta that
           carries two tokens is normalised by two rather than counted as one step.
    out/s  sum(usage.completion_tokens) / wall of the 32-request burst.
    accept Prometheus ``vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total``
           deltas across the measured burst (warmup excluded).

    python tools/device_lane.py --cards 2 --wait-min 60 -- \
        python tools/mtp_trial.py run --out-dir .work/qwen4/design/raw/mtp_trial_<ts>
    python tools/mtp_trial.py report \
        --summary .work/qwen4/design/raw/mtp_trial_<ts>/summary.json \
        --out docs/notes/mtp-trial.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
VENV = ROOT / ".work/qwen4/venv"
MODEL = "/home/models/Qwen4-35B-A3B"
START_SCRIPT = ROOT / "start_qwen4.sh"
PIDFILE = ROOT / ".work/qwen4/serve.pid"

DEFAULT_PORT = 18240
ISL = 64
OSL = 64
REQUESTS = 32
WARMUP = 4
CONSISTENCY_PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Q: What is 17 * 23?\nA:",
    "List the three primary colors:",
    "用中文写一句话介绍杭州：",
    "A train travels 60 km in 1 hour. How far does it travel in 2.5 hours?",
    "Write a haiku about the ocean:\n",
    "The chemical symbol for gold is",
]
# A consecutive-ID prompt makes ISL exactly 64 without a tokenizer round trip.  The ids are
# ordinary vocabulary rows; the text is irrelevant to a throughput measurement.
PERF_PROMPT_IDS = list(range(5000, 5000 + ISL))

SPEC_METRICS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)

ARMS = [
    {"name": "baseline", "spec": None},
    {"name": "mtp1", "spec": {"method": "mtp", "num_speculative_tokens": 1}},
    {"name": "mtp2", "spec": {"method": "mtp", "num_speculative_tokens": 2}},
    {"name": "baseline2", "spec": None},
]


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_load() -> dict:
    try:
        parts = pathlib.Path("/proc/loadavg").read_text().split()
        return {"load1": float(parts[0]), "load5": float(parts[1]), "load15": float(parts[2])}
    except (OSError, ValueError, IndexError):
        return {"load1": None, "load5": None, "load15": None}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def http_json(url: str, payload: dict | None = None, timeout: float = 900.0):
    data = None if payload is None else json.dumps(payload).encode()
    headers = {} if payload is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def http_text(url: str, timeout: float = 30.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def health_ok(port: int) -> bool:
    """``/health`` returns an empty 200 body; the status, not the body, is the signal."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError):
        return False


def scrape_metrics(port: int) -> dict[str, float]:
    """Sum every Prometheus sample by metric name (labels ignored)."""
    try:
        body = http_text(f"http://127.0.0.1:{port}/metrics")
    except (urllib.error.URLError, OSError):
        return {}
    out: dict[str, float] = {}
    pattern = re.compile(r"^(vllm:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    for line in body.splitlines():
        match = pattern.match(line.strip())
        if match:
            out[match.group(1)] = out.get(match.group(1), 0.0) + float(match.group(2))
    return out


def spec_delta(before: dict, after: dict) -> dict:
    delta = {key: after.get(key, 0.0) - before.get(key, 0.0) for key in SPEC_METRICS}
    drafts = delta[SPEC_METRICS[0]]
    drafted = delta[SPEC_METRICS[1]]
    accepted = delta[SPEC_METRICS[2]]
    return {
        "drafts": int(drafts),
        "draft_tokens": int(drafted),
        "accepted_tokens": int(accepted),
        "draft_acceptance_rate": (accepted / drafted * 100.0) if drafted else None,
        "mean_acceptance_length": (1.0 + accepted / drafts) if drafts else None,
    }


def npu_state() -> dict:
    """``{card: hbm_used_mb}`` plus the process table, from ``npu-smi info``."""
    try:
        from .device_lane import read_state  # type: ignore
    except ImportError:
        sys.path.insert(0, str(ROOT / "tools"))
        from device_lane import read_state  # type: ignore
    used, procs = read_state()
    return {"hbm_used_mb": used, "procs": procs}


def lane_cards() -> list[int]:
    raw = os.environ.get("TILEINFER_LANE_CARDS") or os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    return [int(x) for x in raw.split(",") if x.strip().isdigit()]


def mtp_weight_bytes() -> dict:
    """Exact on-disk size of every ``mtp.*`` tensor, read from the safetensors headers."""
    model_dir = pathlib.Path(MODEL)
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    shards: dict[str, list[str]] = {}
    for name, shard in weight_map.items():
        if name.startswith("mtp."):
            shards.setdefault(shard, []).append(name)
    total = 0
    per_shard = {}
    for shard, names in shards.items():
        with (model_dir / shard).open("rb") as handle:
            header_len = int.from_bytes(handle.read(8), "little")
            header = json.loads(handle.read(header_len))
        size = sum(
            header[name]["data_offsets"][1] - header[name]["data_offsets"][0]
            for name in names
            if name in header
        )
        per_shard[shard] = {"tensors": len(names), "bytes": size}
        total += size
    return {
        "tensors": sum(len(v) for v in shards.values()),
        "bytes": total,
        "gib": round(total / 2**30, 3),
        "per_shard": per_shard,
    }


# --------------------------------------------------------------------------------------------
# server lifecycle
# --------------------------------------------------------------------------------------------

def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        stat = pathlib.Path(f"/proc/{pid}/stat").read_text().split()
        return len(stat) < 3 or stat[2] != "Z"
    except OSError:
        return True


def clear_stale_pidfile() -> None:
    if not PIDFILE.exists():
        return
    try:
        pid = int(PIDFILE.read_text().strip())
    except (OSError, ValueError):
        PIDFILE.unlink(missing_ok=True)
        return
    if pid_alive(pid):
        raise SystemExit(f"refusing to start: {PIDFILE} points at live pid {pid}")
    PIDFILE.unlink(missing_ok=True)


def stop_server(quiet_s: float = 20.0, port: int = DEFAULT_PORT) -> dict:
    """SIGTERM the pidfile pid, wait for it to die, then hold a quiet window."""
    info = {"pid": None, "term_sent": False, "alive_after_s": None, "quiet_s": quiet_s}
    if not PIDFILE.exists():
        info["pid"] = None
        return info
    try:
        pid = int(PIDFILE.read_text().strip())
    except (OSError, ValueError):
        PIDFILE.unlink(missing_ok=True)
        return info
    info["pid"] = pid
    # Never signal a pid that is no longer the vLLM server (pid reuse safety).
    cmdline = ""
    try:
        cmdline = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        pass
    if pid_alive(pid) and "vllm" in cmdline:
        try:
            os.killpg(pid, signal.SIGTERM)
        except OSError:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        info["term_sent"] = True
        start = time.time()
        while time.time() - start < 90 and pid_alive(pid):
            time.sleep(1)
        info["alive_after_s"] = round(time.time() - start, 1)
        if pid_alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
            time.sleep(3)
    PIDFILE.unlink(missing_ok=True)
    # The runbook's quiet window: a released card keeps driver context for a few seconds and
    # an immediate restart is the documented way to get Mamba-block/OOM failures.
    time.sleep(quiet_s)
    info["port_open_after"] = port_open(port)
    return info


def first_error_line(text: str) -> str | None:
    """The first real exception line, not the traceback frame text."""
    patterns = (
        r"^(?:RuntimeError|ValueError|TypeError|KeyError|AssertionError|ImportError|"
        r"OSError|AttributeError|NotImplementedError|torch\.OutOfMemoryError)\b.*",
        r"^\[ERROR\].*",
    )
    for line in text.splitlines():
        stripped = line.strip()
        for pattern in patterns:
            if re.match(pattern, stripped):
                return stripped
    for line in text.splitlines():
        if re.search(r"(Error|Exception):", line):
            return line.strip()
    return None


def root_cause_from_log(text: str) -> str | None:
    """The deepest real exception, not the executor's wrapper line.

    ``multiproc_executor`` reports ``Exception: WorkerProc initialization failed`` and
    ``core.py`` adds ``RuntimeError: Engine core initialization failed``; the useful line is
    the worker's own ``ValueError: ...`` above them.
    """
    wrappers = re.compile(
        r"initialization failed|Engine core initialization failed|WorkerProc failed to start|"
        r"See root cause above|See stack trace for root cause"
    )
    candidates = []
    for line in text.splitlines():
        if not re.search(
            r"\b(ValueError|RuntimeError|TypeError|KeyError|AssertionError|ImportError|"
            r"OSError|AttributeError|NotImplementedError):",
            line,
        ):
            continue
        # Drop "(Worker_TP0 pid=...) ERROR 12-10 04:14:54 [file.py:1091] " prefixes.
        cleaned = re.sub(r"^\(?[^)]*\)?\s*(?:ERROR|WARNING|INFO)\s+[0-9:. -]+\[[^]]*\]\s*", "", line)
        cleaned = cleaned.strip()
        if cleaned and not wrappers.search(cleaned):
            candidates.append(cleaned)
    if candidates:
        return candidates[0]
    return first_error_line(text)


def start_server(arm: dict, out_dir: pathlib.Path, port: int) -> dict:
    name = arm["name"]
    log_path = out_dir / f"{name}_serve.log"
    start_out = out_dir / f"{name}_start.out"
    clear_stale_pidfile()
    if port_open(port):
        raise SystemExit(f"port {port} is already in use; refusing to start {name}")

    env = dict(os.environ)
    vendor = bool(arm.get("vendor"))
    if vendor:
        env["TILEINFER_V3"] = "0"      # old pure-vendor arms; the MTP arms cannot start this way
    else:
        env.pop("TILEINFER_V3", None)  # bridge on: plan applied, every seam installed
    env.pop("TILEINFER_PLAN", None)    # start_qwen4.sh rebuilds a fresh plan per start
    env.pop("TILEINFER_POLICY", None)
    env["PORT"] = str(port)
    env["LOG"] = str(log_path)
    env["START_TIMEOUT"] = env.get("START_TIMEOUT", "600")
    if arm["spec"] is None:
        env.pop("EXTRA_VLLM_ARGS", None)
        extra = ""
    else:
        # Single quotes survive start_qwen4.sh's inner `bash -c "..."` and keep the JSON one
        # argv word; double quotes would be re-parsed and mangled (tested in R120 probe).
        extra = "--speculative-config '" + json.dumps(arm["spec"], separators=(",", ":")) + "'"
        env["EXTRA_VLLM_ARGS"] = extra

    record = {
        "name": name,
        "spec": arm["spec"],
        "extra_vllm_args": extra,
        "log": str(log_path),
        "started": False,
        "error": None,
        "first_error": None,
        "tileinfer_bridge": (
            "disabled (TILEINFER_V3=0)" if vendor else "on (default plan + all seams)"
        ),
    }
    t0 = time.time()
    try:
        proc = subprocess.run(
            ["bash", str(START_SCRIPT)],
            cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=900,
        )
        stdout, stderr = proc.stdout, proc.stderr
        record["start_rc"] = proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        stderr = (exc.stderr or b"").decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        record["start_rc"] = "timeout"
    start_out.write_text(
        f"# arm={name} extra={extra!r}\n# rc={record.get('start_rc')}\n"
        f"## stdout\n{stdout}\n## stderr\n{stderr}\n"
    )
    record["start_s"] = round(time.time() - t0, 1)

    if record.get("start_rc") != 0:
        text = (stdout or "") + "\n" + (stderr or "")
        record["error"] = (text.strip().splitlines() or ["<no output>"])[-1]
        serve_text = "\n".join(read_tail(log_path, 600))
        record["first_error"] = root_cause_from_log(serve_text) or first_error_line(text)
        record["log_tail"] = read_tail(log_path, 60)
        return record

    # start_qwen4.sh returns after "Application startup complete"; /health is the second check.
    deadline = time.time() + 60
    while time.time() < deadline:
        if health_ok(port):
            break
        time.sleep(1)
    else:
        record["error"] = "start script returned 0 but /health never answered"
        record["first_error"] = record["error"]
        record["log_tail"] = read_tail(log_path, 60)
        return record

    record["started"] = True
    record["model"] = first_model_id(port)
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    record["bridge_lines"] = [ln.strip() for ln in log_text.splitlines() if "TileInfer v3 bridge" in ln][:3]
    record["tileinfer_lines"] = sum(1 for ln in log_text.splitlines() if ln.startswith("[tileinfer]"))
    # The one-line feature report is the seam contract: every known feature, requested vs
    # installed.  ``mtp_compat`` rides in it, so "wrapped but never fired" stays visible.
    record["feature_lines"] = [
        ln.strip() for ln in log_text.splitlines() if "features " in ln and "[tileinfer]" in ln
    ][:6]
    record["compat_lines"] = [
        ln.strip() for ln in log_text.splitlines() if "injected MTP model_type compatibility" in ln
    ][:3]
    record["draft_arch_lines"] = [
        ln.strip() for ln in log_text.splitlines() if "Qwen4ExpMTP" in ln
    ][:4]
    record["acceptance_lines"] = [
        ln.strip() for ln in log_text.splitlines()
        if re.search(r"acceptance|num_accepted_tokens|accepted", ln, re.IGNORECASE)
    ][:6]
    record["spec_loaded"] = bool(record["compat_lines"]) if arm["spec"] is not None else False
    return record


def first_model_id(port: int) -> str:
    body = http_json(f"http://127.0.0.1:{port}/v1/models", None, timeout=30)
    data = body.get("data") or []
    if not data:
        raise RuntimeError("server returned no /v1/models entries")
    return data[0]["id"]


def read_tail(path: pathlib.Path, lines: int) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()[-lines:]
    except OSError:
        return []


# --------------------------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------------------------

def stream_request(base: str, model: str, prompt, max_tokens: int) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                text = choice.get("text") or ""
                if not text:
                    continue
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                chunks += 1
    end = time.perf_counter()
    if first is None or last is None:
        raise RuntimeError("stream produced no content")
    tokens = int((usage or {}).get("completion_tokens") or chunks)
    decode_s = last - first
    return {
        "ttft_ms": (first - t0) * 1e3,
        "wall_ms": (end - t0) * 1e3,
        "decode_ms": decode_s * 1e3,
        "completion_tokens": tokens,
        "chunks": chunks,
        "tpot_ms": (decode_s * 1e3 / (tokens - 1)) if tokens > 1 else None,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
    }


def percentile(values: list[float], q: float) -> float | None:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    idx = min(len(clean) - 1, max(0, int(round(q * (len(clean) - 1)))))
    return round(clean[idx], 3)


def hbm_sampler(stop: threading.Event, samples: list) -> None:
    while not stop.is_set():
        try:
            state = npu_state()
            samples.append({"ts": time.time(), "hbm": state["hbm_used_mb"]})
        except Exception:  # noqa: BLE001 - a failed sample must not kill the run
            pass
        stop.wait(3.0)


def run_perf(base: str, model: str, port: int, cards: list[int]) -> dict:
    for _ in range(WARMUP):
        stream_request(base, model, PERF_PROMPT_IDS, OSL)

    metrics_before = scrape_metrics(port)
    stop = threading.Event()
    samples: list = []
    sampler = threading.Thread(target=hbm_sampler, args=(stop, samples), daemon=True)
    sampler.start()
    t0 = time.perf_counter()
    requests = []
    errors = []
    for idx in range(REQUESTS):
        try:
            requests.append(stream_request(base, model, PERF_PROMPT_IDS, OSL))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"request {idx}: {type(exc).__name__}: {exc}")
    wall = time.perf_counter() - t0
    stop.set()
    sampler.join(timeout=10)
    metrics_after = scrape_metrics(port)

    ok = [r for r in requests if r.get("tpot_ms")]
    peak = {}
    for card in cards:
        values = [s["hbm"].get(card, 0) for s in samples if card in s["hbm"]]
        peak[str(card)] = max(values) if values else None
    return {
        "requests": REQUESTS,
        "warmup": WARMUP,
        "ok": len(ok),
        "errors": errors[:3],
        "wall_s": round(wall, 3),
        "ttft_p50_ms": percentile([r["ttft_ms"] for r in ok], 0.50),
        "ttft_p90_ms": percentile([r["ttft_ms"] for r in ok], 0.90),
        "tpot_p50_ms": percentile([r["tpot_ms"] for r in ok], 0.50),
        "tpot_mean_ms": round(statistics.fmean([r["tpot_ms"] for r in ok]), 3) if ok else None,
        "tpot_p90_ms": percentile([r["tpot_ms"] for r in ok], 0.90),
        "completion_tokens": sum(r["completion_tokens"] for r in requests),
        "out_tokens_per_s": round(sum(r["completion_tokens"] for r in requests) / wall, 2) if wall else None,
        "prompt_tokens_median": percentile([r["prompt_tokens"] for r in requests], 0.50),
        "hbm_peak_mb": peak,
        "spec": spec_delta(metrics_before, metrics_after),
        "per_request": requests,
    }


def consistency(port: int, model: str) -> list[dict]:
    base = f"http://127.0.0.1:{port}"
    out = []
    for idx, prompt in enumerate(CONSISTENCY_PROMPTS):
        payload = {
            "model": model,
            "prompt": prompt,
            "max_tokens": OSL,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": False,
            "seed": 0,
            "return_token_ids": True,
        }
        try:
            body = http_json(base + "/v1/completions", payload)
            choice = body["choices"][0]
            text = choice.get("text") or ""
            out.append({
                "index": idx,
                "prompt": prompt,
                "text": text,
                "text_sha256": sha256_text(text),
                "token_ids": choice.get("token_ids"),
                "finish_reason": choice.get("finish_reason"),
                "usage": body.get("usage"),
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"index": idx, "prompt": prompt, "error": f"{type(exc).__name__}: {exc}"})
    return out


def compare_outputs(base: list[dict], other: list[dict]) -> dict:
    """Byte-exact comparison; the first differing token and byte are both reported."""
    same_text = 0
    same_tokens = 0
    details = []
    first_byte = None
    first_token = None
    for a, b in zip(base, other):
        if "error" in a or "error" in b:
            details.append({"index": a["index"], "status": "error",
                            "error": a.get("error") or b.get("error")})
            continue
        ba = a["text"].encode("utf-8")
        bb = b["text"].encode("utf-8")
        text_eq = ba == bb
        tokens_eq = a.get("token_ids") == b.get("token_ids")
        same_text += int(text_eq)
        same_tokens += int(tokens_eq)
        row = {
            "index": a["index"],
            "prompt": a["prompt"],
            "text_equal": text_eq,
            "tokens_equal": tokens_eq,
            "base_sha256": a["text_sha256"],
            "other_sha256": b["text_sha256"],
        }
        if not text_eq:
            pos = next(i for i, (x, y) in enumerate(zip(ba, bb)) if x != y) if len(ba) == len(bb) else min(len(ba), len(bb))
            row["first_byte_diff"] = pos
            row["base_snippet"] = ba[max(0, pos - 24):pos + 24].decode("utf-8", "replace")
            row["other_snippet"] = bb[max(0, pos - 24):pos + 24].decode("utf-8", "replace")
            if first_byte is None:
                first_byte = {"index": a["index"], "byte": pos}
            ta, tb = a.get("token_ids") or [], b.get("token_ids") or []
            if ta != tb:
                tpos = next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), min(len(ta), len(tb)))
                row["first_token_diff"] = tpos
                if first_token is None:
                    first_token = {"index": a["index"], "token": tpos}
        details.append(row)
    return {
        "total": len(base),
        "same_text": same_text,
        "same_tokens": same_tokens,
        "first_byte_diff": first_byte,
        "first_token_diff": first_token,
        "details": details,
    }


def improvement(base_ms: float | None, other_ms: float | None) -> float | None:
    if not base_ms or not other_ms:
        return None
    return (base_ms - other_ms) / base_ms


# --------------------------------------------------------------------------------------------
# run pipeline
# --------------------------------------------------------------------------------------------

def run_pipeline(args) -> int:
    cards = lane_cards()
    if not cards and not args.allow_no_lane:
        raise SystemExit(
            "refusing to occupy cards: TILEINFER_LANE_CARDS is unset. Run this under "
            "`tools/device_lane.py --cards 2 -- ...`."
        )
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    port = args.port
    model_name = args.model
    arms = [a for a in ARMS if a["name"] != "baseline2"] if args.no_control else list(ARMS)
    if getattr(args, "arms", ""):
        wanted = [name.strip() for name in args.arms.split(",") if name.strip()]
        known = {a["name"] for a in ARMS}
        unknown = [name for name in wanted if name not in known]
        if unknown:
            raise SystemExit(f"unknown arm(s) {unknown}; known: {sorted(known)}")
        arms = [a for a in ARMS if a["name"] in wanted]  # keep the canonical order
        if not wanted or wanted[0] != "baseline":
            log("warning: baseline is not in --arms; the MTP arms will have no reference")
    arms = [dict(arm, vendor=bool(getattr(args, "vendor", False))) for arm in arms]

    summary = {
        "trial": "qwen4 mtp",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "host": socket.gethostname(),
        "model": model_name,
        "cards": cards,
        "tileinfer": (
            "disabled for every arm (TILEINFER_V3=0)"
            if getattr(args, "vendor", False)
            else "on for every arm (default plan, all seams)"
        ),
        "vendor_arms": bool(getattr(args, "vendor", False)),
        "isl": ISL, "osl": OSL, "requests": REQUESTS, "warmup": WARMUP,
        "consistency_prompts": CONSISTENCY_PROMPTS,
        "mtp_weights": mtp_weight_bytes(),
        "arms": [],
        "verdict": None,
        "aborted": False,
    }
    summary_path = out_dir / "summary.json"

    def save() -> None:
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    baseline_outputs = None
    baseline_perf = None
    save()
    log(f"out={out_dir} cards={cards} arms={[a['name'] for a in arms]}")
    log(f"mtp weights: {summary['mtp_weights']['tensors']} tensors, "
        f"{summary['mtp_weights']['gib']} GiB")

    try:
        for arm in arms:
            name = arm["name"]
            record = {"name": name, "spec": arm["spec"]}
            record["load_before"] = read_load()
            record["npu_before"] = npu_state()
            log(f"arm {name}: load={record['load_before']} spec={arm['spec']}")

            try:
                start = start_server(arm, out_dir, port)
            except Exception as exc:  # noqa: BLE001
                stop_server(port=port)
                record.update(started=False, error=f"{type(exc).__name__}: {exc}",
                              first_error=f"{type(exc).__name__}: {exc}")
                summary["arms"].append(record)
                save()
                log(f"arm {name}: launch failed: {record['first_error']}")
                if name == "baseline":
                    summary["verdict"] = "ERROR"
                    break
                continue
            record.update(start)
            summary["arms"].append(record)
            save()

            if not record.get("started"):
                log(f"arm {name}: START FAILED: {record.get('first_error')}")
                stop_server(port=port)
                if name == "baseline":
                    summary["verdict"] = "ERROR"
                    break
                # One attempt per MTP width; never retry the same width.
                continue

            try:
                record["npu_idle"] = npu_state()
                record["load_during"] = read_load()
                record["perf"] = run_perf(f"http://127.0.0.1:{port}", record["model"], port, cards)
                record["load_after_perf"] = read_load()
                record["consistency"] = consistency(port, record["model"])
                (out_dir / f"{name}_consistency.json").write_text(
                    json.dumps(record["consistency"], indent=1, ensure_ascii=False)
                )
                log(f"arm {name}: tpot_p50={record['perf']['tpot_p50_ms']} ms "
                    f"ttft_p50={record['perf']['ttft_p50_ms']} ms "
                    f"out/s={record['perf']['out_tokens_per_s']} "
                    f"accept={record['perf']['spec'].get('draft_acceptance_rate')}")
            except Exception as exc:  # noqa: BLE001 - a dead server must not lose the arm
                record["error"] = f"{type(exc).__name__}: {exc}"
                record["first_error"] = record["first_error"] or record["error"]
                log(f"arm {name}: measurement failed: {record['first_error']}")
            finally:
                record["stop"] = stop_server(port=port)
                record["npu_after"] = npu_state()
                save()

            if not record.get("perf") or not record.get("consistency"):
                if name == "baseline":
                    summary["verdict"] = "ERROR"
                    break
                continue

            if name == "baseline":
                baseline_outputs = record["consistency"]
                baseline_perf = record["perf"]
            elif arm["spec"] is not None and baseline_outputs is not None:
                record["consistency_vs_baseline"] = compare_outputs(baseline_outputs, record["consistency"])
                cmp_result = record["consistency_vs_baseline"]
                log(f"arm {name}: text same {cmp_result['same_text']}/{cmp_result['total']}, "
                    f"tokens same {cmp_result['same_tokens']}/{cmp_result['total']}")
                if cmp_result["same_text"] != cmp_result["total"]:
                    summary["aborted"] = True
                    summary["verdict"] = "NO-GO"
                    save()
                    log("gate failed: output text differs -> NO-GO, stopping immediately")
                    break
            elif name == "baseline2" and baseline_outputs is not None:
                record["consistency_vs_baseline"] = compare_outputs(baseline_outputs, record["consistency"])
                log(f"arm baseline2: control text same "
                    f"{record['consistency_vs_baseline']['same_text']}/{len(baseline_outputs)}")
    finally:
        # A crash must not leave the server holding the cards for the next run.
        if PIDFILE.exists():
            stop_server(port=args.port)

    # ---------------------------- verdict ------------------------------------------------
    arm_by_name = {a["name"]: a for a in summary["arms"]}
    base = arm_by_name.get("baseline") or {}
    spec_arms = [a for a in summary["arms"]
                 if a.get("spec") and a.get("started") and a.get("perf")]
    if summary["verdict"] is None:
        if not base.get("started") or not base.get("perf"):
            summary["verdict"] = "ERROR"
        elif not spec_arms:
            summary["verdict"] = "UNSUPPORTED"
        else:
            for arm in spec_arms:
                arm["tpot_delta"] = improvement(base["perf"]["tpot_p50_ms"], arm["perf"]["tpot_p50_ms"])
                arm["ttft_delta"] = improvement(base["perf"]["ttft_p50_ms"], arm["perf"]["ttft_p50_ms"])
            passed = [a for a in spec_arms
                      if a.get("consistency_vs_baseline", {}).get("same_text") == len(CONSISTENCY_PROMPTS)]
            if not passed:
                summary["verdict"] = "NO-GO"
            else:
                best = max(passed, key=lambda a: a.get("tpot_delta") or -1)
                best["best"] = True
                delta = best.get("tpot_delta") or 0
                if delta >= 0.20:
                    summary["verdict"] = "GO"
                elif delta >= 0.05:
                    summary["verdict"] = "MARGINAL"
                else:
                    summary["verdict"] = "NO-GO"

    # control-baseline drift is diagnostic, never part of the gate
    if base.get("perf") and arm_by_name.get("baseline2", {}).get("perf"):
        summary["control_drift"] = improvement(
            base["perf"]["tpot_p50_ms"], arm_by_name["baseline2"]["perf"]["tpot_p50_ms"]
        )
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save()
    log(f"verdict: {summary['verdict']}")
    print(json.dumps({"verdict": summary["verdict"], "summary": str(summary_path)}, ensure_ascii=False))
    return 0 if summary["verdict"] in ("GO", "MARGINAL", "NO-GO") else 1


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------

def fmt(value, digits: int = 2, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return f"{value:.{digits}f}{suffix}"


def render_report(summary: dict) -> str:
    """Render the note body.  Sections are fixed; the failure/diagnosis ones are conditional."""
    arms = summary["arms"]
    base = next((a for a in arms if a["name"] == "baseline"), None)
    lines: list[str] = []
    add = lines.append
    add("# Qwen4-35B-A3B MTP 投机解码真机试验")
    add("")
    add(f"- 时间：{summary['started_at']} → {summary.get('finished_at', '—')}")
    add(f"- 模型：`{summary['model']}`；卡：{summary['cards']}（`tools/device_lane.py --cards 2`）")
    add(f"- vLLM 0.34.0 / vllm-ascend 0.34.0rc1；TP=2；`max-model-len` 32768；ACL graph")
    add(f"- 负载：ISL {summary['isl']} / OSL {summary['osl']} / {summary['requests']} 请求 / "
        f"c=1 / warmup {summary['warmup']}")
    add(f"- TileInfer：{summary.get('tileinfer', '—')}")
    add("")
    add(f"## 判定：**{summary['verdict']}**")
    add("")
    add("判据（写死在本工具注释里）：起服成功 + 8/8 输出逐字节相同 + c=1 TPOT 改善 ≥20% ⇒ GO；"
        "5–20% ⇒ MARGINAL；起不来 / 任一输出不同 ⇒ NO-GO。")
    add("")
    if summary["verdict"] == "UNSUPPORTED":
        add("MTP 头确实在 checkpoint 里，但没有任何 MTP 请求跑起来：没有 TPOT 改善、接受率或"
            "运行时显存增量可报。失败证据见 §6。")
        add("")

    add("## 1. 性能（同 prompt、c=1、32 请求）")
    add("")
    add("| 臂 | speculative_config | TPOT p50 (ms) | TPOT 改善 | TTFT p50 (ms) | out tok/s |")
    add("|---|---|---:|---:|---:|---:|")
    for arm in arms:
        perf = arm.get("perf") or {}
        spec = "关" if arm["spec"] is None else f"`{json.dumps(arm['spec'], separators=(',', ':'))}`"
        delta = arm.get("tpot_delta")
        if arm["name"] == "baseline":
            delta_txt = "基线"
        else:
            delta_txt = "—" if delta is None else f"{delta * 100:+.1f}%"
        add(f"| {arm['name']} | {spec} | {fmt(perf.get('tpot_p50_ms'))} | {delta_txt} | "
            f"{fmt(perf.get('ttft_p50_ms'))} | {fmt(perf.get('out_tokens_per_s'), 1)} |")
    add("")
    if summary.get("control_drift") is not None:
        add(f"闭合对照 `baseline2` 相对 `baseline` 的 TPOT 漂移："
            f"{summary['control_drift'] * 100:+.1f}%（负载窗口见 §4）。")
        add("")
    add("口径：32 个请求串行（c=1），同一个 64-token prompt（`prompt` 直接给 token id，"
        "`ignore_eos=true`，`max_tokens=64`）；TPOT 是每个请求 "
        "`(最后一个 chunk - 第一个 chunk)/(usage.completion_tokens-1)` 的 p50。"
        "prefix caching 默认开启，同一 prompt 重复会让 TTFT 偏低，但不影响 TPOT。")
    add("")

    add("## 2. 接受率与显存")
    add("")
    add("| 臂 | drafts | drafted | accepted | 接受率 | 平均接受长度 | HBM idle (MB) | HBM peak (MB) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in arms:
        perf = arm.get("perf") or {}
        spec = perf.get("spec") or {}
        idle = arm.get("npu_idle", {}).get("hbm_used_mb", {})
        cards = summary["cards"]
        idle_txt = "/".join(str(idle.get(str(c), idle.get(c, "—"))) for c in cards)
        peak = perf.get("hbm_peak_mb") or {}
        peak_txt = "/".join(str(peak.get(str(c), "—")) for c in cards)
        rate = spec.get("draft_acceptance_rate")
        add(f"| {arm['name']} | {spec.get('drafts', '—')} | {spec.get('draft_tokens', '—')} | "
            f"{spec.get('accepted_tokens', '—')} | "
            f"{'—' if rate is None else f'{rate:.1f}%'} | "
            f"{fmt(spec.get('mean_acceptance_length'))} | {idle_txt} | {peak_txt} |")
    add("")
    weights = summary["mtp_weights"]
    add(f"MTP 权重静态体积：{weights['tensors']} 个张量，{weights['gib']} GiB（从 safetensors "
        f"header 精确求和；bf16）。接受口径是 Prometheus "
        f"`vllm:spec_decode_num_{{drafts,draft_tokens,accepted_tokens}}_total` 在测量窗口内的增量，"
        f"warmup 不计入。")
    add("")

    add("## 3. 输出一致性（准入闸门）")
    add("")
    add("| 对比 | 文本相同 | token 相同 | 第一处字节差 | 第一处 token 差 |")
    add("|---|---:|---:|---|---|")
    control = summary.get("control_consistency") or {}
    if control:
        add(f"| baseline vs baseline2（复现性） | {control.get('same_text')}/{control.get('total')} | "
            f"{control.get('same_tokens')}/{control.get('total')} | — | — |")
    for arm in arms:
        cmp_result = arm.get("consistency_vs_baseline")
        if not cmp_result:
            continue
        fb = cmp_result.get("first_byte_diff")
        ft = cmp_result.get("first_token_diff")
        fb_txt = "无" if not fb else f"#{fb['index']} byte {fb['byte']}"
        ft_txt = "无" if not ft else f"#{ft['index']} token {ft['token']}"
        add(f"| baseline vs {arm['name']} | {cmp_result['same_text']}/{cmp_result['total']} | "
            f"{cmp_result['same_tokens']}/{cmp_result['total']} | {fb_txt} | {ft_txt} |")
    add("")
    for arm in arms:
        cmp_result = arm.get("consistency_vs_baseline") or {}
        for detail in cmp_result.get("details") or []:
            if detail.get("text_equal"):
                continue
            add(f"- **{arm['name']} prompt #{detail['index']}** "
                f"`{detail.get('prompt', '')[:40]!r}`")
            add(f"  - baseline: `{detail.get('base_snippet')}`")
            add(f"  - {arm['name']}: `{detail.get('other_snippet')}`")
    add("")

    add("## 4. 负载窗口")
    add("")
    add("| 臂 | 开跑前 load1/5/15 | perf 后 load1/5/15 |")
    add("|---|---|---|")
    for arm in arms:
        before = arm.get("load_before") or {}
        after = arm.get("load_after_perf") or {}
        add(f"| {arm['name']} | {fmt(before.get('load1'))}/{fmt(before.get('load5'))}/"
            f"{fmt(before.get('load15'))} | {fmt(after.get('load1'))}/{fmt(after.get('load5'))}/"
            f"{fmt(after.get('load15'))} |")
    add("")

    add("## 5. 接缝与兼容钩子状态")
    add("")
    add("| 臂 | bridge | mtp_compat 注入行 |")
    add("|---|---|---|")
    for arm in arms:
        compat = (arm.get("compat_lines") or ["—"])[0]
        add(f"| {arm['name']} | {arm.get('tileinfer_bridge', '—')} | `{compat[:120]}` |")
    add("")
    for arm in arms:
        for feature in (arm.get("feature_lines") or [])[:1]:
            add(f"- `{arm['name']}` feature line: `{feature[:400]}`")
    add("")
    if any(arm.get("draft_arch_lines") for arm in arms):
        add("draft 侧解析证据（serve log）：")
        add("")
        for arm in arms:
            for line in (arm.get("draft_arch_lines") or [])[:2]:
                add(f"- `{arm['name']}`: `{line[:200]}`")
        add("")

    failed = [a for a in arms if a.get("started") is False]
    diag = summary.get("diagnosis") or {}
    if failed or diag:
        add("## 6. 为什么 MTP 起不来")
        add("")
        for arm in failed:
            spec = arm.get("spec")
            add(f"- `{arm['name']}`（`{json.dumps(spec, separators=(',', ':')) if spec else 'no spec'}`）："
                f"`{arm.get('first_error')}`，启动脚本 {arm.get('start_s')} s 后退出"
                f"（rc={arm.get('start_rc')}）")
        add("")
        if diag:
            add("### 6.1 vLLM 0.34 的 draft config 没有特化")
            add("")
            add(f"- checkpoint 确实带 MTP 头：`text_config.mtp_num_hidden_layers="
                f"{diag.get('mtp_layers')}`，`mtp.*` 权重 {diag.get('mtp_tensors')} 个张量 / "
                f"{diag.get('mtp_gib')} GiB。")
            add(f"- 但 draft 的 `Resolved architecture` 是 `{diag.get('observed_draft_arch')}`"
                f"（与 target 相同），`max model len` 读到 `{diag.get('observed_draft_max_len')}`。")
            add(f"- 分流条件在 `vllm/config/speculative.py:1032`；这个 checkpoint 的顶层 "
                f"`model_type` 是 `{diag.get('actual_model_type')}`（改名前的 alias），不在集合里。")
            add(f"- 后果：{diag.get('consequence')}")
            add(f"- 完整首行：`{diag.get('root_cause')}`")
            add("")
        guard = summary.get("tileinfer_guard") or {}
        if guard:
            add("### 6.2 TileInfer 侧的 startup guard（另一条路）")
            add("")
            add(f"判定条件：{guard.get('condition')}。命中时抛出的首行是：")
            add("")
            add(f"> `{guard.get('message')}`")
            add("")
            add(f"`TILEINFER_V3=0` 的行为：{guard.get('bypass')}")
            add("")
            add(f"本地未提交的改动（{guard.get('local_change')}）已经把 `method=\"mtp\"` "
                "加入白名单，所以 guard 现在对 MTP 返回空。")
            add("")

    add("## 7. 结论与下一步")
    add("")
    verdict = summary["verdict"]
    best = next((a for a in arms if a.get("best")), None)
    if verdict in ("GO", "MARGINAL"):
        assert best is not None
        add(f"- **{verdict}**：`{best['name']}` 的 TPOT 改善 "
            f"{(best.get('tpot_delta') or 0) * 100:+.1f}%，8/8 输出逐字节相同。")
        add(f"- 接受率 {fmt((best.get('perf') or {}).get('spec', {}).get('draft_acceptance_rate'), 1, '%')}"
            f"，平均接受长度 {fmt((best.get('perf') or {}).get('spec', {}).get('mean_acceptance_length'))}。")
        add("- 结论限定在 c=1、ISL/OSL 64、本机本窗口；更高并发或更长序列需要另测。")
    elif verdict == "NO-GO":
        add("- **NO-GO**：见 §3 的第一处差异或 §6 的失败首行。")
    else:
        add(f"- **{verdict}**：见 §1/§6。")
    add("- 最小上游修复（若本钩子不可用）：把 `qwen4_moe` / `qwen4_moe_text` 加入 "
        "`vllm/config/speculative.py:1032` 的集合，等于承认这是同一个实现的两个名字；"
        "TileInfer 侧则用 `tileinfer/bridge/qwen4_mtp_compat.py` 在 draft config 上做同样的改写。")
    add("")

    add("## 8. 复跑")
    add("")
    add("```bash")
    add("python tools/device_lane.py --cards 2 --wait-min 60 -- \\")
    add(f"  python tools/mtp_trial.py run --out-dir {summary.get('out_dir', '.work/qwen4/design/raw/mtp_trial')}")
    add("python tools/mtp_trial.py report --summary <out>/summary.json --out <out>/report.md")
    add("```")
    add("")
    return "\n".join(lines) + "\n"


def render_from_file(args) -> int:
    summary = json.loads(pathlib.Path(args.summary).read_text())
    summary["out_dir"] = str(pathlib.Path(args.summary).parent)
    text = render_report(summary)
    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        log(f"wrote {path}")
    else:
        print(text)
    return 0


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="start each arm, measure, compare, stop")
    run.add_argument("--out-dir", default=str(ROOT / ".work/qwen4/design/raw/mtp_trial"))
    run.add_argument("--port", type=int, default=DEFAULT_PORT)
    run.add_argument("--model", default=MODEL)
    run.add_argument("--no-control", action="store_true", help="drop the closing baseline2")
    run.add_argument("--allow-no-lane", action="store_true",
                     help="escape hatch; the card lane is required for real runs")
    run.add_argument("--vendor", action="store_true",
                     help="TILEINFER_V3=0 for every arm (old arms; MTP arms cannot start)")
    run.add_argument("--arms", default="",
                     help="comma separated subset, canonical order (e.g. baseline,mtp1)")

    report = sub.add_parser("report", help="render markdown from summary.json")
    report.add_argument("--summary", required=True)
    report.add_argument("--out", default=None)

    args = parser.parse_args()
    if args.cmd == "run":
        return run_pipeline(args)
    return render_from_file(args)


if __name__ == "__main__":
    raise SystemExit(main())
