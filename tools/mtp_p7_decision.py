#!/usr/bin/env python3
"""P7 decision runner: should `spec.mtp` be enabled by default?

This tool is the executable half of `docs/design/mtp_p7_decision_20261211.md`.
It does **not** decide anything on its own: it builds the four arms, drives the
existing `start_qwen4.sh` harness (same patterns as
`.work/qwen4/inj_hint_1211/driver.sh`), records the P1 identity assertions, and
writes JSON.  The verdict in `summary.json` is computed only by `decide()`,
which implements the pre-registered rules R1-R5.

    # CPU only, no card, no server -- validates prompts, plans, answers, schedule
    .work/qwen4/venv/bin/python tools/mtp_p7_decision.py --dry-run

    # real run, under the device lane that owns the cards
    tools/device_lane.py --cards 2 --wait-min 120 -- \
        .work/qwen4/venv/bin/python tools/mtp_p7_decision.py --execute \
            --out .work/qwen4/p7_20261211

Arms (one server at a time, fresh process each):
    V   vendor baseline (`TILEINFER_V3=0`, no injection; 0 `[tileinfer]` lines)
    H   ours, canonical plan, no `spec.mtp`
    M1  ours, MTP plan, plan-injected n=1
    M2  ours, MTP plan, explicit `--speculative-config` n=2

Per round: `V H H M1 M2` in a rotated order.  The two H starts are the adjacent
A/A.  Eleven rounds, at least ten valid.  Only same-round paired differences are
reported.

Preflight refuses to run when:
  * prompt set / fixed-answer set fail schema, token-count, or sha checks;
  * either plan file's sha256, plan_id, selection count, or `spec.mtp` row is
    not the pre-registered one;
  * `TILEINFER_LANE_CARDS` is absent (execute only), the port is busy, or a
    chosen card has a foreign process / too much HBM in use.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
START = ROOT / "start_qwen4.sh"
MODEL = "/home/models/Qwen4-35B-A3B"
PROMPTS = ROOT / "data/prompts/p7_natural_20261211.jsonl"
ANSWERS = ROOT / "data/prompts/p7_fixed_answers_20261211.jsonl"
CANON_PLAN = ROOT / ".work/qwen4/design/raw/serve.plan.canonical.json"
MTP_PLAN = ROOT / ".work/qwen4/design/raw/serve.plan.mtp_p7.json"
DEFAULT_OUT = ROOT / ".work/qwen4/p7_dryrun"
PORT = 18620
OUT_TOKENS = 128
ROUNDS = 11
MIN_VALID_ROUNDS = 10
AA_MAX_PCT = 0.05
AA_MAX_MS = 0.35
TPOT_MIN_GAIN = 0.20
DIVERGENCE_MAX = 2             # 2/24 = 8.3 %
RECONVERGE_MAX = 64
TTFT_MAX_PCT = 0.50
TTFT_MAX_MS = 40.0

# Pre-registered plan identity.  These are the *files*, not the shared racy path.
CANON = {
    "path": CANON_PLAN,
    "sha256": "60c11c0df6b103da5a5f3cbcefe2a6ffb0a143e14dd23cfd49f09345605ebe59",
    "plan_id": "9126628fda14f7e5",
    "selections": 10,
    "spec_mtp": 0,
}
MTP = {
    "path": MTP_PLAN,
    "sha256": "ed7254fdd3256e52d2ea010ae465a914d7fc7042e8b00a00e70aa0fbd738f8f1",
    "plan_id": "18979da5a6b96f9d",
    "selections": 11,
    "spec_mtp": 1,
}

BANDS = {"short": (80, 200), "medium": (850, 1150), "long": (2800, 3200)}
CATEGORIES = ("code", "prose", "tabular", "dialogue")
LANGUAGES = ("zh", "en")

SPEC_METRICS = (
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
)

# Rotation: every arm visits every slot; the two H starts stay adjacent.
ROTATIONS = (
    ("V", "H1", "H2", "M1", "M2"),
    ("H1", "H2", "M1", "M2", "V"),
    ("M1", "M2", "V", "H1", "H2"),
    ("M2", "V", "H1", "H2", "M1"),
)

ARM_SPEC = {
    "V": {"kind": "vendor", "plan": "canon", "opt_in": None, "n": None,
          "label": "V"},
    "H1": {"kind": "ours", "plan": "canon", "opt_in": None, "n": None,
           "label": "H"},
    "H2": {"kind": "ours", "plan": "canon", "opt_in": None, "n": None,
           "label": "H"},
    "M1": {"kind": "ours", "plan": "mtp", "opt_in": "spec.mtp", "n": 1,
           "label": "M1"},
    "M2": {"kind": "ours", "plan": "mtp", "opt_in": "spec.mtp", "n": 2,
           "label": "M2"},
}


# --------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------
def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pct(values: list[float], q: float) -> float | None:
    clean = sorted(v for v in values if v is not None)
    if not clean:
        return None
    i = min(len(clean) - 1, max(0, int(round(q * (len(clean) - 1)))))
    return clean[i]


def median(values: list[float]) -> float | None:
    clean = [v for v in values if v is not None]
    return statistics.median(clean) if clean else None


def binom_sf(k: int, n: int) -> float:
    """One-sided sign-test tail P(X >= k | n, p=0.5)."""
    if n <= 0:
        return 1.0
    return sum(math.comb(n, i) for i in range(max(0, k), n + 1)) / (2 ** n)


def load_jsonl(path: pathlib.Path) -> list[dict]:
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{i}: {exc}") from exc
    return rows


def write_json(path: pathlib.Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_answer(text: str) -> str:
    s = (text or "").strip().lower()
    s = re.sub(r"^(answer|答案)\s*[:：]\s*", "", s)
    s = s.strip(" \t\r\n\"'`。．.!！?？")
    s = re.sub(r"\s+", " ", s)
    return s


def score_answer(item: dict, text: str) -> bool:
    if item["kind"] == "mcq":
        m = re.search(r"\b([A-D])\b", (text or "").upper())
        return bool(m) and m.group(1) == item["answer"].upper()
    target = {normalize_answer(item["answer"])}
    target |= {normalize_answer(a) for a in item.get("aliases") or []}
    return normalize_answer(text) in target


# --------------------------------------------------------------------------------------------
# prompt / answer / plan validation (CPU only)
# --------------------------------------------------------------------------------------------
def tokenizer():
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        return lambda s: tok.encode(s, add_special_tokens=False)
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"cannot load tokenizer {MODEL}: {type(exc).__name__}: {exc}")


def verify_prompts(enc) -> dict:
    rows = load_jsonl(PROMPTS)
    problems: list[str] = []
    if len(rows) != 24:
        problems.append(f"expected 24 prompts, got {len(rows)}")
    if [r.get("order") for r in rows] != list(range(len(rows))):
        problems.append("order is not 0..n-1")
    if len({r.get("id") for r in rows}) != len(rows):
        problems.append("duplicate prompt id")
    cells = {(r.get("category"), r.get("length"), r.get("language")) for r in rows}
    if len(cells) != 24:
        problems.append(f"expected the 4x3x2 grid, got {len(cells)} cells")
    for r in rows:
        pid = r.get("id", "?")
        text = r.get("text") or ""
        n = len(enc(text))
        if n != r.get("tokens"):
            problems.append(f"{pid}: recorded {r.get('tokens')} tokens, tokenizer says {n}")
        lo, hi = BANDS.get(r.get("length"), (0, 10**9))
        if not (lo <= n <= hi):
            problems.append(f"{pid}: {n} tokens outside {lo}..{hi}")
        if r.get("tokens_estimated"):
            problems.append(f"{pid}: token count is an estimate; P7 requires a tokenizer count")
        if r.get("text_sha256") != sha256_text(text):
            problems.append(f"{pid}: text_sha256 mismatch")
        if r.get("category") not in CATEGORIES or r.get("language") not in LANGUAGES:
            problems.append(f"{pid}: bad category/language")
        if not r.get("note") or len(r["note"]) < 12:
            problems.append(f"{pid}: missing acceptance note")
        if re.fullmatch(r"[\s0-9,]+", text):
            problems.append(f"{pid}: numeric/random-id-only prompt is forbidden by P7")
    for cat in CATEGORIES:
        if sum(r.get("category") == cat for r in rows) != 6:
            problems.append(f"category {cat} is not 6")
    for lang in LANGUAGES:
        if sum(r.get("language") == lang for r in rows) != 12:
            problems.append(f"language {lang} is not 12")
    for length in BANDS:
        if sum(r.get("length") == length for r in rows) != 8:
            problems.append(f"length {length} is not 8")
    if problems:
        raise SystemExit("prompt set FAILED:\n  - " + "\n  - ".join(problems))
    return {
        "path": str(PROMPTS),
        "sha256": sha256_file(PROMPTS),
        "count": len(rows),
        "by_category": {c: sum(r["category"] == c for r in rows) for c in CATEGORIES},
        "by_language": {l: sum(r["language"] == l for r in rows) for l in LANGUAGES},
        "by_length": {l: sum(r["length"] == l for r in rows) for l in BANDS},
        "tokens": {
            c: {
                l: [r["tokens"] for r in rows if r["category"] == c and r["length"] == l]
                for l in BANDS
            }
            for c in CATEGORIES
        },
        "min": min(r["tokens"] for r in rows),
        "max": max(r["tokens"] for r in rows),
    }


def verify_answers() -> dict:
    rows = load_jsonl(ANSWERS)
    problems: list[str] = []
    if len(rows) != 20:
        problems.append(f"expected 20 fixed answers, got {len(rows)}")
    if len({r.get("id") for r in rows}) != len(rows):
        problems.append("duplicate answer id")
    for r in rows:
        if not r.get("answer"):
            problems.append(f"{r.get('id')}: empty answer")
        if r.get("kind") == "mcq" and r.get("answer") not in (r.get("choices") or []):
            problems.append(f"{r.get('id')}: MCQ answer not in choices")
        if not score_answer(r, r["answer"]):
            problems.append(f"{r.get('id')}: reference answer does not score as correct")
    if problems:
        raise SystemExit("fixed-answer set FAILED:\n  - " + "\n  - ".join(problems))
    return {
        "path": str(ANSWERS),
        "sha256": sha256_file(ANSWERS),
        "count": len(rows),
        "by_language": {l: sum(r["language"] == l for r in rows) for l in LANGUAGES},
        "by_kind": {k: sum(r["kind"] == k for r in rows)
                    for k in ("mcq", "exact")},
    }


def verify_plan(expect: dict) -> dict:
    path = expect["path"]
    if not path.exists():
        raise SystemExit(f"plan file missing: {path}")
    raw = path.read_bytes()
    got_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    caps = [s.get("capability") for s in data.get("selections") or []]
    got_id = data.get("plan_id")
    problems = []
    if got_sha != expect["sha256"]:
        problems.append(f"sha256={got_sha} != {expect['sha256']}")
    if got_id != expect["plan_id"]:
        problems.append(f"plan_id={got_id} != {expect['plan_id']}")
    if len(caps) != expect["selections"]:
        problems.append(f"selections={len(caps)} != {expect['selections']}")
    n_spec = sum(1 for s in data.get("selections") or [] if s.get("capability") == "spec.mtp")
    if n_spec != expect["spec_mtp"]:
        problems.append(f"spec.mtp rows={n_spec} != {expect['spec_mtp']}")
    if n_spec:
        row = next(s for s in data["selections"] if s.get("capability") == "spec.mtp")
        if row.get("provider") != "tileinfer.qwen4_mtp":
            problems.append(f"spec.mtp provider={row.get('provider')!r}")
    if problems:
        raise SystemExit(f"plan {path} FAILED:\n  - " + "\n  - ".join(problems))
    return {
        "path": str(path),
        "sha256": got_sha,
        "plan_id": got_id,
        "selections": len(caps),
        "spec_mtp": n_spec,
        "model": (data.get("model") or {}).get("name"),
        "arch": (data.get("model") or {}).get("arch"),
    }


def verify_plans() -> tuple[dict, dict]:
    canon = verify_plan(CANON)
    mtp = verify_plan(MTP)
    if canon["plan_id"] == mtp["plan_id"]:
        raise SystemExit("canonical and MTP plans have the same plan_id")
    if canon["spec_mtp"] != 0 or mtp["spec_mtp"] != 1:
        raise SystemExit("plan spec.mtp row count is not 0/1 as pre-registered")
    if canon["model"] != mtp["model"] or canon["arch"] != mtp["arch"]:
        raise SystemExit("canonical and MTP plans disagree on model/arch")
    return canon, mtp


# --------------------------------------------------------------------------------------------
# preflight (card/lane checks only in --execute)
# --------------------------------------------------------------------------------------------
def lane_cards() -> list[int]:
    raw = os.environ.get("TILEINFER_LANE_CARDS") or ""
    return [int(x) for x in raw.split(",") if x.strip().isdigit()]


def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def card_state() -> tuple[dict, dict]:
    sys.path.insert(0, str(ROOT / "tools"))
    from device_lane import read_state  # type: ignore

    return read_state()


def assert_cards_free(cards: list[int]) -> dict:
    """A tenant can take a card after preflight; check again immediately before each start."""
    used, procs = card_state()
    for card in cards:
        if procs.get(card):
            raise RuntimeError(f"card {card} has foreign processes {procs[card]}")
        if used.get(card, 10**9) > 16384:
            raise RuntimeError(f"card {card} HBM used {used.get(card)} MB > 16384")
    return {str(c): used.get(c) for c in cards}


def preflight(execute: bool, enc) -> dict:
    if not START.exists():
        raise SystemExit(f"missing start script: {START}")
    prompts = verify_prompts(enc)
    answers = verify_answers()
    canon, mtp = verify_plans()
    checks = {
        "prompt_set": prompts,
        "fixed_answers": answers,
        "plan_canonical": canon,
        "plan_mtp": mtp,
        "start_script": str(START),
        "port": PORT,
        "port_free": port_free(PORT),
    }
    if not checks["port_free"]:
        msg = f"port {PORT} is busy"
        if execute:
            raise SystemExit("preflight FAILED: " + msg)
        checks["port_warning"] = msg

    if execute:
        cards = lane_cards()
        if not cards:
            raise SystemExit(
                "preflight FAILED: no lane. Run under tools/device_lane.py --cards 2 ...; "
                "TILEINFER_LANE_CARDS is empty"
            )
        try:
            hbm_used = assert_cards_free(cards)
        except Exception as exc:  # noqa: BLE001
            raise SystemExit(f"preflight FAILED: {exc}")
        checks["cards"] = cards
        checks["hbm_used_mb"] = hbm_used
    else:
        checks["cards"] = lane_cards()
        checks["note"] = "CPU dry-run: no card was touched; lane checks are execute-only"
    return checks


# --------------------------------------------------------------------------------------------
# HTTP client (streaming for timing, non-streaming fallback for exact token ids)
# --------------------------------------------------------------------------------------------
def _post(port: int, payload: dict, timeout: float) -> urllib.request.Request:
    return urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )


def http_json(port: int, payload: dict, timeout: float = 900.0) -> dict:
    with urllib.request.urlopen(_post(port, payload, timeout), timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def stream_request(port: int, prompt: str, max_tokens: int, model: str) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "seed": 0,
    }
    t0 = time.perf_counter()
    first = None
    last = None
    usage = None
    ids: list[int] = []
    with urllib.request.urlopen(_post(port, payload, 900), timeout=900) as resp:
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
            for ch in obj.get("choices") or []:
                piece = ch.get("text") or ""
                delta_ids = ch.get("token_ids") or []
                ids.extend(int(t) for t in delta_ids)
                if piece or delta_ids:
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    last = now
    end = time.perf_counter()
    if first is None or last is None:
        raise RuntimeError("stream produced no content")
    tokens = int((usage or {}).get("completion_tokens") or len(ids))
    return {
        "ttft_ms": (first - t0) * 1e3,
        "wall_ms": (end - t0) * 1e3,
        "decode_ms": (last - first) * 1e3,
        "completion_tokens": tokens,
        "token_ids": ids,
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
    }


def exact_request(port: int, prompt: str, max_tokens: int, model: str) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
        "return_token_ids": True,
        "seed": 0,
    }
    body = http_json(port, payload)
    ch = (body.get("choices") or [{}])[0]
    return {
        "text": ch.get("text") or "",
        "token_ids": [int(t) for t in (ch.get("token_ids") or [])],
        "usage": body.get("usage") or {},
    }


def health_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:  # noqa: BLE001
        return False


def first_model_id(port: int) -> str:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    items = data.get("data") or []
    if not items:
        raise RuntimeError("/v1/models returned no model")
    return items[0]["id"]


def scrape_metrics(port: int) -> dict[str, float]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=10) as resp:
            body = resp.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        return {}
    out: dict[str, float] = {}
    pat = re.compile(r"^(vllm:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$")
    for line in body.splitlines():
        m = pat.match(line.strip())
        if m:
            out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
    return out


def spec_delta(before: dict, after: dict) -> dict:
    d = {k: after.get(k, 0.0) - before.get(k, 0.0) for k in SPEC_METRICS}
    drafts = d[SPEC_METRICS[0]]
    drafted = d[SPEC_METRICS[1]]
    accepted = d[SPEC_METRICS[2]]
    return {
        "drafts": int(drafts),
        "draft_tokens": int(drafted),
        "accepted_tokens": int(accepted),
        "draft_acceptance_rate": (accepted / drafted * 100.0) if drafted else None,
        "mean_acceptance_length": (1.0 + accepted / drafts) if drafts else None,
    }


def hbm_now() -> dict:
    try:
        used, procs = card_state()
        return {"used_mb": used, "procs": procs}
    except Exception:  # noqa: BLE001
        return {"used_mb": {}, "procs": {}}


# --------------------------------------------------------------------------------------------
# server lifecycle (same group-kill / settle / retry pattern as driver.sh)
# --------------------------------------------------------------------------------------------
def stop_serve(pidfile: pathlib.Path, quiet: float = 6.0) -> None:
    if not pidfile.exists():
        time.sleep(2)
        return
    try:
        pid = int(pidfile.read_text().strip())
    except ValueError:
        pidfile.unlink(missing_ok=True)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGTERM)
    except Exception:  # noqa: BLE001
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except OSError:
            break
        time.sleep(2)
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    pidfile.unlink(missing_ok=True)
    time.sleep(quiet)


def read_tail(path: pathlib.Path, lines: int = 60) -> list[str]:
    try:
        return path.read_text(errors="replace").splitlines()[-lines:]
    except OSError:
        return []


def start_server(arm: str, inst_dir: pathlib.Path, cards: list[int]) -> dict:
    spec = ARM_SPEC[arm]
    plan = CANON if spec["plan"] == "canon" else MTP
    log_path = inst_dir / "serve.log"
    pidfile = inst_dir / "serve.pid"
    metrics = inst_dir / "metrics.json"
    start_out = inst_dir / "start.out"
    env = dict(os.environ)
    # Same rule as driver.sh: every arm starts clean of arm-local TILEINFER_*.
    for key in list(env):
        if key.startswith("TILEINFER_") and key != "TILEINFER_LANE_CARDS":
            env.pop(key)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(c) for c in cards)
    env["PORT"] = str(PORT)
    env["LOG"] = str(log_path)
    env["PIDFILE"] = str(pidfile)
    env["START_TIMEOUT"] = "900"
    env["TILEINFER_METRICS_PATH"] = str(metrics)
    env["TILEINFER_POLICY"] = "tileinfer_first"
    env["TILEINFER_PLAN"] = str(plan["path"])
    if spec["opt_in"]:
        env["TILEINFER_OPT_IN"] = spec["opt_in"]
    if spec["kind"] == "vendor":
        env["TILEINFER_V3"] = "0"
    extra = ("--max-num-seqs 256 --max-num-batched-tokens 8192 "
             "--enable-chunked-prefill")
    if spec["n"] == 2:
        extra += (" --speculative-config "
                  + "'" + json.dumps({"method": "mtp", "num_speculative_tokens": 2},
                                     separators=(",", ":")) + "'")
    env["EXTRA_VLLM_ARGS"] = extra
    assert_cards_free(cards)
    if port_open(PORT):
        raise RuntimeError(f"port {PORT} already in use")

    record = {
        "arm": arm,
        "label": spec["label"],
        "kind": spec["kind"],
        "plan": {"path": str(plan["path"]), "sha256": plan["sha256"],
                 "plan_id": plan["plan_id"], "selections": plan["selections"]},
        "opt_in": spec["opt_in"],
        "spec_n": spec["n"],
        "extra_vllm_args": extra,
        "log": str(log_path),
        "started": False,
        "error": None,
    }
    t0 = time.time()
    try:
        proc = subprocess.run(["bash", str(START)], cwd=str(ROOT), env=env,
                              capture_output=True, text=True, timeout=1200)
        rc = proc.returncode
        stdout, stderr = proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        rc = "timeout"
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
    start_out.write_text(
        f"# arm={arm} extra={extra!r}\n# rc={rc}\n## stdout\n{stdout}\n## stderr\n{stderr}\n",
        encoding="utf-8",
    )
    record["start_s"] = round(time.time() - t0, 1)
    record["start_rc"] = rc
    if rc != 0:
        record["error"] = (stderr.strip().splitlines() or ["<no stderr>"])[-1]
        record["log_tail"] = read_tail(log_path, 80)
        return record
    deadline = time.time() + 120
    while time.time() < deadline:
        if health_ok(PORT):
            break
        time.sleep(1)
    else:
        record["error"] = "start returned 0 but /health never answered"
        record["log_tail"] = read_tail(log_path, 80)
        return record
    record["started"] = True
    record["model"] = first_model_id(PORT)
    record["pid"] = pidfile.read_text().strip() if pidfile.exists() else None
    return record


def port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


# --------------------------------------------------------------------------------------------
# identity assertions
# --------------------------------------------------------------------------------------------
def read_cmdline(pid: int | None) -> list[str]:
    if not pid:
        return []
    try:
        raw = pathlib.Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return []
    return [x.decode("utf-8", "replace") for x in raw.split(b"\0") if x]


def flag_value(args: list[str], name: str) -> str | None:
    for i, a in enumerate(args):
        if a == name and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def parse_identity(arm: str, inst_dir: pathlib.Path, record: dict) -> dict:
    spec = ARM_SPEC[arm]
    log_path = inst_dir / "serve.log"
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    lines = text.splitlines()
    plan_line = next((ln for ln in lines if ln.startswith("tileinfer plan:")), "")
    bridge_line = next((ln for ln in lines if "TileInfer v3 bridge" in ln), "")
    feature_line = next((ln for ln in lines if "features hc_mix=" in ln), "")
    config_line = next((ln for ln in lines if " with config:" in ln), "")
    chunk_line = next((ln for ln in lines if "Chunked prefill is enabled" in ln), "")
    spec_m = re.search(r"speculative_config=(.*?), tokenizer=", config_line)
    spec_text = spec_m.group(1) if spec_m else ""
    pid = int(record["pid"]) if record.get("pid") and str(record["pid"]).isdigit() else None
    cmd = read_cmdline(pid)
    features = {
        "tileinfer_lines": sum(1 for ln in lines if ln.startswith("[tileinfer]")),
        "plan_line": plan_line,
        "plan_line_id": (re.search(r"plan_id=([0-9a-f]+)", plan_line).group(1)
                         if re.search(r"plan_id=([0-9a-f]+)", plan_line) else None),
        "bridge_line": bridge_line,
        "bridge_plan_id": (re.search(r"plan=([0-9a-f]+)", bridge_line).group(1)
                           if re.search(r"plan=([0-9a-f]+)", bridge_line) else None),
        "bridge_selections": (int(re.search(r"selections=(\d+)", bridge_line).group(1))
                              if re.search(r"selections=(\d+)", bridge_line) else None),
        "feature_line": feature_line,
        "hc_mix_mode": (re.search(r"hc_mix=installed\(mode=([^;)]+)", feature_line).group(1)
                        if re.search(r"hc_mix=installed\(mode=([^;)]+)", feature_line) else None),
        "mtp_compat": "mtp_compat=installed" in feature_line,
        "speculative_config": spec_text or None,
        # vLLM's SpeculativeConfig repr says `num_spec_tokens=`, while the CLI flag is
        # `--speculative-config ... num_speculative_tokens`.  Accept both spellings.
        "spec_n": (int(re.search(r"num_spec(?:ulative)?_tokens=(\d+)", spec_text).group(1))
                   if re.search(r"num_spec(?:ulative)?_tokens=(\d+)", spec_text) else None),
        "config_line_present": bool(config_line),
        "chunk_line": chunk_line,
        "max_num_seqs": flag_value(cmd, "--max-num-seqs"),
        "max_num_batched_tokens": flag_value(cmd, "--max-num-batched-tokens"),
        "enable_chunked_prefill": "--enable-chunked-prefill" in cmd,
        "cmd_spec": flag_value(cmd, "--speculative-config"),
        "cmdline": cmd,
    }
    failures: list[str] = []
    # File identity is authoritative; the log is the cross-check.
    plan_path = pathlib.Path(record["plan"]["path"])
    actual_sha = sha256_file(plan_path) if plan_path.exists() else None
    if actual_sha != record["plan"]["sha256"]:
        failures.append(f"plan file sha256={actual_sha} != {record['plan']['sha256']}")
    if spec["kind"] == "vendor":
        if features["tileinfer_lines"] != 0:
            failures.append(f"vendor arm has {features['tileinfer_lines']} [tileinfer] lines")
        if features["speculative_config"] not in (None, "None"):
            failures.append(f"vendor arm speculative_config={features['speculative_config']!r}")
    else:
        if features["tileinfer_lines"] == 0:
            failures.append("ours arm has no [tileinfer] lines")
        if not feature_line:
            failures.append("features line missing")
        if features["hc_mix_mode"] is None:
            failures.append("hc_mix not installed")
    if features["plan_line_id"] != record["plan"]["plan_id"]:
        failures.append(f"log plan_id={features['plan_line_id']} != {record['plan']['plan_id']}")
    if spec["kind"] != "vendor":
        if features["bridge_plan_id"] != record["plan"]["plan_id"]:
            failures.append(f"bridge plan={features['bridge_plan_id']} != {record['plan']['plan_id']}")
        if features["bridge_selections"] != record["plan"]["selections"]:
            failures.append(f"bridge selections={features['bridge_selections']} != {record['plan']['selections']}")
    if spec["n"] is None:
        if features["speculative_config"] not in (None, "None"):
            failures.append(f"expected speculative_config=None, got {features['speculative_config']!r}")
    else:
        if features["spec_n"] != spec["n"]:
            failures.append(f"speculative_config n={features['spec_n']} != {spec['n']}")
        if not features["mtp_compat"]:
            failures.append("mtp_compat is not installed")
    if features["max_num_seqs"] != "256":
        failures.append(f"max_num_seqs={features['max_num_seqs']!r} != '256'")
    if features["max_num_batched_tokens"] != "8192":
        failures.append(f"max_num_batched_tokens={features['max_num_batched_tokens']!r} != '8192'")
    if not features["enable_chunked_prefill"]:
        failures.append("enable_chunked_prefill is not on")
    if "max_num_batched_tokens=8192" not in chunk_line:
        failures.append(f"chunked-prefill log line missing 8192: {chunk_line[:120]!r}")
    return {"features": features, "failures": failures}


# --------------------------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------------------------
def run_burst(port: int, prompts: list[dict], model: str) -> dict:
    # One discarded warm-up request so graph capture is not charged to prompt 0.
    stream_request(port, prompts[0]["text"], 32, model)
    before = scrape_metrics(port)
    hbm_before = hbm_now().get("used_mb") or {}
    rows = []
    for p in prompts:
        try:
            r = stream_request(port, p["text"], OUT_TOKENS, model)
        except Exception as exc:  # noqa: BLE001
            rows.append({"id": p["id"], "error": f"{type(exc).__name__}: {exc}"})
            continue
        ids = r["token_ids"]
        if len(ids) != r["completion_tokens"]:
            # Streaming deltas were not returned by this build; take one exact request.
            exact = exact_request(port, p["text"], OUT_TOKENS, model)
            ids = exact["token_ids"]
            if not ids:
                rows.append({"id": p["id"], "error": "no token_ids from stream or exact request"})
                continue
        ttft = r["ttft_ms"]
        tpot = (r["decode_ms"] / (r["completion_tokens"] - 1)
                if r["completion_tokens"] > 1 else None)
        rows.append({
            "id": p["id"],
            "category": p["category"],
            "length": p["length"],
            "language": p["language"],
            "ttft_ms": round(ttft, 3),
            "tpot_ms": round(tpot, 3) if tpot is not None else None,
            "completion_tokens": r["completion_tokens"],
            "wall_ms": round(r["wall_ms"], 3),
            "prompt_tokens": r["prompt_tokens"],
            "token_ids": ids,
            "text_sha256": sha256_text("".join(str(t) + "," for t in ids)),
        })
    after = scrape_metrics(port)
    hbm_after = hbm_now().get("used_mb") or {}
    ok = [r for r in rows if "error" not in r and r.get("tpot_ms") is not None]
    hbm_peak = {}
    for card in (lane_cards() or []):
        vals = [v for v in (hbm_before.get(card), hbm_after.get(card)) if v is not None]
        hbm_peak[str(card)] = max(vals) if vals else None
    wall_s = sum(r.get("wall_ms", 0.0) for r in rows if "error" not in r) / 1e3
    return {
        "requests": len(prompts),
        "ok": len(ok),
        "errors": [r for r in rows if "error" in r],
        "rows": rows,
        "tpot_p50_ms": pct([r["tpot_ms"] for r in ok], 0.50),
        "tpot_mean_ms": round(statistics.fmean([r["tpot_ms"] for r in ok]), 3) if ok else None,
        "ttft_p50_ms": pct([r["ttft_ms"] for r in ok], 0.50),
        "out_tokens_per_s": (round(sum(r["completion_tokens"] for r in rows
                                      if "error" not in r) / wall_s, 2) if wall_s else None),
        "hbm_peak_mb": hbm_peak,
        "hbm_before_mb": hbm_before,
        "hbm_after_mb": hbm_after,
        "spec": spec_delta(before, after),
        "metrics_before": before,
        "metrics_after": after,
    }


def run_fixed_answers(port: int, answers: list[dict], model: str) -> list[dict]:
    out = []
    for item in answers:
        try:
            body = http_json(port, {
                "model": model,
                "prompt": item["question"],
                "max_tokens": item["max_tokens"],
                "temperature": 0.0,
                "stream": False,
                "seed": 0,
            })
            text = ((body.get("choices") or [{}])[0].get("text") or "")
            out.append({
                "id": item["id"],
                "text": text,
                "correct": score_answer(item, text),
            })
        except Exception as exc:  # noqa: BLE001
            out.append({"id": item["id"], "text": "", "error": f"{type(exc).__name__}: {exc}",
                        "correct": False})
    return out


def run_instance(round_idx: int, slot: int, arm: str, out: pathlib.Path,
                 cards: list[int], prompts: list[dict], answers: list[dict]) -> dict:
    inst = out / f"r{round_idx:02d}_s{slot}_{arm}"
    inst.mkdir(parents=True, exist_ok=True)
    log(f"round {round_idx} slot {slot} arm {arm} -> {inst}")
    stop_serve(inst / "serve.pid")
    try:
        rec = start_server(arm, inst, cards)
    except Exception as exc:  # noqa: BLE001 - a failed start is an instance failure, not a crash
        rec = {"started": False, "error": f"{type(exc).__name__}: {exc}"}
    if not rec["started"]:
        log(f"  start failed: {rec.get('error')}; retry once after 25 s")
        stop_serve(inst / "serve.pid")
        time.sleep(25)
        try:
            rec = start_server(arm, inst, cards)
        except Exception as exc:  # noqa: BLE001
            rec = {"started": False, "error": f"{type(exc).__name__}: {exc}"}
    if not rec["started"]:
        rec.update({"round": round_idx, "slot": slot, "valid": False,
                    "identity_failures": ["start failed after retry"]})
        write_json(inst / "instance.json", rec)
        return rec
    try:
        identity = parse_identity(arm, inst, rec)
        rec["identity"] = identity
        rec["identity_failures"] = identity["failures"]
        if identity["failures"]:
            rec.update({"round": round_idx, "slot": slot, "valid": False})
            (inst / "identity.txt").write_text(
                "\n".join(f"{k}={v}" for k, v in identity["features"].items())
                + "\nfailures=" + "; ".join(identity["failures"]) + "\n",
                encoding="utf-8")
            write_json(inst / "instance.json", rec)
            return rec
        burst = run_burst(PORT, prompts, rec["model"])
        rec["burst"] = burst
        write_json(inst / "burst.json", burst)
        if burst["ok"] != 24:
            rec.update({"round": round_idx, "slot": slot, "valid": False,
                        "identity_failures": [
                            f"only {burst['ok']}/24 prompts produced a timed token stream"]})
            write_json(inst / "instance.json", rec)
            return rec
        write_json(inst / "metrics_before.json", burst.get("metrics_before") or {})
        write_json(inst / "metrics_after.json", burst.get("metrics_after") or {})
        # Parse the engine's own periodic line (vllm/v1/spec_decode/metrics.py:120) *before*
        # the fixed-answer requests, so the number describes the 24-prompt burst, not the QA
        # set.  It is the cross-check on the Prometheus deltas.
        text = (inst / "serve.log").read_text(errors="replace")
        al = re.findall(r"Mean acceptance length:\s*([\d.]+)", text)
        ar = re.findall(r"Avg Draft acceptance rate:\s*([\d.]+)%", text)
        rec["acceptance_log"] = {
            "mean_acceptance_length": float(al[-1]) if al else None,
            "draft_acceptance_rate": float(ar[-1]) if ar else None,
            "lines": len(al),
        }
        rec["fixed_answers"] = run_fixed_answers(PORT, answers, rec["model"])
        write_json(inst / "fixed_answers.json", rec["fixed_answers"])
        fixed_errors = [x for x in rec["fixed_answers"] if "error" in x]
        if len(rec["fixed_answers"]) != len(answers) or fixed_errors:
            rec.update({"round": round_idx, "slot": slot, "valid": False,
                        "identity_failures": [
                            f"fixed answers incomplete: {len(rec['fixed_answers'])}/{len(answers)}, "
                            f"errors={len(fixed_errors)}"]})
            write_json(inst / "instance.json", rec)
            return rec
        rec["identity_after"] = parse_identity(arm, inst, rec)
        rec["valid"] = True
        rec["round"] = round_idx
        rec["slot"] = slot
        (inst / "identity.txt").write_text(
            "\n".join(f"{k}={v}" for k, v in rec["identity"]["features"].items())
            + "\nfailures=" + ("none" if not rec["identity_failures"]
                                else "; ".join(rec["identity_failures"])) + "\n",
            encoding="utf-8")
        write_json(inst / "instance.json", rec)
        return rec
    except Exception as exc:  # noqa: BLE001 - one bad instance must not kill the campaign
        rec.update({"round": round_idx, "slot": slot, "valid": False,
                    "identity_failures": [f"exception: {type(exc).__name__}: {exc}"],
                    "log_tail": read_tail(inst / "serve.log", 80)})
        write_json(inst / "instance.json", rec)
        return rec
    finally:
        stop_serve(inst / "serve.pid")


# The skeleton above records per-instance JSON.  The functions below implement the
# aggregation and the pre-registered verdict; they are exercised by --dry-run only
# through their pure helpers, so a schema error surfaces before a card is spent.
# --------------------------------------------------------------------------------------------
def equality_stats(rounds: list[dict], arm_label: str) -> dict:
    """Compare one arm against H1 in the same round, prompt by prompt."""
    details = []
    for rnd in rounds:
        h = rnd.get("H1")
        a = rnd.get(arm_label)
        if not h or not a or not h.get("valid") or not a.get("valid"):
            continue
        hrows = {x["id"]: x for x in h["burst"]["rows"] if "token_ids" in x}
        arows = {x["id"]: x for x in a["burst"]["rows"] if "token_ids" in x}
        for pid, hr in hrows.items():
            ar = arows.get(pid)
            if not ar:
                continue
            hi, ai = hr["token_ids"], ar["token_ids"]
            eq = hi == ai
            first = next((i for i, (x, y) in enumerate(zip(hi, ai)) if x != y),
                         min(len(hi), len(ai)) if len(hi) != len(ai) else None)
            recon = None
            if not eq and first is not None and len(hi) == len(ai):
                # A non-empty identical suffix: j == len would be the empty suffix and
                # would falsely "reconverge" a divergence at the last token.
                for j in range(first + 1, len(hi)):
                    if hi[j:] == ai[j:]:
                        recon = j
                        break
            details.append({"round": rnd["round"], "id": pid, "equal": eq,
                            "first_diff": first, "reconverged_at": recon,
                            "reconverge_delta": (recon - first) if recon is not None and first is not None else None})
    per_prompt: dict[str, dict] = {}
    for d in details:
        s = per_prompt.setdefault(d["id"], {"id": d["id"], "equal_all": True,
                                            "worst_reconverge": None, "rounds": 0})
        s["rounds"] += 1
        s["equal_all"] = s["equal_all"] and d["equal"]
        if d["reconverge_delta"] is not None:
            s["worst_reconverge"] = max(s["worst_reconverge"] or 0, d["reconverge_delta"])
    divergent = [s for s in per_prompt.values() if not s["equal_all"]]
    return {
        "total_prompt_rounds": len(details),
        "prompts": len(per_prompt),
        "divergent_prompts": [s["id"] for s in divergent],
        "divergence_count": len(divergent),
        "divergence_rate": (len(divergent) / len(per_prompt)) if per_prompt else None,
        "all_reconverged_within_64": all(
            s["worst_reconverge"] is not None and s["worst_reconverge"] <= RECONVERGE_MAX
            for s in divergent),
        "details": details,
        "per_prompt": list(per_prompt.values()),
    }


def fixed_quality(rounds: list[dict]) -> dict:
    """Majority per item across valid rounds for each arm label."""
    items = {}
    for rnd in rounds:
        for label in ("H1", "M1", "M2"):
            rec = rnd.get(label)
            if not rec or not rec.get("valid"):
                continue
            for row in rec["fixed_answers"]:
                it = items.setdefault(row["id"], {"id": row["id"], "H1": [], "M1": [], "M2": []})
                it[label].append(bool(row["correct"]))
    out = {"items": [], "correct": {}, "flips": []}
    for label in ("H1", "M1", "M2"):
        out["correct"][label] = 0
    for it in items.values():
        maj = {}
        for label in ("H1", "M1", "M2"):
            vals = it[label]
            maj[label] = (sum(vals) > len(vals) / 2) if vals else None
        it["majority"] = maj
        for label in ("H1", "M1", "M2"):
            if maj[label]:
                out["correct"][label] += 1
        if maj.get("H1") and maj.get("M1") is False:
            out["flips"].append(it["id"])
        if maj.get("H1") and maj.get("M2") is False:
            out.setdefault("flips_m2", []).append(it["id"])
        out["items"].append(it)
    out["h_correct"] = out["correct"]["H1"]
    out["m1_correct"] = out["correct"]["M1"]
    out["m2_correct"] = out["correct"]["M2"]
    out["no_net_loss"] = out["m1_correct"] >= out["h_correct"]
    out["no_h_to_m1_flip"] = len(out["flips"]) == 0
    out["no_h_to_m2_flip"] = len(out.get("flips_m2", [])) == 0
    return out


def ttft_bands(rounds: list[dict], label: str) -> dict:
    out = {}
    for band in BANDS:
        h_vals, a_vals = [], []
        for rnd in rounds:
            h, a = rnd.get("H1"), rnd.get(label)
            if not h or not a or not h.get("valid") or not a.get("valid"):
                continue
            hb = [r["ttft_ms"] for r in h["burst"]["rows"] if r.get("length") == band and "error" not in r]
            ab = [r["ttft_ms"] for r in a["burst"]["rows"] if r.get("length") == band and "error" not in r]
            if hb and ab:
                h_vals.append(median(hb))
                a_vals.append(median(ab))
        if not h_vals or not a_vals:
            out[band] = {"regression_pct": None, "regression_ms": None, "ok": False}
            continue
        hm, am = median(h_vals), median(a_vals)
        pct_v = (am - hm) / hm if hm else None
        out[band] = {"h_ms": round(hm, 3), "arm_ms": round(am, 3),
                     "regression_pct": round(pct_v, 4) if pct_v is not None else None,
                     "regression_ms": round(am - hm, 3),
                     "ok": (pct_v is not None and pct_v <= TTFT_MAX_PCT
                            and (am - hm) <= TTFT_MAX_MS)}
    return out


def tpot_stats(rounds: list[dict], label: str) -> dict:
    per_round = []
    for rnd in rounds:
        h, a = rnd.get("H1"), rnd.get(label)
        if not h or not a or not h.get("valid") or not a.get("valid"):
            continue
        hrows = {x["id"]: x for x in h["burst"]["rows"] if x.get("tpot_ms")}
        arows = {x["id"]: x for x in a["burst"]["rows"] if x.get("tpot_ms")}
        pairs = [((hrows[i]["tpot_ms"] - arows[i]["tpot_ms"]) / hrows[i]["tpot_ms"], i)
                 for i in hrows if i in arows]
        if not pairs:
            continue
        rel = median([p[0] for p in pairs])
        per_round.append({"round": rnd["round"], "relative": rel,
                          "h_tpot": median([hrows[i]["tpot_ms"] for i in hrows]),
                          "arm_tpot": median([arows[i]["tpot_ms"] for i in arows])})
    vals = [r["relative"] for r in per_round]
    return {
        "rounds": per_round,
        "median_relative": median(vals),
        "positive_rounds": sum(1 for v in vals if v > 0),
        "n": len(vals),
        "sign_p": binom_sf(sum(1 for v in vals if v > 0), len(vals)) if vals else None,
    }


def aa_stats(rounds: list[dict]) -> dict:
    pcts, abss, eq = [], [], True
    for rnd in rounds:
        h1, h2 = rnd.get("H1"), rnd.get("H2")
        if not h1 or not h2 or not h1.get("valid") or not h2.get("valid"):
            continue
        r1 = {x["id"]: x for x in h1["burst"]["rows"] if x.get("tpot_ms")}
        r2 = {x["id"]: x for x in h2["burst"]["rows"] if x.get("tpot_ms")}
        pp = [abs((r2[i]["tpot_ms"] - r1[i]["tpot_ms"]) / r1[i]["tpot_ms"])
              for i in r1 if i in r2]
        aa = [abs(r2[i]["tpot_ms"] - r1[i]["tpot_ms"]) for i in r1 if i in r2]
        if pp:
            pcts.append(median(pp))
            abss.append(median(aa))
        ids1 = {x["id"]: x.get("token_ids") for x in h1["burst"]["rows"]}
        ids2 = {x["id"]: x.get("token_ids") for x in h2["burst"]["rows"]}
        eq = eq and all(ids1.get(k) is not None and ids1.get(k) == ids2.get(k)
                        for k in ids1)
    return {
        "pct_median": median(pcts),
        "ms_median": median(abss),
        "token_ids_all_equal": eq,
        "ok": (bool(pcts) and median(pcts) <= AA_MAX_PCT
               and median(abss) <= AA_MAX_MS and eq),
    }


def decide(rounds: list[dict]) -> dict:
    valid = [r for r in rounds if r.get("valid")]
    aa = aa_stats(valid)
    m1 = tpot_stats(valid, "M1")
    m2 = tpot_stats(valid, "M2")
    v = tpot_stats(valid, "V")
    eq1 = equality_stats(valid, "M1")
    eq2 = equality_stats(valid, "M2")
    fq = fixed_quality(valid)
    tt1 = ttft_bands(valid, "M1")
    tt2 = ttft_bands(valid, "M2")
    hbm1 = {}
    for rnd in valid:
        h1, m1r = rnd.get("H1"), rnd.get("M1")
        if h1 and m1r and h1.get("valid") and m1r.get("valid"):
            for card, peak in (m1r["burst"].get("hbm_peak_mb") or {}).items():
                base = (h1["burst"].get("hbm_peak_mb") or {}).get(card)
                if peak is not None and base is not None:
                    hbm1[card] = max(hbm1.get(card, 0), peak - base)
    r1 = {
        "valid_rounds": len(valid),
        "aa": aa,
        "ok": len(valid) >= MIN_VALID_ROUNDS and aa["ok"],
    }
    r2 = {
        "median_relative": m1["median_relative"],
        "positive_rounds": m1["positive_rounds"],
        "n": m1["n"],
        "sign_p": m1["sign_p"],
        "ok": (m1["median_relative"] is not None
               and m1["median_relative"] >= TPOT_MIN_GAIN
               and m1["positive_rounds"] >= MIN_VALID_ROUNDS
               and (m1["sign_p"] or 1.0) < 0.01),
    }
    r3 = {
        "h_correct": fq["h_correct"], "m1_correct": fq["m1_correct"],
        "flips": fq["flips"], "divergence_count": eq1["divergence_count"],
        "prompts_compared": eq1["prompts"],
        "items_scored": len(fq["items"]),
        "ok": (fq["no_net_loss"] and fq["no_h_to_m1_flip"]
               and eq1["divergence_count"] <= DIVERGENCE_MAX
               and eq1["prompts"] == 24 and len(fq["items"]) == 20),
    }
    r4 = {"ok": eq1["all_reconverged_within_64"], "detail": eq1["per_prompt"]}
    r5 = {"bands": tt1, "ok": all(b.get("ok") for b in tt1.values())}
    r6 = {"hbm_delta_mb": hbm1,
          "ok": bool(hbm1) and all(v <= 1024 for v in hbm1.values())}
    n1 = all(x["ok"] for x in (r1, r2, r3, r4, r5, r6))

    hbm = {}
    for rnd in valid:
        h1, m2r = rnd.get("H1"), rnd.get("M2")
        if h1 and m2r and h1.get("valid") and m2r.get("valid"):
            for card, peak in (m2r["burst"].get("hbm_peak_mb") or {}).items():
                base = (h1["burst"].get("hbm_peak_mb") or {}).get(card)
                if peak is not None and base is not None:
                    hbm[card] = max(hbm.get(card, 0), peak - base)
    n2_extra = {
        "tpot_vs_m1_relative": (
            None if not (m1["median_relative"] is not None
                         and m2["median_relative"] is not None
                         and m1["median_relative"] < 1)
            else (m2["median_relative"] - m1["median_relative"])
            / (1 - m1["median_relative"])),
        "hbm_delta_mb": hbm,
        "quality_ok": (fq["m2_correct"] >= fq["h_correct"] and fq["no_h_to_m2_flip"]
                       and eq2["divergence_count"] <= DIVERGENCE_MAX
                       and eq2["all_reconverged_within_64"]),
        "ttft_ok": all(b.get("ok") for b in tt2.values()),
    }
    hbm_ok = bool(hbm) and all(v <= 2048 for v in hbm.values()) and r6["ok"]
    n2 = bool(n1 and n2_extra["quality_ok"] and n2_extra["ttft_ok"]
              and n2_extra["tpot_vs_m1_relative"] is not None
              and n2_extra["tpot_vs_m1_relative"] >= 0.05
              and hbm_ok)
    return {
        "question": "should spec.mtp be enabled by default?",
        "enable_n1": n1,
        "enable_n2": bool(n2),
        "gates": {"R1": r1, "R2": r2, "R3": r3, "R4": r4, "R5": r5, "R6": r6,
                  "n2_extra": n2_extra},
        "numbers": {"v": v, "m1": m1, "m2": m2, "aa": aa,
                    "equality_v": equality_stats(valid, "V"),
                    "equality_m1": eq1, "equality_m2": eq2,
                    "fixed": fq, "ttft_m1": tt1, "ttft_m2": tt2},
    }


def run_all(out: pathlib.Path, cards: list[int]) -> dict:
    enc = tokenizer()
    prompts = load_jsonl(PROMPTS)
    answers = load_jsonl(ANSWERS)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "preflight.json", preflight(True, enc))
    rounds: list[dict] = []
    fail_streak: dict[str, int] = {}
    aa_bad_streak = 0
    for r in range(1, ROUNDS + 1):
        order = ROTATIONS[(r - 1) % len(ROTATIONS)]
        rd = {"round": r, "order": list(order)}
        for slot, arm in enumerate(order):
            try:
                rec = run_instance(r, slot, arm, out, cards, prompts, answers)
            except Exception as exc:  # noqa: BLE001
                rec = {"round": r, "slot": slot, "arm": arm, "valid": False,
                       "identity_failures": [f"runner: {type(exc).__name__}: {exc}"]}
            rd[arm] = rec
            if rec.get("valid"):
                fail_streak[arm] = 0
            else:
                fail_streak[arm] = fail_streak.get(arm, 0) + 1
                if arm in ("H1", "H2", "M1") and fail_streak[arm] >= 2:
                    rd["stopped"] = f"{arm} failed twice in a row; STOP-2"
                    break
        if rd.get("stopped"):
            rounds.append(rd)
            write_json(out / "rounds" / f"r{r:02d}.json", rd)
            break
        # A/A decides whether the round enters the statistics.
        h1, h2 = rd.get("H1"), rd.get("H2")
        m1 = rd.get("M1")
        if h1 and h2 and h1.get("valid") and h2.get("valid"):
            ids1 = {x["id"]: x.get("token_ids") for x in h1["burst"]["rows"]}
            ids2 = {x["id"]: x.get("token_ids") for x in h2["burst"]["rows"]}
            aa_eq = all(ids1.get(k) == ids2.get(k) for k in ids1)
            tmp = aa_stats([{"H1": h1, "H2": h2}])
            rd["valid"] = bool(m1 and m1.get("valid") and aa_eq and tmp["ok"])
            rd["aa"] = tmp
            aa_bad_streak = 0 if tmp["ok"] else aa_bad_streak + 1
        else:
            rd["valid"] = False
            aa_bad_streak += 1
        if aa_bad_streak >= 2:
            rd["stopped"] = "two consecutive A/A failures; STOP-3"
        if m1 and m1.get("valid"):
            acc = m1.get("acceptance_log") or {}
            sp = (m1.get("burst") or {}).get("spec") or {}
            rate = acc.get("draft_acceptance_rate")
            if rate is None:
                rate = sp.get("draft_acceptance_rate")
            al = acc.get("mean_acceptance_length")
            if al is None:
                al = sp.get("mean_acceptance_length")
            if rate is not None and (rate < 80.0 or (al is not None and al < 1.5)):
                rd["stopped"] = ("M1 acceptance collapsed below the natural-text floor "
                                 f"(rate={rate:.1f}%, length={al}); STOP-5")
        rounds.append(rd)
        write_json(out / "rounds" / f"r{r:02d}.json", rd)
        log(f"round {r}: valid={rd['valid']}")
        if rd.get("stopped"):
            break
    stop_reason = next((r.get("stopped") for r in rounds if r.get("stopped")), None)
    decision = decide(rounds)
    decision["measurement_valid"] = stop_reason is None
    if stop_reason:
        decision["enable_n1"] = False
        decision["enable_n2"] = False
        decision["stop_reason"] = stop_reason
    summary = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "rounds_requested": ROUNDS, "rounds_run": len(rounds),
               "rounds_valid": sum(1 for r in rounds if r.get("valid")),
               "stopped": stop_reason,
               "prompts": str(PROMPTS), "answers": str(ANSWERS),
               "plans": {"canonical": canon_summary(), "mtp": mtp_summary()},
               "decision": decision}
    write_json(out / "summary.json", summary)
    return summary


def canon_summary() -> dict:
    return {"path": str(CANON_PLAN), "sha256": CANON["sha256"],
            "plan_id": CANON["plan_id"], "selections": CANON["selections"]}


def mtp_summary() -> dict:
    return {"path": str(MTP_PLAN), "sha256": MTP["sha256"],
            "plan_id": MTP["plan_id"], "selections": MTP["selections"]}


# --------------------------------------------------------------------------------------------
# dry-run
# --------------------------------------------------------------------------------------------
def synthetic_rounds() -> list[dict]:
    ids = list(range(100, 228))

    def burst(tpot: float, ttft: float = 100.0, bad: int | None = None) -> dict:
        rows = []
        for i in range(24):
            length = "short" if i < 8 else "medium" if i < 16 else "long"
            tok = list(ids)
            if bad is not None and i == bad:
                tok[50:60] = [999] * 10
            rows.append({"id": f"p{i}", "category": "prose", "length": length,
                         "language": "en", "ttft_ms": ttft, "tpot_ms": tpot,
                         "completion_tokens": 128, "token_ids": tok,
                         "wall_ms": ttft + 128 * tpot})
        return {"rows": rows, "ok": 24, "hbm_peak_mb": {"0": 1000}}

    def fixed() -> list[dict]:
        return [{"id": f"q{i}", "correct": True} for i in range(20)]

    rounds = []
    for r in range(1, 12):
        rounds.append({
            "round": r, "valid": True,
            "H1": {"valid": True, "burst": burst(10.0), "fixed_answers": fixed()},
            "H2": {"valid": True, "burst": burst(10.05), "fixed_answers": fixed()},
            "M1": {"valid": True, "burst": burst(6.7, bad=3), "fixed_answers": fixed()},
            "M2": {"valid": True, "burst": burst(6.3), "fixed_answers": fixed()},
        })
    for rd in rounds:
        rd["M2"]["burst"]["hbm_peak_mb"] = {"0": 1536}
    return rounds


def selftest_decision() -> dict:
    """Exercise the pre-registered arithmetic on CPU with a known-good synthetic table."""
    good = decide(synthetic_rounds())
    if not good["enable_n1"] or not good["enable_n2"]:
        raise SystemExit(f"decision selftest FAILED on known-good data: "
                         f"n1={good['enable_n1']} n2={good['enable_n2']}")
    slow = synthetic_rounds()
    for rd in slow:
        for row in rd["M1"]["burst"]["rows"]:
            row["tpot_ms"] = 9.5
    if decide(slow)["enable_n1"]:
        raise SystemExit("decision selftest FAILED: a 5% TPOT gain must not enable n=1")
    dirty = synthetic_rounds()
    for rd in dirty:
        for i in (1, 2, 3):
            rd["M1"]["burst"]["rows"][i]["token_ids"] = list(range(100, 228))
            rd["M1"]["burst"]["rows"][i]["token_ids"][50] = 999
    if decide(dirty)["enable_n1"]:
        raise SystemExit("decision selftest FAILED: 3/24 divergences must not enable n=1")
    return {"known_good": {"enable_n1": True, "enable_n2": True},
            "5pct_tpot": {"enable_n1": False},
            "3_of_24_divergence": {"enable_n1": False}}


def print_dry_run(checks: dict, out: pathlib.Path) -> int:
    prompts = checks["prompt_set"]
    answers = checks["fixed_answers"]
    print("P7 dry-run (CPU only, no card, no server)\n")
    print(f"prompt set : {prompts['path']}")
    print(f"             sha256={prompts['sha256'][:16]}  n={prompts['count']}  "
          f"tokens {prompts['min']}..{prompts['max']}")
    print(f"             categories={prompts['by_category']}")
    print(f"             languages={prompts['by_language']}  lengths={prompts['by_length']}")
    for cat in CATEGORIES:
        row = "  ".join(f"{l}:{prompts['tokens'][cat][l]}" for l in BANDS)
        print(f"             {cat:8s} {row}")
    print(f"fixed QA   : {answers['path']}")
    print(f"             sha256={answers['sha256'][:16]}  n={answers['count']}  "
          f"{answers['by_language']}  {answers['by_kind']}")
    for name, key in (("canonical", "plan_canonical"), ("mtp", "plan_mtp")):
        p = checks[key]
        print(f"plan {name:9s}: {p['path']}")
        print(f"             sha256={p['sha256']}  plan_id={p['plan_id']}  "
              f"selections={p['selections']}  spec.mtp={p['spec_mtp']}")
    print(f"schedule   : {ROUNDS} rounds x 5 starts = {ROUNDS * 5} starts; "
          f"valid rounds required >= {MIN_VALID_ROUNDS}")
    for i, order in enumerate(ROTATIONS):
        print(f"             rotation {i}: {' '.join(order)}")
    print(f"identity   : plan file sha256+id+selections, log plan_id, speculative_config, "
          f"[tileinfer] lines, hc_mix, mtp_compat,")
    print(f"             max_num_seqs=256, max_num_batched_tokens=8192, "
          f"enable_chunked_prefill=True (cmdline + log)")
    print(f"metrics    : TPOT, TTFT, tok/s, acceptance length+rate, exact token ids, "
          f"fixed-answer exact match")
    print(f"decision   : R1 identity/A-A, R2 TPOT >= {TPOT_MIN_GAIN:.0%}, "
          f"R3 quality + divergence <= {DIVERGENCE_MAX}/24,")
    print(f"             R4 reconverge <= {RECONVERGE_MAX} tokens, "
          f"R5 TTFT <= +{TTFT_MAX_PCT:.0%} and <= {TTFT_MAX_MS:.0f} ms, "
          f"R6 HBM <= 1 GiB")
    print(f"preflight  : port {PORT} free={checks['port_free']}  "
          f"cards={checks.get('cards') or 'none (dry-run)'}")
    print(f"             {checks.get('note', '')}")
    if checks.get("port_warning"):
        print(f"warning    : {checks['port_warning']} (execute would refuse)")
    try:
        st = selftest_decision()
        print(f"selftest   : PASS  {st}")
    except SystemExit as exc:
        print(f"selftest   : FAIL  {exc}")
        return 1
    print("\nRESULT: PASS (dry-run; nothing was started, no device was touched)")
    print(f"artifact   : {out / 'dry_run.json'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true",
                      help="validate prompts, plans, answers, schedule on CPU")
    mode.add_argument("--execute", action="store_true",
                      help="run the protocol; requires TILEINFER_LANE_CARDS")
    ap.add_argument("--out", default=None, help="artifact directory")
    a = ap.parse_args()
    out = pathlib.Path(a.out) if a.out else (
        DEFAULT_OUT if a.dry_run else ROOT / ".work/qwen4/p7_run")
    enc = tokenizer()
    checks = preflight(execute=a.execute, enc=enc)
    if a.dry_run:
        write_json(out / "dry_run.json", checks)
        return print_dry_run(checks, out)
    cards = checks["cards"]
    summary = run_all(out, cards)
    print(json.dumps({"enable_n1": summary["decision"]["enable_n1"],
                      "enable_n2": summary["decision"]["enable_n2"],
                      "summary": str(out / "summary.json")}, ensure_ascii=False))
    return 0 if summary["decision"]["enable_n1"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except KeyboardInterrupt:
        sys.exit(130)
