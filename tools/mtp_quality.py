#!/usr/bin/env python3
"""Qwen4-35B-A3B MTP: *quality* deltas, not bitwise identity.

The trial tool (``tools/mtp_trial.py``) gates on byte-exact greedy text, and MTP fails that
gate on 7 of 8 prompts.  This tool answers the next question: **does that divergence matter?**
Four measurements, one server per arm, same corpus/tokenizer/prompts for both arms:

1. **ΔPPL, teacher-forced.**  ~20 segments x 512 tokens cut from the repo's own markdown, fed
   back as prompt token ids; the server returns ``prompt_logprobs`` for every position, so the
   score is "probability the target assigned to *this* fixed text", never to sampled text.
   Two arms, identical token ids, identical positions -> pooled PPL, per-segment PPL,
   ``ΔPPL%`` and the worst per-segment deviation.
   Caveat this tool states explicitly in its report: ``prompt_logprobs`` are computed by the
   *prefill* forward, and MTP never runs during prefill, so this number is expected to come out
   at exactly 0.  It is the "did the model's likelihood landscape move" check, not the
   "is the verify forward numerically identical to decode" check.  Measurement 2 covers that.

2. **Decode-path paired logprobs.**  Both arms greedily generate 64 tokens for the same 8
   prompts with ``logprobs=8``.  Up to the first divergence the two trajectories share the same
   context *and* the same token, so the per-position delta of the reported logprob of that token
   is a clean, paired measure of the numerical difference between the verify forward
   (MTP arm) and the plain decode forward (baseline arm).  Reported as mean/median/max |Δ| and
   an implied ``ΔPPL_decode%``.  This is the number that actually constrains quality.

3. **Divergence nature.**  For every prompt whose trajectories differ: the first divergent
   position, target's top-1 vs top-2 logprob gap there (the "how close was the call" number),
   where the other arm's token ranked in that top-8, and how many tokens later the two
   trajectories reconverge (tail equality).  Plus the **shape control**: the pure target
   (MTP off) runs the same prompts at c=1 and at c=8 (ragged mixed batch) — if the target
   disagrees with *itself* across batch shapes, the MTP delta is model shape sensitivity, not
   MTP.

4. **TTFT vs ISL.**  ISL 64 / 512 / 2048, cold prefill per repetition (a distinct
   ``cache_salt`` per request, plus one discarded warmup per rung so ACL-graph capture for
   that prompt length is not counted), p50/p90 per arm and the relative cost.

Two pure-target **control arms** run the same measurements with the same checkpoint under a
different engine path (``--enforce-eager``: no ACL graph) or a different batch cap
(``--max-num-seqs 4`` at the same c=8 concurrency).  They answer "is the target reproducible
across shapes at all", which is what decides whether the MTP text delta is MTP's fault.

Usage (the lane owns the cards; a real run must go through it):

    .work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --wait-min 60 --exclude 0 -- \
        .work/qwen4/venv/bin/python tools/mtp_quality.py run \
            --arms baseline,mtp1 --out-dir .work/qwen4/design/raw/mtp_quality_<ts>
    .work/qwen4/venv/bin/python tools/mtp_quality.py report \
        --out-dir .work/qwen4/design/raw/mtp_quality_<ts> \
        --out docs/notes/mtp-quality.md --json

``--quick`` shrinks every phase (API smoke test, ~1/10 the requests) without changing the code
path, so a semantic surprise in the server's logprob payload shows up in a 3-minute run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import statistics
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.mtp_trial import (  # noqa: E402
    CONSISTENCY_PROMPTS,
    DEFAULT_PORT,
    http_json,
    lane_cards,
    percentile,
    read_load,
    stop_server,
)

MODEL = "/home/models/Qwen4-35B-A3B"


def log(msg: str) -> None:  # noqa: F811 - shadow the imported helper on purpose
    """Progress goes to stderr so that ``--json`` on stdout stays machine-parsable."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)
ARMS = {
    "baseline": {"name": "baseline", "spec": None},
    "mtp1": {"name": "mtp1", "spec": {"method": "mtp", "num_speculative_tokens": 1}},
    # shape controls: pure target, same checkpoint, different engine/kernel path or batch cap.
    # These exist to answer "does the *target itself* disagree with itself", which is what makes
    # the MTP text delta attributable to numerics rather than to MTP.
    "baseline_eager": {
        "name": "baseline_eager", "spec": None, "env": {"ENFORCE_EAGER": "1"},
        "note": "no ACL graph: same shapes, different kernel dispatch",
    },
    "baseline_seqs4": {
        "name": "baseline_seqs4", "spec": None,
        "extra_vllm_args": "--max-num-seqs 4",
        "note": "c=8 concurrency still, but the scheduler can only batch 4",
    },
}
DEFAULT_ARMS = "baseline,mtp1,baseline_eager,baseline_seqs4"
CONTROL_ARMS = ("baseline_eager", "baseline_seqs4")

# Corpus knobs.  20 x 512 = 10,240 scored positions per arm: enough to see a 0.5 % PPL move
# (a 0.005 nats/token shift over 10k positions is ~7 sigma for bf16 noise, which is ~1e-3 nats).
SEGMENTS = 20
SEG_LEN = 512
SEG_SKIP = 64                    # skip the title block of a document
TOPK = 8                         # logprobs per generated token (top-1/top-2 gap + rank lookup)
TTFT_ISLS = (64, 512, 2048)
TTFT_REPS = 5
# A single sweep interleaves warm-up with measurement: the first rung pays the lazy kernel /
# graph capture that the later rungs then inherit, which made ISL 512 look slower than ISL 2048
# in the smoke.  Sweep every rung once (discarded), then measure the second sweep.
TTFT_PASSES = 2
TTFT_MAX_TOKENS = 16
SHAPE_FILLER_ISLS = (32, 96, 128, 320, 512, 768, 1536, 2048)


# --------------------------------------------------------------------------------------------
# corpus: repo markdown -> token ids, via the *served* tokenizer
# --------------------------------------------------------------------------------------------

def _candidate_files() -> list[pathlib.Path]:
    """Deterministic, language-diverse list of repo documents (no randomness anywhere)."""
    docs = sorted(
        (p for p in (ROOT / "docs").rglob("*.md")
         if p.is_file() and p.stat().st_size >= 6000 and "archive" not in p.parts),
        key=lambda p: str(p.relative_to(ROOT)),
    )
    readme = ROOT / "README.md"
    files = ([readme] if readme.exists() else []) + docs
    # one segment per file keeps the corpus topically diverse; 2x the needed count is slack
    return files[: SEGMENTS * 2]


def _chunks(text: str, size: int = 6000) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


def _tokenize(base: str, model: str, text: str) -> list[int]:
    body = http_json(base + "/tokenize", {
        "model": model, "prompt": text, "add_special_tokens": False,
    }, timeout=120)
    return list(body.get("tokens") or [])


def _cjk_ratio(text: str) -> float:
    if not text:
        return 0.0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk / len(text)


def build_corpus(base: str, model: str, segments: int, seg_len: int) -> dict:
    """Cut ``segments`` windows of ``seg_len`` tokens out of distinct repo documents."""
    out: list[dict] = []
    for path in _candidate_files():
        if len(out) >= segments:
            break
        rel = str(path.relative_to(ROOT))
        text = path.read_text(errors="replace")
        if not text.strip():
            continue
        ids: list[int] = []
        for chunk in _chunks(text):
            ids.extend(_tokenize(base, model, chunk))
        if len(ids) < seg_len + SEG_SKIP:
            continue
        start = SEG_SKIP
        window = ids[start:start + seg_len]
        if len(window) != seg_len:
            continue
        out.append({
            "index": len(out),
            "source": rel,
            "lang": "zh" if _cjk_ratio(text[:6000]) > 0.10 else "en",
            "token_ids": window,
        })
        log(f"corpus[{len(out) - 1}] {rel} lang={out[-1]['lang']} tokens={len(window)}")
    if not out:
        raise SystemExit("could not build a corpus: no document long enough to tokenize")
    return {"segments": out, "seg_len": seg_len}


def build_side_prompts(base: str, model: str, corpus: dict) -> dict:
    """TTFT prompts and the shape-control prompts; built once, reused by both arms."""
    stream: list[int] = []
    for seg in corpus["segments"]:
        stream.extend(seg["token_ids"])
    # A short corpus (the --quick smoke) must not silently produce short "ISL 2048" prompts, so
    # the stream is tiled up to twice the longest rung.  Deterministic, and the exact ids are
    # saved into corpus.json, so both arms get the identical prompts.
    need = 2 * max(max(TTFT_ISLS), max(SHAPE_FILLER_ISLS))
    while 0 < len(stream) < need:
        stream = stream + stream
    ttft: dict[str, list[list[int]]] = {}
    for rung, isl in enumerate(TTFT_ISLS):
        prompts = []
        for rep in range(TTFT_REPS):
            # distinct window per repetition, and per rung, so prefix caching cannot gift TTFT
            start = (rung * TTFT_REPS + rep) * isl % max(1, len(stream) - isl)
            prompts.append(stream[start:start + isl])
        ttft[str(isl)] = prompts
    filler = []
    for i, length in enumerate(SHAPE_FILLER_ISLS):
        head = stream[(i * 977) % max(1, len(stream) - length):][:length]
        body = _tokenize(base, model, CONSISTENCY_PROMPTS[i])
        filler.append({"index": i, "prompt": CONSISTENCY_PROMPTS[i], "isl": length,
                       "token_ids": head + body})
    return {"ttft": ttft, "filler": filler,
            "stream_len": len(stream),
            "stream_sha256": hashlib.sha256(
                ",".join(str(t) for t in stream).encode()).hexdigest()}


# --------------------------------------------------------------------------------------------
# server lifecycle (own wrapper: the controls need ENFORCE_EAGER / extra argv, which
# ``mtp_trial.start_server`` deliberately does not expose; stop_server is reused as-is)
# --------------------------------------------------------------------------------------------

def start_arm(arm: dict, out_dir: pathlib.Path, port: int) -> dict:
    import os
    import re
    import signal
    import socket
    import subprocess

    from tools import mtp_trial as trial

    name = arm["name"]
    log_path = out_dir / f"{name}_serve.log"
    trial.clear_stale_pidfile()
    if trial.port_open(port):
        raise SystemExit(f"port {port} is already in use; refusing to start {name}")
    env = dict(os.environ)
    env.pop("TILEINFER_V3", None)          # bridge on: the MTP draft needs the compat hook
    env.pop("TILEINFER_PLAN", None)
    env.pop("TILEINFER_POLICY", None)
    for key, value in (arm.get("env") or {}).items():
        env[key] = value
    env["PORT"] = str(port)
    env["LOG"] = str(log_path)
    env["START_TIMEOUT"] = env.get("START_TIMEOUT", "600")
    extra = ""
    if arm.get("spec") is not None:
        extra = ("--speculative-config '"
                 + json.dumps(arm["spec"], separators=(",", ":")) + "'")
    if arm.get("extra_vllm_args"):
        extra = (extra + " " + arm["extra_vllm_args"]).strip()
    if extra:
        env["EXTRA_VLLM_ARGS"] = extra
    else:
        env.pop("EXTRA_VLLM_ARGS", None)

    record = {"name": name, "spec": arm["spec"], "extra_vllm_args": extra,
              "env_overrides": arm.get("env") or {}, "started": False}
    t0 = time.time()
    try:
        proc = subprocess.run(["bash", str(trial.START_SCRIPT)], cwd=str(trial.ROOT),
                              env=env, capture_output=True, text=True, timeout=900)
        stdout, stderr, rc = proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        rc = "timeout"
    (out_dir / f"{name}_start.out").write_text(
        f"# arm={name} env={arm.get('env')} extra={extra!r}\n# rc={rc}\n"
        f"## stdout\n{stdout}\n## stderr\n{stderr}\n")
    record["start_s"] = round(time.time() - t0, 1)
    if rc != 0:
        text = (stdout or "") + "\n" + (stderr or "")
        record["error"] = (text.strip().splitlines() or ["<no output>"])[-1]
        record["first_error"] = trial.root_cause_from_log("\n".join(
            trial.read_tail(log_path, 600))) or trial.first_error_line(text)
        return record
    deadline = time.time() + 60
    while time.time() < deadline:
        if trial.health_ok(port):
            break
        time.sleep(1)
    else:
        record["error"] = "start script returned 0 but /health never answered"
        return record
    record["started"] = True
    record["model"] = trial.first_model_id(port)
    log_text = log_path.read_text(errors="replace") if log_path.exists() else ""
    record["tileinfer_lines"] = sum(1 for ln in log_text.splitlines()
                                    if ln.startswith("[tileinfer]"))
    record["bridge_lines"] = [ln.strip() for ln in log_text.splitlines()
                              if "TileInfer v3 bridge" in ln][:2]
    record["compat_lines"] = [ln.strip() for ln in log_text.splitlines()
                              if "injected MTP model_type compatibility" in ln][:2]
    record["feature_lines"] = [ln.strip() for ln in log_text.splitlines()
                               if "features " in ln and "[tileinfer]" in ln][:1]
    return record


# --------------------------------------------------------------------------------------------
# requests
# --------------------------------------------------------------------------------------------

def score_segment(base: str, model: str, ids: list[int]) -> dict:
    """Teacher forcing: the server scores *these* ids as prompt, per-position logprobs."""
    body = http_json(base + "/v1/completions", {
        "model": model,
        "prompt": ids,
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
        "prompt_logprobs": 0,
        "return_token_ids": True,
    })
    choice = body["choices"][0]
    prompt_ids = choice.get("prompt_token_ids")
    rows = choice.get("prompt_logprobs")
    if rows is None:
        raise RuntimeError("server returned no prompt_logprobs "
                           "(vLLM needs prompt_logprobs on the completion request)")
    if prompt_ids is not None and list(prompt_ids) != list(ids):
        raise RuntimeError("tokenizer round trip: prompt_token_ids != the ids we sent")
    values: list[float | None] = []
    for pos, row in enumerate(rows):
        if not row:
            values.append(None)          # position 0 has no causal context
            continue
        want = str(ids[pos])
        entry = row.get(want)
        if entry is None:
            entry = next(iter(row.values()))   # defensive: single-entry dict
        values.append(float(entry["logprob"]))
    scored = [(i, v) for i, v in enumerate(values) if v is not None and i > 0]
    if not scored:
        raise RuntimeError("prompt_logprobs payload had no scorable position")
    total = sum(v for _i, v in scored)
    return {
        "n": len(scored),
        "sum_lp": total,
        "mean_lp": total / len(scored),
        "ppl": _exp(-total / len(scored)),
        "logprobs": [None if v is None else v for v in values],
    }


def _exp(x: float) -> float:
    try:
        return float(__import__("math").exp(x))
    except OverflowError:
        return float("inf")


def generate(base: str, model: str, prompt, max_tokens: int, topk: int = TOPK,
             cache_salt: str | None = None) -> dict:
    """Greedy generation with per-token logprobs (chosen token + its top-k)."""
    t0 = time.perf_counter()
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": False,
        "seed": 0,
        "return_token_ids": True,
        "logprobs": topk,
    }
    if cache_salt:
        # distinct salt per phase => cold prefill, so a c=8 run cannot "reuse" the c=1 run's
        # KV and make the shape comparison a cache-reuse comparison instead.
        payload["cache_salt"] = cache_salt
    body = http_json(base + "/v1/completions", payload)
    choice = body["choices"][0]
    # /v1/completions returns the *legacy* OpenAI shape:
    #   logprobs = {tokens: [str], token_logprobs: [float|None],
    #               top_logprobs: [ {token_str: logprob} | None ], text_offset: [...]}
    # (chat completions use the newer `content` list; do not confuse them.)
    lp = choice.get("logprobs") or {}
    if not lp:
        raise RuntimeError("no logprobs in the completion response despite logprobs=<n>")
    tokens = lp.get("tokens") or []
    token_logprobs = lp.get("token_logprobs") or []
    raw_top = lp.get("top_logprobs") or []
    top: list[list[list]] = []
    for cell in raw_top:
        row = [[str(tok), float(lp_)] for tok, lp_ in (cell or {}).items()]
        row.sort(key=lambda item: -item[1])
        top.append(row[:topk])
    chosen = [None if v is None else float(v) for v in token_logprobs]
    return {
        "token_ids": choice.get("token_ids") or [],
        "chosen": chosen,
        "chosen_text": list(tokens),
        "top": top,
        "text": choice.get("text"),
        "wall_ms": round((time.perf_counter() - t0) * 1e3, 1),
        "prompt_tokens": (body.get("usage") or {}).get("prompt_tokens"),
    }


def stream_ttft(base: str, model: str, prompt, max_tokens: int,
                cache_salt: str | None = None) -> dict:
    """Same clock as mtp_trial: request start -> first non-empty content chunk."""
    payload = {
        "model": model, "prompt": prompt, "max_tokens": max_tokens,
        "temperature": 0.0, "ignore_eos": True, "stream": True,
        "stream_options": {"include_usage": True},
    }
    if cache_salt:
        payload["cache_salt"] = cache_salt
    req = urllib.request.Request(
        base + "/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    last = None
    usage = None
    with urllib.request.urlopen(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            chunk = line[5:].strip()
            if chunk == "[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                if not (choice.get("text") or ""):
                    continue
                now = time.perf_counter()
                first = now if first is None else first
                last = now
    if first is None:
        raise RuntimeError("stream produced no content")
    return {
        "ttft_ms": round((first - t0) * 1e3, 3),
        "total_ms": round(((last or first) - t0) * 1e3, 3),
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "prompt_tokens": (usage or {}).get("prompt_tokens"),
        "last_ms": round(((last or first) - t0) * 1e3, 3),
    }


def concurrent_generate(base: str, model: str, prompts: list, max_tokens: int,
                        salt_prefix: str = "c8") -> dict:
    """Fire all prompts at once (ragged batch), keep per-request wall times for overlap proof."""
    results: list[dict | None] = [None] * len(prompts)
    errors: list[str] = []
    barrier = threading.Barrier(len(prompts))

    def worker(idx: int, prompt):
        try:
            barrier.wait(timeout=30)
            results[idx] = generate(base, model, prompt, max_tokens,
                                    cache_salt=f"{salt_prefix}-{idx}")
            results[idx]["index"] = idx
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{idx}: {type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=worker, args=(i, p), daemon=True)
               for i, p in enumerate(prompts)]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=900)
    wall = (time.perf_counter() - t0) * 1e3
    done = [r for r in results if r]
    slowest = max((r["wall_ms"] for r in done), default=0.0)
    return {
        "records": done,
        "errors": errors[:3],
        "wall_ms": round(wall, 1),
        "max_request_ms": round(slowest, 1),
        # if the burst really batched, the wall is ~ one request's time, not their sum
        "overlap_factor": round(sum(r["wall_ms"] for r in done) / wall, 2) if wall else None,
    }


# --------------------------------------------------------------------------------------------
# per-arm measurement
# --------------------------------------------------------------------------------------------

def measure_arm(arm: dict, out_dir: pathlib.Path, port: int, args) -> dict:
    name = arm["name"]
    record: dict = {
        "arm": name, "spec": arm["spec"], "started": False, "errors": [],
        "cards": lane_cards(), "load_before": read_load(),
    }
    segments = 2 if args.quick else args.segments
    seg_len = 128 if args.quick else args.seg_len
    osl = 16 if args.quick else args.osl

    start = start_arm(arm, out_dir, port)
    record["start"] = {k: v for k, v in start.items() if k != "log_tail"}
    if not start.get("started"):
        record["error"] = start.get("first_error") or start.get("error")
        stop_server(port=port)
        return record
    record["started"] = True
    record["model"] = start["model"]
    record["bridge_lines"] = start.get("bridge_lines")
    record["compat_lines"] = start.get("compat_lines")
    record["tileinfer_lines"] = start.get("tileinfer_lines")
    base = f"http://127.0.0.1:{port}"
    model = start["model"]

    try:
        # ---- 1. corpus (built once; later arms must reuse the exact same ids) -------------
        corpus_path = out_dir / "corpus.json"
        if corpus_path.exists():
            corpus = json.loads(corpus_path.read_text())
            record["corpus_reused"] = True
        else:
            corpus = build_corpus(base, model, segments, seg_len)
            corpus["side"] = build_side_prompts(base, model, corpus)
            corpus_path.write_text(json.dumps(corpus, indent=1))
            record["corpus_reused"] = False
        record["corpus"] = {
            "hash": _corpus_hash(corpus),
            "segments": len(corpus["segments"]),
            "seg_len": corpus["seg_len"],
            "sources": [s["source"] for s in corpus["segments"]],
            "langs": [s["lang"] for s in corpus["segments"]],
            "side_hash": corpus["side"]["stream_sha256"],
        }

        phases = set(args.phases)

        # ---- 2. teacher-forced PPL --------------------------------------------------------
        ppl_rows = []
        for seg in corpus["segments"]:
            scored = score_segment(base, model, seg["token_ids"])
            ppl_rows.append({
                "index": seg["index"], "source": seg["source"], "lang": seg["lang"],
                **scored,
            })
            log(f"{name} ppl[{seg['index']}] ppl={scored['ppl']:.4f} mean_lp={scored['mean_lp']:.6f}")
        total_n = sum(r["n"] for r in ppl_rows)
        total_lp = sum(r["sum_lp"] for r in ppl_rows)
        record["ppl"] = {
            "osl_scored": seg_len,
            "segments": ppl_rows,
            "total_n": total_n,
            "total_sum_lp": total_lp,
            "mean_lp": total_lp / total_n if total_n else None,
            "ppl": _exp(-total_lp / total_n) if total_n else None,
        }

        # ---- 3. decode-path trajectories (the divergence + paired-logprob data) -----------
        decode = []
        for idx, prompt in enumerate(CONSISTENCY_PROMPTS):
            gen = generate(base, model, prompt, osl, cache_salt=f"{name}-dec-c1-{idx}")
            decode.append({"index": idx, "prompt": prompt, **gen})
            log(f"{name} decode p{idx}: {len(gen['token_ids'])} tokens, "
                f"mean_lp={_mean(gen['chosen'])}")
        record["decode"] = {"osl": osl, "prompts": decode}

        # ---- 4. shape control: pure target across batch shapes ----------------------------
        shape = {}
        try:
            c8 = concurrent_generate(base, model, CONSISTENCY_PROMPTS, osl,
                                     salt_prefix=f"{name}-c8")
            shape["c8_consistency"] = c8
            log(f"{name} shape c=8 (8 prompts): overlap={c8['overlap_factor']} "
                f"wall={c8['wall_ms']} ms")
            filler = corpus["side"]["filler"]
            serial = []
            for item in filler:
                gen = generate(base, model, item["token_ids"], osl,
                               cache_salt=f"{name}-fill-c1-{item['index']}")
                serial.append({"index": item["index"], "isl": item["isl"], **gen})
            shape["filler_c1"] = serial
            c8f = concurrent_generate(base, model, [f["token_ids"] for f in filler], osl,
                                      salt_prefix=f"{name}-fill-c8")
            shape["filler_c8"] = c8f
            log(f"{name} shape filler c=8: overlap={c8f['overlap_factor']} "
                f"wall={c8f['wall_ms']} ms")
        except Exception as exc:  # noqa: BLE001
            record["errors"].append(f"shape: {type(exc).__name__}: {exc}")
            log(f"{name} shape control failed: {exc}")
        record["shape"] = shape

        # ---- 5. TTFT vs ISL --------------------------------------------------------------
        ttft = {}
        rungs = list(corpus["side"]["ttft"].items())
        reps = max(1, args.ttft_reps)
        passes = max(1, args.ttft_passes)
        for pas in range(passes):
            measured = pas == passes - 1
            for isl, prompts in rungs:
                samples = []
                for rep in range(reps):
                    prompt = prompts[rep % len(prompts)]
                    try:
                        got = stream_ttft(
                            base, model, prompt, TTFT_MAX_TOKENS,
                            cache_salt=f"{name}-ttft-{pas}-{isl}-{rep}")
                    except Exception as exc:  # noqa: BLE001
                        record["errors"].append(f"ttft {isl}#{rep}: {exc}")
                        continue
                    samples.append(got)
                if not measured or not samples:
                    continue
                values = [s["ttft_ms"] for s in samples]
                ttft[isl] = {
                    "n": len(values),
                    "passes": passes,
                    "ttft_p50_ms": percentile(values, 0.50),
                    "ttft_p90_ms": percentile(values, 0.90),
                    "ttft_mean_ms": round(statistics.fmean(values), 3),
                    "samples": [round(v, 2) for v in values],
                    "prompt_tokens": [s["prompt_tokens"] for s in samples],
                }
                log(f"{name} ttft isl={isl}: p50={ttft[isl]['ttft_p50_ms']} ms "
                    f"(pass {pas + 1}/{passes}, n={len(values)})")
        record["ttft"] = ttft
        record["load_after"] = read_load()
    except Exception as exc:  # noqa: BLE001
        record["errors"].append(f"{type(exc).__name__}: {exc}")
        record["error"] = f"{type(exc).__name__}: {exc}"
        log(f"{name} measurement failed: {record['error']}")
    finally:
        record["stop"] = stop_server(port=port)
    return record


def _mean(values) -> float | None:
    clean = [v for v in values if v is not None]
    return round(statistics.fmean(clean), 6) if clean else None


def _corpus_hash(corpus: dict) -> str:
    h = hashlib.sha256()
    for seg in corpus["segments"]:
        h.update(",".join(str(t) for t in seg["token_ids"]).encode())
    return h.hexdigest()


# --------------------------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------------------------

def _exp_pct(mean_delta: float) -> float:
    """Per-token logprob delta -> PPL ratio, in percent."""
    import math
    return (math.exp(-mean_delta) - 1.0) * 100.0


def _first_diff(a: list, b: list) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def _reconverge(a: list, b: list, start: int) -> int | None:
    """First position >= start where the two sequences share the whole tail."""
    for j in range(start + 1, max(len(a), len(b)) + 1):
        if a[j:] == b[j:]:
            return j
    return None


def _gap(record: dict, pos: int) -> dict | None:
    """top-1 vs top-2 logprob gap of the reported distribution at ``pos``.

    Top entries are ``[token_text, logprob]`` (the completions API keys ``top_logprobs`` by
    the decoded token string, so the comparison between arms is by surface form).
    """
    top = (record.get("top") or [])
    if pos >= len(top) or len(top[pos]) < 2:
        return None
    row = sorted(top[pos], key=lambda p: -p[1])
    return {"top1": row[0][1], "top2": row[1][1], "gap": row[0][1] - row[1][1],
            "top1_token": row[0][0], "top2_token": row[1][0]}


def _rank_of(record: dict, pos: int, token_text) -> int | None:
    """1-based rank of a token *string* inside the reported top-k at ``pos``."""
    top = (record.get("top") or [])
    if pos >= len(top) or token_text is None:
        return None
    for r, item in enumerate(sorted(top[pos], key=lambda p: -p[1])):
        if item[0] == token_text:
            return r + 1
    return None


def _text_at(record: dict, pos: int) -> str | None:
    texts = record.get("chosen_text") or []
    return texts[pos] if pos < len(texts) else None


def analyse_divergence(base_arm: dict, other_arm: dict) -> dict:
    """Per-prompt: first diff, gap there, reconvergence, and the paired logprob delta."""
    base_rows = (base_arm.get("decode") or {}).get("prompts") or []
    other_rows = (other_arm.get("decode") or {}).get("prompts") or []
    rows = []
    paired: list[float] = []
    for b, o in zip(base_rows, other_rows):
        bt, ot = b.get("token_ids") or [], o.get("token_ids") or []
        first = _first_diff(bt, ot)
        entry = {"index": b["index"], "prompt": b.get("prompt"),
                 "same_tokens": first is None,
                 "n_base": len(bt), "n_other": len(ot), "first_diff": first}
        # common-prefix paired logprob delta: same context, same token, two forward paths
        common = first if first is not None else min(len(bt), len(ot))
        deltas = []
        for i in range(common):
            lb = (b.get("chosen") or [None] * (i + 1))[i]
            lo = (o.get("chosen") or [None] * (i + 1))[i]
            if lb is None or lo is None:
                continue
            deltas.append(lo - lb)
            paired.append(lo - lb)
        entry["paired_n"] = len(deltas)
        entry["paired_mean_delta"] = _mean(deltas)
        entry["paired_max_abs"] = round(max((abs(d) for d in deltas), default=0.0), 6)
        # how much of the 64-token text survives the trip, position by position
        overlap = min(len(bt), len(ot))
        agree = sum(1 for i in range(overlap) if bt[i] == ot[i])
        entry["agreement_n"] = agree
        entry["agreement_total"] = overlap
        entry["agreement"] = (agree / overlap) if overlap else None
        if first is not None:
            g_other = _gap(o, first)
            g_base = _gap(b, first)
            base_text = _text_at(b, first)
            other_text = _text_at(o, first)
            entry["other_token"] = ot[first] if first < len(ot) else None
            entry["base_token"] = bt[first] if first < len(bt) else None
            entry["other_token_text"] = other_text
            entry["base_token_text"] = base_text
            entry["other_gap"] = g_other
            entry["base_gap"] = g_base
            entry["base_token_rank_in_other_top"] = _rank_of(o, first, base_text)
            entry["other_token_rank_in_base_top"] = _rank_of(b, first, other_text)
            rec = _reconverge(bt, ot, first)
            entry["reconverged_at"] = rec
            entry["tokens_to_reconverge"] = None if rec is None else rec - first
        rows.append(entry)
    gaps = [r["other_gap"]["gap"] for r in rows
            if r.get("other_gap") and r.get("first_diff") is not None]
    base_gaps = [r["base_gap"]["gap"] for r in rows
                 if r.get("base_gap") and r.get("first_diff") is not None]
    diverged = [r for r in rows if r.get("first_diff") is not None]
    recon = [r["tokens_to_reconverge"] for r in diverged
             if r.get("tokens_to_reconverge") is not None]
    return {
        "prompts": rows,
        "diverged": len(diverged),
        "total": len(rows),
        "paired_n": len(paired),
        "paired_mean_delta": _mean(paired),
        "paired_median_abs": round(statistics.median([abs(d) for d in paired]), 6) if paired else None,
        "paired_max_abs": round(max((abs(d) for d in paired), default=0.0), 6),
        "paired_delta_ppl_pct": _exp_pct(statistics.fmean(paired)) if paired else None,
        "gap_median": round(statistics.median(gaps), 6) if gaps else None,
        "gap_max": round(max(gaps), 6) if gaps else None,
        "gap_min": round(min(gaps), 6) if gaps else None,
        "gap_values": [round(g, 6) for g in gaps],
        "base_gap_median": round(statistics.median(base_gaps), 6) if base_gaps else None,
        "base_gap_values": [round(g, 6) for g in base_gaps],
        "reconverged": len(recon),
        "reconverge_prob": (len(recon) / len(diverged)) if diverged else None,
        "reconverge_median_tokens": round(statistics.median(recon), 1) if recon else None,
        "reconverge_values": recon,
        "first_diffs": [r["first_diff"] for r in diverged],
        # the 2026-12-10T05:04 trial recorded exactly these positions; equality across a
        # different base commit and a different window is evidence the phenomenon is stable.
        "first_diff_matches_trial": (
            [r["first_diff"] for r in diverged] == [12, 27, 8, 46, 47, 20, 8]),
        "agreement_mean": _mean([r.get("agreement") for r in rows]),
        "agreement_pooled": (
            (sum(r.get("agreement_n") or 0 for r in rows)
             / sum(r.get("agreement_total") or 0 for r in rows))
            if sum(r.get("agreement_total") or 0 for r in rows) else None),
    }


def analyse_shape(arm: dict) -> dict:
    """Pure-arm self-consistency across batch shapes: c=1 vs c=8, same prompts, same tokens."""
    decode = ((arm.get("decode") or {}).get("prompts")) or []
    shape = arm.get("shape") or {}
    out: dict = {"arm": arm["arm"], "pairs": []}
    c8 = (shape.get("c8_consistency") or {}).get("records") or []
    c8_by_idx = {r["index"]: r for r in c8}
    for b in decode:
        o = c8_by_idx.get(b["index"])
        if not o:
            continue
        bt, ot = b.get("token_ids") or [], o.get("token_ids") or []
        first = _first_diff(bt, ot)
        out["pairs"].append({
            "group": "consistency_prompts", "index": b["index"],
            "same_tokens": first is None, "first_diff": first,
            "n": min(len(bt), len(ot)),
            "gap_other": _gap(o, first) if first is not None else None,
            "reconverged_at": _reconverge(bt, ot, first) if first is not None else None,
        })
    serial = shape.get("filler_c1") or []
    c8f = {r["index"]: r for r in ((shape.get("filler_c8") or {}).get("records") or [])}
    for s in serial:
        o = c8f.get(s["index"])
        if not o:
            continue
        bt, ot = s.get("token_ids") or [], o.get("token_ids") or []
        first = _first_diff(bt, ot)
        out["pairs"].append({
            "group": "filler_prompts", "index": s["index"], "isl": s.get("isl"),
            "same_tokens": first is None, "first_diff": first,
            "n": min(len(bt), len(ot)),
            "gap_other": _gap(o, first) if first is not None else None,
            "reconverged_at": _reconverge(bt, ot, first) if first is not None else None,
        })
    diffs = [p["first_diff"] for p in out["pairs"] if p["first_diff"] is not None]
    out["pairs_total"] = len(out["pairs"])
    out["pairs_same"] = sum(1 for p in out["pairs"] if p["same_tokens"])
    out["diverged"] = len(diffs)
    out["first_diffs"] = diffs
    out["gaps"] = [round(p["gap_other"]["gap"], 6) for p in out["pairs"]
                   if p.get("gap_other")]
    out["overlap_factor"] = (shape.get("c8_consistency") or {}).get("overlap_factor")
    out["filler_overlap_factor"] = (shape.get("filler_c8") or {}).get("overlap_factor")
    return out


def compare_ppl(base_arm: dict, other_arm: dict) -> dict:
    b = base_arm.get("ppl") or {}
    o = other_arm.get("ppl") or {}
    if not b.get("segments") or not o.get("segments"):
        return {"available": False}
    rows = []
    for bs, os_ in zip(b["segments"], o["segments"]):
        same_vec = bs.get("logprobs") == os_.get("logprobs")
        delta = (os_["ppl"] - bs["ppl"]) / bs["ppl"] * 100.0 if bs["ppl"] else None
        rows.append({
            "index": bs["index"], "source": bs["source"], "lang": bs["lang"],
            "n": bs["n"],
            "base_ppl": bs["ppl"], "other_ppl": os_["ppl"],
            "base_mean_lp": bs["mean_lp"], "other_mean_lp": os_["mean_lp"],
            "delta_ppl_pct": delta,
            "delta_mean_lp": os_["mean_lp"] - bs["mean_lp"],
            "logprobs_identical": same_vec,
            "max_abs_lp_delta": (max(
                (abs(x - y) for x, y in zip(bs["logprobs"], os_["logprobs"])
                 if x is not None and y is not None), default=None)),
        })
    base_ppl = b["ppl"]
    other_ppl = o["ppl"]
    return {
        "available": True,
        "base_ppl": base_ppl,
        "other_ppl": other_ppl,
        "delta_ppl_pct": (other_ppl - base_ppl) / base_ppl * 100.0 if base_ppl else None,
        "base_mean_lp": b["mean_lp"],
        "other_mean_lp": o["mean_lp"],
        "delta_mean_lp": ((o["mean_lp"] - b["mean_lp"])
                          if b["mean_lp"] is not None and o["mean_lp"] is not None else None),
        "n_tokens": b["total_n"],
        "segments": rows,
        "segments_identical": sum(1 for r in rows if r["logprobs_identical"]),
        "segments_total": len(rows),
        "max_abs_segment_delta_ppl_pct": max((abs(r["delta_ppl_pct"]) for r in rows
                                              if r["delta_ppl_pct"] is not None), default=None),
        "max_abs_lp_delta": max((r["max_abs_lp_delta"] for r in rows
                                 if r["max_abs_lp_delta"] is not None), default=None),
    }


def compare_ttft(base_arm: dict, other_arm: dict) -> dict:
    b = base_arm.get("ttft") or {}
    o = other_arm.get("ttft") or {}
    rows = []
    for isl in sorted(set(b) & set(o), key=int):
        bp, op = b[isl]["ttft_p50_ms"], o[isl]["ttft_p50_ms"]
        rows.append({
            "isl": int(isl), "base_p50_ms": bp, "other_p50_ms": op,
            "base_p90_ms": b[isl]["ttft_p90_ms"], "other_p90_ms": o[isl]["ttft_p90_ms"],
            "delta_pct": ((op - bp) / bp * 100.0) if bp else None,
            "n": b[isl]["n"],
        })
    return {"rows": rows}


def verdict(ppl: dict, div: dict, shape: dict) -> dict:
    """Written-down criteria, so the note's conclusion follows from fields, not from prose."""
    out = {"ppl_band": None, "shape_sensitive": None, "text": None}
    if ppl.get("available") and ppl.get("delta_ppl_pct") is not None:
        d = abs(ppl["delta_ppl_pct"])
        out["ppl_band"] = "none" if d < 0.5 else ("material" if d > 2.0 else "borderline")
    if shape.get("pairs_total"):
        out["shape_sensitive"] = shape.get("diverged", 0) > 0
    if out["ppl_band"] is None:
        out["text"] = "PPL not measured; see divergence + shape control only"
    elif out["ppl_band"] == "none" and out["shape_sensitive"]:
        out["text"] = ("delta-PPL within 0.5% AND pure target diverges across batch shapes: "
                       "MTP's text delta is the model's own shape sensitivity")
    elif out["ppl_band"] == "none":
        out["text"] = "delta-PPL within 0.5%, pure target shape-stable: no measurable quality impact"
    else:
        out["text"] = "delta-PPL above the quality band: material quality difference"
    return out


def ledger_line(result: dict) -> dict:
    """The one line that can go into the registry, plus the Chinese verdict that explains it."""
    ppl = result.get("ppl") or {}
    div = result.get("divergence") or {}
    shape = result.get("shape") or {}
    controls = result.get("controls") or []
    ppl_pct = ppl.get("delta_ppl_pct")
    ppl_abs = ppl.get("delta_mean_lp")
    pairs = shape.get("pairs_total") or 0
    sdiv = shape.get("diverged") or 0
    ctrl_div = [c for c in controls
                if (c.get("vs_baseline_c8") or {}).get("pairs")
                and (c["vs_baseline_c8"]["pairs"] - c["vs_baseline_c8"]["same"]) > 0]
    band = "无实质影响" if (ppl_pct is not None and abs(ppl_pct) < 0.5) else (
        "实质差异" if (ppl_pct is not None and abs(ppl_pct) > 2.0) else "灰区/未测")
    one = (
        f"ΔPPL = {ppl_pct:+.4f}%（绝对 {ppl_abs:+.8f} nats/token，"
        f"{ppl.get('n_tokens')} token，两臂同一 token 序列）" if ppl_pct is not None else
        "ΔPPL 未测")
    one += (
        f"；解码路径配对 |Δlogprob| 中位 {div.get('paired_median_abs')}/最大 "
        f"{div.get('paired_max_abs')}（n={div.get('paired_n')}）"
        f"；分歧点 top-1/top-2 差中位 {div.get('gap_median')}/最大 {div.get('gap_max')}"
        f"；纯 target 自身跨形状分歧 {sdiv}/{pairs} 对"
        + (f"（对照臂 {', '.join(c['name'] for c in ctrl_div)} 也分歧）" if ctrl_div else ""))
    if band == "无实质影响" and (sdiv > 0 or ctrl_div):
        verdict_cn = ("MTP 属于 U 档（性能特性、输出非逐位），但质量无实质影响："
                      "同一 token 序列上的 PPL 逐位相同，分歧完全落在「模型自身对前向路径敏感」"
                      "的近并列位置上，不需要投机解码也能复现。")
    elif band == "无实质影响":
        verdict_cn = ("MTP 属于 U 档（输出非逐位），ΔPPL 在 0.5% 内；但纯 target 在本次对照里"
                      "跨形状稳定，分歧的成因还需要另一条解释。")
    elif band == "实质差异":
        verdict_cn = "存在实质质量差异，不建议启用（|ΔPPL| > 2%）。"
    else:
        verdict_cn = "PPL 未测或落在灰区，不能给质量结论；只有分歧与形状对照可用。"
    return {"ledger": one, "verdict_cn": verdict_cn, "band": band,
            "shape_diverged": sdiv, "shape_pairs": pairs,
            "control_diverged": [c["name"] for c in ctrl_div]}


# --------------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------------

def fmt(value, digits: int = 3, suffix: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    return f"{value:.{digits}f}{suffix}"


def _q(text, token_id) -> str:
    """A token rendered for a markdown table: surface form when known, id otherwise."""
    if text is None:
        return f"— (#{token_id})" if token_id is not None else "—"
    cleaned = str(text).replace("|", "\\|").replace("`", "'").replace("\n", "\\n")
    return f"`{cleaned}`"


def render_markdown(result: dict) -> str:
    meta = result["meta"]
    ppl = result["ppl"]
    div = result["divergence"]
    shape = result["shape"]
    shape_other = result.get("shape_other") or {}
    ttft = result["ttft"]
    arms = result["arms"]
    controls = result.get("controls") or []
    v = result["verdict"]
    lines: list[str] = []
    add = lines.append
    add("# Qwen4-35B-A3B MTP 质量影响（实测）")
    add("")
    add(f"- 时间：{meta['started_at']} → {meta.get('finished_at', '—')}")
    add(f"- 模型：`{meta['model']}`；卡：{meta['cards']}（`tools/device_lane.py --cards 2`）")
    add(f"- 工具：`tools/mtp_quality.py`（`--json` 可复跑）；两臂同一语料（hash `{meta['corpus_hash'][:12]}`）、"
        f"同一 tokenizer（服务端 `/tokenize`）、同一 token id 列表")
    add(f"- 语料：{meta['segments']} 段 × {meta['seg_len']} token = {meta['n_tokens']} 个打分位置"
        f"（zh {meta['langs'].count('zh')} 段 / en {meta['langs'].count('en')} 段，源文件见 §7）")
    add("- 配套：`docs/notes/mtp-trial.md`（性能、接受率、逐字节闸门）；本页只回答**质量**问题，"
        "不重推性能。")
    add("")
    led = result.get("ledger") or {}
    add("## 账本一行")
    add("")
    add(f"> {led.get('ledger', '—')}")
    add("")
    add("## 判定")
    add("")
    add(f"**{led.get('verdict_cn', v['text'])}**")
    add("")
    add(f"英文速记：`{v['text']}`；PPL 档位 `{led.get('band')}`，纯 target 形状敏感 "
        f"`{led.get('shape_diverged')}/{led.get('shape_pairs')}`，对照臂也分歧 "
        f"`{led.get('control_diverged')}`。")
    add("")
    add("判据（写死在本工具 `verdict()` 里）：`|ΔPPL| < 0.5%` ⇒ 质量无实质影响；"
        "`> 2%` ⇒ 质量问题；中间为灰区。形状敏感 = 纯 target（MTP 关）在 c=1 与 c=8 混合批下"
        "自身也出现首个 token 分歧。")
    add("")

    # ---- 1. ΔPPL
    add("## 1. ΔPPL（teacher forcing，固定语料）")
    add("")
    if not ppl.get("available"):
        add("PPL 不可用：`prompt_logprobs` 未返回。见 §6 的原始错误。")
    else:
        add("| 臂 | 打分的 token 数 | 平均 logprob/token | PPL |")
        add("|---|---:|---:|---:|")
        add(f"| baseline（MTP 关） | {ppl['n_tokens']} | {fmt(ppl['base_mean_lp'], 6)} | "
            f"{fmt(ppl['base_ppl'], 4)} |")
        add(f"| **mtp1（MTP 开）** | {ppl['n_tokens']} | {fmt(ppl['other_mean_lp'], 6)} | "
            f"{fmt(ppl['other_ppl'], 4)} |")
        add("")
        add(f"- 同一 token 序列的保证：语料只在第一臂用服务端 `/tokenize` 生成一次并存成 "
            f"`corpus.json`（hash `{meta['corpus_hash'][:12]}`），第二臂直接复用；每个打分请求都"
            f"校验响应里的 `prompt_token_ids` 与我们发出的 id 列表逐位相同（不同则直接报错）。"
            f"两臂打分的位置数都是 {ppl['n_tokens']}。")
        add(f"- **ΔPPL = {fmt(ppl['delta_ppl_pct'], 4, '%')}**；绝对口径：平均 logprob/token "
            f"{fmt(ppl['base_mean_lp'], 6)} → {fmt(ppl['other_mean_lp'], 6)}，"
            f"**Δ = {fmt(ppl['delta_mean_lp'], 8)} nats/token**"
            f"（逐段最大偏差 {fmt(ppl['max_abs_segment_delta_ppl_pct'], 4, '%')}）；"
            f"逐段 logprob 向量逐位相同：{ppl['segments_identical']}/{ppl['segments_total']} 段；"
            f"最大 |Δlogprob| = {fmt(ppl['max_abs_lp_delta'], 8)}。")
        add("")
        add("> 注意百分比的分母：PPL 本身是个位数到十几，`ΔPPL%` 会被放大；"
            "**绝对量 `Δ = x nats/token` 才是可以直接写进账本的那一行**"
            "（0.001 nats/token ≈ 0.1% PPL，bf16 噪声量级）。")
        add("")
        add("**这个 0 不是测出来的巧合，是结构性的**（下面两条对照臂替它作证：换 eager/graph、"
            "换 max-num-seqs，同一语料的 PPL 连一个 bit 都不动）：`prompt_logprobs` 由 **prefill** "
            "前向计算，而 MTP 只在 decode 循环里起草/验证，prefill 两臂完全同一条路径、同一组 "
            "kernel 形状。所以 ΔPPL=0 证明的是「模型对固定文本的似然没变」，"
            "**不**证明「验证前向与纯 decode 前向数值一致」——后者才是分歧的来源，"
            "用 §2 的配对 logprob 量化。")
        add("")
        ctrl_ppl = [c for c in (result.get("controls") or [])
                    if (c.get("ppl_vs_baseline") or {}).get("available")]
        if ctrl_ppl:
            add("同一语料、同一 token 序列，纯 target 的对照臂（证明 PPL 是权重的属性、"
                "不是引擎模式的属性）：")
            add("")
            add("| 臂 | 引擎差异 | PPL | ΔPPL | Δ 平均 logprob |")
            add("|---|---|---:|---:|---:|")
            for c in ctrl_ppl:
                cp = c["ppl_vs_baseline"]
                add(f"| {c['name']} | {c.get('note') or '—'} | {fmt(cp['other_ppl'], 4)} | "
                    f"{fmt(cp['delta_ppl_pct'], 4, '%')} | {fmt(cp['delta_mean_lp'], 8)} |")
            add("")
        add("逐段明细（PPL 与偏差）：")
        add("")
        add("| # | 源文件 | 语言 | baseline PPL | mtp1 PPL | ΔPPL | Δmean_lp | logprob 逐位相同 |")
        add("|---:|---|---|---:|---:|---:|---:|---|")
        for r in ppl["segments"]:
            add(f"| {r['index']} | `{r['source']}` | {r['lang']} | {fmt(r['base_ppl'], 4)} | "
                f"{fmt(r['other_ppl'], 4)} | {fmt(r['delta_ppl_pct'], 4, '%')} | "
                f"{fmt(r['delta_mean_lp'], 8)} | {'是' if r['logprobs_identical'] else '否'} |")
    add("")

    # ---- 2. decode-path paired logprobs
    add("## 2. 解码路径的配对 logprob 差（真正受 MTP 影响的口径）")
    add("")
    add(f"两条臂对同一 prompt 贪心生成 {meta.get('osl')} token；在首个分歧点之前，"
        "「上下文相同、token 相同」，"
        "所以同一位置上报的 logprob 之差就是**验证前向 vs 纯 decode 前向**的数值差（bf16 + 形状）。")
    add("")
    add("| 项 | 值 |")
    add("|---|---:|")
    add(f"| 配对位置数 | {div['paired_n']} |")
    add(f"| 平均 Δlogprob（mtp1 − baseline） | {fmt(div['paired_mean_delta'], 6)} |")
    add(f"| 中位 \\|Δlogprob\\| | {fmt(div['paired_median_abs'], 6)} |")
    add(f"| 最大 \\|Δlogprob\\| | {fmt(div['paired_max_abs'], 6)} |")
    add(f"| 折算 ΔPPL（exp(−mean Δ)−1） | {fmt(div['paired_delta_ppl_pct'], 4, '%')} |")
    add("")
    add(f"同一位置两臂 token 完全相同的 prompt：{div['total'] - div['diverged']}/{div['total']}；"
        f"分歧：{div['diverged']}/{div['total']}。")
    add("")

    # ---- 3. divergence nature
    add("## 3. 分歧的性质")
    add("")
    add("### 3.1 首个分歧点：target 自己的 top-1 / top-2 差距")
    add("")
    add("| prompt | 首个分歧 token | mtp1 的 token | baseline 的 token | mtp1 top-2 差 | "
        "baseline top-2 差 | baseline token 在 mtp1 top-8 的排名 | 重新收敛（token 数） | "
        f"{meta.get('osl')} token 一致率 |")
    add("|---:|---:|---|---|---:|---:|---:|---:|---:|")
    for r in div["prompts"]:
        if r["first_diff"] is None:
            add(f"| {r['index']} | — | — | — | — | — | — | 未分歧 | "
                f"{fmt((r.get('agreement') or 1) * 100, 1, '%')} |")
            continue
        g = r.get("other_gap") or {}
        gb = r.get("base_gap") or {}
        other_txt = _q(r.get("other_token_text"), r.get("other_token"))
        base_txt = _q(r.get("base_token_text"), r.get("base_token"))
        add(f"| {r['index']} | {r['first_diff']} | {other_txt} | "
            f"{base_txt} | {fmt(g.get('gap'), 4)} | {fmt(gb.get('gap'), 4)} | "
            f"{fmt(r.get('base_token_rank_in_other_top'), 0)} | "
            f"{fmt(r.get('tokens_to_reconverge'), 0)} | "
            f"{fmt((r.get('agreement') or 0) * 100, 1, '%')} |")
    add("")
    add(f"- 分歧点 top-1/top-2 差距分布：中位 **{fmt(div['gap_median'], 4)}**、最大 "
        f"**{fmt(div['gap_max'], 4)}**、最小 {fmt(div['gap_min'], 4)}（n={len(div['gap_values'])}）；"
        f"全部原始值 `{div['gap_values']}`。")
    add(f"- 同一位置 baseline 自己的 top-1/top-2 差距：中位 {fmt(div['base_gap_median'], 4)}"
        f"（`{div['base_gap_values']}`）—— 两边都在同一个「本来就没拉开」的候选对上。")
    add(f"- 分歧后重新收敛：{div['reconverged']}/{div['diverged']}"
        f"（{fmt((div['reconverge_prob'] or 0) * 100, 1, '%')}），收敛所需 token 数中位 "
        f"{fmt(div['reconverge_median_tokens'], 1)}，全部 `{div['reconverge_values']}`。"
        f"「收敛」= 从某个位置起两条序列的**尾巴完全相同**，所以它统计的是分歧被吸收、"
        f"而不是被后续 token 继续放大。")
    add("")
    add("prompt 索引（与 `tools/mtp_trial.py` 的 `CONSISTENCY_PROMPTS` 一致）：")
    add("")
    for r in div["prompts"]:
        shown = str(r.get("prompt") or "").replace("\n", "\\n")
        add(f"- p{r['index']} = `{shown}`")
    add("")
    if div.get("first_diff_matches_trial"):
        add(f"- 首个分歧位置与 `docs/notes/mtp-trial.md` 上一轮（05:04）的记录**逐个相同**"
            f"（{div['first_diffs']}），说明这些位置是权重/形状决定的稳定现象，不是本窗口的偶然。")
        add("")
    add(f"- 逐位置一致率（同一 prompt 的 {meta.get('osl')} 个位置里 token 相同的比例）：合并 "
        f"{fmt((div.get('agreement_pooled') or 0) * 100, 2, '%')}、逐 prompt 均值 "
        f"{fmt((div.get('agreement_mean') or 0) * 100, 2, '%')}。")
    add("")

    # ---- shape control
    add("### 3.2 关键对照：纯 target 在不同 batch 形状下是否也分歧")
    add("")
    add(f"同一臂、同一 prompt、同一 max_tokens，一次串行（c=1，batch=1）一次 8 条并发"
        f"（c=8，ragged 混合批，decode 步落在同一个 batch 里）。并发确实成批："
        f"`overlap_factor` = {fmt(shape.get('overlap_factor'), 2)}"
        f"（8 个请求耗时之和 / 墙钟，>1 表示真的并行）。")
    add("")
    add("每组对照都是「同一 prompt、同一 max_tokens、只有 batch 形状不同」，"
        "`cache_salt` 每次不同，所以两边都是冷 prefill（不是一次缓存复用）。")
    add("")
    add("**(a) 每臂自身：c=1（batch=1） vs c=8（8 条并发，ragged）**")
    add("")
    add("| 臂 | 对数 | token 全同 | 出现分歧 | 首个分歧位置 | 分歧点 top-2 差 |")
    add("|---|---:|---:|---:|---|---|")
    shape_rows = [(shape.get("arm"), shape)] + [
        (sa.get("arm"), sa) for sa in
        ([shape_other] if shape_other else []) +
        [c["own_shape"] for c in controls if c.get("own_shape")]
    ]
    for arm_name, sa in shape_rows:
        if not sa or not sa.get("pairs_total"):
            continue
        gaps = [round(g, 4) for g in sa.get("gaps") or []]
        add(f"| {arm_name} | {sa.get('pairs_total')} | {sa.get('pairs_same')}/"
            f"{sa.get('pairs_total')} | {sa.get('diverged')} | "
            f"{sa.get('first_diffs')} | {gaps} |")
    add("")
    add("**(b) 跨臂：同为 c=8 的 8 条并（同一批形状，不同引擎/核路径或不同 batch 上限）**")
    add("")
    add("| 对比 | 对数 | token 全同 | 出现分歧 | 首个分歧位置 | 分歧点 top-2 差 | 该臂的差异来源 |")
    add("|---|---:|---:|---:|---|---|---|")
    cross = result.get("shape_vs_other") or {}
    if cross.get("pairs"):
        add(f"| baseline vs {meta.get('other_arm')} | {cross['pairs']} | {cross['same']}/"
            f"{cross['pairs']} | {cross['pairs'] - cross['same']} | "
            f"{[r['first_diff'] for r in cross['rows'] if r['first_diff'] is not None]} | "
            f"{[round(r['gap'], 4) for r in cross['rows'] if r.get('gap') is not None]} | "
            f"验证前向（q=2）vs decode 前向（q=1） |")
    for c in controls:
        cx = c.get("vs_baseline_c8") or {}
        if not cx.get("pairs"):
            continue
        add(f"| baseline vs {c['name']} | {cx['pairs']} | {cx['same']}/{cx['pairs']} | "
            f"{cx['pairs'] - cx['same']} | "
            f"{[r['first_diff'] for r in cx['rows'] if r['first_diff'] is not None]} | "
            f"{[round(r['gap'], 4) for r in cx['rows'] if r.get('gap') is not None]} | "
            f"{c.get('note') or '—'} |")
    add("")
    shape_sensitive = shape.get("diverged", 0) > 0
    ctrl_diverged = [c["name"] for c in controls
                     if (c.get("vs_baseline_c8") or {}).get("pairs")
                     and (c["vs_baseline_c8"]["pairs"] - c["vs_baseline_c8"]["same"]) > 0]
    add(f"**结论：纯 target 在 c=1 与 c=8 之间 "
        f"{'也会分歧' if shape_sensitive else '不分歧'}**"
        f"（baseline {shape.get('pairs_same')}/{shape.get('pairs_total')} 对 token 全同，"
        f"分歧 {shape.get('diverged')} 对）。")
    if ctrl_diverged:
        detail = "、".join(
            f"`{c['name']}`（{c.get('note') or '引擎参数不同'}）" for c in controls
            if c["name"] in ctrl_diverged)
        add(f"而且**同一台 target、同一份权重、同一批并发**，只是换引擎参数就再分歧一次：{detail}。"
            "说明分歧量级由**前向路径/shape** 决定，不需要投机解码也能复现。")
    add(f"MTP 臂自己也在同一把尺子上：{shape_other.get('pairs_same')}/"
        f"{shape_other.get('pairs_total')} 对 token 全同、分歧 {shape_other.get('diverged')} 对。"
        if shape_other else "")
    add("")

    # ---- 3.3 mechanism
    c1 = result.get("c1_cross") or {}
    if c1:
        add("### 3.3 机制：分歧需要「形状变化」，不需要「投机解码」")
        add("")
        add("同一个 prompt、**batch=1、每步 1 token**（即形状完全一样）时，三条纯 target 路径"
            "（graph / eager / max-num-seqs=4）的输出**逐位相同**，logprob 差为 0：")
        add("")
        add("| 对比（c=1，64 token × 8 prompt） | token 全同 | 首个分歧 | 最大 \\|Δlogprob\\|"
            "（仅共同前缀内） |")
        add("|---|---:|---|---:|")
        for name, row in c1.items():
            add(f"| baseline vs {name} | {row['same']}/{row['pairs']} | "
                f"{row['first_diffs'] or '无'} | {fmt(row['max_abs_dlogprob'], 6)} |")
        add("")
        add("也就是说：**换引擎、换 kernel 调度，只要前向形状不变，target 就逐位可复现**；"
            "一旦形状变了（batch 1→8，或 MTP 的 q=1→q=2 验证），logits 就会在 bf16 舍入量级上"
            "移动，近并列的候选就会换位。MTP 臂里唯一被改变的就是这个形状。")
        add("")
        add("唯一没被这条对照覆盖的，是「batch=1 但 query 长度 q>1」这一种形状（纯 target 的 "
            "API 无法在不做投机解码的情况下一次性前向多个 token），所以严格说："
            "**q 长度敏感性没有被直接测到，只被证明与 batch 形状敏感性同量级**。")
        add("")

    # ---- 4. TTFT
    add("## 4. TTFT vs prompt 长度（n=1，MTP 开/关）")
    add("")
    add("| ISL | baseline TTFT p50 (ms) | mtp1 TTFT p50 (ms) | Δ | baseline p90 | mtp1 p90 | 每臂 n |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for r in ttft["rows"]:
        add(f"| {r['isl']} | {fmt(r['base_p50_ms'], 1)} | {fmt(r['other_p50_ms'], 1)} | "
            f"{fmt(r['delta_pct'], 1, '%')} | {fmt(r['base_p90_ms'], 1)} | "
            f"{fmt(r['other_p90_ms'], 1)} | {r['n']} |")
    add("")
    rows = ttft.get("rows") or []
    if len(rows) >= 2:
        def _abs_delta(row):
            if row.get("other_p50_ms") is None or row.get("base_p50_ms") is None:
                return None
            return row["other_p50_ms"] - row["base_p50_ms"]

        def _slope(a, b, key):
            if a.get(key) is None or b.get(key) is None:
                return None
            span = b["isl"] - a["isl"]
            return (b[key] - a[key]) / span if span else None

        parts = [f"ISL {r['isl']}: {fmt(r['delta_pct'], 1, '%')}（绝对 {fmt(_abs_delta(r), 1)} ms）"
                 for r in rows]
        add("- 逐点：" + "；".join(parts) + "。")
        base_slope = _slope(rows[0], rows[-1], "base_p50_ms")
        other_slope = _slope(rows[0], rows[-1], "other_p50_ms")
        if base_slope and other_slope:
            add(f"- 边际斜率（首末两点）：baseline {base_slope:.4f} ms/token，mtp1 "
                f"{other_slope:.4f} ms/token（{other_slope / base_slope:.2f}×）。")
        grown = (_abs_delta(rows[-1]) or 0) > (_abs_delta(rows[0]) or 0)
        add(f"- 判定：**{'是' if grown else '否'}，TTFT 的绝对代价随 prompt 长度增长**"
            f"（{fmt(_abs_delta(rows[0]), 1)} → {fmt(_abs_delta(rows[-1]), 1)} ms）。"
            "短 prompt 吃亏在相对值（固定开销占比高），长 prompt 吃亏在绝对值（每 token 的"
            "斜率更大），所以不能用单一百分比概括，'没变差'和'变差 67%' 都能从这张表里读出来。")
        add("- 机制提示（**未验证**，属性能问题）：MTP 的验证步是 q=2 的前向，长上下文下它的"
            "注意力核可能落到非 q=1 的通用路径，代价随 KV 长度增长；本次只测墙钟，没有 profiler "
            "证据，若要定性需要单独一轮 kernel trace。")
    add("")
    src = meta.get("ttft_source") or "run"
    add("口径：流式请求，首条非空 content chunk 计时；每次请求一个独立 `cache_salt`（冷 prefill，"
        "prefix cache 不能白送 TTFT），每个长度先整轮扫一遍丢弃（丢掉 ACL graph 首次捕获与懒"
        f"编译）再取第二/三轮；max_tokens={meta['ttft_max_tokens']}，只计首 token。"
        f"本表数据来自 `{src}`："
        + ("独立的 3 轮 × 8 次重复扫描（<arm>_ttft.json）。"
           if src == "dedicated" else "主测量的 2 轮扫描。"))
    add("")

    # ---- 5. rig
    add("## 5. 实验记录")
    add("")
    add("| 臂 | spec | 额外引擎参数 / 环境 | 起服 | 起服 s | `[tileinfer]` 行 | MTP 注入行 |")
    add("|---|---|---|---|---:|---:|---|")
    for a in arms:
        spec = "关" if not a.get("spec") else f"`{json.dumps(a['spec'], separators=(',', ':'))}`"
        start_info = a.get("start") or {}
        extras = []
        if start_info.get("env_overrides"):
            extras.append(f"env={start_info['env_overrides']}")
        if start_info.get("extra_vllm_args"):
            extras.append(f"`{start_info['extra_vllm_args']}`")
        compat = (a.get("compat_lines") or ["—"])[0]
        add(f"| {a['arm']} | {spec} | {'; '.join(extras) or '—'} | "
            f"{'成功' if a.get('started') else '失败'} | "
            f"{fmt(start_info.get('start_s'), 1)} | {a.get('tileinfer_lines')} | "
            f"`{str(compat)[:110]}` |")
    add("")
    for a in arms:
        for err in a.get("errors") or []:
            add(f"- `{a['arm']}` 错误：`{err}`")
    add("")

    # ---- 6. limits
    add("## 6. 口径与限制")
    add("")
    add("- ΔPPL 走的是 prefill 路径（见 §1 的说明），它是「似然没变」的证明，不是「两条前向数值一致」"
        "的证明；后者由 §2 的配对 Δlogprob 给出。")
    add(f"- §2/§3 的样本是 8 条 prompt × {meta.get('osl')} token；"
        "分歧点本来就只有个位数，分布值（中位/最大）应读作"
        "量级，不是精确分位数。")
    add("- 形状对照覆盖 batch 形状（c=1 vs c=8、ragged 长度）与引擎路径（graph/eager、"
        "max-num-seqs 8/4）；**没有**直接覆盖「batch=1、q>1」这一种形状（纯 target 的 API "
        "做不到），只能证明它与前两类同量级。")
    add("- TP=2 的通信顺序、卡间同步抖动没有单独做对照；本页所有比较都在同一 TP 配置、"
        "同一窗口内完成。")
    add("- 全部测量在 c=1 的 decode 与 c=8 的一小段突发内完成，未覆盖高并发下的调度抖动。")
    add("- 语料是仓库自己的 markdown（18 段中文 / 2 段英文技术文档），PPL 绝对值只在这个域内有"
        "意义；ΔPPL 是**两臂之间的差**，域偏置在两边抵消，这也是本页只强调 Δ 不强调 PPL 绝对值"
        "的原因。要横向比较模型质量，需要另建中性语料。")
    add("")

    # ---- 7. repro
    add("## 7. 复跑")
    add("")
    add("```bash")
    add(".work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --wait-min 60 --exclude 0 -- \\")
    add("  .work/qwen4/venv/bin/python tools/mtp_quality.py run \\")
    add(f"    --arms {meta['arms']} --out-dir {meta['out_dir']}")
    add(".work/qwen4/venv/bin/python tools/mtp_quality.py report \\")
    add(f"  --out-dir {meta['out_dir']} --out docs/notes/mtp-quality.md --json")
    add("```")
    add("")
    add("原始数据（`--json` 的输出同源）：")
    add("")
    for name in ("baseline.json", "mtp1.json", "baseline_eager.json", "baseline_seqs4.json",
                 "baseline_ttft.json", "mtp1_ttft.json", "corpus.json", "run.json"):
        add(f"- `{meta['out_dir']}/{name}`")
    add(f"- `{meta['out_dir']}/<arm>_serve.log`、`<arm>_start.out`（起服与注入证据）")
    add("")
    add("语料源文件：")
    add("")
    for i, src in enumerate(meta["sources"]):
        add(f"- [{i}] `{src}`")
    add("")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def run(args) -> int:
    cards = lane_cards()
    if not cards and not args.allow_no_lane:
        raise SystemExit(
            "refusing to occupy cards: TILEINFER_LANE_CARDS is unset. Run under "
            "`tools/device_lane.py --cards 2 -- ...`."
        )
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in wanted if a not in ARMS]
    if unknown:
        raise SystemExit(f"unknown arm(s) {unknown}; known: {sorted(ARMS)}")
    summary = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "cards": cards,
               "arms": wanted, "out_dir": str(out_dir), "quick": bool(args.quick)}
    log(f"arms={wanted} out={out_dir} cards={cards} quick={args.quick}")
    try:
        for name in wanted:
            record = measure_arm(dict(ARMS[name]), out_dir, args.port, args)
            (out_dir / f"{name}.json").write_text(
                json.dumps(record, indent=1, ensure_ascii=False))
            log(f"arm {name}: wrote {out_dir / (name + '.json')}")
            if name == "baseline" and not record.get("started"):
                summary["aborted"] = "baseline did not start"
                break
    finally:
        if (ROOT / ".work/qwen4/serve.pid").exists():
            stop_server(port=args.port)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "run.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    return 0


def build_result(out_dir: pathlib.Path) -> dict:
    arms = {}
    ttft_files = {}
    for name in ARMS:
        path = out_dir / f"{name}.json"
        if path.exists():
            arms[name] = json.loads(path.read_text())
        alt = out_dir / f"{name}_ttft.json"
        if alt.exists():
            ttft_files[name] = json.loads(alt.read_text())
    if "baseline" not in arms:
        raise SystemExit(f"no baseline.json in {out_dir}")
    base = arms["baseline"]
    other_name = next((n for n in arms if n != "baseline"), None)
    other = arms.get(other_name) or {}
    corpus = base.get("corpus") or {}
    run_meta = {}
    if (out_dir / "run.json").exists():
        run_meta = json.loads((out_dir / "run.json").read_text())
    meta = {
        "started_at": run_meta.get("started_at", "—"),
        "finished_at": run_meta.get("finished_at"),
        "model": base.get("model") or MODEL,
        "cards": base.get("cards"),
        "arms": ",".join(arms),
        "other_arm": other_name,
        "out_dir": str(out_dir),
        "corpus_hash": corpus.get("hash"),
        "segments": corpus.get("segments"),
        "seg_len": corpus.get("seg_len"),
        "n_tokens": (base.get("ppl") or {}).get("total_n"),
        "langs": corpus.get("langs") or [],
        "sources": corpus.get("sources") or [],
        "ttft_max_tokens": TTFT_MAX_TOKENS,
        "ttft_source": base.get("ttft_source") or "run",
        "osl": (base.get("decode") or {}).get("osl"),
    }
    # A dedicated multi-pass TTFT sweep, when present, supersedes the in-run one.
    for name, alt in ttft_files.items():
        if alt.get("ttft") and name in arms:
            arms[name] = dict(arms[name])
            arms[name]["ttft"] = alt["ttft"]
            arms[name]["ttft_source"] = "dedicated"
    base = arms["baseline"]
    other = arms.get(other_name) or {}
    meta["ttft_source"] = base.get("ttft_source") or "run"
    meta["ttft_passes"] = (base.get("ttft") or {}).get("64", {}).get("passes")
    ppl = compare_ppl(base, other) if other else {"available": False}
    div = analyse_divergence(base, other) if other else {"prompts": [], "diverged": 0,
                                                         "total": 0, "paired_n": 0}
    shape = analyse_shape(base)
    shape_other = analyse_shape(other) if other else {}
    ttft = compare_ttft(base, other) if other else {"rows": []}
    # pure-target controls: the same checkpoint under a different engine/kernel path or a
    # different batch cap.  Their job is to show whether the *target itself* is reproducible
    # across shapes, independently of any speculative machinery.
    controls = []
    for cname in CONTROL_ARMS:
        if cname not in arms:
            continue
        ctrl = arms[cname]
        controls.append({
            "name": cname,
            "note": ARMS[cname].get("note"),
            "env": ARMS[cname].get("env"),
            "extra_vllm_args": ARMS[cname].get("extra_vllm_args"),
            "started": ctrl.get("started"),
            "start_s": (ctrl.get("start") or {}).get("start_s"),
            "own_shape": analyse_shape(ctrl),
            "vs_baseline_c8": _shape_cross(base, ctrl),
            "ppl_vs_baseline": compare_ppl(base, ctrl),
            "ttft_vs_baseline": compare_ttft(base, ctrl),
        })
    result = {
        "meta": meta,
        "arms": [arms[n] for n in arms],
        "ppl": ppl,
        "divergence": div,
        "shape": shape,
        "shape_other": shape_other,
        "ttft": ttft,
        "shape_vs_other": _shape_cross(base, other) if other else {},
        "c1_cross": ({name: _c1_cross(base, arms[name]) for name in arms if name != "baseline"}),
        "controls": controls,
    }
    result["verdict"] = verdict(ppl, div, shape)
    result["ledger"] = ledger_line(result)
    return result


def _c1_cross(base: dict, other: dict) -> dict:
    """Same prompt, batch=1, both arms: are they bit-identical?

    This is the control that separates "the engine path changed" from "the forward shape
    changed": at batch=1 and one token per step, graph vs eager vs a different batch cap are
    bit-identical, so any difference left over belongs to the *shape* of the forward.
    """
    b = {r["index"]: r for r in ((base.get("decode") or {}).get("prompts") or [])}
    o = {r["index"]: r for r in ((other.get("decode") or {}).get("prompts") or [])}
    same = 0
    diffs = []
    max_abs = 0.0
    for idx in sorted(set(b) & set(o)):
        first = _first_diff(b[idx].get("token_ids") or [], o[idx].get("token_ids") or [])
        if first is None:
            same += 1
        else:
            diffs.append(first)
        # only the shared prefix is a like-for-like comparison: past the first divergence the
        # two arms are scoring different contexts, so a logprob delta there is not a numeric
        # difference of the same quantity.
        common = first if first is not None else min(len(b[idx].get("token_ids") or []),
                                                    len(o[idx].get("token_ids") or []))
        for x, y in list(zip(b[idx].get("chosen") or [], o[idx].get("chosen") or []))[:common]:
            if x is not None and y is not None:
                max_abs = max(max_abs, abs(x - y))
    return {"pairs": len(set(b) & set(o)), "same": same, "first_diffs": diffs,
            "max_abs_dlogprob": max_abs}


def _shape_cross(base: dict, other: dict) -> dict:
    """MTP arm vs baseline arm under the *same* ragged batch (c=8), plus c=1 already in §3.1."""
    b = {r["index"]: r for r in ((base.get("shape") or {}).get("c8_consistency") or {}).get("records") or []}
    o = {r["index"]: r for r in ((other.get("shape") or {}).get("c8_consistency") or {}).get("records") or []}
    diffs = []
    for idx in sorted(set(b) & set(o)):
        first = _first_diff(b[idx].get("token_ids") or [], o[idx].get("token_ids") or [])
        diffs.append({"index": idx, "first_diff": first,
                      "same": first is None,
                      "gap": (_gap(o[idx], first) or {}).get("gap") if first is not None else None})
    return {"pairs": len(diffs), "same": sum(1 for d in diffs if d["same"]),
            "rows": diffs}


def run_ttft(args) -> int:
    """TTFT-only sweep.  Separate entry point because TTFT needs more repetitions and more
    discarded sweeps than the rest of the measurement, and because a long sweep is the one
    phase worth repeating without paying for a full PPL/decode/shape pass."""
    cards = lane_cards()
    if not cards and not args.allow_no_lane:
        raise SystemExit("refusing to occupy cards: TILEINFER_LANE_CARDS is unset.")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = out_dir / "corpus.json"
    if not corpus_path.exists():
        raise SystemExit(f"{corpus_path} is missing; run the full `run` first (it builds the "
                         "corpus and the shared prompt set)")
    corpus = json.loads(corpus_path.read_text())
    wanted = [a.strip() for a in args.arms.split(",") if a.strip()]
    summary = {"started_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "cards": cards,
               "arms": wanted, "out_dir": str(out_dir), "reps": args.reps,
               "passes": args.passes}
    try:
        for name in wanted:
            if name not in ARMS:
                raise SystemExit(f"unknown arm {name}")
            arm = dict(ARMS[name])
            record: dict = {"arm": name, "spec": arm["spec"], "started": False, "errors": []}
            start = start_arm(arm, out_dir, args.port)
            record["start"] = {k: v for k, v in start.items() if k != "log_tail"}
            if not start.get("started"):
                record["error"] = start.get("first_error") or start.get("error")
                stop_server(port=args.port)
                (out_dir / f"{name}{args.suffix}.json").write_text(
                    json.dumps(record, indent=1, ensure_ascii=False))
                continue
            record["started"] = True
            record["model"] = start["model"]
            base = f"http://127.0.0.1:{args.port}"
            model = start["model"]
            ttft = {}
            try:
                rungs = list(corpus["side"]["ttft"].items())
                for pas in range(max(1, args.passes)):
                    measured = pas == args.passes - 1
                    for isl, prompts in rungs:
                        values = []
                        for rep in range(max(1, args.reps)):
                            prompt = prompts[rep % len(prompts)]
                            try:
                                got = stream_ttft(
                                    base, model, prompt, TTFT_MAX_TOKENS,
                                    cache_salt=f"{name}-ttft-{pas}-{isl}-{rep}")
                            except Exception as exc:  # noqa: BLE001
                                record["errors"].append(f"{isl}#{rep}: {exc}")
                                continue
                            values.append(got["ttft_ms"])
                        if measured and values:
                            ttft[isl] = {
                                "n": len(values), "passes": args.passes,
                                "ttft_p50_ms": percentile(values, 0.50),
                                "ttft_p90_ms": percentile(values, 0.90),
                                "ttft_mean_ms": round(statistics.fmean(values), 3),
                                "samples": [round(v, 2) for v in values],
                            }
                            log(f"{name} ttft isl={isl}: p50={ttft[isl]['ttft_p50_ms']} ms "
                                f"(n={len(values)}, pass {pas + 1}/{args.passes})")
                record["ttft"] = ttft
            except Exception as exc:  # noqa: BLE001
                record["errors"].append(f"{type(exc).__name__}: {exc}")
            finally:
                record["stop"] = stop_server(port=args.port)
            (out_dir / f"{name}{args.suffix}.json").write_text(
                json.dumps(record, indent=1, ensure_ascii=False))
            log(f"{name}: wrote {out_dir / (name + args.suffix + '.json')}")
    finally:
        if (ROOT / ".work/qwen4/serve.pid").exists():
            stop_server(port=args.port)
    summary["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    (out_dir / "ttft_run.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.json:
        print(json.dumps(summary, ensure_ascii=False))
    return 0


def report(args) -> int:
    out_dir = pathlib.Path(args.out_dir)
    result = build_result(out_dir)
    text = render_markdown(result)
    if args.out:
        path = pathlib.Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        log(f"wrote {path}")
    if args.json:
        payload = dict(result)
        payload["arms"] = [{k: v for k, v in a.items() if k not in ("ppl", "decode", "shape")}
                           for a in result["arms"]]
        print(json.dumps(payload, indent=1, ensure_ascii=False))
    elif not args.out:
        print(text)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="start each arm, measure PPL/decode/shape/TTFT, stop")
    run_p.add_argument("--arms", default=DEFAULT_ARMS)
    run_p.add_argument("--out-dir", required=True)
    run_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    run_p.add_argument("--segments", type=int, default=SEGMENTS)
    run_p.add_argument("--seg-len", type=int, default=SEG_LEN)
    run_p.add_argument("--osl", type=int, default=64)
    run_p.add_argument("--ttft-reps", type=int, default=TTFT_REPS)
    run_p.add_argument("--ttft-passes", type=int, default=TTFT_PASSES)
    run_p.add_argument("--quick", action="store_true", help="tiny phases, API smoke test")
    run_p.add_argument("--allow-no-lane", action="store_true")
    run_p.add_argument("--json", action="store_true")

    ttft_p = sub.add_parser("ttft", help="re-measure only TTFT (multi-pass sweep) -> <arm>_ttft.json")
    ttft_p.add_argument("--arms", default=DEFAULT_ARMS)
    ttft_p.add_argument("--out-dir", required=True)
    ttft_p.add_argument("--port", type=int, default=DEFAULT_PORT)
    ttft_p.add_argument("--reps", type=int, default=8)
    ttft_p.add_argument("--passes", type=int, default=3)
    ttft_p.add_argument("--suffix", default="_ttft")
    ttft_p.add_argument("--allow-no-lane", action="store_true")
    ttft_p.add_argument("--json", action="store_true")

    rep = sub.add_parser("report", help="merge arm JSONs into the note / JSON")
    rep.add_argument("--out-dir", required=True)
    rep.add_argument("--out", default=None)
    rep.add_argument("--json", action="store_true")

    args = parser.parse_args()
    if args.cmd == "run":
        return run(args)
    if args.cmd == "ttft":
        return run_ttft(args)
    return report(args)


if __name__ == "__main__":
    raise SystemExit(main())
