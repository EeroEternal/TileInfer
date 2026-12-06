#!/usr/bin/env python3
"""One-scenario Nemotron profile run with the generic phase timer.

This is a measurement harness, not a gate and not a support claim.  It starts one
bring-up server, warms it up, resets the phase window, runs exactly one scenario, and
writes the server timings plus the phase report.  The default is eager on purpose:
device events must not be captured into an ACL graph, and C3 is measured separately.

Examples::

    python tools/nemotron/profile_c4.py --scenario decode
    python tools/nemotron/profile_c4.py --scenario prefill4k
    python tools/nemotron/profile_c4.py --scenario conc8

The phase timer is enabled only for this run (``TILEINFER_PHASE_TIMING=device``) and
writes ``phase.json`` under ``--out``.  SIGUSR2 is the generic "start a new window"
signal; warm-up is therefore excluded from the reported numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
MODEL = "/tmp/nemotron-shim"
PLAN = "/tmp/nemotron-profile-plan.json"


def _post(base: str, path: str, body: dict[str, Any], timeout: float = 1800.0):
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def _health(base: str) -> bool:
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def _wait_ready(base: str, proc: subprocess.Popen, log_path: Path, timeout_s: float = 600.0) -> float:
    started = time.time()
    while time.time() - started < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:] if log_path.exists() else ""
            raise RuntimeError(f"server exited {proc.returncode}\n{tail}")
        if _health(base):
            return time.time() - started
        time.sleep(2)
    raise TimeoutError(f"server did not become healthy in {timeout_s}s")


def _engine_pid(log_path: Path, timeout_s: float = 180.0) -> int:
    pattern = re.compile(r"EngineCore pid=(\d+)")
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        text = log_path.read_text(errors="replace") if log_path.exists() else ""
        matches = pattern.findall(text)
        if matches:
            return int(matches[-1])
        time.sleep(0.5)
    raise RuntimeError("EngineCore pid not found in server log")


def _reset(pid: int) -> None:
    os.kill(pid, signal.SIGUSR2)


def _snapshot(pid: int, path: Path, timeout_s: float = 20.0) -> dict[str, Any]:
    """Ask the phase daemon for a snapshot, then read it.

    ``SIGUSR2`` means "dump, then reset"; the write is on a daemon thread, so this polls
    the file instead of assuming the handler finished when ``kill`` returns.
    """
    path.unlink(missing_ok=True)
    os.kill(pid, signal.SIGUSR2)
    deadline = time.time() + timeout_s
    last_error = ""
    while time.time() < deadline:
        if path.exists():
            try:
                return json.loads(path.read_text())
            except json.JSONDecodeError as exc:
                last_error = str(exc)
        time.sleep(0.25)
    raise TimeoutError(f"phase snapshot not written to {path} ({last_error})")


def _stream(base: str, prompt: str, max_tokens: int) -> dict[str, Any]:
    body = {
        "model": "nemotron",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    first: float | None = None
    text_parts: list[str] = []
    usage_tokens: int | None = None
    with _post(base, "/v1/completions", body) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            usage = obj.get("usage") or {}
            if usage.get("completion_tokens") is not None:
                usage_tokens = int(usage["completion_tokens"])
            choices = obj.get("choices") or []
            if not choices:
                continue
            piece = choices[0].get("text") or ""
            if piece:
                if first is None:
                    first = time.perf_counter()
                text_parts.append(piece)
    end = time.perf_counter()
    if first is None:
        first = end
    text = "".join(text_parts)
    if not text.strip():
        raise RuntimeError(
            f"stream returned no text (completion_tokens={usage_tokens}); "
            "this is the graph+streaming empty-delta failure, not a valid measurement"
        )
    if usage_tokens is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
        usage_tokens = len(tok.encode(text, add_special_tokens=False))
    return {
        "ttft_s": first - start,
        "total_s": end - start,
        "tokens": int(usage_tokens),
        "text": text,
    }


def _prompt_tokens(count: int) -> str:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    base = "The quick brown fox jumps over the lazy dog. "
    # Scale the seed text instead of capping at ~20k tokens: the long-context cell asks
    # for 32k and 128k prompts, and a truncated prompt would silently measure a tiny prefill.
    reps = count // 8 + 512
    ids = tok.encode(base * reps, add_special_tokens=False)[:count]
    if len(ids) < count:
        raise RuntimeError(f"tokenizer produced {len(ids)} of {count} prompt tokens")
    return tok.decode(ids)


def _scenario(base: str, name: str, prompt_tokens: int = 32768) -> dict[str, Any]:
    if name == "decode":
        result = _stream(base, "The", 32)
        result["tpot_ms"] = (result["total_s"] - result["ttft_s"]) * 1000 / max(1, result["tokens"] - 1)
        result["throughput"] = result["tokens"] / result["total_s"]
        return result
    if name == "prefill_long":
        # One request, one output token: total time is the prefill, so TTFT is the metric.
        prompt = _prompt_tokens(prompt_tokens)
        result = _stream(base, prompt, 1)
        result["prompt_tokens"] = prompt_tokens
        result["tpot_ms"] = 0.0
        result["throughput"] = result["tokens"] / result["total_s"]
        return result
    if name in ("prefill4k", "prefill8k"):
        prompt_tokens = 4096 if name == "prefill4k" else 8191
        prompt = _prompt_tokens(prompt_tokens)
        result = _stream(base, prompt, 1)
        result["prompt_tokens"] = prompt_tokens
        result["tpot_ms"] = 0.0
        result["throughput"] = result["tokens"] / result["total_s"]
        return result
    if name in ("conc8", "conc8_4k", "conc8_8k"):
        prompt_tokens = 4096 if name == "conc8_4k" else 8000 if name == "conc8_8k" else None
        prompt = _prompt_tokens(prompt_tokens) if prompt_tokens else None
        results: list[dict[str, Any]] = []
        lock = threading.Lock()

        def one(i: int) -> None:
            text = prompt if prompt is not None else f"Say hello in one sentence. Request {i}."
            r = _stream(base, text, 32)
            with lock:
                results.append(r)

        start = time.perf_counter()
        threads = [threading.Thread(target=one, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - start
        total = sum(r["tokens"] for r in results)
        return {
            "wall_s": wall,
            "requests": len(results),
            "tokens": total,
            "throughput": total / wall,
            "ttft_p50_s": statistics.median(r["ttft_s"] for r in results),
            "tpot_p50_ms": statistics.median(
                (r["total_s"] - r["ttft_s"]) * 1000 / max(1, r["tokens"] - 1) for r in results
            ),
            "per_request": results,
            "prompt_tokens": prompt_tokens,
        }
    raise ValueError(f"unknown scenario {name!r}")


def _phase_summary(data: dict[str, Any]) -> dict[str, Any]:
    """Keep the actionable table; do not dump every raw sample."""
    keys = [
        "moe.fused_experts",
        "moe.weight_layout",
        "moe.route",
        "moe.gather",
        "moe.gmm_gate_up",
        "moe.act",
        "moe.gmm_down",
        "moe.combine",
        "moe.shared",
        "mamba2.conv_prefill",
        "mamba2.conv_decode",
        "mamba2.chunk_scan",
        "mamba2.scan_decay",
        "mamba2.scan_epilogue",
        "mamba2.chunk_output",
        "mamba2.state_update",
    ]
    steps = data.get("steps", {})
    device = data.get("device", {})
    rows = []
    for key in keys:
        if key not in device:
            continue
        row = dict(device[key])
        row["name"] = key
        if key == "moe.fused_experts" and steps.get("decode"):
            row["per_decode_step_ms"] = round(row["total_ms"] / steps["decode"], 3)
        rows.append(row)
    return {"steps": steps, "device": rows, "host": data.get("host", {})}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenario", choices=("decode", "prefill4k", "prefill8k", "prefill_long", "conc8", "conc8_4k", "conc8_8k"), required=True)
    ap.add_argument("--prompt-tokens", type=int, default=32768, help="prefill_long prompt length")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--plan", default=PLAN)
    ap.add_argument("--port", type=int, default=8396)
    ap.add_argument("--card", default="2")
    ap.add_argument("--out", type=Path, default=Path("/tmp/nemotron-profile"))
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--max-num-batched-tokens", type=int, default=2048)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.82)
    ap.add_argument(
        "--timing",
        choices=("device", "host", "both", "off"),
        default="device",
        help="phase clock; 'both' records host and device per scope; 'off' is the no-instrumentation control run",
    )
    ap.add_argument(
        "--op-timing",
        action="store_true",
        help="also wrap vLLM CustomOp/PluggableLayer/nn.Module dispatch (op.<Class> scopes)",
    )
    ap.add_argument(
        "--graph",
        action="store_true",
        help="let vLLM capture CUDA graphs (default is --enforce-eager for phase timing)",
    )
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args(argv)

    if args.graph and args.timing != "off":
        ap.error("--graph requires --timing off: phase events and graph replay do not mix")

    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "cache"
    if not args.keep_cache and cache.exists():
        shutil.rmtree(cache)
    log_path = args.out / "server.log"
    phase_path = args.out / "phase.json"
    metrics_path = args.out / "metrics.json"
    audit_path = args.out / "audit.json"

    env = os.environ.copy()
    env.update(
        {
            "TILEINFER_PLAN": args.plan,
            "TILEINFER_PHASE_TIMING": args.timing,
            "TILEINFER_PHASE_PATH": str(phase_path),
            "TILEINFER_METRICS_PATH": str(metrics_path),
            "TILEINFER_AUDIT": str(audit_path),
            "ASCEND_RT_VISIBLE_DEVICES": str(args.card),
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_CACHE_ROOT": str(cache),
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    if args.timing == "off":
        env.pop("TILEINFER_PHASE_TIMING", None)
        env.pop("TILEINFER_PHASE_PATH", None)
    env["TILEINFER_OP_TIMING"] = "1" if args.op_timing else "0"
    base = f"http://127.0.0.1:{args.port}"
    cmd = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model,
        "--served-model-name",
        "nemotron",
        "--trust-remote-code",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
        "--port",
        str(args.port),
    ]
    if not args.graph:
        cmd.append("--enforce-eager")
    log_path.unlink(missing_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    result: dict[str, Any] = {"scenario": args.scenario, "ok": False, "base": base}
    try:
        result["startup_s"] = _wait_ready(base, proc, log_path)
        engine = _engine_pid(log_path)
        result["engine_pid"] = engine
        # Exclude model warm-up / allocator growth from the reported window.
        _stream(base, "The", 8)
        _stream(base, "The", 8)
        # Decode-only warm-up never executes the prefill chunk scan.  Run one short
        # prefill so lazily compiled scan kernels and their workspaces are resident
        # before the measured window (otherwise the first measured chunk carries a
        # one-off host/JIT gap that looks like a scan regression).
        _stream(base, _prompt_tokens(512), 1)
        time.sleep(0.5)
        moe_on = env.get("TILEINFER_MOE_STATS", "").strip().lower() in {"1", "true", "yes", "on"}
        moe_path = Path(env.get("TILEINFER_MOE_STATS_PATH") or "/tmp/tileinfer-moe-stats.json")
        if args.timing != "off":
            _reset(engine)
            time.sleep(0.5)
            if proc.poll() is not None:
                raise RuntimeError("server died after SIGUSR2 reset; phase handler not installed")
        if moe_on:
            # Clear the warm-up window: SIGUSR1 dumps and resets.  The empty dump is removed so
            # the post-measurement SIGUSR1 is the one that produces the reported file.
            try:
                os.kill(engine, signal.SIGUSR1)
                time.sleep(0.2)
                moe_path.unlink(missing_ok=True)
            except ProcessLookupError:
                pass
        result["measurement"] = _scenario(base, args.scenario, args.prompt_tokens)
        if args.timing != "off":
            result["phase"] = _snapshot(engine, phase_path)
        # MoE routing stats are opt-in; SIGUSR1 dumps the engine-side window even when
        # EngineCore exits without running atexit hooks.
        if moe_on:
            try:
                os.kill(engine, signal.SIGUSR1)
                deadline = time.time() + 10.0
                while time.time() < deadline and not moe_path.exists():
                    time.sleep(0.1)
                if moe_path.exists():
                    result["moe_stats"] = json.loads(moe_path.read_text())
            except (ProcessLookupError, PermissionError, json.JSONDecodeError):
                result["moe_stats"] = {"error": "SIGUSR1 dump failed"}
        result["ok"] = True
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        for path, key in ((phase_path, "phase"), (metrics_path, "metrics"), (audit_path, "audit")):
            if path.exists():
                try:
                    result[key] = json.loads(path.read_text())
                except json.JSONDecodeError:
                    result[key] = {"error": "invalid json", "path": str(path)}
        if isinstance(result.get("phase"), dict):
            result["phase_summary"] = _phase_summary(result["phase"])
            result["inference"] = result["phase"].get("inference")
        (args.out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n")
        print(json.dumps({k: result.get(k) for k in ("scenario", "ok", "startup_s", "measurement")}, ensure_ascii=False, indent=1))
        print(json.dumps(result.get("phase_summary", {}), ensure_ascii=False, indent=1))
        if result.get("metrics"):
            m = result["metrics"]
            print(
                json.dumps(
                    {
                        "captured_graphs": m.get("captured_graphs"),
                        "decode_calls": m.get("decode_calls"),
                        "decode_graph_hits": m.get("decode_graph_hits"),
                        "decode_fallbacks": m.get("decode_fallbacks"),
                        "errors": m.get("errors"),
                    },
                    ensure_ascii=False,
                )
            )
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
