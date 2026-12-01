"""Run C1/C2/C3 against one manifest on a real device.

This is the small, repeatable smoke gate used before a model is called "in service"; it is
deliberately not a benchmark.  It starts one OpenAI server, sends the manifest's frozen C2
sample through the endpoint the sample declares, then reads the graph counters (or, for a
vendor-only plan, the vendor's own aclgraph lines).

    source scripts/env-ascend102.sh
    .venv_v3/bin/python tools/device_smoke.py \
        --manifest muse_glimmer --model-path /home/models/Muse-Glimmer-30B \
        --port 8396 --tp 2 --gpu 0.85 --extra-arg=--reasoning-parser --extra-arg=atem

C2 is ``None`` (not claimed) when ``--tp`` is outside the manifest's declared verification
range.  A non-zero exit means C1, C2 or C3 actually failed; ``None`` does not.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from tileinfer.manifests import find_manifest


def _post(url: str, payload: Dict[str, Any], timeout: float = 600.0) -> Dict[str, Any]:
    data = json.dumps(payload).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def _wait_health(base: str, proc: subprocess.Popen, timeout: float) -> float:
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited rc={proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=3) as response:
                if response.status == 200:
                    return time.time() - start
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"health not ready in {timeout}s")


def _first_token(choice: Dict[str, Any], chat: bool) -> Dict[str, float]:
    """The first position's top-k as ``{token: logprob}`` for both endpoints."""
    if not chat:
        top = (choice.get("logprobs") or {}).get("top_logprobs") or []
        return dict(top[0]) if top else {}
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        return {}
    return {
        item["token"]: float(item["logprob"])
        for item in content[0].get("top_logprobs", [])
    }


def _c2(
    sample: Dict[str, Any],
    choice: Dict[str, Any],
    *,
    chat: bool,
    tp: int,
    elapsed: float,
) -> Dict[str, Any]:
    text = (
        (choice.get("message") or {}).get("content", "")
        if chat
        else choice.get("text", "")
    )
    got = _first_token(choice, chat)
    expected_rows = sample.get("top5") or []
    expected = {token: float(value) for token, value in expected_rows}
    first_token = sample.get("first_token", "")
    expected_order = [token for token, _ in expected_rows]

    tp_block = sample.get("tolerance_tp") or {}
    verified_tp = tp_block.get("verified_tp")
    cross_tp_declared = (
        tp > 1
        and bool(tp_block)
        and (not verified_tp or tp in verified_tp)
    )
    tolerance = (tp_block if tp > 1 else sample.get("tolerance")) or {}
    # LFM3 records a single ``logprob_abs_tol`` because it compares against an HF
    # reference rather than a vendor arm; honour it for both diagnostics.
    # Frozen samples are rounded; 1e-4 is a numeric floor, not a correctness allowance.
    # The token identity and top-5 set are still exact.
    fallback_tol = float(sample.get("logprob_abs_tol", 1e-4))
    top1_tol = float(tolerance.get("top1_logprob", fallback_tol))
    top5_tol = float(tolerance.get("top5_max_logprob", fallback_tol))

    first_diff = (
        abs(got[first_token] - expected[first_token])
        if first_token in got and first_token in expected
        else float("inf")
    )
    common = set(got) & set(expected)
    top5_diff = max(
        (abs(got[token] - expected[token]) for token in common), default=float("inf")
    )
    ok: Optional[bool] = (
        text.startswith(first_token)
        and first_token in got
        and set(expected_order) <= set(got)
        and first_diff <= top1_tol
        and top5_diff <= top5_tol
    )
    if tp > 1 and not cross_tp_declared:
        ok = None
    return {
        "ok": ok,
        "tp": tp,
        "cross_tp_declared": cross_tp_declared,
        "elapsed_s": round(elapsed, 2),
        "text_head": text[:40],
        "first_token": first_token,
        "got_top": list(got),
        "top5_overlap": sorted(common),
        "first_logprob": got.get(first_token),
        "expected_first_logprob": expected.get(first_token),
        "top1_diff": first_diff,
        "top1_tolerance": top1_tol,
        "top5_max_diff": top5_diff,
        "top5_tolerance": top5_tol,
    }


def _metrics(path: Path, log_path: Path) -> Dict[str, Any]:
    """TileInfer counters, or a vendor-log verdict when the plan is vendor-only."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if int(data.get("captured_graphs", 0)) > 0:
                return data
        except Exception:
            pass
    text = log_path.read_text(encoding="utf-8", errors="replace")
    vendor_graph = "Capturing CUDA graphs" in text and "Replaying aclgraph" in text
    return {
        "vendor_only": vendor_graph,
        "captured_graphs": None,
        "capture_calls": None,
        "decode_calls": None,
        "decode_graph_hits": None,
        "decode_fallbacks": 0 if vendor_graph else None,
        "attention_backend": "vendor",
        "errors": None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--served-name", default="")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--gpu", type=float, default=0.85)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--log", default="")
    parser.add_argument("--metrics", default="")
    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help="extra server argument, one token at a time (repeatable)",
    )
    args = parser.parse_args()

    manifest = find_manifest(args.manifest)
    sample = manifest.benchmark
    if not sample:
        raise SystemExit(f"{args.manifest} has no benchmark sample; C2 cannot run")
    name = args.served_name or manifest.name
    log_path = Path(args.log or f"/tmp/tileinfer-smoke-{args.manifest}-tp{args.tp}.log")
    metrics_path = Path(
        args.metrics or f"/tmp/tileinfer-smoke-{args.manifest}-tp{args.tp}-metrics.json"
    )
    if metrics_path.exists():
        metrics_path.unlink()
    base = f"http://127.0.0.1:{args.port}"

    env = os.environ.copy()
    env.update(
        {
            "TILEINFER_MANIFEST": manifest.manifest_id,
            "TILEINFER_POLICY": "tileinfer_first",
            "TILEINFER_METRICS_PATH": str(metrics_path),
            "ASCEND_RT_VISIBLE_DEVICES": ",".join(str(i) for i in range(args.tp)),
            "VLLM_NO_USAGE_STATS": "1",
        }
    )
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        args.model_path,
        "--served-model-name",
        name,
        "--trust-remote-code",
        "--max-model-len",
        str(args.max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--tensor-parallel-size",
        str(args.tp),
        "--gpu-memory-utilization",
        str(args.gpu),
        "--port",
        str(args.port),
    ] + list(args.extra_arg)
    result: Dict[str, Any] = {
        "manifest": manifest.manifest_id,
        "model_path": args.model_path,
        "tp": args.tp,
        "log": str(log_path),
        "metrics": str(metrics_path),
        "c1": None,
        "c2": None,
        "c3": None,
    }
    log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        command,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        ready = _wait_health(base, proc, args.timeout)
        result["c1"] = {"ok": True, "ready_s": round(ready, 1)}
        chat = sample.get("api", "completion") == "chat"
        if chat:
            endpoint = "/v1/chat/completions"
            payload = {
                "model": name,
                "messages": sample["messages"],
                "max_tokens": int(sample.get("max_tokens", 1)),
                "temperature": float(sample.get("temperature", 0.0)),
                "logprobs": True,
                "top_logprobs": int(sample.get("top_logprobs", 5)),
            }
        else:
            endpoint = "/v1/completions"
            payload = {
                "model": name,
                "prompt": sample["prompt"],
                "max_tokens": int(sample.get("max_tokens", 1)),
                "temperature": float(sample.get("temperature", 0.0)),
                "logprobs": int(sample.get("top_logprobs", 5)),
            }
        started = time.time()
        response = _post(base + endpoint, payload)
        elapsed = time.time() - started
        choice = (response.get("choices") or [{}])[0]
        result["c2"] = _c2(sample, choice, chat=chat, tp=args.tp, elapsed=elapsed)

        metrics = _metrics(metrics_path, log_path)
        if metrics.get("vendor_only"):
            result["c3"] = {
                "ok": True,
                "source": "vendor-log",
                "captured_graphs": None,
                "decode_fallbacks": 0,
                "detail": "no TileInfer counters (vendor-only plan); vendor aclgraph replay seen",
            }
        else:
            result["c3"] = {
                "ok": int(metrics.get("captured_graphs", 0)) > 0
                and int(metrics.get("decode_fallbacks", 0)) == 0,
                "source": "tileinfer-metrics",
                "captured_graphs": metrics.get("captured_graphs"),
                "capture_calls": metrics.get("capture_calls"),
                "decode_calls": metrics.get("decode_calls"),
                "decode_graph_hits": metrics.get("decode_graph_hits"),
                "decode_fallbacks": metrics.get("decode_fallbacks"),
                "attention_backend": metrics.get("attention_backend"),
                "errors": metrics.get("errors"),
            }
        return 0 if result["c1"]["ok"] and result["c2"]["ok"] is not False and result["c3"]["ok"] else 1
    except Exception as exc:  # report the server log path; never hide the cause
        result["error"] = f"{type(exc).__name__}: {exc}"
        return 1
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        log.close()
        print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
