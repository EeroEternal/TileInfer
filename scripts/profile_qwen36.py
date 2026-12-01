#!/usr/bin/env python3
"""Per-op profile for a single-card Qwen3.6 server model (vLLM offline LLM).

It answers the first performance question: where does a decode step spend its time?
The trace is vLLM's torch profiler output; the summary below aggregates NPU-kernel events
by name so GDN / attention / MoE / sampler shares are visible.

    source /path/to/cann-9.3.0/set_env.sh
    ASCEND_RT_VISIBLE_DEVICES=0 /path/to/venv_v3/bin/python scripts/profile_qwen36.py \
        --model /home/models/Qwen3.6-35B-A3B --profile-dir /tmp/qwen36-prof
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import pathlib
import time
from collections import defaultdict


def _prompt(text: str, target_tokens: int, tokenizer) -> str:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if target_tokens > 0:
        ids = (ids * (target_tokens // max(len(ids), 1) + 1))[:target_tokens]
    return tokenizer.decode(ids)


def _latest_trace(directory: str) -> str | None:
    patterns = (
        "**/ASCEND_PROFILER_OUTPUT/op_statistic.csv",
        "**/*.json.gz",
        "**/*.pt.trace.json*",
    )
    for pattern in patterns:
        files = sorted(glob.glob(os.path.join(directory, pattern), recursive=True))
        if files:
            return files[-1]
    return None


def _load(path: str):
    if path.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _summarize(path: str, active: int) -> None:
    if path.endswith(".csv"):
        import csv

        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        rows.sort(key=lambda row: float(row.get("Total Time(us)", 0.0)), reverse=True)
        total = sum(float(row.get("Total Time(us)", 0.0)) for row in rows)
        print(f"device op total: {total / max(active, 1) / 1000.0:.3f} ms/iter")
        print(f"{'share':>7}  {'ms/iter':>9}  {'calls/iter':>10}  op / core")
        for row in rows[:30]:
            duration = float(row.get("Total Time(us)", 0.0))
            calls = float(row.get("Count", 0))
            share = duration / total * 100.0 if total else 0.0
            print(
                f"{share:6.2f}%  {duration / max(active, 1) / 1000.0:9.3f}  "
                f"{calls / max(active, 1):10.1f}  "
                f"{row.get('OP Type', '?')} / {row.get('Core Type', '?')}"
            )
        return
    data = _load(path)
    events = data.get("traceEvents", [])
    by_name: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    device_total = 0.0
    for event in events:
        if event.get("ph") != "X" or "dur" not in event:
            continue
        cat = str(event.get("cat", ""))
        if "Kernel" not in cat and "kernel" not in cat and "NPU" not in cat:
            continue
        name = str(event.get("name", "?"))
        duration = float(event.get("dur", 0.0))
        by_name[name][0] += duration
        by_name[name][1] += 1.0
        device_total += duration
    if not by_name:
        print("no kernel events in trace; categories:", sorted({str(e.get("cat")) for e in events})[:20])
        return
    print(f"device kernel total: {device_total / max(active, 1) / 1000.0:.3f} ms/iter")
    print(f"{'share':>7}  {'ms/iter':>9}  {'calls/iter':>10}  name")
    for name, (total, calls) in sorted(by_name.items(), key=lambda item: item[1][0], reverse=True)[:30]:
        share = total / device_total * 100.0 if device_total else 0.0
        print(
            f"{share:6.2f}%  {total / max(active, 1) / 1000.0:9.3f}  "
            f"{calls / max(active, 1):10.1f}  {name[:90]}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="/home/models/Qwen3.6-35B-A3B")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=16)
    parser.add_argument("--prompt-tokens", type=int, default=2048)
    parser.add_argument("--output-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--active", type=int, default=3)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--profile-dir", default="/tmp/qwen36-prof")
    parser.add_argument("--enforce-eager", action="store_true")
    args = parser.parse_args()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.config import ProfilerConfig

    if not torch.npu.is_available():
        print("no Ascend device")
        return 2
    pathlib.Path(args.profile_dir).mkdir(parents=True, exist_ok=True)
    print(
        f"device={torch.npu.get_device_name(0)} visible={os.environ.get('ASCEND_RT_VISIBLE_DEVICES', 'all')} "
        f"max_len={args.max_model_len} seqs={args.max_num_seqs}"
    )

    profiler = ProfilerConfig(
        profiler="torch",
        torch_profiler_dir=args.profile_dir,
        torch_profiler_with_stack=False,
        active_iterations=args.active,
        max_iterations=args.active,
        warmup_iterations=0,
        wait_iterations=0,
    )
    llm = LLM(
        model=args.model,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        profiler_config=profiler,
        disable_log_stats=False,
    )
    tokenizer = llm.get_tokenizer()
    prompt = _prompt(
        "The quick brown fox jumps over the lazy dog. ",
        args.prompt_tokens,
        tokenizer,
    )
    sampling = SamplingParams(temperature=0.0, max_tokens=args.output_tokens, ignore_eos=True)

    print("warmup...")
    for _ in range(args.warmup):
        llm.generate([prompt], sampling, use_tqdm=False)
    print("profile...")
    llm.start_profile()
    start = time.perf_counter()
    outputs = llm.generate([prompt], sampling, use_tqdm=False)
    elapsed = time.perf_counter() - start
    llm.stop_profile()
    text = outputs[0].outputs[0].text if outputs and outputs[0].outputs else ""
    print(f"generate: {elapsed:.3f}s, {len(text)} chars")
    trace = _latest_trace(args.profile_dir)
    print(f"trace={trace}")
    if trace:
        _summarize(trace, args.active)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
