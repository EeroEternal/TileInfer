"""End-to-end A/B for fused combine+mix, ABBA-ordered, with optional torch profiler traces.

Waits for a clean 2-card window (>=2 idle cards and no other vLLM/HCCL engine), then runs the
arms in the requested order (default ``ABBA``) so a linear drift of co-tenant load cancels out.
Each arm: start server (compiled, FULL_DECODE_ONLY), fixed prompt, 4K greedy check, 3 bench reps
(8 prompts, fixed 3840 tokens, c1), and -- when ``PROFILE=1`` -- a torch profiler trace of one
3840-token request. A measurement is valid only if every bench rep has 8/8 successes.

Run:
    bash -lc 'cd <repo> && source run_env.sh && export PYTHONPATH=<repo>:$PYTHONPATH && \
      AB_SEQ=ABBA PROFILE=1 python tools/qwen4_hc/ab_e2e.py'
"""

from __future__ import annotations

import glob
import json
import os
import re
import signal
import statistics
import subprocess
import time
import urllib.request

REPO = "/home/userlist/ww/TileInfer_xjx1"
VENV = "/home/userlist/ww/TileInfer_xjx1/.venv_qwen4"
MODEL = "/home/models/Qwen4-35B-A3B"
PORT = 18214
BASE = f"http://127.0.0.1:{PORT}"
OUT = "/tmp/kilo/ab_e2e_result.json"
STATUS = "/tmp/kilo/ab_e2e_status.txt"
MAX_WAIT_S = 3 * 3600
SEQ = list(os.environ.get("AB_SEQ", "ABBA").upper())
PROFILE = os.environ.get("PROFILE", "0") == "1"
N_REPS = int(os.environ.get("N_REPS", "3"))
N_PROMPTS = int(os.environ.get("N_PROMPTS", "8"))
IN_LEN = int(os.environ.get("IN_LEN", "3840"))
OUT_LEN = int(os.environ.get("OUT_LEN", "128"))


def _run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def free_cards():
    out = _run(["npu-smi", "info"]).stdout
    return sorted(int(m) for m in re.findall(r"No running processes found in NPU (\d+)", out))


def other_engine_running():
    out = _run(["ps", "-eo", "args"]).stdout
    for line in out.splitlines():
        if "ab_e2e.py" in line or "grep" in line:
            continue
        if ("vllm serve" in line) or ("VLLM::" in line) or ("serve_qwen4.py" in line):
            return True
    return False


def status(msg):
    with open(STATUS, "a") as fh:
        fh.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
    print(msg, flush=True)


def wait_window():
    t0 = time.time()
    last = 0.0
    while time.time() - t0 < MAX_WAIT_S:
        fc = free_cards()
        oe = other_engine_running()
        if len(fc) >= 2 and not oe:
            return fc[:2]
        if time.time() - last >= 60:
            last = time.time()
            status(f"wait: free={fc} other_engine={oe} elapsed={int(time.time()-t0)}s")
        time.sleep(20)
    return None


def health_ok():
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(proc, timeout=700):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        if health_ok():
            return True
        time.sleep(4)
    return False


def wait_engine_clear(tag, limit=120):
    waited = 0
    while other_engine_running():
        if waited >= limit:
            status(f"{tag}: force-cleaning leftover engines")
            subprocess.run(["pkill", "-9", "-f", "VLLM::"], capture_output=True)
            subprocess.run(["pkill", "-9", "-f", "serve_qwen4.py"], capture_output=True)
            time.sleep(15)
            waited = 0
        time.sleep(10)
        waited += 10


def start_arm(cards, combine, log, stats_prefix=None, prof_dir=None):
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(c) for c in cards)
    env["TILEINFER_QWEN4_HC_MIX"] = "0"                 # old research opt: off
    # FAIR "before/after": BOTH arms run the repo's Triton HC.mix (forced in the launcher) and
    # the repo's Triton combine (default on).  The ONLY difference is our fused single op:
    #   A (before): repo two-op path (combine + mix, stage-2 rstd channel)
    #   B (after) : our combined_and_mix fusion (same kernels, one op)
    env["TILEINFER_QWEN4_HC_FORCE_REPO_MIX"] = "1"
    env.pop("TILEINFER_DISABLE_QWEN4_HC_MIX", None)
    env.pop("TILEINFER_DISABLE_QWEN4_HC_COMBINE", None)
    env.setdefault("TILEINFER_QWEN4_HC_COMBINE", "1")   # repo combine on (default, explicit)
    env["TILEINFER_QWEN4_HC_COMBINE_MIX"] = "1" if combine else "0"
    if stats_prefix:
        env["TILEINFER_QWEN4_HC_COMBINE_MIX_STATS"] = stats_prefix
    if prof_dir and PROFILE:
        cmd_prof = ["--profiler-config", json.dumps({
            "profiler": "torch", "torch_profiler_dir": prof_dir,
            "torch_profiler_activities": ["CPU", "PrivateUse1"]})]
    else:
        cmd_prof = []
    cmd = [
        f"{VENV}/bin/python", f"{REPO}/tools/qwen4_hc/serve_qwen4.py", "serve", MODEL,
        "--trust-remote-code", "--tensor-parallel-size", "2", "--max-model-len", "8192",
        "--port", str(PORT), "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
        "--max-num-seqs", "8", "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.85",
        "--no-enable-prefix-caching",
    ] + cmd_prof
    fh = open(log, "w")
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p, fh


def stop_arm(proc, fh):
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=40)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    fh.close()
    time.sleep(8)


def post(path, body=None, timeout=300):
    data = json.dumps(body or {}).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read()
    return json.loads(raw) if raw.strip() else None  # /start_profile returns an empty body


def completion(prompt, max_tokens, logprobs=None, timeout=300):
    body = {"model": MODEL, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0}
    if logprobs:
        body["logprobs"] = logprobs
    return post("/v1/completions", body, timeout=timeout)


def bench():
    res = []
    for rep in range(N_REPS):
        out = _run([
            f"{VENV}/bin/vllm", "bench", "serve", "--backend", "openai",
            "--base-url", BASE, "--model", MODEL, "--tokenizer", MODEL,
            "--dataset-name", "random", "--random-input-len", str(IN_LEN),
            "--random-output-len", str(OUT_LEN), "--num-prompts", str(N_PROMPTS),
            "--max-concurrency", "1", "--seed", str(1000 + rep),
        ]).stdout
        rec = {}
        for key, pat in (("ttft", r"Mean TTFT \(ms\):\s*([0-9.]+)"),
                         ("tpot", r"Mean TPOT \(ms\):\s*([0-9.]+)"),
                         ("ok", r"Successful requests:\s*([0-9]+)")):
            m = re.search(pat, out)
            rec[key] = float(m.group(1)) if m else None
        res.append(rec)
    return res


def short_prompt():
    ch = completion("The capital of France is", 16, logprobs=5)["choices"][0]
    top = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
    return {"text": ch.get("text"), "top0": list(top[0].items())[:1]}


def greedy_4k():
    prompt = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 300).strip()
    d = completion(prompt, 8, logprobs=5)
    ch = d["choices"][0]
    top = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
    return {"prompt_tokens": d.get("usage", {}).get("prompt_tokens"),
            "text": ch.get("text"), "top0": list(top[0].items())[:1]}


def capture_profile(prof_dir):
    """Trace one 3840-token request with vLLM's torch profiler."""
    os.makedirs(prof_dir, exist_ok=True)
    post("/start_profile", {})
    t0 = time.time()
    completion(("alpha bravo charlie delta echo foxtrot golf hotel india juliet " * 300).strip(), 4)
    elapsed = time.time() - t0
    post("/stop_profile", {})
    time.sleep(25)  # let the worker flush the trace
    files = sorted(os.listdir(prof_dir)) if os.path.isdir(prof_dir) else []
    return {"dir": prof_dir, "request_s": round(elapsed, 3), "files": files[:6]}


def _read_stats(prefix):
    files = glob.glob(prefix + ".*")
    total = {"kernel_fused": 0, "fused_calls": 0, "fallback": 0, "plan_none": 0, "capture": 0, "orig": 0}
    for f in files:
        try:
            d = json.load(open(f))
            for k in total:
                total[k] += int(d.get(k, 0))
        except Exception:
            pass
    return len(files), total


def valid(bench_reps):
    return bool(bench_reps) and all(
        r.get("ok") == float(N_PROMPTS) and (r.get("ttft") or 0) > 0 for r in bench_reps)


def steady(bench_reps):
    """Median TTFT/TPOT over the warm reps (drop the first)."""
    warm = bench_reps[1:] if len(bench_reps) > 1 else bench_reps
    ttft = [r["ttft"] for r in warm if r.get("ttft")]
    tpot = [r["tpot"] for r in warm if r.get("tpot")]
    return (round(statistics.median(ttft), 2) if ttft else None,
            round(statistics.median(tpot), 2) if tpot else None)


def main():
    open(STATUS, "w").close()
    status(f"orchestrator started; seq={''.join(SEQ)} profile={PROFILE}; waiting for clean window")
    cards = wait_window()
    if cards is None:
        status("timed out waiting for a clean window")
        return 2
    status(f"window: cards={cards}")
    runs = []

    for idx, tag in enumerate(SEQ):
        combine = tag == "B"
        label = "A_baseline" if tag == "A" else "B_fused"
        log = f"/tmp/kilo/e2e_{idx}_{label}.log"
        prof_dir = f"/tmp/kilo/prof_{idx}_{label}"
        ok = False
        for attempt in range(1, 5):
            wait_engine_clear(f"{idx}:{label}")
            stats_prefix = f"/tmp/kilo/hcmixstats_{idx}_{attempt}"
            for _f in glob.glob(stats_prefix + ".*"):
                try:
                    os.remove(_f)
                except OSError:
                    pass
            status(f"[{idx}] {label}: attempt {attempt} (COMBINE_MIX={int(combine)}) on {cards}")
            p, fh = start_arm(cards, combine, log, stats_prefix, prof_dir)
            if not wait_ready(p):
                status(f"[{idx}] {label}: not ready; retry")
                stop_arm(p, fh)
                time.sleep(20)
                continue
            rec = {"idx": idx, "tag": tag, "label": label}
            try:
                rec["short"] = short_prompt()
                rec["greedy_4k"] = greedy_4k()
                rec["bench"] = bench()
                files, ks = _read_stats(stats_prefix)
                rec["fused_stats"] = ks
                rec["stats_files"] = files
                if combine:
                    fused_ok = files > 0 and ks["kernel_fused"] > 0 and ks["fallback"] == 0
                else:
                    fused_ok = ks["kernel_fused"] == 0  # baseline must not run our kernel
                rec["fused_verified"] = bool(fused_ok)
                if valid(rec["bench"]) and (rec["greedy_4k"].get("prompt_tokens") or 0) > 1024 and fused_ok:
                    rec["steady_ttft_tpot"] = steady(rec["bench"])
                    if PROFILE:
                        rec["profile"] = capture_profile(prof_dir)
                    runs.append(rec)
                    ok = True
                    status(f"[{idx}] {label}: VALID steady(ttft,tpot)={rec['steady_ttft_tpot']} "
                           f"4k={rec['greedy_4k'].get('top0')} fused={rec['fused_stats']}")
                else:
                    status(f"[{idx}] {label}: INVALID bench={rec.get('bench')} "
                           f"fused_verified={rec.get('fused_verified')} stats={rec.get('fused_stats')}")
            except Exception as exc:  # noqa: BLE001
                status(f"[{idx}] {label}: exception={exc!r}")
            finally:
                stop_arm(p, fh)
            if ok:
                break
            time.sleep(20)
        if not ok:
            runs.append({"idx": idx, "tag": tag, "label": label, "error": "invalid after retries"})

    summary = {}
    for tag in ("A", "B"):
        ttfts = [r["steady_ttft_tpot"][0] for r in runs if r.get("tag") == tag
                 and r.get("steady_ttft_tpot") and r["steady_ttft_tpot"][0] is not None]
        tpots = [r["steady_ttft_tpot"][1] for r in runs if r.get("tag") == tag
                 and r.get("steady_ttft_tpot") and r["steady_ttft_tpot"][1] is not None]
        if ttfts:
            summary[tag] = {"n": len(ttfts), "ttft_median": round(statistics.median(ttfts), 2),
                            "ttfts": ttfts, "tpot_median": round(statistics.median(tpots), 2)}
    if "A" in summary and "B" in summary and summary["A"]["ttft_median"]:
        summary["B_over_A_ttft"] = round(summary["B"]["ttft_median"] / summary["A"]["ttft_median"], 3)

    result = {"cards": cards, "seq": "".join(SEQ), "n_reps": N_REPS, "n_prompts": N_PROMPTS,
              "in_len": IN_LEN, "out_len": OUT_LEN, "runs": runs, "summary": summary}
    with open(OUT, "w") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    status(f"done; summary={json.dumps(summary)}; wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
