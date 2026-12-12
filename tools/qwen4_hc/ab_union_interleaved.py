"""Interleaved ABBA A/B for the Qwen4 prefill pack+QsaUnionInputs fusion.

One server is started with the union hook installed and a per-step runtime flag
file.  ``TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE`` is toggled between requests:

* flag 0 -> vendor pack
* flag 1 -> raw-group copy (only for prefill-only, non-skip_topk steps)

Because both arms share the same process, model, cards and clock, this removes
the server-restart drift that dominates a 0.6 ms TTFT delta.  Each seed runs
A,B,B,A with the same prompt set, and the summary is the paired difference.

Usage::

    source /home/userlist/ww/qwen4_env/run_env.sh
    CARDS=0,1 python tools/qwen4_hc/ab_union_interleaved.py

Exit 3 if the fused path never logs activation.
"""
from __future__ import annotations

import json, os, signal, statistics, subprocess, time, urllib.request

REPO = "/home/userlist/ww/TileInfer_xjx1"
VENV = f"{REPO}/.venv_qwen4"
MODEL = "/home/models/Qwen4-35B-A3B"
BASE = f"{REPO}/.work/qwen4/union_fuse_ab"
PLAN = os.environ.get("PLAN", f"{BASE}/plan.json")
CARDS = os.environ.get("CARDS", "0,1")
PORT = int(os.environ.get("PORT", "18221"))
FLAG = f"{BASE}/union_flag"
LOG_DIR = f"{BASE}/interleaved"
OUT = f"{BASE}/interleaved_results.json"
SEEDS = [5201, 5202, 5203, 5204, 5205, 5206, 5207, 5208]
IN_LEN, OUT_LEN, N_PROMPTS = 3840, 1, 16
ARMS = ["A", "B", "B", "A"]
os.makedirs(LOG_DIR, exist_ok=True)
ROWS = []


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def set_flag(value):
    with open(FLAG, "w") as fh:
        fh.write("1" if value else "0")
    time.sleep(0.2)


def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start():
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = CARDS
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH','')}"
    env["TILEINFER_PLAN"] = PLAN
    env.pop("TILEINFER_MANIFEST", None)
    env["TILEINFER_QWEN4_GBSA_UNION_FUSE"] = "1"
    env["TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE"] = FLAG
    env["TILEINFER_QWEN4_GBSA_COMPRESS"] = "0"
    env["TILEINFER_QWEN4_GBSA_STORE"] = "0"
    env["TILEINFER_QWEN4_HC_COMBINE"] = "1"
    env["TILEINFER_QWEN4_HC_FORCE_REPO_MIX"] = "0"
    env["TILEINFER_QWEN4_HC_COMBINE_MIX"] = "0"
    env["TILEINFER_INDEXER_CAPTURE"] = "0"
    env["VLLM_PORT"] = "18321"
    env["MASTER_PORT"] = "18321"
    env["HCCL_IF_BASE_PORT"] = "60000"
    # Concurrent Qwen4 servers share /root/.cache/vllm by default and can delete
    # each other's compile cache.  Give this A/B run a private root.
    cache = f"{BASE}/cache/{CARDS.replace(',', '_')}_{int(time.time())}"
    os.makedirs(cache, exist_ok=True)
    env["VLLM_CACHE_ROOT"] = cache
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{cache}/inductor"
    log_path = f"{LOG_DIR}/server_{CARDS.replace(',', '_')}.log"
    fh = open(log_path, "w")
    cmd = [f"{VENV}/bin/python", f"{REPO}/tools/qwen4_hc/serve_qwen4.py", "serve", MODEL,
           "--trust-remote-code", "--tensor-parallel-size", "2", "--max-model-len", "8192",
           "--served-model-name", "qwen4", "--port", str(PORT),
           "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
           "--max-num-seqs", "8", "--max-num-batched-tokens", "16384",
           "--gpu-memory-utilization", "0.85", "--no-enable-prefix-caching",
           "--disable-log-requests"]
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p, fh, log_path


def stop(p, fh):
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: pass
    try: p.wait(timeout=45)
    except Exception:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception: pass
    fh.close(); time.sleep(6)


def bench(seed, tag):
    d = f"{LOG_DIR}/bench"; os.makedirs(d, exist_ok=True)
    fn = f"{tag}.json"
    cmd = [f"{VENV}/bin/vllm", "bench", "serve", "--backend", "openai",
           "--base-url", f"http://127.0.0.1:{PORT}", "--model", "qwen4", "--tokenizer", MODEL,
           "--dataset-name", "random", "--random-input-len", str(IN_LEN),
           "--random-output-len", str(OUT_LEN), "--num-prompts", str(N_PROMPTS),
           "--max-concurrency", "1", "--ignore-eos", "--seed", str(seed),
           "--save-result", "--result-dir", d, "--result-filename", fn]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1200)
    path = os.path.join(d, fn)
    if not os.path.exists(path):
        return {"error": (r.stdout + r.stderr)[-600:]}
    data = json.load(open(path))
    return {k: data.get(k) for k in ("mean_ttft_ms", "median_ttft_ms", "mean_tpot_ms",
                                     "median_tpot_ms", "completed", "failed")}


def greedy():
    prompt = ("The quick brown fox jumps over the lazy dog. " * 120)[:4000]
    body = json.dumps({"model": "qwen4", "prompt": prompt, "max_tokens": 24,
                       "temperature": 0, "top_p": 1}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())["choices"][0]["text"]


def save():
    json.dump(ROWS, open(OUT, "w"), indent=1)


def summarize():
    rows = [r for r in ROWS if r.get("kind") == "bench" and r.get("mean_ttft_ms")]
    per_arm = {"A": [], "B": []}
    for r in rows:
        per_arm[r["arm"]].append(r)
    for arm in ("A", "B"):
        vals = per_arm[arm]
        ttft = [v["mean_ttft_ms"] for v in vals]
        log(f"{arm}: n={len(vals)} median={statistics.median(ttft):.3f} "
            f"mean={statistics.mean(ttft):.3f} stdev={statistics.pstdev(ttft):.3f}")
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {"A": [], "B": []})[r["arm"]].append(r["mean_ttft_ms"])
    diffs = []
    for seed, pair in sorted(by_seed.items()):
        if not pair["A"] or not pair["B"]:
            continue
        a, b = statistics.mean(pair["A"]), statistics.mean(pair["B"])
        diffs.append(b - a)
        log(f"seed {seed}: A={a:.3f} B={b:.3f} B-A={b-a:+.3f} ms")
    if diffs:
        log(f"paired B-A: median={statistics.median(diffs):+.3f} "
            f"mean={statistics.mean(diffs):+.3f} stdev={statistics.pstdev(diffs):.3f} "
            f"B_better={sum(1 for d in diffs if d < 0)}/{len(diffs)}")
    json.dump({"rows": ROWS, "paired_diffs": diffs}, open(OUT, "w"), indent=1)


def main():
    set_flag(False)
    log(f"start on {CARDS}, plan {PLAN}")
    p, fh, path = start()
    try:
        t0 = time.time()
        while time.time() - t0 < 900:
            if p.poll() is not None:
                log(f"server died:\n{open(path).read()[-2000:]}")
                raise SystemExit(4)
            if health():
                break
            time.sleep(5)
        else:
            raise SystemExit(4)
        log("ready")
        # warm the vendor and fused paths
        for flag, label in ((False, "A"), (True, "B")):
            set_flag(flag)
            log(f"warm {label}: {bench(5000, f'warm_{label}')}")
        if "raw-group path active" not in open(path).read():
            log("fused path did not activate")
            raise SystemExit(3)
        set_flag(False); g0 = greedy()
        set_flag(True); g1 = greedy()
        log(f"greedy equal: {g0 == g1}")
        for seed in SEEDS:
            for pos, arm in enumerate(ARMS):
                set_flag(arm == "B")
                r = bench(seed, f"s{seed}_{pos}_{arm}")
                r.update({"kind": "bench", "arm": arm, "seed": seed, "pos": pos,
                          "flag": arm == "B"})
                ROWS.append(r); save()
                log(f"seed {seed} {arm}[{pos}]: ttft={r.get('mean_ttft_ms')} "
                    f"ok={r.get('completed')}/{r.get('failed')}")
        summarize()
    finally:
        stop(p, fh)


if __name__ == "__main__":
    main()
