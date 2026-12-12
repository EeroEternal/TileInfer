"""One-server interleaved ABBA: vendor vs G2 + store 4→2 + pack/union/narrow.

All three features are installed once; per-rep file flags choose vendor or fused
paths.  Same process/cards/clock removes the server-restart drift that made the
sequential A/B unusable.
"""
from __future__ import annotations
import json, os, signal, statistics, subprocess, time, urllib.request

REPO = "/home/userlist/ww/TileInfer_xjx1"
VENV = f"{REPO}/.venv_qwen4"
MODEL = "/home/models/Qwen4-35B-A3B"
BASE = f"{REPO}/.work/qwen4/gbsa_interleaved"
PLAN = f"{REPO}/.work/qwen4/union_fuse_ab/plan.json"
CARDS = os.environ.get("CARDS", "0,1")
PORT = int(os.environ.get("PORT", "18221"))
SEEDS = [9201, 9202, 9203, 9204, 9205, 9206, 9207, 9208]
IN_LEN, OUT_LEN, N_PROMPTS = 3840, 1, 16
ARMS = ["A", "B", "B", "A"]
os.makedirs(f"{BASE}/logs", exist_ok=True)
FLAGS = {
    "compress": f"{BASE}/compress.flag",
    "store": f"{BASE}/store.flag",
    "union": f"{BASE}/union.flag",
}
ROWS = []


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def set_flags(on: bool) -> None:
    for path in FLAGS.values():
        with open(path, "w") as fh:
            fh.write("1" if on else "0")
    time.sleep(0.25)


def start():
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = CARDS
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH','')}"
    env["TILEINFER_PLAN"] = PLAN
    env.pop("TILEINFER_MANIFEST", None)
    env["TILEINFER_QWEN4_GBSA_COMPRESS"] = "1"
    env["TILEINFER_QWEN4_GBSA_STORE"] = "1"
    env["TILEINFER_QWEN4_GBSA_UNION_FUSE"] = "1"
    env["TILEINFER_QWEN4_GBSA_COMPRESS_STORE"] = "0"
    env["TILEINFER_QWEN4_GBSA_COMPRESS_FILE"] = FLAGS["compress"]
    env["TILEINFER_QWEN4_GBSA_STORE_FILE"] = FLAGS["store"]
    env["TILEINFER_QWEN4_GBSA_UNION_FUSE_FILE"] = FLAGS["union"]
    env["TILEINFER_QWEN4_HC_COMBINE"] = "1"
    env["TILEINFER_QWEN4_HC_FORCE_REPO_MIX"] = "0"
    env["TILEINFER_QWEN4_HC_COMBINE_MIX"] = "0"
    env["TILEINFER_INDEXER_CAPTURE"] = "0"
    env["VLLM_PORT"] = "18321"
    env["MASTER_PORT"] = "18321"
    env["HCCL_IF_BASE_PORT"] = "60000"
    cache = f"{BASE}/cache"
    os.makedirs(cache, exist_ok=True)
    env["VLLM_CACHE_ROOT"] = cache
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{cache}/inductor"
    path = f"{BASE}/logs/server.log"
    fh = open(path, "w")
    cmd = [f"{VENV}/bin/python", f"{REPO}/tools/qwen4_hc/serve_qwen4.py", "serve", MODEL,
           "--trust-remote-code", "--tensor-parallel-size", "2", "--max-model-len", "8192",
           "--served-model-name", "qwen4", "--port", str(PORT),
           "--compilation-config", '{"cudagraph_mode":"FULL_DECODE_ONLY"}',
           "--max-num-seqs", "8", "--max-num-batched-tokens", "16384",
           "--gpu-memory-utilization", "0.85", "--no-enable-prefix-caching",
           "--disable-log-requests"]
    p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT,
                         start_new_session=True)
    return p, fh, path


def stop(p, fh):
    try: os.killpg(os.getpgid(p.pid), signal.SIGTERM)
    except Exception: pass
    try: p.wait(timeout=45)
    except Exception:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except Exception: pass
    fh.close(); time.sleep(6)


def bench(seed, tag, n=N_PROMPTS, out_len=OUT_LEN):
    d = f"{BASE}/bench"; os.makedirs(d, exist_ok=True)
    fn = f"{tag}.json"
    cmd = [f"{VENV}/bin/vllm", "bench", "serve", "--backend", "openai",
           "--base-url", f"http://127.0.0.1:{PORT}", "--model", "qwen4", "--tokenizer", MODEL,
           "--dataset-name", "random", "--random-input-len", str(IN_LEN),
           "--random-output-len", str(out_len), "--num-prompts", str(n),
           "--max-concurrency", "1", "--ignore-eos", "--seed", str(seed),
           "--save-result", "--result-dir", d, "--result-filename", fn]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    path = os.path.join(d, fn)
    if not os.path.exists(path):
        return {"error": (r.stdout + r.stderr)[-800:]}
    data = json.load(open(path))
    return {k: data.get(k) for k in ("mean_ttft_ms", "median_ttft_ms", "mean_tpot_ms",
                                     "median_tpot_ms", "completed", "failed")}


def greedy():
    prompt = ("The quick brown fox jumps over the lazy dog. " * 120)[:4000]
    body = json.dumps({"model": "qwen4", "prompt": prompt, "max_tokens": 12,
                       "temperature": 0, "top_p": 1}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.loads(r.read())["choices"][0]["text"]


def main():
    set_flags(True)
    log("start server (all features installed, flags switch the path)")
    p, fh, path = start()
    try:
        t0 = time.time()
        while time.time() - t0 < 1200:
            if p.poll() is not None:
                log(f"server died:\n{open(path).read()[-2500:]}")
                raise SystemExit(4)
            if health():
                break
            time.sleep(5)
        else:
            raise SystemExit(4)
        log("ready")
        txt = open(path).read()
        for feat in ("gbsa_compress=installed", "gbsa_store=installed", "gbsa_union=installed"):
            log(f"{feat}: {feat in txt}")
        # warm both arms enough to leave the frequency/JIT ramp
        for round_ in range(3):
            for on in (False, True):
                set_flags(on)
                w = bench(5000 + round_ * 2 + int(on), f"warm_{round_}_{int(on)}", 16, 1)
                log(f"warm round {round_} on={on}: {w.get('mean_ttft_ms')}")
        if "raw-group path active" not in open(path).read():
            log("WARNING: union raw-group activation log missing")
        set_flags(False); g0 = greedy()
        set_flags(True); g1 = greedy()
        log(f"greedy equal: {g0 == g1}")
        for seed in SEEDS:
            for pos, arm in enumerate(ARMS):
                set_flags(arm == "B")
                r = bench(seed, f"s{seed}_{pos}_{arm}")
                r.update({"kind": "ttft", "arm": arm, "seed": seed, "pos": pos})
                ROWS.append(r)
                log(f"seed {seed} {arm}[{pos}]: ttft={r.get('mean_ttft_ms')} ok={r.get('completed')}/{r.get('failed')}")
                json.dump({"rows": ROWS}, open(f"{BASE}/results.json", "w"), indent=1)
        for arm in ("A", "B"):
            set_flags(arm == "B")
            r = bench(9300 + int(arm == "B"), f"tpot_{arm}", 8, 64)
            r.update({"kind": "tpot", "arm": arm})
            ROWS.append(r)
            log(f"{arm} tpot: {r.get('mean_tpot_ms')} ttft={r.get('mean_ttft_ms')}")
        summarize()
    finally:
        stop(p, fh)


def summarize():
    rows = [r for r in ROWS if r.get("kind") == "ttft" and r.get("mean_ttft_ms")]
    by = {}
    for r in rows:
        by.setdefault(r["seed"], {"A": [], "B": []})[r["arm"]].append(r["mean_ttft_ms"])
    for arm in ("A", "B"):
        v = [r["mean_ttft_ms"] for r in rows if r["arm"] == arm]
        log(f"{arm}: n={len(v)} ttft median={statistics.median(v):.2f} mean={statistics.mean(v):.2f} stdev={statistics.pstdev(v):.2f}")
    diffs = []
    for seed, pair in sorted(by.items()):
        if pair["A"] and pair["B"]:
            a, b = statistics.mean(pair["A"]), statistics.mean(pair["B"])
            diffs.append(b - a)
            log(f"seed {seed}: A={a:.2f} B={b:.2f} B-A={b-a:+.2f}")
    if diffs:
        log(f"paired B-A: median={statistics.median(diffs):+.2f} mean={statistics.mean(diffs):+.2f} "
            f"stdev={statistics.pstdev(diffs):.2f} B_better={sum(1 for d in diffs if d<0)}/{len(diffs)}")
    json.dump({"rows": ROWS, "paired_diffs": diffs}, open(f"{BASE}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
