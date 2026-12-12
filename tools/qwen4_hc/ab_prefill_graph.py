"""Sequential ABBA A/B: FULL_DECODE_ONLY (prefill eager) vs FULL_AND_PIECEWISE.

Both arms use the same model, plan-free config, 4K input / 1 token output, and
the same eight seeds.  A=mode decode-only, B=mode full+piecewise.  The only
difference is the compilation config.  Saves TTFT/TPOT and greedy text.
"""
from __future__ import annotations
import json, os, signal, statistics, subprocess, time, urllib.request

REPO = "/home/userlist/ww/TileInfer_xjx1"
VENV = f"{REPO}/.venv_qwen4"
MODEL = "/home/models/Qwen4-35B-A3B"
BASE = f"{REPO}/.work/qwen4/prefill_graph"
PLAN = ""  # no plan: the only variable is cudagraph mode
CARDS = os.environ.get("CARDS", "0,1")
PORT = int(os.environ.get("PORT", "18221"))
SEEDS = [8101, 8102, 8103, 8104, 8105, 8106, 8107, 8108]
IN_LEN, OUT_LEN, N_PROMPTS = 3840, 1, 16
os.makedirs(f"{BASE}/logs", exist_ok=True)
ROWS = []
MODES = {"A": "FULL_DECODE_ONLY", "B": "FULL_AND_PIECEWISE"}


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def health():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3) as r:
            return r.status == 200
    except Exception:
        return False


def start(arm, idx):
    mode = MODES[arm]
    env = dict(os.environ)
    env["ASCEND_RT_VISIBLE_DEVICES"] = CARDS
    env["PYTHONPATH"] = f"{REPO}:{env.get('PYTHONPATH','')}"
    env["TILEINFER_QWEN4_HC_COMBINE"] = "1"
    env["TILEINFER_QWEN4_HC_FORCE_REPO_MIX"] = "0"
    env["TILEINFER_QWEN4_HC_COMBINE_MIX"] = "0"
    env["TILEINFER_INDEXER_CAPTURE"] = "0"
    env["VLLM_PORT"] = "18321"
    env["MASTER_PORT"] = "18321"
    env["HCCL_IF_BASE_PORT"] = str(60000 + idx * 1000)
    cache = f"{BASE}/cache/{arm}_{idx}"
    os.makedirs(cache, exist_ok=True)
    env["VLLM_CACHE_ROOT"] = cache
    env["TORCHINDUCTOR_CACHE_DIR"] = f"{cache}/inductor"
    path = f"{BASE}/logs/{idx}_{arm}.log"
    fh = open(path, "w")
    cmd = [f"{VENV}/bin/python", f"{REPO}/tools/qwen4_hc/serve_qwen4.py", "serve", MODEL,
           "--trust-remote-code", "--tensor-parallel-size", "2", "--max-model-len", "8192",
           "--served-model-name", "qwen4", "--port", str(PORT),
           "--compilation-config", json.dumps({"cudagraph_mode": mode}),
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
    fh.close(); time.sleep(8)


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
    order = ["A", "B", "B", "A"]
    for idx, arm in enumerate(order):
        log(f"start {idx} arm={arm} mode={MODES[arm]}")
        p, fh, path = start(arm, idx)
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
            log(f"{arm} ready")
            log(f"warmup {arm}: {bench(5000, f'{idx}_{arm}_warm', 8, 1)}")
            try:
                g = greedy()
                log(f"greedy {arm}: {g[:80]!r}")
                ROWS.append({"kind": "greedy", "arm": arm, "text": g})
            except Exception as exc:
                log(f"greedy failed: {exc!r}")
            txt = open(path).read()
            log(f"{arm} capture PW={txt.count('Capturing CUDA graphs (PIECEWISE)')} "
                f"FULL={txt.count('Capturing CUDA graphs (FULL)')}")
            for seed in SEEDS:
                res = bench(seed, f"{idx}_{arm}_{seed}")
                res.update({"arm": arm, "seed": seed, "start": idx, "mode": MODES[arm]})
                ROWS.append(res)
                log(f"{arm} seed {seed}: ttft={res.get('mean_ttft_ms')} tpot={res.get('mean_tpot_ms')} "
                    f"ok={res.get('completed')}/{res.get('failed')}")
                json.dump(ROWS, open(f"{BASE}/results.json", "w"), indent=1)
        finally:
            stop(p, fh)
    summarize()


def summarize():
    rows = [r for r in ROWS if r.get("kind") != "greedy" and r.get("mean_ttft_ms")]
    by_seed = {}
    for r in rows:
        by_seed.setdefault(r["seed"], {"A": [], "B": []})[r["arm"]].append(r["mean_ttft_ms"])
    for arm in ("A", "B"):
        vals = [r["mean_ttft_ms"] for r in rows if r["arm"] == arm]
        tpot = [r["mean_tpot_ms"] for r in rows if r["arm"] == arm]
        if vals:
            log(f"{arm}: n={len(vals)} ttft median={statistics.median(vals):.2f} "
                f"mean={statistics.mean(vals):.2f} stdev={statistics.pstdev(vals):.2f} | "
                f"tpot median={statistics.median(tpot):.3f}")
    diffs = []
    for seed, pair in sorted(by_seed.items()):
        if pair["A"] and pair["B"]:
            a, b = statistics.mean(pair["A"]), statistics.mean(pair["B"])
            diffs.append(b - a)
            log(f"seed {seed}: A={a:.2f} B={b:.2f} B-A={b-a:+.2f}")
    if diffs:
        log(f"paired B-A: median={statistics.median(diffs):+.2f} mean={statistics.mean(diffs):+.2f} "
            f"stdev={statistics.pstdev(diffs):.2f} B_better={sum(1 for d in diffs if d < 0)}/{len(diffs)}")
    json.dump({"rows": ROWS, "paired_diffs": diffs}, open(f"{BASE}/results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
