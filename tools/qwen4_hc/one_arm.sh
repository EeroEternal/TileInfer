#!/usr/bin/env bash
# One self-contained A/B arm: start server, 3 bench reps, stop. Prints JSON.
#   one_arm.sh A|B /tmp/kilo/A.json
set -uo pipefail
ARM="${1:?A or B}"; OUT="${2:?out.json}"
REPO=/home/userlist/ww/TileInfer_xjx1
VENV="$REPO/.venv_qwen4"
MIX=0; [ "$ARM" = "B" ] && MIX=1
cd "$REPO"
export ASCEND_RT_VISIBLE_DEVICES=0,1
# shellcheck disable=SC1091
source /home/userlist/ww/qwen4_env/run_env.sh >/dev/null 2>&1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
export TILEINFER_QWEN4_HC_FORCE_REPO_MIX=1
export TILEINFER_QWEN4_HC_COMBINE=1
export TILEINFER_QWEN4_HC_COMBINE_MIX="$MIX"
rm -f /dev/shm/psm_* 2>/dev/null
LOG="/tmp/kilo/srv_${ARM}.log"
"$VENV/bin/python" tools/qwen4_hc/serve_qwen4.py serve /home/models/Qwen4-35B-A3B \
  --trust-remote-code --tensor-parallel-size 2 --max-model-len 8192 --port 18214 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --max-num-seqs 8 --max-num-batched-tokens 16384 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching > "$LOG" 2>&1 &
SRV=$!
cleanup() {
  kill -TERM "$SRV" 2>/dev/null
  for _ in $(seq 1 12); do kill -0 "$SRV" 2>/dev/null || break; sleep 2; done
  kill -9 "$SRV" 2>/dev/null
  pkill -9 -f 'serve_qwen[4]\.py' 2>/dev/null
  for p in $(pgrep -f 'VLLM::' 2>/dev/null); do
    pp=$(awk '/^PPid/{print $2}' /proc/$p/status 2>/dev/null)
    [ "$pp" = "1" ] && kill -9 "$p" 2>/dev/null
  done
  rm -f /dev/shm/psm_* 2>/dev/null
}
trap cleanup EXIT

ready=0
for _ in $(seq 1 160); do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:18214/health 2>/dev/null || true)
  [ "$code" = "200" ] && { ready=1; break; }
  kill -0 "$SRV" 2>/dev/null || break
  sleep 3
done
if [ "$ready" != "1" ]; then
  echo "{\"arm\":\"$ARM\",\"error\":\"not_ready\"}"
  exit 1
fi

/usr/bin/python3 - "$ARM" "$OUT" <<'PY'
import subprocess, re, json, sys
arm, out = sys.argv[1], sys.argv[2]
V="/home/userlist/ww/TileInfer_xjx1/.venv_qwen4/bin/vllm"
M="/home/models/Qwen4-35B-A3B"
res=[]
for i in range(3):
    r=subprocess.run([V,"bench","serve","--backend","openai","--base-url","http://127.0.0.1:18214",
        "--model",M,"--tokenizer",M,"--dataset-name","random","--random-input-len","3840",
        "--random-output-len","128","--num-prompts","8","--max-concurrency","1","--seed",str(3000+i)],
        capture_output=True,text=True).stdout
    def g(p):
        m=re.search(p,r); return float(m.group(1)) if m else None
    res.append({"ttft":g(r"Mean TTFT \(ms\):\s*([0-9.]+)"),
                "tpot":g(r"Mean TPOT \(ms\):\s*([0-9.]+)"),
                "ok":g(r"Successful requests:\s*([0-9]+)")})
json.dump({"arm":arm,"reps":res}, open(out,"w"))
print(json.dumps({"arm":arm,"reps":res}))
PY
