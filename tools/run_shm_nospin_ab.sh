#!/usr/bin/env bash
# E1 (causal) A/B for the reader-side SHM no-spin fix, interleaved so host drift cannot be
# mistaken for an effect: ON, OFF, ON, OFF, each segment its own server start (busy_loop_s is
# fixed at queue construction, so there is no in-process switch) and no other change between
# segments.
#
#   ON  = TILEINFER_QWEN4_SHM_NO_SPIN=1      (reader waits in poller.poll, sleeps)
#   OFF = TILEINFER_QWEN4_SHM_NO_SPIN=0      (vendor: up to 1 s of sched_yield spin per read)
#
# Per segment: self-proof from /proc/<pid>/environ + the hook's own line, parity prompts
# (fixed greedy + fixed seed), then E1 at c=1 and c=8 with ISL64/OSL64 and 32 requests.  The
# judge takes the mean over the two ON and two OFF segments, and voids the window when the two
# ON segments differ by more than 5%.
#
#   MID=1      append one =0.005 segment (if c=1 improves but c=8 regresses, this is the knob)
#   E3=1       also run ISL2048/OSL256 c=1/c=8 in every segment (coverage, not the criterion)
#
# Run under the device lane, which sets TILEINFER_LANE_CARDS and holds the lock:
#   python3 tools/device_lane.py --cards 2 --wait-min 120 -- bash tools/run_shm_nospin_ab.sh
#
# Safety: only the pid in *our* pidfile ($ROOT/.work/qwen4/serve_shm.pid) is signalled, and a
# start is refused when the cards still have foreign device pids (BLOCKED_BY_TENANT, exit 4).
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"

CARDS=${TILEINFER_LANE_CARDS:?run me under tools/device_lane.py}
PORT=${PORT:-18310}
MODEL=${MODEL:-/home/models/Qwen4-35B-A3B}
PY=$ROOT/.work/qwen4/venv/bin/python
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RAW=$ROOT/.work/qwen4/design/raw/shm_nospin
mkdir -p "$RAW"
PIDFILE=$ROOT/.work/qwen4/serve_shm.pid
export PIDFILE
export ASCEND_RT_VISIBLE_DEVICES=$CARDS
START_TIMEOUT=${START_TIMEOUT:-600}
E1_REQUESTS=${E1_REQUESTS:-32}
E3_REQUESTS=${E3_REQUESTS:-16}
SEGMENTS=${SEGMENTS:-"1:1 0:1 1:2 0:2"}
MID=${MID:-0}
MID_VALUE=${MID_VALUE:-0.005}
E3=${E3:-0}
BLOCKED=0

echo "=== SHM no-spin E1 stamp=$STAMP cards=$CARDS port=$PORT nproc=$(nproc)"
echo "--- host: $(date '+%F %T') loadavg=$(cut -d' ' -f1-3 /proc/loadavg)"
echo "--- segments: $SEGMENTS  mid=$MID($MID_VALUE)  e3=$E3"

stop_serve() {
  [[ -f $PIDFILE ]] || { sleep 3; return 0; }
  local p
  p=$(cat "$PIDFILE")
  echo "--- stopping our serve pid=$p"
  kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -KILL -"$p" 2>/dev/null
  rm -f "$PIDFILE"
  sleep 8
}

#: Pids with a device context on our cards (empty when the cards are free).
card_pids() {
  npu-smi info | awk -F'|' -v cards=",${CARDS}," '
    { card=$2; pid=$3; gsub(/ /,"",card); gsub(/ /,"",pid);
      if (card ~ /^[0-9]+$/ && pid ~ /^[0-9]+$/ && index(cards, "," card ",")) print pid }' \
  | sort -u | tr '\n' ' '
}

#: The lane re-reads right before exec, but a non-lane orphan can still start on the same cards.
#: Refuse to share a card: two TP=2 servers on one pair OOM or, worse, yield a plausible number
#: for the wrong arm.
require_free_cards() {
  local i pids
  for i in $(seq 1 13); do
    pids=$(card_pids)
    if [[ -z ${pids// /} ]]; then
      [[ $i -gt 1 ]] && echo "--- cards $CARDS are free (waited $(( (i-1)*5 ))s)"
      return 0
    fi
    echo "--- cards $CARDS still busy (pids: $pids); waiting ${i}/13"
    sleep 5
  done
  echo "BLOCKED_BY_TENANT: cards $CARDS are occupied by pids $(card_pids); not starting"
  return 1
}

#: ``npu-smi`` process table + HBM for our cards, tagged OURS/OTHER by our pid tree.
card_table() {
  "$PY" - "$CARDS" "$PIDFILE" <<'PY'
import os, subprocess, sys

cards = {int(c) for c in sys.argv[1].split(",") if c.strip()}
try:
    root = int(open(sys.argv[2]).read().strip())
except Exception:
    root = None
children = {}
for entry in os.listdir("/proc"):
    if not entry.isdigit():
        continue
    try:
        text = open(f"/proc/{entry}/stat").read()
        rest = text[text.rindex(")") + 2:].split()
        children.setdefault(int(rest[1]), []).append(int(entry))
    except Exception:
        continue
ours, stack = set(), [root] if root else []
while stack:
    pid = stack.pop()
    if pid in ours:
        continue
    ours.add(pid)
    stack.extend(children.get(pid, []))
out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, check=False).stdout
procs, hbm, last = [], {}, None
for line in out.splitlines():
    parts = [p.strip() for p in line.split("|")]
    if len(parts) < 5:
        continue
    card = int(parts[1]) if parts[1].isdigit() else None
    if card is not None and card in cards and parts[2].isdigit():
        last = card
        procs.append((card, int(parts[2]), parts[3], "OURS" if int(parts[2]) in ours else "OTHER"))
    elif last is not None and parts[1] == "" and "/" in parts[4]:
        used, total = [x.strip() for x in parts[4].split("/")]
        if used.isdigit() and total.isdigit():
            hbm[last] = (int(used), int(total))
for card in sorted(cards):
    if card in hbm:
        used, total = hbm[card]
        print(f"  card {card}: hbm {used}/{total} MiB (free {total - used} MiB)")
for card, pid, name, tag in sorted(procs):
    print(f"  card {card}: pid={pid} {name:20s} {tag}")
if not procs:
    print("  (no device processes on our cards)")
PY
}

run_bench() { # tag conc requests isl osl arm rep
  local tag=$1 conc=$2 requests=$3 isl=$4 osl=$5 arm=$6 rep=$7
  local out=$RAW/${tag}_c${conc}_arm${arm}_r${rep}_${STAMP}.json
  "$PY" tools/shm_nospin_cpu.py --cards "$CARDS" --label "${tag}_c${conc}_arm${arm}_r${rep}" \
    --stamp "$STAMP" --out "$RAW" -- \
    "$PY" tools/bench_sweep.py --base "http://127.0.0.1:$PORT" --model "$MODEL" --concurrency "$conc" \
      --requests "$requests" --prompt-tokens "$isl" --max-tokens "$osl" --out "$out"
  local rc=$?
  [[ $rc -eq 0 && -s $out ]] || { echo "BENCH FAILED ${tag} c=${conc} arm=${arm} r=${rep} rc=$rc"; return 1; }
  "$PY" - "$out" <<'PY'
import json, sys
lvl = json.load(open(sys.argv[1]))["levels"][0]
print("--- c={concurrency} ok={ok}/{requests} tpot p50/p90={tpot_p50_ms}/{tpot_p90_ms} ms "
      "ttft p50={ttft_p50_ms} ms out={out_tokens_per_s} tok/s".format(**lvl))
PY
}

arm_gates() { # arm log value
  local arm=$1 log=$2 value=$3 pid envval installed notreq proof
  pid=$(cat "$PIDFILE")
  envval=$(tr '\0' '\n' < /proc/"$pid"/environ | grep -E '^TILEINFER_QWEN4_SHM_NO_SPIN=' || true)
  installed=$(grep -c "shm_no_spin=installed(" "$log" 2>/dev/null || true)
  notreq=$(grep -c "shm_no_spin=not-requested(" "$log" 2>/dev/null || true)
  proof=$(grep -o "shm_no_spin=installed(readers=[0-9]* busy_loop_s_seen=[^;]*" "$log" 2>/dev/null | sort -u || true)
  proof+=" $(grep -o "shm_no_spin first reader busy_loop_s=[0-9.]*" "$log" 2>/dev/null | sort -u || true)"
  echo "--- self-proof arm=$arm pid=$pid $envval"
  echo "    selfreport: installed=$installed not-requested=$notreq"
  echo "    reader proof: ${proof:-<none>}"
  if [[ "$envval" != "TILEINFER_QWEN4_SHM_NO_SPIN=$value" ]]; then
    echo "ABORT: the switch the process carries is not the arm's value"; return 1
  fi
  if [[ $arm != 0 ]]; then
    # Either the one-line report shows a reader (readers>=1) or the first-reader marker did:
    # both prove the wrap existed *before* a reader was constructed, which is the whole risk.
    grep -qE "shm_no_spin=installed\(readers=[1-9]|shm_no_spin first reader busy_loop_s=0" "$log" \
      || { echo "ABORT: no reader was constructed after the wrap, or its window is not the arm's"; return 1; }
  else
    [[ $installed -eq 0 ]] || { echo "ABORT: hook installed in the off arm"; return 1; }
    [[ $notreq -ge 1 ]] || { echo "ABORT: the off arm did not report not-requested"; return 1; }
  fi
}

run_segment() { # arm rep value
  local arm=$1 rep=$2 value=$3
  local log=$RAW/serve_arm${arm}_r${rep}_${STAMP}.log
  echo
  echo "================ SEGMENT arm=$arm rep=$rep value=$value  $(date '+%F %T')"
  stop_serve
  echo "--- npu-smi before start (arm $arm r$rep)"
  npu-smi info | tee "$RAW/npusmi_before_arm${arm}_r${rep}_${STAMP}.txt" >/dev/null
  card_table
  require_free_cards || { BLOCKED=1; return 1; }
  local attempt ok=0
  for attempt in 1 2; do
    echo "--- starting (attempt $attempt): TILEINFER_QWEN4_SHM_NO_SPIN=$value log=$log"
    # Fresh compile cache per start on purpose: reusing one across processes made the second
    # start load npugraph_ex artifacts that are process-local for graphs containing Triton
    # kernels and die with "too many values to unpack (expected 13)" during capture.  A cold
    # compile is 3-4 min per segment, but it is the only way the four segments are identical in
    # every respect except the switch.
    TILEINFER_QWEN4_SHM_NO_SPIN=$value TILEINFER_DISABLE_QWEN4_SHM_NO_SPIN=0 \
      PORT=$PORT LOG=$log START_TIMEOUT=$START_TIMEOUT bash start_qwen4.sh \
      && ok=1 && break
    echo "START FAILED (arm $arm r$rep attempt $attempt); tail:"; tail -20 "$log"
    # A start that dies on "free memory less than desired" means the card still has somebody
    # else's HBM: a pid table can look empty while ~75 GiB is still held.  That is a blocked
    # window, not a broken arm, so it must not burn the retry - the waiter will come back.
    if grep -q "Free memory on device" "$log" 2>/dev/null; then
      echo "BLOCKED_BY_TENANT: cards $CARDS have no free HBM at start time (see $log)"
      BLOCKED=1; stop_serve; return 1
    fi
    stop_serve; sleep 10
  done
  [[ $ok == 1 ]] || return 1
  arm_gates "$arm" "$log" "$value" || { stop_serve; return 1; }
  echo "--- npu-smi after start (arm $arm r$rep)"; card_table
  echo "--- loadavg $(cut -d' ' -f1-3 /proc/loadavg)"

  "$PY" tools/shm_nospin_parity.py --base "http://127.0.0.1:$PORT" --model "$MODEL" \
    --out "$RAW/parity_arm${arm}_r${rep}_${STAMP}.json" \
    || { echo "ABORT: parity client failed"; stop_serve; return 1; }

  run_bench e1 1 "$E1_REQUESTS" 64 64 "$arm" "$rep" || { stop_serve; return 1; }
  run_bench e1 8 "$E1_REQUESTS" 64 64 "$arm" "$rep" || { stop_serve; return 1; }
  if [[ $E3 == 1 ]]; then
    run_bench e3 1 "$E3_REQUESTS" 2048 256 "$arm" "$rep" || { stop_serve; return 1; }
    run_bench e3 8 "$E3_REQUESTS" 2048 256 "$arm" "$rep" || { stop_serve; return 1; }
  fi
  echo "--- loadavg $(cut -d' ' -f1-3 /proc/loadavg)"
  echo "--- npu-smi before stop (arm $arm r$rep)"; card_table
  echo "--- hook lines in the serve log:"
  grep -E "shm_no_spin=|SpinCondition" "$log" | tail -4
  stop_serve
  echo "================ SEGMENT arm=$arm r$rep done $(date '+%F %T')"
}

for spec in $SEGMENTS; do
  arm=${spec%%:*}
  rep=${spec##*:}
  run_segment "$arm" "$rep" "$arm" || {
    echo "segment arm=$arm r$rep failed"
    [[ $BLOCKED == 1 ]] && exit 4
    exit 1
  }
done
if [[ $MID == 1 ]]; then
  run_segment mid 1 "$MID_VALUE" || { echo "MID segment failed"; [[ $BLOCKED == 1 ]] && exit 4; exit 1; }
fi

echo
echo "=== parity across arms"
"$PY" tools/shm_nospin_parity.py \
  --compare "$RAW/parity_arm1_r1_${STAMP}.json" "$RAW/parity_arm0_r1_${STAMP}.json" \
  | tee "$RAW/parity_compare_${STAMP}.txt"
echo "parity rc=$?"

echo
echo "=== judgement"
"$PY" tools/shm_nospin_judge.py --raw "$RAW" --stamp "$STAMP" | tee "$RAW/judge_${STAMP}.txt"
echo "=== raw: $RAW (stamp $STAMP)"
