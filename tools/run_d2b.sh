#!/usr/bin/env bash
# D2b: does the vendor's in-graph dual-stream of the shared-expert tail chain pay off?
#
# The knob is a plain AscendConfig field (`ascend_config.py:679`, default False), reachable
# through `--additional-config`, so this experiment needs no hook and no source change --
# which is exactly why it is worth measuring before writing any code (R56/R58).
#
# Judgement (R56, written before the run): the whole tail chain is 17.83 us/layer; its
# conservative recoverable part is 13.51 us/layer = 2.88% of the step.  Pass = the per-layer
# saving measured from the step wall is >= 10.81 us (80% of the conservative bound).  A
# `<= 0.90x` style threshold is NOT usable here: it is below the physical floor.
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"
RAW=$ROOT/.work/qwen4/design/raw
OUT=$RAW/R62_d2b.jsonl
: > "$OUT"
CARDS=${TILEINFER_LANE_CARDS:?run me under tools/device_lane.py}
PORT=18400

stop_serve() {
  local pf=$ROOT/.work/qwen4/serve.pid
  [[ -f $pf ]] || { sleep 5; return 0; }
  local p
  p=$(cat "$pf")
  kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 40); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -KILL -"$p" 2>/dev/null
  rm -f "$pf"
  # Do not start the next arm until the device memory is actually back: a 57 GB neighbour
  # (or our own dying workers) turns the next start into "free memory 4.23 GiB < 73.23 GiB".
  for _ in $(seq 1 40); do
    local used
    used=$(npu-smi info 2>/dev/null | awk -v c="$(echo "$CARDS" | cut -d, -f1)" '
      $0 ~ "^\\| *"c" *\\| Ascend" {seen=1; next}
      seen && /\/ *[0-9]+ *\|/ {n=split($0,a,"/"); gsub(/[^0-9]/,"",a[n]); print a[n]; exit}')
    [[ -z "$used" || "$used" -lt 4096 ]] && break
    sleep 3
  done
  sleep 4
}

run_arm() {
  local arm=$1 overlap=$2 rnd=$3
  local log=$ROOT/.work/qwen4/logs/r62_${arm}_${rnd}.log
  local extra=""
  # start_qwen4.sh:152 expands $EXTRA_ARGS inside a double-quoted string and then re-splits it
  # in the inner `bash -c`, so an unquoted JSON loses its spaces and `--additional-config` gets
  # `{"multistream_overlap_shared_expert":` as its value.  The single quotes are load-bearing;
  # without them this arm dies at startup with "unrecognized arguments" and the run proves
  # nothing (start_qwen4.sh:26-29 is the precedent).
  [[ "$overlap" == "1" ]] && extra="--additional-config '{\"multistream_overlap_shared_expert\": true}'"
  echo "=== arm=$arm overlap=$overlap round=$rnd $(date +%H:%M:%S)"
  stop_serve
  env ASCEND_RT_VISIBLE_DEVICES=$CARDS PORT=$PORT LOG=$log EXTRA_VLLM_ARGS="$extra" \
      bash start_qwen4.sh > "$RAW/R62_start_${arm}_${rnd}.out" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "START FAILED rc=$rc"; tail -8 "$RAW/R62_start_${arm}_${rnd}.out"; return 1
  fi
  local p cards_seen overlap_seen
  p=$(cat "$ROOT/.work/qwen4/serve.pid")
  cards_seen=$(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^ASCEND_RT_VISIBLE_DEVICES=' || echo MISSING)
  overlap_seen=$(grep -c "multistream_overlap_shared_expert" "$log" 2>/dev/null || echo 0)
  echo "--- self-proof pid=$p $cards_seen overlap_mentions=$overlap_seen"
  if [[ "$cards_seen" != "ASCEND_RT_VISIBLE_DEVICES=$CARDS" ]]; then
    echo "ABORT: wrong cards in the serving process"; return 1
  fi
  local js=$RAW/R62_bench_${arm}_${rnd}.json
  .work/qwen4/venv/bin/python "$ROOT/tools/ab_client.py" --port "$PORT" --out "$js" \
    > "$RAW/R62_client_${arm}_${rnd}.log" 2>&1 || { echo "BENCH FAILED"; return 1; }
  .work/qwen4/venv/bin/python - "$js" "$arm" "$overlap" "$rnd" >> "$OUT" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
j.update(arm=sys.argv[2], overlap=sys.argv[3], round=int(sys.argv[4]))
print(json.dumps(j, sort_keys=True))
PY
  tail -1 "$OUT"
  stop_serve
}

run_arm base 0 1 || exit 1
run_arm dual 1 1 || exit 1
run_arm base 0 2 || exit 1
run_arm dual 1 2 || exit 1
echo "=== done"
