#!/usr/bin/env bash
# B2: interleaved A/B for the step-prep fusion, with per-arm environment self-proof.
#
# Run under the device lane so the card choice is made by measured free HBM:
#   tools/device_lane.py --cards 2 --wait-min 60 -- bash tools/run_b2_step_prep.sh
#
# Safety: the only process this script ever signals is the pid recorded in
# .work/qwen4/serve.pid by start_qwen4.sh.  There is deliberately no pkill/pgrep-wide
# kill: the neighbour on this host also runs `vllm serve` for the same model, and a
# pattern kill would take it down.
#
# R75 (R74 audit M1/M4/M5/M6/M7):
#   * liveness is parsed from the exact field `step_prep=<state>` (tools/liveness_probe.py);
#     unknown/conflict aborts the arm instead of being recorded as a guess.
#   * TILEINFER_STEP_PREP_MANIFEST=1 is set, and the manifest counters are written into the
#     JSONL so the judge can require "the seam was hit", not just "the variable was set".
#   * the pre-registration (metrics, effect, pairs) is written before the first arm.
#   * an arm that did not deliver 24/24 requests or whose client failed is recorded as
#     invalid and stops the run; it is not silently appended as a smaller sample.
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"

CARDS=${TILEINFER_LANE_CARDS:?run me under tools/device_lane.py}
PORT=18300
PY=$ROOT/.work/qwen4/venv/bin/python
RAW=$ROOT/.work/qwen4/design/raw
OUT=$RAW/R60_b2.jsonl
PAIRS_PLANNED=5
EFFECT_US=900
# The contamination gate only catches runaway hosts; what protects the pairs is the arm-level
# load-match gate in the judge (--load-dir).  Declare both before the first arm.
ALLOW_LOAD=${ALLOW_LOAD:-12}
# Never truncate: an earlier version did, and a later run silently ate the previous one's
# four arms (only the numbers pasted into a message survived).  Rotate instead.
if [[ -s $OUT ]]; then
  mv "$OUT" "${OUT%.jsonl}_prev_$(date +%H%M%S).jsonl"
fi

# Pre-registration (R74 F10 / R75 M6): fixed before any number exists, so the metric, the
# effect size and the pair count cannot be chosen after looking at the data.
META=$RAW/R60_b2.meta.json
"$PY" - "$META" "$PAIRS_PLANNED" "$EFFECT_US" <<'PY'
import json, sys
meta = {
    "metric_primary": "per_req_p50_ms",
    "metric_co": "tpot_p50_ms",
    "effect_us": float(sys.argv[3]),
    "aa_max_us": 50.0,
    "min_pairs": 5,
    "pairs_planned": int(sys.argv[2]),
    "requests_ok": 24,
    "sign_alpha": 0.05,
    "load_match_us": 1.5,
    "arm_spread_us": 1500.0,
}
json.dump(meta, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print("[pre-registration] " + sys.argv[1] + " " + json.dumps(meta, sort_keys=True))
PY

stop_serve() {
  local pf=$ROOT/.work/qwen4/serve.pid
  [[ -f $pf ]] || { sleep 5; return 0; }
  local p
  p=$(cat "$pf")
  kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -KILL -"$p" 2>/dev/null
  rm -f "$pf"
  sleep 8
}

run_arm() {
  local arm=$1 qsa=$2 rnd=$3
  local log=$ROOT/.work/qwen4/logs/r60_${arm}_${rnd}.log
  mkdir -p "$(dirname "$log")"
  echo "=== arm=$arm QSA=$qsa round=$rnd  $(date +%H:%M:%S)"
  stop_serve
  # MANIFEST=1 enables the dump at all; MANIFEST_EVERY makes the hot path print it periodically.
  # Without the first one, qwen4_step_prep.py's `if env["manifest"]` keeps _MANIFEST_EVERY at 0
  # and the periodic line never fires (R74 F4: four logs, zero lines).
  env ASCEND_RT_VISIBLE_DEVICES=$CARDS \
      TILEINFER_STEP_PREP_QSA=$qsa \
      TILEINFER_STEP_PREP_MANIFEST=1 \
      TILEINFER_STEP_PREP_MANIFEST_EVERY=100 \
      PORT=$PORT LOG=$log \
      bash start_qwen4.sh > "$RAW/R60_start_${arm}_${rnd}.out" 2>&1
  local rc=$?
  if [[ $rc -ne 0 ]]; then
    echo "START FAILED rc=$rc"; tail -6 "$log" 2>/dev/null
    return 1
  fi
  local p envseencards envseenswitch envseenmanifest
  p=$(cat "$ROOT/.work/qwen4/serve.pid")
  envseencards=$(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^ASCEND_RT_VISIBLE_DEVICES=' || echo 'ASCEND_RT_VISIBLE_DEVICES=MISSING')
  envseenswitch=$(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^TILEINFER_STEP_PREP_QSA=' || echo 'TILEINFER_STEP_PREP_QSA=MISSING')
  envseenmanifest=$(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^TILEINFER_STEP_PREP_MANIFEST=' || echo 'TILEINFER_STEP_PREP_MANIFEST=MISSING')
  echo "--- self-proof pid=$p  $envseencards  $envseenswitch  $envseenmanifest"
  # The self-proof is a gate, not a log line: a missing or wrong switch means this arm
  # would silently measure the default-off path, which is exactly the false negative
  # R59 caught.  Refuse to measure.
  if [[ "$envseenswitch" != "TILEINFER_STEP_PREP_QSA=$qsa" ]]; then
    echo "ABORT: switch not visible in the serving process"; return 1
  fi
  if [[ "$envseencards" != "ASCEND_RT_VISIBLE_DEVICES=$CARDS" ]]; then
    echo "ABORT: cards not visible in the serving process"; return 1
  fi
  if [[ "$envseenmanifest" != "TILEINFER_STEP_PREP_MANIFEST=1" ]]; then
    echo "ABORT: manifest dump switch not visible in the serving process (M5)"; return 1
  fi
  # --- liveness (R74 M1): read ONLY the exact field.  The old three-branch regex matched the
  # neighbouring `hc_mix=installed` on the same line and recorded every baseline arm as
  # installed, which dropped every pair at judgement time.  unknown/conflict aborts the arm:
  # "no evidence" must never be laundered into either side.
  local live live_state want
  live=$(grep -cE "step[._]prep" "$log" 2>/dev/null || true)
  live=${live:-0}
  live_state=$("$PY" "$ROOT/tools/liveness_probe.py" "$log")
  want=$([[ $qsa == 1 ]] && echo installed || echo disabled)
  echo "--- liveness mentions=$live state=$live_state (expected $want)"
  if [[ "$live_state" == "unknown" || "$live_state" == "conflict" ]]; then
    echo "ABORT: liveness=$live_state is not evidence; this arm is INVALID (M1)"
    stop_serve
    return 1
  fi
  if [[ "$live_state" != "$want" ]]; then
    echo "ABORT: liveness=$live_state but expected $want; this arm measured the wrong path"
    stop_serve
    return 1
  fi
  local manifest_before
  manifest_before=$("$PY" "$ROOT/tools/manifest_probe.py" "$log")
  echo "--- manifest before bench: $manifest_before"

  # --- contamination: a neighbour that grabs the card or the host CPU during the bench
  # shifts the number by milliseconds, not microseconds (seen 18:32-18:36: base arm ran
  # 6.2 ms slow).  Sample both, and let the judgement exclude a dirty window.
  # Our own workers show up in npu-smi too; measuring "any process" counts ourselves and
  # marks every round contaminated (observed: max_procs=8 with only our TP=2 workers running).
  # Baseline our own footprint first, then only growth counts as contamination.
  local own
  own=$(npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -cE "^\| [0-9]")
  echo "--- own_procs=$own (our own workers, not contamination)"

  local side=${RAW}/R60_load_${arm}_${rnd}.txt
  : > "$side"
  ( for _ in $(seq 1 40); do
      printf "%s %s %s\n" "$(date +%H:%M:%S)" \
        "$(npu-smi info 2>/dev/null | sed -n '/Process id/,$p' | grep -cE "^\| [0-9]")" \
        "$(awk '{print $1}' /proc/loadavg)" >> "$side"
      sleep 1
    done ) &
  local sampler=$!

  local js=$RAW/R60_bench_${arm}_${rnd}.json
  "$PY" "$ROOT/tools/ab_client.py" --port "$PORT" --out "$js" \
    > "$RAW/R60_client_${arm}_${rnd}.log" 2>&1
  local crc=$?
  kill "$sampler" 2>/dev/null

  # --- completeness (R74 M7): 24/24 requests and a zero client exit, or the arm is invalid.
  local reqok=0 arm_ok=0
  if [[ -f $js ]]; then
    reqok=$("$PY" -c 'import json,sys;print(int(json.load(open(sys.argv[1])).get("requests_ok") or 0))' "$js")
  fi
  if [[ $crc -ne 0 ]]; then echo "CLIENT FAILED rc=$crc"; arm_ok=1; fi
  if [[ "$reqok" != "24" ]]; then echo "ARM INVALID: requests_ok=$reqok (want 24)"; arm_ok=1; fi
  if [[ $arm_ok -ne 0 ]]; then
    tail -15 "$RAW/R60_client_${arm}_${rnd}.log" 2>/dev/null
  fi

  # The exit manifest is written by the SIGTERM handler, so the counter must be read after
  # stop_serve; a periodic line taken before the bench is the baseline for the delta.
  stop_serve
  local manifest_after
  manifest_after=$("$PY" "$ROOT/tools/manifest_probe.py" "$log")
  echo "--- manifest after stop: $manifest_after"

  if [[ -f $js ]]; then
    "$PY" - "$js" "$arm" "$qsa" "$rnd" "$live_state" "$side" "$own" "$crc" \
      "$manifest_before" "$manifest_after" >> "$OUT" <<'PY'
import json, sys
j = json.load(open(sys.argv[1]))
j.update(arm=sys.argv[2], qsa=sys.argv[3], round=int(sys.argv[4]), liveness=sys.argv[5],
         own_procs=int(sys.argv[7]), client_rc=int(sys.argv[8]))
rows = [l.split() for l in open(sys.argv[6]) if l.strip()]
loads = [float(r[2]) for r in rows if len(r) >= 3]
procs = [int(r[1]) for r in rows if len(r) >= 2]
if loads:
    j["max_load"] = max(loads)
    j["mean_load"] = sum(loads) / len(loads)
if procs:
    j["max_procs"] = max(procs)
m0 = json.loads(sys.argv[9] or "{}")
m1 = json.loads(sys.argv[10] or "{}")
j["manifest_lines"] = int(m1.get("lines", 0))
j["metadata_calls_delta"] = max(0, int(m1.get("metadata_calls", 0)) - int(m0.get("metadata_calls", 0)))
j["manifest_fallbacks"] = int(m1.get("fallbacks", 0))
print(json.dumps(j, sort_keys=True))
PY
    tail -1 "$OUT"
  fi
  if [[ $arm_ok -ne 0 ]]; then
    echo "=== arm=$arm r$rnd INVALID; stopping the run instead of judging a short arm"
    return 1
  fi
}

# Order matters more than the number of repetitions, because the dominant noise is a
# slow drift across the window (the same baseline arm measured 14.364 ms and 20.576 ms
# 11 minutes apart).  ABBA mirrors the drift inside each pair:
#     round 1: base -> fuse
#     round 2: fuse -> base      (mirror; the drift now cancels in the paired difference)
#     round 3: base -> fuse
#     round 4: fuse -> base      (second mirror)
#     round 5: base -> fuse
# The judge needs FIVE usable pairs (MIN_PAIRS=5; three pairs make the exact sign test's
# smallest p = 0.125, so 0.05 is unreachable).  Ten arms in total.
run_arm base 0 1 || exit 1
run_arm fuse 1 1 || exit 1
run_arm fuse 1 2 || exit 1
run_arm base 0 2 || exit 1
run_arm base 0 3 || exit 1
run_arm fuse 1 3 || exit 1
run_arm fuse 1 4 || exit 1
run_arm base 0 4 || exit 1
run_arm base 0 5 || exit 1
run_arm fuse 1 5 || exit 1
echo "=== done"
echo "=== judge with: tools/ab_analyze.py $OUT --load-dir $RAW --allow-load $ALLOW_LOAD"
