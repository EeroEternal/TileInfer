#!/usr/bin/env bash
# Capture one profiling window for the idle budget, then print the same B1-B6 table.
#
# Why a separate script: the budget numbers only mean something if the capture is
# comparable across stages.  Every run therefore gets its own timestamped directory and
# the exact vLLM profiler flags that produced it, and the report is produced by the same
# tools/budget_report.py every time.  Capture and report are one command so nobody
# "remembers" which trace the numbers came from.
#
# Run under the device lane so two cards are actually ours:
#   tools/device_lane.py --cards 2 --wait-min 60 -- bash tools/capture_profile.sh ours
#
# Safety: only ever signals the pid in .work/qwen4/serve.pid (a neighbour on this host also
# runs `vllm serve` for the same model, so a pattern kill is not acceptable).
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"

GROUP=${1:-ours}
CARDS=${TILEINFER_LANE_CARDS:?run me under tools/device_lane.py}
PORT=18311
STAMP=$(date +%m%d_%H%M%S)
TRACE=$ROOT/.work/qwen4/profile/raw/$STAMP
LOG=$ROOT/.work/qwen4/logs/cap_${STAMP}.log
mkdir -p "$TRACE" "$(dirname "$LOG")"

stop_serve() {
  local pf=$ROOT/.work/qwen4/serve.pid
  [[ -f $pf ]] || { sleep 5; return 0; }
  local p; p=$(cat "$pf")
  kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -KILL -"$p" 2>/dev/null
  rm -f "$pf"
  sleep 8
}

trap 'stop_serve' EXIT
stop_serve

# The profiler flags are the same ones the R49/R64 captures used, or the comparison is void.
PROF="--profiler-config.profiler=torch --profiler-config.torch_profiler_dir=$TRACE --profiler-config.torch_profiler_with_stack=true"
echo "=== capture $GROUP start $(date +%H:%M:%S) cards=$CARDS trace=$TRACE"
env ASCEND_RT_VISIBLE_DEVICES=$CARDS PORT=$PORT LOG=$LOG EXTRA_VLLM_ARGS="$PROF" \
    bash start_qwen4.sh || { echo "START FAILED"; tail -5 "$LOG"; exit 1; }

p=$(cat "$ROOT/.work/qwen4/serve.pid")
echo "--- self-proof pid=$p $(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^ASCEND_RT_VISIBLE_DEVICES=')"
echo "$STAMP $GROUP $CARDS $(tr '\0' '\n' < /proc/"$p"/environ | grep -E '^ASCEND_RT_VISIBLE_DEVICES=')" >> "$ROOT/.work/qwen4/profile/raw/captures.tsv"

# The profiler flags only *configure* the profiler: vLLM starts recording when the HTTP API
# receives ``POST /start_profile`` and flushes on ``POST /stop_profile``.  Without these two
# calls the run produces no ``*.pt.trace.json.gz`` and no ``mindstudio_profiler_output`` at all
# (R170: the flags were in the log, the trace directory stayed empty).  Same fixed load as the
# A/B benches (concurrency 8, 24 prompts, ISL 4096, OSL 128), bracketed by start/stop.
curl -fsS -X POST "http://127.0.0.1:$PORT/start_profile" -H 'Content-Type: application/json' -d '{}' \
  || { echo "START_PROFILE FAILED"; exit 1; }
.work/qwen4/venv/bin/python tools/ab_client.py --port "$PORT" --out "$TRACE/bench.json" \
  || { echo "CLIENT FAILED"; exit 1; }
curl -fsS -X POST "http://127.0.0.1:$PORT/stop_profile" -H 'Content-Type: application/json' -d '{}' \
  || echo "STOP_PROFILE FAILED (trace may still be flushed at shutdown)"

stop_serve
# The CANN profiler writes raw ``PROF_*`` bundles; the CSV that every report quotes
# (``op_summary_*.csv``) only appears after an explicit export.  R170 skipped this and the
# trace looked "captured" while ``budget_report.py`` found nothing; R175 skips it too.
MSPROF=${MSPROF:-/home/dlb/Ascend/install/cann-9.3.0/bin/msprof}
for prof in $(find "$TRACE" -maxdepth 2 -type d -name 'PROF_*'); do
  echo "--- export $prof"
  "$MSPROF" --export=on --output="$prof" > "$prof/export.log" 2>&1 \
    && echo "    ok" || echo "    EXPORT FAILED (see $prof/export.log)"
done
echo "=== capture done; profiling output under $TRACE"
echo "=== now: tools/budget_report.py --trace $TRACE --group $GROUP"
