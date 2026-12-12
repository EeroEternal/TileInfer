#!/usr/bin/env bash
# Wait for a quiet host, then run the A/B once and judge it.
#
# Why: on this box a colleague's `vllm serve` shares the host CPUs and shifts our TPOT by
# milliseconds (measured: same code, same cards, 12.515 ms -> 15.655 ms eight minutes apart,
# loadavg 3.35 -> 9.81).  Paired ABBA cancels *common-mode* load, but not load that changes
# between the two arms of a pair, so the run needs a window where the host is not being
# saturated.  Waiting by hand wastes device time and invites "it looks quiet enough".
#
# The gate is **foreign** CPU load, not raw loadavg: loadavg includes our own TP=2 workers
# (~4 cores), which is the same mistake as counting our own processes as contamination.
#
#   nohup tools/run_quiet_window.sh > .work/qwen4/design/raw/quiet.log 2>&1 &
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"

QUIET=${QUIET:-4.0}          # foreign load ceiling
HOLD_S=${HOLD_S:-180}        # must stay under it this long
MAX_WAIT_S=${MAX_WAIT_S:-7200}
LOG=$ROOT/.work/qwen4/design/raw/quiet.log

own_cpu_cores() {
  # Sum %CPU over our own worker tree, in cores.  Our serve is the only vllm we may touch.
  local pids
  pids=$(pgrep -f "/home/userlist/zxs/TileInfer/.*vllm" 2>/dev/null | tr '\n' ',')
  [[ -z ${pids%,} ]] && { echo 0; return; }
  ps -o pcpu= -p "${pids%,}" 2>/dev/null | awk '{s+=$1} END{printf "%.2f", s/100}'
}

foreign_load() {
  # NOTE: read the file in the *main* rule, not BEGIN -- inside BEGIN $1 is unset, so
  # "0 - own" went negative and the gate would have passed unconditionally (a gate that
  # can never fail is worse than no gate).  Caught by evaluating the arithmetic once.
  awk -v own="$(own_cpu_cores)" 'NR==1{printf "%.2f", $1-own}' /proc/loadavg
}

deadline=$(( $(date +%s) + MAX_WAIT_S ))
quiet_since=0
while (( $(date +%s) < deadline )); do
  fl=$(foreign_load)
  ok=$(awk -v a="$fl" -v b="$QUIET" 'BEGIN{print (a<b)?1:0}')
  if (( ok )); then
    (( quiet_since == 0 )) && quiet_since=$(date +%s)
    held=$(( $(date +%s) - quiet_since ))
    echo "$(date +%H:%M:%S) foreign_load=$fl < $QUIET held=${held}s"
    if (( held >= HOLD_S )); then
      echo "=== quiet window reached at $(date +%H:%M:%S) (foreign_load=$fl)"
      exec .work/qwen4/venv/bin/python tools/device_lane.py --cards 2 --wait-min 60 -- bash -c '
        source /home/userlist/zxs/TileInfer/run_env_cannimage.sh
        .work/qwen4/venv/bin/python tools/verify_step_prep_bitwise.py --device npu:0 \
            --json .work/qwen4/design/raw/quiet_bitwise.json > .work/qwen4/design/raw/quiet_bitwise.log 2>&1 \
          || { echo "bitwise failed, not measuring"; exit 1; }
        bash tools/run_b2_step_prep.sh'
    fi
  else
    (( quiet_since != 0 )) && echo "$(date +%H:%M:%S) foreign_load=$fl interrupted the hold"
    quiet_since=0
  fi
  sleep 30
done
echo "=== gave up after ${MAX_WAIT_S}s without a quiet window"
exit 3
