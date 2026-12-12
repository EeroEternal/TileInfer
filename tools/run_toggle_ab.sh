#!/usr/bin/env bash
# R77: runtime-toggle A/B for the step-prep fusion -- ONE service, the two paths alternating
# every block *inside the same process*.
#
# Why not the arm-level B2 (tools/run_b2_step_prep.sh): each arm restarts the engine (~3.5 min),
# so the two measurements are minutes apart on a host that also runs a colleague's `vllm serve`.
# The same base code measured 12.515 / 15.655 ms eight minutes apart (sigma ~1 ms), and at that
# sigma five paired arms and a 900 us effect have power 0.25.  Two blocks twenty seconds apart in
# one process share the host state, which is the only way to get sigma down (~50 us) without
# moving to a quieter machine.
#
# Usage (same device-lane entry as the other A/Bs; never a bare invocation):
#   tools/device_lane.py --cards 2 --wait-min 60 -- bash tools/run_toggle_ab.sh
#
# Knobs (env): BLOCKS (default 12), BLOCK_S (20), SETTLE_S (2), POLL_EVERY (16),
#              EFFECT_US (900), ALLOW_LOAD (12), PORT (18300),
#              CONCURRENCY (unset = ab_client's own 8, i.e. exactly the run so far),
#              SEAMS (default step.prep.qsa; `--seam qwen4.meta_fuse` or `--seam a,b` adds one;
#              `meta_fuse` is accepted as the design doc's spelling of the same seam).
#
# Concurrency: c=1 is the regime the 1 ms-scale judgements use.  High-concurrency e2e noise on
# this host is several ms (0.73-3.28 ms in the round that asked for this flag; the host drift
# recorded at docs/perf_design_contract.md:223 is the same effect), i.e. more than the effects
# under test; with one request in flight the queued-batch term is gone.  The default is
# deliberately NOT changed: a run without CONCURRENCY/--concurrency is the same command and the
# same JSONL as before, so old and new rows stay comparable.
#
# Seams: each name maps to the bridge's control-file env vars by the rule in
# tileinfer/bridge/qwen4_step_prep.py:99-100 (TILEINFER_<NAME>_CONTROL / ..._POLL_EVERY, dots ->
# underscores), the same rule docs/design/qwen4_meta_fuse.md:417-422 uses for the second seam.
# The first seam keeps today's <CTL> path and every further seam gets <CTL>.<slug>, written and
# flipped independently by the same driver.  tools/ab_flags.py owns that mapping and builds the
# client commands; the defaults are pinned by tests/test_ab_client_flags.py.
#
# What it does, in order:
#   1. writes the pre-registration meta and the initial control state BEFORE starting anything;
#   2. starts ONE service with TILEINFER_STEP_PREP_QSA=1 and the runtime control file armed;
#   3. proves the start: cards / switches / CONTROL path visible in /proc/<pid>/environ, liveness
#      `installed`, manifest lines present (the seam was hit, not just requested);
#   4. warms up (4 requests) so block 0 is not the compile/cache cold block;
#   5. flips the control file on/off every BLOCK_S while tools/ab_client.py keeps the same
#      concurrency-8 load running and writes one JSON object per block;
#   6. proves BOTH paths ran (path_fused_calls and path_vendor_calls advanced) and no fallback
#      fired -- the toggle's liveness evidence, read from the hot-path manifest, not from env;
#   7. judges with tools/ab_analyze.py --toggle-blocks.
#
# Safety: the only process signalled is the pid recorded in .work/qwen4/serve.pid by
# start_qwen4.sh.  There is deliberately no pkill/pgrep-wide kill: the neighbour on this host
# also runs `vllm serve` for the same model.
set -uo pipefail
ROOT=/home/userlist/zxs/TileInfer
cd "$ROOT"

CARDS=${TILEINFER_LANE_CARDS:?run me under tools/device_lane.py}
PORT=${PORT:-18300}
PY=$ROOT/.work/qwen4/venv/bin/python
RAW=$ROOT/.work/qwen4/design/raw
BLOCKS=${BLOCKS:-12}
BLOCK_S=${BLOCK_S:-20}
SETTLE_S=${SETTLE_S:-2}
POLL_EVERY=${POLL_EVERY:-16}
EFFECT_US=${EFFECT_US:-900}
ALLOW_LOAD=${ALLOW_LOAD:-12}

# ---- flags added for c=1 / the second seam (defaults keep the historical run) ---------------- #
CONCURRENCY=${CONCURRENCY:-}
# SEAM (singular) is the spelling docs/design/qwen4_meta_fuse.md:481 uses; SEAMS wins if both set.
SEAMS=${SEAMS:-${SEAM:-}}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --concurrency) CONCURRENCY=${2:?--concurrency needs a value}; shift 2 ;;
    --concurrency=*) CONCURRENCY=${1#*=}; shift ;;
    --seam) SEAMS=${SEAMS:+$SEAMS,}${2:?--seam needs a value}; shift 2 ;;
    --seam=*) SEAMS=${SEAMS:+$SEAMS,}${1#*=}; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -n $CONCURRENCY ]]; then
  [[ $CONCURRENCY =~ ^[0-9]+$ ]] && (( CONCURRENCY >= 1 )) \
    || { echo "ABORT: --concurrency must be a positive integer, got '$CONCURRENCY'" >&2; exit 2; }
fi
if [[ -z $SEAMS ]]; then
  SEAMS=step.prep.qsa
  SEAMS_GIVEN=0
else
  SEAMS_GIVEN=1
fi
SEAMS=$("$PY" "$ROOT/tools/ab_flags.py" seams --seams "$SEAMS") \
  || { echo "ABORT: bad --seam/SEAMS (expected lower-case dotted names)" >&2; exit 2; }
CONCURRENCY_EFFECTIVE=${CONCURRENCY:-8}
has_seam() { [[ ",$SEAMS," == *",$1,"* ]]; }

TS=$(date +%Y%m%d_%H%M%S)
OUT=$RAW/toggle_${TS}.jsonl
META=$RAW/toggle_${TS}.meta.json
CTL=$RAW/toggle_${TS}.control
FLIPS=$RAW/toggle_${TS}_flips.log
LOG=$ROOT/.work/qwen4/logs/r77_toggle_${TS}.log
JUDGE=$RAW/toggle_${TS}_judge.json
mkdir -p "$RAW" "$(dirname "$LOG")"

if [[ $BLOCKS -lt 10 ]]; then
  echo "refusing: --blocks $BLOCKS cannot yield MIN_PAIRS=5 pairs (need >= 10)" >&2
  exit 2
fi

# ---- 1. pre-registration, before any number exists (R74 F10 / R75 M6) ---------------------- #
# `pairs_planned` is 5, not BLOCKS/2: the pre-registered MIN_PAIRS is 5, and with 12 blocks that
# leaves one excluded pair of slack without silently lowering the bar to whatever survived.
"$PY" - "$META" "$EFFECT_US" "$BLOCKS" "$BLOCK_S" "$SETTLE_S" "$CONCURRENCY_EFFECTIVE" "$SEAMS" <<'PY'
import json, sys
meta = {
    "mode": "toggle-blocks",
    "metric_primary": "per_req_p50_ms",
    "metric_co": "tpot_p50_ms",
    "effect_us": float(sys.argv[2]),
    "aa_max_us": 50.0,
    "min_pairs": 5,
    "pairs_planned": 5,
    "blocks_planned": int(sys.argv[3]),
    "block_s": float(sys.argv[4]),
    "settle_s": float(sys.argv[5]),
    # Recorded so a c=1 run and the historical c=8 runs cannot be mistaken for each other when
    # the JSONL is re-analysed months later (the row fields are the same by design).
    "concurrency": int(sys.argv[6]),
    "seams": sys.argv[7].split(","),
    "sign_alpha": 0.05,
    "load_match_us": 1.5,
    "arm_spread_us": 1500.0,
    "pairing": "adjacent opposite-state blocks; difference = on - off (fused - vendor)",
}
json.dump(meta, open(sys.argv[1], "w"), indent=1, sort_keys=True)
print("[pre-registration] " + sys.argv[1] + " " + json.dumps(meta, sort_keys=True))
PY

# The control file(s) must exist and hold a legal state before the service starts: each seam's
# first poll then resolves `on`, and the pre-registered "unreadable keeps the previous path"
# branch is never the first thing that happens.  One file per seam, each written atomically by
# tools/ab_flags.py (the writer the tests exercise).
SEAM_ENV_TEXT=$("$PY" "$ROOT/tools/ab_flags.py" env-pairs \
    --control "$CTL" --seams "$SEAMS" --poll-every "$POLL_EVERY") \
  || { echo "ABORT: cannot build the seam environment" >&2; exit 1; }
mapfile -t SEAM_ENV_PAIRS <<< "$SEAM_ENV_TEXT"
"$PY" "$ROOT/tools/ab_flags.py" write-state --state on --control "$CTL" --seams "$SEAMS" \
  || { echo "ABORT: cannot write the initial control state" >&2; exit 1; }
: > "$FLIPS"
echo "=== control=$CTL initial=on blocks=$BLOCKS block_s=$BLOCK_S settle_s=$SETTLE_S poll_every=$POLL_EVERY"
echo "=== concurrency=$CONCURRENCY_EFFECTIVE seams=$SEAMS"

stop_serve() {
  local pf=$ROOT/.work/qwen4/serve.pid
  [[ -f $pf ]] || { return 0; }
  local p
  p=$(cat "$pf")
  kill -TERM -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null
  for _ in $(seq 1 30); do kill -0 "$p" 2>/dev/null || break; sleep 2; done
  kill -KILL -"$p" 2>/dev/null
  rm -f "$pf"
  sleep 8
}

FLIP_PID=""
cleanup() {
  [[ -n "$FLIP_PID" ]] && kill "$FLIP_PID" 2>/dev/null
  stop_serve
}
trap cleanup EXIT

# ---- 2. one service, the runtime toggle armed ---------------------------------------------- #
# Stop only what our own pid file points at (a neighbour's server is never touched); a failed
# start must not leave a stale engine holding the port for the next attempt.
stop_serve
echo "=== start  $(date +%H:%M:%S)"
# One env pair per seam from tools/ab_flags.py; with the default single seam this is exactly the
# five TILEINFER_STEP_PREP_* variables the driver has always set.  Extra seams add their own
# prefix (e.g. qwen4.meta_fuse -> TILEINFER_QWEN4_META_FUSE*), never touching this one.
env "${SEAM_ENV_PAIRS[@]}" ASCEND_RT_VISIBLE_DEVICES=$CARDS PORT=$PORT LOG=$LOG \
    bash start_qwen4.sh > "$RAW/toggle_${TS}_start.out" 2>&1
if [[ $? -ne 0 ]]; then
  echo "START FAILED"; tail -20 "$LOG" 2>/dev/null; exit 1
fi

# ---- 3. self-proof: the serving process really got the switches and the control path -------- #
PID=$(cat "$ROOT/.work/qwen4/serve.pid")
environ_of() { tr '\0' '\n' < /proc/"$1"/environ; }
ENVIRON_SNAPSHOT=$(environ_of "$PID")
CARDS_SEEN=$(printf '%s\n' "$ENVIRON_SNAPSHOT" | grep -E '^ASCEND_RT_VISIBLE_DEVICES=' || echo MISSING)
echo "--- self-proof pid=$PID"
echo "    $CARDS_SEEN"
if [[ "$CARDS_SEEN" != "ASCEND_RT_VISIBLE_DEVICES=$CARDS" ]]; then
  echo "ABORT: cards not visible in the serving process"; exit 1
fi
# Every seam's install switch, control path and poll period must be visible in the *serving*
# process, not just in this script: a mistyped control path would otherwise measure one arm twice.
for _pair in "${SEAM_ENV_PAIRS[@]}"; do
  _seen=$(printf '%s\n' "$ENVIRON_SNAPSHOT" | grep -Fx -- "$_pair" || echo MISSING)
  echo "    $_seen"
  if [[ "$_seen" != "$_pair" ]]; then
    echo "ABORT: $_pair not visible in the serving process"; exit 1
  fi
done

if has_seam step.prep.qsa; then
LIVE=$("$PY" "$ROOT/tools/liveness_probe.py" "$LOG")
echo "--- liveness=$LIVE (expected installed)"
if [[ "$LIVE" != "installed" ]]; then
  echo "ABORT: liveness=$LIVE; this run would measure the wrong path (R74 M1)"; exit 1
fi
else
  echo "--- liveness: step.prep.qsa not in seams=$SEAMS (its probe is not this run's evidence)"
fi

# Last manifest line as the counters we gate on.  Deliberately read from the log, not from env:
# `environ` only proves a variable was set, the manifest proves the seam was hit (R74 M5).
manifest_counters() {
  "$PY" - "$1" <<'PY'
import json, sys
PREFIX = "TILEINFER_STEP_PREP_MANIFEST "
last = None
snaps = []
try:
    fh = open(sys.argv[1], errors="replace")
except OSError:
    print("{}"); raise SystemExit(0)
with fh:
    for line in fh:
        i = line.find(PREFIX)
        if i < 0:
            continue
        try:
            last = json.loads(line[i + len(PREFIX):].strip())
        except json.JSONDecodeError:
            continue
        snaps.append(last)
keys = ("metadata_calls", "metadata_fallback_gate", "metadata_fallback_error",
        "toggle_polls", "path_fused_calls", "path_vendor_calls", "toggle_switches")
# The engine emits a final manifest from a process that never ran inference, so its counters are
# all zero.  Picking the *last* line therefore reported "counters did not advance" on a run where
# the live process had advanced metadata_calls into the tens of thousands (R84).  Counters are
# monotonic within the serving process, so the snapshot with the most metadata_calls is the one
# that describes the run.
best = None
for snap in snaps:
    c = (snap or {}).get("counters", {})
    if best is None or int(c.get("metadata_calls", 0) or 0) > int((best or {}).get("metadata_calls", 0) or 0):
        best = c
counters = best or {}
print(json.dumps({k: int(counters.get(k, 0) or 0) for k in keys}))
PY
}

# ---- 4. warm-up (not measured) ------------------------------------------------------------- #
# 4 requests: enough to capture the ACL graph / fill the KV cache, small enough that it does not
# dominate the run.  Without it block 0 (an `on` block) would be the cold one and every first
# pair would be biased.  Warn-up uses the same concurrency as the measured run when one was
# requested, so the cache/graph state it leaves behind matches the load that follows.
echo "=== warmup  $(date +%H:%M:%S)"
WARMUP_EXTRA=()
[[ -n $CONCURRENCY ]] && WARMUP_EXTRA=(--concurrency "$CONCURRENCY")
WARMUP_ARG_TEXT=$("$PY" "$ROOT/tools/ab_flags.py" warmup-argv --port "$PORT" --prompts 4 \
    --out "$RAW/toggle_${TS}_warmup.json" "${WARMUP_EXTRA[@]}") \
  || { echo "ABORT: cannot build the warm-up command" >&2; exit 1; }
mapfile -t WARMUP_ARGV <<< "$WARMUP_ARG_TEXT"
"$PY" "$ROOT/tools/ab_client.py" "${WARMUP_ARGV[@]}" \
  > "$RAW/toggle_${TS}_warmup.log" 2>&1
WARM_RC=$?
if [[ $WARM_RC -ne 0 ]]; then
  echo "ABORT: warmup client failed rc=$WARM_RC"; tail -10 "$RAW/toggle_${TS}_warmup.log"; exit 1
fi
if has_seam step.prep.qsa; then
MANIFEST_BEFORE=$(manifest_counters "$LOG")
echo "--- manifest after warmup: $MANIFEST_BEFORE"
"$PY" - "$MANIFEST_BEFORE" <<'PY'
import json, sys
m = json.loads(sys.argv[1])
if int(m.get("metadata_calls", 0)) <= 0:
    raise SystemExit("ABORT: metadata_calls=0 after warmup -- the seam never ran")
PY
else
  MANIFEST_BEFORE=""
  echo "--- manifest after warmup: skipped (step.prep.qsa not in seams=$SEAMS)"
fi

# ---- 5. alternate the control file(s) while the client measures --------------------------- #
# The driver is the ONLY writer of the control files; the client only reads them, so the
# recorded state cannot disagree with the state the engine polled.  Writes are tmp+mv (atomic):
# a poll must never see a truncated file, and even if it did the seam keeps its previous state
# by contract.  With more than one seam every file is written on the same schedule, each by the
# same writer (``tools/ab_flags.py write-state`` / ``flip``), so the seams flip together but
# never through one another's file.
# The client is started FIRST and touches $READY at its first block's start; the flip loop then
# sleeps relative to that instant.  Starting the flips from the driver's own clock instead would
# bake the client's import time into the offset, and a slow start (> BLOCK_S/2) would land a flip
# in the middle of block 0 (the client records that as state=unknown and the pair is dropped).
READY=$RAW/toggle_${TS}_ready
rm -f "$READY"
"$PY" "$ROOT/tools/ab_flags.py" write-state --state on --control "$CTL" --seams "$SEAMS" \
  || { echo "ABORT: cannot reset the control state" >&2; exit 1; }
echo "=== measure  $(date +%H:%M:%S)  blocks=$BLOCKS block_s=$BLOCK_S"
CLIENT_EXTRA=()
[[ -n $CONCURRENCY ]] && CLIENT_EXTRA+=(--concurrency "$CONCURRENCY")
if [[ $SEAMS_GIVEN -eq 1 ]]; then
  IFS=',' read -r -a _seam_list <<< "$SEAMS"
  for _s in "${_seam_list[@]}"; do CLIENT_EXTRA+=(--seam "$_s"); done
fi
CLIENT_ARG_TEXT=$("$PY" "$ROOT/tools/ab_flags.py" client-argv --port "$PORT" \
    --blocks "$BLOCKS" --block-s "$BLOCK_S" --settle-s "$SETTLE_S" \
    --control "$CTL" --jsonl "$OUT" --ready-file "$READY" "${CLIENT_EXTRA[@]}") \
  || { echo "ABORT: cannot build the client command" >&2; exit 1; }
mapfile -t CLIENT_ARGV <<< "$CLIENT_ARG_TEXT"
"$PY" "$ROOT/tools/ab_client.py" "${CLIENT_ARGV[@]}" \
  > "$RAW/toggle_${TS}_client.log" 2>&1 &
CLIENT_PID=$!

for _ in $(seq 1 600); do
  [[ -f "$READY" ]] && break
  sleep 0.05
done
if [[ ! -f "$READY" ]]; then
  echo "ABORT: client never reached its first block (no $READY)"
  kill "$CLIENT_PID" 2>/dev/null
  exit 1
fi
echo "--- client block 0 starts at $(cat "$READY")"

# First flip 0.25 s BEFORE the client's first block boundary, then one per BLOCK_S: every flip
# lands just ahead of a block start, so the whole block sees one state and the midpoint check
# (same state at start and mid) is a real integrity check rather than a race.
"$PY" "$ROOT/tools/ab_flags.py" flip --control "$CTL" --seams "$SEAMS" \
  --blocks "$BLOCKS" --block-s "$BLOCK_S" --flips-log "$FLIPS" &
FLIP_PID=$!

wait "$CLIENT_PID"
CLIENT_RC=$?
kill "$FLIP_PID" 2>/dev/null
wait "$FLIP_PID" 2>/dev/null
FLIP_PID=""
echo "--- client rc=$CLIENT_RC blocks_written=$(wc -l < "$OUT" 2>/dev/null || echo 0)"
if [[ $CLIENT_RC -ne 0 ]]; then
  echo "ABORT: block client failed rc=$CLIENT_RC"; tail -15 "$RAW/toggle_${TS}_client.log"; exit 1
fi
if [[ ! -s $OUT ]]; then
  echo "ABORT: no block rows were written"; exit 1
fi

# ---- 6. the toggle's own liveness evidence ------------------------------------------------- #
stop_serve
if has_seam step.prep.qsa; then
MANIFEST_AFTER=$(manifest_counters "$LOG")
echo "--- manifest after stop: $MANIFEST_AFTER"
"$PY" - "$MANIFEST_BEFORE" "$MANIFEST_AFTER" <<'PY'
import json, sys
b, a = json.loads(sys.argv[1]), json.loads(sys.argv[2])
fails = []
if int(a.get("metadata_calls", 0)) <= int(b.get("metadata_calls", 0)):
    fails.append("metadata_calls did not advance during the blocks")
if int(a.get("toggle_polls", 0)) <= int(b.get("toggle_polls", 0)):
    fails.append("toggle_polls did not advance (CONTROL was never read)")
if int(a.get("path_fused_calls", 0)) <= int(b.get("path_fused_calls", 0)):
    fails.append("path_fused_calls did not advance (the fused arm never ran)")
if int(a.get("path_vendor_calls", 0)) <= int(b.get("path_vendor_calls", 0)):
    fails.append("path_vendor_calls did not advance (the vendor arm never ran)")
if int(a.get("toggle_switches", 0)) < 1:
    fails.append("toggle_switches=0 (the control file never changed the path)")
fb = int(a.get("metadata_fallback_gate", 0)) + int(a.get("metadata_fallback_error", 0))
if fb != 0:
    fails.append(f"fallbacks={fb} (the 'vendor' blocks would not be vendor)")
if fails:
    for f in fails:
        print("ABORT:", f)
    raise SystemExit(1)
print("--- toggle liveness: fused=%d vendor=%d polls=%d switches=%d  (both paths ran)"
      % (a["path_fused_calls"], a["path_vendor_calls"], a["toggle_polls"], a["toggle_switches"]))
PY
if [[ $? -ne 0 ]]; then
  echo "=== this run is INVALID: the toggle is not proven to have measured both paths"; exit 1
fi
if [[ $SEAMS != step.prep.qsa ]]; then
  echo "--- WARNING: seams=$SEAMS include seams whose own counter gate is not implemented;"
  echo "    only step.prep.qsa's liveness is proven for this run."
fi
else
  # The counters above belong to step.prep.qsa's manifest.  A run that toggles another seam
  # must get its liveness evidence from that seam's own manifest (for qwen4.meta_fuse the
  # design asks for meta_fuse_calls>0 / hits>0 / hits/calls>=0.85 / fallbacks==0).  That gate
  # is not implemented here yet, and inventing an "ok" would be worse than saying so.
  echo "--- WARNING: no liveness/counter gate for seams=$SEAMS (the step.prep.qsa gate does not"
  echo "    apply).  Do not read a PASS from this run until that seam's gate exists."
fi

# The block states must actually alternate in the order the driver wrote them; a misaligned flip
# loop would pair two blocks of the same arm and quietly halve the effect.
"$PY" - "$OUT" "$BLOCKS" <<'PY'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1]) if line.strip()]
blocks = int(sys.argv[2])
if len(rows) != blocks:
    raise SystemExit(f"ABORT: {len(rows)} block rows for {blocks} blocks")
wrong = [r["block_idx"] for i, r in enumerate(rows)
         if r["state"] != ("on" if i % 2 == 0 else "off")]
if len(wrong) > 1:
    raise SystemExit(f"ABORT: control/client misaligned at blocks {wrong[:4]}...")
print("--- states:", "".join("+" if r["state"] == "on" else "-" for r in rows))
PY
if [[ $? -ne 0 ]]; then
  echo "=== refusing to judge a misaligned run"; exit 1
fi

# ---- 7. judge ------------------------------------------------------------------------------ #
echo "=== judge  $(date +%H:%M:%S)"
"$PY" "$ROOT/tools/ab_analyze.py" "$OUT" --toggle-blocks --json "$JUDGE" \
  > "$RAW/toggle_${TS}_judge.out" 2>&1
JRC=$?
if [[ $JRC -ne 0 ]]; then
  echo "ABORT: judge failed rc=$JRC"; tail -15 "$RAW/toggle_${TS}_judge.out"; exit 1
fi
"$PY" - "$JUDGE" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
s = d.get("summary", {})
print("verdict=%s  blocks_used=%s/%s  pairs_used=%s/%s  sign_p=%s  power=%s"
      % (d["verdict"], s.get("blocks_used"), s.get("blocks_total"),
         s.get("pairs_used"), s.get("pairs_required"), s.get("sign_p"), s.get("power")))
print("why:", d.get("why"))
PY
echo "=== jsonl:  $OUT"
echo "=== meta:   $META"
echo "=== verdict:$JUDGE"
