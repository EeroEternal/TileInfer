#!/usr/bin/env bash
# One arm per process: a mis-placed cross-core barrier does not error out, it hangs the
# AIVs until the device watchdog fires (~19 s, "timeout or trap error"), which would take
# the other arms down with it if they shared a process.
set -u
ROOT=/home/userlist/zxs/TileInfer
PY=$ROOT/.work/qwen4/venv/bin/python
OUT=$ROOT/artifacts/tilelang_hc_fuse_20261210
cd "$ROOT"
for arm in "$@"; do
  echo "===== arm $arm"
  timeout 240 "$PY" benchmarks/probes/tilelang_gm_visibility.py --check --only "$arm" \
      --grid 28 --payload 2048 --dump-dir /tmp/tl_vis_src \
      --json "$OUT/vis_${arm/:/_}.json" 2>&1 | tail -8
  echo "===== arm $arm rc=$?"
done
