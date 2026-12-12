#!/usr/bin/env bash
# Run one command inside the Qwen4 CANN image environment.
#
# `tools/device_lane.py` rewrites ASCEND_RT_VISIBLE_DEVICES for the child, but it does
# not source anything: without this wrapper the venv's torch_npu picks up the host
# CANN and dies on `libcust_opapi.so: GLIBCXX_3.4.29 not found` before the first
# kernel (measured 2026-12-10 16:08, first attempt at the visibility probe).
#
#   tools/device_lane.py --cards 1 --wait-min 30 -- \
#       artifacts/tilelang_hc_fuse_20261210/env.sh .work/qwen4/venv/bin/python foo.py
set -eu
_ROOT=/home/userlist/zxs/TileInfer
# shellcheck source=/dev/null
source "$_ROOT/run_env_cannimage.sh"
# run_env_cannimage.sh defaults this to 1,2; the lane already chose the cards.
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-1,2}"
echo "[env.sh] cards=$ASCEND_RT_VISIBLE_DEVICES ASCEND_HOME=$ASCEND_HOME"
exec "$@"
