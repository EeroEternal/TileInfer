#!/usr/bin/env bash
# CI wrapper for tools/claim_check.py.
#
#   tools/claim_check.sh                # default retrofit set
#   tools/claim_check.sh docs/design/*.md
#   tools/claim_check.sh --strict       # documented findings block too
#   tools/claim_check.sh --controls     # self-test: the control MUST fail (exit 1)
#
# Exit contract (CI): 0 = clean, or only documented `expect: fail` findings;
# 1 = an unexpected numeric/direction/unit failure; 2 = grammar/usage;
# 4 = a documented failure now passes (stale); 5 = provenance drift.
# `--strict` forwards exit 3 (findings) instead of swallowing it.
set -uo pipefail

cd "$(dirname "$0")/.." 2>/dev/null || { echo "claim_check: cannot cd to repo root" >&2; exit 2; }

PY="${PYTHON:-.work/qwen4/venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || true)"
fi
if [ -z "${PY}" ]; then
  echo "claim_check: no python interpreter found (set PYTHON=...)" >&2
  exit 2
fi

strict=0
controls=0
args=()
for arg in "$@"; do
  case "${arg}" in
    --strict) strict=1 ;;
    --controls) controls=1 ;;
    *) args+=("${arg}") ;;
  esac
done

if [ "${controls}" = "1" ]; then
  "${PY}" tools/claim_check.py docs/notes/claim_check_controls.md "${args[@]+"${args[@]}"}"
  rc=$?
  if [ "${rc}" -eq 1 ]; then
    echo "claim_check: control failed as expected (exit 1) -- failure path OK" >&2
    exit 0
  fi
  echo "claim_check: control did NOT fail (exit ${rc}) -- the failure path is broken" >&2
  exit 1
fi

"${PY}" tools/claim_check.py "${args[@]+"${args[@]}"}"
rc=$?

case "${rc}" in
  0) exit 0 ;;
  3)
    if [ "${strict}" = "1" ]; then
      echo "claim_check: documented findings present (--strict: failing)" >&2
      exit 3
    fi
    echo "claim_check: documented findings present (not blocking; use --strict to block)" >&2
    exit 0
    ;;
  4)
    echo "claim_check: STALE finding -- a documented failure now passes; update the doc and its claim" >&2
    exit 4
    ;;
  5)
    echo "claim_check: provenance drift -- a cited file/line/pointer/sha no longer matches" >&2
    exit 5
    ;;
  *)
    echo "claim_check: FAILED (exit ${rc})" >&2
    exit "${rc}"
    ;;
esac
