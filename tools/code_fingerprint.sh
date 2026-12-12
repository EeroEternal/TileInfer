#!/usr/bin/env bash
# The one canonical code fingerprint. Every measurement arm records this value.
#
# Why a script and not a documented command line: two arms computed "the fingerprint" with
# two different formulas (one hashed path+content per file, the other piped sha256sum output
# into sha256sum) and got different values for the *same tree*.  verify_run.py groups repeat
# arms by this value, so two formulas means two arms that ran identical code are treated as
# two different treatments, and the noise floor silently absorbs nothing while a real
# treatment effect gets pooled.
#
# What is covered
#   tileinfer/ tools/ benchmarks/   the serving path and the measurement itself
#   start_qwen4.sh                  NOT in the git index (see .git/info/exclude:49) but it
#                                   decides which env vars reach the engine, so a change to
#                                   it changes behaviour without changing any tracked file
#   tests/                          included so a test-only change still moves the value
#
# Output (stdout, one `key=value` per line, stable order):
#   fingerprint=<sha256 of the sorted path+content list>
#   git_head=<HEAD short sha>
#   dirty_paths=<comma separated, empty when clean>
#   algo=canonical/v1
set -uo pipefail

root=$(git rev-parse --show-toplevel 2>/dev/null) || {
  echo "code_fingerprint: not inside a git repository" >&2
  exit 4
}
cd "$root" || exit 4

paths=()
while IFS= read -r -d '' path; do
  paths+=("$path")
done < <(git ls-files -z -- tileinfer tools benchmarks tests)

# start_qwen4.sh is excluded from the index on purpose (user-local launcher), so add it by
# name instead of by listing: it still changes what the engine sees.
for extra in start_qwen4.sh; do
  [ -f "$extra" ] && paths+=("$extra")
done

if [ "${#paths[@]}" -eq 0 ]; then
  echo "code_fingerprint: no files to hash" >&2
  exit 4
fi

# Sort by path first so the digest does not depend on git's ordering, then hash.
fingerprint=$(
  printf '%s\0' "${paths[@]}" \
    | sort -z \
    | xargs -0 sha256sum 2>/dev/null \
    | sed 's#  \./#  #' \
    | sha256sum \
    | cut -d' ' -f1
)

git_head=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
dirty=$(
  git status --porcelain -- tileinfer tools benchmarks tests start_qwen4.sh 2>/dev/null \
    | awk '{print $2}' | paste -sd, -
)

echo "fingerprint=$fingerprint"
echo "git_head=$git_head"
echo "dirty_paths=$dirty"
echo "algo=canonical/v1"
