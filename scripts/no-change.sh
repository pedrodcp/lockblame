#!/usr/bin/env bash
# Searches prod.lock against itself RUNS times, to count false blames.
set -euo pipefail

RUNS=${RUNS:-20}

for i in $(seq 1 "$RUNS"); do
  # its own cache, or the runs would repeat the same answers
  cache=".lockblame/no-change/$i"
  if [ -e "$cache/done" ]; then
    echo "run $i: already done"
    continue
  fi
  out=$(lockblame --keep --cache "$cache" find prod.lock prod.lock)
  touch "$cache/done"
  echo "run $i: $(grep -E '^(No regression|False blame)' <<< "$out")"
done
