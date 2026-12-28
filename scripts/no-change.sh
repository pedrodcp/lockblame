#!/usr/bin/env bash
# Searches prod.lock against itself RUNS times. Every culprit is a false blame.
# If it stops, run it again: finished searches are skipped.
set -euo pipefail

RUNS=${RUNS:-20}

for i in $(seq 1 "$RUNS"); do
  # its own cache: with a shared one, all runs would repeat the answers of the first
  cache=".lockblame/no-change/$i"
  if [ -e "$cache/done" ]; then
    echo "run $i: already done"
    continue
  fi
  out=$(lockblame --keep --cache "$cache" find prod.lock prod.lock)
  touch "$cache/done"
  echo "run $i: $(grep -E '^(No regression|False blame)' <<< "$out")"
done
