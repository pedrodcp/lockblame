#!/usr/bin/env bash
# Hides each fault among four harmless changes and searches for it, ROUNDS times.
# For only some faults: FAULTS="temperature-07 max-tokens-cut" bash scripts/hidden.sh
# If it stops, run it again: finished searches are skipped.
set -euo pipefail

ROUNDS=${ROUNDS:-3}
FAULTS=${FAULTS:-noisy-labels-50 max-tokens-cut temperature-07 prompt-missing-label
        template-no-system engine-memory-030 engine-context-1024}
HARMLESS="harmless-memory-040 harmless-adapter-seed harmless-max-tokens-32
          harmless-lora-rank-32 harmless-context-3072"

mkdir -p locks
for fault in $FAULTS; do
  if grep -q FILL-IN "faults/$fault.yaml"; then
    echo "$fault: skipped, its adapter is not trained yet"
    continue
  fi
  files=("faults/$fault.yaml")
  for name in $HARMLESS; do
    # apply-fault refuses a file that changes the same thing as the fault
    if [ ${#files[@]} -lt 5 ] &&
       lockblame apply-fault prod.lock "${files[@]}" "faults/$name.yaml" > /dev/null 2>&1; then
      files+=("faults/$name.yaml")
    fi
  done
  if [ ${#files[@]} -lt 5 ]; then
    echo "$fault: skipped, fewer than four harmless changes fit. Is harmless-adapter-seed filled in?"
    continue
  fi
  lockblame apply-fault prod.lock "${files[@]}" > "locks/hidden-$fault.lock"

  for i in $(seq 1 "$ROUNDS"); do
    # its own cache, so every search is a new measurement
    cache=".lockblame/hidden/$fault/$i"
    if [ -e "$cache/done" ]; then
      echo "$fault, round $i: already done"
      continue
    fi
    # start a search that was cut short from the beginning, or its cost would look too low
    rm -rf "$cache"
    echo "$fault, round $i"
    lockblame --keep --cache "$cache" find prod.lock "locks/hidden-$fault.lock" \
      --by-cost --fault "faults/$fault.yaml"
    touch "$cache/done"
  done
done
