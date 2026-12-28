#!/usr/bin/env bash
# Hides each fault among four harmless changes and searches for it, ROUNDS times.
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
    # its own cache, or the rounds would repeat the same answers
    cache=".lockblame/hidden/$fault/$i"
    if [ -e "$cache/done" ]; then
      echo "$fault, round $i: already done"
      continue
    fi
    # a search that continues from old probes would look too cheap
    rm -rf "$cache"
    echo "$fault, round $i"
    lockblame --keep --cache "$cache" find prod.lock "locks/hidden-$fault.lock" \
      --by-cost --fault "faults/$fault.yaml"
    touch "$cache/done"
  done
done
