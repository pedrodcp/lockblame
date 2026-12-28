#!/usr/bin/env bash
# Looks for an interaction: two weak faults that do not fail alone, but fail together.
# To check a pair again with new probes: CACHE=.lockblame/recheck bash scripts/pairs.sh
set -euo pipefail

CACHE=${CACHE:-.lockblame/cache}
ADAPTERS="noisy-labels-10 noisy-labels-20"
OTHERS="temperature-03 prompt-short"

verdict() { # name, fault files
  local name=$1 out
  shift
  lockblame apply-fault prod.lock "$@" > "locks/$name.lock"
  # compare exits with 1 on a fail, so check for a verdict and not for the exit code
  out=$(lockblame --keep --cache "$CACHE" compare prod.lock "locks/$name.lock") || true
  sed -n 's/^Verdict: //p' <<< "$out" | grep .
}

mkdir -p locks
for a in $ADAPTERS; do
  if grep -q FILL-IN "faults/$a.yaml"; then
    echo "$a: skipped, its adapter is not trained yet"
    continue
  fi
  for o in $OTHERS; do
    # one line each, because a failed $(...) inside echo would not stop the script
    alone_a=$(verdict "$a" "faults/$a.yaml")
    alone_o=$(verdict "$o" "faults/$o.yaml")
    both=$(verdict "$a+$o" "faults/$a.yaml" "faults/$o.yaml")
    echo "$a: $alone_a | $o: $alone_o | both: $both"
  done
done
