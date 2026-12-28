#!/usr/bin/env bash
# Compares each fault file alone with prod.lock.
# Write down what you expect for each file before you run this.
set -euo pipefail

mkdir -p locks
for file in faults/*.yaml; do
  name=$(basename "$file" .yaml)
  if grep -q FILL-IN "$file"; then
    echo "$name: skipped, its adapter is not trained yet"
    continue
  fi
  lockblame apply-fault prod.lock "$file" > "locks/$name.lock"
  # compare exits with 1 on a fail, so check for a verdict and not for the exit code
  out=$(lockblame --keep compare prod.lock "locks/$name.lock") || true
  if ! grep -q '^Verdict: ' <<< "$out"; then
    echo "$name: no verdict, stopping" >&2
    exit 1
  fi
  echo "$name: $(tail -n 2 <<< "$out" | paste -s -d ' ' -)"
done
