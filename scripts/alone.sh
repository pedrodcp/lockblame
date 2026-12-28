#!/usr/bin/env bash
# Compares each fault file alone with prod.lock.
set -euo pipefail

mkdir -p locks
for file in faults/*.yaml; do
  name=$(basename "$file" .yaml)
  if grep -q FILL-IN "$file"; then
    echo "$name: skipped, its adapter is not trained yet"
    continue
  fi
  lockblame apply-fault prod.lock "$file" > "locks/$name.lock"
  # compare also exits with 1 on a fail
  out=$(lockblame --keep compare prod.lock "locks/$name.lock") || true
  if ! grep -q '^Verdict: ' <<< "$out"; then
    echo "$name: no verdict, stopping" >&2
    exit 1
  fi
  echo "$name: $(tail -n 2 <<< "$out" | paste -s -d ' ' -)"
done
