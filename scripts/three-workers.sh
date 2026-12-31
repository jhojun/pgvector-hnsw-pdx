#!/usr/bin/env bash
# Convenience run on one host. For the three-host setup, use run.sh worker per host.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs
logdir=$(mktemp -d "$PWD/runs/repeats-XXXXXXXX")
pairs=()
for id in 1 2 3; do
    bash run.sh worker "$id" | tee "$logdir/$id.log"
    dir=$(sed -n 's/^Output: //p' "$logdir/$id.log")
    pairs+=("$dir/paired.csv")
done
python3 scripts/verify.py "${pairs[@]}" | tee "$logdir/summary.txt"
