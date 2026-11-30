#!/usr/bin/env bash
# Run from anywhere:  bash scripts/05_evaluate.sh
# Stops at the first error. The output is also saved in results/logs/05_evaluate.log.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # the project folder
[ -f .venv/bin/activate ] && source .venv/bin/activate  # use the project venv if there is one
mkdir -p results/logs
LOG="results/logs/$(basename "$0" .sh).log"
exec > >(tee "$LOG") 2>&1
export PYTHONUNBUFFERED=1                                # show progress lines straight away
PY="$(command -v python || command -v python3)"
step() { echo; echo "=== $(date "+%H:%M:%S")  $*"; "$PY" "$@"; }
# Final evaluation on the TEST month (October 2026), k = 4 -> results/final_results/.
# Run once, after scripts 03 and 04.
step analysis/evaluate.py --k2 4 --k3 4
echo; echo "Done. Log: $LOG"
