#!/usr/bin/env bash
# Run from anywhere:  bash scripts/03_approach1.sh
# Stops at the first error. The output is also saved in results/logs/03_approach1.log.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # the project folder
[ -f .venv/bin/activate ] && source .venv/bin/activate  # use the project venv if there is one
mkdir -p results/logs
LOG="results/logs/$(basename "$0" .sh).log"
exec > >(tee "$LOG") 2>&1
export PYTHONUNBUFFERED=1                                # show progress lines straight away
PY="$(command -v python || command -v python3)"
step() { echo; echo "=== $(date "+%H:%M:%S")  $*"; "$PY" "$@"; }
# Approach 1: one model for all stations -> results/approach1/ (~1 h, mostly the random forest).
step analysis/load_data.py
step analysis/baseline.py
step analysis/lasso.py
step analysis/random_forest.py
echo; echo "Done. Log: $LOG"
