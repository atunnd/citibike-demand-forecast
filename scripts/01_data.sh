#!/usr/bin/env bash
# Run from anywhere:  bash scripts/01_data.sh
# Stops at the first error. The output is also saved in results/logs/01_data.log.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # the project folder
[ -f .venv/bin/activate ] && source .venv/bin/activate  # use the project venv if there is one
mkdir -p results/logs
LOG="results/logs/$(basename "$0" .sh).log"
exec > >(tee "$LOG") 2>&1
export PYTHONUNBUFFERED=1                                # show progress lines straight away
PY="$(command -v python || command -v python3)"
step() { echo; echo "=== $(date "+%H:%M:%S")  $*"; "$PY" "$@"; }
# Step 0: download the 22 monthly trip files (~15 GB) and build data_processed/ (~4 min on the Mac).
# Skip the download if data_raw/ is already filled:  SKIP_DOWNLOAD=1 bash scripts/01_data.sh
if [ "${SKIP_DOWNLOAD:-0}" != "1" ]; then step analysis/download_citibike.py --extract; fi
step analysis/prepare_training_data.py
echo; echo "Done. Log: $LOG"
