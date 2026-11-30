#!/usr/bin/env bash
# Run from anywhere:  bash scripts/04_approach2_3.sh
# Stops at the first error. The output is also saved in results/logs/04_approach2_3.log.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # the project folder
[ -f .venv/bin/activate ] && source .venv/bin/activate  # use the project venv if there is one
mkdir -p results/logs
LOG="results/logs/$(basename "$0" .sh).log"
exec > >(tee "$LOG") 2>&1
export PYTHONUNBUFFERED=1                                # show progress lines straight away
PY="$(command -v python || command -v python3)"
step() { echo; echo "=== $(date "+%H:%M:%S")  $*"; "$PY" "$@"; }
# Approaches 2 and 3: clusters, then one Lasso + random forest per cluster.
# k = 4 by default; another k:  K=8 bash scripts/04_approach2_3.sh
K="${K:-4}"
step analysis/clusters.py
step analysis/cluster_models.py --approach 2 --k "$K"
step analysis/cluster_models.py --approach 3 --k "$K"
echo; echo "Done. Log: $LOG"
