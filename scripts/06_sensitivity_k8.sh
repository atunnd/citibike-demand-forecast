#!/usr/bin/env bash
# Run from anywhere:  bash scripts/06_sensitivity_k8.sh
# Stops at the first error. The output is also saved in results/logs/06_sensitivity_k8.log.
set -euo pipefail
cd "$(dirname "$0")/.."                                 # the project folder
[ -f .venv/bin/activate ] && source .venv/bin/activate  # use the project venv if there is one
mkdir -p results/logs
LOG="results/logs/$(basename "$0" .sh).log"
exec > >(tee "$LOG") 2>&1
export PYTHONUNBUFFERED=1                                # show progress lines straight away
PY="$(command -v python || command -v python3)"
step() { echo; echo "=== $(date "+%H:%M:%S")  $*"; "$PY" "$@"; }
# Sensitivity check with k = 8 -> results/approach2_k8/, approach3_k8/, results_k8/.
# Needs results/clusters/ from script 04 (clusters.py makes k = 2..8 at once).
step analysis/cluster_models.py --approach 2 --k 8
step analysis/cluster_models.py --approach 3 --k 8
step analysis/evaluate.py --k2 8 --k3 8 --out results/results_k8
echo; echo "Done. Log: $LOG"
