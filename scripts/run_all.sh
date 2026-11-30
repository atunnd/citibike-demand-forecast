#!/usr/bin/env bash
# Run the whole project from raw data to final results, in order:
#     bash scripts/run_all.sh
# Already have data_raw/ filled?   SKIP_DOWNLOAD=1 bash scripts/run_all.sh
# Each stage keeps its own log in results/logs/. Stops at the first error.
set -euo pipefail
DIR="$(dirname "$0")"
for s in 01_data 02_eda 03_approach1 04_approach2_3 05_evaluate 06_sensitivity_k8; do
    bash "$DIR/$s.sh"
done
