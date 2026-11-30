"""Paths and settings shared by all scripts. Change a setting here, not in the scripts."""
from pathlib import Path

# ---- paths (all relative to the project folder, so scripts can be run from anywhere) ----
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data_processed"               # written by analysis/prepare_training_data.py
TABLE = DATA / "model_table.parquet"
FEATURE_SPEC = DATA / "feature_spec.json"
STATIONS = DATA / "stations.parquet"

RESULTS = ROOT / "results"
APPROACH1 = RESULTS / "approach1"            # baseline, Lasso, random forest (one model for all stations)
CLUSTERS = RESULTS / "clusters"              # station profiles and cluster labels
FINAL = RESULTS / "final_results"            # test-month evaluation


def approach_dir(approach, k):
    """Folder of the per-cluster models, e.g. results/approach2_k4."""
    return RESULTS / f"approach{approach}_k{k}"


# ---- data ----
ROW_FILTER_COL = "use_row"                   # only rows with use_row == True are modelled
LABEL = "high_imbalance"
ID_COLS = ["station_id", "ts"]
SEED = 42

# ---- Lasso logistic regression (SGD, L1 penalty) ----
LASSO_ALPHAS = [1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4]  # penalty strength: bigger = more weights set to 0
LASSO_PASSES = 3                                     # passes over all train rows per alpha
LASSO_BLOCK = 1_000_000                              # rows fed to the model at a time
LASSO_ETA0 = 0.001                                   # starting learning rate

# ---- random forest ----
N_TREES = 50                                         # chosen for run time (about 7 min per fit on the Mac)
RF_GRID = [(d, leaf) for d in (12, 16, 20) for leaf in (100, 500)]   # (max_depth, min_samples_leaf)
RF_MAX_FEATURES = 0.33                               # a random third of the inputs at each split
RF_MAX_SAMPLES = 0.25                                # each tree: its own random 25% of all train rows

# ---- clustering (Approaches 2 and 3) ----
K_RANGE = range(2, 9)
KMEANS_N_INIT = 20
PCA_VARIANCE = 0.85                                  # Approach 3 keeps components up to 85% of the variance
MIN_STATIONS = 50                                    # smaller clusters are merged into the closest big one

# ---- evaluation ----
N_BOOT = 1000                                        # day-bootstrap repeats
