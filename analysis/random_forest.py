"""Step 4: random forest, one model for all stations, ALL train rows.

    python analysis/random_forest.py
Inputs: the 32 predictors + the same 9 extra columns as Lasso (41).
50 trees (main/config.py N_TREES); every tree is grown on its own random 25% of all train rows.
Tuning: max depth x min rows per leaf, best val PR-AUC wins.
Each finished fit is saved, so if the run stops, re-running skips finished fits.
Output in results/approach1/: rf_tuning.csv, rf_choice.json, rf_val_scores.parquet,
rf_test_scores.parquet, rf_importance.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

import json
import time

import pandas as pd
from sklearn.metrics import average_precision_score

from main import config
from main.data import load_split
from main.features import THRESHOLD_COL, add_abs_columns, rf_inputs
from main.metrics import best_f1_cutoff
from main.models import make_forest, to_matrix

OUT = config.APPROACH1
OUT.mkdir(parents=True, exist_ok=True)
LABEL, N_TREES, GRID = config.LABEL, config.N_TREES, config.RF_GRID
INPUTS = rf_inputs()

train, val, test = (add_abs_columns(load_split(s, [THRESHOLD_COL])) for s in ("train", "val", "test"))
X_train, y_train = to_matrix(train, INPUTS, contiguous=True), train[LABEL].to_numpy()
X_val, y_val = to_matrix(val, INPUTS), val[LABEL].to_numpy()
X_test = to_matrix(test, INPUTS)
ids = ["station_id", "ts", LABEL]
val_ids, test_ids = val[ids], test[ids]
del train, val, test
print(f"\n{len(INPUTS)} inputs, {len(y_train):,} train rows ({X_train.nbytes / 1e9:.1f} GB)")

# 1. time a small 10-tree forest so you know how long the full run takes
t0 = time.time()
make_forest(20, 100, 10).fit(X_train, y_train)
per_tree = (time.time() - t0) / 10
print(f"Timing: about {per_tree * N_TREES / 60:.1f} min per {N_TREES}-tree fit, "
      f"about {per_tree * N_TREES * len(GRID) / 3600:.1f} h for all {len(GRID)} fits\n")

# 2. tuning grid; results saved after every fit
tuning_file = OUT / "rf_tuning.csv"
done = pd.read_csv(tuning_file) if tuning_file.exists() else pd.DataFrame()
best_ap = done["val_pr_auc"].max() if len(done) else -1.0
for depth, leaf in GRID:
    if len(done) and ((done["max_depth"] == depth) & (done["min_leaf"] == leaf)).any():
        print(f"depth {depth}, leaf {leaf}: already done, skipped")
        continue
    t0 = time.time()
    rf = make_forest(depth, leaf).fit(X_train, y_train)
    val_score = rf.predict_proba(X_val)[:, 1]
    ap = average_precision_score(y_val, val_score)
    minutes = (time.time() - t0) / 60
    print(f"depth {depth}, leaf {leaf}: val PR-AUC {ap:.3f}  ({minutes:.1f} min)", flush=True)
    row = pd.DataFrame([{"max_depth": depth, "min_leaf": leaf, "val_pr_auc": ap, "minutes": minutes}])
    done = pd.concat([done, row], ignore_index=True)
    done.to_csv(tuning_file, index=False)
    if ap > best_ap:   # best so far: save its scores and importances now
        best_ap = ap
        cutoff, prec, rec = best_f1_cutoff(y_val, val_score)
        val_ids.assign(score=val_score).to_parquet(OUT / "rf_val_scores.parquet", index=False)
        test_ids.assign(score=rf.predict_proba(X_test)[:, 1]).to_parquet(OUT / "rf_test_scores.parquet", index=False)
        pd.Series(rf.feature_importances_, index=INPUTS, name="importance") \
            .sort_values(ascending=False).to_csv(OUT / "rf_importance.csv")
        json.dump({"max_depth": depth, "min_leaf": leaf, "n_trees": N_TREES, "val_pr_auc": ap,
                   "cutoff": cutoff, "val_precision": prec, "val_recall": rec},
                  open(OUT / "rf_choice.json", "w"), indent=2)
    del rf

choice = json.load(open(OUT / "rf_choice.json"))
print(f"\nBest: depth {choice['max_depth']}, leaf {choice['min_leaf']}")
print(f"val    PR-AUC {choice['val_pr_auc']:.3f}   precision {choice['val_precision']:.3f}   "
      f"recall {choice['val_recall']:.3f}")
print("\nTop 10 inputs (importance):")
print(pd.read_csv(OUT / "rf_importance.csv", index_col=0)["importance"].head(10).round(3).to_string())
print(f"\nSaved in {OUT}/: rf_tuning.csv, rf_choice.json, rf_val_scores.parquet, "
      "rf_test_scores.parquet, rf_importance.csv")
