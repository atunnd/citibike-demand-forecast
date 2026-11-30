"""Step 3: Lasso logistic regression, one model for all stations, ALL train rows.

    python analysis/lasso.py
Inputs: 67 columns (standardised predictors, the 9 extra columns, hour and weekday yes/no).
Fitting: SGD with L1 penalty, 3 shuffled passes over all rows in blocks of 1M rows.
The penalty strength (alpha) is chosen on val.
Output in results/approach1/: lasso_val_scores.parquet, lasso_test_scores.parquet,
lasso_tuning.csv, lasso_weights.csv, lasso_choice.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

import json

from main import config
from main.data import load_split
from main.features import THRESHOLD_COL, add_abs_columns
from main.metrics import best_f1_cutoff
from main.models import lasso_weights, tune_lasso

OUT = config.APPROACH1
OUT.mkdir(parents=True, exist_ok=True)
LABEL = config.LABEL

train, val, test = (add_abs_columns(load_split(s, [THRESHOLD_COL])) for s in ("train", "val", "test"))

result = tune_lasso(train, val, verbose=True)
model, design, alpha, ap = result["model"], result["design"], result["alpha"], result["val_pr_auc"]
print(f"\nBest alpha {alpha:.0e} (val PR-AUC {ap:.3f})")

# cutoff on val: highest F1
val_score = model.decision_function(design(val))
cutoff, prec, rec = best_f1_cutoff(val[LABEL].to_numpy(), val_score)
print(f"val    PR-AUC {ap:.3f}   precision {prec:.3f}   recall {rec:.3f}   "
      f"(baseline to beat: see baseline.py output)")

# save: scores, tuning table, weights
test_score = model.decision_function(design(test))
cols = ["station_id", "ts", LABEL]
val[cols].assign(score=val_score).to_parquet(OUT / "lasso_val_scores.parquet", index=False)
test[cols].assign(score=test_score).to_parquet(OUT / "lasso_test_scores.parquet", index=False)
result["tuning"].to_csv(OUT / "lasso_tuning.csv", index=False)
weights = lasso_weights(result).sort_values(key=abs, ascending=False)
weights.to_csv(OUT / "lasso_weights.csv")
json.dump({"alpha": alpha, "cutoff": cutoff, "val_pr_auc": ap}, open(OUT / "lasso_choice.json", "w"), indent=2)
print("\nLargest weights (standardised, so comparable):")
print(weights.head(10).round(3).to_string())
print(f"\nSaved in {OUT}/: lasso_val_scores.parquet, lasso_test_scores.parquet, lasso_tuning.csv, "
      "lasso_weights.csv, lasso_choice.json")
