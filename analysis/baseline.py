"""Step 2: the baseline (historical rate per station x weekday x hour).

    python analysis/baseline.py
Output: results/approach1/baseline_val_scores.parquet, baseline_test_scores.parquet
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

from main import config
from main.data import load_split
from main.metrics import best_f1_cutoff, report
from main.models import fit_baseline, predict_baseline

COLS = ["station_id", "ts", "dow", "hour", config.LABEL]
OUT = config.APPROACH1
OUT.mkdir(parents=True, exist_ok=True)

# 1. load the three parts (only the 5 columns the baseline needs, all rows)
train = load_split("train", columns=COLS)
val = load_split("val", columns=COLS)
test = load_split("test", columns=COLS)

# 2. "learn" the rates from train
rates = fit_baseline(train)
print(f"\nLearned {len(rates[0]):,} rates (station x weekday x hour)")
val_score, test_score = predict_baseline(val, rates), predict_baseline(test, rates)

# 3. cutoff on val: highest F1
y_val = val[config.LABEL].to_numpy()
cutoff, _, _ = best_f1_cutoff(y_val, val_score)
print(f"Cutoff chosen on val: flag an hour if its rate >= {cutoff:.3f}\n")
report("val", y_val, val_score, cutoff)

# 4. save scores for the final comparison (test is NOT looked at until evaluate.py)
val.assign(score=val_score).to_parquet(OUT / "baseline_val_scores.parquet", index=False)
test.assign(score=test_score).to_parquet(OUT / "baseline_test_scores.parquet", index=False)
print(f"\nSaved in {OUT}/: baseline_val_scores.parquet, baseline_test_scores.parquet")
