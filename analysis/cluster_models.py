"""Step 6: per-cluster Lasso and random forest (Approach 2 or Approach 3).

Run AFTER clusters.py:
    python analysis/cluster_models.py --approach 2 --k 4
    python analysis/cluster_models.py --approach 3 --k 4

For each cluster: the same Lasso and random forest as Approach 1 (main/models.py),
trained on ALL train rows of that cluster's stations and tuned on that cluster's val rows.
Clusters with fewer than 50 stations are merged into the closest big cluster first.
The per-cluster scores are stacked into one file for all stations, so the overall
result compares directly with Approach 1. Finished clusters are skipped on a re-run.
Output: results/approach{A}_k{K}/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

import argparse
import json
import time

import pandas as pd
from sklearn.metrics import average_precision_score

from main import config
from main.clustering import final_clusters
from main.data import load_split
from main.features import THRESHOLD_COL, add_abs_columns, rf_inputs
from main.metrics import best_f1_cutoff
from main.models import lasso_weights, sigmoid, to_matrix, tune_forest, tune_lasso

parser = argparse.ArgumentParser()
parser.add_argument("--approach", type=int, choices=[2, 3], required=True)
parser.add_argument("--k", type=int, required=True)
args = parser.parse_args()

LABEL = config.LABEL
OUT = config.approach_dir(args.approach, args.k)
OUT.mkdir(parents=True, exist_ok=True)

# 1. cluster of each station, small clusters merged
assign = final_clusters(args.approach, args.k)
assign.rename("cluster").to_csv(OUT / "station_cluster_final.csv")
print("Stations per cluster:", assign.value_counts().sort_index().to_dict())


def load(name):
    df = add_abs_columns(load_split(name, [THRESHOLD_COL]))
    df["cluster"] = df["station_id"].astype(str).map(assign)
    missing = df["cluster"].isna().mean()
    if missing:
        print(f"  {name}: {missing:.2%} of rows belong to stations without a profile -> skipped")
    return df[df["cluster"].notna()]


train, val, test = load("train"), load("val"), load("test")


# 2. the two models, same as Approach 1
def fit_lasso(tr, va, te):
    result = tune_lasso(tr, va)
    m, design = result["model"], result["design"]
    # as probabilities (0-1), so scores from different clusters can be stacked
    vs = sigmoid(m.decision_function(design(va)))
    ts = sigmoid(m.decision_function(design(te)))
    choice = {"alpha": result["alpha"], "val_pr_auc": result["val_pr_auc"]}
    return vs, ts, choice, result["tuning"], lasso_weights(result)


def fit_rf(tr, va, te):
    inputs = rf_inputs()
    return tune_forest(to_matrix(tr, inputs, contiguous=True), tr[LABEL].to_numpy(),
                       to_matrix(va, inputs), va[LABEL].to_numpy(), to_matrix(te, inputs), inputs)


# 3. loop over clusters
ids = ["station_id", "ts", LABEL, "cluster"]
for c in sorted(assign.unique()):
    cdir = OUT / f"cluster_{int(c)}"
    if (cdir / "done.json").exists():
        print(f"\nCluster {int(c)}: already done, skipped")
        continue
    cdir.mkdir(exist_ok=True)
    tr, va, te = train[train["cluster"] == c], val[val["cluster"] == c], test[test["cluster"] == c]
    print(f"\nCluster {int(c)}: {tr['station_id'].nunique():,} stations, {len(tr):,} train rows "
          f"({tr[LABEL].mean():.2%} positive), {len(va):,} val rows", flush=True)
    info = {}
    for name, fit in (("lasso", fit_lasso), ("rf", fit_rf)):
        t0 = time.time()
        vs, ts, choice, tuning, extra = fit(tr, va, te)
        choice["cutoff"], choice["val_precision"], choice["val_recall"] = best_f1_cutoff(va[LABEL].to_numpy(), vs)
        choice["minutes"] = (time.time() - t0) / 60
        va[ids].assign(score=vs).to_parquet(cdir / f"{name}_val_scores.parquet", index=False)
        te[ids].assign(score=ts).to_parquet(cdir / f"{name}_test_scores.parquet", index=False)
        tuning.to_csv(cdir / f"{name}_tuning.csv", index=False)
        extra.sort_values(key=abs, ascending=False).to_csv(cdir / f"{name}_{extra.name}s.csv")
        info[name] = choice
        print(f"  {name:5s}: val PR-AUC {choice['val_pr_auc']:.3f}, precision {choice['val_precision']:.3f}, "
              f"recall {choice['val_recall']:.3f}  ({choice['minutes']:.1f} min)", flush=True)
    json.dump(info, open(cdir / "done.json", "w"), indent=2)

# 4. stack all clusters: one score per station-hour, comparable with Approach 1
print(f"\nApproach {args.approach} (k={args.k}), all stations together:")
for name in ("lasso", "rf"):
    for part in ("val", "test"):
        stacked = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob(f"cluster_*/{name}_{part}_scores.parquet"))])
        stacked.to_parquet(OUT / f"{name}_{part}_scores.parquet", index=False)
        if part == "val":
            ap = average_precision_score(stacked[LABEL], stacked["score"])
            print(f"  {name:5s}: val PR-AUC {ap:.3f}  (per-cluster cutoffs in cluster_*/done.json)")
print(f"\nSaved in {OUT}/")
