"""Step 7: final evaluation on the TEST month (October 2026). Run once, at the end.

    python analysis/evaluate.py --k2 4 --k3 4
    python analysis/evaluate.py --k2 8 --k3 8 --out results/results_k8     (sensitivity)

Nothing is trained or tuned here. Each model's cutoff was chosen on val (highest F1)
and is applied unchanged to test.
Output in results/final_results/ (or --out):
  test_results.csv        PR-AUC, precision, recall + 95% day-bootstrap intervals, 7 models
  paired_differences.csv  e.g. Approach 2 RF minus Approach 1 RF, with 95% intervals
  per_cluster.csv         every model scored inside each Approach 2 cluster
  failure_*.csv           where the best-on-val model misses
  *.png                   charts for the report
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from main import config, plots
from main.clustering import read_station_csv
from main.data import read_rows
from main.metrics import best_f1_cutoff, day_bootstrap, group_table

parser = argparse.ArgumentParser()
parser.add_argument("--k2", type=int, default=4)
parser.add_argument("--k3", type=int, default=4)
parser.add_argument("--n_boot", type=int, default=config.N_BOOT)
parser.add_argument("--out", default=str(config.FINAL), help="output folder (use a new one for extra k values)")
args = parser.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
LABEL, KEY = config.LABEL, config.ID_COLS
A1, A2, A3 = config.APPROACH1, config.approach_dir(2, args.k2), config.approach_dir(3, args.k3)
FILES = {   # model name -> folder and file prefix of its val / test scores
    "Baseline": (A1, "baseline"), "A1 Lasso": (A1, "lasso"), "A1 RF": (A1, "rf"),
    "A2 Lasso": (A2, "lasso"), "A2 RF": (A2, "rf"),
    "A3 Lasso": (A3, "lasso"), "A3 RF": (A3, "rf"),
}
MODELS = list(FILES)


def read(path):
    df = pd.read_parquet(path, columns=KEY + [LABEL, "score"])
    df["station_id"] = df["station_id"].astype(str)
    return df.sort_values(KEY).reset_index(drop=True)


# 1. one table: every test station-hour with all 7 scores
test, cutoffs, val_ap = None, {}, {}
for m, (folder, prefix) in FILES.items():
    v = read(folder / f"{prefix}_val_scores.parquet")
    cutoffs[m] = best_f1_cutoff(v[LABEL], v["score"])[0]          # chosen on VAL
    val_ap[m] = average_precision_score(v[LABEL], v["score"])
    t = read(folder / f"{prefix}_test_scores.parquet").rename(columns={"score": m})
    test = t if test is None else test.merge(t.drop(columns=LABEL), on=KEY, how="inner")
print(f"Test station-hours scored by all 7 models: {len(test):,}")

# extra facts about each test hour, for the failure analysis
extra = read_rows("test", KEY + ["net_flow", "hour", "dow", "label_threshold"])
extra["station_id"] = extra["station_id"].astype(str)
test = test.merge(extra, on=KEY, how="left")
clusters = read_station_csv(A2 / "station_cluster_final.csv")["cluster"]
test["cluster_a2"] = test["station_id"].map(clusters)
profiles = read_station_csv(config.CLUSTERS / "station_profiles.csv")
test["activity"] = test["station_id"].map(profiles["avg_hourly_activity"])
test["day"] = test["ts"].dt.normalize()
y = test[LABEL].to_numpy().astype(float)

# 2-3. point estimates + day-bootstrap (same resampled days for every model)
point, boot, n_days = day_bootstrap(y, test["day"], {m: test[m].to_numpy() for m in MODELS},
                                    cutoffs, args.n_boot, config.SEED)
assert abs(point["A1 RF"][0] - average_precision_score(y, test["A1 RF"])) < 1e-6

rows = []
for m in MODELS:
    lo, hi = np.percentile(boot[m], [2.5, 97.5], axis=0)
    rows.append({"model": m, "val_cutoff": cutoffs[m],
                 "pr_auc": point[m][0], "pr_auc_lo": lo[0], "pr_auc_hi": hi[0],
                 "precision": point[m][1], "precision_lo": lo[1], "precision_hi": hi[1],
                 "recall": point[m][2], "recall_lo": lo[2], "recall_hi": hi[2]})
results = pd.DataFrame(rows)
results.to_csv(OUT / "test_results.csv", index=False)
print(f"\nTEST (Oct 2026), {n_days} days, positive rate {y.mean():.3f} = PR-AUC of random guessing")
for r in rows:
    print(f"  {r['model']:9s} PR-AUC {r['pr_auc']:.3f} [{r['pr_auc_lo']:.3f}, {r['pr_auc_hi']:.3f}]   "
          f"precision {r['precision']:.3f}   recall {r['recall']:.3f}")

PAIRS = [("A1 Lasso", "Baseline"), ("A1 RF", "Baseline"), ("A1 RF", "A1 Lasso"),
         ("A2 Lasso", "A1 Lasso"), ("A2 RF", "A1 RF"),       # does clustering help?
         ("A3 Lasso", "A1 Lasso"), ("A3 RF", "A1 RF"),
         ("A3 Lasso", "A2 Lasso"), ("A3 RF", "A2 RF")]       # does PCA help?
rows = []
for a, b in PAIRS:
    d = boot[a][:, 0] - boot[b][:, 0]
    lo, hi = np.percentile(d, [2.5, 97.5])
    rows.append({"comparison": f"{a} minus {b}", "pr_auc_diff": point[a][0] - point[b][0],
                 "lo": lo, "hi": hi, "clear_difference": bool(lo > 0 or hi < 0)})
pd.DataFrame(rows).to_csv(OUT / "paired_differences.csv", index=False)
print("\nPaired differences in test PR-AUC (interval not containing 0 = clear difference):")
for r in rows:
    print(f"  {r['comparison']:24s} {r['pr_auc_diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
          f"{'   <- clear' if r['clear_difference'] else ''}")

# 4. per cluster (Approach 2 clusters, all models)
per_cluster = group_table(test, "cluster_a2", "cluster", MODELS, cutoffs, LABEL)
per_cluster.insert(1, "stations", per_cluster["cluster"].map(clusters.value_counts()))
per_cluster.to_csv(OUT / "per_cluster.csv", index=False)
print("\nTest PR-AUC per Approach 2 cluster:")
print(per_cluster[["cluster", "stations", "positive_rate"] + [f"{m} PR-AUC" for m in MODELS]]
      .round(3).to_string(index=False))

# 5. failure cases: where does the best model (by val PR-AUC) miss?
best = max(val_ap, key=val_ap.get)   # best on VAL, so test does not pick the model
print(f"\nFailure analysis for {best} (best val PR-AUC {val_ap[best]:.3f})")
test["hour_group"] = pd.cut(test["hour"], [-1, 5, 9, 15, 19, 23],
                            labels=["night 0-5", "morning 6-9", "midday 10-15", "evening 16-19", "late 20-23"])
test["weekend"] = np.where(test["dow"] >= 5, "weekend", "weekday")
test["busyness"] = pd.qcut(test["activity"], 4, labels=["quiet", "medium-low", "medium-high", "busy"])
test["direction"] = np.where(test["net_flow"] > 0, "gains bikes", np.where(test["net_flow"] < 0, "loses bikes", "zero"))
test["threshold_group"] = np.where(test["label_threshold"] <= 3, "threshold = 3 (minimum)", "threshold > 3")
for by in ("hour_group", "weekend", "busyness", "threshold_group"):
    t = group_table(test, by, by, MODELS, cutoffs, LABEL)[
        [by, "rows", "positive_rate", "Baseline PR-AUC", f"{best} PR-AUC",
         "Baseline recall", f"{best} recall", "Baseline precision", f"{best} precision"]]
    t.to_csv(OUT / f"failure_by_{by}.csv", index=False)
    print(f"\n{best} vs Baseline by {by}:")
    print(t.round(3).to_string(index=False))

events = test[test[LABEL] == 1]
direction = events.groupby("direction")[best].apply(lambda s: (s >= cutoffs[best]).mean()).rename("recall")
direction.to_csv(OUT / "failure_by_direction.csv")
print(f"\n{best} recall by direction of the real event:\n{direction.round(3).to_string()}")
missed = events[events[best] < cutoffs[best]].groupby("station_id").size().rename("missed_events")
top = missed.sort_values(ascending=False).head(20).to_frame()
top["events"] = events.groupby("station_id").size().reindex(top.index)
top["cluster_a2"] = clusters.reindex(top.index)
top.to_csv(OUT / "failure_top20_stations.csv")

# 6. charts
plots.test_pr_auc(results, MODELS, y.mean(), OUT / "test_pr_auc.png")
plots.interpretation_approach1(pd.read_csv(A1 / "lasso_weights.csv", index_col=0)["weight"],
                               pd.read_csv(A1 / "rf_importance.csv", index_col=0)["importance"],
                               OUT / "interpretation_approach1.png")
imps = {}
for d in sorted(A2.glob("cluster_*")):
    imps[d.name.replace("cluster_", "cluster ")] = pd.read_csv(d / "rf_importances.csv", index_col=0)["importance"]
imps = pd.DataFrame(imps)
imps = imps.loc[imps.mean(axis=1).sort_values(ascending=False).index[:12]]
imps.to_csv(OUT / "rf_importance_per_cluster_a2.csv")
plots.importance_heatmap(imps, OUT / "interpretation_per_cluster_a2.png")

print(f"\nSaved in {OUT}/")
