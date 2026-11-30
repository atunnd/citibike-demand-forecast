"""Step 5: station profiles and clusters for Approach 2 (k-means) and Approach 3 (PCA + k-means).

    python analysis/clusters.py

1. Profile: each station's average net flow at each hour 0-23 on TRAIN WEEKDAYS,
   divided by its average hourly activity (shape, not size).
2. Approach 2: k-means on the 24 scaled numbers, for k = 2..8.
3. Approach 3: PCA keeping 85% of the variance, then k-means on the scores, k = 2..8.
Only train rows are used.
Output in results/clusters/: choose_k.png/.csv, pca.png, profiles_approach{2,3}_k*.png,
station_clusters.csv, station_profiles.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # lets the script find main/

import pandas as pd

from main import config, plots
from main.clustering import kmeans_all_k, pca_scores, weekday_profiles

OUT = config.CLUSTERS
OUT.mkdir(parents=True, exist_ok=True)

# 1. profiles
raw, profiles, activity = weekday_profiles()
pd.concat([raw.add_prefix("raw_h"), profiles, activity.rename("avg_hourly_activity")], axis=1, join="inner") \
    .to_csv(OUT / "station_profiles.csv")
X = profiles.to_numpy()

# 2. PCA scores for Approach 3
pca_full, pca, Z, n_comp, cum = pca_scores(X)
print(f"PCA: {n_comp} components explain {cum[n_comp - 1]:.1%} of the variation "
      f"(first: {pca_full.explained_variance_ratio_[0]:.1%})")

# 3. k-means for every k, both approaches
assign, summary = kmeans_all_k(profiles.index, {"a2": X, "a3": Z})
summary.to_csv(OUT / "choose_k.csv", index=False)
assign.to_csv(OUT / "station_clusters.csv")
print("\nChoosing k (higher silhouette = clearer clusters; look for the elbow in inertia):")
print(summary.round({"inertia": 1, "silhouette": 3}).to_string(index=False))

# 4. charts
plots.choose_k(summary, OUT / "choose_k.png")
plots.pca_summary(pca_full, pca, n_comp, cum, config.PCA_VARIANCE, OUT / "pca.png")
stations = pd.read_parquet(config.STATIONS).set_index("station_id")[["lat", "lng"]]
geo = stations.reindex(assign.index.astype(str))
for approach in ("a2", "a3"):
    for k in config.K_RANGE:
        plots.cluster_profiles(X, assign[f"{approach}_k{k}"].to_numpy(), k, approach[1],
                               geo["lng"].to_numpy(), geo["lat"].to_numpy(),
                               OUT / f"profiles_approach{approach[1]}_k{k}.png")

print(f"\nSaved in {OUT}/: choose_k.png, choose_k.csv, pca.png, profiles_approach2_k*.png, "
      "profiles_approach3_k*.png, station_clusters.csv, station_profiles.csv")
