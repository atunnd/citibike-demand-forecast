"""Station profiles and clusters (Approach 2: k-means; Approach 3: PCA then k-means)."""
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from main import config
from main.data import read_rows

HOURS = [f"h{h:02d}" for h in range(24)]


def weekday_profiles():
    """Each station's average net flow at each hour 0-23 on TRAIN WEEKDAYS (24 numbers),
    divided by its average hourly activity (arrivals + departures), so a small and a big
    office station get the same shape. Only stations with all 24 hours are kept.

    Returns (raw, profiles, activity).
    """
    df = read_rows("train", ["station_id", "hour", "net_flow", "arrivals", "departures"],
                   extra_filter=ds.field("dow") < 5)
    df["activity"] = df["arrivals"] + df["departures"]
    print(f"Train weekday rows used for profiles: {len(df):,}")
    raw = df.pivot_table(index="station_id", columns="hour", values="net_flow", aggfunc="mean", observed=True)
    activity = df.groupby("station_id", observed=True)["activity"].mean()
    del df
    raw = raw.dropna()                                    # stations with all 24 hours
    profiles = raw.div(activity.loc[raw.index], axis=0)   # scaled: shape, not size
    profiles.columns = HOURS
    print(f"Stations with a full 24-hour profile: {len(profiles):,}")
    return raw, profiles, activity


def pca_scores(X, variance=config.PCA_VARIANCE):
    """PCA keeping the fewest components that explain `variance` of the variation.

    Returns (pca_full, pca, Z, n_comp, cumulative explained variance).
    """
    pca_full = PCA(random_state=config.SEED).fit(X)
    cum = np.cumsum(pca_full.explained_variance_ratio_)
    n_comp = int(np.searchsorted(cum, variance) + 1)
    pca = PCA(n_components=n_comp, random_state=config.SEED).fit(X)
    return pca_full, pca, pca.transform(X), n_comp, cum


def kmeans_all_k(index, data_by_approach, k_range=config.K_RANGE):
    """k-means for every k and approach. data_by_approach: {"a2": X, "a3": Z}.

    Returns (assign: one column per approach and k, e.g. a2_k4; summary for choosing k).
    """
    assign = pd.DataFrame(index=index)
    rows = []
    for approach, data in data_by_approach.items():
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=config.KMEANS_N_INIT, random_state=config.SEED).fit(data)
            assign[f"{approach}_k{k}"] = km.labels_
            sizes = np.bincount(km.labels_)
            rows.append({"approach": int(approach[1]), "k": k, "inertia": km.inertia_,
                         "silhouette": silhouette_score(data, km.labels_, random_state=config.SEED),
                         "smallest_cluster": int(sizes.min()),
                         "sizes": "/".join(map(str, sorted(sizes, reverse=True)))})
    return assign, pd.DataFrame(rows)


def read_station_csv(path):
    return pd.read_csv(path, index_col=0, dtype={0: str})


def final_clusters(approach, k, min_stations=config.MIN_STATIONS):
    """Cluster of each station for one approach and k, with clusters of fewer than
    `min_stations` stations merged into the closest big cluster (closest average profile)."""
    assign = read_station_csv(config.CLUSTERS / "station_clusters.csv")[f"a{approach}_k{k}"]
    profiles = read_station_csv(config.CLUSTERS / "station_profiles.csv")[HOURS].loc[assign.index]
    sizes = assign.value_counts()
    big = sizes[sizes >= min_stations].index
    centres = profiles.groupby(assign).mean()
    for c in sizes[sizes < min_stations].index:
        target = ((centres.loc[big] - centres.loc[c]) ** 2).sum(axis=1).idxmin()
        print(f"Cluster {c} has only {sizes[c]} stations -> merged into cluster {target}")
        assign[assign == c] = target
    return assign
