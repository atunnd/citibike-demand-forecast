"""Quarterly EDA of the raw Citi Bike trip files.

Runs the same analysis as 01_eda.ipynb (shape, spread, problems) on every
calendar quarter found in data_raw/, and writes one folder per quarter:

    results/EDA_result/quarter-1-2025/   charts (*.png), tables (*.csv), summary.md
    results/EDA_result/quarter-2-2025/
    ...
    results/EDA_result/all_quarters.csv  key numbers of every quarter side by side

Rules, identical for every quarter (fair comparison):
  * Raw trips, no cleaning (this is EDA of the original data).
  * A trip belongs to the quarter of its START time, not to the file it is in
    (e.g. a trip starting 31 Mar 23:58 that sits in the April file counts in Q1).
  * A quarter with fewer than 3 monthly files is marked PARTIAL.
  * Charts of the same kind use the same axis limits in every quarter, so they
    can be compared by eye. Limits are taken over the quarters in this run, so
    run all quarters together for the final figures.

Usage (from the project folder):
    python analysis/eda_quarterly.py                        # all quarters in data_raw/
    python analysis/eda_quarterly.py --only 2025-Q1 2026-Q4 # just some quarters (for a quick test)
    python analysis/eda_quarterly.py --raw D:/citibike/data_raw --out results/EDA_result

Needs: pandas, numpy, pyarrow, matplotlib. Memory: files are read one month at a
time; peak is about 3-5 GB for the busiest (summer) quarters.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, no windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pandas.api.types import union_categoricals

HERE = Path(__file__).resolve().parents[1]   # the project folder (this file is in analysis/)

# ---- Chart style (same as the notebook) -------------------------------------
BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#9a9893"
plt.rcParams.update({
    "figure.dpi": 110, "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e5e1", "axes.axisbelow": True,
    "axes.titlelocation": "left", "axes.titleweight": "bold",
})

DTYPES = {
    "ride_id": "string", "rideable_type": "category", "member_casual": "category",
    "start_station_name": "string", "start_station_id": "string",
    "end_station_name": "string", "end_station_id": "string",
    "start_lat": "float64", "start_lng": "float64", "end_lat": "float64", "end_lng": "float64",
}

# Fixed bins, identical in every quarter
BINS_NORMAL = np.linspace(0, 120, 61)                                  # 0-120 min, 2-min bins
BINS_LOG = np.logspace(np.log10(0.05), np.log10(60 * 24 * 7), 91)     # 3 s .. 1 week
NYC_BOX = dict(lat=(40.45, 41.0), lng=(-74.3, -73.65))
GROUPS = [("member", "classic_bike"), ("member", "electric_bike"),
          ("casual", "classic_bike"), ("casual", "electric_bike")]


# =============================================================================
# 1. Reading
# =============================================================================
def find_month_files(raw: Path) -> dict[str, Path]:
    """Each month is either a ZIP (YYYYMM-citibike-tripdata.zip) or an unzipped
    folder of CSVs (data_raw/YYYYMM/*.csv). If both exist, the folder is used."""
    files = {}
    for p in sorted(raw.glob("*-citibike-tripdata.zip")):
        m = re.match(r"(\d{6})-citibike-tripdata\.zip$", p.name)
        if m:
            files[m.group(1)] = p
    for p in sorted(raw.iterdir()):
        if p.is_dir() and re.fullmatch(r"\d{6}", p.name) and any(p.glob("*.csv")):
            files[p.name] = p
    return files


def month_to_quarter(month: str) -> tuple[int, int]:
    return int(month[:4]), (int(month[4:]) - 1) // 3 + 1


def quarter_months(year: int, q: int) -> list[str]:
    return [f"{year}{m:02d}" for m in range(3 * q - 2, 3 * q + 1)]


def quarter_label(year: int, q: int) -> str:
    return f"quarter-{q}-{year}"


def read_month(path: Path) -> pd.DataFrame:
    parts = []
    if path.is_dir():
        for csv in sorted(path.glob("*.csv")):
            parts.append(pd.read_csv(csv, dtype=DTYPES, engine="pyarrow"))
    else:
        with zipfile.ZipFile(path) as z:
            names = sorted(n for n in z.namelist() if n.endswith(".csv") and "__MACOSX" not in n)
            for name in names:
                with z.open(name) as f:
                    parts.append(pd.read_csv(f, dtype=DTYPES, engine="pyarrow"))
    df = pd.concat(parts, ignore_index=True)
    df["started_at"] = pd.to_datetime(df["started_at"], format="ISO8601")
    df["ended_at"] = pd.to_datetime(df["ended_at"], format="ISO8601")
    return df


def compact(df: pd.DataFrame, file_month: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep only what the EDA needs, in small types. Returns (trips, station id-name pairs)."""
    out = pd.DataFrame({
        "started_at": df["started_at"],
        "duration_min": ((df["ended_at"] - df["started_at"]).dt.total_seconds() / 60).astype("float32"),
        "rideable_type": df["rideable_type"].astype("category"),
        "member_casual": df["member_casual"].astype("category"),
        "start_station_id": df["start_station_id"].astype("category"),
        "end_station_id": df["end_station_id"].astype("category"),
        "start_lat": df["start_lat"].astype("float32"), "start_lng": df["start_lng"].astype("float32"),
        "end_lat": df["end_lat"].astype("float32"), "end_lng": df["end_lng"].astype("float32"),
        # a 64-bit fingerprint of ride_id is enough to find duplicates, at 1/10 of the memory
        "ride_hash": pd.util.hash_array(df["ride_id"].fillna("<NA>").to_numpy(dtype=object)),
        "file_month": pd.Categorical([file_month] * len(df)),
    })
    pairs = pd.concat([
        df[["start_station_id", "start_station_name"]].set_axis(["id", "name"], axis=1),
        df[["end_station_id", "end_station_name"]].set_axis(["id", "name"], axis=1),
    ]).dropna(subset=["id"]).drop_duplicates()
    return out, pairs


def concat_chunks(chunks: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate while keeping categorical columns categorical (saves memory)."""
    if len(chunks) == 1:
        return chunks[0].reset_index(drop=True)
    cols = {}
    for c in chunks[0].columns:
        if isinstance(chunks[0][c].dtype, pd.CategoricalDtype):
            cols[c] = union_categoricals([ch[c] for ch in chunks], ignore_order=True)
        else:
            cols[c] = np.concatenate([ch[c].to_numpy() for ch in chunks])
    return pd.DataFrame(cols)


# =============================================================================
# 2. Analysis of one quarter (numbers and tables; charts come later)
# =============================================================================
def spread_table(s: pd.Series) -> pd.Series:
    q = s.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1])
    return pd.Series({
        "min": q[0], "1%": q[0.01], "25%": q[0.25], "median": q[0.5], "75%": q[0.75], "99%": q[0.99],
        "max": q[1], "IQR (75%-25%)": q[0.75] - q[0.25], "mean": s.mean(), "std": s.std(),
    })


def box_stats(x: np.ndarray, label: str) -> dict:
    """Same numbers matplotlib's boxplot draws (whiskers = 1.5 IQR, clipped to the data)."""
    if len(x) == 0:
        return dict(label=label, med=np.nan, q1=np.nan, q3=np.nan, whislo=np.nan, whishi=np.nan, fliers=[])
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    iqr = q3 - q1
    lo = x[x >= q1 - 1.5 * iqr].min()
    hi = x[x <= q3 + 1.5 * iqr].max()
    return dict(label=label, med=med, q1=q1, q3=q3, whislo=lo, whishi=hi, fliers=[])


def pct_table(counts: dict, n: int) -> pd.DataFrame:
    return pd.DataFrame({"trips": counts, "% of trips": {k: v / n * 100 if n else np.nan for k, v in counts.items()}})


def analyse_quarter(df: pd.DataFrame, pairs: pd.DataFrame, year: int, q: int,
                    months_present: list[str], out: Path) -> tuple[dict, dict]:
    """Writes the tables for one quarter. Returns (key numbers, data for the charts)."""
    out.mkdir(parents=True, exist_ok=True)
    N = len(df)
    d = df["duration_min"]
    t = df["started_at"]
    months_expected = quarter_months(year, q)
    partial = len(months_present) < 3

    # ---- 1a. Duration: shape ------------------------------------------------
    pos = d[d > 0].to_numpy()
    plot = {
        "hist_normal": np.histogram(d[(d > 0) & (d < 120)], bins=BINS_NORMAL)[0] / N * 100,
        "hist_log": np.histogram(pos, bins=BINS_LOG)[0] / N * 100,
        "hist_rider": {},
    }
    for grp in ("member", "casual"):
        x = d[(df["member_casual"] == grp) & (d > 0)].to_numpy()
        plot["hist_rider"][grp] = np.histogram(x, bins=BINS_LOG)[0] / max(len(x), 1) * 100

    # ---- 1b. Coordinates ----------------------------------------------------
    coords = df[["start_lat", "start_lng", "end_lat", "end_lng"]].astype("float64")
    coords.describe(percentiles=[0.01, 0.5, 0.99]).T.to_csv(out / "1b_coordinates.csv")
    st = (df.dropna(subset=["start_station_id"])
            .groupby("start_station_id", observed=True)
            .agg(lat=("start_lat", "median"), lng=("start_lng", "median"), departures=("started_at", "size")))
    plot["stations"] = st

    # ---- 1c. Categories -----------------------------------------------------
    cat_rows = []
    for col in ["rideable_type", "member_casual"]:
        share = df[col].value_counts(normalize=True, dropna=False).mul(100)
        share = share[share > 0]
        plot[col] = share.sort_values()
        for k, v in share.items():
            cat_rows.append({"variable": col, "value": k, "% of trips": v})
    pd.DataFrame(cat_rows).to_csv(out / "1c_categories.csv", index=False)
    pd.crosstab(df["member_casual"], df["rideable_type"], normalize="all").mul(100).round(2) \
        .to_csv(out / "1c_categories_combined.csv")

    # ---- 1d. Stations -------------------------------------------------------
    dep = df["start_station_id"].value_counts()
    dep = dep[dep > 0]
    cum_share = dep.cumsum() / dep.sum()
    conc = {}
    for top in (0.10, 0.25, 0.50):
        k = max(int(len(dep) * top), 1)
        conc[f"busiest {top:.0%} of stations, % of departures"] = cum_share.iloc[k - 1] * 100
    st_table = dep.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    pd.concat([st_table, pd.Series(conc)]).rename("value").to_csv(out / "1d_stations.csv")
    plot["dep"] = dep
    plot["cum_share"] = cum_share

    # ---- 1e. Time -----------------------------------------------------------
    wd = t.dt.dayofweek < 5
    n_wd_days = t[wd].dt.date.nunique()
    n_we_days = t[~wd].dt.date.nunique()
    by_hour_wd = df[wd].groupby(t[wd].dt.hour).size() / max(n_wd_days, 1)
    by_hour_we = df[~wd].groupby(t[~wd].dt.hour).size() / max(n_we_days, 1)
    by_day = t.dt.date.value_counts().sort_index()
    pd.DataFrame({"weekday avg trips": by_hour_wd, "weekend avg trips": by_hour_we}) \
        .rename_axis("hour").to_csv(out / "1e_trips_by_hour.csv")
    by_day.rename("trips").rename_axis("date").to_csv(out / "1e_trips_by_day.csv")
    plot.update(by_hour_wd=by_hour_wd, by_hour_we=by_hour_we, by_day=by_day)

    # ---- 2. Spread ----------------------------------------------------------
    pd.DataFrame({
        "duration (min)": spread_table(d.astype("float64")),
        "departures per station": spread_table(dep.astype(float)),
        "trips per day": spread_table(by_day.astype(float)),
    }).T.to_csv(out / "2_spread.csv")
    df.groupby(["member_casual", "rideable_type"], observed=True)["duration_min"] \
        .describe(percentiles=[0.25, 0.5, 0.75]).round(2).to_csv(out / "2_duration_by_group.csv")
    plot["box"] = [box_stats(d[(df.member_casual == m) & (df.rideable_type == r) & (d > 0)].to_numpy(),
                             f"{m}\n{r.replace('_bike', '')}") for m, r in GROUPS]

    # ---- 3a. Missing --------------------------------------------------------
    miss_cols = ["start_station_id", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng",
                 "rideable_type", "member_casual", "started_at", "duration_min"]
    missing = pd.DataFrame({"missing": df[miss_cols].isna().sum(), "missing %": df[miss_cols].isna().mean() * 100})
    missing.to_csv(out / "3a_missing.csv")
    flags = pd.DataFrame({"rideable_type": df["rideable_type"], "member_casual": df["member_casual"],
                          "start_missing %": df["start_station_id"].isna(), "end_missing %": df["end_station_id"].isna()})
    flags.groupby(["rideable_type", "member_casual"], observed=True).mean().mul(100).round(3) \
        .to_csv(out / "3a_missing_by_group.csv")
    end_missing = df["end_station_id"].isna()
    pd.DataFrame({"with end station": d[~end_missing].astype("float64").describe(),
                  "without end station": d[end_missing].astype("float64").describe()}) \
        .round(2).to_csv(out / "3a_duration_missing_end.csv")

    # ---- 3b. Impossible -----------------------------------------------------
    def outside(lat, lng):
        return lat.notna() & (~lat.between(*NYC_BOX["lat"]) | ~lng.between(*NYC_BOX["lng"]))
    other_file = ~df["file_month"].astype(str).isin(months_expected)
    impossible = {
        "duration negative": int((d < 0).sum()),
        "duration exactly 0": int((d == 0).sum()),
        "start coordinate = 0": int(((df.start_lat == 0) | (df.start_lng == 0)).sum()),
        "end coordinate = 0": int(((df.end_lat == 0) | (df.end_lng == 0)).sum()),
        "start outside NYC area box": int(outside(df.start_lat, df.start_lng).sum()),
        "end outside NYC area box": int(outside(df.end_lat, df.end_lng).sum()),
        "stored in another quarter's file (assigned here by start time)": int(other_file.sum()),
    }
    pct_table(impossible, N).to_csv(out / "3b_impossible.csv")

    # ---- 3c. Extreme --------------------------------------------------------
    same = (df.start_station_id.astype("string") == df.end_station_id.astype("string")).fillna(False)
    extreme = {
        "duration < 1 min": int(d.between(0, 1, inclusive="left").sum()),
        "duration > 3 hours": int((d > 180).sum()),
        "duration > 24 hours": int((d > 1440).sum()),
        "duration over 25 hours": int((d > 1500).sum()),
        "same start and end station": int(same.sum()),
        "same station AND < 1 min": int((same & (d < 1)).sum()),
    }
    pct_table(extreme, N).to_csv(out / "3c_extreme.csv")
    # "quiet" = fewer than ~1 departure per day over the days present in this quarter
    n_days = t.dt.date.nunique()
    quiet = dep[dep < n_days]

    # ---- 3d. Inconsistent and duplicates -----------------------------------
    pairs = pairs.drop_duplicates()
    names_per_id = pairs.groupby("id")["name"].nunique()
    ids_per_name = pairs.groupby("name")["id"].nunique()
    lat_ends = pd.concat([
        pd.DataFrame({"id": df.start_station_id.astype("string"), "lat": df.start_lat}),
        pd.DataFrame({"id": df.end_station_id.astype("string"), "lat": df.end_lat}),
    ]).dropna()
    lat_range_km = lat_ends.groupby("id")["lat"].agg(lambda s: s.max() - s.min()) * 111
    dup = int(pd.Series(df["ride_hash"]).duplicated().sum())
    inconsistent = {
        "station IDs with more than one name": int((names_per_id > 1).sum()),
        "station names with more than one ID": int((ids_per_name > 1).sum()),
        "station IDs whose latitude varies by more than 200 m": int((lat_range_km > 0.2).sum()),
        "duplicated ride_id": dup,
    }
    pd.Series(inconsistent, name="count").to_csv(out / "3d_inconsistent.csv")
    multi = ids_per_name[ids_per_name > 1].index
    pairs[pairs["name"].isin(multi)].sort_values(["name", "id"]).to_csv(out / "3d_names_with_several_ids.csv", index=False)

    # ---- Key numbers --------------------------------------------------------
    share_rt = df["rideable_type"].value_counts(normalize=True).mul(100)
    share_mc = df["member_casual"].value_counts(normalize=True).mul(100)
    key = {
        "quarter": quarter_label(year, q),
        "status": "PARTIAL" if partial else "complete",
        "months in data": " ".join(months_present),
        "first trip start": str(t.min()), "last trip start": str(t.max()),
        "days with trips": n_days,
        "trips": N,
        "trips per day (median)": float(by_day.median()),
        "duration mean (min)": float(d.mean()),
        "duration median (min)": float(d.median()),
        "duration IQR (min)": float(d.quantile(0.75) - d.quantile(0.25)),
        "% electric_bike": float(share_rt.get("electric_bike", 0)),
        "% member": float(share_mc.get("member", 0)),
        "stations with departures": int(len(dep)),
        "% departures at busiest 10% stations": conc["busiest 10% of stations, % of departures"],
        "% missing start station": float(df.start_station_id.isna().mean() * 100),
        "% missing end station": float(df.end_station_id.isna().mean() * 100),
        "% duration > 3 h": extreme["duration > 3 hours"] / N * 100,
        "% duration > 24 h": extreme["duration > 24 hours"] / N * 100,
        "% same start and end station": extreme["same start and end station"] / N * 100,
        "trips from another quarter's file": impossible["stored in another quarter's file (assigned here by start time)"],
        "quiet stations (< 1 departure/day)": int(len(quiet)),
        "station names with 2+ IDs": inconsistent["station names with more than one ID"],
        "duplicated ride_id": dup,
    }
    write_summary(out, key, by_day, by_hour_wd, months_expected, months_present)
    return key, plot


def write_summary(out: Path, key: dict, by_day: pd.Series, by_hour_wd: pd.Series,
                  months_expected: list[str], months_present: list[str]) -> None:
    lines = [f"# EDA {key['quarter']}", ""]
    if key["status"] == "PARTIAL":
        missing = [m for m in months_expected if m not in months_present]
        lines += [f"**PARTIAL QUARTER:** only {len(months_present)} of 3 months in the data "
                  f"({', '.join(months_present)}; missing {', '.join(missing)}). "
                  "Compare shares and medians with other quarters, not totals.", ""]
    peaks = by_hour_wd.nlargest(2).index.tolist() if len(by_hour_wd) else []
    lines += [
        "| Key number | Value |", "|---|---|",
        *[f"| {k} | {v:,.2f} |" if isinstance(v, float) else f"| {k} | {v:,} |" if isinstance(v, int)
          else f"| {k} | {v} |" for k, v in key.items()],
        "",
        f"Busiest weekday hours (start time): {', '.join(f'{h}:00' for h in sorted(peaks))}.",
        "Quietest days: " + ", ".join(f"{d} ({n:,})" for d, n in by_day.nsmallest(3).items()) + ".",
        "",
        "Files: `1*`/`2*`/`3*` charts (.png) and tables (.csv) follow the sections of 01_eda.ipynb "
        "(1 shape, 2 spread, 3 problems).",
    ]
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# 3. Charts (drawn after all quarters, so axes can be shared)
# =============================================================================
def thousands(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))


def shared_limits(plots: dict) -> dict:
    ps = list(plots.values())
    all_st = pd.concat([p["stations"] for p in ps])
    inside = all_st[all_st.lat.between(*NYC_BOX["lat"]) & all_st.lng.between(*NYC_BOX["lng"])]
    return {
        "hist_normal": max(p["hist_normal"].max() for p in ps) * 1.05,
        "hist_log": max(p["hist_log"].max() for p in ps) * 1.05,
        "hist_rider": max(max(v.max() for v in p["hist_rider"].values()) for p in ps) * 1.05,
        "dep_max": max(p["dep"].max() for p in ps),
        "map_lat": (inside.lat.min() - 0.01, inside.lat.max() + 0.01),
        "map_lng": (inside.lng.min() - 0.01, inside.lng.max() + 0.01),
        "hour": max(max(p["by_hour_wd"].max(), p["by_hour_we"].max() if len(p["by_hour_we"]) else 0) for p in ps) * 1.05,
        "day": max(p["by_day"].max() for p in ps) * 1.05,
        "box": np.nanmax([b["whishi"] for p in ps for b in p["box"]]) * 1.05,
    }


def draw_quarter(name: str, p: dict, lim: dict, out: Path, partial: bool) -> None:
    tag = f"{name}{' (PARTIAL)' if partial else ''}"
    dep_bins = np.linspace(0, lim["dep_max"], 61)

    # 1a. Duration histograms (share of trips, so quarters of any size compare)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].stairs(p["hist_normal"], BINS_NORMAL, fill=True, color=BLUE)
    axes[0].set(title="Duration, normal scale (0-120 min)", xlabel="Minutes", ylabel="% of trips",
                ylim=(0, lim["hist_normal"]))
    axes[1].stairs(p["hist_log"], BINS_LOG, fill=True, color=BLUE)
    axes[1].set_xscale("log")
    axes[1].set_xticks([0.1, 1, 10, 60, 1440, 10080])
    axes[1].set_xticklabels(["6 s", "1 min", "10 min", "1 h", "1 day", "1 week"])
    axes[1].set(title="Duration, log scale (all trips)", xlabel="Duration", ylabel="% of trips",
                ylim=(0, lim["hist_log"]))
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1a_duration_hist.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    for grp, color in [("member", BLUE), ("casual", ORANGE)]:
        ax.stairs(p["hist_rider"][grp], BINS_LOG, color=color, lw=2, label=grp)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 60, 1440]); ax.set_xticklabels(["6 s", "1 min", "10 min", "1 h", "1 day"])
    ax.set(title="Duration by rider type (each curve sums to 100%)", xlabel="Duration",
           ylabel="% of the group's trips", ylim=(0, lim["hist_rider"]))
    ax.legend(frameon=False)
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1a_duration_by_rider.png", bbox_inches="tight"); plt.close(fig)

    # 1b. Station map
    st = p["stations"]
    fig, ax = plt.subplots(figsize=(5, 6))
    ax.scatter(st["lng"], st["lat"], s=st["departures"] / lim["dep_max"] * 60 + 2,
               color=BLUE, alpha=0.55, linewidths=0)
    ax.set(title="Station locations (dot size = departures)", xlabel="Longitude", ylabel="Latitude",
           xlim=lim["map_lng"], ylim=lim["map_lat"])
    ax.set_aspect(1.32)
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1b_station_map.png", bbox_inches="tight"); plt.close(fig)

    # 1c. Categories
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.4))
    for ax, col in zip(axes, ["rideable_type", "member_casual"]):
        share = p[col]
        ax.barh(share.index.astype(str), share.values, color=BLUE, height=0.55)
        for y, v in enumerate(share.values):
            ax.text(v + 1, y, f"{v:.0f}%", va="center")
        ax.set(title=col, xlabel="% of trips", xlim=(0, 100)); ax.grid(axis="y", visible=False)
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1c_categories.png", bbox_inches="tight"); plt.close(fig)

    # 1d. Stations
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    axes[0].hist(p["dep"].values, bins=dep_bins, color=BLUE)
    axes[0].set(title="Departures per station in the quarter", xlabel="Departures", ylabel="Stations",
                ylim=(0, lim["dep_hist"]))
    cs = p["cum_share"]
    axes[1].plot(np.arange(1, len(cs) + 1) / len(cs) * 100, cs.values * 100, color=BLUE, lw=2)
    axes[1].plot([0, 100], [0, 100], color=GREY, lw=1, ls="--")
    axes[1].set(title="Concentration: busiest stations first", xlabel="% of stations (busiest first)",
                ylabel="% of all departures", xlim=(0, 100), ylim=(0, 100))
    axes[1].text(55, 40, "equal share line", color="#52514e")
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1d_stations.png", bbox_inches="tight"); plt.close(fig)

    # 1e. Time
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})
    axes[0].plot(p["by_hour_wd"].index, p["by_hour_wd"].values / 1000, color=BLUE, lw=2, marker="o", ms=3, label="weekday")
    axes[0].plot(p["by_hour_we"].index, p["by_hour_we"].values / 1000, color=ORANGE, lw=2, marker="o", ms=3, label="weekend")
    axes[0].set(title="Average trips per hour of day", xlabel="Hour of day (start time)", ylabel="Trips (thousands)",
                ylim=(0, lim["hour"] / 1000))
    axes[0].set_xticks(range(0, 24, 3)); axes[0].legend(frameon=False)
    bd = p["by_day"]
    colors = [ORANGE if pd.Timestamp(day).dayofweek >= 5 else BLUE for day in bd.index]
    axes[1].bar(pd.to_datetime(bd.index), bd.values / 1000, color=colors, width=0.8)
    axes[1].set(title="Trips per day (orange = weekend)", ylabel="Trips (thousands)", ylim=(0, lim["day"] / 1000))
    axes[1].tick_params(axis="x", rotation=45)
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "1e_time.png", bbox_inches="tight"); plt.close(fig)

    # 2. Boxplot
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.bxp(p["box"], showfliers=False, widths=0.5,
           medianprops={"color": ORANGE, "lw": 2}, boxprops={"color": BLUE},
           whiskerprops={"color": BLUE}, capprops={"color": BLUE})
    ax.set(title="Duration by rider and bike type (box = middle 50%, outliers hidden)", ylabel="Minutes",
           ylim=(0, lim["box"]))
    fig.suptitle(tag, x=0.01, ha="left", fontsize=9, color="#52514e")
    fig.tight_layout(); fig.savefig(out / "2_duration_boxplot.png", bbox_inches="tight"); plt.close(fig)


# =============================================================================
# 4. Main loop
# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, default=HERE / "data_raw", help="folder with YYYYMM-citibike-tripdata.zip files or YYYYMM/ folders of CSVs")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "EDA_result", help="output folder")
    ap.add_argument("--only", nargs="*", default=None, help="quarters to run, e.g. 2025-Q1 2026-Q4")
    args = ap.parse_args()

    files = find_month_files(args.raw)
    if not files:
        raise SystemExit(f"No YYYYMM-citibike-tripdata.zip files or YYYYMM/ CSV folders in {args.raw}")
    all_quarters = sorted({month_to_quarter(m) for m in files})
    if args.only:
        wanted = set()
        for s in args.only:
            m = re.fullmatch(r"(\d{4})-?[Qq](\d)", s)
            if not m:
                raise SystemExit(f"--only expects e.g. 2025-Q1, got {s!r}")
            wanted.add((int(m.group(1)), int(m.group(2))))
        quarters = [yq for yq in all_quarters if yq in wanted]
    else:
        quarters = all_quarters
    if not quarters:
        raise SystemExit("None of the requested quarters has data files.")

    # Months to read: those of each quarter, plus the month after it (it holds the
    # trips that started in the last minutes of the quarter).
    months = sorted(files)
    to_read = set()
    for y, q in quarters:
        qm = quarter_months(y, q)
        to_read.update(m for m in qm if m in files)
        later = [m for m in months if m > qm[-1]]
        if later:
            to_read.add(later[0])
    to_read = sorted(to_read)
    present = {yq: [m for m in quarter_months(*yq) if m in files] for yq in quarters}
    print(f"Data folder: {args.raw}")
    print(f"Quarters: {', '.join(quarter_label(*yq) + (' (PARTIAL)' if len(present[yq]) < 3 else '') for yq in quarters)}")
    print(f"Reading {len(to_read)} monthly files, one at a time.\n")

    args.out.mkdir(parents=True, exist_ok=True)
    pending: dict[tuple[int, int], dict] = {yq: {"trips": [], "pairs": []} for yq in quarters}
    keys, plots, log = {}, {}, {"dropped_trips_outside_selected_quarters": {}}
    t0 = time.time()

    def finish(yq):
        name = quarter_label(*yq)
        chunks = pending.pop(yq)
        if not chunks["trips"]:
            print(f"  {name}: no trips, skipped"); return
        df = concat_chunks(chunks["trips"])
        pairs = pd.concat(chunks["pairs"], ignore_index=True)
        del chunks
        k, p = analyse_quarter(df, pairs, *yq, present[yq], args.out / name)
        keys[yq], plots[yq] = k, p
        print(f"  -> {name} analysed: {k['trips']:,} trips ({time.time() - t0:,.0f} s)")

    for month in to_read:
        print(f"read {month} ...", end=" ", flush=True)
        raw = read_month(files[month])
        yr, qt = raw["started_at"].dt.year, raw["started_at"].dt.quarter
        print(f"{len(raw):,} trips")
        for (y, q), idx in raw.groupby([yr.to_numpy(), qt.to_numpy()]).groups.items():
            if (y, q) in pending:
                sub_raw = raw.loc[idx]
                t_sub, p_sub = compact(sub_raw, month)
                pending[(y, q)]["trips"].append(t_sub)
                pending[(y, q)]["pairs"].append(p_sub)
            else:
                key = f"{y}-Q{q} (from file {month})"
                log["dropped_trips_outside_selected_quarters"][key] = int(len(idx))
        del raw
        # A quarter is complete once a later month has been read (or no later month exists).
        for yq in [yq for yq in list(pending) if quarter_months(*yq)[-1] < month]:
            finish(yq)
    for yq in list(pending):
        finish(yq)

    if not plots:
        raise SystemExit("No quarter had trips.")
    print("\nDrawing charts with shared axes ...")
    lim = shared_limits(plots)
    dep_bins = np.linspace(0, lim["dep_max"], 61)
    lim["dep_hist"] = max(np.histogram(p["dep"].values, bins=dep_bins)[0].max() for p in plots.values()) * 1.05
    for yq, p in plots.items():
        draw_quarter(quarter_label(*yq), p, lim, args.out / quarter_label(*yq), len(present[yq]) < 3)

    table = pd.DataFrame([keys[yq] for yq in sorted(keys)]).set_index("quarter")
    table.T.to_csv(args.out / "all_quarters.csv")
    log["runtime_s"] = round(time.time() - t0, 1)
    log["raw_folder"] = str(args.raw)
    (args.out / "run_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"Done in {log['runtime_s']:,.0f} s. Results in {args.out}")


if __name__ == "__main__":
    main()
