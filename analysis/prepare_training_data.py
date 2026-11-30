"""Build the labelled training table for the Citi Bike high-imbalance project.

ONE self-contained file: it needs no other code (no citibike_pipeline folder, no zip).
It lives in analysis/; it reads `data_raw/` and writes `data_processed/` in the project
folder (one level up). From the project folder run

    python analysis/prepare_training_data.py

In Colab:
    from google.colab import drive; drive.mount('/content/drive')
    %cd "/content/drive/MyDrive/Statistical Project/Code"
    !python analysis/prepare_training_data.py

If a run stopped after step 2, restart from step 3 (skips the ~35 min of steps 1-2):
    !python analysis/prepare_training_data.py --from-step 3

`data_raw/` holds one entry per month, either the original zip
(data_raw/202501-citibike-tripdata.zip) or an unzipped folder of CSVs (data_raw/202501/*.csv).

The 4 steps (rules agreed 2026-11-28, all in the CONFIG section below):
  1. Clean trips, one month at a time: drop duplicate ride_id, unreadable times,
     trips < 1 min or > 24 h. A trip with no end station still counts as a departure.
  2. Station x hour table: departures and arrivals per station per hour, zero-filled.
     Stations that opened later start later; closed periods (>= 7 zero-trip days)
     are marked in_service = 0.
  3. Label + predictors: high_imbalance = 1 if |net_flow| >= max(3, the station's 95th
     percentile on TRAIN); lags, rolling means, weekday-hour history; train/val/test split.
  4. Checks: 8 integrity checks + baseline numbers on validation (test is not scored).

Window 1 Jan 2025 - 31 Oct 2026: train = Jan 2025 - Aug 2026, validation = Sep 2026,
test = Oct 2026.

Output (in the project folder): data_processed/
    model_table.parquet      ~36M rows; for modelling use rows where use_row == True
    station_hour.parquet     the zero-filled station x hour counts (step 2)
    stations.parquet         one row per station, with keep/drop reason
    label_thresholds.parquet the per-station cut-off fitted on train
    feature_spec.json        target, predictor names, split dates, row counts
    qa_report.json           the 8 checks + baselines
    cleaning_log.json, station_hour_log.json

Time: about 45-60 min in Colab. Memory: about 9-10 GB at the peak.
Cleaned trips (~3 GB) go to a local temp folder, not Drive, and are deleted at the end.
Requires: pandas, numpy, pyarrow (all pre-installed in Colab).
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

HERE = Path(__file__).resolve().parents[1]   # the project folder (this file is in analysis/)

# Folders, set in main(): raw input, temporary files, final output
DATA_RAW = HERE / "data_raw"
DATA_INTERIM = HERE / "data_interim"
DATA_PROCESSED = HERE / "data_processed"


# =============================================================================
# CONFIG: every rule that changes the data lives here
# =============================================================================
@dataclass(frozen=True)
class PipelineConfig:
    # Study window: Jan 2025 - Oct 2026, 22 monthly files, 16,056 hours.
    # Times are local New York clock time. Daylight-saving changes (9 Mar 2025,
    # 2 Nov 2025, 8 Mar 2026) are kept as ordinary clock hours (3 of 16,056 hours).
    months: tuple = tuple(p.strftime("%Y%m") for p in pd.period_range("2025-01", "2026-10", freq="M"))
    window_start: pd.Timestamp = pd.Timestamp("2025-01-01 00:00")
    window_end: pd.Timestamp = pd.Timestamp("2026-10-31 23:00")   # last hour, inclusive

    # Split: train = Jan 2025 - Aug 2026, validation = Sep 2026, test = Oct 2026
    val_start: pd.Timestamp = pd.Timestamp("2026-09-01 00:00")
    test_start: pd.Timestamp = pd.Timestamp("2026-10-01 00:00")

    # Trip cleaning
    min_duration_s: int = 60            # < 60 s = false start / re-dock
    max_duration_s: int = 24 * 3600     # > 24 h = lost / not returned

    # Station eligibility (decided on the TRAIN period only). A station is kept if it
    # started >= min_history_days before validation, has trips in the last edge_days
    # of training, and averages >= min_trips_per_day trips per in-service day.
    # Days inside >= closure_days zero-trip days in a row are marked in_service = 0.
    edge_days: int = 56
    min_history_days: int = 56
    closure_days: int = 7
    min_trips_per_day: float = 1.0

    # Label: |net_flow| >= max(label_abs_floor, label_quantile of station's train |net_flow|)
    label_quantile: float = 0.95
    label_abs_floor: float = 3.0

    # Predictors
    lags_hours: tuple = (1, 2, 3, 24, 168)
    rolling_windows_hours: tuple = (3, 24)

    @property
    def hours(self) -> pd.DatetimeIndex:
        return pd.date_range(self.window_start, self.window_end, freq="h")


CONFIG = PipelineConfig()
TARGETS = ("arrivals", "departures", "net_flow")


# =============================================================================
# STEP 1: clean trips, one month at a time
# =============================================================================
DTYPES = {
    "ride_id": "string", "rideable_type": "category", "member_casual": "category",
    "start_station_name": "string", "start_station_id": "string",
    "end_station_name": "string", "end_station_id": "string",
    "start_lat": "float64", "start_lng": "float64", "end_lat": "float64", "end_lng": "float64",
    "started_at": "string", "ended_at": "string",
}
OUT_COLS = ["ride_id", "rideable_type", "member_casual", "started_at", "ended_at",
            "duration_s", "start_station_id", "end_station_id"]


def month_source(month: str) -> Path:
    folder = DATA_RAW / month
    if folder.is_dir() and any(folder.glob("*.csv")):
        return folder
    zp = DATA_RAW / f"{month}-citibike-tripdata.zip"
    if zp.exists():
        return zp
    raise FileNotFoundError(f"No data for {month}: expected {zp} or {folder}/*.csv")


def read_month(src: Path) -> pd.DataFrame:
    """All CSV parts of one month in one table."""
    parts = []
    if src.is_dir():
        for csv in sorted(src.glob("*.csv")):
            parts.append(pd.read_csv(csv, dtype=DTYPES, engine="pyarrow"))
    else:
        with zipfile.ZipFile(src) as z:
            names = sorted(n for n in z.namelist()
                           if n.lower().endswith(".csv") and not n.startswith("__MACOSX"))
            for name in names:
                with z.open(name) as f:
                    parts.append(pd.read_csv(f, dtype=DTYPES, engine="pyarrow"))
    return pd.concat(parts, ignore_index=True)


def _blank_to_na(s: pd.Series) -> pd.Series:
    s = s.str.strip()
    return s.mask(s == "")


def clean_month(df: pd.DataFrame, seen_ids: np.ndarray, cfg: PipelineConfig):
    """Clean one month. `seen_ids` = fingerprints of the ride_ids kept from the previous
    month (a trip crossing midnight at a month end can appear in both files).
    Returns (clean trips, log dict, this month's kept fingerprints)."""
    log = {"rows_read": int(len(df))}

    # 1.1 duplicate ride_id, within this month and against the previous month
    h = pd.util.hash_array(df["ride_id"].fillna("<NA>").to_numpy(dtype=object))
    dup = pd.Series(h).duplicated().to_numpy() | np.isin(h, seen_ids)
    log["dropped_duplicate_ride_id"] = int(dup.sum())
    df, h = df.loc[~dup].copy(), h[~dup]

    # 1.2 text -> real date-times; drop unreadable ones
    for c in ("started_at", "ended_at"):
        df[c] = pd.to_datetime(df[c], format="ISO8601", errors="coerce")
    bad = (df["started_at"].isna() | df["ended_at"].isna()).to_numpy()
    log["dropped_unparseable_time"] = int(bad.sum())
    df, h = df.loc[~bad], h[~bad]

    # 1.3 durations: negative, < 1 min, > 24 h
    dur = (df["ended_at"] - df["started_at"]).dt.total_seconds()
    neg, short, long_ = dur < 0, (dur >= 0) & (dur < cfg.min_duration_s), dur > cfg.max_duration_s
    log["dropped_negative_duration"] = int(neg.sum())
    log["dropped_short_duration"] = int(short.sum())
    log["dropped_long_duration"] = int(long_.sum())
    keep = ~(neg | short | long_).to_numpy()
    df, h = df.loc[keep].copy(), h[keep]
    df["duration_s"] = dur[keep].astype("float32")

    # 1.4 missing stations: keep the trip, leave the missing end empty; drop if both missing
    for end in ("start", "end"):
        df[f"{end}_station_id"] = _blank_to_na(df[f"{end}_station_id"])
        log[f"missing_{end}_station_id"] = int(df[f"{end}_station_id"].isna().sum())
    both = (df["start_station_id"].isna() & df["end_station_id"].isna()).to_numpy()
    log["dropped_both_stations_missing"] = int(both.sum())
    df, h = df.loc[~both], h[~both]
    log["rows_kept"] = int(len(df))
    return df, log, h


def step1_clean(cfg: PipelineConfig = CONFIG) -> None:
    out_dir = DATA_INTERIM / "trips_clean"
    out_dir.mkdir(parents=True, exist_ok=True)
    log: dict = {"per_month": {}}
    seen = np.array([], dtype="uint64")
    name_parts = []

    for m in cfg.months:
        src = month_source(m)
        print(f"[clean] {m}: reading {src.name}", flush=True)
        df = read_month(src)
        df, mlog, seen = clean_month(df, seen, cfg)
        mlog["trips_starting_outside_file_month"] = int((df["started_at"].dt.strftime("%Y%m") != m).sum())
        log["per_month"][m] = mlog
        print(f"[clean] {m}: kept {mlog['rows_kept']:,} of {mlog['rows_read']:,} "
              f"(duplicates {mlog['dropped_duplicate_ride_id']:,})", flush=True)

        # station ID -> name / coordinates (from both trip ends)
        for end in ("start", "end"):
            e = df[[f"{end}_station_id", f"{end}_station_name", f"{end}_lat", f"{end}_lng"]]
            e.columns = ["station_id", "station_name", "lat", "lng"]
            name_parts.append(e.dropna(subset=["station_id"])
                              .groupby(["station_id", "station_name"], observed=True)
                              .agg(n=("lat", "size"), lat=("lat", "median"), lng=("lng", "median"),
                                   lat_min=("lat", "min"), lat_max=("lat", "max"))
                              .reset_index())
        slim = df[OUT_COLS].copy()
        for c in ("start_station_id", "end_station_id"):
            slim[c] = slim[c].astype("category")
        slim.to_parquet(out_dir / f"{m}.parquet", index=False)
        del df, slim

    keys = next(iter(log["per_month"].values())).keys()
    log["totals"] = {k: int(sum(v[k] for v in log["per_month"].values())) for k in keys}

    # station names: usage-weighted coordinates across months
    names = pd.concat(name_parts, ignore_index=True)
    names["wlat"], names["wlng"] = names["lat"] * names["n"], names["lng"] * names["n"]
    names = (names.groupby(["station_id", "station_name"], observed=True)
             .agg(n=("n", "sum"), wlat=("wlat", "sum"), wlng=("wlng", "sum"),
                  lat_min=("lat_min", "min"), lat_max=("lat_max", "max"))
             .reset_index())
    names["lat"], names["lng"] = names["wlat"] / names["n"], names["wlng"] / names["n"]
    names = names.drop(columns=["wlat", "wlng"])
    names.to_parquet(DATA_INTERIM / "station_names.parquet", index=False)
    n_names = names.groupby("station_id").size()
    log["station_ids_seen"] = int(n_names.size)
    log["station_ids_with_multiple_names"] = int((n_names > 1).sum())

    (DATA_INTERIM / "cleaning_log.json").write_text(json.dumps(log, indent=2))
    print("[clean] totals:", json.dumps(log["totals"], indent=2))


# =============================================================================
# STEP 2: station x hour table (counts, station rules, zero-filled grid)
# =============================================================================
def hourly_counts(trips: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """departures at floor(started_at), arrivals at floor(ended_at); only hours in the window."""
    out = []
    for end, time_col, name in (("start", "started_at", "departures"),
                                ("end", "ended_at", "arrivals")):
        sid = f"{end}_station_id"
        t = trips.loc[trips[sid].notna(), [sid, time_col]]
        ts = t[time_col].dt.floor("h")
        inside = (ts >= cfg.window_start) & (ts <= cfg.window_end)
        c = (pd.DataFrame({"station_id": t.loc[inside, sid].astype(str), "ts": ts[inside]})
             .groupby(["station_id", "ts"]).size().rename(name))
        out.append(c)
    return pd.concat(out, axis=1).fillna(0).astype("int32").reset_index()


def counts_all_months(cfg: PipelineConfig) -> pd.DataFrame:
    """Counts month by month, then added up (a trip filed in the 'wrong' month still
    lands in its own hour)."""
    parts = []
    for m in cfg.months:
        trips = pd.read_parquet(DATA_INTERIM / "trips_clean" / f"{m}.parquet",
                                columns=["started_at", "ended_at", "start_station_id", "end_station_id"])
        parts.append(hourly_counts(trips, cfg))
        print(f"[station_hour] counted {m}", flush=True)
    c = pd.concat(parts, ignore_index=True)
    return c.groupby(["station_id", "ts"], as_index=False)[["departures", "arrivals"]].sum()


def closure_mask(active: np.ndarray, closure_days: int) -> np.ndarray:
    """True for days inside a run of >= closure_days consecutive inactive days."""
    closed = np.zeros_like(active, dtype=bool)
    for i, row in enumerate(active):
        run_start = None
        for j, a in enumerate(np.append(row, True)):
            if not a and run_start is None:
                run_start = j
            elif a and run_start is not None:
                if j - run_start >= closure_days:
                    closed[i, run_start:j] = True
                run_start = None
    return closed


def daily_activity(counts: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """station x day table of trips (arrivals + departures)."""
    return (counts.assign(day=counts["ts"].dt.normalize(), trips=counts["departures"] + counts["arrivals"])
            .groupby(["station_id", "day"])["trips"].sum()
            .unstack(fill_value=0)
            .reindex(columns=days, fill_value=0))


def station_eligibility(counts: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Per-station numbers on the training period and the keep/drop decision."""
    train = counts[counts["ts"] < cfg.val_start]
    days = pd.date_range(cfg.window_start.normalize(),
                         (cfg.val_start - pd.Timedelta(hours=1)).normalize(), freq="D")
    daily = daily_activity(train, days)
    active = daily.to_numpy() > 0
    first_idx = active.argmax(axis=1)                       # first active day
    after_start = np.arange(len(days))[None, :] >= first_idx[:, None]
    closed = closure_mask(active, cfg.closure_days) & after_start
    in_service_days = (after_start & ~closed).sum(axis=1)

    diag = pd.DataFrame(index=daily.index)
    diag["first_active_day"] = days[first_idx]
    diag["last_active_day"] = [days[len(r) - 1 - r[::-1].argmax()] for r in active]
    diag["train_span_days"] = len(days) - first_idx
    diag["train_active_days"] = active.sum(axis=1)
    diag["train_closed_days"] = closed.sum(axis=1)
    diag["train_trips"] = daily.sum(axis=1).to_numpy()
    diag["train_trips_per_day"] = diag["train_trips"] / np.maximum(in_service_days, 1)
    diag["active_last_weeks"] = active[:, -cfg.edge_days:].any(1)

    reasons = pd.Series("", index=diag.index)
    reasons[diag["train_span_days"] < cfg.min_history_days] += "too_new;"
    reasons[~diag["active_last_weeks"]] += "no_trips_end_of_train;"
    reasons[diag["train_trips_per_day"] < cfg.min_trips_per_day] += "too_quiet;"
    diag["exclude_reason"] = reasons.str.rstrip(";")
    diag["eligible"] = diag["exclude_reason"] == ""
    return diag


def build_grid(counts: pd.DataFrame, starts: pd.Series, cfg: PipelineConfig) -> pd.DataFrame:
    """Zero-filled grid: one row per kept station per hour, from its first active day to
    the window end. `starts` = first timestamp per kept station (index = station_id)."""
    hours = cfg.hours
    H = len(hours)
    starts = starts.sort_index()
    stations = starts.index.to_numpy()
    first = hours.get_indexer(starts.to_numpy())             # first hour per station
    assert (first >= 0).all()
    n_rows = H - first
    offset = np.concatenate([[0], np.cumsum(n_rows)[:-1]])  # first row of each station

    st_code = np.repeat(np.arange(len(stations)), n_rows)
    hour_idx = np.concatenate([np.arange(f, H) for f in first])

    dep = np.zeros(len(st_code), dtype="int16")
    arr = np.zeros(len(st_code), dtype="int16")
    c = counts[counts["station_id"].isin(stations)]
    c_code = pd.Index(stations).get_indexer(c["station_id"])
    c_hour = hours.get_indexer(c["ts"])
    row = offset[c_code] + (c_hour - first[c_code])
    ok = c_hour >= first[c_code]
    dep[row[ok]] = c["departures"].to_numpy()[ok]
    arr[row[ok]] = c["arrivals"].to_numpy()[ok]

    grid = pd.DataFrame({
        "station_id": pd.Categorical.from_codes(st_code, categories=stations),
        "ts": hours[hour_idx],
        "departures": dep, "arrivals": arr,
    })
    grid["net_flow"] = (grid["arrivals"] - grid["departures"]).astype("int16")

    # in_service = 0 on days inside a closure (>= closure_days zero-trip days in a row)
    days = pd.date_range(cfg.window_start.normalize(), cfg.window_end.normalize(), freq="D")
    daily = daily_activity(c, days).reindex(stations, fill_value=0)
    active = daily.to_numpy() > 0
    first_day = days.get_indexer(starts.dt.normalize().to_numpy())
    after_start = np.arange(len(days))[None, :] >= first_day[:, None]
    closed = closure_mask(active, cfg.closure_days) & after_start
    day_idx = days.get_indexer(grid["ts"].dt.normalize())
    grid["in_service"] = (~closed[st_code, day_idx]).astype("int8")
    return grid


def step2_station_hour(cfg: PipelineConfig = CONFIG) -> None:
    counts = counts_all_months(cfg)
    diag = station_eligibility(counts, cfg)

    # most-used name and coordinates per station
    names_path = DATA_INTERIM / "station_names.parquet"
    if names_path.exists():
        names = pd.read_parquet(names_path).sort_values("n", ascending=False)
        top = names.drop_duplicates("station_id").set_index("station_id")
        n_names = names.groupby("station_id").size().rename("n_names")
        diag = diag.join(top[["station_name", "lat", "lng"]]).join(n_names)

    stations_seen = set(counts["station_id"])
    no_train = sorted(stations_seen - set(diag.index))      # appear only in val/test
    diag = pd.concat([diag, pd.DataFrame(
        {"eligible": False, "exclude_reason": "no_train_activity"},
        index=pd.Index(no_train, name="station_id"))])
    diag.index.name = "station_id"
    diag.reset_index().to_parquet(DATA_PROCESSED / "stations.parquet", index=False)

    starts = diag.loc[diag["eligible"], "first_active_day"].astype("datetime64[ns]")
    grid = build_grid(counts, starts, cfg)
    grid.to_parquet(DATA_PROCESSED / "station_hour.parquet", index=False)

    eligible = starts.index
    in_grid = counts["station_id"].isin(eligible)
    log = {
        "stations_seen_in_window": len(stations_seen),
        "stations_eligible": int(len(eligible)),
        "stations_starting_after_window_start": int((starts > cfg.window_start).sum()),
        "exclusion_reasons": diag.loc[~diag["eligible"], "exclude_reason"].value_counts().to_dict(),
        "hours_in_window": len(cfg.hours),
        "grid_rows": int(len(grid)),
        "grid_zero_trip_share": float(((grid["departures"] == 0) & (grid["arrivals"] == 0)).mean()),
        "grid_rows_not_in_service": int((grid["in_service"] == 0).sum()),
        "stations_with_a_closure": int(grid.loc[grid["in_service"] == 0, "station_id"].nunique()),
        "departures_in_window_all_stations": int(counts["departures"].sum()),
        "arrivals_in_window_all_stations": int(counts["arrivals"].sum()),
        "departures_kept_share": float(counts.loc[in_grid, "departures"].sum() / counts["departures"].sum()),
        "arrivals_kept_share": float(counts.loc[in_grid, "arrivals"].sum() / counts["arrivals"].sum()),
    }
    (DATA_INTERIM / "station_hour_log.json").write_text(json.dumps(log, indent=2, default=str))
    print("[station_hour]", json.dumps(log, indent=2, default=str))


# =============================================================================
# STEP 3: label + predictors + split
#   Leakage rules: every predictor for hour t uses only hours <= t-1; the weekday-hour
#   history uses only earlier weeks; label cut-offs come from TRAIN rows only.
# =============================================================================
def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    ts = df["ts"]
    df["hour"] = ts.dt.hour.astype("int8")
    df["dow"] = ts.dt.dayofweek.astype("int8")  # 0 = Monday
    df["is_weekend"] = (df["dow"] >= 5).astype("int8")
    df["how"] = (df["dow"].astype("int16") * 24 + df["hour"]).astype("int16")  # hour of week
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype("float32")
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype("float32")
    hol = USFederalHolidayCalendar().holidays(ts.min(), ts.max())
    df["is_us_federal_holiday"] = ts.dt.normalize().isin(hol).astype("int8")
    return df


def _position_in_station(df: pd.DataFrame) -> np.ndarray:
    """0, 1, 2, ... within each station (rows sorted by station, then hour)."""
    return df.groupby("station_id", observed=True, sort=False).cumcount().to_numpy()


def add_lags(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Each station's rows are consecutive hours, so k rows up = k hours ago.
    Values that would come from another station (or before its first row) are NaN."""
    pos = _position_in_station(df)
    for col in TARGETS:
        v = df[col].to_numpy(dtype="float64")
        for k in cfg.lags_hours:
            lag = np.full(len(v), np.nan, dtype="float32")
            lag[k:] = v[:-k]
            lag[pos < k] = np.nan
            df[f"{col}_lag{k}"] = lag
        # mean of the previous w hours = (C[t] - C[t-w]) / w, with C = running sum
        c = np.concatenate([[0.0], np.cumsum(v)])           # c[i] = sum of v[:i]
        idx = np.arange(len(v))
        for w in cfg.rolling_windows_hours:
            m = np.full(len(v), np.nan, dtype="float32")
            ok = pos >= w
            m[ok] = ((c[idx[ok]] - c[idx[ok] - w]) / w).astype("float32")
            df[f"{col}_roll{w}_mean"] = m
    # total activity in the previous 24 h (how busy the station is)
    df["activity_roll24_sum"] = (
        (df["arrivals_roll24_mean"] + df["departures_roll24_mean"]) * 24).astype("float32")
    return df


def add_expanding_dowhour_means(df: pd.DataFrame) -> pd.DataFrame:
    """Average of the same station x weekday x hour over strictly earlier weeks."""
    g = df.groupby(["station_id", "how"], observed=True, sort=False)
    n_prev = g.cumcount()
    for col in TARGETS:
        prev_sum = g[col].cumsum() - df[col]
        df[f"hist_{col}_dowhour_mean"] = (prev_sum / n_prev.replace(0, np.nan)).astype("float32")
    df["hist_dowhour_n_weeks"] = n_prev.astype("int16")
    return df


def add_split(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    ts = df["ts"]
    split = np.where(ts >= cfg.test_start, "test", np.where(ts >= cfg.val_start, "val", "train"))
    df["split"] = pd.Categorical(split, categories=["train", "val", "test"])
    # full history once the station has 168 earlier hours in the grid
    df["has_full_history"] = _position_in_station(df) >= max(cfg.lags_hours)
    df["use_row"] = df["has_full_history"] & (df["in_service"] == 1)
    # week index counted back from the test start (-1 = the week right before test)
    df["week_rel_test"] = np.floor((ts - cfg.test_start) / pd.Timedelta(days=7)).astype("int16")
    return df


def fit_label_thresholds(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.Series, float]:
    """Per-station cut-off from TRAIN rows that are in service."""
    train = df.loc[(df["split"] == "train") & (df["in_service"] == 1), ["station_id", "net_flow"]]
    absnet = train["net_flow"].abs()
    q_station = absnet.groupby(train["station_id"], observed=True).quantile(cfg.label_quantile)
    thr_station = np.maximum(q_station, cfg.label_abs_floor).rename("label_threshold")
    thr_global = max(float(absnet.quantile(cfg.label_quantile)), cfg.label_abs_floor)
    return thr_station, thr_global


def add_labels(df: pd.DataFrame, thr_station: pd.Series, thr_global: float) -> pd.DataFrame:
    thr = df["station_id"].map(thr_station).astype("float32")
    absnet = df["net_flow"].abs()
    df["label_threshold"] = thr
    df["high_imbalance"] = (absnet >= thr).astype("int8")
    df["high_imbalance_global"] = (absnet >= thr_global).astype("int8")
    # +1 station gains bikes, -1 loses bikes, 0 not flagged
    df["imbalance_direction"] = (np.sign(df["net_flow"]) * df["high_imbalance"]).astype("int8")
    return df


FEATURE_GROUPS = {
    "calendar": ["hour", "dow", "is_weekend", "hour_sin", "hour_cos"],
    "calendar_optional": ["is_us_federal_holiday"],
    "lags": [f"{c}_lag{k}" for c in TARGETS for k in CONFIG.lags_hours],
    "rolling": [f"{c}_roll{w}_mean" for c in TARGETS for w in CONFIG.rolling_windows_hours]
               + ["activity_roll24_sum"],
    "history": [f"hist_{c}_dowhour_mean" for c in TARGETS] + ["hist_dowhour_n_weeks"],
}


def write_parquet_chunked(df: pd.DataFrame, path, chunk_rows: int = 2_000_000) -> None:
    """Write in slices so memory never holds a second full copy of the table."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    schema = pa.Schema.from_pandas(df.iloc[:0], preserve_index=False)
    with pq.ParquetWriter(path, schema) as w:
        for i in range(0, len(df), chunk_rows):
            w.write_table(pa.Table.from_pandas(df.iloc[i:i + chunk_rows], schema=schema,
                                               preserve_index=False))


def step3_label_predictors(cfg: PipelineConfig = CONFIG) -> None:
    grid = pd.read_parquet(DATA_PROCESSED / "station_hour.parquet")
    df = grid.sort_values(["station_id", "ts"], kind="stable").reset_index(drop=True)
    del grid
    df[list(TARGETS)] = df[list(TARGETS)].astype("int32")  # avoid int16 overflow in sums
    g = df.groupby("station_id", observed=True)["ts"]
    span = ((g.max() - g.min()) / pd.Timedelta(hours=1) + 1).astype(int)
    assert (g.size() == span).all() and (g.max() == cfg.window_end).all(), "grid is not complete"

    df = add_calendar(df)
    df = add_lags(df, cfg)
    df = add_expanding_dowhour_means(df)
    df = add_split(df, cfg)
    thr_station, thr_global = fit_label_thresholds(df, cfg)
    df = add_labels(df, thr_station, thr_global)

    write_parquet_chunked(df, DATA_PROCESSED / "model_table.parquet")
    thr_station.reset_index().to_parquet(DATA_PROCESSED / "label_thresholds.parquet", index=False)

    usable = df.loc[df["use_row"], ["split", "high_imbalance", "high_imbalance_global"]]
    del df
    spec = {
        "target_regression": "net_flow",
        "target_classification": "high_imbalance",
        "id_columns": ["station_id", "ts"],
        "split_column": "split",
        "use_rows": "use_row == True  (has_full_history & in_service)",
        "feature_groups": FEATURE_GROUPS,
        "baseline_columns": {
            "same_hour_last_week": "net_flow_lag168",
            "station_dow_hour_mean_expanding": "hist_net_flow_dowhour_mean",
            "station_dow_hour_mean_train_fixed": "see dowhour_mean() in prepare_training_data.py",
        },
        "label_rule": {
            "station": f"|net_flow| >= max({cfg.label_abs_floor}, q{cfg.label_quantile} of station train |net_flow|)",
            "global_threshold": thr_global,
            "fitted_on": "split == 'train'",
        },
        "split_boundaries": {
            "train": [str(cfg.window_start), str(cfg.val_start - pd.Timedelta(hours=1))],
            "val": [str(cfg.val_start), str(cfg.test_start - pd.Timedelta(hours=1))],
            "test": [str(cfg.test_start), str(cfg.window_end)],
        },
        "rows": {s: int(n) for s, n in usable["split"].value_counts().sort_index().items()},
        "positive_rate_high_imbalance": {
            s: float(v) for s, v in usable.groupby("split", observed=True)["high_imbalance"].mean().items()},
        "positive_rate_high_imbalance_global": {
            s: float(v) for s, v in usable.groupby("split", observed=True)["high_imbalance_global"].mean().items()},
    }
    (DATA_PROCESSED / "feature_spec.json").write_text(json.dumps(spec, indent=2))
    print("[features]", json.dumps({k: spec[k] for k in ("rows", "positive_rate_high_imbalance",
                                                         "positive_rate_high_imbalance_global")}, indent=2))


# =============================================================================
# STEP 4: checks + baseline numbers on VALIDATION (test is not scored here)
# =============================================================================
def same_hour_last_week(df: pd.DataFrame) -> pd.Series:
    return df["net_flow_lag168"]


def dowhour_mean(fit_df: pd.DataFrame, apply_df: pd.DataFrame, target: str = "net_flow") -> pd.Series:
    """Station x weekday x hour mean fitted on fit_df (falls back to station mean, then 0)."""
    keys = ["station_id", "dow", "hour"]
    m = fit_df.groupby(keys, observed=True)[target].mean().rename("_m")
    s = fit_df.groupby("station_id", observed=True)[target].mean().rename("_s")
    out = apply_df[keys].join(m, on=keys).join(s, on="station_id")
    return out["_m"].fillna(out["_s"]).fillna(0.0).rename(f"pred_{target}")


def regression_metrics(y: pd.Series, pred: pd.Series) -> dict:
    err = np.asarray(pred, float) - np.asarray(y, float)
    ok = ~np.isnan(err)
    return {"mae": float(np.abs(err[ok]).mean()),
            "rmse": float(np.sqrt((err[ok] ** 2).mean())),
            "n": int(ok.sum())}


def flag_metrics(y_flag: pd.Series, pred_flag: pd.Series) -> dict:
    y = np.asarray(y_flag).astype(bool)
    p = np.asarray(pred_flag).astype(bool)
    tp = int((y & p).sum())
    return {"precision": tp / p.sum() if p.sum() else float("nan"),
            "recall": tp / y.sum() if y.sum() else float("nan"),
            "n_flagged": int(p.sum()), "n_events": int(y.sum())}


def step4_checks(cfg: PipelineConfig = CONFIG) -> None:
    cols = ["station_id", "ts", "departures", "arrivals", "net_flow", "in_service", "dow", "hour",
            "split", "has_full_history", "use_row", "label_threshold", "high_imbalance",
            "hist_net_flow_dowhour_mean"] + [f"net_flow_lag{k}" for k in cfg.lags_hours]
    df = pd.read_parquet(DATA_PROCESSED / "model_table.parquet", columns=cols)
    checks: dict = {}

    # 1-4. keys, grid completeness, net flow identity, no negative counts
    checks["unique_station_hour"] = bool(not df.duplicated(["station_id", "ts"]).any())
    n_st = df["station_id"].nunique()
    g = df.groupby("station_id", observed=True)["ts"]
    span = ((g.max() - g.min()) / pd.Timedelta(hours=1) + 1).astype(int)
    checks["grid_complete"] = bool((g.size() == span).all() and (g.max() == cfg.window_end).all())
    checks["net_flow_identity"] = bool((df["net_flow"] == df["arrivals"] - df["departures"]).all())
    checks["no_negative_counts"] = bool((df[["arrivals", "departures"]] >= 0).all().all())

    # 5. lag spot check: value at t-k must equal lag_k at t
    key = df.set_index(["station_id", "ts"])["net_flow"]
    sample = df[df["has_full_history"]].sample(2000, random_state=0)
    ok = True
    for k in cfg.lags_hours:
        prev = key.reindex(list(zip(sample["station_id"], sample["ts"] - pd.Timedelta(hours=k)))).to_numpy()
        ok &= np.allclose(prev, sample[f"net_flow_lag{k}"].to_numpy())
    checks["lags_match_shifted_values"] = bool(ok)

    # 6. weekday-hour history uses only earlier weeks of that station
    first_ts = g.min()
    ok = True
    for _, r in sample.head(200).iterrows():
        past = [r["ts"] - pd.Timedelta(days=7 * w) for w in range(1, len(cfg.hours) // 168 + 2)]
        past = [t for t in past if t >= first_ts[r["station_id"]]]
        vals = key.reindex([(r["station_id"], t) for t in past]).to_numpy()
        expect = vals.mean() if len(vals) else np.nan
        ok &= bool(np.isclose(expect, r["hist_net_flow_dowhour_mean"], equal_nan=True))
    checks["hist_mean_uses_only_past_weeks"] = bool(ok)
    del key

    # 7. label cut-offs reproduce from train rows only
    trm = (df["split"] == "train") & (df["in_service"] == 1)
    q = df.loc[trm, "net_flow"].abs().groupby(df.loc[trm, "station_id"], observed=True).quantile(cfg.label_quantile)
    thr = np.maximum(q, cfg.label_abs_floor)
    stored = df.groupby("station_id", observed=True)["label_threshold"].first()
    checks["label_thresholds_from_train_only"] = bool(np.allclose(thr.sort_index(), stored.sort_index()))

    # 8. train < validation < test in time
    checks["split_order"] = bool(
        df.loc[df.split == "train", "ts"].max() < df.loc[df.split == "val", "ts"].min()
        and df.loc[df.split == "val", "ts"].max() < df.loc[df.split == "test", "ts"].min())

    desc = {
        "stations": int(n_st),
        "hours": len(cfg.hours),
        "rows_total": int(len(df)),
        "zero_trip_share": float(((df.arrivals == 0) & (df.departures == 0)).mean()),
        "rows_not_in_service": int((df.in_service == 0).sum()),
        "net_flow_quantiles": {str(k): float(v) for k, v in
                               df["net_flow"].quantile([0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).items()},
        "label_threshold_quantiles": {str(k): float(v) for k, v in
                                      stored.quantile([0, 0.25, 0.5, 0.75, 1]).items()},
    }
    use = df = df[df["use_row"]]
    desc["rows_usable_by_split"] = use["split"].value_counts().sort_index().to_dict()
    desc["high_imbalance_rate_by_split"] = use.groupby("split", observed=True)["high_imbalance"].mean().to_dict()

    # baselines on VALIDATION only
    val = use[use["split"] == "val"]
    train = use.loc[use["split"] == "train", ["station_id", "dow", "hour", "net_flow"]]
    preds = {
        "always_zero": pd.Series(0.0, index=val.index),
        "same_hour_last_week": same_hour_last_week(val),
        "dowhour_mean_expanding": val["hist_net_flow_dowhour_mean"],
        "dowhour_mean_train_fixed": dowhour_mean(train, val),
    }
    base = {}
    for name, p in preds.items():
        m = regression_metrics(val["net_flow"], p)
        m.update(flag_metrics(val["high_imbalance"], p.abs() >= val["label_threshold"]))
        base[name] = m

    report = {"checks": checks, "all_checks_pass": all(checks.values()),
              "descriptives": desc, "baselines_on_validation": base}
    for f in ("cleaning_log.json", "station_hour_log.json"):
        p = DATA_INTERIM / f
        if p.exists():
            report[f.replace(".json", "")] = json.loads(p.read_text())
    (DATA_PROCESSED / "qa_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({"checks": checks, "descriptives": desc, "baselines_on_validation": base},
                     indent=2, default=str))


# =============================================================================
# MAIN
# =============================================================================
def find_raw() -> Path:
    for cand in (HERE / "data_raw", HERE.parent / "data_raw"):
        if cand.is_dir() and (any(cand.glob("*-citibike-tripdata.zip")) or any(cand.glob("[0-9]" * 6))):
            return cand
    raise SystemExit("Cannot find data_raw/ (monthly zips or YYYYMM folders) in the project folder.")


def main() -> None:
    global DATA_RAW, DATA_INTERIM, DATA_PROCESSED
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-step", type=int, default=1, choices=[1, 2, 3, 4],
                    help="restart from this step (3 = label + predictors, reuses data_processed/station_hour.parquet)")
    args = ap.parse_args()

    DATA_RAW = find_raw()
    DATA_PROCESSED = HERE / "data_processed"
    DATA_INTERIM = Path(tempfile.mkdtemp(prefix="citibike_interim_"))   # local disk, not Drive
    cfg = CONFIG

    print(f"Raw data:  {DATA_RAW}")
    print(f"Output:    {DATA_PROCESSED}")
    print(f"Months:    {cfg.months[0]} .. {cfg.months[-1]} ({len(cfg.months)} files)")
    if args.from_step <= 2:
        missing = [m for m in cfg.months
                   if not ((DATA_RAW / m).is_dir() or (DATA_RAW / f"{m}-citibike-tripdata.zip").exists())]
        if missing:
            raise SystemExit(f"Missing months in {DATA_RAW}: {', '.join(missing)}")
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    steps = [("1/4 clean trips", step1_clean, "cleaning_log.json"),
             ("2/4 station x hour table", step2_station_hour, "station_hour_log.json"),
             ("3/4 label + predictors", step3_label_predictors, None),
             ("4/4 checks", step4_checks, None)]
    if args.from_step > 1:
        if args.from_step == 2:
            raise SystemExit("--from-step 2 needs the cleaned trips, which are deleted after each run; "
                             "run without --from-step instead.")
        need = DATA_PROCESSED / ("station_hour.parquet" if args.from_step == 3 else "model_table.parquet")
        if not need.exists():
            raise SystemExit(f"--from-step {args.from_step} needs {need}; run without --from-step first.")
        for _, _, log in steps:   # earlier logs go into the final QA report
            if log and (DATA_PROCESSED / log).exists():
                shutil.copy(DATA_PROCESSED / log, DATA_INTERIM / log)
        print(f"Resuming from step {args.from_step}")

    t0 = time.time()
    try:
        for i, (name, step, log) in enumerate(steps, start=1):
            if i < args.from_step:
                continue
            t = time.time()
            print(f"\n=== {name} ===", flush=True)
            step(cfg)
            if log:
                shutil.copy(DATA_INTERIM / log, DATA_PROCESSED / log)
            print(f"=== {name} done in {time.time() - t:,.0f} s ===", flush=True)
    finally:
        shutil.rmtree(DATA_INTERIM, ignore_errors=True)

    rep = json.loads((DATA_PROCESSED / "qa_report.json").read_text())
    print(f"\nDone in {(time.time() - t0) / 60:,.0f} min. All checks pass: {rep['all_checks_pass']}")
    print(f"Files in {DATA_PROCESSED}:")
    for p in sorted(DATA_PROCESSED.iterdir()):
        print(f"  {p.name:28s} {p.stat().st_size / 1e6:8.1f} MB")


if __name__ == "__main__":
    main()
