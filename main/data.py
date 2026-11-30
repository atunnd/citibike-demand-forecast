"""Load the station-hour rows the models use."""
import json
import time
from functools import lru_cache

import pyarrow.dataset as ds

from main.config import FEATURE_SPEC, ID_COLS, LABEL, ROW_FILTER_COL, TABLE


@lru_cache(maxsize=1)
def feature_names():
    """The 32 predictors, read from the list prepare_training_data.py wrote."""
    spec = json.loads(FEATURE_SPEC.read_text())
    return [c for group in spec["feature_groups"].values() for c in group]


def read_rows(split, columns, extra_filter=None):
    """Usable rows (use_row == True) of one split, only the given columns, file order."""
    keep = (ds.field("split") == split) & (ds.field(ROW_FILTER_COL) == True)  # noqa: E712
    if extra_filter is not None:
        keep = keep & extra_filter
    table = ds.dataset(TABLE, format="parquet").to_table(columns=columns, filter=keep)
    # self_destruct frees the Arrow copy while converting, so memory does not double
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    return df


def load_split(name, extra_columns=(), columns=None):
    """All usable rows of 'train', 'val' or 'test', sorted by station and hour.

    Default columns: station_id, ts, the label and the 32 predictors, plus extra_columns.
    """
    t0 = time.time()
    if columns is None:
        columns = ID_COLS + [LABEL] + feature_names() + list(extra_columns)
    df = read_rows(name, columns)
    df = df.sort_values(["station_id", "ts"], kind="stable").reset_index(drop=True)
    gb = df.memory_usage(deep=True).sum() / 1e9
    print(f"{name:5s}: {len(df):>11,} rows, {df[LABEL].mean():.2%} positive, "
          f"{df['ts'].min()} .. {df['ts'].max()}, {gb:.1f} GB, {time.time() - t0:.0f} s")
    return df


def check(df, name):
    """Print the number of stations and any missing predictor values."""
    features = [c for c in feature_names() if c in df.columns]
    n_missing = int(df[features].isna().sum().sum())
    print(f"       {name}: {df['station_id'].nunique():,} stations, missing predictor values: {n_missing:,}")
    if n_missing:
        print("       columns with missing values:",
              df[features].isna().sum().loc[lambda s: s > 0].to_dict())


def load_all(extra_columns=()):
    """train, val, test (val and test first, train is the biggest)."""
    features = feature_names()
    print(f"{len(features)} predictors: {features}\n")
    val = load_split("val", extra_columns);   check(val, "val")
    test = load_split("test", extra_columns); check(test, "test")
    train = load_split("train", extra_columns); check(train, "train")
    return train, val, test
