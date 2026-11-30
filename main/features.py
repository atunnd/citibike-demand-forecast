"""The model inputs.

The label is "big net flow in EITHER direction", but a straight-line model cannot turn
-9 and +9 into the same signal. So for every signed net-flow predictor we add its size
(absolute value), plus the station's label threshold: 9 extra columns, used by Lasso
and random forest in all three approaches.
"""
import numpy as np

from main.data import feature_names

THRESHOLD_COL = "label_threshold"
# hour and weekday become yes/no columns in Lasso; sin/cos and is_weekend are then redundant
NOT_IN_LASSO_NUMERIC = ("hour", "dow", "hour_sin", "hour_cos", "is_weekend")


def signed_columns():
    return [c for c in feature_names() if c.startswith(("net_flow_", "hist_net_flow"))]


def abs_columns():
    return [f"abs_{c}" for c in signed_columns()]


def add_abs_columns(df):
    """Add abs_<col> for every signed net-flow predictor (in place) and return df."""
    for c in signed_columns():
        df[f"abs_{c}"] = df[c].abs()
    return df


def rf_inputs():
    """41 random forest inputs: 32 predictors + 8 abs columns + label threshold."""
    return feature_names() + abs_columns() + [THRESHOLD_COL]


def lasso_numeric():
    return [c for c in feature_names() if c not in NOT_IN_LASSO_NUMERIC] + abs_columns() + [THRESHOLD_COL]


def lasso_columns():
    """67 Lasso inputs: standardised numbers + 24 hour and 7 weekday yes/no columns."""
    return lasso_numeric() + [f"hour_{h}" for h in range(24)] + [f"dow_{d}" for d in range(7)]


class LassoDesign:
    """Turns rows into the Lasso matrix. Means and sds come from the train rows only."""

    def __init__(self, train):
        self.numeric = lasso_numeric()
        self.columns = lasso_columns()
        self.mean = train[self.numeric].mean()
        self.sd = train[self.numeric].std().replace(0, 1)

    def __call__(self, df):
        n = len(self.numeric)
        x = np.zeros((len(df), len(self.columns)), dtype="float32")
        x[:, :n] = ((df[self.numeric] - self.mean) / self.sd).to_numpy("float32")
        rows = np.arange(len(df))
        x[rows, n + df["hour"].to_numpy()] = 1
        x[rows, n + 24 + df["dow"].to_numpy()] = 1
        return x
