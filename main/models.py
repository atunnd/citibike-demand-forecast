"""Baseline, Lasso logistic regression and random forest. Used by Approach 1 (all stations)
and by Approaches 2 and 3 (one model per cluster), so all approaches fit the same models."""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import average_precision_score

from main import config
from main.features import LassoDesign

LABEL = config.LABEL


# ---- baseline: historical rate per station x weekday x hour ----------------------------
BASELINE_KEYS = ["station_id", "dow", "hour"]


def fit_baseline(train):
    """For each station, weekday and hour: the share of train weeks with a high-imbalance hour."""
    rate = train.groupby(BASELINE_KEYS, observed=True)[LABEL].mean().rename("score")
    station_rate = train.groupby("station_id", observed=True)[LABEL].mean().rename("station_score")
    return rate, station_rate


def predict_baseline(df, rates):
    """Look up the learned rate; fall back to the station's overall rate, then 0."""
    rate, station_rate = rates
    out = df.join(rate, on=BASELINE_KEYS).join(station_rate, on="station_id")
    return out["score"].fillna(out["station_score"]).fillna(0.0).to_numpy()


# ---- Lasso: SGD with L1 penalty, all train rows in shuffled blocks ------------------
def tune_lasso(train, val, verbose=False):
    """Fit one Lasso per alpha on ALL train rows, keep the best val PR-AUC.

    Each pass shuffles all train rows and feeds them in blocks of 1M rows, so the full
    matrix is never in memory at once. Every row is used in every pass.
    Returns a dict: model, design, alpha, val_pr_auc, tuning (DataFrame), pos_weight.
    """
    design = LassoDesign(train)
    y = train[LABEL].to_numpy()
    pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    if verbose:
        print(f"\nClass weight: one high-imbalance hour counts as {pos_weight:.1f} normal hours")
    X_val, y_val = design(val), val[LABEL].to_numpy()
    rng = np.random.default_rng(config.SEED)
    best, tuning = None, []
    for alpha in config.LASSO_ALPHAS:
        t0 = time.time()
        model = SGDClassifier(loss="log_loss", penalty="l1", alpha=alpha,
                              class_weight={0: 1.0, 1: pos_weight},
                              learning_rate="adaptive", eta0=config.LASSO_ETA0,
                              random_state=config.SEED)
        for _ in range(config.LASSO_PASSES):
            order = rng.permutation(len(train))          # shuffle all rows each pass
            for start in range(0, len(order), config.LASSO_BLOCK):
                idx = order[start:start + config.LASSO_BLOCK]
                model.partial_fit(design(train.iloc[idx]), y[idx], classes=[0, 1])
        ap = average_precision_score(y_val, model.decision_function(X_val))
        n_nonzero = int((model.coef_ != 0).sum())
        tuning.append({"alpha": alpha, "val_pr_auc": ap, "nonzero": n_nonzero})
        if verbose:
            print(f"alpha {alpha:.0e}: val PR-AUC {ap:.3f}, non-zero weights {n_nonzero}/{len(design.columns)}, "
                  f"{time.time() - t0:.0f} s")
        if best is None or ap > best[0]:
            best = (ap, alpha, model)
    ap, alpha, model = best
    return {"model": model, "design": design, "alpha": alpha, "val_pr_auc": ap,
            "tuning": pd.DataFrame(tuning), "pos_weight": pos_weight}


def lasso_weights(result):
    return pd.Series(result["model"].coef_[0], index=result["design"].columns, name="weight")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# ---- random forest -----------------------------------------------------------------
def make_forest(depth, leaf, n_trees=config.N_TREES):
    return RandomForestClassifier(
        n_estimators=n_trees, max_depth=depth, min_samples_leaf=leaf,
        max_features=config.RF_MAX_FEATURES, max_samples=config.RF_MAX_SAMPLES,
        class_weight="balanced_subsample", n_jobs=-1, random_state=config.SEED)


def to_matrix(df, columns, contiguous=False):
    x = df[columns].to_numpy("float32")
    return np.ascontiguousarray(x) if contiguous else x


def tune_forest(X, y, X_val, y_val, X_test, inputs):
    """Fit every (depth, leaf) of the grid, keep the best val PR-AUC (all in memory).

    Returns (val_score, test_score, choice dict, tuning DataFrame, importance Series).
    """
    best, tuning = None, []
    for depth, leaf in config.RF_GRID:
        rf = make_forest(depth, leaf).fit(X, y)
        vs = rf.predict_proba(X_val)[:, 1]
        ap = average_precision_score(y_val, vs)
        tuning.append({"max_depth": depth, "min_leaf": leaf, "val_pr_auc": ap})
        if best is None or ap > best[0]:
            ts = rf.predict_proba(X_test)[:, 1]
            imp = pd.Series(rf.feature_importances_, index=inputs, name="importance")
            best = (ap, depth, leaf, vs, ts, imp)
        del rf
    ap, depth, leaf, vs, ts, imp = best
    return vs, ts, {"max_depth": depth, "min_leaf": leaf, "val_pr_auc": ap}, pd.DataFrame(tuning), imp
