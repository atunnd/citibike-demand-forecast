"""Cutoff, PR-AUC, precision / recall and the weighted versions used by the day-bootstrap."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve


def best_f1_cutoff(y, score):
    """The score cutoff with the highest F1 (chosen on VAL). Returns (cutoff, precision, recall)."""
    prec, rec, thr = precision_recall_curve(y, score)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1[:-1]))          # the last point (recall 0) has no cutoff
    return float(thr[i]), float(prec[i]), float(rec[i])


def precision_recall(y, score, cutoff):
    """Precision and recall when every hour with score >= cutoff is flagged."""
    flag = score >= cutoff
    tp = int((flag & (y == 1)).sum())
    return tp / max(flag.sum(), 1), tp / max(y.sum(), 1)


def report(name, y, score, cutoff):
    p, r = precision_recall(y, score, cutoff)
    print(f"{name:5s}  PR-AUC {average_precision_score(y, score):.3f}   "
          f"precision {p:.3f}   recall {r:.3f}   "
          f"(positive rate {y.mean():.3f} = PR-AUC of random guessing)")


# ---- weighted metrics: fast enough to repeat 1,000 times in the day-bootstrap --------
def prepare(score):
    """Sort once; remember where each group of tied scores ends."""
    order = np.argsort(-score, kind="stable")
    s = score[order]
    ends = np.r_[np.nonzero(np.diff(s))[0], len(s) - 1]
    return order, ends


def weighted_pr_auc(y, order, ends, w):
    """Average precision (same definition as sklearn) with row weights."""
    wy = (w * y)[order]
    tp = np.cumsum(wy)[ends]
    fp = np.cumsum(w[order] - wy)[ends]
    recall = tp / tp[-1]
    precision = tp / np.maximum(tp + fp, 1e-12)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def weighted_prec_rec(y, flag, w):
    tp = np.sum(w * y * flag)
    return tp / max(np.sum(w * flag), 1e-12), tp / max(np.sum(w * y), 1e-12)


def day_bootstrap(y, days, scores, cutoffs, n_boot, seed):
    """Resample the test days with replacement, the SAME days for every model.

    scores: {model: score array}. Returns (point, boot): point[m] = (PR-AUC, precision, recall)
    on the real test month, boot[m] = n_boot x 3 array of the same three numbers.
    """
    prepared = {m: prepare(s) for m, s in scores.items()}
    flags = {m: (s >= cutoffs[m]).astype(float) for m, s in scores.items()}
    ones = np.ones(len(y))
    point = {m: (weighted_pr_auc(y, *prepared[m], ones), *weighted_prec_rec(y, flags[m], ones))
             for m in scores}
    day_codes, uniq = pd.factorize(days)
    rng = np.random.default_rng(seed)
    boot = {m: np.zeros((n_boot, 3)) for m in scores}
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[day_codes].astype(float)          # a day drawn twice counts twice
        for m in scores:
            boot[m][b] = (weighted_pr_auc(y, *prepared[m], w), *weighted_prec_rec(y, flags[m], w))
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{n_boot}", flush=True)
    return point, boot, len(uniq)


def group_table(df, by, name, models, cutoffs, label):
    """PR-AUC, recall and precision of every model inside each group of rows."""
    rows = []
    for g, part in df.groupby(by, observed=True):
        yy = part[label].to_numpy()
        row = {name: g, "rows": len(part), "positive_rate": yy.mean()}
        for m in models:
            f = part[m].to_numpy() >= cutoffs[m]
            row[f"{m} PR-AUC"] = average_precision_score(yy, part[m]) if yy.any() else np.nan
            row[f"{m} recall"] = (f & (yy == 1)).sum() / max(yy.sum(), 1)
            row[f"{m} precision"] = (f & (yy == 1)).sum() / max(f.sum(), 1)
        rows.append(row)
    return pd.DataFrame(rows)
