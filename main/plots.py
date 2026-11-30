"""All charts. Each function saves one PNG."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def choose_k(summary, path):
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    for j, a in enumerate((2, 3)):
        s = summary[summary["approach"] == a]
        ax[0, j].plot(s["k"], s["inertia"], "o-"); ax[0, j].set_title(f"Approach {a}: elbow (inertia)")
        ax[1, j].plot(s["k"], s["silhouette"], "o-", color="C1"); ax[1, j].set_title(f"Approach {a}: silhouette")
        for r in (0, 1):
            ax[r, j].set_xlabel("k (number of clusters)"); ax[r, j].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def pca_summary(pca_full, pca, n_comp, cum, variance, path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    n_show = min(10, len(cum))
    ax[0].bar(range(1, n_show + 1), pca_full.explained_variance_ratio_[:n_show])
    ax[0].plot(range(1, n_show + 1), cum[:n_show], "o-", color="C1")
    ax[0].axhline(variance, ls="--", color="grey"); ax[0].set_title("PCA: variance explained")
    ax[0].set_xlabel("component")
    for c in range(min(n_comp, 4)):
        ax[1].plot(range(24), pca.components_[c], "o-", label=f"PC{c + 1}")
    ax[1].axhline(0, color="grey", lw=0.8); ax[1].legend(); ax[1].set_xlabel("hour (weekday)")
    ax[1].set_title("PCA: what each component means (loadings)")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def cluster_profiles(X, labels, k, approach, lng, lat, path):
    """Average 24-hour profile of each cluster, and a map of the stations."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for c in range(k):
        m = labels == c
        ax[0].plot(range(24), X[m].mean(axis=0), "o-", ms=3, label=f"cluster {c} ({m.sum()} stations)")
        ax[1].scatter(lng[m], lat[m], s=3, label=f"cluster {c}")
    ax[0].axhline(0, color="grey", lw=0.8); ax[0].legend(fontsize=7)
    ax[0].set_xlabel("hour (weekday)"); ax[0].set_ylabel("net flow / avg hourly activity")
    ax[0].set_title(f"Approach {approach}, k={k}: average profile (+ = gains bikes)")
    ax[1].set_title("map"); ax[1].set_aspect(1.3); ax[1].set_xticks([]); ax[1].set_yticks([])
    ax[1].legend(fontsize=7, markerscale=3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def test_pr_auc(results, models, random_rate, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(models))
    ax.errorbar(x, results["pr_auc"], yerr=[results["pr_auc"] - results["pr_auc_lo"],
                                            results["pr_auc_hi"] - results["pr_auc"]], fmt="o", capsize=4)
    ax.axhline(random_rate, ls="--", color="grey", label="random guessing")
    ax.set_xticks(x, models); ax.set_ylabel("test PR-AUC (95% day-bootstrap)"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def interpretation_approach1(weights, importance, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    w = weights.head(15)[::-1]
    ax[0].barh(w.index, w.values, color=np.where(w.values > 0, "C3", "C0"))
    ax[0].set_title("A1 Lasso: 15 largest weights (standardised)")
    imp = importance.head(15)[::-1]
    ax[1].barh(imp.index, imp.values); ax[1].set_title("A1 random forest: 15 most important inputs")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def importance_heatmap(imps, path):
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(imps.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(imps.shape[1]), imps.columns); ax.set_yticks(range(len(imps)), imps.index)
    for i in range(imps.shape[0]):
        for j in range(imps.shape[1]):
            ax.text(j, i, f"{imps.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Approach 2 random forest: importance per cluster"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
