# Citi Bike demand forecast: predicting high-imbalance station-hours

**Question.** For each Citi Bike station in New York and each hour, will the station gain or
lose many more bikes than usual (a *high-imbalance hour*)? An operations team could use the
flags to plan rebalancing.

**Label.** `high_imbalance = 1` when |arrivals − departures| in that hour is at least
max(3, the station's 95th percentile on the training months).

**Data.** Citi Bike monthly trip files (https://s3.amazonaws.com/tripdata/index.html, terms:
https://citibikenyc.com/data-sharing-policy), January 2025 to October 2026, turned into one
row per station per hour (2,382 stations).

| Part | Months | Rows used | High-imbalance share |
|---|---|---|---|
| train | Jan 2025 – Aug 2026 | 31,284,240 | 4.8% |
| validation | Sep 2026 | 1,635,912 | 7.1% |
| test | Oct 2026 | 1,668,120 | 6.8% |

The models never see the test month until `evaluate.py`.

## Folders

```
citibike-demand-forecast/
├── main/                      reusable functions (imported by the scripts)
│   ├── config.py              paths and every setting: seed, Lasso alphas, forest grid, k range, ...
│   ├── data.py                load train / val / test rows from data_processed/
│   ├── features.py            the 9 extra columns and the Lasso input matrix
│   ├── models.py              baseline, Lasso, random forest
│   ├── metrics.py             cutoff (max F1), PR-AUC, precision / recall, day-bootstrap
│   ├── clustering.py          station profiles, PCA, k-means, merging small clusters
│   └── plots.py               all charts
├── analysis/                  the scripts, run in the order below
├── data_raw/                  monthly trip files (from download_citibike.py, not in git)
├── data_processed/            station-hour table (from prepare_training_data.py)
├── results/                   everything the scripts write
│   ├── approach1/             baseline, Lasso and random forest scores and choices
│   ├── EDA_result/            quarterly EDA of the raw trips (one folder per quarter)
│   ├── clusters/              station profiles, cluster labels, choose-k and profile charts
│   ├── approach2_k4/ ...      per-cluster models (approach2_k8, approach3_k4, approach3_k8)
│   ├── final_results/         test-month evaluation, k = 4 (main result)
│   └── results_k8/            test-month evaluation, k = 8 (sensitivity)
├── requirements.txt
├── README.md
└── AI_USE.md                  how AI was used, step by step
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Moving outputs made by the old (flat) scripts

The old scripts wrote their outputs straight into the project folder. Run this once from
the project folder so the new scripts find them, with no need to re-train:

```bash
mkdir -p results/approach1
mv baseline_*_scores.parquet lasso_*_scores.parquet lasso_tuning.csv lasso_weights.csv lasso_choice.json results/approach1/
mv rf_results/* results/approach1/ && rmdir rf_results
mv clusters approach2_k* approach3_k* final_results results_k8 results/
mv EDA_result results/            # if you have the quarterly EDA output here
```

Then delete the old flat scripts (`load_data.py`, `baseline.py`, `lasso.py`, `random_forest.py`,
`clusters.py`, `cluster_models.py`, `evaluate.py`, `prepare_training_data.py`,
`download_citibike.py`, `eda_quarterly.py`) from the project folder; they now live in `analysis/` and `main/`.

## How to run (from the project folder)

| Step | Command | What it does | Time (MacBook Pro M3, 36 GB) |
|---|---|---|---|
| 0a | `python analysis/download_citibike.py --extract` | downloads the 22 monthly files into `data_raw/` and writes `manifest.json` | depends on network (~15 GB) |
| 0b | `python analysis/eda_quarterly.py` | EDA of the raw trip files for every calendar quarter (shape, spread, problems): charts, tables and `summary.md` per quarter in `results/EDA_result/` | ~20 min (Colab) |
| 0c | `python analysis/prepare_training_data.py` | cleans trips, builds the station-hour table, label and 32 predictors, runs 8 checks | ~4 min |
| 1 | `python analysis/load_data.py` | loads and checks train / val / test (saves nothing) | short |
| 2 | `python analysis/baseline.py` | historical rate per station × weekday × hour | short |
| 3 | `python analysis/lasso.py` | Lasso logistic regression, one model for all stations | ~8 min |
| 4 | `python analysis/random_forest.py` | random forest (50 trees), 6-fit grid, resumable | ~45 min |
| 5 | `python analysis/clusters.py` | station profiles; k-means (Approach 2) and PCA + k-means (Approach 3), k = 2..8 | short |
| 6 | `python analysis/cluster_models.py --approach 2 --k 4`<br>`python analysis/cluster_models.py --approach 3 --k 4` | Lasso + random forest per cluster, resumable | about as long as steps 3 + 4 |
| 7 | `python analysis/evaluate.py --k2 4 --k3 4` | **test month, run once**: PR-AUC, precision, recall, 95% day-bootstrap intervals, paired differences, per cluster, failure cases, charts | short |
| 8 | `python analysis/cluster_models.py --approach 2 --k 8`<br>`python analysis/cluster_models.py --approach 3 --k 8`<br>`python analysis/evaluate.py --k2 8 --k3 8 --out results/results_k8` | sensitivity check with k = 8 | as step 6 + 7 |

All settings live in `main/config.py`. The scripts find `main/`, `data_processed/` and
`results/` from their own location, so they work from any folder.

## Methods in short

- **Approach 1:** one model for all stations.
  - Baseline: the station's train rate for that weekday and hour.
  - Lasso logistic regression: SGD with L1 penalty, 3 shuffled passes over all 31M train rows in blocks of 1M; alpha chosen on validation.
  - Random forest: 50 trees, each grown on its own random 25% of all train rows; depth {12, 16, 20} × min leaf {100, 500} chosen on validation.
  - Inputs: the 32 predictors plus 9 extra columns (the size of each signed net-flow predictor and the station's label threshold), because the label means "big in either direction".
- **Approach 2:** k-means on each station's weekday 24-hour net-flow profile, scaled by the station's activity. Then the same Lasso and random forest per cluster. Clusters under 50 stations are merged into the closest big one.
- **Approach 3:** the same as Approach 2, but PCA (85% of the variance) before k-means.
- **Evaluation:**
  - Main metric: PR-AUC.
  - Each model's cutoff is the highest-F1 score on validation and is applied unchanged to test.
  - Uncertainty: 1,000 bootstrap resamples of the 31 test days, the same days for every model.
- **Seed:** 42 everywhere. Labels, thresholds, scaling, clusters and PCA are fitted on train only.

## Main results (test month, October 2026)

| Model | PR-AUC [95% interval] |
|---|---|
| Baseline | 0.309 [0.271, 0.340] |
| A1 Lasso | 0.296 |
| A1 random forest | 0.364 [0.326, 0.395] |
| A2 / A3 random forest (k = 4) | 0.364 |

Random guessing scores 0.068.

- The random forest beats the baseline by +0.055 [+0.046, +0.065].
- Clustering (Approach 2) and PCA + clustering (Approach 3) give no extra gain. This holds with k = 4 and with k = 8.
- The models are weakest on quiet stations, at weekends and at night.

Full tables: `results/final_results/` and `results/results_k8/`.

## Limitations

- 50 trees were chosen for run time.
- The best depth (20) is at the edge of the grid.
- One test month only.
- Trip data only: no dock inventory, no weather, and no staff rebalancing trips.
