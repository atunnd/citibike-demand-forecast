# Citi Bike demand forecast: predicting high-imbalance station-hours

**Question.** For each Citi Bike station in New York and each hour, will the station gain or
lose many more bikes than usual (a *high-imbalance hour*)?

**Label.** `high_imbalance = 1` when |arrivals − departures| in that hour is at least
max(3, the station's 95th percentile on the training months).

**Data.** [Citi Bike monthly trip files](https://s3.amazonaws.com/tripdata/index.html)
([terms](https://citibikenyc.com/data-sharing-policy)), January 2025 to October 2026, as one row
per station per hour (2,382 stations).

| Part | Months | Rows | High-imbalance share |
|---|---|---|---|
| train | Jan 2025 – Aug 2026 | 31,284,240 | 4.8% |
| validation | Sep 2026 | 1,635,912 | 7.1% |
| test | Oct 2026 | 1,668,120 | 6.8% |

## Folders

```
main/            reusable functions: config, data loading, features, models, metrics, clustering, plots
analysis/        the scripts, run in the order below
data_raw/        monthly trip files (downloaded, not in git)
data_processed/  station-hour table, feature list, cleaning and QA logs
results/         all outputs (approach1/, clusters/, approach2_k8/, approach3_k8/, results_k8/, EDA_result/)
AI_USE.md        how AI was used
```

All settings (seed, grids, k range) are in `main/config.py`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to run (from the project folder)

| Step | Command | Time (MacBook Pro M3) |
|---|---|---|
| 1 | `python analysis/download_citibike.py --extract` | network (~15 GB) |
| 2 | `python analysis/eda_quarterly.py` | ~20 min |
| 3 | `python analysis/prepare_training_data.py` | ~4 min |
| 4 | `python analysis/baseline.py` | short |
| 5 | `python analysis/lasso.py` | ~8 min |
| 6 | `python analysis/random_forest.py` | ~45 min |
| 7 | `python analysis/clusters.py` | short |
| 8 | `python analysis/cluster_models.py --approach 2 --k 8`<br>`python analysis/cluster_models.py --approach 3 --k 8` | ~1 h |
| 9 | `python analysis/evaluate.py --k2 8 --k3 8 --out results/results_k8` (test month, run once) | short |

## Methods

- **Approach 1, one model for all stations:** a historical-rate baseline (station × weekday ×
  hour), Lasso logistic regression and a random forest (50 trees), tuned on validation PR-AUC.
- **Approach 2:** k-means (k = 8) on each station's weekday net-flow profile, then the same models per cluster.
- **Approach 3:** as Approach 2, with PCA (85% of variance) before k-means.
- **Evaluation:** PR-AUC on the test month; cutoffs chosen on validation (max F1); 95% intervals
  from 1,000 bootstrap resamples of test days. Everything is fitted on train only; seed 42.

## Main results (test month, October 2026)

| Model | PR-AUC [95% interval] |
|---|---|
| Baseline | 0.309 [0.271, 0.340] |
| A1 Lasso | 0.296 [0.260, 0.325] |
| A1 random forest | 0.364 [0.326, 0.395] |
| A2 random forest (k = 8) | 0.363 [0.325, 0.395] |
| A3 random forest (k = 8) | 0.364 [0.326, 0.395] |

Random guessing scores 0.068. The random forest beats the baseline by +0.055 [+0.046, +0.065];
clustering adds no gain. Full tables are in `results/results_k8/`.

## Limitations

50 trees only; best depth (20) is at the edge of the grid; one test month; trip data only (no dock
inventory, weather or staff rebalancing trips).
