# AI use log

This log lists, in order, the prompts that build this repository's code with an AI assistant. Each step is split into short follow-up prompts, the way the work is done in a chat, and each prompt can be given to an AI tool to recreate the code base step by step. The prompts were written from the final code in this repository, so they describe what each file does. They are not a word-for-word copy of the original chats. Every output was run and checked by the team. The checks are in the last column.

| Step | Tool | Prompt | Files produced | How the output was checked |
| --- | --- | --- | --- | --- |
| 1a | AI | Set up a Python project for predicting high-imbalance station-hours in the New York Citi Bike system. Use `main/` for reusable functions and `analysis/` for scripts run in order. | Folder structure | Layout reviewed against the proposal. |
| 1b | AI | Add `data_raw/`, `data_processed/`, `results/` and `scripts/` folders, and a `.gitignore` that keeps raw data out of git. | `.gitignore` | Raw data confirmed excluded. |
| 1c | AI | Add a `requirements.txt` with pandas, pyarrow, scikit-learn, matplotlib and numpy. | `requirements.txt` | Environment installed from it. |
| 1d | AI | Write a README that explains the question, the label, the data split and the run order. | `README.md` | README reviewed by the team. |
| 2a | AI | Write `analysis/download_citibike.py` using only the standard library. It should list the public Citi Bike S3 bucket and pick the New York monthly trip ZIPs. | `analysis/download_citibike.py` | `--list` output checked against the bucket page. |
| 2b | AI | Add `--start` and `--end` month options, defaulting to January 2025 to October 2026, and skip Jersey City files. | same | Correct 22 files selected. |
| 2c | AI | Download into `data_raw/` with retries, and skip a file that is already there with the same size. | same | Re-run skipped finished files. |
| 2d | AI | Check that each ZIP opens, list its CSV parts and header row, and write `manifest.json` with URL, access time, bytes, SHA-256, ETag and Last-Modified. | `data_raw/manifest.json` | Manifest sizes and hashes checked. |
| 2e | AI | Add an `--extract` option that unzips the CSVs into `data_raw/<YYYYMM>/`. | same | Extracted folders checked. |
| 3a | AI | Write `analysis/eda_quarterly.py` to explore the raw trips for each calendar quarter, with no cleaning. Assign each trip to the quarter of its start time. | `analysis/eda_quarterly.py` | Quarter assignment spot-checked. |
| 3b | AI | For each quarter, summarise the shape: rows, columns, coordinates, ride and rider categories, stations, and trips by day and hour. | `results/EDA_result/quarter-*/1*.csv` | Tables compared with the raw files. |
| 3c | AI | Add the spread of trip duration by group. | `2_*.csv` | Charts reviewed. |
| 3d | AI | Add a problems section: missing values, missing end station, impossible and extreme durations, and station names with several IDs. | `3*.csv` | Counts checked on one month by hand. |
| 3e | AI | Use the same axis limits in every quarter, mark quarters with fewer than 3 monthly files as partial, and write a `summary.md` per quarter plus `all_quarters.csv`. | `summary.md`, `all_quarters.csv` | Summaries reviewed side by side. |
| 3f | AI | Read one month at a time so memory stays low. | same | Ran on all quarters without running out of memory. |
| 4a | AI | Write `analysis/prepare_training_data.py` as one self-contained script, with every data rule in a config section at the top. | `analysis/prepare_training_data.py` | Config reviewed. |
| 4b | AI | Step 1: clean trips month by month. Drop duplicate ride IDs, unreadable times, negative durations, trips under 1 minute or over 24 hours, and trips with neither station. Keep a trip with no end station as a departure. | `data_processed/cleaning_log.json` | 85,976,879 of 86,003,000 trips kept; log checked. |
| 4c | AI | Step 2: count arrivals and departures per station per hour from January 2025 to October 2026, filling hours with no trips with zero. | `station_hour.parquet` | Grid completeness checked. |
| 4d | AI | Keep stations that opened at least 56 days before validation, had trips in the last 56 days of training, and average at least one trip per in-service day. Mark runs of 7 or more zero-trip days as closures. | `stations.parquet`, `station_hour_log.json` | 2,382 of 2,676 stations kept. |
| 4e | AI | Step 3: add the label. `high_imbalance` is 1 when the absolute value of arrivals minus departures is at least max(3, the station's 95th percentile on the training months). | `label_thresholds.parquet` | Thresholds fitted on train only. |
| 4f | AI | Add calendar predictors: hour, weekday, weekend, sine and cosine of hour, and US federal holiday. | `model_table.parquet` | Values spot-checked. |
| 4g | AI | Add arrivals, departures and net flow lagged 1, 2, 3, 24 and 168 hours, their 3- and 24-hour rolling means, and the 24-hour activity total. | same | Lags equal shifted values. |
| 4h | AI | Add each station's mean arrivals, departures and net flow at the same weekday and hour over strictly earlier weeks. | same | History uses past weeks only. |
| 4i | AI | Split by month: train January 2025 to August 2026, validation September 2026, test October 2026. Use a row only after its station has 168 hours of history. | `feature_spec.json` | Row counts and positive rates per split checked. |
| 4j | AI | Step 4: add 8 integrity checks and write them to `qa_report.json`. Add a `--from-step` option to restart after step 2. | `qa_report.json` | All 8 checks pass. |
| 5a | AI | Create `main/config.py` with all paths and the seed 42. | `main/config.py` | Paths resolve from any folder. |
| 5b | AI | Add the model settings: the Lasso alpha grid {1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4}, 3 passes, blocks of 1M rows; 50 trees, depth {12, 16, 20}, min leaf {100, 500}, max features 0.33, 25% of rows per tree. | same | Settings reviewed. |
| 5c | AI | Add the clustering and evaluation settings: k from 2 to 8, 20 k-means starts, PCA at 85% variance, a minimum of 50 stations per cluster, and 1,000 bootstrap repeats. | same | Settings reviewed. |
| 5d | AI | Create `main/data.py` to load only the usable rows of one split and only the columns asked for, and `analysis/load_data.py` to load and check all three splits. | `main/data.py`, `main/__init__.py`, `analysis/load_data.py` | Row counts match `feature_spec.json`. |
| 6a | AI | Create `main/features.py`. Add the absolute value of each of the 8 signed net-flow predictors and the station's label threshold, giving 41 inputs. | `main/features.py` | 41 columns confirmed. |
| 6b | AI | Build the Lasso input matrix: standardise the numeric inputs on train, add 24 hour and 7 weekday indicator columns, and drop sine/cosine of hour and the weekend flag. | same | 67 columns confirmed; scaling fitted on train only. |
| 7a | AI | Create `main/metrics.py` with the cutoff that gives the highest F1, and precision and recall at a cutoff. | `main/metrics.py` | Checked on a small example. |
| 7b | AI | Add PR-AUC as average precision with row weights. | same | Equals scikit-learn's `average_precision_score` with unit weights. |
| 7c | AI | Add a day bootstrap: resample the test days with replacement, use the same days for every model, and return 95% percentile intervals and paired differences. | same | Intervals reviewed. |
| 7d | AI | Add a function that scores every model within groups of rows. | same | Group totals checked. |
| 8a | AI | Create `main/models.py` with the baseline: the training share of high-imbalance hours for each station, weekday and hour. | `main/models.py` | Rates checked for one station. |
| 8b | AI | Write `analysis/baseline.py` to score validation and test and save them. | `analysis/baseline.py`, `results/approach1/baseline_*` | Scores saved for both splits. |
| 9a | AI | Add Lasso logistic regression to `main/models.py` using `SGDClassifier` with log loss and an L1 penalty. | same | Model fits on a sample. |
| 9b | AI | Train it on all training rows in shuffled blocks of 1M rows, with 3 passes. | same | Full fit finished in about 8 minutes. |
| 9c | AI | Write `analysis/lasso.py` to choose alpha by validation PR-AUC, record the non-zero weights, choose the F1 cutoff, and save scores, tuning table, weights and choice. | `analysis/lasso.py`, `results/approach1/lasso_*` | Alpha 1e-4 chosen, 64 of 67 weights non-zero. |
| 10a | AI | Add a random forest to `main/models.py`: 50 trees, each grown on its own random 25% of the training rows, on the 41 inputs. | same | Model fits on a sample. |
| 10b | AI | Write `analysis/random_forest.py` to tune depth × min leaf by validation PR-AUC and choose the F1 cutoff. | `analysis/random_forest.py` | Depth 20, min leaf 100 chosen (validation PR-AUC 0.369). |
| 10c | AI | Save each finished fit so a stopped run can resume, and save scores, tuning table, choice and feature importances. | `results/approach1/rf_*` | Outputs reviewed. |
| 11a | AI | Create `main/clustering.py`. Profile each station as its mean net flow at each hour on training weekdays, divided by its mean hourly activity. | `main/clustering.py` | Profiles checked for a few stations. |
| 11b | AI | Approach 2: run k-means on the 24 values for k = 2 to 8. Approach 3: keep the PCA components that explain 85% of the variance, then run k-means. | same | Elbow and silhouette reviewed. |
| 11c | AI | Merge clusters with fewer than 50 stations into the nearest large cluster. | same | Merged sizes checked. |
| 11d | AI | Create `main/plots.py` and `analysis/clusters.py` to save the choose-k chart, the PCA chart, profile charts with a station map, cluster labels and profiles. | `main/plots.py`, `analysis/clusters.py`, `results/clusters/` | Charts and `choose_k.csv` reviewed. |
| 12a | AI | Write `analysis/cluster_models.py --approach {2,3} --k K`. For each merged cluster, train the same Lasso and random forest on that cluster's training rows and tune them on its validation rows. | `analysis/cluster_models.py` | Ran for k = 8; 5 clusters each. |
| 12b | AI | Stack the per-cluster scores into one file for all stations, and skip finished clusters on a re-run. | `results/approach2_k8/`, `results/approach3_k8/` | Row counts match the full test set. |
| 13a | AI | Write `analysis/evaluate.py`, to be run once on the test month. Apply each model's validation cutoff unchanged and report PR-AUC, precision and recall with 95% day-bootstrap intervals for all 7 models. | `analysis/evaluate.py`, `test_results.csv` | Run once after all choices were frozen. |
| 13b | AI | Add paired differences: forest minus baseline, Lasso minus baseline, and each cluster model minus its global model. | `paired_differences.csv` | Checked against the score files. |
| 13c | AI | Add scores per cluster and failure tables by time of day, weekday or weekend, station activity quartile, threshold group and direction, and save the charts. | `per_cluster.csv`, `failure_by_*.csv`, `*.png` | Tables reviewed. |
| 14 | AI | Write shell scripts that run each stage in order, plus a `run_all.sh`. | `scripts/` | Full pipeline run end to end. |

The team remains responsible for verifying all generated code, calculations, citations and claims before submission.
