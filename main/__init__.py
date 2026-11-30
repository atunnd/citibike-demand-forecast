"""Reusable code for the Citi Bike high-imbalance project.

The scripts in analysis/ import from here:
    config      paths and every setting (seed, Lasso alphas, forest grid, k range, ...)
    data        load the train / val / test rows from data_processed/model_table.parquet
    features    the 9 extra columns and the Lasso input matrix
    models      baseline, Lasso and random forest fitting
    metrics     cutoff (max F1), PR-AUC, precision / recall, day-bootstrap helpers
    clustering  station profiles, PCA, k-means, merging small clusters
    plots       all charts
"""
