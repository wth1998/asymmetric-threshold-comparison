# Results

`paper/` contains compact numerical summaries reported in the manuscript and supplementary material:

- `core_table.csv` - main Monte Carlo grid over imbalance ratio and population AUC difference.
- `sample_size.csv` - finite-sample analysis.
- `score_structure.csv` - heteroscedastic-normal and calibrated-Beta sensitivity results.
- `threshold_objective.csv` - threshold-objective and evaluation-metric sensitivity results.
- `boundary_check.csv` - threshold-search boundary analysis.
- `real_data_f1.csv` - public-data F1 comparisons.
- `real_data_gmean.csv` - public-data G-Mean comparisons.

New runs are written to `results/generated/` by default and do not overwrite the manuscript summaries.
