# Asymmetric Threshold Tuning in Model Comparison

This study compares four threshold protocols using Monte Carlo simulation and two public employee attrition benchmarks.

## Installation

Use Python 3.11 and run the commands from the project root. On macOS, install the OpenMP runtime with `brew install libomp`.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, create the environment with `py -3.11 -m venv .venv` and activate it with `.\.venv\Scripts\Activate.ps1`.

## Analysis

```sh
python scripts/run_simulation.py --jobs 4
python scripts/download_data.py
python scripts/run_benchmarks.py --jobs 4
python scripts/plot_figures.py
```

The download command verifies the SHA-256 digests of the version 1 datasets. For manual download, place `WA_Fn-UseC_-HR-Employee-Attrition.csv` and `HR_Attrition_Indian_Dataset.csv` in `data/`, then run the same command to verify them. Sources: [IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) and [Indian HR Attrition](https://www.kaggle.com/datasets/kmldas/hr-attrition-indian-dataset).

Use `--jobs 1` for serial execution. To continue an interrupted benchmark run, add `--resume` to the benchmark command.

| Output directory | Contents |
|---|---|
| `results/generated/simulation/` | Monte Carlo draws and summary tables |
| `results/generated/benchmarks/` | Outer-fold predictions, thresholds and summary tables for both datasets |
| `results/figures/` | Figures 2, 3, 4 and S1 |
