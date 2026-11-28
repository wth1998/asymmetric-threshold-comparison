# Asymmetric Threshold Tuning in Model Comparison

## Run the analysis

Use Python 3.11. On macOS, install the OpenMP runtime with `brew install libomp`.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python scripts/run_simulation.py --jobs 4
python scripts/run_real_data.py --jobs 4
python scripts/plot_figures.py
```

On Windows, use `py -3.11 -m venv .venv` and activate with `.\.venv\Scripts\Activate.ps1`. Use `--jobs 1` for a serial run. To continue an interrupted benchmark run, add `--resume` to the same benchmark command.

## Data and outputs

The download script verifies the SHA-256 digests of the version 1 [IBM](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) and [Indian](https://www.kaggle.com/datasets/kmldas/hr-attrition-indian-dataset) benchmark files. For manual download, place `WA_Fn-UseC_-HR-Employee-Attrition.csv` and `HR_Attrition_Indian_Dataset.csv` under `data/`.

Simulation estimates are written to `results/generated/simulation/`. Benchmark estimates and outer-fold predictions are written to `results/generated/real/`. Figures are written to `results/figures/`.
