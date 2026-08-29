# 🔬 Asymmetric Threshold Tuning in Model Comparison

**Performance-gap decomposition and finite-sample evaluation for threshold-dependent metrics**

[中文说明](README_zh-CN.md)

> Research code and experimental resources for **“Asymmetric Threshold Tuning in Model Comparison: Performance Gap Decomposition and Finite-Sample Evaluation.”**

## 📌 Overview

For threshold-dependent metrics such as F1 and G-Mean, a reported model-performance gap depends on both the score distributions and the threshold-selection rule. If one model is tuned on validation data while another model is evaluated at a fixed reference threshold, the observed gap contains an additional component induced by unequal threshold-tuning opportunities.

This repository implements three comparison conditions:

- **Reference condition**: both models use the common reference threshold `0.50`.
- **Symmetric tuning**: both models select their own thresholds using the same validation procedure.
- **Asymmetric tuning**: model A uses its selected threshold while model B remains at the reference threshold.
- **Protocol component**:

$$
I_M = G_{\mathrm{asym}}-G_{\mathrm{sym}}
    = M_B(\hat{\tau}_B)-M_B(\tau_0).
$$

The experimental study combines paired Monte Carlo simulations, finite-sample analyses, sensitivity analyses, and two public employee-attrition benchmarks.

## 📊 Representative result

For equal population AUCs and an imbalance ratio of `10:1`, the mean F1 gap is approximately `0.001` under symmetric tuning and `0.201` under asymmetric tuning, giving a protocol component of approximately `0.200`.

![Protocol component across imbalance ratios](assets/core_protocol_component.png)

The plotted values are stored in `results/paper/core_table.csv`.

## 🧪 Main experimental settings

| Factor | Setting |
|---|---|
| Main sample size | `n = 5,000` |
| Monte Carlo repetitions | `500` per scenario |
| Model-B population AUC | `0.80` |
| Population AUC difference | `0.00, 0.02, 0.05` |
| Imbalance ratio | `1, 2, 5, 10, 20` |
| Conditional score correlation | `ρ = 0.70` |
| Reference threshold | `0.50` |
| Threshold grid | `0.05` to `0.95`, step `0.01` |
| Main threshold objective | `0.55 × F1 + 0.45 × G-Mean` |

Additional analyses vary sample size, score structure, threshold objective, evaluation metric, and threshold-search boundaries.

## 📁 Repository structure

```text
asymmetric-threshold-comparison/
├── README.md
├── README_zh-CN.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── assets/
│   └── core_protocol_component.png
├── data/
│   └── README.md
├── results/
│   ├── README.md
│   └── paper/
│       ├── core_table.csv
│       ├── sample_size.csv
│       ├── score_structure.csv
│       ├── threshold_objective.csv
│       ├── boundary_check.csv
│       ├── real_data_f1.csv
│       └── real_data_gmean.csv
├── scripts/
│   ├── run_core_simulation.py
│   ├── run_sample_size.py
│   ├── run_sensitivity.py
│   ├── run_real_data.py
│   └── smoke_test.py
└── src/
    └── atc/
        ├── config.py
        ├── metrics.py
        ├── models.py
        ├── preprocessing.py
        ├── realdata.py
        ├── simulation.py
        ├── stats.py
        └── thresholds.py
```

## ⚙️ Environment

Python `3.11+` is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

A quick implementation check is available:

```bash
python scripts/smoke_test.py
```

## 📦 Benchmark data

The two benchmark datasets are public third-party datasets. Download them from the source pages below and place the CSV files under `data/` using the expected filenames. Detailed checks are also listed in [`data/README.md`](data/README.md).

- [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- [HR Attrition Indian Dataset](https://www.kaggle.com/datasets/kmldas/hr-attrition-indian-dataset)

With the Kaggle CLI configured, the datasets can also be downloaded from the command line:

```bash
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset -p data --unzip
kaggle datasets download -d kmldas/hr-attrition-indian-dataset -p data --unzip
```

The expected directory layout is:

```text
data/
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
└── hr_attrition_indian.csv
```

## ▶️ Run the experiments

### Core Monte Carlo experiment

```bash
python scripts/run_core_simulation.py
```

### Finite-sample analysis

```bash
python scripts/run_sample_size.py
```

### Sensitivity analyses

```bash
python scripts/run_sensitivity.py
```

### Public-data analysis

```bash
python scripts/run_real_data.py --data-dir data
```

Generated files are written under `results/generated/`. Compact numerical summaries reported in the manuscript are provided under `results/paper/`.

For a short local run, the simulation scripts accept a smaller repetition count, for example:

```bash
python scripts/run_core_simulation.py --reps 20
```

## 📄 Citation

Citation metadata are provided in [`CITATION.cff`](CITATION.cff). Please cite the accompanying manuscript when using the methodological framework or experimental code.

## 📝 License

Source code is released under the **MIT License**. The benchmark datasets remain subject to the terms of their original providers and are not covered by this repository's license.
