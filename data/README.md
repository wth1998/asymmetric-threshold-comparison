# Benchmark data

The public-data analysis uses two third-party employee-attrition datasets. Download the original CSV files from the source pages below and place them in this directory using the filenames shown in the table.

| Dataset | Expected filename | Source | Basic check |
|---|---|---|---|
| IBM HR Analytics Employee Attrition & Performance | `WA_Fn-UseC_-HR-Employee-Attrition.csv` | [Dataset page](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) | 1,470 rows; 237 `Attrition=Yes` |
| HR Attrition Indian Dataset | `hr_attrition_indian.csv` | [Dataset page](https://www.kaggle.com/datasets/kmldas/hr-attrition-indian-dataset) | 5,000 rows; 1,855 `LeftCompany=Yes` |

With the Kaggle CLI configured, both datasets can be downloaded directly into this directory:

```bash
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset -p data --unzip
kaggle datasets download -d kmldas/hr-attrition-indian-dataset -p data --unzip
```

Expected layout:

```text
data/
├── README.md
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
└── hr_attrition_indian.csv
```

The analysis loader removes the target column and non-predictive administrative fields when present (for example, employee identifiers, names, joining dates, and city fields). All trainable preprocessing is fitted within the corresponding training folds.

The repository license applies to the source code only. The datasets remain subject to the terms of their original providers.
