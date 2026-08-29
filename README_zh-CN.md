# 🔬 模型比较中的不对称阈值调优

**性能差距分解与有限样本评估**

[English README](README.md)

> 本仓库提供论文 **《模型比较中的不对称阈值调优：性能差距分解与有限样本评估》** 的研究代码与实验资源。

## 📌 研究内容

对于 F1、G-Mean 等阈值依赖指标，模型间最终报告的性能差距不仅与连续评分本身有关，也受到阈值选择规则的影响。当一个候选模型利用验证数据选择阈值，而另一个模型仍使用固定参考阈值时，观测到的性能差距会包含由阈值调优机会不一致带来的额外成分。

本仓库实现三种比较条件：

- **共同参考阈值**：两个模型均采用参考阈值 `0.50`；
- **对称调优**：两个模型均按照相同的验证流程选择各自阈值；
- **不对称调优**：模型 A 使用数据驱动阈值，模型 B 保持参考阈值；
- **协议分量**：

$$
I_M = G_{\mathrm{asym}}-G_{\mathrm{sym}}
    = M_B(\hat{\tau}_B)-M_B(\tau_0).
$$

实验包括成对蒙特卡洛模拟、有限样本分析、敏感性分析以及两个公开员工流失数据集上的评价。

## 📊 代表性结果

当两个模型的总体 AUC 相同、类别不平衡比为 `10:1` 时，对称调优下的平均 F1 差距约为 `0.001`，不对称调优下约为 `0.201`，对应的协议分量约为 `0.200`。

![不同类别不平衡程度下的协议分量](assets/core_protocol_component.png)

图中数值来自 `results/paper/core_table.csv`。

## 🧪 主要实验设置

| 因素 | 设置 |
|---|---|
| 主实验样本量 | `n = 5,000` |
| 蒙特卡洛重复次数 | 每个场景 `500` 次 |
| 模型 B 总体 AUC | `0.80` |
| 总体 AUC 差异 | `0.00, 0.02, 0.05` |
| 类别不平衡比 | `1, 2, 5, 10, 20` |
| 条件评分相关系数 | `ρ = 0.70` |
| 参考阈值 | `0.50` |
| 阈值搜索范围 | `0.05` 至 `0.95`，步长 `0.01` |
| 主阈值目标 | `0.55 × F1 + 0.45 × G-Mean` |

其余分析进一步改变样本量、评分结构、阈值目标、评价指标和阈值搜索边界。

## 📁 目录结构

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

## ⚙️ 环境

建议使用 Python `3.11+`。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

可先运行快速检查：

```bash
python scripts/smoke_test.py
```

## 📦 公开基准数据

两个公开基准数据集均为第三方公开数据。可通过以下来源页面下载原始 CSV 文件，并使用指定文件名放入 `data/` 目录；文件名和基础数据检查也列在 [`data/README.md`](data/README.md) 中。

- [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
- [HR Attrition Indian Dataset](https://www.kaggle.com/datasets/kmldas/hr-attrition-indian-dataset)

如果已经配置 Kaggle CLI，也可以直接运行：

```bash
kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset -p data --unzip
kaggle datasets download -d kmldas/hr-attrition-indian-dataset -p data --unzip
```

目录应为：

```text
data/
├── WA_Fn-UseC_-HR-Employee-Attrition.csv
└── hr_attrition_indian.csv
```

## ▶️ 运行实验

### 核心蒙特卡洛实验

```bash
python scripts/run_core_simulation.py
```

### 有限样本分析

```bash
python scripts/run_sample_size.py
```

### 敏感性分析

```bash
python scripts/run_sensitivity.py
```

### 公开数据分析

```bash
python scripts/run_real_data.py --data-dir data
```

程序生成的结果写入 `results/generated/`。论文中报告的精简结果表放在 `results/paper/`。

如只需要快速检查运行环境，可以减少模拟重复次数，例如：

```bash
python scripts/run_core_simulation.py --reps 20
```

## 📄 引用

引用信息见 [`CITATION.cff`](CITATION.cff)。使用本文方法框架或实验代码时，请引用对应论文。

## 📝 许可证

本仓库源代码采用 **MIT License**。两个公开基准数据集仍受其原始提供方条款约束，不属于本仓库 MIT License 的授权范围。
