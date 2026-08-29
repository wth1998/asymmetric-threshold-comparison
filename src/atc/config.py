from dataclasses import dataclass
import numpy as np

ROOT_SEED = 20260815
REFERENCE_THRESHOLD = 0.50
MAIN_THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
EXPANDED_THRESHOLD_GRID = np.round(np.arange(0.01, 0.991, 0.01), 2)
MAIN_REPS = 500
MAIN_RHO = 0.70
BASELINE_AUC = 0.80
CORE_N = 5000
CORE_IRS = (1, 2, 5, 10, 20)
CORE_DELTA_AUCS = (0.0, 0.02, 0.05)
SAMPLE_IRS = (2, 5, 10)
SAMPLE_NS = (1000, 1500, 3000, 5000, 10000)
SAMPLE_DELTA_AUC = 0.02
SENSITIVITY_IRS = (2, 5, 10)

@dataclass
class ModelSpec:
    name: str
    auc: float
