"""Shared probability cutoffs and Monte Carlo seed."""
import numpy as np

ROOT_SEED = 20260815
REFERENCE_THRESHOLD = 0.50
MAIN_THRESHOLD_GRID = np.arange(5, 96) / 100
EXPANDED_THRESHOLD_GRID = np.arange(1, 100) / 100
