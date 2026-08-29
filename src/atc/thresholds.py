import numpy as np
from .config import MAIN_THRESHOLD_GRID


def threshold_objective_curve(y_true, prob, grid, objective="composite"):
    """Compute F1/G-Mean/objective on a threshold grid in O(n log n + |grid| log n)."""
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(prob, dtype=float)
    grid = np.asarray(grid, dtype=float)
    order = np.argsort(p, kind="mergesort")
    ps = p[order]
    ys = y[order]
    cpos = np.concatenate(([0], np.cumsum(ys, dtype=np.int64)))
    cneg = np.concatenate(([0], np.cumsum(1 - ys, dtype=np.int64)))
    j = np.searchsorted(ps, grid, side="left")
    fn = cpos[j].astype(float)
    tn = cneg[j].astype(float)
    total_pos = float(cpos[-1])
    total_neg = float(cneg[-1])
    tp = total_pos - fn
    fp = total_neg - tn

    f1_den = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, f1_den, out=np.zeros_like(tp), where=f1_den > 0)
    sens = np.divide(tp, total_pos, out=np.zeros_like(tp), where=total_pos > 0)
    spec = np.divide(tn, total_neg, out=np.zeros_like(tn), where=total_neg > 0)
    gmean = np.sqrt(sens * spec)

    obj = objective.lower()
    if obj == "f1":
        return f1
    if obj in {"gmean", "g-mean"}:
        return gmean
    if obj in {"composite", "q"}:
        return 0.55 * f1 + 0.45 * gmean
    raise ValueError(f"Unknown objective: {objective}")


def select_threshold(y_true, prob, grid=None, objective="composite"):
    """Select the smallest threshold attaining the maximum objective."""
    if grid is None:
        grid = MAIN_THRESHOLD_GRID
    grid = np.asarray(grid, dtype=float)
    values = threshold_objective_curve(y_true, prob, grid, objective)
    best = np.nanmax(values)
    idx = np.flatnonzero(np.isclose(values, best, rtol=0.0, atol=1e-12))[0]
    return float(grid[idx]), float(values[idx])
