import numpy as np
from scipy.stats import t


def corrected_repeated_kfold_ttest(differences, n_splits=5, n_repeats=5, test_train_ratio=0.25, alpha=0.05):
    """Nadeau-Bengio corrected resampled t test for paired fold differences."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n < 2:
        raise ValueError("At least two paired differences are required.")
    mean = float(np.mean(d))
    s2 = float(np.var(d, ddof=1))
    correction = 1.0 / (n_splits * n_repeats) + float(test_train_ratio)
    se = float(np.sqrt(correction * s2))
    df = n - 1
    if se == 0:
        stat = np.inf if mean != 0 else 0.0
        p = 0.0 if mean != 0 else 1.0
    else:
        stat = mean / se
        p = 2.0 * t.sf(abs(stat), df)
    crit = t.ppf(1 - alpha / 2, df)
    ci = (mean - crit * se, mean + crit * se)
    return {
        "mean": mean,
        "se_corrected": se,
        "t": float(stat),
        "df": int(df),
        "p": float(p),
        "ci_low": float(ci[0]),
        "ci_high": float(ci[1]),
        "correction": float(correction),
    }
