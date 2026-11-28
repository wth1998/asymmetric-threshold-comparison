import numpy as np


def confusion_counts(y_true, y_pred):
    y = np.asarray(y_true, dtype=np.int8)
    p = np.asarray(y_pred, dtype=np.int8)
    tp = np.sum((y == 1) & (p == 1))
    fp = np.sum((y == 0) & (p == 1))
    tn = np.sum((y == 0) & (p == 0))
    fn = np.sum((y == 1) & (p == 0))
    return int(tp), int(fp), int(tn), int(fn)


def f1_from_counts(tp, fp, tn, fn):
    den = 2 * tp + fp + fn
    return 0.0 if den == 0 else 2.0 * tp / den


def gmean_from_counts(tp, fp, tn, fn):
    sens_den = tp + fn
    spec_den = tn + fp
    if sens_den == 0 or spec_den == 0:
        return 0.0
    sens = tp / sens_den
    spec = tn / spec_den
    return float(np.sqrt(sens * spec))


def metric_at_threshold(y_true, prob, threshold, metric="f1"):
    pred = (np.asarray(prob) >= threshold).astype(np.int8)
    counts = confusion_counts(y_true, pred)
    metric = metric.lower()
    if metric == "f1":
        return f1_from_counts(*counts)
    if metric == "gmean":
        return gmean_from_counts(*counts)
    raise ValueError(f"Unknown metric: {metric}")
