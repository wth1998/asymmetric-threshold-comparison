"""Paired outer-test predictions and threshold-protocol results for the HR benchmarks."""
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from threadpoolctl import threadpool_limits

from .config import MAIN_THRESHOLD_GRID, REFERENCE_THRESHOLD
from .metrics import metric_at_threshold
from .models import make_model_a, make_model_b
from .preprocessing import TabularPreprocessor
from .thresholds import select_threshold

DATASETS = {
    "IBM": ("WA_Fn-UseC_-HR-Employee-Attrition.csv", "Attrition"),
    "Indian": ("HR_Attrition_Indian_Dataset.csv", "LeftCompany"),
}
DROP = {
    "EmployeeID",
    "EmployeeNumber",
    "EmployeeCount",
    "StandardHours",
    "Over18",
    "FullName",
    "DateOfJoining",
    "City",
}


def load_dataset(path, dataset):
    data = pd.read_csv(path)
    target = DATASETS[dataset][1]
    labels = (
        data.pop(target)
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0, "1": 1, "0": 0})
    )
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError(f"Unexpected binary labels in {path}: {target}")
    return data.drop(columns=list(DROP.intersection(data.columns))), labels.to_numpy(
        dtype=int
    )


def _paired_predict(x_train, y_train, x_valid, seed):
    preprocessor = TabularPreprocessor(random_state=seed)
    train = preprocessor.fit_transform(x_train)
    valid = preprocessor.transform(x_valid)
    predictions = []
    for model, offset in [(make_model_a, 11), (make_model_b, 29)]:
        fitted = model(random_state=seed + offset, n_jobs=1, y_train=y_train)
        fitted.fit(train, y_train)
        predictions.append(fitted.predict_proba(valid)[:, 1])
    return np.column_stack(predictions)


def outer_splits(x, y, seed):
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=seed).split(
        x, y
    )


def predict_fold(x, y, dataset, fold, train, test, root_seed=42):
    """Use common training folds and preprocessing for both models and all protocols."""
    seed = root_seed + 100003 * (fold + 1)
    xtr, ytr = x.iloc[train], y[train]
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.empty((len(train), 2))
    with threadpool_limits(limits=1):
        for j, (it, iv) in enumerate(inner.split(xtr, ytr)):
            oof[iv] = _paired_predict(
                xtr.iloc[it], ytr[it], xtr.iloc[iv], seed + 1009 * (j + 1)
            )
        raw = _paired_predict(xtr, ytr, x.iloc[test], seed + 101)
    predictions = pd.DataFrame(
        {"dataset": dataset, "fold": fold, "row": test, "y": y[test]}
    )
    for j, k in enumerate(("A", "B")):
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof[:, j], ytr)
        tau, _ = select_threshold(
            ytr, calibrator.transform(oof[:, j]), MAIN_THRESHOLD_GRID, "composite"
        )
        predictions[f"raw_{k}"] = raw[:, j]
        predictions[f"cal_{k}"] = calibrator.transform(raw[:, j])
        predictions[f"tau_{k}"] = tau
    return predictions


def fold_metrics(predictions):
    from .stats import binormal_ap_candidates

    fold = predictions
    dataset, index = fold["dataset"].iloc[0], int(fold["fold"].iloc[0])
    y = fold.y.to_numpy()
    output = {"dataset": dataset, "fold": index, "prevalence": y.mean()}
    for k in ("A", "B"):
        raw, calibrated = fold[f"raw_{k}"].to_numpy(), fold[f"cal_{k}"].to_numpy()
        tau = fold[f"tau_{k}"].unique()
        if len(tau) != 1:
            raise ValueError("A selected threshold must be constant within a fold")
        output[f"tau_{k}"] = tau[0]
        for metric in ("f1", "gmean"):
            for suffix, t in [("ref", REFERENCE_THRESHOLD), ("tuned", tau[0])]:
                output[f"{metric}_{k}_{suffix}"] = metric_at_threshold(
                    y, calibrated, t, metric
                )
        auc = roc_auc_score(y, raw)
        ref = calibrated >= REFERENCE_THRESHOLD
        fpr, tpr = ref[y == 0].mean(), ref[y == 1].mean()
        output.update({f"AUC_{k}": auc, f"fpr_{k}": fpr, f"tpr_{k}": tpr})
        candidates = binormal_ap_candidates(y.mean(), auc, fpr, tpr)
        output[f"AP_BN_status_{k}"] = candidates["status"]
        values = candidates["candidates"]
        for root in (0, 1):
            for name in ("slope", "intercept", "ap"):
                output[f"AP_BN_{k}_{name}{root+1}"] = (
                    values[root][name] if root < len(values) else np.nan
                )
        # Only identified folds enter the primary AP estimate. Alternatives remain auditable.
        output[f"AP_BN_{k}"] = values[0]["ap"] if len(values) == 1 else np.nan
    for metric in ("f1", "gmean"):
        a0, a1, b0, b1 = (
            output[f"{metric}_{k}_{t}"]
            for k, t in [("A", "ref"), ("A", "tuned"), ("B", "ref"), ("B", "tuned")]
        )
        for key, val in [
            ("G00", a0 - b0),
            ("G11", a1 - b1),
            ("G10", a1 - b0),
            ("G01", a0 - b1),
            ("JA", a1 - a0),
            ("JB", b1 - b0),
        ]:
            output[f"{metric}_{key}"] = val
    return output
