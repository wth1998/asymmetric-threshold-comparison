from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

from .models import make_model_a, make_model_b
from .preprocessing import TabularPreprocessor
from .thresholds import select_threshold
from .metrics import metric_at_threshold
from .stats import corrected_repeated_kfold_ttest
from .config import REFERENCE_THRESHOLD, MAIN_THRESHOLD_GRID

TARGET_ALIASES = ["Attrition", "LeftCompany", "AttritionFlag", "left", "target"]
NON_PREDICTIVE_COLUMNS = [
    "EmployeeID", "EmployeeNumber", "EmployeeCount", "StandardHours", "Over18",
    "FullName", "DateOfJoining", "City",
]


def load_dataset(path, target=None):
    p = str(path)
    if p.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(p)
    else:
        df = pd.read_csv(p)
    if target is None:
        for c in TARGET_ALIASES:
            if c in df.columns:
                target = c
                break
    if target is None or target not in df.columns:
        raise ValueError(f"Could not identify target column in {p}")
    yraw = df[target]
    if pd.api.types.is_numeric_dtype(yraw):
        y = pd.to_numeric(yraw, errors="coerce").fillna(0).astype(int).to_numpy()
    else:
        s = yraw.astype(str).str.strip().str.lower()
        positives = {"yes", "y", "1", "true", "left", "attrition", "leave", "exited"}
        y = s.isin(positives).astype(int).to_numpy()
    drop = [target] + [c for c in NON_PREDICTIVE_COLUMNS if c in df.columns]
    X = df.drop(columns=drop, errors="ignore")
    return X, y, target


def _fit_predict_raw(model_factory, X_train_df, y_train, X_valid_df, seed, n_jobs=-1):
    prep = TabularPreprocessor(random_state=seed)
    ztr = prep.fit_transform(X_train_df)
    zva = prep.transform(X_valid_df)
    model = model_factory(random_state=seed, n_jobs=n_jobs, y_train=y_train)
    model.fit(ztr, y_train)
    return model.predict_proba(zva)[:, 1]


def _oof_raw_predictions(model_factory, X_df, y, seed, inner_splits=5, n_jobs=-1):
    skf = StratifiedKFold(n_splits=inner_splits, shuffle=True, random_state=seed)
    out = np.full(len(y), np.nan)
    for j, (itr, iva) in enumerate(skf.split(X_df, y)):
        fold_seed = seed + 1009 * (j + 1)
        out[iva] = _fit_predict_raw(
            model_factory, X_df.iloc[itr], y[itr], X_df.iloc[iva], fold_seed, n_jobs=n_jobs
        )
    if np.isnan(out).any():
        raise RuntimeError("OOF prediction construction failed.")
    return out


def _fit_outer_and_predict(model_factory, X_train_df, y_train, X_test_df, seed, n_jobs=-1):
    prep = TabularPreprocessor(random_state=seed)
    ztr = prep.fit_transform(X_train_df)
    zte = prep.transform(X_test_df)
    model = model_factory(random_state=seed, n_jobs=n_jobs, y_train=y_train)
    model.fit(ztr, y_train)
    return model.predict_proba(zte)[:, 1]


def evaluate_dataset(
    X, y, dataset_name="dataset", root_seed=42,
    outer_splits=5, outer_repeats=5, inner_splits=5,
    objective="composite", grid=MAIN_THRESHOLD_GRID, n_jobs=-1,
):
    X = pd.DataFrame(X).reset_index(drop=True)
    y = np.asarray(y, dtype=int)
    outer = RepeatedStratifiedKFold(
        n_splits=outer_splits, n_repeats=outer_repeats, random_state=root_seed
    )
    rows = []
    for fold, (itr, ite) in enumerate(outer.split(X, y)):
        seed = root_seed + 100003 * (fold + 1)
        Xtr, Xte = X.iloc[itr], X.iloc[ite]
        ytr, yte = y[itr], y[ite]

        oof_a = _oof_raw_predictions(make_model_a, Xtr, ytr, seed + 11, inner_splits, n_jobs)
        oof_b = _oof_raw_predictions(make_model_b, Xtr, ytr, seed + 29, inner_splits, n_jobs)
        cal_a = IsotonicRegression(out_of_bounds="clip").fit(oof_a, ytr)
        cal_b = IsotonicRegression(out_of_bounds="clip").fit(oof_b, ytr)
        oof_a_cal = cal_a.transform(oof_a)
        oof_b_cal = cal_b.transform(oof_b)
        tau_a, _ = select_threshold(ytr, oof_a_cal, grid=grid, objective=objective)
        tau_b, _ = select_threshold(ytr, oof_b_cal, grid=grid, objective=objective)

        raw_a_test = _fit_outer_and_predict(make_model_a, Xtr, ytr, Xte, seed + 101, n_jobs)
        raw_b_test = _fit_outer_and_predict(make_model_b, Xtr, ytr, Xte, seed + 211, n_jobs)
        pa = cal_a.transform(raw_a_test)
        pb = cal_b.transform(raw_b_test)

        a_ref = metric_at_threshold(yte, pa, REFERENCE_THRESHOLD, "f1")
        b_ref = metric_at_threshold(yte, pb, REFERENCE_THRESHOLD, "f1")
        a_t = metric_at_threshold(yte, pa, tau_a, "f1")
        b_t = metric_at_threshold(yte, pb, tau_b, "f1")
        g_ref = a_ref - b_ref
        g_sym = a_t - b_t
        g_asym = a_t - b_ref
        i_f1 = g_asym - g_sym

        a_ref_gmean = metric_at_threshold(yte, pa, REFERENCE_THRESHOLD, "gmean")
        b_ref_gmean = metric_at_threshold(yte, pb, REFERENCE_THRESHOLD, "gmean")
        a_t_gmean = metric_at_threshold(yte, pa, tau_a, "gmean")
        b_t_gmean = metric_at_threshold(yte, pb, tau_b, "gmean")
        gmean_ref = a_ref_gmean - b_ref_gmean
        gmean_sym = a_t_gmean - b_t_gmean
        gmean_asym = a_t_gmean - b_ref_gmean
        i_gmean = gmean_asym - gmean_sym

        rows.append({
            "dataset": dataset_name,
            "fold": fold,
            "n_train": len(itr),
            "n_test": len(ite),
            "tau_a": tau_a,
            "tau_b": tau_b,
            "auc_a": roc_auc_score(yte, pa),
            "auc_b": roc_auc_score(yte, pb),
            "auc_gap": roc_auc_score(yte, pa) - roc_auc_score(yte, pb),
            "f1_a_ref": a_ref,
            "f1_b_ref": b_ref,
            "f1_a_tuned": a_t,
            "f1_b_tuned": b_t,
            "g_ref": g_ref,
            "g_sym": g_sym,
            "g_asym": g_asym,
            "i_f1": i_f1,
            "identity_rhs": b_t - b_ref,
            "gmean_a_ref": a_ref_gmean,
            "gmean_b_ref": b_ref_gmean,
            "gmean_a_tuned": a_t_gmean,
            "gmean_b_tuned": b_t_gmean,
            "gmean_ref": gmean_ref,
            "gmean_sym": gmean_sym,
            "gmean_asym": gmean_asym,
            "i_gmean": i_gmean,
            "gmean_identity_rhs": b_t_gmean - b_ref_gmean,
        })
    folds = pd.DataFrame(rows)
    ratio = folds.n_test.mean() / folds.n_train.mean()
    inf = {}
    for col in ["auc_gap", "g_sym", "g_asym", "i_f1", "gmean_sym", "gmean_asym", "i_gmean"]:
        inf[col] = corrected_repeated_kfold_ttest(
            folds[col].values, n_splits=outer_splits, n_repeats=outer_repeats,
            test_train_ratio=ratio,
        )
    summary = {
        "dataset": dataset_name,
        "n": len(y),
        "positives": int(y.sum()),
        "ir": float((len(y) - y.sum()) / max(y.sum(), 1)),
        "mean_tau_a": folds.tau_a.mean(),
        "mean_tau_b": folds.tau_b.mean(),
        "mean_auc_gap": folds.auc_gap.mean(),
        "mean_g_ref": folds.g_ref.mean(),
        "mean_g_sym": folds.g_sym.mean(),
        "mean_g_asym": folds.g_asym.mean(),
        "mean_i_f1": folds.i_f1.mean(),
        "mean_gmean_ref": folds.gmean_ref.mean(),
        "mean_gmean_sym": folds.gmean_sym.mean(),
        "mean_gmean_asym": folds.gmean_asym.mean(),
        "mean_i_gmean": folds.i_gmean.mean(),
        "max_abs_identity_error": float(np.max(np.abs(folds.i_f1 - folds.identity_rhs))),
        "max_abs_gmean_identity_error": float(np.max(np.abs(folds.i_gmean - folds.gmean_identity_rhs))),
    }
    for col, d in inf.items():
        for k, v in d.items():
            summary[f"{col}_{k}"] = v
    return folds, pd.DataFrame([summary])
