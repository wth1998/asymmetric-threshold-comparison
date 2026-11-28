"""Corrected repeated-CV inference and identifiable binormal ROC summaries."""
import math

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import expit, log_ndtr, ndtri
from scipy.stats import t


def corrected_repeated_kfold_ttest(
    differences, n_splits=5, n_repeats=5, test_train_ratio=None, alpha=0.05
):
    values = np.asarray(differences, dtype=float)
    n = n_splits * n_repeats
    if values.shape != (n,) or not np.isfinite(values).all():
        raise ValueError(
            "Exactly one finite paired difference is required per outer fold"
        )
    ratio = 1 / (n_splits - 1) if test_train_ratio is None else test_train_ratio
    mean = values.mean()
    correction = 1 / n + ratio
    se = np.sqrt(correction) * values.std(ddof=1)
    ci_radius = t.ppf(1 - alpha / 2, n - 1) * se
    p = 2 * t.sf(abs(mean / se), n - 1) if se > 0 else float(mean == 0)
    return {
        "mean": mean,
        "ci_low": mean - ci_radius,
        "ci_high": mean + ci_radius,
        "p": p,
        "se_corrected": se,
        "correction": correction,
        "df": n - 1,
    }


def holm(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not (np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()):
        raise ValueError("Holm adjustment requires finite p values")
    order = np.argsort(p, kind="stable")
    result = np.empty_like(p)
    result[order] = np.minimum(
        1.0, np.maximum.accumulate(p[order] * np.arange(p.size, 0, -1))
    )
    return result


def binormal_ap_candidates(prevalence, auc, fpr, tpr):
    """Enumerate all finite positive-slope ROCs satisfying the two summaries.

    R(x)=Phi(a+b*Phi^-1(x)), AUC=Phi(a/sqrt(1+b^2)). With b=tan(theta),
    theta in (0,pi/2), the operating point gives z_AUC = v*cos(theta)-u*sin(theta),
    u=Phi^-1(FPR), v=Phi^-1(TPR). AP is the integral of precision over recall.
    """

    def result(status, candidates=()):
        return {"status": status, "candidates": list(candidates)}

    if not all(0 < x < 1 for x in (prevalence, auc, fpr, tpr)):
        return result("boundary_or_invalid")
    u, v, z = ndtri([fpr, tpr, auc])
    radius = np.hypot(u, v)
    if radius == 0:
        return result("continuum" if z == 0 else "no_solution")
    ratio = z / radius
    if abs(ratio) > 1 + 5e-15:
        return result("no_solution")
    delta = math.acos(np.clip(ratio, -1, 1))
    phase = math.atan2(-u, v)
    angles = sorted((phase + sign * delta) % (2 * math.pi) for sign in (-1, 1))
    prior_logit = math.log(prevalence / (1 - prevalence))
    candidates = []
    for index, angle in enumerate(angles):
        if not 1e-14 < angle < math.pi / 2 - 1e-14 or (
            index and abs(angle - angles[index - 1]) < 1e-14
        ):
            continue
        slope = math.tan(angle)
        intercept = z * math.hypot(1, slope)

        def precision(recall):
            log_fpr = log_ndtr((ndtri(recall) - intercept) / slope)
            return expit(prior_logit + np.log(recall) - log_fpr)

        ap, _ = quad(precision, 0, 1, epsabs=2e-9, epsrel=2e-9, limit=160)
        candidates.append({"intercept": intercept, "slope": slope, "ap": ap})
    return result(["no_solution", "unique", "multiple"][len(candidates)], candidates)


def _interval(row, name, differences):
    ci = corrected_repeated_kfold_ttest(differences)
    row.update(
        {name: ci["mean"], f"{name}_low": ci["ci_low"], f"{name}_high": ci["ci_high"]}
    )
    return ci["p"]


def manuscript_tables(folds):
    table4, s7a, s7b, s10 = [], [], [], []
    if set(folds.dataset) != {"IBM", "Indian"}:
        raise ValueError("Both datasets are needed for the prespecified Holm families")
    for dataset, group in folds.groupby("dataset", sort=False):
        if sorted(group.fold) != list(range(25)):
            raise ValueError(f"{dataset}: expected 25 paired outer-test folds")
        gaps = ("G00", "G11", "G10", "G01")
        f1 = {"dataset": dataset, **{x: group[f"f1_{x}"].mean() for x in gaps}}
        gm = {"dataset": dataset, **{x: group[f"gmean_{x}"].mean() for x in gaps}}
        for x in ("G11", "G10", "JB"):
            _interval(gm, x, group[f"gmean_{x}"])
        for metric in ("f1", "gmean"):
            row = {"dataset": dataset, "metric": metric}
            for x in ("JA", "JB"):
                row[f"p_{x}"] = _interval(row, x, group[f"{metric}_{x}"])
                if metric == "f1":
                    for name in (x, f"{x}_low", f"{x}_high"):
                        f1[name] = row[name]
            s7b.append(row)
        table4.append(f1)
        s7a.append(gm)
        for measure in ("AUC", "AP_BN"):
            a, b = group[f"{measure}_A"], group[f"{measure}_B"]
            row = {
                "dataset": dataset,
                "measure": measure,
                "n_A": a.count(),
                "n_B": b.count(),
                "n_paired": (a.notna() & b.notna()).sum(),
            }
            for k, series in [("A", a), ("B", b)]:
                row[k] = series.mean() if series.notna().all() else np.nan
                row[f"{k}_sd"] = series.std(ddof=1) if series.notna().all() else np.nan
            if row["n_paired"] == 25:
                row["p"] = _interval(row, "difference", a - b)
                row["status"] = "complete"
            else:
                row.update(
                    {
                        "difference": np.nan,
                        "difference_low": np.nan,
                        "difference_high": np.nan,
                        "p": np.nan,
                        "status": "unidentified_folds",
                    }
                )
            s10.append(row)
    panel = pd.DataFrame(s7b)
    for metric in ("f1", "gmean"):
        mask = panel.metric == metric
        raw = panel.loc[mask, ["p_JA", "p_JB"]].to_numpy()
        adj = holm(raw.ravel()).reshape(raw.shape)
        for i, key in enumerate(("holm_p_JA", "holm_p_JB")):
            panel.loc[mask, key] = adj[:, i]
    return {
        "table4": pd.DataFrame(table4),
        "tableS7_A": pd.DataFrame(s7a),
        "tableS7_B": panel,
        "tableS10": pd.DataFrame(s10),
    }
