from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy import sparse


ALIASES = {
    "overtime": ["OverTime", "DoesOvertime", "Overtime"],
    "job_satisfaction": ["JobSatisfaction"],
    "income": ["MonthlyIncome", "MonthlySalary"],
    "tenure": ["YearsAtCompany", "YearsWithCompany"],
    "promotion": ["YearsSinceLastPromotion"],
}


def _first_present(columns, aliases):
    for c in aliases:
        if c in columns:
            return c
    return None


def add_prespecified_interactions(df):
    out = df.copy()
    cols = out.columns
    overtime = _first_present(cols, ALIASES["overtime"])
    job_sat = _first_present(cols, ALIASES["job_satisfaction"])
    income = _first_present(cols, ALIASES["income"])
    tenure = _first_present(cols, ALIASES["tenure"])
    promo = _first_present(cols, ALIASES["promotion"])

    if overtime and job_sat:
        ot = out[overtime]
        if ot.dtype == object or str(ot.dtype).startswith("category"):
            ot = (
                ot.astype(str)
                .str.strip()
                .str.lower()
                .map({"yes": 1.0, "no": 0.0, "y": 1.0, "n": 0.0})
                .fillna(0.0)
            )
        else:
            ot = pd.to_numeric(ot, errors="coerce").fillna(0.0)
        out["OverTime_x_JobSatisfaction"] = ot * pd.to_numeric(
            out[job_sat], errors="coerce"
        ).fillna(0.0)
    if income and tenure:
        out["Income_per_YearAtCompany"] = pd.to_numeric(
            out[income], errors="coerce"
        ) / (pd.to_numeric(out[tenure], errors="coerce") + 1.0)
    if promo and tenure:
        out["PromotionGap_per_YearAtCompany"] = pd.to_numeric(
            out[promo], errors="coerce"
        ) / (pd.to_numeric(out[tenure], errors="coerce") + 1.0)
    return out


class TabularPreprocessor:
    """Training-only feature construction, scaling, one-hot encoding, and K-means distances."""

    def __init__(self, k_candidates=(2, 3, 4, 5, 6), random_state=42):
        self.k_candidates = tuple(k_candidates)
        self.random_state = random_state

    def fit(self, X):
        X = add_prespecified_interactions(pd.DataFrame(X).copy())
        self.columns_in_ = list(X.columns)
        self.num_cols_ = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.cat_cols_ = [c for c in X.columns if c not in self.num_cols_]
        self.num_medians_ = (
            X[self.num_cols_].median(numeric_only=True)
            if self.num_cols_
            else pd.Series(dtype=float)
        )
        xn = (
            X[self.num_cols_]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(self.num_medians_)
            if self.num_cols_
            else pd.DataFrame(index=X.index)
        )
        self.scaler_ = StandardScaler()
        zn = self.scaler_.fit_transform(xn) if self.num_cols_ else np.zeros((len(X), 0))
        self.kmeans_ = None
        self.k_ = None
        if zn.shape[1] > 0 and len(X) >= 10:
            best = None
            for k in self.k_candidates:
                if k >= len(X):
                    continue
                km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
                lab = km.fit_predict(zn)
                if np.unique(lab).size < 2:
                    continue
                sample_size = min(len(X), 2000)
                score = silhouette_score(
                    zn, lab, sample_size=sample_size, random_state=self.random_state
                )
                cand = (score, -k, km)
                if best is None or cand[:2] > best[:2]:
                    best = cand
            if best is not None:
                self.kmeans_ = best[2]
                self.k_ = self.kmeans_.n_clusters
        self.encoder_ = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        if self.cat_cols_:
            cat = X[self.cat_cols_].astype(str).fillna("<NA>")
            self.encoder_.fit(cat)
        return self

    def transform(self, X):
        X = add_prespecified_interactions(pd.DataFrame(X).copy())
        # Supply absent training columns as missing values and ignore new columns.
        for c in self.columns_in_:
            if c not in X.columns:
                X[c] = np.nan
        X = X[self.columns_in_]
        if self.num_cols_:
            xn = (
                X[self.num_cols_]
                .apply(pd.to_numeric, errors="coerce")
                .fillna(self.num_medians_)
            )
            zn = self.scaler_.transform(xn)
        else:
            zn = np.zeros((len(X), 0))
        blocks = [sparse.csr_matrix(zn)]
        if self.kmeans_ is not None:
            dist = self.kmeans_.transform(zn)
            blocks.append(sparse.csr_matrix(dist))
        if self.cat_cols_:
            cat = X[self.cat_cols_].astype(str).fillna("<NA>")
            blocks.append(self.encoder_.transform(cat))
        return sparse.hstack(blocks, format="csr")

    def fit_transform(self, X):
        return self.fit(X).transform(X)
