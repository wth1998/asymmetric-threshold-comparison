import numpy as np
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE


def _imbalance_weight(y_train):
    if y_train is None:
        return 1.0
    y = np.asarray(y_train, dtype=int)
    pos = max(int(np.sum(y == 1)), 1)
    neg = max(int(np.sum(y == 0)), 1)
    return neg / pos


def make_model_a(random_state=42, n_jobs=-1, y_train=None):
    """Model A: equal-weight RF/XGB/LGBM/RBF-SVM soft vote."""
    spw = _imbalance_weight(y_train)
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.10,
        subsample=1.0,
        colsample_bytree=1.0,
        scale_pos_weight=spw,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=n_jobs,
    )
    lgb = LGBMClassifier(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.10,
        scale_pos_weight=spw,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )
    svm = SVC(
        C=1.0,
        gamma="scale",
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=random_state,
    )
    return VotingClassifier(
        estimators=[("rf", rf), ("xgb", xgb), ("lgb", lgb), ("svm", svm)],
        voting="soft",
        weights=None,
        flatten_transform=True,
        n_jobs=n_jobs,
    )


def make_model_b(random_state=42, n_jobs=-1, y_train=None):
    """Model B: training-only SMOTE followed by LightGBM."""
    lgb = LGBMClassifier(
        n_estimators=200,
        num_leaves=31,
        learning_rate=0.10,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=-1,
    )
    return Pipeline(
        [
            ("smote", SMOTE(random_state=random_state)),
            ("lgb", lgb),
        ]
    )
