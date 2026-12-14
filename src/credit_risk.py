"""Credit default risk modeling on the HMEQ home-equity loan dataset.

Pipeline: missing-value indicators + median/mode imputation -> models
(logistic regression baseline, gradient boosting) -> evaluation (ROC-AUC, KS,
calibration) -> profit-based approval threshold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["LOAN", "MORTDUE", "VALUE", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"]
CATEGORICAL = ["REASON", "JOB"]
TARGET = "BAD"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in CATEGORICAL:
        df[c] = df[c].astype("object")
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Domain features: loan-to-value, missing-information flags."""
    out = df.copy()
    out["LTV"] = (out["MORTDUE"].fillna(0) + out["LOAN"]) / out["VALUE"]
    out["DEBTINC_missing"] = out["DEBTINC"].isna().astype(int)
    out["n_missing"] = df[NUMERIC + CATEGORICAL].isna().sum(axis=1)
    return out


FEATURES = NUMERIC + ["LTV", "DEBTINC_missing", "n_missing"] + CATEGORICAL


def _clip(X):
    return np.clip(X, None, np.nanpercentile(X, 99.5, axis=0))


def preprocessor(scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=False))]
    if scale:
        num_steps += [("clip", FunctionTransformer(_clip)), ("scale", StandardScaler())]
    return ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC + ["LTV", "DEBTINC_missing", "n_missing"]),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )


def models(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "Logistic regression": Pipeline(
            [("prep", preprocessor(scale=True)), ("clf", LogisticRegression(max_iter=2000, C=1.0))]
        ),
        "Gradient boosting": Pipeline(
            [
                ("prep", preprocessor(scale=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05, max_iter=400, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed
                    ),
                ),
            ]
        ),
    }


def ks_statistic(y_true, p) -> float:
    """Kolmogorov-Smirnov: max separation between defaulter and non-defaulter score CDFs."""
    order = np.argsort(p)
    y = np.asarray(y_true)[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def profit_curve(y_true, p, loan, margin: float = 0.10, lgd: float = 0.60):
    """Expected portfolio profit when approving applicants with predicted PD below each threshold.

    Approved good loan earns `margin` x loan amount; approved defaulter loses `lgd` x loan amount.
    """
    y, p, loan = map(np.asarray, (y_true, p, loan))
    rows = []
    for t in np.linspace(0.01, 0.99, 99):
        approve = p < t
        profit = (margin * loan[approve & (y == 0)]).sum() - (lgd * loan[approve & (y == 1)]).sum()
        rows.append(
            {
                "threshold": t,
                "approval_rate": approve.mean(),
                "default_rate_approved": y[approve].mean() if approve.any() else 0.0,
                "profit": profit,
            }
        )
    return pd.DataFrame(rows)
