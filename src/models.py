"""Reusable model components. Kept in their own module so the saved joblib
bundle can be loaded by app.py and the tests (pickle needs importable names)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src import config


def clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the feature columns and give them consistent types.
    Missing values stay NaN (imputed by the next, train-fitted step)."""
    out = pd.DataFrame(index=df.index)
    for c in config.CATEGORICAL_FEATURES:
        col = df[c] if c in df else pd.Series(np.nan, index=df.index)
        out[c] = col.astype(object).where(col.notna(), np.nan).astype(object)
        out.loc[out[c].notna(), c] = out.loc[out[c].notna(), c].astype(str)
    for c in config.NUMERIC_FEATURES:
        col = df[c] if c in df else pd.Series(np.nan, index=df.index)
        out[c] = pd.to_numeric(col, errors="coerce").astype(float)
    return out


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric, config.NUMERIC_FEATURES),
        ("cat", categorical, config.CATEGORICAL_FEATURES),
    ])


def make_pipeline(estimator) -> Pipeline:
    """Every model gets the SAME cleaning + preprocessing, fitted on train only."""
    return Pipeline([
        ("clean", FunctionTransformer(clean_features)),
        ("prep", make_preprocessor()),
        ("model", estimator),
    ])


class LowEngagementRule(BaseEstimator, ClassifierMixin):
    """Domain baseline a tutor could apply by hand: the fewer VLE clicks a
    student has made by the cutoff, the higher the risk. Its only 'parameter'
    is the training median of clicks, used to scale the score into [0, 1]."""

    def fit(self, X, y):
        clicks = pd.to_numeric(X["clicks_total"], errors="coerce")
        self.median_clicks_ = float(np.nanmedian(clicks)) or 1.0
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        clicks = pd.to_numeric(X["clicks_total"], errors="coerce").fillna(0).to_numpy()
        p = 1.0 / (1.0 + clicks / self.median_clicks_)   # 0 clicks -> 1.0, median -> 0.5
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def candidate_models() -> dict:
    """name -> list of (params, estimator). Small grids, tuned on validation only."""
    seed = config.SEED
    return {
        "naive_prior": [({}, make_pipeline(DummyClassifier(strategy="prior")))],
        "rule_low_engagement": [({}, LowEngagementRule())],
        "logistic_regression": [
            ({"C": C}, make_pipeline(LogisticRegression(
                C=C, max_iter=3000, class_weight="balanced")))
            for C in (0.1, 1.0, 10.0)
        ],
        "hist_gradient_boosting": [
            ({"learning_rate": lr, "max_leaf_nodes": leaves}, make_pipeline(
                HistGradientBoostingClassifier(
                    learning_rate=lr, max_leaf_nodes=leaves, max_iter=300,
                    early_stopping=False, random_state=seed)))
            for lr in (0.05, 0.1) for leaves in (15, 31)
        ],
    }
