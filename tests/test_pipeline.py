"""Split, leakage and end-to-end smoke tests on the trained model.
Run `python src/prepare.py && python src/train.py` first."""
import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src import config
from src.train import make_split


@pytest.fixture(scope="module")
def bundle():
    if not config.MODEL_BUNDLE.exists():
        pytest.fail("model_bundle.joblib missing - run: python src/train.py")
    return joblib.load(config.MODEL_BUNDLE)


@pytest.fixture(scope="module")
def split_parts(bundle):
    feats = pd.read_parquet(config.FEATURES)
    parts, _ = make_split(feats[feats["cutoff_day"] == bundle["cutoff_day"]])
    return parts


def test_split_is_chronological_and_student_disjoint(split_parts):
    order = {"B": 0, "J": 1}   # B = February start, J = October start
    key = lambda p: (int(p[:4]), order[p[4]])  # noqa: E731
    tr = {key(p) for p in split_parts["train"]["code_presentation"].unique()}
    va = {key(p) for p in split_parts["val"]["code_presentation"].unique()}
    te = {key(p) for p in split_parts["test"]["code_presentation"].unique()}
    assert max(tr) < min(va) and max(va) < min(te), "splits overlap in time"
    s = {n: set(d[config.STUDENT_COL]) for n, d in split_parts.items()}
    assert not (s["train"] & s["val"]) and not (s["train"] & s["test"]) and not (s["val"] & s["test"])


def test_preprocessing_fitted_on_train_only(bundle, split_parts):
    """Imputer medians inside the saved pipeline must equal TRAIN medians."""
    imputer = (bundle["model"].named_steps["prep"]
               .named_transformers_["num"].named_steps["impute"])
    train = split_parts["train"][config.NUMERIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    assert np.allclose(imputer.statistics_, train.median().to_numpy(), equal_nan=True)


def test_smoke_score_with_missing_and_unseen_values(bundle, split_parts):
    sample = split_parts["test"].head(5).copy()
    sample.loc[sample.index[0], "mean_score"] = np.nan                 # missing numeric
    sample.loc[sample.index[1], "clicks_total"] = np.nan
    sample.loc[sample.index[2], "region"] = "Region Never Seen"        # unseen category
    sample.loc[sample.index[3], "imd_band"] = None
    p = bundle["model"].predict_proba(sample)[:, 1]
    assert p.shape == (5,)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_logged_metrics_match_saved_predictions(bundle):
    """Metrics in the log are recomputed from real predictions, not typed in."""
    log = json.loads(config.EXPERIMENT_LOG.read_text())
    preds = pd.read_parquet(config.PREDICTIONS)
    test = preds[preds["split"] == "test"]
    auc = roc_auc_score(test[config.TARGET], test[f"p_{bundle['model_name']}"])
    assert abs(auc - log["selected_model"]["test"]["roc_auc"]) < 1e-3
    assert 0 < log["selected_model"]["threshold"] < 1
    for field in ("created_utc", "input_data_sha256", "split_at_default_cutoff", "cutoff_curve"):
        assert field in log


def test_threshold_was_tuned_on_validation_not_test(bundle):
    """Re-derive the cost-optimal threshold from VALIDATION predictions only."""
    from src.train import cost_threshold
    preds = pd.read_parquet(config.PREDICTIONS)
    val = preds[preds["split"] == "val"]
    t = cost_threshold(val[config.TARGET].to_numpy(), val[f"p_{bundle['model_name']}"].to_numpy())
    assert t == bundle["threshold"]
