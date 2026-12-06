"""Contract + leakage tests on the prepared feature table (outputs/features.parquet).
Run `python src/prepare.py` first."""
import numpy as np
import pandas as pd
import pytest

from src import config


@pytest.fixture(scope="module")
def feats():
    if not config.FEATURES.exists():
        pytest.fail("features.parquet missing - run: python src/prepare.py")
    return pd.read_parquet(config.FEATURES)


def test_feature_columns_exist_and_exclude_leakage(feats):
    missing = set(config.FEATURE_COLUMNS) - set(feats.columns)
    assert not missing, f"missing feature columns: {missing}"
    forbidden = set(config.LEAKAGE_COLUMNS) | {config.TARGET, config.STUDENT_COL}
    assert not forbidden & set(config.FEATURE_COLUMNS), "leakage column used as a feature"
    assert "date_unregistration" not in feats.columns


def test_one_row_per_enrolment_per_cutoff(feats):
    assert set(feats["cutoff_day"].unique()) == set(config.CUTOFF_DAYS)
    assert not feats.duplicated(config.ENROLMENT_KEY + ["cutoff_day"]).any()


def test_row_reconciliation_matches_raw(feats):
    info = pd.read_csv(config.RAW_TABLES["studentInfo"])
    reg = pd.read_csv(config.RAW_TABLES["studentRegistration"], na_values=config.MISSING_CODES)
    merged = info.merge(reg, on=config.ENROLMENT_KEY, how="left", validate="one_to_one")
    for k in config.CUTOFF_DAYS:
        still_registered = merged["date_unregistration"].isna() | (merged["date_unregistration"] >= k)
        assert (feats["cutoff_day"] == k).sum() == still_registered.sum(), f"row mismatch at day {k}"


def test_click_features_only_use_pre_cutoff_events(feats):
    """Recompute clicks_total independently with pandas for a random sample."""
    k = min(config.CUTOFF_DAYS)
    vle = pd.read_csv(config.RAW_TABLES["studentVle"],
                      usecols=config.ENROLMENT_KEY + ["date", "sum_click"])
    expected = (vle[vle["date"] < k]
                .groupby(config.ENROLMENT_KEY)["sum_click"].sum()
                .rename("expected"))
    sample = feats[feats["cutoff_day"] == k].sample(
        n=min(300, (feats["cutoff_day"] == k).sum()), random_state=config.SEED)
    check = sample.join(expected, on=config.ENROLMENT_KEY)
    check["expected"] = check["expected"].fillna(0)
    assert np.allclose(check["clicks_total"], check["expected"])


def test_cumulative_features_grow_with_cutoff(feats):
    """A later cutoff can only add events; a decrease would mean a time bug."""
    wide = feats.pivot_table(index=config.ENROLMENT_KEY, columns="cutoff_day",
                             values="clicks_total")
    days = sorted(config.CUTOFF_DAYS)
    for a, b in zip(days, days[1:]):
        both = wide[[a, b]].dropna()
        assert (both[b] >= both[a]).all(), f"clicks decreased between day {a} and {b}"


def test_domain_bounds_and_no_silent_zero_fill(feats):
    counts = ["clicks_total", "active_days", "n_submitted", "n_late", "n_assessments_due"]
    assert (feats[counts] >= 0).all().all()
    assert feats["submit_rate"].dropna().between(0, 1).all()
    assert (feats["days_since_last_active"].dropna() >= 1).all()
    assert feats["mean_score"].dropna().between(0, 100).all()
    # no submissions -> mean_score must be NaN, not a fabricated 0
    assert feats.loc[feats["n_submitted"] == 0, "mean_score"].isna().all()
    assert (feats.loc[feats["active_days"] == 0, "days_since_last_active"].isna()).all()
