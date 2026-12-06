"""Raw-data contract tests for OULAD: integrity, schema, keys and foreign keys.
Leakage/split/smoke tests on prepared features and the model go in
test_pipeline.py once prepare.py and train.py exist."""
import hashlib
import json

import pandas as pd
import pytest

from src import config

REQUIRED_COLUMNS = {
    "courses": {"code_module", "code_presentation", "module_presentation_length"},
    "assessments": {"code_module", "code_presentation", "id_assessment",
                    "assessment_type", "date", "weight"},
    "vle": {"id_site", "code_module", "code_presentation", "activity_type"},
    "studentInfo": {"code_module", "code_presentation", "id_student", "gender",
                    "region", "highest_education", "imd_band", "age_band",
                    "num_of_prev_attempts", "studied_credits", "disability",
                    "final_result"},
    "studentRegistration": {"code_module", "code_presentation", "id_student",
                            "date_registration", "date_unregistration"},
    "studentAssessment": {"id_assessment", "id_student", "date_submitted",
                          "is_banked", "score"},
    "studentVle": {"code_module", "code_presentation", "id_student", "id_site",
                   "date", "sum_click"},
}


def _read(name, **kw):
    path = config.RAW_TABLES[name]
    if not path.exists():
        pytest.fail(f"{path.name} missing - run: python src/download_data.py")
    return pd.read_csv(path, na_values=config.MISSING_CODES, keep_default_na=True, **kw)


@pytest.fixture(scope="module")
def small_tables():
    return {n: _read(n) for n in config.RAW_TABLES if n not in config.LARGE_TABLES}


@pytest.fixture(scope="module")
def student_vle():
    # only the columns the tests need, to keep the 10M-row read fast
    return _read("studentVle", usecols=["id_site", "date", "sum_click"])


def test_raw_files_match_recorded_hashes():
    expected = json.loads(config.HASH_FILE.read_text())["files"]
    assert set(expected) == {p.name for p in config.RAW_TABLES.values()}
    for name, h in expected.items():
        digest = hashlib.sha256()
        with open(config.DATA_RAW / name, "rb") as f:          # stream: studentVle is ~433 MB
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        assert digest.hexdigest() == h, f"{name} changed since download"


def test_required_columns_present(small_tables):
    for name, df in small_tables.items():
        missing = REQUIRED_COLUMNS[name] - set(df.columns)
        assert not missing, f"{name} missing columns {missing}"
    header = pd.read_csv(config.RAW_TABLES["studentVle"], nrows=0).columns
    assert REQUIRED_COLUMNS["studentVle"] <= set(header)


def test_primary_keys_unique(small_tables):
    t = small_tables
    assert not t["courses"].duplicated(config.COURSE_KEY).any()
    assert t["assessments"]["id_assessment"].is_unique
    assert t["vle"]["id_site"].is_unique
    assert not t["studentInfo"].duplicated(config.ENROLMENT_KEY).any()
    assert not t["studentRegistration"].duplicated(config.ENROLMENT_KEY).any()
    assert not t["studentAssessment"].duplicated(["id_assessment", "id_student"]).any()


def test_foreign_keys_resolve(small_tables, student_vle):
    t = small_tables
    courses = set(map(tuple, t["courses"][config.COURSE_KEY].values))
    enrol_courses = set(map(tuple, t["studentInfo"][config.COURSE_KEY].values))
    assert enrol_courses <= courses, "studentInfo references unknown module-presentations"
    assert set(t["studentAssessment"]["id_assessment"]) <= set(t["assessments"]["id_assessment"])
    assert set(student_vle["id_site"].unique()) <= set(t["vle"]["id_site"])


def test_values_in_valid_domain(small_tables, student_vle):
    t = small_tables
    assert set(t["studentInfo"]["final_result"].unique()) <= config.VALID_RESULTS
    scores = t["studentAssessment"]["score"].dropna()
    assert scores.between(0, 100).all()
    assert (student_vle["sum_click"] > 0).all()
    assert (t["courses"]["module_presentation_length"] > 0).all()
