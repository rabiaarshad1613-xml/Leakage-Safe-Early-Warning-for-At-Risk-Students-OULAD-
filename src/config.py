"""Central configuration: every path, seed and column name lives here.

All paths are built relative to the repository root, so the project runs
from any clone location without editing hardcoded paths.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
OUTPUTS = ROOT / "outputs"
NOTEBOOKS = ROOT / "notebooks"

# Raw (immutable, read-only) OULAD tables: name -> file
RAW_TABLES = {
    "courses": DATA_RAW / "courses.csv",
    "assessments": DATA_RAW / "assessments.csv",
    "vle": DATA_RAW / "vle.csv",
    "studentInfo": DATA_RAW / "studentInfo.csv",
    "studentRegistration": DATA_RAW / "studentRegistration.csv",
    "studentAssessment": DATA_RAW / "studentAssessment.csv",
    "studentVle": DATA_RAW / "studentVle.csv",       # ~433 MB, not committed to git
}
LARGE_TABLES = {"studentVle"}                        # fetched by download_data.py
HASH_FILE = DATA_RAW / "HASHES.json"                 # SHA-256 of every raw file (committed)

# Generated outputs
FEATURES = OUTPUTS / "features.parquet"
PREP_LOG = OUTPUTS / "prep_log.json"                 # row-reconciliation counts
MODEL_BUNDLE = OUTPUTS / "model_bundle.joblib"
EXPERIMENT_LOG = OUTPUTS / "experiment_log.json"

# ---------------------------------------------------------------- source
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/349/"
    "open+university+learning+analytics+dataset.zip"
)
DATA_DOI = "10.24432/C5KK69"
DATA_LICENSE = "CC BY 4.0"
DATA_CITATION = "Kuzilek, Hlosta & Zdrahal (2017), Scientific Data 4:170171"

# ---------------------------------------------------------------- schema
# Grain of the modelling table: one student enrolled on one module presentation.
ENROLMENT_KEY = ["code_module", "code_presentation", "id_student"]
COURSE_KEY = ["code_module", "code_presentation"]
STUDENT_COL = "id_student"           # repeated entity (students retake / take several modules)
TARGET_RAW = "final_result"          # Pass / Distinction / Fail / Withdrawn
TARGET = "at_risk"                   # 1 = Fail or Withdrawn (built in prepare.py)
AT_RISK_CLASSES = ["Fail", "Withdrawn"]
VALID_RESULTS = {"Pass", "Distinction", "Fail", "Withdrawn"}
MISSING_CODES = ["?", ""]            # read as NaN, never zero-filled

# Columns that only exist *after* the outcome -> never used as features
LEAKAGE_COLUMNS = ["date_unregistration", "final_result"]

# ---------------------------------------------------------------- early-warning design
# Features may only use events with date < CUTOFF_DAY (days since module start).
CUTOFF_DAYS = [14, 28, 56, 84]       # weeks 2, 4, 8, 12
DEFAULT_CUTOFF_DAY = 28

# Chronological split by presentation (B = February start, J = October start)
TRAIN_PRESENTATIONS = ["2013B", "2013J"]
VAL_PRESENTATIONS = ["2014B"]
TEST_PRESENTATIONS = ["2014J"]

SEED = 42

# ---------------------------------------------------------------- feature lists (used by train.py, app.py, tests)
CATEGORICAL_FEATURES = [
    "code_module", "gender", "region", "highest_education",
    "imd_band", "age_band", "disability",
]
NUMERIC_FEATURES = [
    # static (known at enrolment)
    "num_of_prev_attempts", "studied_credits", "date_registration",
    "module_presentation_length",
    # VLE behaviour before the cutoff day
    "clicks_total", "clicks_prestart", "clicks_last7", "clicks_prev7", "clicks_trend",
    "active_days", "distinct_sites",
    "clicks_forum", "clicks_quiz", "clicks_content", "clicks_resource",
    "days_since_last_active", "max_gap_days",
    # assessments due and submitted before the cutoff day
    "n_assessments_due", "n_submitted", "n_late", "mean_score", "submit_rate",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES

# ---------------------------------------------------------------- decision costs (threshold tuning on validation)
# Missing an at-risk student (false negative) is assumed 5x as costly as an
# unnecessary tutor contact (false positive). Documented in SYSTEM_CARD.md.
COST_FN = 5.0
COST_FP = 1.0
PREDICTIONS = OUTPUTS / "predictions.parquet"        # val/test scores for the dashboard
SUBGROUP_COLUMNS = ["age_band", "gender", "disability", "imd_band", "code_module"]
