**Course:** CS-808 Tools and Techniques for Data Science (Fall 2026)
﻿# Leakage-Safe Early Warning for At-Risk Students (OULAD)

**University:** NUST PNEC
**Degree:** MS Data Science
**Team:** TeamRabiaUmna

| Team member | Registration No. | Email |
|---|---|---|
| Rabia Arshad | 537492 | rabiaarshad1613@gmail.com |
| Umna Arshad | 539343 | umnaarshad10000@gmail.com |

An end-to-end, locally reproducible pipeline that predicts, at week *k* of a course, whether a student will **fail or withdraw**, using only behaviour recorded before week *k*. Built on the Open University Learning Analytics Dataset (7 linked tables, 10.66M daily click logs).

**Pipeline:** data contract -> DuckDB SQL feature prep at 4 cutoff days -> chronological, student-disjoint split -> baselines vs logistic regression vs gradient boosting in one scikit-learn Pipeline -> cost-tuned threshold -> 16 pytest checks -> 4-tab Streamlit dashboard.

## Quickstart (from the repository root, Python 3.11-3.13)
```bash
pip install -r requirements.txt
python src/download_data.py          # fetches studentVle.csv (~433 MB) and verifies all SHA-256 hashes
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```
Windows PowerShell 5.1: run the commands one at a time (or use `;` instead of `&&`).

Expected: `16 passed`, then the dashboard at http://localhost:8501. Offline: `python src/download_data.py --from-zip path/to/oulad.zip`.

## Headline results (test set = 2014J, cutoff day 28)
| Model | Test ROC-AUC | Test PR-AUC |
|---|---|---|
| Naive prior | 0.500 | 0.384 |
| Low-engagement rule | 0.669 | 0.554 |
| **Logistic regression (deployed)** | **0.721** | **0.586** |
| Hist. gradient boosting | 0.719 | 0.592 |

Test ROC-AUC rises from 0.712 (day 14) to 0.721 (day 28), 0.791 (day 56) and 0.813 (day 84). See `SYSTEM_CARD.md` for the operating point, subgroup failure modes and monitoring plan.

## Repository layout
README.md SYSTEM_CARD.md DATA_CONTRACT.md requirements.txt pytest.ini app.py
data/raw/ 7 raw OULAD CSVs (read-only) + HASHES.json
src/config.py all paths, seeds, cutoffs, splits, feature lists, costs
src/download_data.py fetch -> extract -> hash -> read-only
src/prepare.py DuckDB SQL: joins, cutoff features, row reconciliation, integrity audit
src/models.py shared Pipeline (clean -> impute/scale/one-hot -> model) + rule baseline
src/train.py split, model selection on validation, cost threshold, test once, logs
tests/ test_raw_data.py (5), test_features.py (6), test_pipeline.py (5)
notebooks/ (optional) EDA notebooks that read outputs only
outputs/ features.parquet, prep_log.json, model_bundle.joblib, predictions.parquet, experiment_log.json

## What the 16 tests check
- **Raw contract:** hashes, required columns, unique primary keys, foreign keys resolve, valid value domains.
- **Features:** no leakage columns, one row per enrolment per cutoff, row counts reconcile with raw data, clicks recomputed independently in pandas match, cumulative features never decrease across cutoffs, no silent zero-filling.
- **Model:** split is chronological and student-disjoint, imputer statistics equal train medians, scoring works with missing and unseen values, logged metrics match saved predictions, threshold re-derives from validation only.

## Team member contributions
| Member | Contributions |
|---|---|
| Rabia Arshad (537492) | Repository and environment setup; dataset selection; data download and SHA-256 integrity (`src/download_data.py`, `src/config.py`); DuckDB SQL feature preparation with cutoff-day features, row reconciliation and integrity audit (`src/prepare.py`); `DATA_CONTRACT.md`; raw-data and feature tests (`tests/test_raw_data.py`, `tests/test_features.py`); dashboard Tabs 1-2 review |
| Umna Arshad (539343) | Modelling pipeline and baselines (`src/models.py`); chronological student-disjoint split, validation tuning, cost-aware threshold and subgroup audit (`src/train.py`); pipeline and leakage tests (`tests/test_pipeline.py`); 4-tab Streamlit dashboard (`app.py`); `SYSTEM_CARD.md` |

Shared: README, clean-clone reproduction test, results interpretation and demo preparation. Both members reviewed all code and can explain every file.

## AI usage
Claude (Anthropic) was used to help scaffold the repository, draft the DuckDB SQL, the scikit-learn pipeline, the pytest suite and the Streamlit layout, and to help debug environment setup. All results were produced by running the code on the real data. Every team member has reviewed the code and can explain each file, query and test.

## Data citation
Kuzilek, J., Hlosta, M., and Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. CC BY 4.0. DOI 10.24432/C5KK69.
