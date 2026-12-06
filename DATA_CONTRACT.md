# Data Contract - Open University Learning Analytics Dataset (OULAD)

## Provenance and license
| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 349 (originally analyse.kmi.open.ac.uk) |
| DOI | 10.24432/C5KK69 |
| Citation | Kuzilek, Hlosta and Zdrahal, *Scientific Data* 4:170171 (2017) |
| License | CC BY 4.0 |
| Integrity | SHA-256 of all 7 raw files in `data/raw/HASHES.json` (committed); raw files are read-only; re-checked by `pytest` and dashboard Tab 1 |
| Storage | 6 small CSVs committed; `studentVle.csv` (~433 MB) gitignored and fetched by `python src/download_data.py`, then verified against the committed hash |

**Time convention:** every `date` column is days relative to the module-presentation start (negative = before start). There are no calendar dates.

## Tables, grain and keys (row counts from the real files)
| Table | Rows | Grain (one row =) | Primary key | Foreign keys |
|---|---|---|---|---|
| `courses` | 22 | module presentation | (`code_module`, `code_presentation`) | - |
| `assessments` | 206 | assessment | `id_assessment` | module presentation -> courses |
| `vle` | 6,364 | online resource | `id_site` | module presentation -> courses |
| `studentInfo` | 32,593 | enrolment (student x module presentation) | (`code_module`, `code_presentation`, `id_student`) | -> courses |
| `studentRegistration` | 32,593 | enrolment | same as studentInfo | -> studentInfo |
| `studentAssessment` | 173,912 | submission | (`id_assessment`, `id_student`) | -> assessments |
| `studentVle` | 10,655,280 | one student's clicks on one resource on one day | none | `id_site` -> vle; enrolment -> studentInfo |

All primary keys are unique and all foreign keys resolve (0 orphan rows), enforced by `tests/test_raw_data.py`.

**Modelling grain:** one row per enrolment per cutoff day *k* (14, 28, 56, 84), in `outputs/features.parquet`.
**Repeated entity:** `id_student`. Splits are chronological by presentation and student-disjoint.

## Join rules
- Clicks and submissions are aggregated per enrolment first, then LEFT JOINed onto `studentInfo`; `prepare.py` stops with an error if any join changes the row count.
- No logged clicks before the cutoff is an observed zero (count features = 0). Undefined values (`days_since_last_active` for never-active students, `mean_score` with no submission) stay NaN.

## Valid ranges (enforced by tests on the real data)
`score` 0-100; `sum_click` > 0; `module_presentation_length` > 0; `final_result` in {Pass, Distinction, Fail, Withdrawn}; count features >= 0; `submit_rate` in [0, 1]; `days_since_last_active` >= 1.

## Missing-value policy
- `"?"` and empty strings become NULL at read time (DuckDB `nullstr`), never zero.
- `imd_band`: 1,111 enrolments missing -> explicit category `Unknown`.
- `assessments.date` missing (final exams) -> excluded from cutoff-based features.
- At day 28, `mean_score` is missing for about 29% of enrolments and `submit_rate` for about 18% (nothing due or submitted yet). Kept as NaN and imputed by the train-only median inside the model pipeline.

## Data-quality decisions
| Issue | Count | Decision |
|---|---|---|
| Exact duplicate `studentVle` rows | 787,170 | Kept and summed: OULAD has no session id, so identical rows may be separate sessions on the same day. Count reported. |
| Banked assessment scores (`is_banked = 1`) | 1,909 | Excluded from score features (carried over from an earlier attempt, not new behaviour). |
| Orphan click rows (unknown site or enrolment) | 0 | Would be counted and logged, never dropped silently. |

## Target and leakage exclusions
- `at_risk = 1` if `final_result` is Fail or Withdrawn, otherwise 0.
- Never features: `date_unregistration` (reveals withdrawal), `final_result`, identifiers, and any event dated on or after the cutoff day.
- Students already unregistered before day *k* are excluded from that cutoff (their outcome is known).

## Row reconciliation (`outputs/prep_log.json`)
| Cutoff | studentInfo | after joins | excluded (already withdrawn) | final rows | at-risk rate |
|---|---|---|---|---|---|
| day 14 | 32,593 | 32,593 | 4,465 | 28,128 | 0.453 |
| day 28 | 32,593 | 32,593 | 5,040 | 27,553 | 0.442 |
| day 56 | 32,593 | 32,593 | 6,061 | 26,532 | 0.420 |
| day 84 | 32,593 | 32,593 | 6,860 | 25,733 | 0.402 |
