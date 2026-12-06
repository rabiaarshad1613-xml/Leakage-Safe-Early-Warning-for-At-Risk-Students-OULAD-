# Data Contract — Open University Learning Analytics Dataset (OULAD)

> Draft, written from the published dataset description. Check every count and range against the real files after running `python src/download_data.py`, then fill in the TODOs.

## Provenance & license
| Item | Value |
|---|---|
| Source | UCI Machine Learning Repository, dataset id 349 (originally analyse.kmi.open.ac.uk) |
| DOI | 10.24432/C5KK69 |
| Citation | Kuzilek, Hlosta & Zdrahal, *Scientific Data* 4:170171 (2017) |
| License | CC BY 4.0 |
| Coverage | 7 modules, 22 module-presentations (2013B, 2013J, 2014B, 2014J), ~32.6k students, ~10.6M daily click rows |
| Integrity | SHA-256 of all 7 files in `data/raw/HASHES.json` (committed); raw files are read-only |
| Storage | The 6 small CSVs are committed. `studentVle.csv` (~433 MB) is gitignored and fetched by `src/download_data.py` |

**Time convention:** every `date` column is **days relative to the module-presentation start** (negative = before the start). There are no calendar dates.

## Tables & keys
| Table | Grain (one row =) | Primary key | Foreign keys |
|---|---|---|---|
| `courses` | one module presentation | (`code_module`, `code_presentation`) | — |
| `assessments` | one assessment | `id_assessment` | (`code_module`, `code_presentation`) → courses |
| `vle` | one online learning resource | `id_site` | (`code_module`, `code_presentation`) → courses |
| `studentInfo` | one **student × module presentation** (enrolment) | (`code_module`, `code_presentation`, `id_student`) | → courses |
| `studentRegistration` | one enrolment | same as studentInfo | → studentInfo |
| `studentAssessment` | one submission | (`id_assessment`, `id_student`) | → assessments, → studentInfo |
| `studentVle` | daily clicks of one student on one resource | none (TODO: check for duplicate rows) | `id_site` → vle, enrolment key → studentInfo |

**Modelling grain:** one row per **enrolment** (student × module presentation), with features computed at a cutoff day *k*.
**Repeated entity:** `id_student` (a student can appear in several presentations). Splits are chronological by presentation, and the tests report how many students appear in more than one split.

## Join rules
- All aggregates (clicks, submissions) are computed per enrolment first, then **LEFT JOINed** onto `studentInfo`. The row count must equal the number of studentInfo rows (checked in `prepare.py` and in the tests).
- A student with no clicks before the cutoff gets `clicks = 0`. That is a real observed zero (no activity was logged), not imputation, and it is documented as such.
- Orphan keys (e.g. an `id_site` not in `vle`) are counted and logged, never silently dropped.

## Column types & valid ranges (TODO: confirm on real data)
| Column | dtype | Valid range / values |
|---|---|---|
| `final_result` | category | Pass, Distinction, Fail, Withdrawn |
| `age_band` | category | 0-35, 35-55, 55<= |
| `imd_band` | ordered category | 0-10% … 90-100% (has missing values) |
| `highest_education`, `region`, `gender`, `disability` | category | see the raw file |
| `num_of_prev_attempts`, `studied_credits` | int | ≥ 0 |
| `module_presentation_length` | int | > 0 days |
| `score` | float | 0–100 (missing allowed) |
| `sum_click` | int | > 0 |
| `date_registration` | int | days; usually ≤ 0 |
| `weight` | float | 0–100; exams 100 |

## Missing-value policy
- `"?"` and empty strings are read as `NaN`. **Never zero-filled.**
- `imd_band`: missing is kept as an explicit `Unknown` category and its share is reported.
- `assessments.date` missing (usually final exams) means "no fixed date". These rows are excluded from cutoff-based features.
- `score` missing means the score was not recorded. It is kept as NaN and handled by imputation inside the training pipeline only.

## Target & leakage exclusions
- `at_risk = 1` if `final_result ∈ {Fail, Withdrawn}`, otherwise 0.
- **Never used as features:** `date_unregistration` (it reveals withdrawal), `final_result`, and **any event with date ≥ cutoff day** (clicks, submissions or scores after week *k*).
- Students who unregistered **before** the cutoff day are excluded from that cutoff's dataset, since their outcome is already known.
- `is_banked = 1` submissions (scores carried over from a previous attempt): TODO, decide whether to keep them and document the decision.

## Row reconciliation
Logged to `outputs/prep_log.json`: studentInfo rows → after joins → after excluding pre-cutoff withdrawals → final, per cutoff day.
