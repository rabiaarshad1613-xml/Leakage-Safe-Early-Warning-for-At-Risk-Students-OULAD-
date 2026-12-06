# System Card - OULAD Early-Warning Model for At-Risk Students

**Deployed model:** logistic regression (C chosen on validation from {0.1, 1, 10}), scikit-learn Pipeline with train-only imputation, scaling and one-hot encoding. **Cutoff:** day 28 of the course (only behaviour before day 28 is used). **Decision threshold:** 0.22, tuned on validation to minimise cost = 5 x missed at-risk student + 1 x unnecessary contact.

## 1. Intended use and users
Student-support staff and tutors at a distance-learning university use the score at week 4 to **prioritise supportive outreach** (a call or email offering help) to students likely to fail or withdraw. The score is a prompt for a human conversation. It never triggers an automatic action.

## 2. Data coverage and known biases
- OULAD: 7 modules, 22 module presentations, 2013-2014, one UK distance-learning university; 32,593 enrolments and 10.66M daily click records (CC BY 4.0).
- The label (Fail or Withdrawn) reflects the institution's support practices at the time, not only student ability.
- Low online activity is taken as a risk signal, but students who study offline or from printed material look "inactive".
- 1,111 enrolments have no deprivation band (IMD), kept as an explicit "Unknown" category.
- 787,170 click rows are exact duplicates. OULAD has no session id, so they are kept and summed, and the count is reported.

## 3. Validation protocol and results
Chronological split by presentation: train 2013B + 2013J, validation 2014B, test 2014J. Students seen in an earlier split are removed from later ones, so splits are disjoint in both time and student. Hyper-parameters and threshold were chosen on validation only; the test set was scored once.

| Model (day 28) | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test precision | Test recall |
|---|---|---|---|---|---|
| Naive prior (baseline) | 0.500 | 0.500 | 0.384 | 0.384 | 1.000 |
| Low-engagement rule (baseline) | 0.640 | 0.669 | 0.554 | 0.384 | 1.000 |
| **Logistic regression (deployed)** | **0.780** | **0.721** | **0.586** | **0.450** | **0.889** |
| Hist. gradient boosting | 0.773 | 0.719 | 0.592 | 0.449 | 0.900 |

Test set: 7,932 enrolments, 38.4% at risk. Validation: 5,835 enrolments, 46.6% at risk. Test ROC-AUC rises from about 0.71 at day 14 to about 0.81 at day 84, which quantifies the trade-off between acting early and acting accurately (full curve in `outputs/experiment_log.json` and dashboard Tab 3).

**Operating point:** with a 47% validation at-risk rate and a 5:1 cost ratio, the cost-optimal threshold flags about 90% of students (validation recall 0.98, precision 0.50). This is a direct consequence of the cost policy. A service with limited tutor capacity should choose a higher threshold using the dashboard's decision lab (around 0.5 gives about 65% precision at about 70% recall).

## 4. Subgroup failure modes (test set, threshold 0.22)
| Group | n | At-risk rate | Recall | False-positive rate |
|---|---|---|---|---|
| IMD 0-10% (most deprived) | 701 | 0.464 | 0.957 | **0.817** |
| IMD 90-100% (least deprived) | 634 | 0.298 | 0.831 | 0.566 |
| IMD Unknown | 305 | 0.262 | **0.675** | 0.449 |
| Gender F / M | 3,550 / 4,382 | 0.372 / 0.393 | 0.839 / 0.927 | 0.631 / 0.715 |
| Disability Y / N | 701 / 7,231 | 0.505 / 0.372 | 0.944 / 0.881 | 0.775 / 0.669 |
| Age 55+ | 72 | 0.333 | **0.625** | 0.250 |
| Module AAA / BBB | 317 / 1,692 | 0.262 / 0.353 | **0.675 / 0.702** | 0.427 / 0.506 |
| Module DDD-GGG | 712-1,680 | 0.32-0.43 | 0.94-0.96 | 0.69-0.86 |

- **Deprivation:** passing students from the most deprived areas are flagged far more often than those from the least deprived (FPR 0.82 vs 0.57). Outreach must stay supportive so this does not become stigma.
- **Missed groups:** students with unknown IMD, students aged 55+ (small n, unreliable estimate) and modules AAA/BBB have the lowest recall. Tutors should not treat "not flagged" as "safe" for these groups.

## 5. Drift and monitoring triggers
Validation-to-test ROC-AUC already fell from 0.78 to 0.72 and the at-risk rate from 47% to 38% between consecutive presentations, so drift is expected. Re-check after each presentation, and retrain or recalibrate when:
- ROC-AUC on the newest labelled presentation drops below 0.67 (the level of the simple engagement rule);
- the at-risk rate or the share of students with zero VLE activity moves by more than 5 percentage points from training;
- more than 5% of scored rows fall outside training ranges or contain unseen categories (Tab 4 warns per row);
- the missing rate of `mean_score` / `submit_rate` changes, which signals a new assessment schedule;
- the false-positive-rate gap between IMD bands or genders widens by more than 10 points.

## 6. Ethical risks
Labelling students "at risk" can become self-fulfilling if staff lower expectations; deprivation and disability act as proxies for socioeconomic and health status; click logs are behavioural surveillance and must be covered by the institution's data-protection notice; scores must not be shown to students without context.

## 7. Out of scope and refused uses
**Refused:** using the score to deregister, block, grade, sanction or charge a student, or in admissions, funding or insurance decisions. Also out of scope: other institutions or non-distance courses without re-validation, predictions before day 28 with this bundle, and any automated decision without a human in the loop.
