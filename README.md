# CS-808 — Leakage-Safe Early Warning for At-Risk Students (OULAD)

End-to-end, locally reproducible pipeline that predicts, at week *k* of a course, whether a student will **fail or withdraw**. It uses the Open University Learning Analytics Dataset (7 linked tables, ~10.6M daily click logs) and covers: data contract → leakage-safe cutoff-based features → chronological modelling → automated tests → 4-tab Streamlit dashboard.

## Quickstart (from the repo root)
```bash
pip install -r requirements.txt
python src/download_data.py          # fetches the large studentVle.csv and verifies hashes
python src/prepare.py && python src/train.py && pytest
streamlit run app.py
```
`download_data.py --verify` re-checks the SHA-256 of every raw file. Offline: `python src/download_data.py --from-zip path/to/oulad.zip`.

## Repository layout
```
cs808-oulad-early-warning/
├── README.md               # this file
├── DATA_CONTRACT.md        # grain, keys, dtypes, ranges, missingness & leakage policy
├── SYSTEM_CARD.md          # 1-page model / system card
├── requirements.txt        # pinned dependencies
├── pytest.ini              # test config (adds repo root to path)
├── app.py                  # 4-tab Streamlit dashboard
├── data/raw/               # 7 raw OULAD CSVs (read-only) + HASHES.json
├── src/
│   ├── config.py           # all paths, seeds, cutoffs, split presentations
│   ├── download_data.py    # fetch -> extract -> hash -> read-only
│   ├── prepare.py          # joins + cutoff-day features -> outputs/features.parquet
│   └── train.py            # chronological split, Pipeline, baseline + 2 models -> joblib + log
├── tests/                  # pytest: raw contract, leakage, split, smoke
├── notebooks/              # reproducible EDA / audit notebooks (read outputs only)
└── outputs/                # generated: features.parquet, model_bundle.joblib, logs
```

## Team member contributions
| Member | Contributions |
|---|---|
| Rabia Arshad | TODO |
| TODO | TODO |
| TODO | TODO |

## AI usage
TODO: say which tools were used and for what (e.g. scaffolding, debugging, Streamlit layout). Every team member has reviewed and can explain all submitted code.

## Data citation
Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. CC BY 4.0. DOI 10.24432/C5KK69.
