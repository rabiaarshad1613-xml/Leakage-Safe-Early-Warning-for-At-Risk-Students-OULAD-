"""Leakage-safe training: chronological + student-disjoint split, identical
preprocessing for every model, validation-only tuning, one final test pass.

For each cutoff day:
  1. split by presentation: train 2013B+2013J -> val 2014B -> test 2014J
     (students already seen in an earlier split are removed from later ones)
  2. fit every candidate on train, pick hyper-parameters by validation ROC-AUC
  3. tune a cost-aware decision threshold on validation
  4. evaluate each model family's frozen choice ONCE on test
Saves outputs/model_bundle.joblib (best ML model at DEFAULT_CUTOFF_DAY),
outputs/predictions.parquet and outputs/experiment_log.json.

Run from the repository root:
    python src/train.py
"""
import hashlib
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             confusion_matrix, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402
from src.models import candidate_models  # noqa: E402

BASELINES = {"naive_prior", "rule_low_engagement"}

# At early cutoffs no assessment is due yet, so mean_score / submit_rate are
# entirely NaN in train. The imputer then drops them (expected, logged below).
warnings.filterwarnings("ignore", message="Skipping features without any observed values")
THRESHOLDS = np.round(np.arange(0.01, 1.00, 0.01), 2)


# --------------------------------------------------------------------------- split
def make_split(df: pd.DataFrame) -> tuple[dict, dict]:
    """Chronological by presentation AND disjoint by student."""
    parts = {
        "train": df[df["code_presentation"].isin(config.TRAIN_PRESENTATIONS)],
        "val": df[df["code_presentation"].isin(config.VAL_PRESENTATIONS)],
        "test": df[df["code_presentation"].isin(config.TEST_PRESENTATIONS)],
    }
    seen = set(parts["train"][config.STUDENT_COL])
    removed = {}
    for name in ("val", "test"):
        mask = parts[name][config.STUDENT_COL].isin(seen)
        removed[name] = int(mask.sum())
        parts[name] = parts[name][~mask]
        seen |= set(parts[name][config.STUDENT_COL])
    info = {
        "train_presentations": config.TRAIN_PRESENTATIONS,
        "val_presentations": config.VAL_PRESENTATIONS,
        "test_presentations": config.TEST_PRESENTATIONS,
        "rows": {k: int(len(v)) for k, v in parts.items()},
        "removed_repeat_students": removed,
        "positive_rate": {k: round(float(v[config.TARGET].mean()), 4) for k, v in parts.items()},
    }
    return parts, info


# --------------------------------------------------------------------------- metrics
def cost_threshold(y, p) -> float:
    costs = [config.COST_FN * np.sum((p < t) & (y == 1)) +
             config.COST_FP * np.sum((p >= t) & (y == 0)) for t in THRESHOLDS]
    return float(THRESHOLDS[int(np.argmin(costs))])


def metrics(y, p, t) -> dict:
    y = np.asarray(y)
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "roc_auc": round(float(roc_auc_score(y, p)), 4) if both else None,
        "pr_auc": round(float(average_precision_score(y, p)), 4) if both else None,
        "brier": round(float(brier_score_loss(y, p)), 4),
        "threshold": t,
        "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
        "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
        "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "f1": round(2 * tp / (2 * tp + fp + fn), 4) if tp else 0.0,
        "accuracy": round((tp + tn) / len(y), 4),
        "cost": float(config.COST_FN * fn + config.COST_FP * fp),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def subgroup_audit(df: pd.DataFrame, p: np.ndarray, t: float) -> list[dict]:
    rows = []
    y = df[config.TARGET].to_numpy()
    for col in config.SUBGROUP_COLUMNS:
        for level, idx in df.groupby(col, dropna=False).indices.items():
            m = metrics(y[idx], p[idx], t)
            rows.append({"attribute": col, "group": str(level), "n": m["n"],
                         "prevalence": round(float(y[idx].mean()), 4),
                         "recall": m["recall"], "precision": m["precision"],
                         "fpr": m["fpr"], "roc_auc": m["roc_auc"]})
    return rows


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- per cutoff
def run_cutoff(df_k: pd.DataFrame, k: int):
    parts, split_info = make_split(df_k)
    Xtr, ytr = parts["train"], parts["train"][config.TARGET].to_numpy()
    Xva, yva = parts["val"], parts["val"][config.TARGET].to_numpy()
    Xte, yte = parts["test"], parts["test"][config.TARGET].to_numpy()

    split_info["all_missing_in_train"] = [
        c for c in config.NUMERIC_FEATURES if Xtr[c].isna().all()]
    runs, chosen = [], {}
    for family, configs in candidate_models().items():
        best = None
        for params, est in configs:
            model = clone(est).fit(Xtr, ytr)
            p_val = model.predict_proba(Xva)[:, 1]
            auc = roc_auc_score(yva, p_val)
            runs.append({"cutoff_day": k, "model": family, "params": params,
                         "val_roc_auc": round(float(auc), 4)})
            if best is None or auc > best[0]:
                best = (auc, params, model, p_val)
        _, params, model, p_val = best
        t = cost_threshold(yva, p_val)                      # tuned on validation only
        p_test = model.predict_proba(Xte)[:, 1]             # test touched once, frozen model
        chosen[family] = {
            "params": params, "model": model, "threshold": t,
            "p_val": p_val, "p_test": p_test,
            "val": metrics(yva, p_val, t), "test": metrics(yte, p_test, t),
        }
    return parts, split_info, runs, chosen


# --------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    features = pd.read_parquet(config.FEATURES)
    data_hash = file_sha256(config.FEATURES)

    all_runs, curve, bundle, log_split = [], [], None, None
    for k in config.CUTOFF_DAYS:
        df_k = features[features["cutoff_day"] == k].reset_index(drop=True)
        parts, split_info, runs, chosen = run_cutoff(df_k, k)
        all_runs += runs

        ml = {n: c for n, c in chosen.items() if n not in BASELINES}
        best_name = max(ml, key=lambda n: ml[n]["val"]["roc_auc"])   # selected on validation
        for name, c in chosen.items():
            curve.append({"cutoff_day": k, "model": name, "params": c["params"],
                          "selected": name == best_name,
                          "val": c["val"], "test": c["test"]})
        print(f"Day {k:>3} | rows train/val/test {split_info['rows']} | " +
              " | ".join(f"{n}: val AUC {c['val']['roc_auc']}, test AUC {c['test']['roc_auc']}"
                         for n, c in chosen.items()))

        if k == config.DEFAULT_CUTOFF_DAY:
            log_split = split_info
            best = chosen[best_name]
            Xtr = parts["train"]
            numeric_ranges = {c: [float(np.nanmin(Xtr[c])), float(np.nanmax(Xtr[c]))]
                              for c in config.NUMERIC_FEATURES if Xtr[c].notna().any()}
            category_levels = {c: sorted(Xtr[c].dropna().astype(str).unique().tolist())
                               for c in config.CATEGORICAL_FEATURES}
            audit = subgroup_audit(parts["test"], best["p_test"], best["threshold"])

            pred_frames = []
            for split in ("val", "test"):
                cols = list(dict.fromkeys(
                    config.ENROLMENT_KEY + config.SUBGROUP_COLUMNS + [config.TARGET]))
                fr = parts[split][cols].copy()
                fr["split"] = split
                for name, c in chosen.items():
                    fr[f"p_{name}"] = c[f"p_{split}"]
                pred_frames.append(fr)
            pd.concat(pred_frames, ignore_index=True).to_parquet(config.PREDICTIONS, index=False)

            bundle = {
                "model": best["model"], "model_name": best_name, "params": best["params"],
                "threshold": best["threshold"], "cutoff_day": k,
                "feature_columns": config.FEATURE_COLUMNS,
                "categorical_features": config.CATEGORICAL_FEATURES,
                "numeric_features": config.NUMERIC_FEATURES,
                "numeric_ranges_train": numeric_ranges,
                "category_levels_train": category_levels,
                "split": split_info,
                "metrics": {n: {"val": c["val"], "test": c["test"]} for n, c in chosen.items()},
                "subgroup_audit_test": audit,
                "cost": {"fn": config.COST_FN, "fp": config.COST_FP},
                "data_hash": data_hash,
                "sklearn_version": sklearn.__version__,
                "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }

    joblib.dump(bundle, config.MODEL_BUNDLE)
    log = {
        "created_utc": bundle["created_utc"],
        "input_features_file": str(config.FEATURES.relative_to(config.ROOT)),
        "input_data_sha256": data_hash,
        "seed": config.SEED,
        "cost": bundle["cost"],
        "split_at_default_cutoff": log_split,
        "selected_model": {"cutoff_day": bundle["cutoff_day"], "model": bundle["model_name"],
                           "params": bundle["params"], "threshold": bundle["threshold"],
                           "val": bundle["metrics"][bundle["model_name"]]["val"],
                           "test": bundle["metrics"][bundle["model_name"]]["test"]},
        "cutoff_curve": curve,
        "all_validation_runs": all_runs,
        "subgroup_audit_test": bundle["subgroup_audit_test"],
        "seconds": round(time.time() - t0, 1),
    }
    config.EXPERIMENT_LOG.write_text(json.dumps(log, indent=2))
    sel = log["selected_model"]
    print(f"\nSelected at day {sel['cutoff_day']}: {sel['model']} {sel['params']} "
          f"threshold={sel['threshold']} | test AUC {sel['test']['roc_auc']}, "
          f"recall {sel['test']['recall']}, precision {sel['test']['precision']}")
    print(f"Saved {config.MODEL_BUNDLE.name}, {config.PREDICTIONS.name}, "
          f"{config.EXPERIMENT_LOG.name} ({log['seconds']}s)")


if __name__ == "__main__":
    main()
