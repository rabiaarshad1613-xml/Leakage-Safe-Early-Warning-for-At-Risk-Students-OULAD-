"""4-tab Streamlit dashboard for the OULAD early-warning pipeline.

Reads ONLY saved artifacts (features.parquet, prep_log.json, model_bundle.joblib,
predictions.parquet, experiment_log.json). The model is never retrained here.

Run from the repository root:
    streamlit run app.py
"""
import hashlib
import io
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src import config

st.set_page_config(page_title="OULAD Early Warning", layout="wide")

CAVEATS = [
    "Trained on 7 modules of one UK distance-learning university (2013-2014); "
    "other institutions, courses or years may behave differently.",
    "A score is a prompt for a supportive tutor contact, not a judgement about the student.",
    "Never use it for automatic deregistration, grading, admissions or funding decisions.",
    "Students with little online activity may study offline; low clicks are not proof of risk.",
    "Error rates differ between subgroups; check the subgroup audit before acting.",
]


# --------------------------------------------------------------------------- loaders
def require(paths):
    missing = [p for p in paths if not p.exists()]
    if missing:
        st.error("Missing outputs: " + ", ".join(p.name for p in missing) +
                 ".  Run:  `python src/prepare.py`  then  `python src/train.py`")
        st.stop()


@st.cache_data
def load_features():
    return pd.read_parquet(config.FEATURES)


@st.cache_data
def load_json(path_str):
    with open(path_str, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_predictions():
    return pd.read_parquet(config.PREDICTIONS)


@st.cache_resource
def load_bundle():
    return joblib.load(config.MODEL_BUNDLE)


@st.cache_data
def verify_raw_hashes():
    if not config.HASH_FILE.exists():
        return {}
    expected = json.loads(config.HASH_FILE.read_text())["files"]
    out = {}
    for name, h in expected.items():
        p = config.DATA_RAW / name
        if not p.exists():
            out[name] = False
            continue
        d = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                d.update(chunk)
        out[name] = d.hexdigest() == h
    return out


def confusion_at(y, p, t):
    y = np.asarray(y)
    pred = np.asarray(p) >= t
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return tp, fp, fn, tn


def rate_table(df, by):
    g = df.groupby(by, dropna=False, observed=True)[config.TARGET].agg(["sum", "count"]).reset_index()
    g.columns = [by, "at_risk", "n"]
    g["at_risk_rate"] = g["at_risk"] / g["n"]
    g[by] = g[by].astype(str)
    return g


require([config.FEATURES, config.PREP_LOG, config.MODEL_BUNDLE,
         config.PREDICTIONS, config.EXPERIMENT_LOG])
features = load_features()
prep_log = load_json(str(config.PREP_LOG))
exp_log = load_json(str(config.EXPERIMENT_LOG))
preds = load_predictions()
bundle = load_bundle()

st.title("Early Warning for At-Risk Students (OULAD)")
st.caption(f"Predicts Fail/Withdraw from behaviour before day *k* of a course. "
           f"Deployed model: **{bundle['model_name']}** at cutoff day "
           f"**{bundle['cutoff_day']}**, threshold **{bundle['threshold']}**.")

tab1, tab2, tab3, tab4 = st.tabs(
    ["1 - Data Health & Provenance", "2 - EDA & Slicing",
     "3 - Model & Decision Lab", "4 - Live Scoring"])

# =========================================================================== TAB 1
with tab1:
    st.subheader("Source & grain")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"- **Dataset:** Open University Learning Analytics Dataset (OULAD)\n"
            f"- **Citation:** {config.DATA_CITATION}\n"
            f"- **DOI:** {config.DATA_DOI}  -  **License:** {config.DATA_LICENSE}\n"
            f"- **Grain:** one row = one student x one module presentation, "
            f"features computed from events **before** the cutoff day\n"
            f"- **Prepared:** {prep_log['created_utc']}")
    with c2:
        raw = pd.DataFrame({"table": list(prep_log["raw_row_counts"]),
                            "rows": list(prep_log["raw_row_counts"].values())})
        st.dataframe(raw, hide_index=True, use_container_width=True)

    st.subheader("Row reconciliation (no silent row loss)")
    recon = pd.DataFrame(prep_log["row_reconciliation"]).T.reset_index(names="cutoff")
    st.dataframe(recon, hide_index=True, use_container_width=True)
    long = recon.melt(id_vars="cutoff",
                      value_vars=["studentInfo_rows", "after_joins", "final_rows"],
                      var_name="stage", value_name="rows")
    fig = px.bar(long, x="cutoff", y="rows", color="stage", barmode="group",
                 title="Enrolments at each preparation stage")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Integrity audit (counted, never dropped)")
    audit = pd.DataFrame({"check": list(prep_log["integrity_audit"]),
                          "count": list(prep_log["integrity_audit"].values())})
    st.dataframe(audit, hide_index=True, use_container_width=True)

    st.subheader("Data contract checks")
    k_sel = st.selectbox("Cutoff day for checks & missingness", config.CUTOFF_DAYS,
                         index=config.CUTOFF_DAYS.index(config.DEFAULT_CUTOFF_DAY),
                         key="health_k")
    fk = features[features["cutoff_day"] == k_sel]
    hashes = verify_raw_hashes()
    checks = [
        ("Raw files match recorded SHA-256 hashes", bool(hashes) and all(hashes.values())),
        ("All feature columns present", set(config.FEATURE_COLUMNS) <= set(fk.columns)),
        ("Primary key (enrolment) unique", not fk.duplicated(config.ENROLMENT_KEY).any()),
        ("No leakage column used as a feature",
         not set(config.LEAKAGE_COLUMNS) & set(config.FEATURE_COLUMNS)),
        ("Count features non-negative",
         bool((fk[["clicks_total", "active_days", "n_submitted"]] >= 0).all().all())),
        ("submit_rate within [0, 1]", bool(fk["submit_rate"].dropna().between(0, 1).all())),
        ("mean_score within [0, 100]", bool(fk["mean_score"].dropna().between(0, 100).all())),
        ("No score fabricated for non-submitters",
         bool(fk.loc[fk["n_submitted"] == 0, "mean_score"].isna().all())),
    ]
    st.dataframe(pd.DataFrame({"check": [c for c, _ in checks],
                               "result": ["PASS" if ok else "FAIL" for _, ok in checks]}),
                 hide_index=True, use_container_width=True)

    st.subheader("Missingness by column")
    miss = (fk[config.FEATURE_COLUMNS].isna().mean() * 100).round(2)
    miss = miss[miss > 0].sort_values(ascending=False).reset_index()
    miss.columns = ["column", "missing_%"]
    if miss.empty:
        st.success("No missing values in feature columns at this cutoff.")
    else:
        fig = px.bar(miss, x="missing_%", y="column", orientation="h",
                     range_x=[0, 100], title=f"Missing values at day {k_sel} "
                     f"(n = {len(fk):,} enrolments)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("mean_score / submit_rate are missing when nothing was due or submitted "
                   "before the cutoff: kept as NaN, imputed inside the train-only pipeline.")

# =========================================================================== TAB 2
with tab2:
    f1, f2, f3, f4 = st.columns(4)
    k = f1.selectbox("Cutoff day", config.CUTOFF_DAYS,
                     index=config.CUTOFF_DAYS.index(config.DEFAULT_CUTOFF_DAY), key="eda_k")
    mods = sorted(features["code_module"].dropna().unique())
    sel_mods = f2.multiselect("Module", mods, default=mods)
    pres = sorted(features["code_presentation"].dropna().unique())
    sel_pres = f3.multiselect("Presentation", pres, default=pres)
    attr = f4.selectbox("Slice by", config.SUBGROUP_COLUMNS + ["highest_education", "region"])

    d = features[(features["cutoff_day"] == k) & features["code_module"].isin(sel_mods)
                 & features["code_presentation"].isin(sel_pres)]
    if d.empty:
        st.warning("No enrolments match these filters.")
    else:
        n = len(d)
        n_risk = int(d[config.TARGET].sum())
        n_inactive = int((d["active_days"] == 0).sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Enrolments", f"{n:,}")
        m2.metric("At risk (Fail/Withdrawn)", f"{n_risk / n:.1%}", help=f"{n_risk:,} of {n:,}")
        m3.metric(f"No VLE activity before day {k}", f"{n_inactive / n:.1%}",
                  help=f"{n_inactive:,} of {n:,}")
        m4.metric("Median clicks so far", f"{d['clicks_total'].median():,.0f}")

        c1, c2 = st.columns(2)
        with c1:
            if n < 10:
                st.info("Too few enrolments for a decile chart.")
            else:
                dd = d.copy()
                dd["clicks_decile"] = pd.qcut(dd["clicks_total"].rank(method="first"), 10,
                                              labels=[f"D{i}" for i in range(1, 11)])
                t = rate_table(dd, "clicks_decile")
                fig = px.bar(t, x="clicks_decile", y="at_risk_rate", range_y=[0, 1],
                             hover_data=["at_risk", "n"],
                             title=f"At-risk rate by clicks decile (D1 = fewest), day {k}")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)
        with c2:
            t = rate_table(d, attr)
            fig = px.bar(t, x=attr, y="at_risk_rate", range_y=[0, 1], text="n",
                         hover_data=["at_risk", "n"],
                         title=f"At-risk rate by {attr} (bar label = n)")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            dd = d.assign(outcome=d["final_result"].fillna("Unknown"))
            fig = px.box(dd, x="outcome", y="active_days", points=False,
                         title=f"Active days before day {k} by final result",
                         category_orders={"outcome": ["Distinction", "Pass", "Fail", "Withdrawn"]})
            st.plotly_chart(fig, use_container_width=True)
        with c4:
            sub = d.dropna(subset=["submit_rate"])
            if sub.empty:
                st.info(f"No assessment was due before day {k}, so submission behaviour "
                        "is not yet observable.")
            else:
                sub = sub.assign(submitted_all=np.where(sub["submit_rate"] >= 1,
                                                        "all due work submitted",
                                                        "missed some due work"))
                t = rate_table(sub, "submitted_all")
                fig = px.bar(t, x="submitted_all", y="at_risk_rate", range_y=[0, 1], text="n",
                             title="At-risk rate by submission behaviour (bar label = n)")
                fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(fig, use_container_width=True)

# =========================================================================== TAB 3
with tab3:
    st.subheader(f"Baselines vs models (cutoff day {bundle['cutoff_day']}, "
                 f"each threshold tuned on validation)")
    rows = []
    for name, m in bundle["metrics"].items():
        for split in ("val", "test"):
            r = m[split]
            rows.append({"model": name, "split": split, "ROC-AUC": r["roc_auc"],
                         "PR-AUC": r["pr_auc"], "Brier": r["brier"],
                         "threshold": r["threshold"], "precision": r["precision"],
                         "recall": r["recall"], "F1": r["f1"], "n": r["n"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    curve = pd.DataFrame([{"cutoff_day": c["cutoff_day"], "model": c["model"],
                           "test ROC-AUC": c["test"]["roc_auc"]} for c in exp_log["cutoff_curve"]])
    fig = px.line(curve, x="cutoff_day", y="test ROC-AUC", color="model", markers=True,
                  range_y=[0.4, 1.0], title="How early can we predict? Test ROC-AUC by cutoff day")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Decision lab")
    families = [c[2:] for c in preds.columns if c.startswith("p_")]
    l1, l2, l3 = st.columns(3)
    fam = l1.selectbox("Model", families, index=families.index(bundle["model_name"]))
    split = l2.radio("Split", ["val", "test"], horizontal=True)
    default_t = float(bundle["metrics"][fam]["val"]["threshold"])
    t = l3.slider("Decision threshold", 0.01, 0.99, default_t, 0.01)

    ps = preds[preds["split"] == split]
    y, p = ps[config.TARGET].to_numpy(), ps[f"p_{fam}"].to_numpy()
    tp, fp, fn, tn = confusion_at(y, p, t)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    cost = config.COST_FN * fn + config.COST_FP * fp
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flagged students", f"{tp + fp:,} of {len(y):,}")
    k2.metric("Precision", f"{prec:.1%}", help=f"{tp} of {tp + fp} flagged are truly at risk")
    k3.metric("Recall", f"{rec:.1%}", help=f"{tp} of {tp + fn} at-risk students caught")
    k4.metric("Cost", f"{cost:,.0f}", help=f"{config.COST_FN:g} x missed + "
              f"{config.COST_FP:g} x unnecessary contact")

    c1, c2 = st.columns(2)
    with c1:
        cm = np.array([[tn, fp], [fn, tp]])
        fig = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                        x=["predicted OK", "predicted at risk"],
                        y=["actually OK", "actually at risk"],
                        title=f"Confusion matrix ({split}, threshold {t:.2f})")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
        tr = []
        for g in grid:
            a, b, c_, _ = confusion_at(y, p, g)
            tr.append({"threshold": g, "precision": a / (a + b) if a + b else np.nan,
                       "recall": a / (a + c_) if a + c_ else np.nan})
        trd = pd.DataFrame(tr).melt(id_vars="threshold", var_name="metric", value_name="value")
        fig = px.line(trd, x="threshold", y="value", color="metric", range_y=[0, 1],
                      title="Precision / recall trade-off")
        fig.add_vline(x=t, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Subgroup error audit")
    attr3 = st.selectbox("Audit attribute", config.SUBGROUP_COLUMNS, key="audit_attr")
    rows = []
    for level, grp in ps.groupby(attr3, dropna=False):
        a, b, c_, d_ = confusion_at(grp[config.TARGET], grp[f"p_{fam}"], t)
        rows.append({attr3: str(level), "n": len(grp),
                     "prevalence": grp[config.TARGET].mean(),
                     "recall": a / (a + c_) if a + c_ else np.nan,
                     "precision": a / (a + b) if a + b else np.nan,
                     "false_positive_rate": b / (b + d_) if b + d_ else np.nan})
    aud = pd.DataFrame(rows)
    st.dataframe(aud.round(3), hide_index=True, use_container_width=True)
    fig = px.bar(aud, x=attr3, y="recall", text="n", range_y=[0, 1],
                 title=f"Recall by {attr3} (bar label = n)")
    st.plotly_chart(fig, use_container_width=True)

# =========================================================================== TAB 4
with tab4:
    st.subheader("Score a student with the saved model")
    st.caption(f"Model loaded from `{config.MODEL_BUNDLE.relative_to(config.ROOT)}` "
               f"(created {bundle['created_utc']}). Inputs describe the student's activity "
               f"**before day {bundle['cutoff_day']}**. Leave a number blank if unknown.")
    ranges = bundle["numeric_ranges_train"]
    levels = bundle["category_levels_train"]
    ref = features[features["cutoff_day"] == bundle["cutoff_day"]]
    medians = ref[config.NUMERIC_FEATURES].median(numeric_only=True)

    def validate(row: dict) -> list[str]:
        w = []
        for c in config.NUMERIC_FEATURES:
            v = row.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                continue
            if c in ranges and not (ranges[c][0] <= v <= ranges[c][1]):
                w.append(f"{c} = {v:g} is outside the training range "
                         f"[{ranges[c][0]:g}, {ranges[c][1]:g}]; the score is an extrapolation.")
        for c in ["clicks_total", "clicks_last7", "clicks_prev7", "active_days",
                  "n_submitted", "n_late", "n_assessments_due"]:
            v = row.get(c)
            if v is not None and not pd.isna(v) and v < 0:
                w.append(f"{c} cannot be negative.")
        if not pd.isna(row.get("submit_rate")) and not 0 <= row["submit_rate"] <= 1:
            w.append("submit_rate must be between 0 and 1.")
        if not pd.isna(row.get("mean_score")) and not 0 <= row["mean_score"] <= 100:
            w.append("mean_score must be between 0 and 100.")
        if (not pd.isna(row.get("clicks_last7")) and not pd.isna(row.get("clicks_total"))
                and row["clicks_last7"] > row["clicks_total"]):
            w.append("clicks_last7 cannot exceed clicks_total.")
        if (not pd.isna(row.get("active_days")) and
                row["active_days"] > bundle["cutoff_day"] + 30):
            w.append("active_days is larger than the number of days observed.")
        for c in config.CATEGORICAL_FEATURES:
            v = row.get(c)
            if v is None or v == "" or (not isinstance(v, str) and pd.isna(v)):
                continue
            if str(v) not in levels.get(c, []):
                w.append(f"{c} = '{v}' was not seen in training; it is treated as unknown.")
        return w

    mode = st.radio("Input", ["Form", "CSV upload"], horizontal=True)
    if mode == "Form":
        with st.form("score_form"):
            cols = st.columns(3)
            row = {}
            for i, c in enumerate(config.CATEGORICAL_FEATURES):
                row[c] = cols[i % 3].selectbox(c, levels.get(c, []) or ["Unknown"], key=f"f_{c}")
            for i, c in enumerate(config.NUMERIC_FEATURES):
                default = None if pd.isna(medians.get(c, np.nan)) else float(medians[c])
                row[c] = cols[i % 3].number_input(c, value=default, key=f"f_{c}",
                                                  format="%.2f")
            submitted = st.form_submit_button("Score")
        if submitted:
            row = {c: (np.nan if v is None else v) for c, v in row.items()}
            warns = validate(row)
            hard = [w for w in warns if "cannot" in w or "must be" in w]
            for w in warns:
                (st.error if w in hard else st.warning)(w)
            if hard:
                st.error("Fix the invalid inputs above before scoring.")
            else:
                prob = float(bundle["model"].predict_proba(pd.DataFrame([row]))[:, 1][0])
                flagged = prob >= bundle["threshold"]
                r1, r2 = st.columns(2)
                r1.metric("Predicted risk of Fail/Withdraw", f"{prob:.1%}")
                r2.metric("Decision", "FLAG for tutor contact" if flagged else "No action",
                          help=f"threshold {bundle['threshold']}")
    else:
        st.caption("CSV needs the feature columns: " + ", ".join(config.FEATURE_COLUMNS))
        template = ref[config.FEATURE_COLUMNS].head(5)
        st.download_button("Download a template CSV (5 example rows)",
                           template.to_csv(index=False), "scoring_template.csv")
        up = st.file_uploader("Upload CSV", type="csv")
        if up is not None:
            df_up = pd.read_csv(io.BytesIO(up.getvalue()))
            missing = [c for c in config.FEATURE_COLUMNS if c not in df_up.columns]
            if missing:
                st.warning("Missing columns (treated as unknown): " + ", ".join(missing))
            out = df_up.copy()
            warn_lists = [validate(r) for r in df_up.to_dict("records")]
            invalid = np.array([any("cannot" in w or "must be" in w for w in ws)
                                for ws in warn_lists])
            out["risk"] = bundle["model"].predict_proba(df_up)[:, 1]
            out.loc[invalid, "risk"] = np.nan                      # impossible inputs: no score
            out["decision"] = np.where(invalid, "INVALID INPUT",
                                       np.where(out["risk"] >= bundle["threshold"],
                                                "FLAG", "no action"))
            out["warnings"] = [" | ".join(ws) for ws in warn_lists]
            if invalid.any():
                st.error(f"{int(invalid.sum())} row(s) have impossible values and were not scored.")
            st.dataframe(out, use_container_width=True)
            st.download_button("Download scored CSV", out.to_csv(index=False), "scored.csv")

    st.subheader("Scope & caveats (from SYSTEM_CARD.md)")
    for c in CAVEATS:
        st.markdown(f"- {c}")
