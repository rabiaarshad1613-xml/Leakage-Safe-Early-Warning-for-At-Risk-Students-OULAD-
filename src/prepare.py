"""Build the leakage-safe early-warning feature table from the raw OULAD tables.

For every cutoff day k in config.CUTOFF_DAYS we produce one row per enrolment
(student x module presentation) that is still registered at day k, using ONLY
events dated before day k. Output: outputs/features.parquet (long format, with
a `cutoff_day` column) and outputs/prep_log.json (row reconciliation).

Run from the repository root:
    python src/prepare.py
"""
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config  # noqa: E402

KEY = ", ".join(config.ENROLMENT_KEY)


# --------------------------------------------------------------------------- load
def _sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def load_tables(con) -> dict:
    """Read every raw CSV with DuckDB. Missing codes ('?' and '') become SQL NULL
    at read time, so nothing is silently turned into 0 or NaN."""
    nulls = "[" + ", ".join(f"'{m}'" for m in config.MISSING_CODES) + "]"
    counts = {}
    for name, path in config.RAW_TABLES.items():
        if name == "studentVle":   # 10M rows: give explicit types, skip type sniffing
            src = (f"read_csv('{_sql_path(path)}', header = true, nullstr = {nulls}, columns = {{"
                   "'code_module': 'VARCHAR', 'code_presentation': 'VARCHAR', "
                   "'id_student': 'BIGINT', 'id_site': 'BIGINT', "
                   "'date': 'INTEGER', 'sum_click': 'INTEGER'})")
        else:
            src = f"read_csv('{_sql_path(path)}', header = true, nullstr = {nulls})"
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {src}")
        counts[name] = con.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
    return counts


# --------------------------------------------------------------------------- audits
def integrity_audit(con) -> dict:
    """Counts that must be reported, never silently dropped."""
    q = lambda sql: con.execute(sql).fetchone()[0]  # noqa: E731
    return {
        "studentVle_orphan_site_rows": q("""
            SELECT COUNT(*) FROM studentVle s
            WHERE NOT EXISTS (SELECT 1 FROM vle v WHERE v.id_site = s.id_site)"""),
        "studentVle_orphan_enrolment_rows": q("""
            SELECT COUNT(*) FROM studentVle s
            WHERE NOT EXISTS (
                SELECT 1 FROM studentInfo i
                WHERE i.code_module = s.code_module
                  AND i.code_presentation = s.code_presentation
                  AND i.id_student = s.id_student)"""),
        "studentVle_exact_duplicate_rows": q("""
            SELECT COALESCE(SUM(n - 1), 0) FROM (
                SELECT COUNT(*) AS n FROM studentVle
                GROUP BY code_module, code_presentation, id_student, id_site, date, sum_click
                HAVING COUNT(*) > 1)"""),
        "studentAssessment_banked_rows": q(
            "SELECT COUNT(*) FROM studentAssessment WHERE is_banked = 1"),
        "studentInfo_imd_band_missing": q(
            "SELECT COUNT(*) FROM studentInfo WHERE imd_band IS NULL"),
    }


# --------------------------------------------------------------------------- features
def features_at_cutoff(con, k: int) -> tuple[pd.DataFrame, dict]:
    k = int(k)
    sql = f"""
    WITH enrol AS (            -- grain: one enrolment; many-to-one LEFT JOINs keep row count
        SELECT si.*, r.date_registration, r.date_unregistration,
               c.module_presentation_length
        FROM studentInfo si
        LEFT JOIN studentRegistration r USING ({KEY})
        LEFT JOIN courses c USING (code_module, code_presentation)
    ),
    vle_k AS (                 -- ONLY clicks strictly before the cutoff day
        SELECT s.*, v.activity_type
        FROM studentVle s LEFT JOIN vle v ON v.id_site = s.id_site
        WHERE s.date < {k}
    ),
    clicks AS (
        SELECT {KEY},
            SUM(sum_click)                                                   AS clicks_total,
            SUM(CASE WHEN date < 0 THEN sum_click ELSE 0 END)                AS clicks_prestart,
            SUM(CASE WHEN date >= {k} - 7 THEN sum_click ELSE 0 END)         AS clicks_last7,
            SUM(CASE WHEN date >= {k} - 14 AND date < {k} - 7
                     THEN sum_click ELSE 0 END)                              AS clicks_prev7,
            COUNT(DISTINCT date)                                             AS active_days,
            COUNT(DISTINCT id_site)                                          AS distinct_sites,
            SUM(CASE WHEN activity_type = 'forumng'   THEN sum_click ELSE 0 END) AS clicks_forum,
            SUM(CASE WHEN activity_type = 'quiz'      THEN sum_click ELSE 0 END) AS clicks_quiz,
            SUM(CASE WHEN activity_type = 'oucontent' THEN sum_click ELSE 0 END) AS clicks_content,
            SUM(CASE WHEN activity_type = 'resource'  THEN sum_click ELSE 0 END) AS clicks_resource,
            MAX(date)                                                        AS last_active_day
        FROM vle_k GROUP BY {KEY}
    ),
    gaps AS (                  -- gap-aware: longest run of inactive days between active days
        SELECT {KEY}, MAX(date - prev_date) - 1 AS max_gap_days
        FROM (
            SELECT {KEY}, date,
                   LAG(date) OVER (PARTITION BY {KEY} ORDER BY date) AS prev_date
            FROM (SELECT DISTINCT {KEY}, date FROM vle_k)
        ) GROUP BY {KEY}
    ),
    due AS (                   -- non-exam assessments whose deadline passed before the cutoff
        SELECT code_module, code_presentation, COUNT(*) AS n_due
        FROM assessments
        WHERE date IS NOT NULL AND date < {k} AND assessment_type <> 'Exam'
        GROUP BY code_module, code_presentation
    ),
    subs AS (                  -- submissions made before the cutoff (banked scores excluded)
        SELECT a.code_module, a.code_presentation, sa.id_student,
               COUNT(*)                                                 AS n_submitted,
               SUM(CASE WHEN sa.date_submitted > a.date THEN 1 ELSE 0 END) AS n_late,
               AVG(sa.score)                                            AS mean_score
        FROM studentAssessment sa
        JOIN assessments a USING (id_assessment)
        WHERE a.date IS NOT NULL AND a.date < {k} AND a.assessment_type <> 'Exam'
          AND sa.date_submitted < {k} AND sa.is_banked = 0
        GROUP BY a.code_module, a.code_presentation, sa.id_student
    )
    SELECT
        e.code_module, e.code_presentation, e.id_student, {k} AS cutoff_day,
        e.gender, e.region, e.highest_education,
        COALESCE(e.imd_band, 'Unknown') AS imd_band,     -- explicit category, documented
        e.age_band, e.disability,
        e.num_of_prev_attempts, e.studied_credits, e.date_registration,
        e.module_presentation_length,
        -- counts: no logged activity is a genuine observed zero (see DATA_CONTRACT.md)
        COALESCE(c.clicks_total, 0)     AS clicks_total,
        COALESCE(c.clicks_prestart, 0)  AS clicks_prestart,
        COALESCE(c.clicks_last7, 0)     AS clicks_last7,
        COALESCE(c.clicks_prev7, 0)     AS clicks_prev7,
        COALESCE(c.clicks_last7, 0) - COALESCE(c.clicks_prev7, 0) AS clicks_trend,
        COALESCE(c.active_days, 0)      AS active_days,
        COALESCE(c.distinct_sites, 0)   AS distinct_sites,
        COALESCE(c.clicks_forum, 0)     AS clicks_forum,
        COALESCE(c.clicks_quiz, 0)      AS clicks_quiz,
        COALESCE(c.clicks_content, 0)   AS clicks_content,
        COALESCE(c.clicks_resource, 0)  AS clicks_resource,
        -- undefined values stay NULL (imputed later, inside the train-only pipeline)
        {k} - c.last_active_day         AS days_since_last_active,
        g.max_gap_days,
        COALESCE(d.n_due, 0)            AS n_assessments_due,
        COALESCE(s.n_submitted, 0)      AS n_submitted,
        COALESCE(s.n_late, 0)           AS n_late,
        s.mean_score,
        CASE WHEN COALESCE(d.n_due, 0) > 0
             THEN COALESCE(s.n_submitted, 0) * 1.0 / d.n_due END AS submit_rate,
        e.final_result,                                   -- kept for the dashboard; never a feature
        CASE WHEN e.final_result IN ('Fail', 'Withdrawn') THEN 1 ELSE 0 END AS {config.TARGET}
    FROM enrol e
    LEFT JOIN clicks c USING ({KEY})
    LEFT JOIN gaps   g USING ({KEY})
    LEFT JOIN due    d USING (code_module, code_presentation)
    LEFT JOIN subs   s USING ({KEY})
    -- students who had already unregistered before day k: outcome already known -> excluded
    WHERE e.date_unregistration IS NULL OR e.date_unregistration >= {k}
    ORDER BY {KEY}
    """
    df = con.execute(sql).df()

    n_info = con.execute("SELECT COUNT(*) FROM studentInfo").fetchone()[0]
    n_joined = con.execute(f"""
        SELECT COUNT(*) FROM studentInfo si
        LEFT JOIN studentRegistration r USING ({KEY})
        LEFT JOIN courses c USING (code_module, code_presentation)""").fetchone()[0]
    if n_joined != n_info:
        raise RuntimeError(f"Join fan-out at k={k}: {n_info} -> {n_joined} rows")
    n_withdrawn = n_info - len(df)
    if df.duplicated(config.ENROLMENT_KEY).any():
        raise RuntimeError(f"Duplicate enrolments in features at k={k}")

    recon = {
        "studentInfo_rows": n_info,
        "after_joins": n_joined,
        "excluded_unregistered_before_cutoff": n_withdrawn,
        "final_rows": len(df),
        "at_risk_rate": round(float(df[config.TARGET].mean()), 4) if len(df) else None,
    }
    return df, recon


# --------------------------------------------------------------------------- main
def main() -> None:
    t0 = time.time()
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    print("Loading raw tables ...")
    raw_counts = load_tables(con)
    for n, c in raw_counts.items():
        print(f"  {n:<20} {c:>12,} rows")

    audit = integrity_audit(con)
    print("Integrity audit:")
    for n, c in audit.items():
        print(f"  {n:<36} {c:>10,}")

    frames, recon = [], {}
    for k in config.CUTOFF_DAYS:
        df, r = features_at_cutoff(con, k)
        frames.append(df)
        recon[f"day_{k}"] = r
        print(f"Cutoff day {k:>3}: {r['studentInfo_rows']:,} enrolments -> "
              f"-{r['excluded_unregistered_before_cutoff']:,} already withdrawn -> "
              f"{r['final_rows']:,} rows (at-risk {r['at_risk_rate']})")

    features = pd.concat(frames, ignore_index=True)
    features.to_parquet(config.FEATURES, index=False)

    log = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "raw_row_counts": raw_counts,
        "integrity_audit": audit,
        "row_reconciliation": recon,
        "output": str(config.FEATURES.relative_to(config.ROOT)),
        "output_rows": len(features),
        "output_columns": list(features.columns),
        "seconds": round(time.time() - t0, 1),
    }
    config.PREP_LOG.write_text(json.dumps(log, indent=2))
    print(f"Saved {len(features):,} rows -> {config.FEATURES.relative_to(config.ROOT)} "
          f"({log['seconds']}s)")


if __name__ == "__main__":
    main()
