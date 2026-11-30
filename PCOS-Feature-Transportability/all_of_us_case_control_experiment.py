"""Run the first leakage-safe All of Us PCOS case-control experiment.

Run only inside the All of Us Researcher Workbench. Participant-level rows are
kept in memory and are never written to disk. The only saved output is one
aggregate JSON report containing cohort counts, feature availability, feature
distributions, and model performance.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_gbq
from google.cloud import bigquery
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


OUTPUT_FILE = Path("all_of_us_case_control_results.json")
RANDOM_SEED = 42
FEATURES = ["age_at_index", "bmi", "systolic_bp", "diastolic_bp"]


ANALYTIC_SQL = r"""
WITH
pcos_concepts AS (
  SELECT descendant AS concept_id
  FROM `wb-affable-acorn-7941.R2025Q4R6_index_060426`.T_HAD_conditionConcept_default
  WHERE ancestor = 40443308
  UNION DISTINCT
  SELECT 40443308
),
female_people AS (
  SELECT p.person_id, DATE(p.birth_datetime) AS birth_date
  FROM `wb-affable-acorn-7941.R2025Q4R6`.person AS p
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sab
    ON sab.concept_id = p.sex_at_birth_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS gender
    ON gender.concept_id = p.gender_concept_id
  WHERE LOWER(COALESCE(sab.concept_name, '')) LIKE '%female%'
     OR LOWER(COALESCE(gender.concept_name, '')) = 'female'
),
first_pcos AS (
  SELECT
    co.person_id,
    MIN(COALESCE(co.condition_start_date, DATE(co.condition_start_datetime))) AS index_date
  FROM `wb-affable-acorn-7941.R2025Q4R6`.condition_occurrence AS co
  WHERE co.condition_concept_id IN (SELECT concept_id FROM pcos_concepts)
  GROUP BY co.person_id
),
ranked_observation_periods AS (
  SELECT
    op.person_id,
    op.observation_period_start_date AS op_start,
    op.observation_period_end_date AS op_end,
    ROW_NUMBER() OVER (
      PARTITION BY op.person_id
      ORDER BY DATE_DIFF(op.observation_period_end_date,
                         op.observation_period_start_date, DAY) DESC,
               op.observation_period_end_date DESC
    ) AS rn
  FROM `wb-affable-acorn-7941.R2025Q4R6`.observation_period AS op
  WHERE DATE_DIFF(op.observation_period_end_date,
                  op.observation_period_start_date, DAY) >= 730
),
longest_observation_period AS (
  SELECT person_id, op_start, op_end
  FROM ranked_observation_periods
  WHERE rn = 1
),
case_candidates AS (
  SELECT
    fp.person_id,
    p.index_date,
    DATE_DIFF(p.index_date, fp.birth_date, YEAR)
      - IF(FORMAT_DATE('%m%d', p.index_date) < FORMAT_DATE('%m%d', fp.birth_date), 1, 0)
      AS age_at_index,
    op.op_start,
    op.op_end
  FROM female_people AS fp
  JOIN first_pcos AS p USING (person_id)
  JOIN longest_observation_period AS op USING (person_id)
  WHERE op.op_start <= DATE_SUB(p.index_date, INTERVAL 730 DAY)
    AND op.op_end >= p.index_date
),
control_candidates AS (
  SELECT
    fp.person_id,
    DATE_ADD(
      op.op_start,
      INTERVAL 730 + MOD(
        ABS(FARM_FINGERPRINT(CAST(fp.person_id AS STRING))),
        GREATEST(DATE_DIFF(op.op_end, op.op_start, DAY) - 729, 1)
      ) DAY
    ) AS index_date,
    fp.birth_date
  FROM female_people AS fp
  JOIN longest_observation_period AS op USING (person_id)
  WHERE NOT EXISTS (
    SELECT 1
    FROM first_pcos AS p
    WHERE p.person_id = fp.person_id
  )
),
control_with_age AS (
  SELECT
    person_id,
    index_date,
    DATE_DIFF(index_date, birth_date, YEAR)
      - IF(FORMAT_DATE('%m%d', index_date) < FORMAT_DATE('%m%d', birth_date), 1, 0)
      AS age_at_index
  FROM control_candidates
),
pregnancy_condition_events AS (
  SELECT
    co.person_id,
    COALESCE(co.condition_start_date, DATE(co.condition_start_datetime)) AS event_date
  FROM `wb-affable-acorn-7941.R2025Q4R6`.condition_occurrence AS co
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = co.condition_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = co.condition_source_concept_id
  WHERE REGEXP_CONTAINS(
          LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))),
          r'pregnan|gestation'
        )
    AND NOT REGEXP_CONTAINS(
          LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))),
          r'family history|history of|screen|test'
        )
),
eligible_cases AS (
  SELECT c.person_id, c.index_date, c.age_at_index
  FROM case_candidates AS c
  WHERE c.age_at_index BETWEEN 18 AND 45
    AND NOT EXISTS (
      SELECT 1
      FROM pregnancy_condition_events AS pe
      WHERE pe.person_id = c.person_id
        AND pe.event_date BETWEEN DATE_SUB(c.index_date, INTERVAL 280 DAY)
                              AND DATE_ADD(c.index_date, INTERVAL 7 DAY)
    )
),
eligible_controls AS (
  SELECT c.person_id, c.index_date, c.age_at_index
  FROM control_with_age AS c
  WHERE c.age_at_index BETWEEN 18 AND 45
    AND NOT EXISTS (
      SELECT 1
      FROM pregnancy_condition_events AS pe
      WHERE pe.person_id = c.person_id
        AND pe.event_date BETWEEN DATE_SUB(c.index_date, INTERVAL 280 DAY)
                              AND DATE_ADD(c.index_date, INTERVAL 7 DAY)
    )
),
case_strata AS (
  SELECT
    age_at_index,
    EXTRACT(YEAR FROM index_date) AS index_year,
    COUNT(*) AS n_cases
  FROM eligible_cases
  GROUP BY age_at_index, index_year
),
ranked_controls AS (
  SELECT
    c.*,
    ROW_NUMBER() OVER (
      PARTITION BY c.age_at_index, EXTRACT(YEAR FROM c.index_date)
      ORDER BY FARM_FINGERPRINT(CONCAT(CAST(c.person_id AS STRING), ':', CAST(@seed AS STRING)))
    ) AS control_rank,
    s.n_cases
  FROM eligible_controls AS c
  JOIN case_strata AS s
    ON s.age_at_index = c.age_at_index
   AND s.index_year = EXTRACT(YEAR FROM c.index_date)
),
selected_controls AS (
  SELECT person_id, index_date, age_at_index
  FROM ranked_controls
  WHERE control_rank <= 4 * n_cases
),
analytic_people AS (
  SELECT person_id, index_date, age_at_index, 1 AS pcos_label
  FROM eligible_cases
  UNION ALL
  SELECT person_id, index_date, age_at_index, 0 AS pcos_label
  FROM selected_controls
),
measurement_candidates AS (
  SELECT
    a.person_id,
    CASE
      WHEN REGEXP_CONTAINS(LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))),
                           r'body mass index|(^|[^a-z])bmi([^a-z]|$)')
        AND m.value_as_number BETWEEN 10 AND 100 THEN 'bmi'
      WHEN REGEXP_CONTAINS(LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))),
                           r'systolic blood pressure')
        AND m.value_as_number BETWEEN 60 AND 260 THEN 'systolic_bp'
      WHEN REGEXP_CONTAINS(LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))),
                           r'diastolic blood pressure')
        AND m.value_as_number BETWEEN 30 AND 160 THEN 'diastolic_bp'
    END AS feature,
    m.value_as_number AS feature_value,
    COALESCE(m.measurement_date, DATE(m.measurement_datetime)) AS measurement_date,
    m.measurement_datetime,
    m.measurement_id
  FROM analytic_people AS a
  JOIN `wb-affable-acorn-7941.R2025Q4R6`.measurement AS m
    ON m.person_id = a.person_id
   AND COALESCE(m.measurement_date, DATE(m.measurement_datetime))
       BETWEEN DATE_SUB(a.index_date, INTERVAL 730 DAY)
           AND DATE_SUB(a.index_date, INTERVAL 1 DAY)
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = m.measurement_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = m.measurement_source_concept_id
  WHERE m.value_as_number IS NOT NULL
),
latest_measurement AS (
  SELECT person_id, feature, feature_value
  FROM measurement_candidates
  WHERE feature IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY person_id, feature
    ORDER BY measurement_date DESC, measurement_datetime DESC, measurement_id DESC
  ) = 1
),
wide_measurements AS (
  SELECT
    person_id,
    MAX(IF(feature = 'bmi', feature_value, NULL)) AS bmi,
    MAX(IF(feature = 'systolic_bp', feature_value, NULL)) AS systolic_bp,
    MAX(IF(feature = 'diastolic_bp', feature_value, NULL)) AS diastolic_bp
  FROM latest_measurement
  GROUP BY person_id
)
SELECT
  a.person_id,
  a.pcos_label,
  a.index_date,
  a.age_at_index,
  w.bmi,
  w.systolic_bp,
  w.diastolic_bp
FROM analytic_people AS a
LEFT JOIN wide_measurements AS w USING (person_id)
"""


def query_config(dry_run: bool = False) -> bigquery.QueryJobConfig:
    """Create the reproducible query configuration."""
    config = bigquery.QueryJobConfig(dry_run=dry_run, use_query_cache=False)
    config.query_parameters = [
        bigquery.ScalarQueryParameter("seed", "INT64", RANDOM_SEED)
    ]
    return config


def estimate_query() -> None:
    """Dry-run the analytic query without processing data."""
    client = bigquery.Client()
    job = client.query(ANALYTIC_SQL, job_config=query_config(dry_run=True))
    tib = job.total_bytes_processed / (1024**4)
    print(f"Estimated data scanned: {tib:.4f} TiB")
    print(f"Approximate on-demand query cost before credits/free tier: ${tib * 6.25:.2f}")
    print("This was a dry run; the analytic query was not executed.")


def read_analytic_data() -> pd.DataFrame:
    """Run the query and return participant-level rows in memory only."""
    client = bigquery.Client()
    job = client.query(ANALYTIC_SQL, job_config=query_config())
    return job.to_dataframe(create_bqstorage_client=True)


def safe_float(value: float) -> float | None:
    """Convert finite NumPy values to JSON-safe Python floats."""
    value = float(value)
    return value if np.isfinite(value) else None


def evaluate_model(data: pd.DataFrame) -> dict:
    """Evaluate one prespecified routine-feature model on an untouched test set."""
    X = data[FEATURES].copy()
    y = data["pcos_label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocess",
                ColumnTransformer(
                    [("numeric", Pipeline([
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]), FEATURES)],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    pipeline.fit(X_train, y_train)
    probability = pipeline.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()

    return {
        "random_seed": RANDOM_SEED,
        "test_fraction": 0.20,
        "decision_threshold": 0.50,
        "development_patients": int(len(y_train)),
        "untouched_test_patients": int(len(y_test)),
        "development_cv_auroc_mean": safe_float(cv_auc.mean()),
        "development_cv_auroc_sd": safe_float(cv_auc.std(ddof=1)),
        "test_auroc": safe_float(roc_auc_score(y_test, probability)),
        "test_pr_auc": safe_float(average_precision_score(y_test, probability)),
        "test_brier_score": safe_float(brier_score_loss(y_test, probability)),
        "test_accuracy": safe_float(accuracy_score(y_test, prediction)),
        "test_balanced_accuracy": safe_float(balanced_accuracy_score(y_test, prediction)),
        "test_sensitivity": safe_float(tp / (tp + fn)) if tp + fn else None,
        "test_specificity": safe_float(tn / (tn + fp)) if tn + fp else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def build_report(data: pd.DataFrame) -> dict:
    """Create one aggregate report without participant identifiers."""
    cohort = (
        data.groupby("pcos_label", observed=True)
        .size()
        .rename(index={0: "controls", 1: "cases"})
        .to_dict()
    )
    availability = {}
    for label, label_name in [(0, "controls"), (1, "cases")]:
        subset = data.loc[data["pcos_label"] == label, FEATURES]
        availability[label_name] = {
            feature: {
                "available_n": int(subset[feature].notna().sum()),
                "available_percent": safe_float(100 * subset[feature].notna().mean()),
            }
            for feature in FEATURES
        }

    distributions = {}
    groups = {
        "overall": data,
        "controls": data.loc[data["pcos_label"] == 0],
        "cases": data.loc[data["pcos_label"] == 1],
    }
    for group_name, group in groups.items():
        distributions[group_name] = {}
        for feature in FEATURES:
            values = group[feature].dropna().astype(float)
            distributions[group_name][feature] = {
                "available_n": int(len(values)),
                "missing_n": int(len(group) - len(values)),
                "mean": safe_float(values.mean()),
                "sd": safe_float(values.std(ddof=1)) if len(values) > 1 else None,
                "median": safe_float(values.median()),
                "q1": safe_float(values.quantile(0.25)),
                "q3": safe_float(values.quantile(0.75)),
                "minimum": safe_float(values.min()),
                "maximum": safe_float(values.max()),
            }

    return {
        "design": {
            "case_index": "first recorded PCOS diagnosis",
            "control_index": "deterministic pseudo-index within a >=24-month observation period",
            "age_range": "18-45 years at index",
            "lookback": "730 days before index; index day excluded",
            "matching": "up to 4 controls per case within exact age and index-year strata",
            "pregnancy_exclusion": "pregnancy-related condition within 280 days before through 7 days after index",
            "participant_level_data_saved": False,
        },
        "cohort_counts": {key: int(value) for key, value in cohort.items()},
        "feature_availability": availability,
        "feature_distributions": distributions,
        "routine_feature_model": evaluate_model(data),
    }


def run_experiment() -> None:
    """Run the query, model, and save one aggregate report."""
    data = read_analytic_data()
    if data.empty or data["pcos_label"].nunique() != 2:
        raise RuntimeError("The analytic query did not return both cases and controls.")
    report = build_report(data)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved one aggregate report: {OUTPUT_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Dry-run the query and estimate its cost without processing data.",
    )
    args = parser.parse_args()
    if args.estimate_only:
        estimate_query()
    else:
        run_experiment()


if __name__ == "__main__":
    main()
