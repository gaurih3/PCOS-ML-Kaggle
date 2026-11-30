"""Evaluate staged All of Us PCOS models with a diagnosis-gap sensitivity test.

Run only inside the All of Us Researcher Workbench. Participant-level rows stay
in memory and are never written to disk. The sole output is one aggregate JSON
report. The script reuses the original case-control cohort definition so the
new results remain directly comparable with the routine-feature experiment.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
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
    roc_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from all_of_us_case_control_experiment import ANALYTIC_SQL, RANDOM_SEED


OUTPUT_FILE = Path("all_of_us_extended_model_results.json")
ROUTINE = ["age_at_index", "bmi", "systolic_bp", "diastolic_bp"]
SYMPTOMS = [
    "hirsutism",
    "irregular_menstruation",
    "amenorrhea",
    "oligomenorrhea",
    "acanthosis_nigricans",
]
HORMONES = ["testosterone", "fsh", "lh", "prolactin", "dheas", "shbg", "amh"]
HORMONE_VALUES = [f"{name}_value" for name in HORMONES]
HORMONE_AVAILABLE = [f"{name}_available" for name in HORMONES]
GAPS = {1: "all_preindex", 90: "ninety_day_gap"}
BOOTSTRAP_REPLICATES = 1000


def cohort_ctes() -> str:
    """Reuse all original cohort CTEs through analytic_people."""
    marker = "measurement_candidates AS ("
    if marker not in ANALYTIC_SQL:
        raise RuntimeError("The expected cohort marker was not found in ANALYTIC_SQL")
    return ANALYTIC_SQL.split(marker, 1)[0]


EXTENDED_SQL = cohort_ctes() + r"""
pcos_code_summary AS (
  SELECT
    co.person_id,
    COUNT(DISTINCT COALESCE(co.condition_start_date, DATE(co.condition_start_datetime)))
      AS pcos_code_dates
  FROM `wb-affable-acorn-7941.R2025Q4R6`.condition_occurrence AS co
  WHERE co.condition_concept_id IN (SELECT concept_id FROM pcos_concepts)
  GROUP BY co.person_id
),
analysis_windows AS (
  SELECT a.*, COALESCE(p.pcos_code_dates, 0) AS pcos_code_dates, gap_days
  FROM analytic_people AS a
  LEFT JOIN pcos_code_summary AS p USING (person_id)
  CROSS JOIN UNNEST([1, 90]) AS gap_days
),
symptom_events AS (
  SELECT
    a.person_id,
    a.gap_days,
    CASE
      WHEN REGEXP_CONTAINS(searchable_name, r'hirsutism|excessive hair growth')
        THEN 'hirsutism'
      WHEN REGEXP_CONTAINS(searchable_name, r'irregular menstruation|irregular menstrual|irregular periods')
        THEN 'irregular_menstruation'
      WHEN REGEXP_CONTAINS(searchable_name, r'oligomenorrh')
        THEN 'oligomenorrhea'
      WHEN REGEXP_CONTAINS(searchable_name, r'amenorrh')
        THEN 'amenorrhea'
      WHEN REGEXP_CONTAINS(searchable_name, r'acanthosis nigricans')
        THEN 'acanthosis_nigricans'
    END AS feature
  FROM analysis_windows AS a
  JOIN (
    SELECT
      co.person_id,
      COALESCE(co.condition_start_date, DATE(co.condition_start_datetime)) AS event_date,
      LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name
    FROM `wb-affable-acorn-7941.R2025Q4R6`.condition_occurrence AS co
    LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
      ON c.concept_id = co.condition_concept_id
    LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
      ON sc.concept_id = co.condition_source_concept_id
    UNION ALL
    SELECT
      o.person_id,
      COALESCE(o.observation_date, DATE(o.observation_datetime)) AS event_date,
      LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name
    FROM `wb-affable-acorn-7941.R2025Q4R6`.observation AS o
    LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
      ON c.concept_id = o.observation_concept_id
    LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
      ON sc.concept_id = o.observation_source_concept_id
  ) AS e
    ON e.person_id = a.person_id
   AND e.event_date BETWEEN DATE_SUB(a.index_date, INTERVAL 730 DAY)
                        AND DATE_SUB(a.index_date, INTERVAL a.gap_days DAY)
  WHERE REGEXP_CONTAINS(
    searchable_name,
    r'hirsutism|excessive hair growth|irregular menstruation|irregular menstrual|irregular periods|oligomenorrh|amenorrh|acanthosis nigricans'
  )
),
wide_symptoms AS (
  SELECT
    person_id,
    gap_days,
    MAX(IF(feature = 'hirsutism', 1, 0)) AS hirsutism,
    MAX(IF(feature = 'irregular_menstruation', 1, 0)) AS irregular_menstruation,
    MAX(IF(feature = 'amenorrhea', 1, 0)) AS amenorrhea,
    MAX(IF(feature = 'oligomenorrhea', 1, 0)) AS oligomenorrhea,
    MAX(IF(feature = 'acanthosis_nigricans', 1, 0)) AS acanthosis_nigricans
  FROM symptom_events
  WHERE feature IS NOT NULL
  GROUP BY person_id, gap_days
),
measurement_candidates AS (
  SELECT
    a.person_id,
    a.gap_days,
    CASE
      WHEN REGEXP_CONTAINS(searchable_name, r'body mass index|(^|[^a-z])bmi([^a-z]|$)')
        AND m.value_as_number BETWEEN 10 AND 100 THEN 'bmi'
      WHEN REGEXP_CONTAINS(searchable_name, r'systolic blood pressure')
        AND m.value_as_number BETWEEN 60 AND 260 THEN 'systolic_bp'
      WHEN REGEXP_CONTAINS(searchable_name, r'diastolic blood pressure')
        AND m.value_as_number BETWEEN 30 AND 160 THEN 'diastolic_bp'
      WHEN REGEXP_CONTAINS(searchable_name, r'sex hormone.binding globulin|(^|[^a-z])shbg([^a-z]|$)')
        THEN 'shbg'
      WHEN REGEXP_CONTAINS(searchable_name, r'dehydroepiandrosterone sulfate|dehydroepiandrosterone sulphate|(^|[^a-z])dhea.?s([^a-z]|$)')
        THEN 'dheas'
      WHEN REGEXP_CONTAINS(searchable_name, r'luteinizing hormone|luteinising hormone|lutropin')
        THEN 'lh'
      WHEN REGEXP_CONTAINS(searchable_name, r'follicle.stimulating hormone|follitropin')
        THEN 'fsh'
      WHEN REGEXP_CONTAINS(searchable_name, r'anti.mullerian hormone|mullerian inhibiting substance')
        THEN 'amh'
      WHEN REGEXP_CONTAINS(searchable_name, r'prolactin')
        THEN 'prolactin'
      WHEN REGEXP_CONTAINS(searchable_name, r'testosterone')
        THEN 'testosterone'
    END AS feature,
    m.value_as_number AS feature_value,
    m.unit_concept_id,
    COALESCE(unit.concept_name, 'No unit recorded') AS unit_name,
    COALESCE(m.measurement_date, DATE(m.measurement_datetime)) AS measurement_date,
    m.measurement_datetime,
    m.measurement_id
  FROM analysis_windows AS a
  JOIN `wb-affable-acorn-7941.R2025Q4R6`.measurement AS m
    ON m.person_id = a.person_id
   AND COALESCE(m.measurement_date, DATE(m.measurement_datetime))
       BETWEEN DATE_SUB(a.index_date, INTERVAL 730 DAY)
           AND DATE_SUB(a.index_date, INTERVAL a.gap_days DAY)
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = m.measurement_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = m.measurement_source_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS unit
    ON unit.concept_id = m.unit_concept_id
  CROSS JOIN UNNEST([
    LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, '')))
  ]) AS searchable_name
  WHERE m.value_as_number IS NOT NULL
    AND REGEXP_CONTAINS(
      searchable_name,
      r'body mass index|(^|[^a-z])bmi([^a-z]|$)|systolic blood pressure|diastolic blood pressure|testosterone|sex hormone.binding globulin|(^|[^a-z])shbg([^a-z]|$)|dehydroepiandrosterone sulfate|dehydroepiandrosterone sulphate|(^|[^a-z])dhea.?s([^a-z]|$)|luteinizing hormone|luteinising hormone|lutropin|follicle.stimulating hormone|follitropin|anti.mullerian hormone|mullerian inhibiting substance|prolactin'
    )
),
latest_measurement AS (
  SELECT person_id, gap_days, feature, feature_value, unit_concept_id, unit_name
  FROM measurement_candidates
  WHERE feature IS NOT NULL
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY person_id, gap_days, feature
    ORDER BY measurement_date DESC, measurement_datetime DESC, measurement_id DESC
  ) = 1
),
wide_measurements AS (
  SELECT
    person_id,
    gap_days,
    MAX(IF(feature = 'bmi', feature_value, NULL)) AS bmi,
    MAX(IF(feature = 'systolic_bp', feature_value, NULL)) AS systolic_bp,
    MAX(IF(feature = 'diastolic_bp', feature_value, NULL)) AS diastolic_bp,
    MAX(IF(feature = 'testosterone', feature_value, NULL)) AS testosterone_value,
    MAX(IF(feature = 'testosterone', unit_concept_id, NULL)) AS testosterone_unit,
    MAX(IF(feature = 'testosterone', unit_name, NULL)) AS testosterone_unit_name,
    MAX(IF(feature = 'fsh', feature_value, NULL)) AS fsh_value,
    MAX(IF(feature = 'fsh', unit_concept_id, NULL)) AS fsh_unit,
    MAX(IF(feature = 'fsh', unit_name, NULL)) AS fsh_unit_name,
    MAX(IF(feature = 'lh', feature_value, NULL)) AS lh_value,
    MAX(IF(feature = 'lh', unit_concept_id, NULL)) AS lh_unit,
    MAX(IF(feature = 'lh', unit_name, NULL)) AS lh_unit_name,
    MAX(IF(feature = 'prolactin', feature_value, NULL)) AS prolactin_value,
    MAX(IF(feature = 'prolactin', unit_concept_id, NULL)) AS prolactin_unit,
    MAX(IF(feature = 'prolactin', unit_name, NULL)) AS prolactin_unit_name,
    MAX(IF(feature = 'dheas', feature_value, NULL)) AS dheas_value,
    MAX(IF(feature = 'dheas', unit_concept_id, NULL)) AS dheas_unit,
    MAX(IF(feature = 'dheas', unit_name, NULL)) AS dheas_unit_name,
    MAX(IF(feature = 'shbg', feature_value, NULL)) AS shbg_value,
    MAX(IF(feature = 'shbg', unit_concept_id, NULL)) AS shbg_unit,
    MAX(IF(feature = 'shbg', unit_name, NULL)) AS shbg_unit_name,
    MAX(IF(feature = 'amh', feature_value, NULL)) AS amh_value,
    MAX(IF(feature = 'amh', unit_concept_id, NULL)) AS amh_unit,
    MAX(IF(feature = 'amh', unit_name, NULL)) AS amh_unit_name
  FROM latest_measurement
  GROUP BY person_id, gap_days
)
SELECT
  a.person_id,
  a.pcos_label,
  a.index_date,
  a.gap_days,
  a.pcos_code_dates,
  a.age_at_index,
  m.bmi,
  m.systolic_bp,
  m.diastolic_bp,
  COALESCE(s.hirsutism, 0) AS hirsutism,
  COALESCE(s.irregular_menstruation, 0) AS irregular_menstruation,
  COALESCE(s.amenorrhea, 0) AS amenorrhea,
  COALESCE(s.oligomenorrhea, 0) AS oligomenorrhea,
  COALESCE(s.acanthosis_nigricans, 0) AS acanthosis_nigricans,
  m.* EXCEPT(person_id, gap_days, bmi, systolic_bp, diastolic_bp)
FROM analysis_windows AS a
LEFT JOIN wide_symptoms AS s USING (person_id, gap_days)
LEFT JOIN wide_measurements AS m USING (person_id, gap_days)
"""


def query_config(dry_run: bool = False) -> bigquery.QueryJobConfig:
    config = bigquery.QueryJobConfig(dry_run=dry_run, use_query_cache=False)
    config.query_parameters = [bigquery.ScalarQueryParameter("seed", "INT64", RANDOM_SEED)]
    return config


def safe_float(value) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def estimate_query() -> None:
    job = bigquery.Client().query(EXTENDED_SQL, job_config=query_config(dry_run=True))
    tib = job.total_bytes_processed / (1024**4)
    print(f"Estimated data scanned: {tib:.4f} TiB")
    print(f"Approximate on-demand query cost before credits: ${tib * 6.25:.2f}")
    print("Dry run only; the query was not executed.")


def prepare_units(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Keep numeric hormone values only in each training set's most common unit."""
    train = train.copy()
    test = test.copy()
    selected = {}
    for hormone in HORMONES:
        value_col = f"{hormone}_value"
        unit_col = f"{hormone}_unit"
        unit_name_col = f"{hormone}_unit_name"
        available_col = f"{hormone}_available"
        train[available_col] = train[value_col].notna().astype(int)
        test[available_col] = test[value_col].notna().astype(int)
        usable = train.loc[train[value_col].notna() & train[unit_col].notna(), unit_col]
        if usable.empty:
            selected_unit = None
            selected_name = None
            train[value_col] = np.nan
            test[value_col] = np.nan
        else:
            selected_unit = usable.value_counts().index[0]
            names = train.loc[train[unit_col] == selected_unit, unit_name_col].dropna()
            selected_name = str(names.iloc[0]) if not names.empty else None
            train.loc[train[unit_col] != selected_unit, value_col] = np.nan
            test.loc[test[unit_col] != selected_unit, value_col] = np.nan
        selected[hormone] = {
            "unit_concept_id": int(selected_unit) if selected_unit is not None else None,
            "unit_name": selected_name,
            "development_numeric_n": int(train[value_col].notna().sum()),
            "test_numeric_n": int(test[value_col].notna().sum()),
        }
    return train, test, selected


def threshold_metrics(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    """Calculate threshold-dependent metrics without selecting on test data."""
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "threshold": safe_float(threshold),
        "accuracy": safe_float(accuracy_score(y, prediction)),
        "balanced_accuracy": safe_float(balanced_accuracy_score(y, prediction)),
        "sensitivity": safe_float(tp / (tp + fn)) if tp + fn else None,
        "specificity": safe_float(tn / (tn + fp)) if tn + fp else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def calibration_metrics(y: np.ndarray, probability: np.ndarray) -> dict:
    """Estimate calibration intercept and slope on the untouched test set."""
    clipped = np.clip(probability, 1e-6, 1 - 1e-6)
    logit = np.log(clipped / (1 - clipped)).reshape(-1, 1)
    calibration = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000)
    calibration.fit(logit, y)
    return {
        "intercept": safe_float(calibration.intercept_[0]),
        "slope": safe_float(calibration.coef_[0, 0]),
    }


def model_metrics(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str]
) -> tuple[dict, np.ndarray, np.ndarray]:
    pipeline = Pipeline([
        ("preprocess", ColumnTransformer([
            ("numeric", Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), features)
        ], remainder="drop")),
        ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
    ])
    y_train = train["pcos_label"].astype(int).to_numpy()
    y = test["pcos_label"].astype(int).to_numpy()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    splits = list(cv.split(train[features], y_train))
    oof_probability = cross_val_predict(
        pipeline, train[features], y_train, cv=splits, method="predict_proba"
    )[:, 1]
    cv_auc = np.array([
        roc_auc_score(y_train[validation], oof_probability[validation])
        for _, validation in splits
    ])
    fpr, tpr, thresholds = roc_curve(y_train, oof_probability)
    finite = np.isfinite(thresholds)
    selected_threshold = thresholds[finite][np.argmax((tpr - fpr)[finite])]
    pipeline.fit(train[features], y_train)
    probability = pipeline.predict_proba(test[features])[:, 1]
    fixed = threshold_metrics(y, probability, 0.50)
    selected = threshold_metrics(y, probability, selected_threshold)
    report = {
        "features": features,
        "development_patients": int(len(train)),
        "untouched_test_patients": int(len(test)),
        "development_cv_auroc_mean": safe_float(cv_auc.mean()),
        "development_cv_auroc_sd": safe_float(cv_auc.std(ddof=1)),
        "test_auroc": safe_float(roc_auc_score(y, probability)),
        "test_pr_auc": safe_float(average_precision_score(y, probability)),
        "test_brier_score": safe_float(brier_score_loss(y, probability)),
        "calibration": calibration_metrics(y, probability),
        "test_at_threshold_0_5": fixed,
        "test_at_development_selected_threshold": selected,
    }
    return report, y, probability


def percentile_interval(values: list[float]) -> dict:
    """Return a percentile 95% interval from bootstrap replicates."""
    low, high = np.percentile(values, [2.5, 97.5])
    return {"lower_95": safe_float(low), "upper_95": safe_float(high)}


def add_paired_bootstrap(results: dict, y: np.ndarray, probabilities: dict) -> dict:
    """Add stratified bootstrap intervals and paired stage comparisons."""
    rng = np.random.default_rng(RANDOM_SEED)
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    samples = {
        name: {"auroc": [], "pr_auc": [], "brier": []}
        for name in probabilities
    }
    pairs = [
        ("routine_plus_symptoms", "routine"),
        ("routine_plus_symptoms_and_hormone_availability", "routine_plus_symptoms"),
        ("routine_plus_symptoms_and_hormone_values", "routine_plus_symptoms_and_hormone_availability"),
    ]
    differences = {
        f"{new}_minus_{old}": {"auroc": [], "pr_auc": []}
        for new, old in pairs if new in probabilities and old in probabilities
    }
    for _ in range(BOOTSTRAP_REPLICATES):
        indices = np.concatenate([
            rng.choice(negative, len(negative), replace=True),
            rng.choice(positive, len(positive), replace=True),
        ])
        bootstrap_y = y[indices]
        current = {}
        for name, probability in probabilities.items():
            bootstrap_probability = probability[indices]
            current[name] = {
                "auroc": roc_auc_score(bootstrap_y, bootstrap_probability),
                "pr_auc": average_precision_score(bootstrap_y, bootstrap_probability),
            }
            samples[name]["auroc"].append(current[name]["auroc"])
            samples[name]["pr_auc"].append(current[name]["pr_auc"])
            samples[name]["brier"].append(brier_score_loss(bootstrap_y, bootstrap_probability))
        for new, old in pairs:
            key = f"{new}_minus_{old}"
            if key in differences:
                differences[key]["auroc"].append(current[new]["auroc"] - current[old]["auroc"])
                differences[key]["pr_auc"].append(current[new]["pr_auc"] - current[old]["pr_auc"])

    for name, metrics in samples.items():
        results[name]["bootstrap_95_ci"] = {
            metric: percentile_interval(values) for metric, values in metrics.items()
        }
    return {
        key: {metric: percentile_interval(values) for metric, values in metrics.items()}
        for key, metrics in differences.items()
    }


def evaluate_stages(train: pd.DataFrame, test: pd.DataFrame) -> tuple[dict, dict]:
    """Fit all prespecified feature stages and add paired bootstrap comparisons."""
    stages = {
        "routine": ROUTINE,
        "routine_plus_symptoms": ROUTINE + SYMPTOMS,
        "routine_plus_symptoms_and_hormone_availability": ROUTINE + SYMPTOMS + HORMONE_AVAILABLE,
        "routine_plus_symptoms_and_hormone_values": ROUTINE + SYMPTOMS + HORMONE_AVAILABLE + HORMONE_VALUES,
    }
    results = {}
    probabilities = {}
    test_y = None
    for name, features in stages.items():
        report, y, probability = model_metrics(train, test, features)
        results[name] = report
        probabilities[name] = probability
        test_y = y
    comparisons = add_paired_bootstrap(results, test_y, probabilities)
    baseline = results["routine"]["test_auroc"]
    for result in results.values():
        result["test_auroc_change_from_routine"] = safe_float(result["test_auroc"] - baseline)
    return results, comparisons


def availability(data: pd.DataFrame) -> dict:
    report = {}
    for group_name, group in {
        "overall": data,
        "controls": data.loc[data.pcos_label == 0],
        "cases": data.loc[data.pcos_label == 1],
    }.items():
        report[group_name] = {}
        for feature in ROUTINE + SYMPTOMS + HORMONE_VALUES:
            if feature in SYMPTOMS:
                n = int((group[feature] == 1).sum())
            else:
                n = int(group[feature].notna().sum())
            report[group_name][feature] = {
                "available_or_recorded_n": n,
                "available_or_recorded_percent": safe_float(100 * n / len(group)),
            }
    return report


def build_report(data: pd.DataFrame) -> dict:
    primary = (
        data.loc[data.gap_days == 1]
        .sort_values("person_id")
        .reset_index(drop=True)
        .copy()
    )
    train_ids, test_ids = train_test_split(
        primary[["person_id", "pcos_label"]],
        test_size=0.20,
        stratify=primary["pcos_label"],
        random_state=RANDOM_SEED,
    )
    train_ids = set(train_ids.person_id)
    test_ids = set(test_ids.person_id)
    windows = {}
    for gap_days, gap_name in GAPS.items():
        window = data.loc[data.gap_days == gap_days].copy()
        train = window.loc[window.person_id.isin(train_ids)].copy()
        test = window.loc[window.person_id.isin(test_ids)].copy()
        train, test, units = prepare_units(train, test)
        results, comparisons = evaluate_stages(train, test)
        windows[gap_name] = {
            "gap_days_before_diagnosis": gap_days,
            "feature_availability": availability(window),
            "selected_hormone_units_from_development_set": units,
            "models": results,
            "paired_stage_comparisons": comparisons,
        }

    strict_window = data.loc[data.gap_days == 90].copy()
    strict_train = strict_window.loc[strict_window.person_id.isin(train_ids)].copy()
    strict_test = strict_window.loc[strict_window.person_id.isin(test_ids)].copy()
    strict_train = strict_train.loc[
        (strict_train.pcos_label == 0) | (strict_train.pcos_code_dates >= 2)
    ].copy()
    strict_test = strict_test.loc[
        (strict_test.pcos_label == 0) | (strict_test.pcos_code_dates >= 2)
    ].copy()
    strict_train, strict_test, strict_units = prepare_units(strict_train, strict_test)
    strict_results, strict_comparisons = evaluate_stages(strict_train, strict_test)

    counts = primary.groupby("pcos_label").size().rename(index={0: "controls", 1: "cases"})
    return {
        "design": {
            "cohort": "same deterministic age/index-year matched cohort as the original All of Us experiment",
            "development_test_split": "single stratified 80/20 split reused for every stage and time window",
            "stages": [
                "routine",
                "routine plus symptoms",
                "routine plus symptoms and hormone-test availability",
                "routine plus symptoms, hormone-test availability, and hormone values",
            ],
            "primary_window": "730 days through 1 day before index diagnosis",
            "sensitivity_window": "730 through 90 days before index diagnosis",
            "hormone_units": "numeric values retained only for the most common unit learned in development data; availability indicators retained separately",
            "uncertainty": f"{BOOTSTRAP_REPLICATES} stratified paired bootstrap replicates on the locked test set",
            "classification_threshold": "selected by maximum Youden index from out-of-fold development predictions, then locked for test evaluation",
            "strict_label_sensitivity": "cases require PCOS codes on at least two distinct dates; controls remain free of recorded PCOS",
            "interpretation_warning": "symptom and hormone availability may encode diagnostic workup rather than underlying biology",
            "participant_level_data_saved": False,
        },
        "cohort_counts": {key: int(value) for key, value in counts.to_dict().items()},
        "random_seed": RANDOM_SEED,
        "windows": windows,
        "strict_two_code_sensitivity_at_ninety_days": {
            "development_counts": {
                "cases": int((strict_train.pcos_label == 1).sum()),
                "controls": int((strict_train.pcos_label == 0).sum()),
            },
            "test_counts": {
                "cases": int((strict_test.pcos_label == 1).sum()),
                "controls": int((strict_test.pcos_label == 0).sum()),
            },
            "selected_hormone_units_from_development_set": strict_units,
            "models": strict_results,
            "paired_stage_comparisons": strict_comparisons,
        },
    }


def run() -> None:
    data = bigquery.Client().query(EXTENDED_SQL, job_config=query_config()).to_dataframe(
        create_bqstorage_client=True
    )
    if data.empty or data.pcos_label.nunique() != 2 or set(data.gap_days.unique()) != set(GAPS):
        raise RuntimeError("The query did not return both labels and both time windows")
    report = build_report(data)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved one aggregate report: {OUTPUT_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate-only", action="store_true")
    args = parser.parse_args()
    estimate_query() if args.estimate_only else run()


if __name__ == "__main__":
    main()
