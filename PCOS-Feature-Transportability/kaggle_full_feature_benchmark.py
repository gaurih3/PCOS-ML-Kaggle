"""Leakage-safe full-feature Kaggle benchmark on the reduced model's cohort and split."""

from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler


INPUT_FILE = Path("outputs/cleaned_datasets/kaggle_cleaned.csv")
REDUCED_RESULT_FILE = Path("outputs/model_comparison/reduced_kaggle_vs_all_of_us.json")
OUTPUT_FILE = Path("outputs/model_comparison/full_vs_reduced_kaggle.json")

RANDOM_SEED = 42
TARGET = "PCOS (Y/N)"
PREGNANCY = "Pregnant(Y/N)"

# These columns are identifiers, administrative cleaning fields, an excluded
# eligibility variable, or a variable the project already judged irrelevant.
EXCLUDED_PREDICTORS = {
    "Source_Row",
    "Sl. No",
    "Patient File No.",
    TARGET,
    PREGNANCY,
    "Blood Group",
    "QC Review Required",
    "QC Flags",
}

CATEGORICAL_FEATURES = [
    "Cycle(R/I)",
    "Weight gain(Y/N)",
    "Hair growth (Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
]

REDUCED_FEATURES = [
    "Age (yrs)",
    "BMI",
    "BP_Systolic (mmHg)",
    "BP_Diastolic (mmHg)",
]


def safe_float(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def bootstrap_ci(y_true: np.ndarray, probability: np.ndarray, metric, draws: int = 2000) -> dict:
    rng = np.random.default_rng(RANDOM_SEED)
    estimates = []
    for _ in range(draws):
        indices = rng.integers(0, len(y_true), len(y_true))
        if np.unique(y_true[indices]).size < 2:
            continue
        estimates.append(metric(y_true[indices], probability[indices]))
    values = np.asarray(estimates, dtype=float)
    return {
        "method": "test-set bootstrap percentile interval",
        "requested_draws": draws,
        "valid_draws": int(len(values)),
        "lower_95": safe_float(np.percentile(values, 2.5)),
        "upper_95": safe_float(np.percentile(values, 97.5)),
    }


def paired_bootstrap_gain(
    y_true: np.ndarray,
    full_probability: np.ndarray,
    reduced_probability: np.ndarray,
    metric,
    draws: int = 2000,
) -> dict:
    """Estimate a paired percentile interval for full-minus-reduced performance."""
    rng = np.random.default_rng(RANDOM_SEED)
    gains = []
    for _ in range(draws):
        indices = rng.integers(0, len(y_true), len(y_true))
        if np.unique(y_true[indices]).size < 2:
            continue
        gains.append(
            metric(y_true[indices], full_probability[indices])
            - metric(y_true[indices], reduced_probability[indices])
        )
    values = np.asarray(gains, dtype=float)
    return {
        "method": "paired test-set bootstrap percentile interval",
        "requested_draws": draws,
        "valid_draws": int(len(values)),
        "lower_95": safe_float(np.percentile(values, 2.5)),
        "upper_95": safe_float(np.percentile(values, 97.5)),
        "bootstrap_fraction_above_zero": safe_float((values > 0).mean()),
    }


def prepare_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Use the same eligibility and deterministic plausibility rules as the reduced model."""
    outside_age = ~raw["Age (yrs)"].between(18, 45, inclusive="both")
    pregnancy_positive = raw[PREGNANCY] != 0
    eligible = raw.loc[~(outside_age | pregnancy_positive)].copy()

    invalid_bmi = ~eligible["BMI"].between(10, 100, inclusive="both")
    invalid_systolic = ~eligible["BP_Systolic (mmHg)"].between(60, 260, inclusive="both")
    invalid_diastolic = ~eligible["BP_Diastolic (mmHg)"].between(30, 160, inclusive="both")
    eligible.loc[invalid_bmi, "BMI"] = np.nan
    eligible.loc[invalid_systolic, "BP_Systolic (mmHg)"] = np.nan
    eligible.loc[invalid_diastolic, "BP_Diastolic (mmHg)"] = np.nan

    features = [column for column in eligible.columns if column not in EXCLUDED_PREDICTORS]
    missing_categorical = [column for column in CATEGORICAL_FEATURES if column not in features]
    if missing_categorical:
        raise KeyError(f"Missing categorical feature columns: {missing_categorical}")

    X = eligible[features].copy()
    y = eligible[TARGET].astype(int)
    audit = {
        "source_rows": int(len(raw)),
        "analysis_rows": int(len(eligible)),
        "controls": int((y == 0).sum()),
        "cases": int((y == 1).sum()),
        "predictor_count": int(len(features)),
        "categorical_predictor_count": int(len(CATEGORICAL_FEATURES)),
        "numeric_predictor_count": int(len(features) - len(CATEGORICAL_FEATURES)),
        "excluded_predictors": sorted(EXCLUDED_PREDICTORS),
        "values_set_missing_by_plausibility_rule": {
            "bmi": int(invalid_bmi.sum()),
            "systolic_bp": int(invalid_systolic.sum()),
            "diastolic_bp": int(invalid_diastolic.sum()),
        },
        "undocumented_cycle_code_5_rows": int((eligible["Cycle(R/I)"] == 5).sum()),
    }
    return X, y, audit


def build_pipeline(features: list[str]) -> Pipeline:
    numeric_features = [column for column in features if column not in CATEGORICAL_FEATURES]
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("one_hot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        ("numeric", numeric_pipeline, numeric_features),
                        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
                    ],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
        ]
    )


def build_reduced_pipeline() -> Pipeline:
    return Pipeline(
        [
            (
                "preprocess",
                ColumnTransformer(
                    [
                        (
                            "numeric",
                            Pipeline(
                                [
                                    ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                                    ("scale", StandardScaler()),
                                ]
                            ),
                            REDUCED_FEATURES,
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
        ]
    )


def evaluate(X: pd.DataFrame, y: pd.Series) -> tuple[dict, dict, dict]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    pipeline = build_pipeline(list(X.columns))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    pipeline.fit(X_train, y_train)

    probability = pipeline.predict_proba(X_test)[:, 1]
    prediction = (probability >= 0.50).astype(int)
    y_test_array = y_test.to_numpy()
    tn, fp, fn, tp = confusion_matrix(y_test_array, prediction, labels=[0, 1]).ravel()
    prevalence = y_test_array.mean()
    auroc = roc_auc_score(y_test_array, probability)
    pr_auc = average_precision_score(y_test_array, probability)

    full_result = {
        "random_seed": RANDOM_SEED,
        "test_fraction": 0.20,
        "decision_threshold": 0.50,
        "development_patients": int(len(y_train)),
        "untouched_test_patients": int(len(y_test)),
        "test_cases": int(y_test_array.sum()),
        "test_controls": int((y_test_array == 0).sum()),
        "test_prevalence": safe_float(prevalence),
        "development_cv_auroc_mean": safe_float(cv_auc.mean()),
        "development_cv_auroc_sd": safe_float(cv_auc.std(ddof=1)),
        "test_auroc": safe_float(auroc),
        "test_auroc_ci": bootstrap_ci(y_test_array, probability, roc_auc_score),
        "test_pr_auc": safe_float(pr_auc),
        "test_pr_auc_ci": bootstrap_ci(y_test_array, probability, average_precision_score),
        "test_pr_auc_over_prevalence": safe_float(pr_auc / prevalence),
        "test_brier_score": safe_float(brier_score_loss(y_test_array, probability)),
        "test_accuracy": safe_float(accuracy_score(y_test_array, prediction)),
        "test_balanced_accuracy": safe_float(balanced_accuracy_score(y_test_array, prediction)),
        "test_sensitivity": safe_float(tp / (tp + fn)) if tp + fn else None,
        "test_specificity": safe_float(tn / (tn + fp)) if tn + fp else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    reduced_pipeline = build_reduced_pipeline()
    reduced_pipeline.fit(X_train[REDUCED_FEATURES], y_train)
    reduced_probability = reduced_pipeline.predict_proba(X_test[REDUCED_FEATURES])[:, 1]
    reduced_prediction = (reduced_probability >= 0.50).astype(int)
    r_tn, r_fp, r_fn, r_tp = confusion_matrix(
        y_test_array, reduced_prediction, labels=[0, 1]
    ).ravel()
    reduced_result = {
        "test_auroc": safe_float(roc_auc_score(y_test_array, reduced_probability)),
        "test_pr_auc": safe_float(average_precision_score(y_test_array, reduced_probability)),
        "test_brier_score": safe_float(brier_score_loss(y_test_array, reduced_probability)),
        "test_accuracy": safe_float(accuracy_score(y_test_array, reduced_prediction)),
        "test_balanced_accuracy": safe_float(balanced_accuracy_score(y_test_array, reduced_prediction)),
        "test_sensitivity": safe_float(r_tp / (r_tp + r_fn)) if r_tp + r_fn else None,
        "test_specificity": safe_float(r_tn / (r_tn + r_fp)) if r_tn + r_fp else None,
        "confusion_matrix": {
            "tn": int(r_tn), "fp": int(r_fp), "fn": int(r_fn), "tp": int(r_tp)
        },
    }
    paired = {
        "test_auroc_gain_full_minus_reduced": safe_float(
            auroc - reduced_result["test_auroc"]
        ),
        "test_auroc_gain_ci": paired_bootstrap_gain(
            y_test_array, probability, reduced_probability, roc_auc_score
        ),
        "test_pr_auc_gain_full_minus_reduced": safe_float(
            pr_auc - reduced_result["test_pr_auc"]
        ),
        "test_pr_auc_gain_ci": paired_bootstrap_gain(
            y_test_array, probability, reduced_probability, average_precision_score
        ),
    }
    return full_result, reduced_result, paired


def build_report() -> dict:
    raw = pd.read_csv(INPUT_FILE)
    X, y, audit = prepare_data(raw)
    full_model, reduced_reproduction, paired_comparison = evaluate(X, y)
    reduced_report = json.loads(REDUCED_RESULT_FILE.read_text(encoding="utf-8"))
    reduced_model = reduced_report["kaggle_reduced_model"]
    for metric in [
        "test_auroc", "test_pr_auc", "test_brier_score", "test_accuracy",
        "test_balanced_accuracy", "test_sensitivity", "test_specificity",
    ]:
        if not np.isclose(reduced_reproduction[metric], reduced_model[metric]):
            raise RuntimeError(f"Reduced model reproduction mismatch for {metric}.")

    return {
        "design": {
            "objective": "Estimate the performance gain from feature-rich Kaggle measurements while holding cohort, split, preprocessing principles, and classifier constant",
            "cohort": "nonpregnant patients age 18-45",
            "split": "same stratified 80/20 split seed and row order as the reduced Kaggle model",
            "development_validation": "5-fold stratified cross-validation",
            "model": "L2-regularized logistic regression",
            "preprocessing": "numeric median imputation and scaling; categorical most-frequent imputation and one-hot encoding; all fitted within training folds",
            "timing_limit": "Kaggle does not identify whether predictors were measured before diagnosis; this is a research-dataset benchmark, not a deployable prospective model",
            "participant_level_output_saved": False,
        },
        "cohort_and_feature_audit": audit,
        "full_feature_names": list(X.columns),
        "full_feature_model": full_model,
        "reduced_feature_model_reference": reduced_model,
        "comparison": {
            "test_auroc_gain_full_minus_reduced": safe_float(full_model["test_auroc"] - reduced_model["test_auroc"]),
            "test_pr_auc_gain_full_minus_reduced": safe_float(full_model["test_pr_auc"] - reduced_model["test_pr_auc"]),
            "balanced_accuracy_gain_full_minus_reduced": safe_float(full_model["test_balanced_accuracy"] - reduced_model["test_balanced_accuracy"]),
            "sensitivity_gain_full_minus_reduced": safe_float(full_model["test_sensitivity"] - reduced_model["test_sensitivity"]),
            "specificity_gain_full_minus_reduced": safe_float(full_model["test_specificity"] - reduced_model["test_specificity"]),
            "paired_test_set_uncertainty": paired_comparison,
            "interpretation_limits": [
                "Both models use the same small untouched test set, so performance differences remain imprecise.",
                "The full model contains symptoms, hormones, and ultrasound findings that may have been collected during diagnostic workup.",
                "The comparison estimates the value of the feature-rich Kaggle measurement set; it does not establish prospective clinical utility.",
                "One undocumented Cycle(R/I) code is retained as its own category and reported in the audit.",
            ],
        },
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }


def main() -> None:
    report = build_report()
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved aggregate benchmark: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
