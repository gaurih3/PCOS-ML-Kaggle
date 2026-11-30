"""Leakage-safe reduced Kaggle model compared with the All of Us routine model."""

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
from sklearn.preprocessing import StandardScaler


INPUT_FILE = Path("outputs/cleaned_datasets/kaggle_cleaned.csv")
AOU_RESULT_FILE = Path("outputs/all_of_us_case_control_results.json")
OUTPUT_FILE = Path("outputs/model_comparison/reduced_kaggle_vs_all_of_us.json")

RANDOM_SEED = 42
TARGET = "PCOS (Y/N)"
PREGNANCY = "Pregnant(Y/N)"
SOURCE_FEATURES = [
    "Age (yrs)",
    "BMI",
    "BP_Systolic (mmHg)",
    "BP_Diastolic (mmHg)",
]
MODEL_FEATURES = ["age", "bmi", "systolic_bp", "diastolic_bp"]


def safe_float(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def prepare_kaggle_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply prespecified eligibility and plausibility rules without using labels."""
    required = [TARGET, PREGNANCY, *SOURCE_FEATURES]
    missing_columns = [column for column in required if column not in raw.columns]
    if missing_columns:
        raise KeyError(f"Missing required Kaggle columns: {missing_columns}")

    outside_age = ~raw["Age (yrs)"].between(18, 45, inclusive="both")
    pregnancy_positive = raw[PREGNANCY] != 0
    eligible = raw.loc[~(outside_age | pregnancy_positive)].copy()

    data = eligible[[TARGET, *SOURCE_FEATURES]].rename(
        columns={
            TARGET: "pcos_label",
            "Age (yrs)": "age",
            "BMI": "bmi",
            "BP_Systolic (mmHg)": "systolic_bp",
            "BP_Diastolic (mmHg)": "diastolic_bp",
        }
    )

    invalid_bmi = ~data["bmi"].between(10, 100, inclusive="both")
    invalid_systolic = ~data["systolic_bp"].between(60, 260, inclusive="both")
    invalid_diastolic = ~data["diastolic_bp"].between(30, 160, inclusive="both")
    data.loc[invalid_bmi, "bmi"] = np.nan
    data.loc[invalid_systolic, "systolic_bp"] = np.nan
    data.loc[invalid_diastolic, "diastolic_bp"] = np.nan

    if data["pcos_label"].nunique() != 2:
        raise RuntimeError("The eligible Kaggle cohort does not contain both classes.")

    audit = {
        "source_rows": int(len(raw)),
        "pregnancy_positive_rows": int(pregnancy_positive.sum()),
        "outside_age_18_45_rows": int(outside_age.sum()),
        "rows_removed_by_any_eligibility_rule": int((outside_age | pregnancy_positive).sum()),
        "analysis_rows": int(len(data)),
        "controls": int((data["pcos_label"] == 0).sum()),
        "cases": int((data["pcos_label"] == 1).sum()),
        "values_set_missing_by_plausibility_rule": {
            "bmi": int(invalid_bmi.sum()),
            "systolic_bp": int(invalid_systolic.sum()),
            "diastolic_bp": int(invalid_diastolic.sum()),
        },
    }
    return data, audit


def build_pipeline() -> Pipeline:
    """Mirror the prespecified All of Us routine-feature pipeline."""
    return Pipeline(
        steps=[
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
                            MODEL_FEATURES,
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
        ]
    )


def bootstrap_ci(y_true: np.ndarray, probability: np.ndarray, metric, draws: int = 2000) -> dict:
    """Estimate a deterministic percentile CI for a test-set discrimination metric."""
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


def evaluate(data: pd.DataFrame) -> dict:
    X = data[MODEL_FEATURES].copy()
    y = data["pcos_label"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )

    pipeline = build_pipeline()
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

    return {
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


def add_reference_metrics(aou: dict) -> dict:
    model = aou["routine_feature_model"]
    matrix = model["confusion_matrix"]
    test_total = matrix["tn"] + matrix["fp"] + matrix["fn"] + matrix["tp"]
    test_cases = matrix["fn"] + matrix["tp"]
    prevalence = test_cases / test_total
    result = dict(model)
    result["test_cases"] = int(test_cases)
    result["test_controls"] = int(test_total - test_cases)
    result["test_prevalence"] = safe_float(prevalence)
    result["test_pr_auc_over_prevalence"] = safe_float(model["test_pr_auc"] / prevalence)
    return result


def build_report() -> dict:
    raw = pd.read_csv(INPUT_FILE)
    data, audit = prepare_kaggle_data(raw)
    kaggle_model = evaluate(data)
    aou_report = json.loads(AOU_RESULT_FILE.read_text(encoding="utf-8"))
    aou_model = add_reference_metrics(aou_report)

    return {
        "design": {
            "objective": "Compare the same routine-feature model in Kaggle and All of Us",
            "features": MODEL_FEATURES,
            "age_range": "18-45 years",
            "pregnancy_rule": "exclude Kaggle rows with Pregnant(Y/N) != 0; All of Us used its prespecified index-window pregnancy exclusion",
            "plausibility_rules": {"bmi": "10-100", "systolic_bp": "60-260", "diastolic_bp": "30-160"},
            "split": "stratified 80% development / 20% untouched test",
            "development_validation": "5-fold stratified cross-validation",
            "preprocessing": "median imputation with missingness indicators and scaling fitted inside each training fold",
            "model": "logistic regression",
            "participant_level_output_saved": False,
        },
        "kaggle_cohort_audit": audit,
        "kaggle_reduced_model": kaggle_model,
        "all_of_us_reference_model": aou_model,
        "comparison": {
            "test_auroc_difference_kaggle_minus_all_of_us": safe_float(kaggle_model["test_auroc"] - aou_model["test_auroc"]),
            "test_pr_auc_difference_kaggle_minus_all_of_us": safe_float(kaggle_model["test_pr_auc"] - aou_model["test_pr_auc"]),
            "balanced_accuracy_difference_kaggle_minus_all_of_us": safe_float(kaggle_model["test_balanced_accuracy"] - aou_model["test_balanced_accuracy"]),
            "sensitivity_difference_kaggle_minus_all_of_us": safe_float(kaggle_model["test_sensitivity"] - aou_model["test_sensitivity"]),
            "specificity_difference_kaggle_minus_all_of_us": safe_float(kaggle_model["test_specificity"] - aou_model["test_specificity"]),
            "interpretation_limits": [
                "The Kaggle test set is much smaller, so its estimates are less precise.",
                "PR-AUC depends on outcome prevalence; compare PR-AUC lift over prevalence as well as raw PR-AUC.",
                "Kaggle variables were collected in a research dataset, whereas All of Us variables came from pre-index routine EHR measurements.",
                "This is a cross-dataset performance comparison, not external validation of one fitted model in the other dataset.",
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
    print(f"Saved aggregate comparison: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
