"""Development-only feature-block analysis for the Kaggle PCOS cohort.

The previously locked final test set is recreated only to preserve the original
split, then set aside without evaluation. Every comparison below uses the same
repeated cross-validation splits within the development cohort.
"""

from __future__ import annotations

import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


INPUT_FILE = Path("outputs/cleaned_datasets/kaggle_cleaned.csv")
OUTPUT_FILE = Path("outputs/model_comparison/kaggle_feature_blocks_cv.json")
TABLE_FILE = Path("outputs/model_comparison/kaggle_feature_blocks_table.csv")
FIGURE_FILE = Path("outputs/model_comparison/kaggle_feature_blocks_figure.png")

RANDOM_SEED = 42
TARGET = "PCOS (Y/N)"
PREGNANCY = "Pregnant(Y/N)"

FEATURE_BLOCKS = {
    "routine": [
        "Age (yrs)",
        "BMI",
        "BP_Systolic (mmHg)",
        "BP_Diastolic (mmHg)",
    ],
    "general_clinical_anthropometric": [
        "Weight (Kg)",
        "Height(Cm)",
        "Pulse rate(bpm)",
        "RR (breaths/min)",
        "Marriage Status (Yrs)",
        "No. of abortions",
        "Hip(inch)",
        "Waist(inch)",
        "Waist:Hip Ratio",
        "Fast food (Y/N)",
        "Reg.Exercise(Y/N)",
    ],
    "symptoms_menstrual": [
        "Cycle(R/I)",
        "Cycle length(days)",
        "Weight gain(Y/N)",
        "Hair growth (Y/N)",
        "Skin darkening (Y/N)",
        "Hair loss(Y/N)",
        "Pimples(Y/N)",
    ],
    "laboratory": [
        "Hb(g/dl)",
        "I beta-HCG(mIU/mL)",
        "II beta-HCG(mIU/mL)",
        "FSH(mIU/mL)",
        "LH(mIU/mL)",
        "FSH/LH",
        "TSH (mIU/L)",
        "AMH(ng/mL)",
        "PRL(ng/mL)",
        "Vit D3 (ng/mL)",
        "PRG(ng/mL)",
        "RBS(mg/dl)",
    ],
    "imaging": [
        "Follicle No. (L)",
        "Follicle No. (R)",
        "Avg. F size (L) (mm)",
        "Avg. F size (R) (mm)",
        "Endometrium (mm)",
    ],
}

CATEGORICAL_FEATURES = {
    "Cycle(R/I)",
    "Weight gain(Y/N)",
    "Hair growth (Y/N)",
    "Skin darkening (Y/N)",
    "Hair loss(Y/N)",
    "Pimples(Y/N)",
    "Fast food (Y/N)",
    "Reg.Exercise(Y/N)",
}

MODEL_FEATURES = {
    "routine": FEATURE_BLOCKS["routine"],
    "routine_plus_general": FEATURE_BLOCKS["routine"]
    + FEATURE_BLOCKS["general_clinical_anthropometric"],
    "routine_plus_symptoms": FEATURE_BLOCKS["routine"]
    + FEATURE_BLOCKS["symptoms_menstrual"],
    "routine_plus_labs": FEATURE_BLOCKS["routine"] + FEATURE_BLOCKS["laboratory"],
    "routine_plus_imaging": FEATURE_BLOCKS["routine"] + FEATURE_BLOCKS["imaging"],
    "all_features": [feature for block in FEATURE_BLOCKS.values() for feature in block],
}


def safe_float(value: float) -> float | None:
    value = float(value)
    return value if np.isfinite(value) else None


def summarize(values: np.ndarray) -> dict:
    return {
        "mean": safe_float(values.mean()),
        "sd": safe_float(values.std(ddof=1)),
        "minimum": safe_float(values.min()),
        "maximum": safe_float(values.max()),
    }


def build_pipeline(features: list[str]) -> Pipeline:
    categorical = [feature for feature in features if feature in CATEGORICAL_FEATURES]
    numeric = [feature for feature in features if feature not in CATEGORICAL_FEATURES]
    transformers = []
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return Pipeline(
        [
            ("preprocess", ColumnTransformer(transformers, remainder="drop")),
            ("model", LogisticRegression(max_iter=5000, random_state=RANDOM_SEED)),
        ]
    )


def prepare_development_data(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, dict]:
    eligible = raw.loc[
        raw["Age (yrs)"].between(18, 45, inclusive="both") & (raw[PREGNANCY] == 0)
    ].copy()

    invalid_bmi = ~eligible["BMI"].between(10, 100, inclusive="both")
    invalid_systolic = ~eligible["BP_Systolic (mmHg)"].between(60, 260, inclusive="both")
    invalid_diastolic = ~eligible["BP_Diastolic (mmHg)"].between(30, 160, inclusive="both")
    eligible.loc[invalid_bmi, "BMI"] = np.nan
    eligible.loc[invalid_systolic, "BP_Systolic (mmHg)"] = np.nan
    eligible.loc[invalid_diastolic, "BP_Diastolic (mmHg)"] = np.nan

    all_features = MODEL_FEATURES["all_features"]
    missing = sorted(set(all_features) - set(eligible.columns))
    if missing:
        raise KeyError(f"Required feature columns are missing: {missing}")

    X = eligible[all_features].copy()
    y = eligible[TARGET].astype(int)
    X_development, _X_locked_test, y_development, _y_locked_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    audit = {
        "source_rows": int(len(raw)),
        "eligible_rows": int(len(eligible)),
        "eligible_controls": int((y == 0).sum()),
        "eligible_cases": int((y == 1).sum()),
        "development_rows": int(len(y_development)),
        "development_controls": int((y_development == 0).sum()),
        "development_cases": int((y_development == 1).sum()),
        "locked_test_rows_set_aside": int(len(_y_locked_test)),
        "values_set_missing_by_plausibility_rule": {
            "bmi": int(invalid_bmi.sum()),
            "systolic_bp": int(invalid_systolic.sum()),
            "diastolic_bp": int(invalid_diastolic.sum()),
        },
    }
    return X_development, y_development, audit


def validate_feature_blocks() -> dict:
    flattened = [feature for block in FEATURE_BLOCKS.values() for feature in block]
    duplicates = sorted({feature for feature in flattened if flattened.count(feature) > 1})
    if duplicates:
        raise ValueError(f"Features assigned to multiple blocks: {duplicates}")
    if len(flattened) != 39:
        raise ValueError(f"Expected 39 features, found {len(flattened)}")
    return {
        "feature_count": len(flattened),
        "block_feature_counts": {
            block: len(features) for block, features in FEATURE_BLOCKS.items()
        },
        "duplicate_features_across_blocks": duplicates,
        "blocks_are_disjoint": not duplicates,
        "all_39_full_model_predictors_accounted_for": len(flattened) == 39,
    }


def create_summary_outputs(result: dict) -> None:
    """Save one compact table and one publication-style figure."""
    matplotlib_cache = Path(tempfile.gettempdir()) / "pcos-matplotlib-cache"
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = {
        "routine": "Routine only",
        "routine_plus_general": "+ General clinical",
        "routine_plus_labs": "+ Laboratory",
        "routine_plus_symptoms": "+ Symptoms/menstrual",
        "routine_plus_imaging": "+ Imaging",
        "all_features": "All features",
    }
    order = list(labels)
    rows = []
    for model_name in order:
        metrics = result["models"][model_name]["repeated_cv_metrics"]
        gain = result["paired_gains_over_routine"].get(model_name, {}).get(
            "auroc_gain_over_routine", {}
        )
        rows.append(
            {
                "feature_set": labels[model_name],
                "feature_count": result["models"][model_name]["feature_count"],
                "mean_auroc": metrics["auroc"]["mean"],
                "sd_auroc": metrics["auroc"]["sd"],
                "mean_pr_auc": metrics["pr_auc"]["mean"],
                "mean_balanced_accuracy": metrics["balanced_accuracy"]["mean"],
                "mean_auroc_gain_vs_routine": gain.get("mean", 0.0),
                "fraction_folds_auroc_gain_above_zero": gain.get(
                    "fraction_of_repeated_folds_above_zero"
                ),
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(TABLE_FILE, index=False, float_format="%.6f")

    means = table["mean_auroc"].to_numpy()
    standard_deviations = table["sd_auroc"].to_numpy()
    colors = ["#7A7A7A", "#5B8FF9", "#6DC8EC", "#F6A04D", "#4CB391", "#5941A9"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
        }
    )
    figure, axis = plt.subplots(figsize=(8.0, 4.8))
    positions = np.arange(len(table))
    for position, mean, standard_deviation, color in zip(
        positions, means, standard_deviations, colors
    ):
        axis.errorbar(
            mean,
            position,
            xerr=standard_deviation,
            fmt="o",
            markersize=8,
            color=color,
            ecolor="#333333",
            elinewidth=1.2,
            capsize=3,
            markeredgecolor="white",
            markeredgewidth=0.8,
            zorder=3,
        )
    axis.axvline(
        means[0],
        color="#555555",
        linestyle="--",
        linewidth=1,
    )
    axis.set_yticks(positions, table["feature_set"])
    axis.invert_yaxis()
    axis.set_xlim(0.60, 1.00)
    axis.set_xlabel("Mean AUROC across repeated cross-validation folds")
    axis.set_title("Kaggle PCOS feature-block performance (development cohort only)")
    axis.xaxis.grid(True, color="#E6E6E6", linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    for position, mean in zip(positions, means):
        axis.text(mean + 0.006, position, f"{mean:.3f}", va="center", fontsize=9)
    figure.text(
        0.01,
        0.01,
        "Points show mean AUROC; error bars show SD across 5-fold CV repeated 10 times (50 dependent folds). "
        "Dashed line marks the routine-feature baseline.",
        fontsize=8,
        color="#555555",
    )
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    figure.savefig(FIGURE_FILE, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main() -> None:
    block_audit = validate_feature_blocks()
    raw = pd.read_csv(INPUT_FILE)
    X_development, y_development, cohort_audit = prepare_development_data(raw)

    repeated_cv = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=10,
        random_state=RANDOM_SEED,
    )
    shared_splits = list(repeated_cv.split(X_development, y_development))
    scoring = {
        "auroc": "roc_auc",
        "pr_auc": "average_precision",
        "balanced_accuracy": "balanced_accuracy",
        "negative_brier_score": "neg_brier_score",
    }

    fold_metrics: dict[str, dict[str, np.ndarray]] = {}
    model_results = {}
    for model_name, features in MODEL_FEATURES.items():
        scores = cross_validate(
            build_pipeline(features),
            X_development[features],
            y_development,
            cv=shared_splits,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
        )
        metrics = {
            "auroc": np.asarray(scores["test_auroc"], dtype=float),
            "pr_auc": np.asarray(scores["test_pr_auc"], dtype=float),
            "balanced_accuracy": np.asarray(scores["test_balanced_accuracy"], dtype=float),
            "brier_score": -np.asarray(scores["test_negative_brier_score"], dtype=float),
        }
        fold_metrics[model_name] = metrics
        model_results[model_name] = {
            "feature_count": len(features),
            "features": features,
            "repeated_cv_metrics": {
                metric_name: summarize(values) for metric_name, values in metrics.items()
            },
        }

    routine_metrics = fold_metrics["routine"]
    paired_gains = {}
    for model_name, metrics in fold_metrics.items():
        if model_name == "routine":
            continue
        paired_gains[model_name] = {}
        for metric_name in ("auroc", "pr_auc", "balanced_accuracy"):
            differences = metrics[metric_name] - routine_metrics[metric_name]
            paired_gains[model_name][f"{metric_name}_gain_over_routine"] = {
                "mean": safe_float(differences.mean()),
                "sd": safe_float(differences.std(ddof=1)),
                "empirical_2_5_percentile": safe_float(np.percentile(differences, 2.5)),
                "empirical_97_5_percentile": safe_float(np.percentile(differences, 97.5)),
                "fraction_of_repeated_folds_above_zero": safe_float((differences > 0).mean()),
            }

    ranking = sorted(
        (
            {
                "model": model_name,
                "mean_auroc": model_results[model_name]["repeated_cv_metrics"]["auroc"]["mean"],
            }
            for model_name in MODEL_FEATURES
        ),
        key=lambda item: item["mean_auroc"],
        reverse=True,
    )

    result = {
        "analysis": "Kaggle development-only feature-block comparison",
        "analysis_role": "explanatory development analysis; not final model selection",
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "random_seed": RANDOM_SEED,
        "final_test_set_accessed": False,
        "final_test_set_note": (
            "The original deterministic split was recreated solely to set aside the same locked "
            "test rows. No test outcomes, predictions, or performance metrics were inspected."
        ),
        "cohort_audit": cohort_audit,
        "feature_block_audit": block_audit,
        "feature_blocks": FEATURE_BLOCKS,
        "cross_validation": {
            "method": "RepeatedStratifiedKFold",
            "splits": 5,
            "repeats": 10,
            "shared_fold_count": len(shared_splits),
            "same_splits_used_for_every_model": True,
            "preprocessing_fitted_within_each_training_fold": True,
        },
        "models": model_results,
        "paired_gains_over_routine": paired_gains,
        "ranking_by_mean_repeated_cv_auroc": ranking,
        "uncertainty_note": (
            "Paired percentiles summarize the distribution of repeated-fold differences. "
            "Because repeated cross-validation folds are dependent, they are not formal confidence intervals."
        ),
        "clinical_interpretation_caution": (
            "Symptoms, laboratory measurements, and ultrasound findings may have been collected during "
            "diagnostic workup. Their predictive contribution should not be interpreted as prospective "
            "screening utility without known measurement timing and external validation."
        ),
        "software": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    create_summary_outputs(result)

    print(f"Development patients: {len(y_development)}")
    print("Mean repeated-CV AUROC:")
    for item in ranking:
        print(f"  {item['model']}: {item['mean_auroc']:.3f}")
    print(f"Saved one aggregate result: {OUTPUT_FILE}")
    print(f"Saved summary table: {TABLE_FILE}")
    print(f"Saved summary figure: {FIGURE_FILE}")
    print("Locked final test set accessed for evaluation: no")


if __name__ == "__main__":
    main()
