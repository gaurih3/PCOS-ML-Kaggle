"""Calculate standardized routine-feature differences across PCOS datasets.

The analysis uses the same age, pregnancy, and plausibility rules as the
harmonized descriptive comparison. Standardized mean differences are signed:
the first named group minus the second named group, divided by the pooled SD.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd


KAGGLE_FILE = Path("outputs/cleaned_datasets/kaggle_cleaned.csv")
UK_FILE = Path("outputs/cleaned_datasets/kentucky_cleaned.csv")
AOU_FILE = Path("outputs/all_of_us_case_control_results.json")

FEATURES = {
    "age": "Age (years)",
    "bmi": "BMI (kg/m²)",
    "systolic_bp": "Systolic BP (mmHg)",
    "diastolic_bp": "Diastolic BP (mmHg)",
}


def summarize(values: pd.Series) -> dict[str, float | int]:
    numeric = pd.to_numeric(values, errors="coerce").dropna().astype(float)
    return {
        "n": int(numeric.size),
        "mean": float(numeric.mean()),
        "sd": float(numeric.std(ddof=1)),
    }


def standardized_mean_difference(first: dict, second: dict) -> float:
    """Return Cohen's d using the sample-size-weighted pooled SD."""
    numerator = (first["n"] - 1) * first["sd"] ** 2 + (second["n"] - 1) * second["sd"] ** 2
    denominator = first["n"] + second["n"] - 2
    pooled_sd = np.sqrt(numerator / denominator)
    if not np.isfinite(pooled_sd) or pooled_sd == 0:
        return float("nan")
    return float((first["mean"] - second["mean"]) / pooled_sd)


def prepare_kaggle() -> dict[str, dict[str, dict]]:
    raw = pd.read_csv(KAGGLE_FILE)
    eligible = raw.loc[
        raw["Age (yrs)"].between(18, 45, inclusive="both")
        & (raw["Pregnant(Y/N)"] == 0)
    ].copy()
    mapping = {
        "age": "Age (yrs)",
        "bmi": "BMI",
        "systolic_bp": "BP_Systolic (mmHg)",
        "diastolic_bp": "BP_Diastolic (mmHg)",
    }
    eligible.loc[~eligible["BMI"].between(10, 100, inclusive="both"), "BMI"] = np.nan
    eligible.loc[
        ~eligible["BP_Systolic (mmHg)"].between(60, 260, inclusive="both"),
        "BP_Systolic (mmHg)",
    ] = np.nan
    eligible.loc[
        ~eligible["BP_Diastolic (mmHg)"].between(30, 160, inclusive="both"),
        "BP_Diastolic (mmHg)",
    ] = np.nan
    return {
        group: {
            feature: summarize(subset[column])
            for feature, column in mapping.items()
        }
        for group, subset in {
            "cases": eligible.loc[eligible["PCOS (Y/N)"] == 1],
            "controls": eligible.loc[eligible["PCOS (Y/N)"] == 0],
        }.items()
    }


def prepare_uk() -> dict[str, dict]:
    raw = pd.read_csv(UK_FILE)
    eligible = raw.loc[
        raw["Age (yrs)"].between(18, 45, inclusive="both")
        & (raw["Pregnant (Y/N)"] == 0)
    ].copy()
    mapping = {
        "age": "Age (yrs)",
        "bmi": "BMI",
        "systolic_bp": "BP_Systolic (mmHg)",
        "diastolic_bp": "BP_Diastolic (mmHg)",
    }
    eligible.loc[~eligible["BMI"].between(10, 100, inclusive="both"), "BMI"] = np.nan
    eligible.loc[
        ~eligible["BP_Systolic (mmHg)"].between(60, 260, inclusive="both"),
        "BP_Systolic (mmHg)",
    ] = np.nan
    eligible.loc[
        ~eligible["BP_Diastolic (mmHg)"].between(30, 160, inclusive="both"),
        "BP_Diastolic (mmHg)",
    ] = np.nan
    return {feature: summarize(eligible[column]) for feature, column in mapping.items()}


def prepare_all_of_us() -> dict[str, dict[str, dict]]:
    report = json.loads(AOU_FILE.read_text(encoding="utf-8"))
    distributions = report["feature_distributions"]
    return {
        group: {
            feature: {
                "n": int(distributions[group][source_feature]["available_n"]),
                "mean": float(distributions[group][source_feature]["mean"]),
                "sd": float(distributions[group][source_feature]["sd"]),
            }
            for feature, source_feature in {
                "age": "age_at_index",
                "bmi": "bmi",
                "systolic_bp": "systolic_bp",
                "diastolic_bp": "diastolic_bp",
            }.items()
        }
        for group in ("cases", "controls")
    }


def build_report() -> dict:
    kaggle = prepare_kaggle()
    all_of_us = prepare_all_of_us()
    uk = prepare_uk()

    comparisons = {
        "Kaggle PCOS minus controls": {
            feature: standardized_mean_difference(kaggle["cases"][feature], kaggle["controls"][feature])
            for feature in FEATURES
        },
        "All of Us PCOS minus controls": {
            feature: standardized_mean_difference(all_of_us["cases"][feature], all_of_us["controls"][feature])
            for feature in FEATURES
        },
        "All of Us PCOS minus Kaggle PCOS": {
            feature: standardized_mean_difference(all_of_us["cases"][feature], kaggle["cases"][feature])
            for feature in FEATURES
        },
        "UK PCOS minus Kaggle PCOS": {
            feature: standardized_mean_difference(uk[feature], kaggle["cases"][feature])
            for feature in FEATURES
        },
        "UK PCOS minus All of Us PCOS": {
            feature: standardized_mean_difference(uk[feature], all_of_us["cases"][feature])
            for feature in FEATURES
        },
    }
    return {
        "method": {
            "measure": "Cohen's d standardized mean difference",
            "formula": "(mean of first named group - mean of second named group) / sample-size-weighted pooled SD",
            "interpretation": "Magnitude is descriptive; no p-value threshold is applied. Positive values mean the first named group is higher.",
            "eligibility": "Age 18-45 years; pregnancy excluded",
            "plausibility": "BMI 10-100; systolic BP 60-260; diastolic BP 30-160",
        },
        "feature_labels": FEATURES,
        "group_summaries": {
            "Kaggle PCOS": kaggle["cases"],
            "Kaggle controls": kaggle["controls"],
            "All of Us PCOS": all_of_us["cases"],
            "All of Us controls": all_of_us["controls"],
            "UK PCOS": uk,
        },
        "standardized_mean_differences": comparisons,
    }


def _mix(start: str, end: str, fraction: float) -> str:
    start_rgb = tuple(int(start[index : index + 2], 16) for index in (1, 3, 5))
    end_rgb = tuple(int(end[index : index + 2], 16) for index in (1, 3, 5))
    values = [round(a + (b - a) * fraction) for a, b in zip(start_rgb, end_rgb)]
    return "#" + "".join(f"{value:02x}" for value in values)


def _cell_color(value: float) -> str:
    clipped = max(-1.2, min(1.2, value))
    if clipped < 0:
        return _mix("#ffffff", "#3b7fb6", abs(clipped) / 1.2)
    return _mix("#ffffff", "#d87535", clipped / 1.2)


def write_svg(report: dict, path: Path) -> None:
    comparisons = list(report["standardized_mean_differences"])
    feature_keys = ["age", "bmi", "systolic_bp", "diastolic_bp"]
    feature_labels = report["feature_labels"]
    headers = [
        "Kaggle PCOS|vs controls",
        "All of Us PCOS|vs controls",
        "All of Us PCOS|vs Kaggle PCOS",
        "UK PCOS|vs Kaggle PCOS",
        "UK PCOS|vs All of Us PCOS",
    ]
    width, height = 1500, 560
    left, top = 285, 170
    cell_width, cell_height = 235, 72
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,Helvetica,sans-serif}.title{font-size:30px;font-weight:700;fill:#1f1f1f}.subtitle{font-size:16px;font-style:italic;fill:#666}.header{font-size:16px;font-weight:700;fill:#fff}.label{font-size:17px;font-weight:700;fill:#1f4e79}.value{font-size:19px;fill:#222}.valueStrong{font-size:19px;font-weight:700;fill:#fff}.note{font-size:14px;fill:#555}</style>',
        '<text x="36" y="48" class="title">Standardized differences across PCOS datasets</text>',
        '<text x="36" y="82" class="subtitle">Positive values indicate the first named group is higher. Values are Cohen’s d.</text>',
        f'<rect x="36" y="{top - cell_height}" width="{left - 36}" height="{cell_height}" fill="#2b5d87"/>',
        f'<text x="{(36 + left) / 2}" y="{top - 28}" text-anchor="middle" class="header">Feature</text>',
    ]
    for column, header in enumerate(headers):
        x = left + column * cell_width
        parts.append(f'<rect x="{x}" y="{top - cell_height}" width="{cell_width}" height="{cell_height}" fill="#2b5d87" stroke="#ffffff"/>')
        first, second = header.split("|")
        center = x + cell_width / 2
        parts.append(f'<text x="{center}" y="{top - 39}" text-anchor="middle" class="header">{escape(first)}</text>')
        parts.append(f'<text x="{center}" y="{top - 17}" text-anchor="middle" class="header">{escape(second)}</text>')
    for row, feature in enumerate(feature_keys):
        y = top + row * cell_height
        parts.append(f'<rect x="36" y="{y}" width="{left - 36}" height="{cell_height}" fill="#ffffff" stroke="#d9e2f3"/>')
        parts.append(f'<text x="50" y="{y + 44}" class="label">{escape(feature_labels[feature])}</text>')
        for column, comparison in enumerate(comparisons):
            value = report["standardized_mean_differences"][comparison][feature]
            x = left + column * cell_width
            fill = _cell_color(value)
            value_class = "valueStrong" if abs(value) >= 0.75 else "value"
            parts.append(f'<rect x="{x}" y="{y}" width="{cell_width}" height="{cell_height}" fill="{fill}" stroke="#d9e2f3"/>')
            parts.append(f'<text x="{x + cell_width / 2}" y="{y + 45}" text-anchor="middle" class="{value_class}">{value:.2f}</text>')
    note_y = top + len(feature_keys) * cell_height + 42
    parts.extend(
        [
            f'<rect x="36" y="{note_y - 17}" width="18" height="18" fill="#79a9cc"/>',
            f'<text x="62" y="{note_y - 3}" class="note">First group lower</text>',
            f'<rect x="205" y="{note_y - 17}" width="18" height="18" fill="#ffffff" stroke="#d9d9d9"/>',
            f'<text x="231" y="{note_y - 3}" class="note">Similar</text>',
            f'<rect x="330" y="{note_y - 17}" width="18" height="18" fill="#df8952"/>',
            f'<text x="356" y="{note_y - 3}" class="note">First group higher</text>',
            f'<text x="{width - 36}" y="{note_y - 3}" text-anchor="end" class="note">Age 18–45; pregnancy excluded; feature-specific available observations</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-output", type=Path)
    parser.add_argument("--figure-output", type=Path)
    args = parser.parse_args()
    report = build_report()
    text = json.dumps(report, indent=2, allow_nan=False)
    print(text)
    if args.json_output:
        args.json_output.write_text(text, encoding="utf-8")
    if args.figure_output:
        write_svg(report, args.figure_output)


if __name__ == "__main__":
    main()
