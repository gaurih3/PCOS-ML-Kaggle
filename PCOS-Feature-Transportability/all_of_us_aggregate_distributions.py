"""Create an aggregate-only All of Us PCOS feature distribution report.

Run inside an All of Us governed workspace. The analytic cohort remains in
BigQuery; only twelve aggregate rows (three groups by four features) are saved.
"""

import argparse
import ast
import csv
import os
from pathlib import Path

SOURCE_FILE = Path("all_of_us_case_control_experiment.py")
OUTPUT_FILE = Path("pcos_feature_distributions.csv")
RANDOM_SEED = 42


def load_analytic_sql() -> str:
    """Read ANALYTIC_SQL without importing or executing the modeling script."""
    tree = ast.parse(SOURCE_FILE.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "ANALYTIC_SQL":
                    return ast.literal_eval(node.value).strip().rstrip(";")
    raise RuntimeError(f"ANALYTIC_SQL was not found in {SOURCE_FILE}")


def aggregate_sql() -> str:
    analytic = load_analytic_sql()
    return f"""
WITH analytic AS (
{analytic}
),
grouped AS (
  SELECT 'overall' AS group_name, * FROM analytic
  UNION ALL
  SELECT 'cases' AS group_name, * FROM analytic WHERE pcos_label = 1
  UNION ALL
  SELECT 'controls' AS group_name, * FROM analytic WHERE pcos_label = 0
),
long_values AS (
  SELECT group_name, 'age_at_index' AS feature,
         CAST(age_at_index AS FLOAT64) AS feature_value FROM grouped
  UNION ALL
  SELECT group_name, 'bmi', bmi FROM grouped
  UNION ALL
  SELECT group_name, 'systolic_bp', systolic_bp FROM grouped
  UNION ALL
  SELECT group_name, 'diastolic_bp', diastolic_bp FROM grouped
),
windowed AS (
  SELECT
    group_name,
    feature,
    COUNT(*) OVER (PARTITION BY group_name, feature) AS total_n,
    COUNT(feature_value) OVER (PARTITION BY group_name, feature) AS available_n,
    AVG(feature_value) OVER (PARTITION BY group_name, feature) AS mean,
    STDDEV_SAMP(feature_value) OVER (PARTITION BY group_name, feature) AS sd,
    PERCENTILE_CONT(feature_value, 0.50)
      OVER (PARTITION BY group_name, feature) AS median,
    PERCENTILE_CONT(feature_value, 0.25)
      OVER (PARTITION BY group_name, feature) AS q1,
    PERCENTILE_CONT(feature_value, 0.75)
      OVER (PARTITION BY group_name, feature) AS q3,
    MIN(feature_value) OVER (PARTITION BY group_name, feature) AS minimum,
    MAX(feature_value) OVER (PARTITION BY group_name, feature) AS maximum
  FROM long_values
)
SELECT DISTINCT
  group_name,
  feature,
  total_n,
  available_n,
  total_n - available_n AS missing_n,
  mean,
  sd,
  median,
  q1,
  q3,
  minimum,
  maximum
FROM windowed
ORDER BY
  CASE group_name WHEN 'overall' THEN 1 WHEN 'cases' THEN 2 ELSE 3 END,
  CASE feature WHEN 'age_at_index' THEN 1 WHEN 'bmi' THEN 2
               WHEN 'systolic_bp' THEN 3 ELSE 4 END
"""


def query_config(dry_run: bool):
    from google.cloud import bigquery

    config = bigquery.QueryJobConfig(dry_run=dry_run, use_query_cache=False)
    config.query_parameters = [
        bigquery.ScalarQueryParameter("seed", "INT64", RANDOM_SEED)
    ]
    return config


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--write-sql", type=Path)
    args = parser.parse_args()

    sql = aggregate_sql()
    if args.write_sql:
        args.write_sql.write_text(sql, encoding="utf-8")
        print(f"Saved aggregate SQL to {args.write_sql}")
        return

    from google.cloud import bigquery

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    client = bigquery.Client(project=project)

    if args.estimate_only:
        job = client.query(sql, job_config=query_config(dry_run=True))
        tib = job.total_bytes_processed / (1024**4)
        print(f"Estimated data scanned: {tib:.4f} TiB")
        print(f"Approximate on-demand query cost before credits: ${tib * 6.25:.2f}")
        print("Dry run only; the query was not executed.")
        return

    rows = [dict(row.items()) for row in client.query(
        sql, job_config=query_config(dry_run=False)
    ).result()]
    if not rows:
        raise RuntimeError("The aggregate query returned no rows")

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} aggregate rows to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
