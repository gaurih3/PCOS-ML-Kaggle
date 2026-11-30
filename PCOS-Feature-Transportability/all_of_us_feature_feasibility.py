"""Create one aggregate PCOS feature-availability report in All of Us Workbench.

Run this file only inside the All of Us Researcher Workbench. It queries the
existing PCOSBroadCohort generated in CDR v9 and writes one small, aggregate
CSV. It does not export participant-level records.
"""

import argparse

import pandas as pd
import pandas_gbq
from google.cloud import bigquery


OUTPUT_FILE = "pcos_feature_feasibility.csv"


FEATURE_SQL = r"""
WITH pcos_cohort AS (
  SELECT id AS person_id
  FROM `wb-affable-acorn-7941.R2025Q4R6_index_060426`.T_ENT_person
  WHERE id IN (
    SELECT person_id
    FROM `wb-affable-acorn-7941.R2025Q4R6_index_060426`.T_ENT_conditionOccurrence
    WHERE condition_concept_id IN (
      SELECT descendant
      FROM `wb-affable-acorn-7941.R2025Q4R6_index_060426`.T_HAD_conditionConcept_default
      WHERE ancestor = 40443308
      UNION ALL
      SELECT 40443308
    )
  )
),
feature_defs AS (
  SELECT *
  FROM UNNEST([
    STRUCT('Routine measurement' AS category, 'BMI' AS feature,
           r'Measurement' AS allowed_domains,
           r'body mass index|\bbmi\b' AS name_pattern),
    STRUCT('Routine measurement', 'Height',
           r'Measurement',
           r'body height|height measured|standing height'),
    STRUCT('Routine measurement', 'Weight',
           r'Measurement',
           r'body weight|weight measured'),
    STRUCT('Routine measurement', 'Waist circumference',
           r'Measurement',
           r'waist circumference'),
    STRUCT('Routine measurement', 'Systolic blood pressure',
           r'Measurement',
           r'systolic blood pressure'),
    STRUCT('Routine measurement', 'Diastolic blood pressure',
           r'Measurement',
           r'diastolic blood pressure'),

    STRUCT('PCOS clinical feature', 'Hirsutism',
           r'Condition|Observation',
           r'hirsutism|excessive hair growth'),
    STRUCT('PCOS clinical feature', 'Acanthosis nigricans',
           r'Condition|Observation',
           r'acanthosis nigricans'),
    STRUCT('PCOS clinical feature', 'Acne',
           r'Condition|Observation',
           r'(^|[^a-z])acne([^a-z]|$)'),
    STRUCT('PCOS clinical feature', 'Irregular menstruation',
           r'Condition|Observation',
           r'irregular menstruation|irregular menstrual|irregular periods'),
    STRUCT('PCOS clinical feature', 'Oligomenorrhea',
           r'Condition|Observation',
           r'oligomenorrh'),
    STRUCT('PCOS clinical feature', 'Amenorrhea',
           r'Condition|Observation',
           r'amenorrh'),

    STRUCT('Hormone laboratory', 'Testosterone',
           r'Measurement',
           r'testosterone'),
    STRUCT('Hormone laboratory', 'Sex hormone-binding globulin',
           r'Measurement',
           r'sex hormone.binding globulin|\bshbg\b'),
    STRUCT('Hormone laboratory', 'DHEA-S',
           r'Measurement',
           r'dehydroepiandrosterone sulfate|dehydroepiandrosterone sulphate|\bdhea.?s\b'),
    STRUCT('Hormone laboratory', 'Luteinizing hormone',
           r'Measurement',
           r'luteinizing hormone|luteinising hormone|lutropin'),
    STRUCT('Hormone laboratory', 'Follicle-stimulating hormone',
           r'Measurement',
           r'follicle.stimulating hormone|follitropin'),
    STRUCT('Hormone laboratory', 'Anti-Mullerian hormone',
           r'Measurement',
           r'anti.mullerian hormone|mullerian inhibiting substance'),
    STRUCT('Hormone laboratory', 'Prolactin',
           r'Measurement',
           r'prolactin'),
    STRUCT('Hormone laboratory', 'Thyroid-stimulating hormone',
           r'Measurement',
           r'thyroid.stimulating hormone|thyrotropin|\btsh\b'),

    STRUCT('Metabolic laboratory', 'Glucose',
           r'Measurement',
           r'glucose'),
    STRUCT('Metabolic laboratory', 'Hemoglobin A1c',
           r'Measurement',
           r'hemoglobin a1c|haemoglobin a1c|glycated hemoglobin|\bhba1c\b'),
    STRUCT('Metabolic laboratory', 'Insulin',
           r'Measurement',
           r'(^|[^a-z])insulin([^a-z]|$)'),

    STRUCT('Imaging or morphology', 'Pelvic or ovarian ultrasound',
           r'Procedure|Observation',
           r'(pelvic|transvaginal|ovarian|ovary).*(ultrasound|ultrasonograph)|(ultrasound|ultrasonograph).*(pelvic|transvaginal|ovarian|ovary)'),
    STRUCT('Imaging or morphology', 'Follicle count',
           r'Measurement|Observation|Procedure',
           r'antral follicle|follicle count'),

    STRUCT('Related condition', 'Infertility',
           r'Condition',
           r'female infertility|infertility due to|infertility, female'),
    STRUCT('Related condition', 'Obesity',
           r'Condition',
           r'(^|[^a-z])obesity([^a-z]|$)'),
    STRUCT('Related condition', 'Type 2 diabetes',
           r'Condition',
           r'type 2 diabetes|type ii diabetes')
  ])
),
measurement_events AS (
  SELECT
    m.person_id,
    'Measurement' AS domain,
    LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name,
    CONCAT(COALESCE(c.concept_name, ''),
           IF(sc.concept_name IS NULL OR sc.concept_name = c.concept_name,
              '', CONCAT(' [source: ', sc.concept_name, ']'))) AS display_concept,
    m.value_as_number IS NOT NULL AS has_numeric_value
  FROM `wb-affable-acorn-7941.R2025Q4R6`.measurement AS m
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = m.measurement_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = m.measurement_source_concept_id
  WHERE m.person_id IN (SELECT person_id FROM pcos_cohort)
),
observation_events AS (
  SELECT
    o.person_id,
    'Observation' AS domain,
    LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name,
    CONCAT(COALESCE(c.concept_name, ''),
           IF(sc.concept_name IS NULL OR sc.concept_name = c.concept_name,
              '', CONCAT(' [source: ', sc.concept_name, ']'))) AS display_concept,
    o.value_as_number IS NOT NULL AS has_numeric_value
  FROM `wb-affable-acorn-7941.R2025Q4R6`.observation AS o
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = o.observation_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = o.observation_source_concept_id
  WHERE o.person_id IN (SELECT person_id FROM pcos_cohort)
),
condition_events AS (
  SELECT
    co.person_id,
    'Condition' AS domain,
    LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name,
    CONCAT(COALESCE(c.concept_name, ''),
           IF(sc.concept_name IS NULL OR sc.concept_name = c.concept_name,
              '', CONCAT(' [source: ', sc.concept_name, ']'))) AS display_concept,
    FALSE AS has_numeric_value
  FROM `wb-affable-acorn-7941.R2025Q4R6`.condition_occurrence AS co
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = co.condition_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = co.condition_source_concept_id
  WHERE co.person_id IN (SELECT person_id FROM pcos_cohort)
),
procedure_events AS (
  SELECT
    po.person_id,
    'Procedure' AS domain,
    LOWER(CONCAT(COALESCE(c.concept_name, ''), ' ', COALESCE(sc.concept_name, ''))) AS searchable_name,
    CONCAT(COALESCE(c.concept_name, ''),
           IF(sc.concept_name IS NULL OR sc.concept_name = c.concept_name,
              '', CONCAT(' [source: ', sc.concept_name, ']'))) AS display_concept,
    FALSE AS has_numeric_value
  FROM `wb-affable-acorn-7941.R2025Q4R6`.procedure_occurrence AS po
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS c
    ON c.concept_id = po.procedure_concept_id
  LEFT JOIN `wb-affable-acorn-7941.R2025Q4R6`.concept AS sc
    ON sc.concept_id = po.procedure_source_concept_id
  WHERE po.person_id IN (SELECT person_id FROM pcos_cohort)
),
all_events AS (
  SELECT * FROM measurement_events
  UNION ALL SELECT * FROM observation_events
  UNION ALL SELECT * FROM condition_events
  UNION ALL SELECT * FROM procedure_events
),
matched AS (
  SELECT
    fd.category,
    fd.feature,
    e.domain,
    e.person_id,
    e.display_concept,
    e.has_numeric_value
  FROM feature_defs AS fd
  JOIN all_events AS e
    ON REGEXP_CONTAINS(e.domain, fd.allowed_domains)
   AND REGEXP_CONTAINS(e.searchable_name, fd.name_pattern)
   AND NOT (
     (fd.feature = 'Pelvic or ovarian ultrasound'
      AND REGEXP_CONTAINS(e.searchable_name,
                          r'pregnan|fetal|fetus|gestation|obstetric|nuchal'))
     OR
     (fd.feature = 'Thyroid-stimulating hormone'
      AND REGEXP_CONTAINS(e.searchable_name, r'antibody|receptor'))
     OR
     (fd.feature = 'Hemoglobin A1c'
      AND REGEXP_CONTAINS(e.searchable_name, r'estimated from glycated'))
     OR
     (fd.feature = 'Insulin'
      AND REGEXP_CONTAINS(e.searchable_name, r'pump|therapy|treatment|allerg|drug'))
   )
),
feature_counts AS (
  SELECT
    category,
    feature,
    STRING_AGG(DISTINCT domain, ', ' ORDER BY domain) AS matched_domains,
    COUNT(DISTINCT person_id) AS patients_with_record,
    COUNT(DISTINCT IF(has_numeric_value, person_id, NULL)) AS patients_with_numeric_value,
    COUNT(*) AS matching_records,
    ARRAY_TO_STRING(
      ARRAY_AGG(DISTINCT NULLIF(display_concept, '') IGNORE NULLS LIMIT 5),
      '; '
    ) AS example_matched_concepts
  FROM matched
  GROUP BY category, feature
),
cohort_size AS (
  SELECT COUNT(*) AS n FROM pcos_cohort
)
SELECT
  fd.category,
  fd.feature,
  cs.n AS pcos_cohort_size,
  COALESCE(fc.matched_domains, '') AS matched_domains,
  COALESCE(fc.patients_with_record, 0) AS patients_with_record,
  ROUND(100 * SAFE_DIVIDE(COALESCE(fc.patients_with_record, 0), cs.n), 2) AS percent_with_record,
  COALESCE(fc.patients_with_numeric_value, 0) AS patients_with_numeric_value,
  ROUND(100 * SAFE_DIVIDE(COALESCE(fc.patients_with_numeric_value, 0), cs.n), 2) AS percent_with_numeric_value,
  CASE
    WHEN fd.category IN ('Routine measurement', 'Hormone laboratory', 'Metabolic laboratory')
      OR fd.feature = 'Follicle count'
      THEN COALESCE(fc.patients_with_numeric_value, 0)
    ELSE COALESCE(fc.patients_with_record, 0)
  END AS patients_with_usable_feature,
  ROUND(100 * SAFE_DIVIDE(
    CASE
      WHEN fd.category IN ('Routine measurement', 'Hormone laboratory', 'Metabolic laboratory')
        OR fd.feature = 'Follicle count'
        THEN COALESCE(fc.patients_with_numeric_value, 0)
      ELSE COALESCE(fc.patients_with_record, 0)
    END,
    cs.n
  ), 2) AS percent_with_usable_feature,
  COALESCE(fc.matching_records, 0) AS matching_records,
  COALESCE(fc.example_matched_concepts, '') AS example_matched_concepts
FROM feature_defs AS fd
CROSS JOIN cohort_size AS cs
LEFT JOIN feature_counts AS fc
  USING (category, feature)
ORDER BY
  CASE fd.category
    WHEN 'Routine measurement' THEN 1
    WHEN 'PCOS clinical feature' THEN 2
    WHEN 'Hormone laboratory' THEN 3
    WHEN 'Metabolic laboratory' THEN 4
    WHEN 'Imaging or morphology' THEN 5
    WHEN 'Related condition' THEN 6
    ELSE 7
  END,
  fd.feature
"""


def read_bigquery(sql: str) -> pd.DataFrame:
    """Run a Workbench query, falling back if the Storage API is unavailable."""
    try:
        return pandas_gbq.read_gbq(
            sql,
            dialect="standard",
            use_bqstorage_api=True,
            progress_bar_type="tqdm_notebook",
        )
    except Exception:
        return pandas_gbq.read_gbq(
            sql,
            dialect="standard",
            use_bqstorage_api=False,
            progress_bar_type="tqdm_notebook",
        )


def suppress_small_cells(value: int) -> str:
    """Create a shareable count consistent with All of Us small-cell rules."""
    value = int(value)
    if 0 < value < 20:
        return "<20"
    return str(value)


def estimate_query() -> None:
    """Dry-run the query without processing data or incurring query charges."""
    client = bigquery.Client()
    config = bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)
    job = client.query(FEATURE_SQL, job_config=config)
    tib = job.total_bytes_processed / (1024**4)
    estimated_usd = tib * 6.25
    print(f"Estimated data scanned: {tib:.4f} TiB")
    print(f"Approximate on-demand query cost before credits/free tier: ${estimated_usd:.2f}")
    print("This was a dry run; the feature query was not executed.")


def create_report() -> pd.DataFrame:
    """Run the aggregate query, suppress small cells, and save one CSV."""
    results = read_bigquery(FEATURE_SQL)

    # Create the only displayed/exported table. Exact counts below 20 are suppressed.
    report = results.copy()
    report["patients_with_record"] = report["patients_with_record"].map(
        suppress_small_cells
    )
    report["patients_with_numeric_value"] = report[
        "patients_with_numeric_value"
    ].map(suppress_small_cells)
    report["patients_with_usable_feature"] = report[
        "patients_with_usable_feature"
    ].map(suppress_small_cells)
    small_record_cells = results["patients_with_record"].between(1, 19)
    small_numeric_cells = results["patients_with_numeric_value"].between(1, 19)
    small_usable_cells = results["patients_with_usable_feature"].between(1, 19)
    report.loc[small_record_cells, "percent_with_record"] = pd.NA
    report.loc[small_numeric_cells, "percent_with_numeric_value"] = pd.NA
    report.loc[small_usable_cells, "percent_with_usable_feature"] = pd.NA

    report.to_csv(OUTPUT_FILE, index=False)
    print(f"PCOS cohort size: {int(results['pcos_cohort_size'].iloc[0]):,}")
    print(f"Saved one aggregate report: {OUTPUT_FILE}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Perform a no-charge dry run and print the estimated query cost.",
    )
    args = parser.parse_args()

    if args.estimate_only:
        estimate_query()
        return

    report = create_report()
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
