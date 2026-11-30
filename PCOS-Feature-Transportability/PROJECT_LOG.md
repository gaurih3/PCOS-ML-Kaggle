# Log to note actions and reasonings for PCOS Model Building 

## 2026-07-21 — Evaluation Rebuild

### Why the modeling section was changed

The previous notebook called `SMOTE.fit_resample(X, y)` before creating the
train/test split. It then split `X_res` and `y_res`, which allowed the held-out
test set to contain synthetic samples created using the complete dataset. The
notebook also calculated median imputations from all 541 patients before the
split. Both steps allowed information from nominally held-out patients to
influence model development and could inflate reported performance.

### Major changes

1. **Split original patients first.** The original 541 records are divided into
   an 80% development set and a 20% stratified test set before learned
   preprocessing or resampling.
2. **Locked the test set.** `X_test` and `y_test` are not used by imputation,
   SMOTENC, encoding, feature selection, cross-validation, or hyperparameter
   tuning. They are accessed only in the final evaluation cells.
3. **Moved imputation inside the pipeline.** Continuous features receive median
   imputation and categorical features receive most-frequent imputation. Each
   imputer is fitted independently inside a cross-validation training fold.
4. **Replaced global SMOTE with fold-local SMOTENC.** PCOS class balancing now
   occurs only within each training fold. SMOTENC is used because this dataset
   mixes continuous measurements with categorical and binary variables.
5. **Encoded categories after resampling.** Blood group, cycle code, and binary
   indicators are one-hot encoded only after SMOTENC has preserved their
   categorical nature.
6. **Restricted model selection to development patients.** Random Forest
   hyperparameters are chosen using five-fold shuffled stratified
   cross-validation on `X_train` and `y_train` only.
7. **Evaluated the natural test distribution.** The final test data are neither
   oversampled nor otherwise rebalanced. The decision threshold remains fixed
   at 0.50 and is not tuned against the test outcomes.
8. **Expanded final metrics.** The notebook now reports AUROC, PR-AUC, accuracy,
   balanced accuracy, sensitivity, specificity, Brier score, the confusion
   matrix, and a classification report.
9. **Added calibration diagnostics.** Final plots include ROC, precision–recall,
   and calibration curves based on the same locked test predictions.
10. **Removed runtime-dependent data downloading.** The notebook now locates
    the workbook either in the Kaggle input directory or in the project's
    `data/raw` directory. The current workbook already contains the analytic
    hormone variables, so it is not merged with a duplicate companion table.
11. **Preserved missing values until modeling.** Malformed AMH and beta-HCG
    tokens are converted to missing values, but no full-dataset median is used.
12. **Cleared legacy outputs.** Saved metrics and plots from the leakage-prone
    workflow were removed so they cannot be confused with corrected results.
13. **Used deterministic single-process fitting.** Grid search and Random Forest
    fitting use one worker to avoid platform-specific multiprocessing failures
    and make clean reruns more consistent across local and hosted notebooks.

### Reproducibility notes

- Random seed: `42`
- Test fraction: `20%`
- Development resampling: `SMOTENC`, inside cross-validation only
- Model-selection metric: development-set cross-validated AUROC
- Final test threshold: `0.50`
- Required packages: `pandas`, `numpy`, `matplotlib`, `seaborn`,
  `scikit-learn`, `imbalanced-learn`, and an Excel reader such as `openpyxl`
### Verification run

The revised notebook was executed sequentially from a clean Python process using
the local public Kaggle workbook. The run completed successfully with 432
development patients and 109 untouched test patients.

| Measure | Verification result |
|---|---:|
| Best mean development CV AUROC | 0.954 |
| Untouched-test AUROC | 0.935 |
| Untouched-test PR-AUC | 0.920 |
| Accuracy | 0.917 |
| Balanced accuracy | 0.896 |
| Sensitivity | 0.833 |
| Specificity | 0.959 |
| Brier score | 0.091 |

The confusion matrix was `[[70, 3], [6, 30]]` in `[[TN, FP], [FN, TP]]`
order. These values verify that the code runs and provide a reproducibility
checkpoint. They are based on one seeded holdout split and should not be treated
as final publication estimates without confidence intervals, repeated/nested
validation, and external validation.

Validation package versions were scikit-learn 1.9.0, imbalanced-learn 0.14.2,
pandas 3.0.3, and NumPy 2.5.1.

## 2026-07-21 — Minimal cleaning and missingness review

### Cleaning scope

The Kaggle and University of Kentucky source workbooks were cleaned using a
minimal-change policy. The final cleaned copies are stored only in
`outputs/cleaned_datasets/`; both raw workbooks and the Kentucky data dictionary
are stored in `data/raw/`.

- No patient rows were deleted.
- No missing clinical values were imputed.
- Questionable clinical values were preserved and flagged rather than erased.
- Blood group and cycle codes were not decoded.
- Reported FSH/LH and BMI were not recalculated or overwritten.
- Standardized progesterone, DHEA-S, and other harmonized features were not
  created during cleaning.
- Objective Kaggle parsing was limited to the malformed second beta-HCG token
  and the nonnumeric AMH token.
- Kentucky laboratory results with missing or ambiguous units were retained and
  flagged for review.
- `Source_Row`, `QC Review Required`, and `QC Flags` are the only audit columns
  added to each cleaned dataset.

### Cleaning validation and provenance

| Dataset | Rows before/after | Unique/missing/duplicate IDs | PCOS +/− | Flagged rows | Source SHA-256 |
|---|---:|---:|---:|---:|---|
| Kaggle | 541 / 541 | 541 / 0 / 0 | 177 / 364 | 11 | `b663ec9f491be419718e0935eb1c5b6c4923b527282230a73cfc9aca8533f742` |
| Kentucky | 5,397 / 5,397 | 5,397 / 0 / 0 | 5,397 / 0 | 341 | `a5a539a7209abd391aa07781e2aa8fc3b65b36785d2bde297f6a72f05bc294bd` |

Exactly two Kaggle source values were objectively corrected: one trailing
period was removed from a numeric second beta-HCG result, and one nonnumeric AMH
token was converted to missing. Five misspelled/inconsistent Kaggle headers and
the Kentucky cholesterol headers were standardized. Kentucky identifiers were
preserved as text, dates were formatted as ISO dates, and binary fields were
stored as nullable integers.

The following QC rules flag values without changing them:

- Kaggle: undocumented cycle codes; pulse outside 30–220 bpm; systolic pressure
  outside 60–260 mmHg; diastolic pressure outside 30–160 mmHg; FSH or LH outside
  0–200 mIU/mL; and vitamin D outside 0–300 ng/mL.
- Kentucky: laboratory values without units; ambiguous DHEA-S unit labels;
  height outside 120–220 cm; BMI outside 10–100; pulse outside 30–220 bpm; and
  abortion count outside 0–15.

The Kentucky extract contains no PCOS-negative controls, so it cannot
independently estimate specificity, false-positive rate, AUROC, or full
calibration for a PCOS-versus-control classifier.

### Notebook missingness section

One compact section was added to `pcos-ml-model.ipynb`. It reads the two cleaned
CSV files directly and generates results in notebook memory without creating
additional output files. The section includes:

1. A sorted feature-level missingness table for each cohort.
2. Kentucky laboratory value/unit completeness counts.
3. Kaggle missingness percentages stratified by PCOS status.
4. Patient-level feature-completeness summaries.
5. A two-panel figure showing the 15 most incomplete features in each cohort.

The missingness categories are descriptive only. They do not automatically
exclude variables or justify an assumption that values are missing completely
at random. Imputation and feature-exclusion decisions remain part of the later,
leakage-safe modeling workflow.

## 2026-07-21 18:57 PDT — Missingness feasibility update

**Purpose:** Evaluate whether missingness permits cross-dataset analysis.

**Kaggle results:** Missingness is negligible. Marriage duration, fast-food
status, and AMH each have one missing value; all other clinical features are
complete. Missingness does not differ meaningfully by PCOS status.

**Kentucky results:** Missingness is severe. Forty of 56 clinical value/unit
columns are more than 90% missing. The median patient has 25.7% of clinical
value fields available; 33.1% have any shared laboratory result and 11.3% have
at least three. Age is complete, while weight, height, and BMI are available for
83.3%, 79.2%, and 81.5% of patients. Initial cross-dataset analysis is therefore
limited mainly to age and anthropometric features.

**Feature assessment:**

| Features | Kentucky availability | Initial decision |
|---|---:|---|
| Age | 100% | Retain |
| Weight | 83.3% | Retain |
| Height | 79.2% | Retain |
| BMI | 81.5% | Retain |
| Systolic and diastolic blood pressure | 52.8% | Secondary analysis |
| Pulse | 46.1% | Secondary analysis |
| Respiratory rate | 12.1% | Exclude initially |
| Number of abortions | 22.1% | Exclude initially |
| Hemoglobin | 20.3% | Kentucky exploratory analysis only |
| TSH | 21.1% | Kentucky exploratory analysis only |
| FSH, LH, AMH, prolactin, vitamin D, and progesterone | 1.3–8.0% | Exclude from initial cross-dataset analysis |
| Pregnancy | 100%; all values are 0 as intended | Expected cohort eligibility criterion; exclude as a predictor |

The initial common feature set is age, weight, height, and BMI. Blood pressure
and pulse may be evaluated as a secondary feature set.

## 2026-08-22 — Ten-paper leakage and reproducibility pilot

**Purpose:** Determine whether a focused audit of studies reusing the 541-patient
Kaggle PCOS dataset has enough methodological signal and novelty to justify a
larger first-author project. This was a feasibility sample, not a systematic
review. Ratings distinguish demonstrated problems from incomplete reporting.

| Study | Reported best performance | Pilot assessment |
|---|---:|---|
| [Thakre et al., 2020, PCOcare](https://doi.org/10.21786/bbrc/13.14/56) | Accuracy 90.9% | **Some concern:** chi-square feature selection was reported, but its relationship to the train/test split was not clear enough to establish an untouched evaluation set. |
| [Danaei Mehr & Polat, 2022](https://doi.org/10.1007/s12553-021-00613-y) | Accuracy 98.89% | **Some concern:** many feature-selection/model combinations were compared, but the accessible reporting did not establish nested selection or an untouched final test set. |
| [Zigarelli et al., 2022](https://doi.org/10.2196/29967) | Accuracy 82.5% patient model; 90.1% provider model | **Some concern:** stratified cross-validation was described, but PCA and clustering for subgroup analyses were derived from the full sample before subgroup validation. |
| [Sreejith et al., 2022](https://doi.org/10.1016/j.health.2022.100102) | Accuracy 89.81% | **Lower leakage concern:** the paper explicitly split 80/20 and applied wrapper feature selection to training data. It still lacked external validation and reusable code. |
| [Khanna et al., 2023](https://doi.org/10.1016/j.heliyon.2023.e14518) | Accuracy 95.7% | **High risk:** SMOTE and MinMax scaling were performed before the reported 70/30 split, allowing test information and synthetic relatives into model development. |
| [Abouhawwash et al., 2023](https://doi.org/10.32604/csse.2023.037812) | Accuracy 98.67% | **High risk:** the reported workflow normalized the data and selected features before ten-fold validation rather than within each training fold. |
| [Rahman et al., 2024](https://doi.org/10.1016/j.imu.2024.101500) | Accuracy 94% | **Some concern:** StandardScaler, mutual-information selection, hyperparameter tuning, and comparison of 13 classifiers were described, but the fitting order and independent final evaluation were not sufficiently reported. |
| [Ahmad et al., 2024](https://doi.org/10.3390/diagnostics14192225) | Accuracy 96.59% | **High risk:** SMOTE was ultimately described as training-only, but preprocessing order was inconsistent and the test set was used to compare settings and select the final model. |
| [Mahesswari & Maheswari, 2024, SmartScanPCOS](https://doi.org/10.1016/j.heliyon.2024.e39205) | Accuracy 99.31% | **High risk:** Borderline-SMOTE expanded the complete dataset before train/test experiments; feature selection and extensive model selection were also conducted before a clearly locked final test. |
| [Permana et al., 2026](https://doi.org/10.31289/jite.v9i2.16752) | Accuracy 90.74% | **Lower leakage concern:** this paper explicitly proposed a split-first pipeline containing fold-local ANOVA selection, SMOTE, SVM, and GridSearchCV. It directly overlaps with a simple “correct the leakage” reanalysis. |

### Pilot findings

- Four of ten papers had a clearly identifiable high-risk leakage or test-reuse
  pathway; four more had insufficient reporting or another substantial concern.
- None externally validated the model on an independent institution or
  population, and none could perform hospital-aware validation because hospital
  identifiers are absent from the public data.
- None supplied clearly linked, reusable analysis code sufficient for an
  end-to-end reproduction during this pilot.
- The safer reported accuracies were approximately 89.8%–90.7%, while several
  high-risk workflows reported 95.7%–99.3%. This pattern supports a formal
  leakage-inflation experiment, but the pilot alone does not prove that leakage
  caused the entire difference because the models and feature sets also differ.
- A 2026 paper already demonstrates one leakage-free SVM pipeline. Therefore, a
  paper that merely rebuilds one safe model would have weak novelty.

### Decision

**Conditional go.** A publishable project remains plausible only if it is framed
as a systematic reproducibility audit of repeated use of one dataset, paired
with controlled experiments that quantify performance changes caused by
specific leakage pathways. The Kentucky data should be limited to a
feature-availability and transportability case study. It should not be combined
with Kaggle controls for diagnostic performance. Before committing to a full
review, the scope should be approved by the mentor and include an independent
second reviewer and appropriate statistical supervision.

## 2026-09-19 — All of Us feasibility setup

**Purpose:** Evaluate whether routinely available and PCOS-specific features are
recorded among the All of Us PCOS cohort before committing to model development.

- Registered Tier CDR v9 produced a broad cohort of 7,543 participants with a
  documented PCOS condition.
- Added one Workbench-only script that queries aggregate availability across
  routine measurements, symptoms, hormone and metabolic laboratories, imaging,
  and related conditions.
- The script produces one small-cell-suppressed aggregate CSV and does not
  export participant-level data.

**Corrected feasibility results:** Routine numeric measurements were available
for nearly the full broad PCOS cohort: BMI 99.5%, height 99.5%, weight 99.5%,
systolic and diastolic blood pressure 99.4%, and waist circumference 71.3%.
PCOS-related availability was lower but potentially useful: hirsutism 18.9%,
irregular menstruation 31.4%, amenorrhea 21.3%, oligomenorrhea 8.2%, and
acanthosis nigricans 4.2%. Numeric laboratory availability included
testosterone 39.0%, FSH 37.7%, prolactin 37.4%, LH 29.0%, DHEA-S 24.3%, SHBG
15.4%, and AMH 8.4%. A non-obstetric pelvic/ovarian ultrasound procedure was
identified for 25.0%, but structured follicle count was absent.

## 2026-11-29 — Staged All of Us feature experiment

**Event:** Compared four leakage-conscious models in the same matched All of
Us cohort: routine variables; routine plus recorded PCOS symptoms; symptoms
plus hormone-test availability; and symptoms plus unit-consistent hormone
values. Added paired bootstrap confidence intervals, calibration, a
development-selected threshold, a 90-day gap, and a two-code PCOS sensitivity
analysis. Patient IDs were sorted before the seeded split so the locked test
set is reproducible regardless of BigQuery row order.

**Purpose:** Test whether the richer All of Us record provides useful signal
beyond age, BMI, and blood pressure, while separating near-diagnosis clinical
workup from information documented earlier in care.

- Cohort: 5,079 PCOS cases and 20,315 matched controls; one stratified 80/20
  split was reused for every model and time window.
- All pre-index data: test AUROC increased from 0.716 (95% CI 0.699–0.734) for
  routine variables to 0.753 with symptoms and 0.763 with hormone-test
  availability. Adding the numeric hormone values did not improve AUROC
  further (0.763; paired change CI crossed zero).
- Ninety-day gap: test AUROC was 0.677 (95% CI 0.658–0.696), 0.701 with
  symptoms, 0.704 with hormone-test availability, and 0.704 with values. The
  symptom improvement was supported by the paired CI; both hormone increments
  crossed zero.
- Requiring PCOS codes on at least two distinct dates retained 718 test cases.
  At the 90-day gap, AUROC was 0.680, 0.704, 0.710, and 0.711 across the four
  stages, preserving the overall pattern.
- Calibration was close to ideal in the 90-day models. Development-selected
  thresholds produced sensitivities of 0.54–0.59 and specificities of
  0.74–0.76, illustrating moderate discrimination rather than a deployable
  diagnostic test.
- The final query estimate was $0.36. Two additional query executions were
  required to correct the strict-label output and make the split independent
  of row order, for approximately $1.08 before credits during this extension.
  Only one aggregate JSON was retained; no participant-level rows were
  exported, and compute was stopped immediately afterward. The temporary
  analysis app and its 50-GB disk were permanently deleted after the aggregate
  output was verified locally.

**Plan for next step:** Treat the 90-day-gap, two-code findings as the most
conservative sensitivity result and the near-diagnosis model as a clinical
workflow analysis. Update the manuscript tables and figures; do not add more
model runs until Dr. Jeong reviews the finalized analysis scope.

**Decision:** The core All of Us modeling experiment is complete. The primary
contribution is evidence that symptoms remain informative before diagnosis,
whereas much of the hormone-related gain reflects whether testing occurred
rather than the measured values. Further exploratory model expansion is not
planned before mentor review.

## 2026-10-14 — Final dataset roles and All of Us protocol

**Purpose:** Convert the completed dataset audits into one feasible primary
study and prevent incompatible cohorts from being pooled.

**Primary study:** Measure the loss in PCOS model usefulness when moving from
the feature-rich Kaggle dataset to routinely available EHR data. Kaggle is the
benchmark, All of Us is the main real-world case/control analysis, and UK
HealthCare is a local feature-availability and missingness example. UK cannot
estimate diagnostic performance because it contains only PCOS cases.

**Dataset scope:** Sfax, Pakistan, and Graz may be used only as small secondary
checks after exact feature, label, timing, and unit mapping. MENA and PCOS2023
remain separate self-reported symptom analyses. China IUI, Trivandrum, and
Tehran address outcomes within PCOS rather than detection. Both Kurdistan files
are excluded from the primary study, and Mostafalou is literature context only
because participant-level data were not available.

### Draft All of Us case/control protocol

- **Cases:** adults with a documented PCOS condition; the first recorded PCOS
  diagnosis is the index date.
- **Controls:** adults without a PCOS diagnosis, sampled at a 1:4 case/control
  ratio and matched or adjusted for age and calendar time. Controls receive a
  comparable pseudo-index date and must have prior EHR activity so that “no
  PCOS code” is not simply “no data.”
- **Pregnancy:** exclude pregnancy-related periods at the index date, consistent
  with the intended nonpregnant study population.
- **Predictors:** use only information recorded before the index date. The
  primary model uses age, BMI, and blood pressure. A secondary laboratory model
  adds sufficiently available hormone and metabolic results after unit and
  timing harmonization. Symptoms are analyzed separately because they may be
  recorded during or after diagnostic evaluation.
- **Leakage controls:** split by patient before learned preprocessing; fit
  imputation, scaling, feature selection, and any resampling only within
  training folds; never use post-index information.
- **Comparison:** evaluate a full Kaggle benchmark, a reduced EHR-compatible
  Kaggle model, and an All of Us EHR model. Do not combine UK cases with Kaggle
  controls and do not concatenate cohorts merely to increase sample size.

### Decisions requiring confirmation

1. **Age range:** use 18–45 years (recommended for comparability) or a broader
   reproductive-age range such as 18–49.
2. **Prediction window:** use the 24 months before the index date (recommended),
   with a 12-month sensitivity analysis, or use a different window.
3. **Scope:** keep the self-reported symptom analysis supplementary
   (recommended) or include it as a full second analysis, which adds substantial
   harmonization and writing time.

## 2026-11-27 — All of Us cohort definitions

**Event:** Saved `PCOS Cases 18-45` (5,304 participants) and `Potential Controls
18-45` (223,101 participants) in the All of Us Workbench. The control cohort is
a candidate pool, not the final matched analytic control group.

**Purpose:** Define same-source case and control populations before assigning
index dates or extracting predictors. No data snapshot, participant-level
export, or paid analysis query was created during this step.

**Plan for next step:** Build and dry-run the pre-index extraction that assigns
the first recorded PCOS diagnosis as the case index, creates comparable control
pseudo-index dates, verifies prior EHR activity, excludes pregnancy at index,
and measures feature availability during the 24 months before index.

## 2026-11-27 — Initial All of Us experiment prepared

**Event:** Created and syntax-checked `all_of_us_case_control_experiment.py`.
The script keeps participant-level rows in Workbench memory and saves only one
aggregate JSON report.

**Purpose:** Implement a reproducible first experiment using women aged 18–45
at index, a 24-month pre-index window, pregnancy exclusion, exact age/index-year
control strata, and a leakage-safe logistic-regression evaluation using age,
BMI, systolic blood pressure, and diastolic blood pressure.

**Plan for next step:** Start the existing Workbench cluster, upload the script,
run its no-charge BigQuery dry run, record the estimated query cost, and then
execute the experiment if the estimate is reasonable.

## 2026-11-27 — Workbench cluster started; cost discrepancy identified

**Event:** Started the existing All of Us Dataproc cluster after approval. Its
running cost changed from the displayed stopped estimate of $0.08/hour to
$0.66/hour during startup, so no code or query was run.

**Purpose:** Make the Workbench environment available while preventing an
unexpectedly higher cloud-computing charge from being treated as approved.

**Plan for next step:** Confirm whether to continue at $0.66/hour or stop the
cluster immediately; if continued, upload the script and run the dry-run cost
estimate before the analytic query.

## 2026-11-27 — Experiment budget and shutdown rule confirmed

**Event:** Approved continuation of the All of Us experiment with a hard $5
total limit and explicit authorization to stop all billable activity when the
experiment finishes or if the limit could be exceeded.

**Purpose:** Allow the analysis to continue unattended while preventing the
Workbench cluster or query costs from remaining active beyond the approved
scope.

**Plan for next step:** Wait for cluster startup, run the no-charge query
estimate, execute only within the remaining budget, save the aggregate result,
and stop the cluster immediately after completion.

## 2026-11-27 — Stalled Workbench session stopped

**Event:** The outdated Dataproc Jupyter interface stopped responding before
the script or analytic query could run. The cluster was stopped successfully;
estimated compute spend was approximately $1.30–$2.00, with no analytic
BigQuery query charge from this attempt.

**Purpose:** Prevent further $0.66/hour compute charges after the notebook
interface stalled. The prepared experiment script remains validated locally,
and no participant-level data were exported.

**Plan for next step:** Use a current, lower-cost Jupyter environment for the
dry-run and experiment rather than restarting the outdated Spark cluster. The
stopped legacy app still displays an estimated $0.08/hour storage cost and
should be deleted only after confirming that its retained files are no longer
needed.

## 2026-11-27 — All of Us case-control experiment completed

**Event:** Completed the prespecified All of Us analysis with 5,079 PCOS cases
and 20,315 matched controls. The untouched test set produced AUROC 0.711,
PR-AUC 0.392, sensitivity 9.8%, and specificity 97.9% at a 0.50 threshold; the
aggregate result was saved as `outputs/all_of_us_case_control_results.json`.
The compute cluster and attached disk were then permanently deleted after the
results were secured locally, ending the remaining storage charge.

**Purpose:** Test how well routinely available EHR features—age, BMI, and blood
pressure—distinguish PCOS under a leakage-safe design. Feature availability was
higher in cases than controls, indicating that clinical measurement patterns
may contribute signal and must be treated as a translational limitation.

**Plan for next step:** Compare these results and feature availability with
Kaggle, UK HealthCare, and the audited public datasets before deciding whether
any extended-feature model is justified.

## 2026-11-27 — Cross-dataset harmonization table completed

**Event:** Created one consolidated workbook mapping 26 canonical features
across Kaggle, All of Us, UK HealthCare, and the audited public datasets. It
also records the intended role and inclusion status of 14 datasets.

**Purpose:** Separate genuinely comparable variables from features that differ
by timing, unit, assay, ascertainment, or outcome definition. Unverified public
dataset mappings remain explicitly conditional or pending rather than inferred.

**Plan for next step:** Use the table to select the final routine feature set,
then create the feature-overlap figure and descriptive comparison table.

## 2026-11-27 — Final routine feature set and overlap figure

**Event:** Selected age, BMI, systolic blood pressure, and diastolic blood
pressure as the primary routine feature set. Added a color-coded overlap matrix
to the harmonization workbook and exported one PNG figure.

**Purpose:** Define the smallest defensible feature set shared across Kaggle,
All of Us, and UK HealthCare without treating sparse laboratories, EHR codes,
or self-reported symptoms as equivalent measurements.

**Plan for next step:** Run the reduced Kaggle model using the four routine
features, then compare its performance with the completed All of Us model.

## 2026-11-27 — Reduced Kaggle and All of Us model comparison

**Event:** Ran the leakage-safe four-feature logistic-regression model using
age, BMI, systolic BP, and diastolic BP. Kaggle test AUROC was 0.696 (bootstrap
95% CI 0.551–0.831) versus 0.711 in All of Us; balanced accuracy was 0.628
versus 0.539.

**Purpose:** Test whether routinely available variables reproduce the high
performance reported from the feature-rich Kaggle dataset. The similar,
moderate AUROCs support the interpretation that routine variables alone have
limited discrimination across both research and real-world EHR settings.

**Plan for next step:** Run the leakage-safe full-feature Kaggle benchmark and
compare it with the reduced Kaggle model to quantify how much performance is
associated with specialized symptoms, laboratory values, and imaging features.

## 2026-11-27 — Full-feature Kaggle benchmark

**Event:** Ran a leakage-safe 39-feature logistic-regression benchmark on the
same 333 eligible patients and identical test split used by the reduced model.
Test AUROC increased from 0.696 to 0.877; the paired AUROC gain was 0.182
(bootstrap 95% CI 0.017–0.346).

**Purpose:** Isolate the performance associated with Kaggle's specialized
symptom, laboratory, anthropometric, and ultrasound measurements while holding
the cohort, split, preprocessing principles, and classifier constant.

**Plan for next step:** Use development-set cross-validation for feature-block
analyses to determine whether symptoms, laboratories, or imaging account for
the gain. Do not use the final test set for further model selection.

## 2026-11-28 — Development-only feature-block analysis

**Event:** Compared prespecified Kaggle feature blocks using 50 shared repeated
cross-validation folds in the 266-patient development cohort. Mean AUROC was
0.705 for routine features, 0.771 with general clinical/anthropometric
features, 0.892 with symptoms/menstrual features, 0.687 with laboratories,
0.902 with imaging, and 0.924 with all features. The locked final test set was
not evaluated. Exported one compact results table and one publication-style
comparison figure from the same reproducible script.

**Purpose:** Determine which specialized feature groups account for the
full-model performance gain without reusing the final test patients. Imaging
and symptom/menstrual variables provided most of the gain, while laboratories
did not improve the routine model.

**Plan for next step:** Review the cross-dataset and feature-block findings with
Dr. Jeong before expanding the analysis. Continue to state that diagnostic-
workup timing is unknown and these results do not establish prospective
screening utility.

## 2026-11-28 — Cross-dataset descriptive comparison

**Event:** Added one `Descriptive Summary` sheet to the existing harmonization
workbook. The eligible cohorts contain 333 Kaggle participants (112 PCOS and
221 controls), 25,394 All of Us participants (5,079 PCOS and 20,315 controls),
and 5,397 UK HealthCare participants (all PCOS). Routine-feature completeness
is nearly 100% in Kaggle, while overall BMI availability is 54.7% in All of Us
and 81.4% in UK HealthCare; blood-pressure availability is about 60.8% in All
of Us and 52.8% in UK HealthCare.

**Purpose:** Place cohort design and routine-feature missingness in one
traceable comparison. This shows the practical difference between the curated
Kaggle dataset and real-world EHR data without treating unavailable values as
zeros.

**Plan for next step:** Compare age, BMI, systolic BP, and diastolic BP
distributions across datasets. Obtain aggregate distribution statistics from
All of Us before making a three-dataset comparison.

## 2026-11-28 — Routine-feature distribution comparison

**Event:** Added aggregate age, BMI, systolic BP, and diastolic BP summaries for
Kaggle and UK HealthCare to the existing harmonization workbook. An All of Us
dry run was blocked by VPC Service Controls before any data were scanned; the
temporary compute was stopped, and no All of Us distribution values were
inferred.

**Purpose:** Compare the routine features that are genuinely available across
the local datasets while documenting the access limitation transparently.

**Plan for next step:** Ask All of Us support or Dr. Jeong to restore access to
an All of Us-governed workspace, then rerun the aggregate-only distribution
query and add those values to the same table.

## 2026-11-28 — All of Us migrated-workspace access test

**Event:** Restored Google 2-Step Verification and regained visibility of the
governed PCOS workspace. Direct BigQuery validation was blocked by the
workspace perimeter, and both AoU Jupyter and managed Spark app setup failed
before provisioning because the migrated workspace returned a missing or
invalid `resource` configuration. No query executed, no app remained running,
and no personal billing was used. A later retry using the alternate original
`GCE_20261127` PCOS configuration produced the same error before provisioning.

**Purpose:** Determine whether the missing All of Us distribution statistics
could be obtained through a governed alternative without incurring an
out-of-pocket cloud charge.

**Plan for next step:** Ask All of Us support to repair app provisioning for
workspace `pcos-2080` or recover it into a functional governed workspace, then
run the prepared aggregate-only distribution query using program credits.

## 2026-11-28 — Fresh governed All of Us workspace

**Event:** Created `PCOS All of Us Analysis` (`pcos-all-of-us-analysis`) as a
new All of Us Registered Tier workspace and completed its project-specific
Research Use Statement. Applied the Registered Tier governance and began
attaching only the two required CDR v9 resources: `R2025Q4R6` and
`prep_R2025Q4R6`. No compute app or billable disk was created.

**Purpose:** Replace the migrated workspace whose app configuration was broken
with a clean governed environment for the aggregate PCOS analyses.

**Plan for next step:** After perimeter enrollment and resource attachment
finish, create the lowest-cost approved Jupyter app, estimate the aggregate
query first, and run it only if the total remains below the $5 project cap.

## 2026-11-28 — All of Us aggregate distribution analysis

**Event:** Completed a governed dry run (45.6 GB scanned; approximately $0.26
before credits) and a 12-row aggregate query through the approved R analysis
environment. Added age, BMI, systolic blood pressure, and diastolic blood
pressure distributions for the overall cohort, PCOS cases, and matched controls
to the existing JSON results and harmonization workbook. No participant-level
data were saved or exported. The temporary cloud app and its disk were deleted
after the results were secured.

**Purpose:** Complete the three-dataset descriptive comparison and close the
previous All of Us access gap using a reproducible, privacy-preserving analysis.

**Plan for next step:** Review the cross-dataset differences with Dr. Jeong and
choose between a harmonized common-feature model comparison and a manuscript
focused primarily on feature availability and transportability.

## 2026-11-28 — Transportability analysis framework finalized

**Event:** Finalized feature availability and transportability as the primary
study direction. Added the prespecified analysis framework and the completed
within-source model results to the existing harmonization workbook. The routine
models used age, BMI, systolic blood pressure, and diastolic blood pressure and
were trained separately in Kaggle and All of Us; UK HealthCare remains a
feature-availability and distribution cohort rather than a detection cohort.

**Purpose:** Align the analysis with Dr. Jeong's clinical-translation objective
while preventing diagnosis from being confounded with dataset source.

**Plan for next step:** Calculate standardized distribution differences for the
shared routine features, then prepare the primary manuscript figures and tables.

## 2026-11-28 — Standardized distribution comparison

**Event:** Calculated signed standardized mean differences (Cohen's d) for age,
BMI, systolic blood pressure, and diastolic blood pressure. Comparisons included
PCOS cases versus controls within Kaggle and All of Us and pairwise comparisons
among the Kaggle, All of Us, and UK HealthCare PCOS cohorts. Added the results
to the existing harmonization workbook and created one reproducible vector
figure.

**Purpose:** Quantify dataset shift using a scale-independent measure while
keeping each dataset's labels and clinical context separate.

**Plan for next step:** Draft the primary results narrative and decide whether
the conditionally eligible public datasets add enough value for a sensitivity
analysis.

## 2026-11-28 — Working manuscript draft

**Event:** Created the first complete working manuscript as one Word document.
The draft includes a structured abstract, Introduction, full Methods and
Results, Discussion, three tables, the standardized-difference figure, and a
short reference list. The numerical results were carried forward from the
verified aggregate outputs, and the text explicitly separates unavailable
extracted fields from features known to be absent in the clinical record.

**Purpose:** Convert the completed feasibility, distribution, and within-source
modeling analyses into a coherent, publication-focused account of PCOS feature
availability and model transportability.

**Plan for next step:** Review the scope and draft with Dr. Jeong, confirm the
author list and ethics language, and decide whether the additional public
datasets meet the provenance and documentation standard needed for a focused
sensitivity analysis.

## 2026-11-28 — Focused literature review and manuscript strengthening

**Event:** Reviewed recent PCOS/PMOS AI meta-analyses, PCOS EHR case-definition
validity, informative EHR missingness, shortcut learning, dataset shift, and
current TRIPOD+AI, PROBAST+AI, and FUTURE-AI guidance. Revised the existing
manuscript in place and expanded its evidence base from 6 to 14 references.

**Purpose:** Position the project against the strongest current evidence and
show that feature modality, data source, label validity, and clinical workflow
are central to PCOS model transportability rather than secondary limitations.

**Plan for next step:** Use the strengthened draft for mentor review, then
complete only the additional analyses needed to address the agreed target
journal and final study scope.

## 2026-11-30 — Consolidated results notebook

**Event:** Created and executed one reproducible Jupyter notebook consolidating
the verified Kaggle, All of Us, and UK HealthCare results. It includes cohort
roles, feature harmonization, completeness and distribution summaries, model
performance tables, All of Us feature lists, three figures, and the primary
90-day confusion matrices. The notebook clearly labels AUROC 0.711 as a strict
two-code sensitivity result rather than the primary analysis.

**Purpose:** Give Dr. Jeong one readable, traceable document for reviewing the
current results without sending scattered JSON files or participant-level data.

**Plan for next step:** Share the notebook with Dr. Jeong for review and wait
for guidance on final study framing and whether additional public datasets are
needed.

## 2026-11-30 — Public reproducibility repository organized

**Event:** Organized the existing GitHub repository into separate Kaggle and
feature-transportability folders and published the audited code, notebooks,
aggregate results, figures, harmonization workbook, and manuscript draft. Raw
and cleaned patient-level datasets remain excluded by `.gitignore`.

**Purpose:** Keep the original Kaggle project distinct while making the broader
clinical-transportability study reproducible and easy to review.

**Plan for next step:** Send the consolidated results notebook to Dr. Jeong and
use his feedback to finalize the manuscript scope.
