# FraudGuard final audit

This audit describes the original submission ZIP and its historical checksums. The public repository ships source code, cleared notebook cells, and aggregate research outputs. Download the CSVs for local reproduction. [Dataset sources](DATASETS.md)

The submission retains the conservative MI-weighted detector for the course data and the training-validated single-feature MI-weighted detector for the Oracle data. Isolation Forest remains an optional abnormality detector. Phase 9 stays documented as a dataset-specific research configuration.

## Academic requirements

| Requirement | Verified implementation |
|---|---|
| Pearson correlation | Phase 4 computes a 16 × 16 numerical Pearson matrix and ranks signed feature–target coefficients. Phases 6A and 6C apply training-only Pearson redundancy filtering. |
| Mutual information | Phase 5 ranks all 32 cleaned features using training-only encoding and a discrete mask. Subsequent phases use the ranking for feature selection and MI-normalized weights. |
| Abnormal-pattern detection | Phase 8A repeats feature selection within each fitting partition, then fits preprocessing and Isolation Forest on legitimate fitting records and pools out-of-fold anomaly scores. Eventual test evaluation is also available in the backend. |
| Evaluation | Phase 6C selects the decision threshold using training folds. Phase 7 evaluates the historical course held-out partition. Phases 8C, 9 and 12B use nested validation for research comparisons. |

All 89 notebook code cells executed and 11 figures rendered. The workspace notebook and its saved outputs were preserved. The archive copy clears outputs and execution counts while retaining all cells.

## Final configurations

Both datasets use five stratified training folds for cutoff selection and an 80/20 stratified train/test split with seed 42. The percentile boundaries, weights and historical rates are fitted exclusively on the applicable fitting partition. Positive predictions in MI mode use scores at or above the fitted cutoff.

- **Course** uses the compatible course adapter, target fraud_reported with positive Y, and the conservative eligibility rules excluding insured_hobbies and eleven other domain exclusions. MI shortlist 10, Pearson cutoff 0.80, MI exponent 1, smoothing 10, four quantile bins. The fitted features are incident_severity, property_claim, incident_type, collision_type, authorities_contacted, incident_hour_of_the_day, vehicle_claim, injury_claim and umbrella_limit. Cutoff is 0.3760690056868201.
- **Oracle** uses target FraudFound_P with positive 1. It excludes PolicyNumber, RepNumber, Sex, MaritalStatus, Age and AgeOfPolicyHolder. The training-selected configuration uses top 6, Pearson 0.80, categorical directional NMI 0.95, MI exponent 0.5, smoothing 30, four quantile bins and no interactions. The fitted features are PolicyType, Fault, AddressChange_Claim, Make, Deductible and PastNumberOfClaims. Cutoff is 0.07235272863452186.
- **Optional Isolation Forest** uses 250 trees, legitimate fitting claims, and a strict anomaly score cutoff above 0.5 on both data profiles. Score direction is higher for greater abnormality.

[The machine-readable results](FINAL_AUDIT_RESULTS.json) contain full precision, complete eligibility and discrete-feature settings, and integrity hashes. The figures below display six decimals. Confusion matrices are ordered as [[TN, FP], [FN, TP]].

## Current held-out evaluations

The course test partition has 200 claims and 49 positive labels. Oracle has 3,084 claims and 185 positive labels. These historical splits have been examined previously.

| Detector | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Course · final app MI risk | 0.830000 | 0.631579 | 0.734694 | 0.679245 | 0.791323 | 0.562348 | [[130, 21], [13, 36]] |
| Course · Phase 7 notebook, cutoff 0.26 | 0.830000 | 0.631579 | 0.734694 | 0.679245 | 0.788620 | 0.548397 | [[130, 21], [13, 36]] |
| Course · app Isolation Forest | 0.425000 | 0.291139 | 0.938776 | 0.444444 | 0.666847 | 0.375496 | [[39, 112], [3, 46]] |
| Oracle · final app tuned MI risk | 0.792477 | 0.161961 | 0.589189 | 0.254079 | 0.800135 | 0.152802 | [[2335, 564], [76, 109]] |
| Oracle · historical fixed MI risk, reproduced | 0.804475 | 0.155116 | 0.508108 | 0.237674 | 0.746236 | 0.123964 | [[2387, 512], [91, 94]] |
| Oracle · app Isolation Forest | 0.900454 | 0.076389 | 0.059459 | 0.066869 | 0.525284 | 0.077038 | [[2766, 133], [174, 11]] |

The historical Oracle cutoff reproduced at 0.07992669763562454 with the confirmed settings and row positions. The course notebook cutoff and current app cutoff use distinct threshold-selection procedures and happen to yield the same held-out confusion matrix.

## Training cross-validation

These pooled out-of-fold results use training data only. The app uses these folds for threshold and, where enabled, configuration selection, so the results reflect development performance.

| Detector | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Course · app MI, 800 training cases | 0.806250 | 0.598174 | 0.661616 | 0.628297 | 0.759543 | 0.494668 | [[514, 88], [67, 131]] |
| Oracle · app MI, 12,336 training cases | 0.806015 | 0.168071 | 0.567751 | 0.259362 | 0.791103 | 0.151016 | [[9524, 2074], [319, 419]] |

Phase 8A notebook Isolation Forest produced ROC-AUC 0.667237, average precision 0.395603, precision 0.262003, recall 0.964646 and exploratory F1 0.412082 on the course training folds.

## Matched nested validation and Phase 12B ablations

The research comparisons use five matching outer folds and four inner folds for fitting and threshold selection. The original Phase 12B course comparison excluded insured_hobbies. The matched eligibility audit reran the conservative detector and compared Phase 9 and tuned singles with insured_hobbies eligible.

### Course · identical outer folds, eligibility audit

| Detector | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Conservative | 0.806250 | 0.598174 | 0.661616 | 0.628297 | 0.759543 | 0.494668 | [[514, 88], [67, 131]] |
| Phase 9 enhanced | 0.857500 | 0.655556 | 0.893939 | 0.756410 | 0.864727 | 0.640677 | [[509, 93], [21, 177]] |
| Phase 12B tuned singles | 0.855000 | 0.651852 | 0.888889 | 0.752137 | 0.872731 | 0.668283 | [[508, 94], [22, 176]] |

Phase 9 reproduced F1 0.756410, recall 0.893939 and ROC-AUC 0.864727. The tuned hobby-eligible version increased ROC-AUC and average precision while slightly reducing decision F1 and recall. Phase 9 is the simpler hobby-eligible research configuration. The app uses the conservative configuration because personal-attribute associations can reflect dataset construction, proxies or population effects, and require independent assessment before operational use.

### Course · Phase 12B conservative eligibility

| Detector | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | 0.806250 | 0.598174 | 0.661616 | 0.628297 | 0.759543 | 0.494668 | [[514, 88], [67, 131]] |
| Pearson + refill | 0.806250 | 0.598174 | 0.661616 | 0.628297 | 0.758633 | 0.489162 | [[514, 88], [67, 131]] |
| Categorical NMI | 0.806250 | 0.598174 | 0.661616 | 0.628297 | 0.758633 | 0.489162 | [[514, 88], [67, 131]] |
| Tuned singles | 0.803750 | 0.592760 | 0.661616 | 0.625298 | 0.765353 | 0.523994 | [[512, 90], [67, 131]] |
| Conditional interactions | 0.803750 | 0.592760 | 0.661616 | 0.625298 | 0.765353 | 0.523994 | [[512, 90], [67, 131]] |

### Oracle · Phase 12B confirmed split

| Detector | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision | Confusion matrix |
|---|---:|---:|---:|---:|---:|---:|---|
| Baseline | 0.812257 | 0.155157 | 0.481030 | 0.234633 | 0.734127 | 0.125137 | [[9665, 1933], [383, 355]] |
| Pearson + refill | 0.812257 | 0.155157 | 0.481030 | 0.234633 | 0.734127 | 0.125137 | [[9665, 1933], [383, 355]] |
| Categorical NMI | 0.805934 | 0.158697 | 0.521680 | 0.243363 | 0.784413 | 0.147045 | [[9557, 2041], [353, 385]] |
| Tuned singles | 0.817283 | 0.169284 | 0.525745 | 0.256106 | 0.790786 | 0.147638 | [[9694, 1904], [350, 388]] |
| Conditional interactions | 0.806907 | 0.167476 | 0.560976 | 0.257944 | 0.801614 | 0.154675 | [[9540, 2058], [324, 414]] |

Fold metrics, variability, runtimes, thresholds and selected configurations accompany the summary CSVs. Metrics in the tables were independently recomputed from saved out-of-fold predictions. With conservative eligibility, course tuning improved average precision while reducing F1. On Oracle, the tuned single-feature scorer improved both nested F1 and average precision. Conditional interactions yielded a small additional F1 gain with 154 more false positives than tuned singles across the pooled outer folds, so the simpler tuned singles remain the application configuration.

## Verification

- The full backend and Streamlit suite passed 26 tests in the project environment using Python 3.13.14. pip check passed.
- Streamlit AppTest exercised training, analytics, individual scoring, 24-row targetless batch scoring and both CSV exports on each dataset. Individual and batch outputs matched the direct backend exactly. All-row and flagged-only CSVs preserved identifiers, including leading zeros. The course and Oracle sample exports contained 8 and 7 flags respectively.
- Separate live Chrome sessions completed these workflows on the local Streamlit server for both datasets, including rendered charts and the actual CSV downloads.
- Trusted local artifact round trips, missing-column validation, disjoint fitting and evaluation partitions, and Isolation Forest scoring are covered by the automated suite.
- All 26 tests also passed from the extracted submission after restoring the checksum-verified course CSV. Archive entries passed ZIP integrity and individual SHA-256 checks. The archive excludes environment files and generated caches.
- A new Windows Python 3.13 environment installed the documented GUI and notebook requirements from scratch. Its dependency check passed, JupyterLab 4.6.6 was available, and the extracted submission passed notebook schema validation, the Streamlit health check and the empty-dashboard smoke test.

## Submission structure

- README.md and DATASETS.md cover installation, launch, source attribution and checksum verification.
- analysis.ipynb contains the complete academic workflow.
- app.py and .streamlit/config.toml provide the user interface. training_setup.py connects dataset review to the backend.
- pipeline.py, detection.py and adaptive_detection.py implement fitting, evaluation and prediction. phase12b.py runs the research comparisons.
- test_detection.py, test_adaptive_detection.py and test_gui.py provide the automated tests. requirements-gui.txt and requirements-notebook.txt describe the two installation levels.
- The two trusted course artifacts remain available locally for research and regression tests. phase12b_results/ contains confirmed split manifests and concise research tables.
- fraud_oracle.csv is included under its publisher-listed CC0 license. Obtain insurance_claims.csv separately through the link and checksum in [DATASETS.md](DATASETS.md). The publisher lists its license as Unknown.
- Full development logs, prediction dumps, provisional runs, screenshots, caches and virtual environments are omitted from the ZIP. Historical files remain available in the original workspace.

## Remaining limitations

Risk scores are supervised prioritization indicators without probability calibration. A flag recommends investigation. An anomaly indicates an unusual pattern. Independent external or future-period validation is still needed because both held-out partitions have been examined previously. Oracle held-out precision is 0.161961, so most flagged claims are legitimate. The existing CSV modes require a compatible schema and a binary target for training. OS runtime verification was performed on Windows.
