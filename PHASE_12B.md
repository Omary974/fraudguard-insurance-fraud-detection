# Phase 12B · Adaptive Correlation and Mutual Information Detection Optimization

## Recommendation

Keep the current detector as the default. On the course dataset, tuning improved pooled average precision from **0.4947 to 0.5240**, while pooled F1 fell from **0.6283 to 0.6253**. The tuned scorer detected the same number of reported fraud cases and flagged two additional claims without reported fraud. The inner folds selected a zero interaction blend in all five outer folds.

On Oracle, prioritize **tuned singles** for independent validation. Pooled F1 rose from **0.2346 to 0.2561** and average precision from **0.1251 to 0.1476**. F1 improved in all five outer folds. Conditional interactions increased pooled recall and average precision further, with a higher investigation workload and very similar F1. Preserve interactions as an exploratory option.

The primary Oracle experiment uses the supplied configuration and its reproduced training split. The earlier reconstructed-configuration run remains available as a sensitivity experiment.

## Experimental design

The course run reproduced the original stratified split using the verified CSV and the existing bundled conservative detector's configuration. Nested validation used the 800 original training rows, including 198 with reported fraud. The course adapter supplied 31 existing predictors and introduced no derived features. The historical held-out labels were used only to reproduce the original stratified membership. Held-out rows were then excluded from all experiments.

For the primary Oracle run, the supplied configuration specifies target `FraudFound_P`, positive label 1, no course adapter, the literal missing placeholder `?`, and a stratified 80/20 split with seed 42. The split reproduced 12,336 training claims (11,598 negative and 738 positive) and 3,084 historical test claims (2,899 negative and 185 positive). All Oracle optimization and threshold searches use only the saved training rows. Both manifests use zero-based CSV data row positions in the original split order. [Supplied Oracle configuration](phase12b_results/oracle_confirmed_config.json) · [Training rows](phase12b_results/oracle_confirmed_training_rows.json) · [Historical testing rows](phase12b_results/oracle_confirmed_testing_rows.json)

The earlier Oracle reconstruction matched the archived feature order, scores, and weighted contributions on the 12,336 fitting rows. Because the export does not identify excluded features outside the shortlist, that reconstruction used different exclusions and treated the representative number as discrete. Its settings and outputs remain in the local research archive. [Confirmed experiment configuration](phase12b_results/oracle_confirmed_config.json)

Every method used the same five outer folds and four inner folds, shuffled with seed 42. Each fitting partition learned its own preprocessing, feature associations, MI rankings, bins, and historical rates. Inner out-of-fold scores selected the cutoff by F1, then higher recall, then lower cutoff. The scoring search ranked configurations by inner F1 and then average precision. Pooled outer decisions used the cutoff chosen for their respective fold. These results use nested validation on previously studied training data and should be read as research estimates. [Scikit-learn nested cross-validation example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

| Ablation | Change from the preceding stage |
|---|---|
| Baseline | Existing weighted scorer, fixed MI top-10 shortlist, Pearson screening at absolute 0.80, exponent 1, smoothing 10, and four quantile bins. |
| Pearson + refill | Continue down the MI ranking to fill slots left by numerical redundancy. |
| Categorical NMI | Add directional categorical redundancy at 0.95 and screen sparse high-cardinality attributes. |
| Tuned singles | Search the 48 combinations of top-k 4, 6, 10, or 15, exponent 0.5 or 1, smoothing 10, 30, or 50, and 4 or 8 quantile bins. |
| Conditional interactions | On the winning single-feature settings, compare blends of 0, 0.15, and 0.30. A positive blend must improve inner F1 and maintain inner average precision. |

The categorical check divides the empirical mutual information between the candidate and the retained feature by the candidate's entropy. A candidate can be redundant in one direction when the reverse direction retains detail. The calculation uses levels with at least three fitting claims and requires 80% fitting-row coverage. Constant or unsupported associations are skipped. A categorical or declared discrete numerical feature with at least 20 levels is rejected in the categorical stage if at least half its values are distinct or at least half its fitting rows belong to levels with fewer than three claims. This is a screening rule for possible identifiers. It can also reject a legitimate sparse attribute. The audit records the blocking retained feature and signed Pearson coefficient or directional MI ratio when redundancy is detected. [Scikit-learn mutual information definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mutual_info_score.html)

Single-feature weights are proportional to `MI ** exponent`. Quantile edges and smoothed historical rates come from fitting rows. Pair candidates use only selected attributes and rank by the increment from joint MI over the stronger of the two marginal MI scores on supported rows. A pair needs at least two groups with 15 fitting claims each and 60% overall group coverage. Joint rates shrink toward the mean of the two marginal rates. Unseen or unsupported combinations use that marginal mean, and unseen individual levels use the training baseline. The scorer returns single and interaction contributions that sum to the final score.

## Course results

| Ablation | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.8062 | 0.5982 | 0.6616 | 0.6283 | 0.7595 | 0.4947 |
| Pearson + refill | 0.8062 | 0.5982 | 0.6616 | 0.6283 | 0.7586 | 0.4892 |
| Categorical NMI | 0.8062 | 0.5982 | 0.6616 | 0.6283 | 0.7586 | 0.4892 |
| Tuned singles | 0.8038 | 0.5928 | 0.6616 | 0.6253 | 0.7654 | 0.5240 |
| Conditional interactions | 0.8038 | 0.5928 | 0.6616 | 0.6253 | 0.7654 | 0.5240 |

| Ablation | True negatives | False positives | False negatives | True positives | Mean fold F1 ± SD | Mean fold AP ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 514 | 88 | 67 | 131 | 0.6289 ± 0.0484 | 0.5046 ± 0.0670 |
| Pearson + refill | 514 | 88 | 67 | 131 | 0.6289 ± 0.0484 | 0.5079 ± 0.0673 |
| Categorical NMI | 514 | 88 | 67 | 131 | 0.6289 ± 0.0484 | 0.5079 ± 0.0673 |
| Tuned singles | 512 | 90 | 67 | 131 | 0.6256 ± 0.0446 | 0.5189 ± 0.0690 |
| Conditional interactions | 512 | 90 | 67 | 131 | 0.6256 ± 0.0446 | 0.5189 ± 0.0690 |

Refilling brought the retained count from 43 to 50 across the five outer fits and produced the same 800 binary decisions. The categorical stage rejected no additional candidates in those outer fits and matched the refill stage. The tuned configuration varied across folds. The increase in ranking metrics and slight loss in F1 provide mixed evidence for changing the detector.

| Outer fold | Top-k | MI exponent | Smoothing | Quantile bins | Inner-selected cutoff | Interaction blend |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 10 | 1 | 10 | 4 | 0.2480 | 0 |
| 2 | 10 | 0.5 | 50 | 8 | 0.2590 | 0 |
| 3 | 4 | 1 | 30 | 8 | 0.2196 | 0 |
| 4 | 15 | 0.5 | 10 | 4 | 0.2591 | 0 |
| 5 | 4 | 0.5 | 30 | 4 | 0.2482 | 0 |

Training, search, and outer scoring took **8.88 seconds** on the project machine, with individual outer iterations ranging from **1.45 to 2.39 seconds**. The search reused fold-local rankings, associations, group counts, and validation group codes. The positive blends remain in the inner trial log as research results.

### Detailed outputs

- [Pooled metrics](phase12b_results/insurance_claims/pooled_metrics.csv), [per-fold metrics](phase12b_results/insurance_claims/fold_metrics.csv), [fold variability](phase12b_results/insurance_claims/fold_variability.csv), and [confusion matrices](phase12b_results/insurance_claims/confusion_matrices.csv)
- [Selected configurations and thresholds](phase12b_results/insurance_claims/configurations.csv) and [feature rejection audit](phase12b_results/insurance_claims/feature_decisions.csv)
- [Timings](phase12b_results/insurance_claims/runtime.csv) and [run provenance](phase12b_results/insurance_claims/run.json)

## Oracle historical baseline reproduction

The existing backend reproduced the reported confusion matrix **[[2387, 512], [91, 94]]** exactly under the supplied settings. The threshold and all six metrics match at the reported precision. The tabulated differences are due to rounding. This is a check of the existing historical evaluation and uses its previously examined test set. The adaptive experiments use nested validation on development rows. [Historical reproduction record](phase12b_results/oracle_historical_baseline_reproduction.json)

| Metric | Previously reported | Reproduced |
|---|---:|---:|
| Accuracy | 80.4% | 80.4475% |
| Precision | 15.5% | 15.5116% |
| Recall | 50.8% | 50.8108% |
| F1 | 23.8% | 23.7674% |
| ROC-AUC | 74.6% | 74.6236% |
| Average precision | 12.4% | 12.3964% |
| Decision threshold | 0.0799267 | 0.07992669763562454 |

## Oracle nested validation

| Ablation | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 0.8123 | 0.1552 | 0.4810 | 0.2346 | 0.7341 | 0.1251 |
| Pearson + refill | 0.8123 | 0.1552 | 0.4810 | 0.2346 | 0.7341 | 0.1251 |
| Categorical NMI | 0.8059 | 0.1587 | 0.5217 | 0.2434 | 0.7844 | 0.1470 |
| Tuned singles | 0.8173 | 0.1693 | 0.5257 | 0.2561 | 0.7908 | 0.1476 |
| Conditional interactions | 0.8069 | 0.1675 | 0.5610 | 0.2579 | 0.8016 | 0.1547 |

| Ablation | True negatives | False positives | False negatives | True positives | Mean fold F1 ± SD | Mean fold AP ± SD |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 9,665 | 1,933 | 383 | 355 | 0.2347 ± 0.0295 | 0.1429 ± 0.0270 |
| Pearson + refill | 9,665 | 1,933 | 383 | 355 | 0.2347 ± 0.0295 | 0.1429 ± 0.0270 |
| Categorical NMI | 9,557 | 2,041 | 353 | 385 | 0.2442 ± 0.0300 | 0.1591 ± 0.0250 |
| Tuned singles | 9,694 | 1,904 | 350 | 388 | 0.2583 ± 0.0311 | 0.1607 ± 0.0293 |
| Conditional interactions | 9,540 | 2,058 | 324 | 414 | 0.2581 ± 0.0270 | 0.1710 ± 0.0387 |

Pearson refill produced the same result as the baseline. The categorical stage screened out `BasePolicy` and `VehicleCategory` in favor of `PolicyType` in each outer fold, improving pooled F1 and average precision. Tuning detected 33 additional positives and produced 29 fewer false positives than the baseline. The conditional blend was active in four folds. It detected 26 more positives than tuned singles and generated 154 more false positives. Its pooled F1 was slightly higher and its mean fold F1 was slightly lower.

| Outer fold | Top-k | MI exponent | Smoothing | Quantile bins | Singles cutoff | Conditional cutoff | Effective blend |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6 | 0.5 | 50 | 4 | 0.0738 | 0.0768 | 0.30 |
| 2 | 10 | 0.5 | 30 | 4 | 0.0701 | 0.0701 | 0 |
| 3 | 6 | 0.5 | 50 | 4 | 0.0728 | 0.0768 | 0.30 |
| 4 | 4 | 0.5 | 10 | 4 | 0.0765 | 0.0869 | 0.30 |
| 5 | 15 | 0.5 | 30 | 4 | 0.0685 | 0.0751 | 0.30 |

The Oracle run took **83.95 seconds** on the project machine, with outer iterations ranging from **15.63 to 20.36 seconds**. Each method produced one prediction for every original training row, with the same outer-fold assignments. The historical testing rows were excluded from every adaptive experiment.

### Detailed outputs

- [Pooled metrics](phase12b_results/fraud_oracle_confirmed/pooled_metrics.csv), [per-fold metrics](phase12b_results/fraud_oracle_confirmed/fold_metrics.csv), [fold variability](phase12b_results/fraud_oracle_confirmed/fold_variability.csv), and [confusion matrices](phase12b_results/fraud_oracle_confirmed/confusion_matrices.csv)
- [Selected configurations, cutoffs, and pairs](phase12b_results/fraud_oracle_confirmed/configurations.csv) and [feature rejection audit](phase12b_results/fraud_oracle_confirmed/feature_decisions.csv)
- [Timings](phase12b_results/fraud_oracle_confirmed/runtime.csv) and [run provenance](phase12b_results/fraud_oracle_confirmed/run.json)

## Reproduce the run

Download the dataset snapshots before running these commands. Each rerun writes its inner trials and per-record predictions to its output folder. [Dataset sources](DATASETS.md)

All 25 automated tests passed. The new tests cover the direction and support of categorical MI, refill decisions, parity with the original scorer, pair smoothing and unseen combinations, contribution totals, fold isolation, and the training-manifest CLI. The notebook, source CSVs, GUI, and bundled detector artifacts passed checksum verification.

```powershell
.\.venv\Scripts\python.exe -B -m phase12b --course --output phase12b_results/course_rerun
.\.venv\Scripts\python.exe -B -m unittest discover -v
```

For an external dataset, provide either a CSV containing only the original training rows or the original CSV plus a JSON list of zero-based source row positions in original training order. Supply a JSON object containing the `PipelineConfig` settings, including `target_column` and `positive_label`, plus the original exclusions and discrete numerical features where applicable. Use `--course-adapter` only for data that require the original course cleanup.

```powershell
.\.venv\Scripts\python.exe -B -m phase12b --csv fraud_oracle.csv --training-rows phase12b_results/oracle_confirmed_training_rows.json --config phase12b_results/oracle_confirmed_config.json --output phase12b_results/oracle_rerun
```
