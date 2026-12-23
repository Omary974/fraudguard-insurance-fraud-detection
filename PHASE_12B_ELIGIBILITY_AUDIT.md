# Phase 12B eligibility audit for the course dataset

## Finding

The saved Phase 12B course run imported the conservative detector's configuration. It explicitly excluded `insured_hobbies`. Phase 9 allowed that feature. The 0.6283 and 0.7564 F1 scores therefore describe different eligibility rules. The original Phase 12B baseline used nested validation with its own fold-specific cutoffs. [Saved Phase 12B configuration](phase12b_results/insurance_claims/run.json)

## Matched nested validation

The audit reproduced the original 800 training rows and ran the notebook's Phase 9 selection, risk scoring, and inner threshold code. The Phase 12B baseline implementation with Phase 9 eligibility also reproduced the notebook's scores within `1e-15` and matched every binary decision. All three rows below use the same five outer folds and four inner folds, stratified and shuffled with seed 42. The tuned row used the Phase 12B single-feature search inside each outer fitting partition. The historical test set was outside the comparison.

The shared eligibility rules exclude `insured_education_level`, `insured_occupation`, `insured_relationship`, `age`, `capital-gains`, `capital-loss`, `incident_state`, `incident_city`, `policy_state`, `auto_model`, and `auto_make`. Each method used the same 31 cleaned source predictors before domain filtering. The derived `vehicle_age` was outside the feature pool throughout.

| Detector | Eligibility and scoring | Accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Conservative | Shared exclusions plus `insured_hobbies`. Fixed top-10 MI shortlist, Pearson screening, four quantile bins, MI exponent 1, smoothing 10. | 0.8062 | 0.5982 | 0.6616 | 0.6283 | 0.7595 | 0.4947 |
| Phase 9 enhanced | Shared exclusions with `insured_hobbies` eligible. Same fixed scoring and shortlist rules as the conservative method. | 0.8575 | 0.6556 | 0.8939 | 0.7564 | 0.8647 | 0.6407 |
| Phase 12B tuned singles | Same domain eligibility as Phase 9. Adds categorical redundancy screening and refill, then tunes the shortlist and single-feature scoring parameters within each outer fold's inner validation. | 0.8550 | 0.6519 | 0.8889 | 0.7521 | 0.8727 | 0.6683 |

| Detector | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Conservative | 514 | 88 | 67 | 131 |
| Phase 9 enhanced | 509 | 93 | 21 | 177 |
| Phase 12B tuned singles | 508 | 94 | 22 | 176 |

Phase 9 had higher F1 in two folds and tied the tuned method in the other three. Both flagged 270 claims. At that alert volume, Phase 9 caught one more claim with reported fraud and flagged one fewer claim without reported fraud. Phase 12B ranked claims better by ROC-AUC and average precision. Its inner search selected four features in every fold, with variation in bin count and MI exponent. `insured_hobbies` was retained in every fold of both hobby-eligible methods.

## Recommendation

Keep the conservative detector as the general default. Retain the fixed Phase 9 settings as the simpler course-specific experiment for decisions at a cutoff. They preserve the slightly higher F1 and recall without adding a hyperparameter search. Keep the tuned score as a ranking alternative for research. The observed decision difference is one claim on a previously studied training partition.

A hobby association can depend on how this dataset was collected, how its categories were recorded, and which claims were investigated or labeled. Personal attributes can also act as proxies for demographic or socioeconomic groups. These results do not establish that a hobby causes fraud or that the association would transfer to other claim populations. Independent validation, including an assessment of proxy effects and disparate flag rates, is needed before using such an attribute operationally.

## Audit outputs

- [Pooled metrics](phase12b_results/insurance_hobbies_comparison/comparison.csv), [fold metrics](phase12b_results/insurance_hobbies_comparison/fold_metrics.csv), and [confusion matrices](phase12b_results/insurance_hobbies_comparison/confusion_matrices.csv)
- [Phase 9 cutoffs](phase12b_results/insurance_hobbies_comparison/phase9_notebook_thresholds.csv) and [selected configurations and features](phase12b_results/insurance_hobbies_comparison/selected_configurations.csv)
- [Enhanced eligibility configuration](phase12b_results/insurance_hobbies_comparison/enhanced_config.json) and [original training-row manifest](phase12b_results/insurance_hobbies_comparison/training_rows.json)

The notebook, GUI, source datasets, bundled detectors, prior course results, and Oracle artifacts passed checksum verification before and after the audit.

The existing runner can reproduce the hobby-eligible baseline and tuned rows in a separate output directory.

```powershell
.\.venv\Scripts\python.exe -B -m phase12b --csv insurance_claims.csv --course-adapter --training-rows phase12b_results/insurance_hobbies_comparison/training_rows.json --config phase12b_results/insurance_hobbies_comparison/enhanced_config.json --output phase12b_results/insurance_hobbies_rerun
```
