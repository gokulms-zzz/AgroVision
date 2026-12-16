# Phase 4 core-suitability model metrics

Generated: 2026-12-13T13:48:50+00:00

## Setup

- Dataset: `data/processed/core.parquet` (K+B, 68 crops).
- Split: 70/15/15 stratified with seed 42: 41,440 train / 8,880 validation / 8,880 test.
- Validation and test rows are never used for tuning or model selection.
- Optuna objective: 5-fold stratified CV mean log-loss on a 20,000-row stratified training subsample.
- Selected single: **Random Forest (isotonic)**; selected ensemble: **Soft-voting ensemble**; overall: **single**.

## Metrics

### Single models and calibrated variants

| model | calibrated | features | val_top1 | test_top1 | test_top3 | test_macro_f1 | test_log_loss | test_ece | train_seconds | inference_ms_per_row | artifact_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Decision Tree | False | numeric_optional | 0.9625 | 0.9635 | 0.9982 | 0.9618 | 0.1128 | 0.0025 | 0.3110 | 0.0014 | 0.0154 |
| Random Forest | False | numeric_optional | 0.9855 | 0.9849 | 0.9998 | 0.9868 | 0.0393 | 0.0066 | 7.3381 | 0.0281 | 15.9843 |
| Random Forest (sigmoid) | True | numeric_optional | 0.9858 | 0.9848 | 0.9995 | 0.9859 | 0.0562 | 0.0123 | 16.7328 | 0.0866 | 42.9822 |
| Random Forest (isotonic) | True | numeric_optional | 0.9860 | 0.9847 | 0.9997 | 0.9862 | 0.0446 | 0.0034 | 16.3991 | 0.0882 | 42.9878 |
| KNN | False | numeric_optional | 0.9672 | 0.9658 | 0.9986 | 0.9673 | 0.1225 | 0.0202 | 0.1811 | 0.1099 | 2.0921 |
| SVM (RBF) | False | numeric_optional | 0.9706 | 0.9686 | 0.9997 | 0.9699 | 0.0957 | 0.0196 | 36.0356 | 48.4386 | 2.1451 |
| SVM (RBF) (sigmoid) | True | numeric_optional | 0.9625 | 0.9601 | 0.9983 | 0.9533 | 0.2379 | 0.1083 | 83.3653 | 5.7366 | 5.4502 |
| SVM (RBF) (isotonic) | True | numeric_optional | 0.9659 | 0.9632 | 0.9995 | 0.9655 | 0.1103 | 0.0082 | 81.4604 | 5.6507 | 5.4683 |
| Logistic Regression | False | numeric_optional | 0.9682 | 0.9687 | 0.9999 | 0.9720 | 0.0743 | 0.0056 | 6.5599 | 0.0017 | 0.0276 |
| Gaussian Naive Bayes | False | numeric_optional | 0.9225 | 0.9178 | 0.9827 | 0.9185 | 0.3367 | 0.0303 | 0.1868 | 0.0100 | 0.0126 |
| LightGBM | False | numeric_optional | 0.9831 | 0.9813 | 0.9995 | 0.9816 | 0.0440 | 0.0057 | 6.3051 | 0.0872 | 5.3118 |
| XGBoost | False | numeric_optional | 0.9829 | 0.9831 | 1.0000 | 0.9853 | 0.0435 | 0.0062 | 17.5947 | 0.0142 | 1.8605 |
| MLP | False | numeric_optional | 0.9767 | 0.9755 | 1.0000 | 0.9764 | 0.0584 | 0.0041 | 12.2858 | 0.0045 | 0.4375 |

### Ensembles and saved final refits

| model | kind | features | val_top1 | test_top1 | test_top3 | test_macro_f1 | test_log_loss | test_ece | train_seconds | inference_ms_per_row | artifact_mb |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Soft-voting ensemble | ensemble | mixed | 0.9850 | 0.9841 | 0.9999 | 0.9862 | 0.0405 | 0.0057 | 50.4538 | 0.1982 | 50.6456 |
| Stacked ensemble (LR meta) | ensemble | mixed | 0.9857 | 0.9837 | 1.0000 | 0.9856 | 0.0440 | 0.0102 | 144.1013 | 0.2088 | 50.3225 |
| Saved Random Forest (isotonic) (train+val) | final_single | numeric_optional | 0.9860 | 0.9849 | 0.9997 | 0.9864 | 0.0440 | 0.0036 | 23.7037 | 0.1004 | 45.3747 |
| Saved Soft-voting ensemble (train+val) | final_ensemble | mixed | 0.9850 | 0.9857 | 1.0000 | 0.9875 | 0.0394 | 0.0062 | 69.9592 | 0.2367 | 53.3808 |

## Calibration comparison

| model | test_top1 | test_macro_f1 | test_log_loss | test_ece |
| --- | --- | --- | --- | --- |
| Random Forest | 0.9849 | 0.9868 | 0.0393 | 0.0066 |
| Random Forest (sigmoid) | 0.9848 | 0.9859 | 0.0562 | 0.0123 |
| Random Forest (isotonic) | 0.9847 | 0.9862 | 0.0446 | 0.0034 |
| SVM (RBF) | 0.9686 | 0.9699 | 0.0957 | 0.0196 |
| SVM (RBF) (sigmoid) | 0.9601 | 0.9533 | 0.2379 | 0.1083 |
| SVM (RBF) (isotonic) | 0.9632 | 0.9655 | 0.1103 | 0.0082 |
| Saved Random Forest (isotonic) (train+val) | 0.9849 | 0.9864 | 0.0440 | 0.0036 |

## Robustness of the saved overall model

| condition | level | detail | top1 | top3 | macro_f1 | log_loss | ece | top1_delta | log_loss_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 0.0000 |  | 0.9849 | 0.9997 | 0.9864 | 0.0440 | 0.0036 | 0.0000 | 0.0000 |
| feature_removed | 1.0000 | season | 0.5827 | 0.7323 | 0.5823 | 8.8142 | 0.2184 | -0.4023 | 8.7702 |
| feature_removed | 2.0000 | season, soil_type | 0.2847 | 0.4357 | 0.2661 | 18.6517 | 0.4867 | -0.7002 | 18.6076 |
| feature_removed | 3.0000 | season, soil_type, humidity | 0.1931 | 0.2605 | 0.1824 | 26.6350 | 0.6164 | -0.7918 | 26.5910 |
| gaussian_noise | 0.0100 | sigma=fraction of feature std; repeats=2 | 0.9652 | 0.9914 | 0.9667 | 0.3625 | 0.0143 | -0.0197 | 0.3185 |
| gaussian_noise | 0.0500 | sigma=fraction of feature std; repeats=2 | 0.9266 | 0.9784 | 0.9311 | 0.8551 | 0.0331 | -0.0583 | 0.8111 |
| gaussian_noise | 0.1000 | sigma=fraction of feature std; repeats=2 | 0.8795 | 0.9596 | 0.8908 | 1.5383 | 0.0616 | -0.1054 | 1.4943 |
| gaussian_noise | 0.2000 | sigma=fraction of feature std; repeats=2 | 0.7810 | 0.9220 | 0.7962 | 2.9411 | 0.1249 | -0.2039 | 2.8971 |

## Original Kaggle 22-crop subset

- Selected family: **Random Forest (isotonic)**, feature set `numeric`.
- K-only rows: 2,200; 80/20 split: 1,760 train / 440 test.
- K-only 22-class test: top-1 **0.9932**, top-3 **1.0000**, macro-F1 **0.9932**, log-loss **0.0386**, ECE **0.0246**.
- Old app 80/20 Random Forest accuracy: **0.9955**.

## Figures

- top_confusions: `reports\core_top_confusions.png`
- confusion_matrix: `reports\core_confusion_matrix.png`
- per_crop_f1: `reports\core_per_crop_f1.png`
- calibration_curve: `reports\core_calibration_curve.png`
- learning_curves: `reports\core_learning_curves.png`
- feature_importance: `reports\core_feature_importance.png`
- shap_global: `reports\core_shap_global.png`
- shap_summary: `reports\core_shap_summary.png`

## Honesty note

**What these numbers prove.** The pipeline is a reproducible, leakage-free 68-class benchmark: the split is stratified, hyperparameter search and calibration comparison use only training/validation data, the test set is used once for the headline comparison after selection, and every model is a sklearn-compatible estimator with `predict_proba`. The later figures and robustness diagnostics apply the already-frozen selected model to the same test rows; they are descriptive and never feed back into selection. The tables show which family and feature set performed best on this specific `core.parquet` construction, and the calibration columns distinguish ranking quality from probability quality.

**What they do not prove.** B contributes 57,000 of 59,200 rows with 1,000 rows per crop (cowpea 2,000), which strongly suggests a synthetic or benchmark generator rather than field observations. The optional `soil_type`, `season` and `water_source` fields are almost crop-specific in B: the median crop has one season, two soil types and two water sources, and the 56 B crops share only 62 distinct combinations. A model that receives those fields can largely recover crop identity from categorical bookkeeping, which explains the high 68-class accuracy when the optional set is selected; that is a benchmark artifact, not evidence that a farmer's soil/season/water inputs predict the crop this accurately. The numeric-only path is the more conservative signal, and the K-only comparison must use it because K has no optional fields at all. Rainfall is absent for every B row and is median-imputed from K inside the pipeline, so the model cannot claim site rainfall for B. The old app's ~99.5% figure is an easier 22-crop K-only split; the 68-class numbers are a different task and are not a regression. C economics and D district context are deliberately outside Stage 1. These metrics are not field accuracy, not causal evidence, and not a recommendation to plant a crop. The saved model is a benchmark artifact pending independent agronomic validation.

