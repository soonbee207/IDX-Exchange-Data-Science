# Model results

This directory collects the aggregate model results already present in the
executed notebook outputs. It does not contain property-level records or model
predictions.

## Files

- `COMPARISON.md` — GitHub-friendly tables for quickly comparing the tested
  models, feature sets, tuning results, and final evaluation.
- `all_model_feature_results.csv` — the main comparison table across the
  baseline, feature-engineering, gradient-boosting, and aligned workflows.
- `aligned_chronological_cv.csv` — five monthly folds for XGBoost and LightGBM
  using the final aligned feature contract.
- `aligned_cv_summary.csv` — mean performance across those five chronological
  folds.
- `xgboost_randomized_search.csv` — all 20 aligned XGBoost tuning trials,
  ordered by cross-validation rank.
- `final_evaluation_summary.csv` — the selected tuned XGBoost result for March
  validation and the corrected retrospective April evaluation.
- `march_price_band_results.csv` — March performance separated by actual sale
  price band.

## How to interpret the workflows

The repository contains two related experiment lineages, so results should not
be treated as if every row came from one identical experiment.

1. **Legacy notebook workflow** (`04_model_comparison.ipynb`,
   `05_feature_engineering.ipynb`, and `05_advanced_models.ipynb`) uses January
   2024–February 2026 for training and March 2026 for validation. It compares
   the original housing baseline and cumulative safety, population, district,
   ratio, and age-squared feature sets.
2. **Aligned final workflow** (`05_feature_engineering_aligned.ipynb` and
   `06_evaluation.ipynb`) uses an 18-month September 2024–February 2026 training
   window for March validation. It uses the final 30-feature baseline +
   `BedBathRatio` + school districts + HOA + flooring contract. After model
   selection, the frozen April evaluator is refitted through March before April
   is scored.

The legacy and aligned rows use different training windows, cleaning rules, and
feature contracts. Comparisons are most reliable within the same `workflow`
value in the CSV files.

## Important limitations

- Comparable-sale prices were not used as model inputs in these experiments.
- Blank metric cells mean that the source notebook did not report that metric.
- The April result is labeled `corrected_retrospective_holdout` because a ZIP
  code representation bug was corrected before the reported score was
  regenerated. Hyperparameters were not selected from the April score.
- Values are transcribed from the executed notebook outputs. Display-rounded
  tables retain the precision shown by the notebook; the final evaluation file
  uses the higher-precision values written by Notebook 06.
- Notebook 03 contains no saved executed metric output, so its Linear
  Regression result is represented by the matching baseline row reported in
  Notebook 04.
