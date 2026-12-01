# California Home Sale-Price Prediction

**Author:** Soonbee Hwang<br>
**Target:** `ClosePrice` for California residential single-family homes<br>
**Final deployment model:** Tuned XGBoost trained through April 2026

## 1. Project objective

This project builds a reproducible machine-learning workflow for estimating the final sale price of California single-family homes. The work progresses from data exploration and chronological splitting through preprocessing, feature engineering, model comparison, final holdout evaluation, and a local Streamlit estimator.

The central evaluation rule is chronological: a model must predict a later month using only earlier sales. Random row splitting is not used for the reported holdout results.

## 2. Data and privacy

The project uses 28 monthly `CRMLSSold` exports from January 2024 through April 2026. The raw MLS records are private and are excluded from Git. Only code, documentation, and aggregate results should be committed.

The modeling scope is restricted to:

- `StateOrProvince = CA`
- `PropertyType = Residential`
- `PropertySubType = SingleFamilyResidence`
- positive, usable `ClosePrice`
- chronologically valid sale records

The aligned workflow also removes duplicate sales, converts implausible feature values to missing values, and uses training-fitted imputation and encoding inside the model pipeline.

## 3. Chronological data design

### Initial development split

| Split | Period | Purpose |
|---|---|---|
| Training / EDA | 2024-01 through 2026-02 | Exploration, model fitting, cross-validation, and tuning |
| Validation | 2026-03 | Model and feature comparison |
| Final test | 2026-04 | One-time evaluation after the model specification was frozen |

Notebook 02 loaded and cleaned April as the reserved test split, but it did not train a model, generate April predictions, calculate April performance, or use April results for model selection. All modeling notebooks through model selection used data no later than March 2026.

### Final aligned split

The selected workflow uses the 18 calendar months immediately before March for model development:

| Stage | Period | Rows after the aligned filters |
|---|---|---:|
| Model training | 2024-09 through 2026-02 | 189,127 |
| March validation | 2026-03 | 11,421 |
| Frozen pre-April model | 2024-09 through 2026-03 | 200,548 |
| April final test | 2026-04 | 12,349 |
| Streamlit deployment refit | 2024-09 through 2026-04 | 212,897 |

The price range used for March and April evaluation was frozen from the original training data's 0.5th and 99.5th percentiles: `$190,000` through `$8,548,125`.

## 4. Notebook workflow

### `01_exploration.ipynb` — data understanding

- Discovered the monthly sold-property files.
- Used January 2024 through February 2026 for EDA.
- Reserved March for validation and April for final testing.
- Examined price, area, bedroom, bathroom, lot-size, missingness, and duplicate patterns.
- Excluded `ListPrice` from the model features because it closely tracks the target and would weaken the intended property-characteristics use case.

### `02_data_preprocessing.ipynb` and `02_data_preprocessing_v2.ipynb` — cleaning and split preparation

- Created the chronological training, March validation, and April test splits.
- Loaded 568,074 raw training rows, 23,372 raw March rows, and 24,261 raw April rows.
- Applied the same fixed scope, target, date, area, and binary-field rules.
- Learned price limits from training only and applied them to later splits.
- The v2 output contained 282,677 training rows, 11,419 March rows, and 12,341 April rows.
- April was prepared as a test dataset but was not used to fit or compare a model.

The later aligned cleaner uses a slightly different unified duplicate and validity contract, which is why Notebook 06 evaluates 12,349 April rows rather than 12,341.

### `03_baseline_model.ipynb` — expanded linear baseline

- Used 33 property, geographic, missingness, and categorical inputs.
- Fitted median/mode imputers, scaling, geographic filling, and target encoding inside the training pipeline.
- Used Linear Regression as the baseline model.
- Used five chronological training-month folds plus March validation.
- Did not load April.

### `04_model_comparison.ipynb` — tree-model comparison

- Compared Linear Regression, Decision Tree, and Random Forest on the same March validation month.
- Kept preprocessing and rows consistent so the estimator was the main difference.
- Did not score April.

### `05_feature_engineering.ipynb` — feature-set comparison

- Tested housing variables, safety rates, population density, school-district identifiers, ratios, and age transformations.
- Compared the feature sets with Linear Regression, Decision Tree, and Random Forest.
- The best result in this stage was Random Forest with safety and district identifiers: March R² `0.8794`.
- Did not score April.

### `05_advanced_models.ipynb` — histogram gradient boosting

- Reused the 43-feature engineered dataset.
- Compared four `HistGradientBoostingRegressor` configurations.
- The best configuration used depth 6, learning rate 0.10, and up to 200 boosting iterations.
- March R² was `0.8851`.
- Did not score April.

### `05_feature_engineering_aligned.ipynb` — aligned boosting and tuning

- Standardized the selected 30-feature contract.
- Compared XGBoost and LightGBM using the same data and preprocessing.
- Used the final five training months as chronological cross-validation folds.
- Ran 20 randomized XGBoost hyperparameter trials.
- Selected the tuned XGBoost specification before April evaluation.

### `06_evaluation.ipynb` — validation, final test, and deployment

1. Recreated the selected feature set.
2. Reproduced the March validation result using training through February.
3. Refit the frozen test model through March.
4. Evaluated April once without changing the model.
5. Recorded the April metrics.
6. Refit the Streamlit deployment model with April included.

## 5. Selected features

The final model uses 30 inputs:

- size and counts: living area, lot size, bedrooms, bathrooms, garage spaces, and parking spaces;
- geography: latitude, longitude, city, county, and ZIP code;
- age: property age;
- property indicators: attached garage, fireplace, new construction, private pool, and view;
- missingness indicators for the property flags;
- engineered ratio: bedroom-to-bathroom ratio;
- location context: elementary and high-school districts;
- HOA: association indicator, missingness, fee, and fee frequency;
- flooring.

Numeric missing values are imputed from the fitting data. Counts and binary fields use the most frequent fitting value. Categorical inputs use cross-fitted target encoding. XGBoost models `log1p(ClosePrice)` and predictions are converted back to dollars for every reported metric.

## 6. Model comparison

All results below use March 2026 validation. Earlier model stages used their documented feature sets, so the table shows the project's progression rather than a perfectly isolated estimator-only experiment.

| Model | Best March R² | March MAE | Notes |
|---|---:|---:|---|
| Linear Regression | 0.7982 | $210,980 | 33-feature baseline |
| Decision Tree | 0.8527 | $181,513 | Regularized single tree |
| LightGBM | 0.8761 | $166,667 | Final aligned 30-feature contract |
| Random Forest | 0.8794 | $160,915 | Best feature-engineering-stage configuration |
| Histogram Gradient Boosting | 0.8851 | $161,764 | Best of four configurations |
| XGBoost, initial | 0.9028 | $143,355 | Aligned features, pre-tuning |
| **XGBoost, tuned** | **0.9053** | **$143,353** | Selected final specification |

The tuned XGBoost had the highest March R² and the lowest March MAE among the compared models.

## 7. How the final XGBoost settings were selected

`random_state=42` is used only for reproducibility. It does not make the model more accurate; it ensures that shuffled folds, target encoding, randomized search, and model fitting can be repeated consistently.

The aligned notebook used `RandomizedSearchCV` with 20 sampled combinations and five chronological validation folds. The search optimized dollar-scale R² over:

| Parameter | Values searched | Meaning |
|---|---|---|
| `n_estimators` | 300, 400, 500, 600, 800 | Number of boosting trees |
| `learning_rate` | 0.03, 0.05, 0.075, 0.10 | Contribution of each new tree |
| `max_depth` | 4, 6, 8 | Maximum tree complexity |
| `colsample_bytree` | 0.50, 0.65, 0.80 | Fraction of features available to each tree |

The recorded selected settings were:

```python
TUNED_XGBOOST_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.075,
    "max_depth": 8,
    "colsample_bytree": 0.50,
}
```

The corrected end-to-end rerun selected this combination with a mean chronological CV R² of `0.9010`.

### Teammate setting context

A teammate reported `n_estimators=600`, `max_depth=7`, and `learning_rate=0.1`, with other XGBoost parameters left at their defaults. That setting came from a different search space and feature implementation. The local deployment settings above are taken from the regenerated aligned notebook rather than copied from the teammate artifact.

## 8. Final evaluation results

### March 2026 validation

| Rows | R² | MAE | RMSE | MAPE | MdAPE |
|---:|---:|---:|---:|---:|---:|
| 11,421 | 0.9053 | $143,353 | $292,131 | 10.66% | 7.46% |

### April 2026 corrected holdout evaluation

The model specification was frozen and refit through March before these predictions were generated.

| Rows | R² | MAE | RMSE | MAPE | MdAPE |
|---:|---:|---:|---:|---:|---:|
| 12,349 | 0.9024 | $150,915 | $308,097 | 10.87% | 7.54% |

The first April run was invalid because development ZIP codes were read back from CSV as values such as `"93536.0"`, while raw April and manual-app ZIP codes used `"93536"`. That made every April ZIP an unseen target-encoding category and caused systematic underprediction. All training, validation, test, and inference paths now enforce canonical five-digit ZIP strings; the April unseen-category rate is `0.11%` after correction. The corrected April result is close to March, but it is reported as a retrospective corrected holdout evaluation because April was inspected during diagnosis.

After recording the April result, the deployment model was refit on 212,897 cleaned sales from September 2024 through April 2026. Because April is now part of its training data, the deployed model requires a later untouched month—May 2026 or later—for its next honest out-of-time evaluation.

## 9. Streamlit dashboard

The dashboard loads the finalized local pipeline, metadata, and school-district boundaries. The current artifact:

- uses tuned XGBoost;
- uses the selected 30-feature contract;
- is trained through April 2026;
- contains April in the deployment training data;
- accepts a California street address, city, county, or ZIP search;
- allows users to click anywhere on the location map to fill the nearest city, county, ZIP, and coordinates;
- keeps only five essential home inputs visible and groups optional details in icon-labeled sections;
- places the selected location and similar historical sales on an interactive map;
- ranks address-free historical sales by geographic and property similarity;
- reports an empirical 95% price range plus median, mean, and 95th-percentile holdout error percentages;
- displays April holdout MdAPE as an indicative error band, not a calibrated prediction interval.

City, county, and ZIP searches are resolved from the local comparable-sale artifact. A street-address search is sent to OpenStreetMap Nominatim only after the user clicks **Find location**. Search text is not stored in the model artifacts. Comparable results intentionally exclude property addresses and listing identifiers, round map coordinates to three decimal places, and represent historical closed sales—not active listings.

Run the app from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501> if the browser does not open automatically.

## 10. Reproducing the final artifacts

Run the notebooks in this order:

1. `01_exploration.ipynb`
2. `02_data_preprocessing_v2.ipynb`
3. `03_baseline_model.ipynb`
4. `04_model_comparison.ipynb`
5. `05_feature_engineering.ipynb`
6. `05_advanced_models.ipynb`
7. `05_feature_engineering_aligned.ipynb`
8. `06_evaluation.ipynb`

When rebuilding the earlier Week 3–6 path from scratch, review Notebook 02 v2's cleaning output and set its `SAVE_OUTPUTS` switch to `True` before running Notebook 03. The aligned Notebook 05/06 path creates its own `Dataset_A_aligned.csv.gz` contract.

Notebook 06 writes the local, Git-ignored outputs:

- `metrics_summary.csv`
- `artifacts/house_price_model.joblib`
- `artifacts/house_price_model_metadata.json`
- `artifacts/comparable_homes.joblib`

The private raw and processed datasets, model artifacts, and row-level predictions must remain outside version control.

## 11. Repository structure

```text
IDX-Exchange-Data-Science/
├── app.py                         # Streamlit price estimator
├── notebooks/                     # Exploration through final evaluation
├── src/
│   ├── evaluation_model.py        # Shared evaluation and inference contract
│   └── unified/                   # Cleaning and feature-engineering utilities
├── data/
│   ├── external/                  # Local geographic reference files
│   └── processed/                 # Local ignored model-development data
├── artifacts/                     # Local ignored fitted model and metadata
├── metrics_summary.csv            # Local aggregate evaluation results
├── requirements.txt
└── README.md
```

## 12. Limitations

- The model estimates historical sale-price patterns; it is not an appraisal or offer.
- Future months can still drift; the corrected April result does not guarantee later performance.
- High-price properties have fewer examples and larger errors.
- School districts are inferred from coordinates and boundary data and may not represent school assignment guarantees.
- The Streamlit error band is based on observed MdAPE and is not a calibrated statistical prediction interval.
- April was used to diagnose the ZIP preprocessing defect, so May 2026 or later is required for the next untouched out-of-time test.
- The April-inclusive deployment model has not yet been evaluated on a later untouched month.
