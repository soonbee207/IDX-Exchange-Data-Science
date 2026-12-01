# Model and feature comparison

Higher R² is better. Lower MAE, RMSE, MAPE, and MdAPE are better. Dollar
metrics are rounded to the nearest dollar in these display tables; the CSV
files retain the recorded precision.

## Feature sets

| Feature set | Included inputs |
|---|---|
| Earlier housing baseline (33) | Living and lot area; bedrooms, bathrooms, garage, and parking; latitude and longitude; property age; sale-month seasonality; attached garage, fireplace, new construction, pool, and view; 14 missing-value flags; city, county, and ZIP code |
| + safety and population (36) | Housing baseline + violent-crime rate, property-crime rate, and population density |
| + safety and districts (39) | Previous 36 features + elementary, high-school, and unified district identifiers |
| + ratios and age² (43) | Previous 39 features + bathrooms per bedroom, living area per bedroom, lot-to-living-area ratio, and property age squared |
| Final aligned set (30) | 22 property/location baseline features + `BedBathRatio` + elementary and high-school districts + HOA status, fee, fee frequency, and missing flag + flooring |

Ratio definitions:

- `BathroomsPerBedroom = BathroomsTotalInteger ÷ BedroomsTotal`
- `LivingAreaPerBedroom = LivingArea ÷ BedroomsTotal`
- `LotToLivingAreaRatio = LotSizeSquareFeet ÷ LivingArea`
- Final aligned `BedBathRatio = BedroomsTotal ÷ BathroomsTotalInteger`

`ClosePrice` is the prediction target, not an input feature. Comparable-sale
prices are also not used as model inputs.

## Final aligned model comparison

These are the most directly comparable final-model results. Every model used
the same September 2024–February 2026 training window, March 2026 validation
month, and 30-feature aligned contract.

| Model | Feature set | March R² ↑ | MAE ↓ | MAPE ↓ | MdAPE ↓ | Decision |
|---|---|---:|---:|---:|---:|---|
| **Tuned XGBoost** | 22-feature aligned baseline + `BedBathRatio` + school districts + HOA + flooring | **0.9053** | **$143,353** | 10.66% | 7.46% | **Selected** |
| XGBoost | 22-feature aligned baseline + `BedBathRatio` + school districts + HOA + flooring | 0.9028 | $143,355 | **10.60%** | **7.40%** | Not selected |
| LightGBM | 22-feature aligned baseline + `BedBathRatio` + school districts + HOA + flooring | 0.8761 | $166,667 | 12.32% | 8.83% | Not selected |

The tuned model was selected by March R². The untuned XGBoost has marginally
lower percentage errors, but its R² is lower.

## Aligned chronological cross-validation

Mean performance across validation months October 2025–February 2026:

| Model | Folds | Mean R² ↑ | Mean MAE ↓ | Mean MAPE ↓ | Mean MdAPE ↓ |
|---|---:|---:|---:|---:|---:|
| **XGBoost** | 5 | **0.9020** | **$141,771** | **10.93%** | **7.40%** |
| LightGBM | 5 | 0.8737 | $164,478 | 12.67% | 8.78% |

## Earlier model and feature comparison

These experiments used January 2024–February 2026 for training and March 2026
for validation. They belong to the earlier workflow and should be compared
within this table, not directly ranked against the aligned results above.

| Model | Feature set | Features | R² ↑ | MAE ↓ | RMSE ↓ |
|---|---|---:|---:|---:|---:|
| Linear Regression | Housing baseline | 33 | 0.7982 | $210,980 | $425,349 |
| Decision Tree | Housing baseline | 33 | 0.8527 | $181,513 | $363,429 |
| Random Forest | Housing baseline | 33 | 0.8764 | $161,809 | $332,896 |
| Linear Regression | + safety and population | 36 | 0.7991 | $209,501 | $424,443 |
| Decision Tree | + safety and population | 36 | 0.8486 | $181,897 | $368,473 |
| Random Forest | + safety and population | 36 | 0.8772 | $161,642 | $331,869 |
| Linear Regression | + safety and districts | 39 | 0.7979 | $207,781 | $425,719 |
| Decision Tree | + safety and districts | 39 | 0.8519 | $181,368 | $364,413 |
| **Random Forest** | **+ safety and districts** | **39** | **0.8794** | $160,915 | **$328,778** |
| Linear Regression | + safety, districts, ratios, and age² | 43 | 0.7857 | $206,482 | $438,321 |
| Decision Tree | + safety, districts, ratios, and age² | 43 | 0.8492 | $182,432 | $367,701 |
| Random Forest | + safety, districts, ratios, and age² | 43 | 0.8778 | **$160,858** | $331,011 |

The selected earlier-workflow configuration was Random Forest with safety and
district identifiers because it had the highest validation R². The 43-feature
Random Forest had a slightly lower MAE but did not have the highest R².

## HistGradientBoosting configuration comparison

All four configurations used the earlier 43-feature set and the same March
validation split.

| Configuration | Depth | Learning rate | Maximum iterations | R² ↑ | MAE ↓ | RMSE ↓ | Decision |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 4 | 0.10 | 150 | 0.8629 | $176,913 | $350,596 | — |
| **2** | **6** | **0.10** | **200** | **0.8851** | **$161,764** | **$321,016** | **Selected** |
| 3 | 6 | 0.05 | 300 | 0.8788 | $165,982 | $329,622 | — |
| 4 | 10 | 0.05 | 300 | 0.8823 | $163,670 | $324,858 | — |

## Selected XGBoost tuning candidates

The full 20-trial table is in `xgboost_randomized_search.csv`. These are the
five highest-ranked settings from chronological cross-validation.

| Rank | Estimators | Learning rate | Depth | Column sample | Mean CV R² ↑ | CV R² standard deviation ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | **500** | **0.075** | **8** | **0.50** | **0.9010** | **0.0047** |
| 2 | 800 | 0.075 | 6 | 0.80 | 0.9007 | 0.0058 |
| 3 | 400 | 0.100 | 8 | 0.50 | 0.9004 | 0.0053 |
| 4 | 600 | 0.100 | 8 | 0.65 | 0.9002 | 0.0057 |
| 5 | 600 | 0.100 | 6 | 0.65 | 0.8990 | 0.0064 |

## Final March and April evaluation

| Evaluation | Training period | Rows | R² ↑ | MAE ↓ | RMSE ↓ | MAPE ↓ | MdAPE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| March validation | 2024-09–2026-02 | 11,421 | **0.9053** | **$143,353** | **$292,131** | **10.66%** | **7.46%** |
| Corrected retrospective April holdout | 2024-09–2026-03 | 12,349 | 0.9024 | $150,915 | $308,097 | 10.87% | 7.54% |

The April evaluator uses the selected pipeline refitted through March. April
was included only in the later Streamlit deployment refit, after this evaluation.
