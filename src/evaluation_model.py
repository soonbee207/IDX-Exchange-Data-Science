"""Shared evaluation and inference contract for notebooks 05/06 and Streamlit.

Model development uses an 18-month training window and March 2026 validation.
After the selected specification is frozen, April 2026 is evaluated once as
the final holdout and then included in the deployment-model refit.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.unified.unified_feature_engineering import add_basic_features
from src.unified.unified_preprocessing import (
    add_missing_flags,
    build_tree_preprocessor,
    clean_source,
    normalize_postal_code,
    split_by_month,
)

RANDOM_STATE = 42
TRAIN_WINDOW_MONTHS = 18
VALIDATION_MONTH = pd.Period("2026-03", freq="M")
FINAL_TEST_MONTH = pd.Period("2026-04", freq="M")

BASE_BINARY_FEATURES = [
    "AttachedGarageYN",
    "FireplaceYN",
    "NewConstructionYN",
    "PoolPrivateYN",
    "ViewYN",
]
HOA_BINARY_FEATURES = ["AssociationYN"]
BINARY_FEATURES = BASE_BINARY_FEATURES + HOA_BINARY_FEATURES

AREA_FEATURES = ["LivingArea", "LotSizeSquareFeet"]
COUNT_FEATURES = [
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "GarageSpaces",
    "ParkingTotal",
]
COORDINATE_FEATURES = ["Latitude", "Longitude"]
AGE_FEATURES = ["PropertyAge"]
RATIO_FEATURES = ["BedBathRatio"]
CATEGORICAL_FEATURES = ["City", "CountyOrParish", "PostalCode"]
SCHOOL_FEATURES = ["ElementaryDistrict", "HighDistrict"]
BASE_BINARY_MISSING_FEATURES = [
    f"{column}_missing" for column in BASE_BINARY_FEATURES
]
HOA_FEATURES = [
    "AssociationYN",
    "AssociationYN_missing",
    "AssociationFee",
    "AssociationFeeFrequency",
]
FLOORING_FEATURES = ["Flooring"]

BASELINE_FEATURES = (
    AREA_FEATURES
    + COUNT_FEATURES
    + COORDINATE_FEATURES
    + AGE_FEATURES
    + BASE_BINARY_FEATURES
    + BASE_BINARY_MISSING_FEATURES
    + CATEGORICAL_FEATURES
)
FEATURE_CONFIGURATION = (
    "Baseline + BedBathRatio + school districts + HOA + flooring"
)
SELECTED_FEATURES = (
    BASELINE_FEATURES
    + RATIO_FEATURES
    + SCHOOL_FEATURES
    + HOA_FEATURES
    + FLOORING_FEATURES
)

ALL_NUMERIC_FEATURES = (
    AREA_FEATURES
    + COUNT_FEATURES
    + COORDINATE_FEATURES
    + AGE_FEATURES
    + RATIO_FEATURES
    + BINARY_FEATURES
    + [f"{column}_missing" for column in BINARY_FEATURES]
    + ["AssociationFee"]
)
ALL_CATEGORICAL_FEATURES = (
    CATEGORICAL_FEATURES
    + SCHOOL_FEATURES
    + ["AssociationFeeFrequency"]
    + FLOORING_FEATURES
)
MODE_FEATURES = (
    COUNT_FEATURES
    + BINARY_FEATURES
    + [f"{column}_missing" for column in BINARY_FEATURES]
)
MODEL_CATEGORICAL_COLUMNS = ALL_CATEGORICAL_FEATURES

# Best chronological-search settings recorded by the aligned notebook workflow.
TUNED_XGBOOST_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.075,
    "max_depth": 8,
    "colsample_bytree": 0.50,
}

REQUIRED_SOURCE_COLUMNS = [
    "ListingKey",
    "CloseDate",
    "ListingContractDate",
    "ClosePrice",
    "StateOrProvince",
    "PropertyType",
    "PropertySubType",
    "LivingArea",
    "YearBuilt",
    "LotSizeSquareFeet",
    "LotSizeAcres",
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "GarageSpaces",
    "ParkingTotal",
    "Latitude",
    "Longitude",
    *BINARY_FEATURES,
    "City",
    "CountyOrParish",
    "PostalCode",
    "AssociationFee",
    "AssociationFeeFrequency",
    "Flooring",
]
OPTIONAL_SOURCE_COLUMNS = ["AssociationYN"]


def normalize_hoa(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize the HOA indicator and fee without using target information."""
    result = data.copy()
    association = result["AssociationYN"]
    if not pd.api.types.is_numeric_dtype(association):
        association = (
            association.astype("string")
            .str.strip()
            .str.upper()
            .map(
                {
                    "Y": 1,
                    "YES": 1,
                    "TRUE": 1,
                    "1": 1,
                    "N": 0,
                    "NO": 0,
                    "FALSE": 0,
                    "0": 0,
                }
            )
        )
    result["AssociationYN"] = pd.to_numeric(association, errors="coerce")
    result["AssociationFee"] = pd.to_numeric(
        result["AssociationFee"]
        .astype("string")
        .str.replace(r"[$,]", "", regex=True),
        errors="coerce",
    )
    result["AssociationYN"] = result["AssociationYN"].fillna(
        result["AssociationFee"].fillna(0).gt(0).astype(float)
    )
    return result


def load_districts(path: Path) -> gpd.GeoDataFrame:
    """Load the same district geometry and labels used in notebook 05."""
    districts = gpd.read_file(path)[
        ["DistrictName", "DistrictType", "geometry"]
    ].to_crs("EPSG:4326")
    districts["DistrictType"] = (
        districts["DistrictType"].astype("string").str.title()
    )
    invalid = ~districts.geometry.is_valid
    districts.loc[invalid, "geometry"] = districts.loc[
        invalid, "geometry"
    ].make_valid()
    return districts


def attach_school_districts(
    data: pd.DataFrame, districts: gpd.GeoDataFrame
) -> pd.DataFrame:
    """Assign elementary/high districts, using Unified as the fallback."""
    result = data.copy().reset_index(drop=True)
    result["_RowID"] = np.arange(len(result))
    valid = result["Latitude"].notna() & result["Longitude"].notna()
    points = gpd.GeoDataFrame(
        result.loc[valid, ["_RowID"]].copy(),
        geometry=gpd.points_from_xy(
            result.loc[valid, "Longitude"], result.loc[valid, "Latitude"]
        ),
        crs="EPSG:4326",
    )
    matches = gpd.sjoin(points, districts, how="left", predicate="within")

    def names_for(district_type: str) -> pd.Series:
        names = (
            matches.loc[
                matches["DistrictType"].eq(district_type),
                ["_RowID", "DistrictName"],
            ]
            .dropna(subset=["DistrictName"])
            .drop_duplicates("_RowID")
            .set_index("_RowID")["DistrictName"]
        )
        return result["_RowID"].map(names)

    unified = names_for("Unified")
    result["ElementaryDistrict"] = (
        names_for("Elementary").fillna(unified).fillna("Unknown")
    )
    result["HighDistrict"] = (
        names_for("High").fillna(unified).fillna("Unknown")
    )
    return result.drop(columns="_RowID")


def prepare_feature_frame(
    data: pd.DataFrame, districts: gpd.GeoDataFrame
) -> pd.DataFrame:
    """Apply the selected feature contract to an already cleaned frame."""
    result = data.copy()
    result["CloseDate"] = pd.to_datetime(result["CloseDate"], errors="coerce")
    result["SaleMonth"] = result["CloseDate"].dt.to_period("M")
    result["PostalCode"] = normalize_postal_code(result["PostalCode"])
    result = add_missing_flags(result, BINARY_FEATURES)
    result = add_basic_features(result)
    result = normalize_hoa(result)
    result = attach_school_districts(result, districts)
    for column in MODEL_CATEGORICAL_COLUMNS:
        values = result[column].astype("string")
        result[column] = values.astype("object").where(values.notna(), np.nan)
    return result


def prepare_model_data(
    dataset_path: Path, district_path: Path
) -> tuple[pd.DataFrame, gpd.GeoDataFrame]:
    """Recreate notebook 05 features from its cleaned development dataset."""
    data = pd.read_csv(
        dataset_path,
        dtype={"PostalCode": "string"},
        low_memory=False,
    )
    districts = load_districts(district_path)
    data = prepare_feature_frame(data, districts)
    return data, districts


def prepare_raw_month(
    source_path: Path, districts: gpd.GeoDataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean, and engineer one monthly raw sold-property export."""
    header = set(pd.read_csv(source_path, nrows=0).columns)
    missing = (
        set(REQUIRED_SOURCE_COLUMNS) - set(OPTIONAL_SOURCE_COLUMNS) - header
    )
    if missing:
        raise ValueError(f"{source_path.name} is missing: {sorted(missing)}")

    raw = pd.read_csv(
        source_path,
        usecols=[column for column in REQUIRED_SOURCE_COLUMNS if column in header],
        low_memory=False,
    )
    for column in OPTIONAL_SOURCE_COLUMNS:
        if column not in raw:
            raw[column] = np.nan
    cleaned, removal_log = clean_source(raw)
    return prepare_feature_frame(cleaned, districts), removal_log


def apply_price_bounds(
    data: pd.DataFrame, lower_price: float, upper_price: float
) -> pd.DataFrame:
    """Apply the frozen training-derived target range to an evaluation split."""
    bounded = data.loc[
        data["ClosePrice"].between(lower_price, upper_price)
    ].copy()
    return bounded.sort_values("CloseDate").reset_index(drop=True)


def make_evaluation_split(
    model_data: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    """Return the same 18-month train/March-validation split as notebook 05."""
    train, validation = split_by_month(
        model_data,
        validation_month=str(VALIDATION_MONTH),
        train_months=TRAIN_WINDOW_MONTHS,
    )
    lower_price = float(train["ClosePrice"].quantile(0.005))
    upper_price = float(train["ClosePrice"].quantile(0.995))
    train = apply_price_bounds(train, lower_price, upper_price)
    validation = apply_price_bounds(validation, lower_price, upper_price)
    return train, validation, lower_price, upper_price


def make_model_pipeline() -> Pipeline:
    """Build the tuned XGBoost pipeline for the aligned selected features."""
    preprocessor = build_tree_preprocessor(
        numeric_columns=ALL_NUMERIC_FEATURES,
        categorical_columns=ALL_CATEGORICAL_FEATURES,
        mode_columns=MODE_FEATURES,
        numeric_scaling="none",
        categorical_encoding="target",
    )
    model = XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        **TUNED_XGBOOST_PARAMS,
    )
    return Pipeline([("preprocessing", preprocessor), ("model", model)])


def fit_model(train_data: pd.DataFrame) -> Pipeline:
    """Fit the selected pipeline on log price."""
    pipeline = make_model_pipeline()
    pipeline.fit(
        train_data[SELECTED_FEATURES],
        np.log1p(train_data["ClosePrice"]),
    )
    return pipeline


def predict_dollars(model: Pipeline, data: pd.DataFrame) -> np.ndarray:
    """Predict non-negative sale prices on the original dollar scale."""
    prediction = np.expm1(model.predict(data[SELECTED_FEATURES]))
    return np.maximum(np.asarray(prediction, dtype=float), 0.0)


def calculate_metrics(y_true, y_pred) -> dict[str, float | int]:
    """Calculate dollar and percentage metrics, guarding zero targets."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    valid = np.isfinite(actual) & np.isfinite(predicted) & (actual != 0)
    actual = actual[valid]
    predicted = predicted[valid]
    absolute_percentage_error = 100 * np.abs((actual - predicted) / actual)
    return {
        "count": int(len(actual)),
        "r2": float(r2_score(actual, predicted)),
        "mae_usd": float(mean_absolute_error(actual, predicted)),
        "rmse_usd": float(mean_squared_error(actual, predicted) ** 0.5),
        "mape_pct": float(absolute_percentage_error.mean()),
        "mdape_pct": float(np.median(absolute_percentage_error)),
    }


def prepare_inference_row(
    raw_values: dict,
    districts: gpd.GeoDataFrame,
    *,
    valuation_year: int = 2026,
) -> pd.DataFrame:
    """Derive model inputs for one Streamlit form submission."""
    row = pd.DataFrame([raw_values])
    row["PostalCode"] = normalize_postal_code(row["PostalCode"])
    year_built = pd.to_numeric(row.pop("YearBuilt"), errors="coerce")
    row["PropertyAge"] = (valuation_year - year_built).where(year_built > 0)
    row = add_missing_flags(row, BINARY_FEATURES)
    row = add_basic_features(row)
    row = normalize_hoa(row)
    row = attach_school_districts(row, districts)
    for column in MODEL_CATEGORICAL_COLUMNS:
        values = row[column].astype("string")
        row[column] = values.astype("object").where(values.notna(), np.nan)
    return row


def refit_for_deployment(model: Pipeline, development_data: pd.DataFrame) -> Pipeline:
    """Refit a cloned selected pipeline on all supplied finalized rows."""
    deployment_model = clone(model)
    deployment_model.fit(
        development_data[SELECTED_FEATURES],
        np.log1p(development_data["ClosePrice"]),
    )
    return deployment_model
