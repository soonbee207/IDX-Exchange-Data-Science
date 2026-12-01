"""Location search and privacy-safe comparable-sale helpers for Streamlit."""
from __future__ import annotations

from difflib import get_close_matches
import re

import numpy as np
import pandas as pd


CALIFORNIA_BOUNDS = {
    "latitude": (32.4, 42.1),
    "longitude": (-124.5, -114.1),
}

COMPARABLE_COLUMNS = [
    "CloseDate",
    "ClosePrice",
    "Latitude",
    "Longitude",
    "City",
    "CountyOrParish",
    "PostalCode",
    "LivingArea",
    "LotSizeSquareFeet",
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "GarageSpaces",
    "ParkingTotal",
    "YearBuilt",
    "PropertyAge",
]

NUMERIC_COMPARABLE_COLUMNS = [
    "ClosePrice",
    "Latitude",
    "Longitude",
    "LivingArea",
    "LotSizeSquareFeet",
    "BedroomsTotal",
    "BathroomsTotalInteger",
    "GarageSpaces",
    "ParkingTotal",
    "YearBuilt",
    "PropertyAge",
]


def prepare_comparable_homes(data: pd.DataFrame) -> pd.DataFrame:
    """Create an address-free local artifact for similarity exploration."""
    missing = sorted(set(COMPARABLE_COLUMNS) - set(data.columns))
    if missing:
        raise ValueError(f"Comparable data is missing columns: {missing}")

    result = data[COMPARABLE_COLUMNS].copy()
    result["CloseDate"] = pd.to_datetime(result["CloseDate"], errors="coerce")
    for column in NUMERIC_COMPARABLE_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
    for column in ["City", "CountyOrParish", "PostalCode"]:
        values = result[column].astype("string").str.strip()
        result[column] = values.astype("object").where(values.notna(), np.nan)

    valid_coordinates = (
        result["Latitude"].between(*CALIFORNIA_BOUNDS["latitude"])
        & result["Longitude"].between(*CALIFORNIA_BOUNDS["longitude"])
    )
    result = result.loc[
        valid_coordinates
        & result["ClosePrice"].gt(0)
        & result["LivingArea"].gt(0)
    ].copy()
    # Preserve neighborhood-level map usefulness without publishing parcel-level
    # coordinate precision in the dashboard artifact (about 100 m at 3 decimals).
    result[["Latitude", "Longitude"]] = result[
        ["Latitude", "Longitude"]
    ].round(3)
    return result.sort_values("CloseDate").reset_index(drop=True)


def _normalize_place_name(value: str) -> str:
    text = str(value).casefold().strip()
    text = re.sub(r"\b(california|ca|county)\b", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_like_street_address(query: str) -> bool:
    """Distinguish a street address from a standalone city or ZIP search."""
    text = str(query).strip()
    if re.fullmatch(r"\d{5}(?:-\d{4})?", text):
        return False
    return bool(re.search(r"\b\d{1,6}\s+[A-Za-z]", text))


def _location_result(rows: pd.DataFrame, label: str, match_type: str) -> dict:
    city = rows["City"].dropna().mode()
    county = rows["CountyOrParish"].dropna().mode()
    postal = rows["PostalCode"].dropna().astype(str).mode()
    return {
        "label": label,
        "latitude": float(rows["Latitude"].median()),
        "longitude": float(rows["Longitude"].median()),
        "city": None if city.empty else str(city.iloc[0]),
        "county": None if county.empty else str(county.iloc[0]),
        "postal_code": None if postal.empty else str(postal.iloc[0]),
        "match_count": int(len(rows)),
        "source": "local historical sales",
        "match_type": match_type,
    }


def resolve_local_location(query: str, comparables: pd.DataFrame) -> dict | None:
    """Resolve a California ZIP, city, or county using local sale centroids."""
    if not str(query).strip() or comparables.empty:
        return None

    zip_match = re.search(r"(?<!\d)(\d{5})(?:-\d{4})?(?!\d)", str(query))
    if zip_match:
        postal_code = zip_match.group(1)
        rows = comparables.loc[
            comparables["PostalCode"].astype("string").eq(postal_code)
        ]
        if not rows.empty:
            return _location_result(rows, f"ZIP {postal_code}", "ZIP code")

    normalized_query = _normalize_place_name(query)
    if not normalized_query:
        return None

    for column, match_type in [
        ("City", "city"),
        ("CountyOrParish", "county"),
    ]:
        labels = comparables[column].dropna().astype(str)
        normalized = labels.map(_normalize_place_name)
        exact = normalized.eq(normalized_query)
        if exact.any():
            matched_label = labels.loc[exact].mode().iloc[0]
            rows = comparables.loc[
                comparables[column].astype("string").eq(matched_label)
            ]
            return _location_result(rows, matched_label, match_type)

    label_lookup: dict[str, tuple[str, str, str]] = {}
    for column, match_type in [
        ("City", "city"),
        ("CountyOrParish", "county"),
    ]:
        for label in comparables[column].dropna().astype(str).unique():
            normalized = _normalize_place_name(label)
            label_lookup.setdefault(normalized, (column, match_type, label))
    fuzzy = get_close_matches(
        normalized_query, list(label_lookup), n=1, cutoff=0.86
    )
    if not fuzzy:
        return None
    column, match_type, label = label_lookup[fuzzy[0]]
    rows = comparables.loc[comparables[column].astype("string").eq(label)]
    return _location_result(rows, label, f"fuzzy {match_type}")


def resolve_map_click(
    latitude: float,
    longitude: float,
    comparables: pd.DataFrame,
) -> dict | None:
    """Attach local city/county/ZIP context to a clicked California coordinate."""
    if comparables.empty:
        return None
    latitude = float(latitude)
    longitude = float(longitude)
    if not (
        CALIFORNIA_BOUNDS["latitude"][0]
        <= latitude
        <= CALIFORNIA_BOUNDS["latitude"][1]
        and CALIFORNIA_BOUNDS["longitude"][0]
        <= longitude
        <= CALIFORNIA_BOUNDS["longitude"][1]
    ):
        return None

    distances = haversine_miles(
        comparables["Latitude"],
        comparables["Longitude"],
        latitude,
        longitude,
    )
    nearest_position = int(np.nanargmin(distances))
    nearest = comparables.iloc[nearest_position]
    nearest_distance = float(distances[nearest_position])
    city = None if pd.isna(nearest["City"]) else str(nearest["City"])
    county = (
        None
        if pd.isna(nearest["CountyOrParish"])
        else str(nearest["CountyOrParish"])
    )
    postal_code = (
        None if pd.isna(nearest["PostalCode"]) else str(nearest["PostalCode"])
    )
    place = city or postal_code or county or "selected California area"
    return {
        "label": f"Map point near {place}",
        "latitude": latitude,
        "longitude": longitude,
        "city": city,
        "county": county,
        "postal_code": postal_code,
        "match_count": None,
        "source": "interactive map and nearest local sale",
        "match_type": "map click",
        "nearest_reference_miles": nearest_distance,
    }


def haversine_miles(
    latitude: pd.Series | np.ndarray,
    longitude: pd.Series | np.ndarray,
    center_latitude: float,
    center_longitude: float,
) -> np.ndarray:
    """Calculate great-circle distance from one point in statute miles."""
    lat = np.radians(np.asarray(latitude, dtype=float))
    lon = np.radians(np.asarray(longitude, dtype=float))
    center_lat = np.radians(float(center_latitude))
    center_lon = np.radians(float(center_longitude))
    delta_lat = lat - center_lat
    delta_lon = lon - center_lon
    value = (
        np.sin(delta_lat / 2) ** 2
        + np.cos(center_lat) * np.cos(lat) * np.sin(delta_lon / 2) ** 2
    )
    return 3958.7613 * 2 * np.arcsin(np.sqrt(np.clip(value, 0, 1)))


def _scaled_log_difference(values: pd.Series, target: float, scale: float) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    target = max(float(target), 0.0)
    difference = np.abs(np.log1p(np.maximum(numeric, 0)) - np.log1p(target)) / scale
    return np.where(np.isfinite(difference), difference, 1.5)


def _scaled_absolute_difference(
    values: pd.Series, target: float, scale: float
) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    difference = np.abs(numeric - float(target)) / scale
    return np.where(np.isfinite(difference), difference, 1.5)


def find_similar_homes(
    comparables: pd.DataFrame,
    subject: dict,
    *,
    radius_miles: float = 25.0,
    limit: int = 15,
) -> pd.DataFrame:
    """Rank nearby historical sales by location and property similarity."""
    if radius_miles <= 0 or limit < 1 or comparables.empty:
        return comparables.iloc[0:0].copy()

    result = comparables.copy()
    result["DistanceMiles"] = haversine_miles(
        result["Latitude"],
        result["Longitude"],
        subject["Latitude"],
        subject["Longitude"],
    )
    result = result.loc[result["DistanceMiles"].le(radius_miles)].copy()
    if result.empty:
        return result

    property_distance = (
        0.30
        * _scaled_log_difference(
            result["LivingArea"], subject["LivingArea"], np.log(1.25)
        )
        + 0.08
        * _scaled_log_difference(
            result["LotSizeSquareFeet"],
            subject["LotSizeSquareFeet"],
            np.log(1.75),
        )
        + 0.15
        * _scaled_absolute_difference(
            result["BedroomsTotal"], subject["BedroomsTotal"], 2.0
        )
        + 0.15
        * _scaled_absolute_difference(
            result["BathroomsTotalInteger"],
            subject["BathroomsTotalInteger"],
            2.0,
        )
        + 0.10
        * _scaled_absolute_difference(
            result["PropertyAge"], subject["PropertyAge"], 30.0
        )
        + 0.06
        * _scaled_absolute_difference(
            result["GarageSpaces"], subject["GarageSpaces"], 2.0
        )
        + 0.04
        * _scaled_absolute_difference(
            result["ParkingTotal"], subject["ParkingTotal"], 3.0
        )
        + 0.12 * result["DistanceMiles"].to_numpy() / radius_miles
    )
    result["SimilarityScore"] = 100 * np.exp(-property_distance)
    result["PricePerSqFt"] = result["ClosePrice"] / result["LivingArea"]
    result = result.sort_values(
        ["SimilarityScore", "DistanceMiles", "CloseDate"],
        ascending=[False, True, False],
    )
    return result.head(limit).reset_index(drop=True)
