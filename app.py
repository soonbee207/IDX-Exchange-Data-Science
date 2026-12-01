"""Interactive Streamlit interface for the California sale-price model."""
from __future__ import annotations

import json
from pathlib import Path
import re

import folium
import joblib
import numpy as np
import pandas as pd
import pydeck as pdk
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.dashboard_location import (
    find_similar_homes,
    looks_like_street_address,
    resolve_local_location,
    resolve_map_click,
)
from src.evaluation_model import (
    SELECTED_FEATURES,
    load_districts,
    predict_dollars,
    prepare_inference_row,
)

REPO_ROOT = Path(__file__).resolve().parent
MODEL_PATH = REPO_ROOT / "artifacts" / "house_price_model.joblib"
METADATA_PATH = REPO_ROOT / "artifacts" / "house_price_model_metadata.json"
COMPARABLES_PATH = REPO_ROOT / "artifacts" / "comparable_homes.joblib"
DISTRICT_PATH = (
    REPO_ROOT
    / "data"
    / "external"
    / "ca_school_district_areas_2024_25.geojson"
)
CALIFORNIA_VIEWBOX = "-124.5,42.1,-114.1,32.4"
MAP_STYLE = "https://basemaps.cartocdn.com/gl/positron-gl-style/style.json"

st.set_page_config(
    page_title="California Home Price Explorer",
    page_icon="🏠",
    layout="wide",
)


@st.cache_resource
def load_assets():
    """Load the local fitted pipeline, metadata, districts, and comparables."""
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    districts = load_districts(DISTRICT_PATH)
    comparables = joblib.load(COMPARABLES_PATH)
    return model, metadata, districts, comparables


@st.cache_data(ttl=86_400, show_spinner=False)
def geocode_california_location(query: str) -> dict | None:
    """Resolve a California address with one cached OpenStreetMap request."""
    response = requests.get(
        "https://nominatim.openstreetmap.org/search",
        params={
            "q": f"{query}, California",
            "format": "jsonv2",
            "limit": 3,
            "countrycodes": "us",
            "viewbox": CALIFORNIA_VIEWBOX,
            "bounded": 1,
            "addressdetails": 1,
        },
        headers={
            "User-Agent": (
                "IDX-Exchange-Data-Science-California-Home-Explorer/1.0"
            )
        },
        timeout=8,
    )
    response.raise_for_status()
    for result in response.json():
        latitude = float(result["lat"])
        longitude = float(result["lon"])
        if not (32.4 <= latitude <= 42.1 and -124.5 <= longitude <= -114.1):
            continue
        address = result.get("address", {})
        city = next(
            (
                address.get(key)
                for key in ["city", "town", "village", "municipality"]
                if address.get(key)
            ),
            None,
        )
        county = re.sub(r"\s+County$", "", address.get("county", "")) or None
        postal_match = re.search(r"\d{5}", address.get("postcode", ""))
        return {
            "label": result.get("display_name", query),
            "latitude": latitude,
            "longitude": longitude,
            "city": city,
            "county": county,
            "postal_code": postal_match.group(0) if postal_match else None,
            "match_count": None,
            "source": "OpenStreetMap Nominatim",
            "match_type": result.get("type", "address"),
        }
    return None


def numeric_default(metadata: dict, name: str, fallback: float) -> float:
    value = metadata.get("numeric_defaults", {}).get(name, fallback)
    return fallback if not np.isfinite(value) else float(value)


def choice_values(metadata: dict, name: str, fallback: list[str]) -> list[str]:
    values = metadata.get("choices", {}).get(name, [])
    clean = [str(value) for value in values if str(value).strip()]
    return clean or fallback


def options_with_current(options: list[str], current: str) -> list[str]:
    return list(dict.fromkeys([str(current), *options]))


def yes_no_unknown(label: str, *, key: str, default: str = "No") -> float:
    labels = {"Yes": "✅ Yes", "No": "✖ No", "Unknown": "❔ Not sure"}
    options = list(labels.values())
    selected = st.radio(
        label,
        options,
        index=options.index(labels[default]),
        key=key,
        horizontal=True,
    )
    return {
        "✅ Yes": 1.0,
        "✖ No": 0.0,
        "❔ Not sure": np.nan,
    }[selected]


def set_location_state(location: dict) -> None:
    st.session_state["location_latitude"] = float(location["latitude"])
    st.session_state["location_longitude"] = float(location["longitude"])
    for state_key, result_key in [
        ("location_city", "city"),
        ("location_county", "county"),
        ("location_postal", "postal_code"),
    ]:
        if location.get(result_key):
            st.session_state[state_key] = str(location[result_key])
    st.session_state["location_match"] = location
    st.session_state.pop("prediction_result", None)


def location_picker_map(latitude: float, longitude: float) -> folium.Map:
    """Create a map whose background can be clicked to select any CA point."""
    location_map = folium.Map(
        location=[float(latitude), float(longitude)],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.Marker(
        [float(latitude), float(longitude)],
        tooltip="Current selected location",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(location_map)
    folium.Circle(
        [float(latitude), float(longitude)],
        radius=800,
        color="#d9291c",
        fill=True,
        fill_opacity=0.10,
        tooltip="Selected area",
    ).add_to(location_map)
    return location_map


def point_map(
    latitude: float,
    longitude: float,
    *,
    comparables: pd.DataFrame | None = None,
    radius_miles: float = 25,
) -> pdk.Deck:
    """Build an interactive subject/comparable map without exposing addresses."""
    points = []
    if comparables is not None and not comparables.empty:
        prices = comparables["ClosePrice"].to_numpy(dtype=float)
        low, high = np.nanpercentile(prices, [10, 90])
        spread = max(high - low, 1.0)
        for row in comparables.itertuples():
            intensity = float(np.clip((row.ClosePrice - low) / spread, 0, 1))
            city = "Unknown city" if pd.isna(row.City) else str(row.City)
            postal_code = "" if pd.isna(row.PostalCode) else str(row.PostalCode)
            points.append(
                {
                    "Latitude": float(row.Latitude),
                    "Longitude": float(row.Longitude),
                    "Color": [
                        int(36 + 190 * intensity),
                        int(145 - 75 * intensity),
                        int(235 - 120 * intensity),
                        205,
                    ],
                    "Radius": 170,
                    "Title": f"Historical sale · {row.SimilarityScore:.0f}% match",
                    "Details": (
                        f"{city}, {postal_code} | "
                        f"${row.ClosePrice:,.0f} | {row.LivingArea:,.0f} sq ft | "
                        f"{row.DistanceMiles:.1f} mi away"
                    ),
                }
            )
    points.append(
        {
            "Latitude": float(latitude),
            "Longitude": float(longitude),
            "Color": [218, 41, 28, 255],
            "Radius": 260,
            "Title": "Your selected location",
            "Details": f"{latitude:.5f}, {longitude:.5f}",
        }
    )
    layer = pdk.Layer(
        "ScatterplotLayer",
        pd.DataFrame(points),
        get_position="[Longitude, Latitude]",
        get_fill_color="Color",
        get_radius="Radius",
        radius_min_pixels=7,
        radius_max_pixels=18,
        pickable=True,
        auto_highlight=True,
    )
    zoom = float(np.clip(12.5 - np.log2(max(radius_miles, 2) / 3), 7.0, 12.5))
    return pdk.Deck(
        map_style=MAP_STYLE,
        initial_view_state=pdk.ViewState(
            latitude=float(latitude),
            longitude=float(longitude),
            zoom=zoom,
            pitch=0,
        ),
        layers=[layer],
        tooltip={"html": "<b>{Title}</b><br>{Details}"},
    )


st.title("California Home Price Explorer")
st.caption(
    "Estimate a sale price, locate the property on a map, and compare it with "
    "similar historical California sales."
)

required_assets = [MODEL_PATH, METADATA_PATH, DISTRICT_PATH, COMPARABLES_PATH]
missing_assets = [path for path in required_assets if not path.exists()]
if missing_assets:
    st.error(
        "The local dashboard assets are not ready. Run all cells in "
        "`notebooks/06_evaluation.ipynb` first. Missing: "
        + ", ".join(str(path.relative_to(REPO_ROOT)) for path in missing_assets)
    )
    st.stop()

model, metadata, districts, comparable_homes = load_assets()
trained_through = metadata.get("trained_through", "the latest finalized month")
st.caption(
    f"Model trained through {trained_through} · "
    f"{len(comparable_homes):,} address-free historical sales available locally"
)

location_defaults = {
    "location_latitude": numeric_default(metadata, "Latitude", 34.05),
    "location_longitude": numeric_default(metadata, "Longitude", -118.25),
    "location_city": choice_values(metadata, "City", ["Los Angeles"])[0],
    "location_county": choice_values(
        metadata, "CountyOrParish", ["Los Angeles"]
    )[0],
    "location_postal": choice_values(metadata, "PostalCode", ["90001"])[0],
}
for key, value in location_defaults.items():
    st.session_state.setdefault(key, value)

st.subheader("Find a California location")
search_left, search_right = st.columns([5, 1])
with search_left:
    location_query = st.text_input(
        "Address, city, county, or ZIP code",
        placeholder="Examples: 92612 · Irvine · 1 Dr Carlton B Goodlett Pl, San Francisco",
        label_visibility="collapsed",
    )
with search_right:
    search_location = st.button(
        "Find location", type="primary", use_container_width=True
    )

if search_location:
    if not location_query.strip():
        st.warning("Enter a California address, city, county, or ZIP code.")
    else:
        location = None
        if not looks_like_street_address(location_query):
            location = resolve_local_location(location_query, comparable_homes)
        if location is None:
            try:
                with st.spinner("Looking up the address…"):
                    location = geocode_california_location(location_query.strip())
            except requests.RequestException as error:
                st.warning(f"Online address lookup is unavailable: {error}")
        if location is None:
            st.warning("No California location matched that search.")
        else:
            set_location_state(location)

location_match = st.session_state.get("location_match")
if location_match:
    source_detail = location_match["source"]
    if location_match.get("match_count"):
        source_detail += f" · {location_match['match_count']:,} reference sales"
    st.success(f"Located **{location_match['label']}** using {source_detail}.")
st.caption(
    "City/county/ZIP searches use the local address-free sale file. Street-address "
    "searches are sent to OpenStreetMap Nominatim only when you click Find location; "
    "the query is not written to the model artifacts."
)

with st.expander("🗺️ Click the map to choose a location", expanded=True):
    st.caption(
        "Click anywhere inside California. The coordinates and nearest local "
        "city, county, and ZIP context will be filled automatically."
    )
    map_event = st_folium(
        location_picker_map(
            st.session_state["location_latitude"],
            st.session_state["location_longitude"],
        ),
        key="location_picker_map",
        height=420,
        use_container_width=True,
        returned_objects=["last_clicked"],
    )
    clicked = map_event.get("last_clicked") if map_event else None
    if clicked:
        clicked_key = (round(clicked["lat"], 6), round(clicked["lng"], 6))
        if clicked_key != st.session_state.get("processed_map_click"):
            clicked_location = resolve_map_click(
                clicked["lat"], clicked["lng"], comparable_homes
            )
            if clicked_location:
                st.session_state["processed_map_click"] = clicked_key
                set_location_state(clicked_location)
                st.rerun()

st.divider()
with st.form("home_features"):
    st.subheader("🏠 Tell us about the home")
    st.caption(
        "Start with the five essentials. Optional details are grouped below so "
        "you only open what you need."
    )
    essential_left, essential_middle, essential_right = st.columns(3)
    with essential_left:
        living_area = st.number_input(
            "📐 Living area (sq ft)", min_value=100.0, max_value=50_000.0,
            value=numeric_default(metadata, "LivingArea", 1_800.0), step=50.0,
        )
        lot_size = st.number_input(
            "🌳 Lot size (sq ft)", min_value=0.0, max_value=10_000_000.0,
            value=numeric_default(metadata, "LotSizeSquareFeet", 7_000.0), step=100.0,
        )
    with essential_middle:
        bedrooms = st.number_input(
            "🛏️ Bedrooms", min_value=0, max_value=30,
            value=int(round(numeric_default(metadata, "BedroomsTotal", 3))), step=1,
        )
        bathrooms = st.number_input(
            "🛁 Bathrooms", min_value=0, max_value=30,
            value=int(round(numeric_default(metadata, "BathroomsTotalInteger", 2))), step=1,
        )
    with essential_right:
        year_built = st.number_input(
            "🗓️ Year built", min_value=1800, max_value=2026,
            value=int(round(numeric_default(metadata, "YearBuilt", 1980))), step=1,
        )
        st.info(
            f"📍 {st.session_state['location_city']}, "
            f"{st.session_state['location_county']} · "
            f"ZIP {st.session_state['location_postal']}"
        )

    with st.expander("🚗 Parking and interior", expanded=False):
        parking_left, parking_middle, parking_right = st.columns(3)
        with parking_left:
            garage_spaces = st.number_input(
                "Garage spaces", min_value=0, max_value=20,
                value=int(round(numeric_default(metadata, "GarageSpaces", 2))), step=1,
            )
        with parking_middle:
            parking_total = st.number_input(
                "Total parking spaces", min_value=0, max_value=50,
                value=int(round(numeric_default(metadata, "ParkingTotal", 2))), step=1,
            )
        with parking_right:
            flooring = st.selectbox(
                "Flooring", choice_values(metadata, "Flooring", ["Unknown"]),
            )

    with st.expander("✨ Amenities", expanded=False):
        amenity_left, amenity_middle = st.columns(2)
        with amenity_left:
            attached_garage = yes_no_unknown(
                "🚘 Attached garage", key="attached_garage", default="Yes"
            )
            fireplace = yes_no_unknown(
                "🔥 Fireplace", key="fireplace"
            )
            new_construction = yes_no_unknown(
                "🏗️ New construction", key="new_construction"
            )
        with amenity_middle:
            private_pool = yes_no_unknown(
                "🏊 Private pool", key="private_pool"
            )
            view = yes_no_unknown("🌄 View", key="view")

    with st.expander("🏘️ Homeowners association", expanded=False):
        hoa_left, hoa_middle, hoa_right = st.columns(3)
        with hoa_left:
            association = yes_no_unknown(
                "HOA present", key="association"
            )
        with hoa_middle:
            association_fee = st.number_input(
                "HOA fee", min_value=0.0, max_value=100_000.0,
                value=max(0.0, numeric_default(metadata, "AssociationFee", 0.0)),
                step=25.0,
            )
        with hoa_right:
            fee_frequency = st.selectbox(
                "Fee frequency",
                choice_values(metadata, "AssociationFeeFrequency", ["Monthly"]),
            )

    with st.expander("📍 Location details · filled automatically", expanded=False):
        location_left, location_right = st.columns(2)
        with location_left:
            city = st.selectbox(
                "City",
                options_with_current(
                    choice_values(metadata, "City", ["Los Angeles"]),
                    st.session_state["location_city"],
                ),
                key="location_city",
                accept_new_options=True,
            )
            county = st.selectbox(
                "County",
                options_with_current(
                    choice_values(metadata, "CountyOrParish", ["Los Angeles"]),
                    st.session_state["location_county"],
                ),
                key="location_county",
                accept_new_options=True,
            )
            postal_code = st.selectbox(
                "ZIP code",
                options_with_current(
                    choice_values(metadata, "PostalCode", ["90001"]),
                    st.session_state["location_postal"],
                ),
                key="location_postal",
                accept_new_options=True,
            )
        with location_right:
            latitude = st.number_input(
                "Latitude", min_value=32.4, max_value=42.1,
                format="%.6f", key="location_latitude",
            )
            longitude = st.number_input(
                "Longitude", min_value=-124.5, max_value=-114.1,
                format="%.6f", key="location_longitude",
            )
            st.caption("Search or map click fills these automatically.")

    submitted = st.form_submit_button(
        "✨ Estimate price and find similar homes",
        type="primary",
        use_container_width=True,
    )

if submitted:
    raw_values = {
        "LivingArea": living_area,
        "LotSizeSquareFeet": lot_size,
        "BedroomsTotal": bedrooms,
        "BathroomsTotalInteger": bathrooms,
        "GarageSpaces": garage_spaces,
        "ParkingTotal": parking_total,
        "YearBuilt": year_built,
        "Latitude": latitude,
        "Longitude": longitude,
        "AttachedGarageYN": attached_garage,
        "FireplaceYN": fireplace,
        "NewConstructionYN": new_construction,
        "PoolPrivateYN": private_pool,
        "ViewYN": view,
        "City": city,
        "CountyOrParish": county,
        "PostalCode": postal_code,
        "AssociationYN": association,
        "AssociationFee": association_fee,
        "AssociationFeeFrequency": fee_frequency,
        "Flooring": flooring,
    }
    inference_row = prepare_inference_row(
        raw_values,
        districts,
        valuation_year=int(metadata.get("valuation_year", 2026)),
    )
    prediction = float(predict_dollars(model, inference_row)[0])
    st.session_state["prediction_result"] = {
        "prediction": prediction,
        "raw_values": raw_values,
        "inference": inference_row.iloc[0].to_dict(),
    }

prediction_result = st.session_state.get("prediction_result")
if prediction_result:
    prediction = float(prediction_result["prediction"])
    raw_values = prediction_result["raw_values"]
    inference = prediction_result["inference"]
    reference_metrics = (
        metadata.get("final_test_metrics")
        or metadata.get("validation_metrics", {})
    )
    reference_month = metadata.get(
        "final_test_month", metadata.get("validation_month", "validation")
    )
    mape = float(reference_metrics.get("mape_pct", 0.0))
    mdape = float(reference_metrics.get("mdape_pct", 0.0))
    uncertainty = metadata.get("uncertainty", {})
    lower_multiplier = float(
        uncertainty.get("lower_multiplier", max(0.0, 1 - mdape / 100))
    )
    upper_multiplier = float(
        uncertainty.get("upper_multiplier", 1 + mdape / 100)
    )
    p95_error = float(
        uncertainty.get("p95_absolute_percentage_error_pct", 0.0)
    )
    lower_95 = max(0.0, prediction * lower_multiplier)
    upper_95 = prediction * upper_multiplier

    st.divider()
    estimate_tab, comparable_tab, model_tab = st.tabs(
        ["💰 Estimate", "🏘️ Similar historical homes", "📊 Model details"]
    )
    with estimate_tab:
        estimate_one, estimate_two, estimate_three, estimate_four = st.columns(4)
        estimate_one.metric("Estimated sale price", f"${prediction:,.0f}")
        estimate_two.metric(
            "Empirical 95% price range",
            f"${lower_95:,.0f} – ${upper_95:,.0f}",
        )
        estimate_three.metric("Typical error · median", f"{mdape:.2f}%")
        estimate_four.metric("Average error · mean", f"{mape:.2f}%")
        st.info(
            f"The 95% range uses the 2.5th and 97.5th percentiles of the "
            f"{reference_month} holdout log-error distribution. "
            + (
                f"The 95th-percentile absolute error was {p95_error:.2f}%. "
                if p95_error > 0
                else ""
            )
            + "These are historical error statistics; the true error for an "
            "individual home is unknown until it sells."
        )
        detail_left, detail_middle, detail_right = st.columns(3)
        detail_left.metric("Elementary district", inference["ElementaryDistrict"])
        detail_middle.metric("High district", inference["HighDistrict"])
        detail_right.metric("Bed/bath ratio", f"{inference['BedBathRatio']:.2f}")

    with comparable_tab:
        control_left, control_right = st.columns(2)
        with control_left:
            radius_miles = st.slider(
                "Search radius", 2, 100, 25, 1, format="%d miles"
            )
        with control_right:
            comparable_count = st.slider("Number of homes", 5, 30, 15, 1)

        subject = {
            **raw_values,
            "PropertyAge": max(
                int(metadata.get("valuation_year", 2026)) - raw_values["YearBuilt"],
                0,
            ),
        }
        similar_homes = find_similar_homes(
            comparable_homes,
            subject,
            radius_miles=radius_miles,
            limit=comparable_count,
        )
        if similar_homes.empty:
            st.warning(
                "No comparable historical sales were found inside this radius. "
                "Increase the search radius."
            )
        else:
            median_price = float(similar_homes["ClosePrice"].median())
            median_ppsf = float(similar_homes["PricePerSqFt"].median())
            summary_one, summary_two, summary_three, summary_four = st.columns(4)
            summary_one.metric("Comparable homes", f"{len(similar_homes)}")
            summary_two.metric(
                "Median sale price",
                f"${median_price:,.0f}",
                delta=f"${median_price - prediction:,.0f} vs estimate",
            )
            summary_three.metric("Median price / sq ft", f"${median_ppsf:,.0f}")
            summary_four.metric(
                "Nearest comparable",
                f"{similar_homes['DistanceMiles'].min():.1f} mi",
            )
            st.pydeck_chart(
                point_map(
                    raw_values["Latitude"],
                    raw_values["Longitude"],
                    comparables=similar_homes,
                    radius_miles=radius_miles,
                ),
                width="stretch",
                height=520,
            )
            st.caption(
                "Red = selected location · Blue-to-orange = lower-to-higher "
                "historical sale price. Comparable locations are approximate; "
                "hover over a point for details."
            )

            table = similar_homes[
                [
                    "CloseDate", "City", "PostalCode", "ClosePrice",
                    "LivingArea", "BedroomsTotal", "BathroomsTotalInteger",
                    "DistanceMiles", "SimilarityScore", "PricePerSqFt",
                ]
            ].copy()
            table["CloseDate"] = table["CloseDate"].dt.strftime("%Y-%m-%d")
            table.columns = [
                "Sold", "City", "ZIP", "Sale price", "Living area",
                "Beds", "Baths", "Distance", "Match", "Price / sq ft",
            ]
            st.dataframe(
                table,
                hide_index=True,
                width="stretch",
                column_config={
                    "Sale price": st.column_config.NumberColumn(format="$%d"),
                    "Living area": st.column_config.NumberColumn(format="%d sq ft"),
                    "Distance": st.column_config.NumberColumn(format="%.1f mi"),
                    "Match": st.column_config.ProgressColumn(
                        min_value=0, max_value=100, format="%.0f%%"
                    ),
                    "Price / sq ft": st.column_config.NumberColumn(format="$%.0f"),
                },
            )
            st.caption(
                "These are historical closed sales selected by distance and property "
                "similarity—not active listings, appraisals, or guaranteed comparables."
            )

    with model_tab:
        st.write(
            {
                "Model": metadata.get("model_name", "Tuned XGBoost"),
                "Training period": (
                    f"{metadata.get('trained_from')} through "
                    f"{metadata.get('trained_through')}"
                ),
                "Feature count": len(SELECTED_FEATURES),
                "XGBoost parameters": metadata.get("model_parameters", {}),
            }
        )
        model_comparison = metadata.get("model_comparison", [])
        if model_comparison:
            st.dataframe(model_comparison, hide_index=True, width="stretch")

st.divider()
st.caption(
    "For analytical use only. Estimates and comparable sales are based on "
    "historical MLS data and are not appraisals, offers, or guarantees of market value."
)
