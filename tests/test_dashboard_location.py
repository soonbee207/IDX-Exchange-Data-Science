import pandas as pd

from src.dashboard_location import (
    find_similar_homes,
    looks_like_street_address,
    prepare_comparable_homes,
    resolve_map_click,
    resolve_local_location,
)


def comparable_frame():
    return pd.DataFrame(
        {
            "CloseDate": ["2026-01-01", "2026-02-01", "2026-03-01"],
            "ClosePrice": [800_000, 820_000, 1_600_000],
            "Latitude": [33.6846, 33.6900, 34.0522],
            "Longitude": [-117.8265, -117.8300, -118.2437],
            "City": ["Irvine", "Irvine", "Los Angeles"],
            "CountyOrParish": ["Orange", "Orange", "Los Angeles"],
            "PostalCode": ["92612", "92612", "90012"],
            "LivingArea": [1_800, 1_850, 3_500],
            "LotSizeSquareFeet": [5_000, 5_200, 12_000],
            "BedroomsTotal": [3, 3, 5],
            "BathroomsTotalInteger": [2, 2, 4],
            "GarageSpaces": [2, 2, 3],
            "ParkingTotal": [2, 2, 4],
            "YearBuilt": [1990, 1992, 2010],
            "PropertyAge": [36, 34, 16],
        }
    )


def test_resolve_local_location_by_zip_and_city():
    comparables = prepare_comparable_homes(comparable_frame())

    zip_result = resolve_local_location("92612", comparables)
    city_result = resolve_local_location("Irvine, California", comparables)

    assert zip_result["postal_code"] == "92612"
    assert zip_result["match_count"] == 2
    assert city_result["city"] == "Irvine"


def test_street_address_with_zip_uses_address_lookup_path():
    assert looks_like_street_address("1 Main St, Irvine, CA 92612")
    assert not looks_like_street_address("92612")
    assert not looks_like_street_address("Irvine")


def test_map_click_uses_clicked_coordinates_and_nearest_local_context():
    comparables = prepare_comparable_homes(comparable_frame())

    result = resolve_map_click(33.6800, -117.8200, comparables)

    assert result["latitude"] == 33.6800
    assert result["longitude"] == -117.8200
    assert result["city"] == "Irvine"
    assert result["postal_code"] == "92612"


def test_similar_homes_rank_matching_property_first():
    comparables = prepare_comparable_homes(comparable_frame())
    subject = {
        "Latitude": 33.6846,
        "Longitude": -117.8265,
        "LivingArea": 1_800,
        "LotSizeSquareFeet": 5_000,
        "BedroomsTotal": 3,
        "BathroomsTotalInteger": 2,
        "PropertyAge": 36,
        "GarageSpaces": 2,
        "ParkingTotal": 2,
    }

    result = find_similar_homes(comparables, subject, radius_miles=50, limit=3)

    assert result.iloc[0]["ClosePrice"] == 800_000
    assert result.iloc[0]["SimilarityScore"] > result.iloc[1]["SimilarityScore"]
    assert result["DistanceMiles"].max() <= 50
