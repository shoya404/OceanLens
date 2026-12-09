from datetime import date
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from oceanlens.data import summarize_observations
from oceanlens.nlp import OceanQuery, parse_query
from oceanlens.noaa import (
    NOAADataError,
    _to_celsius,
    build_daily_url,
    fetch_noaa_observations,
    parse_netcdf_bytes,
    _longitude_mask,
)
from oceanlens.evaluation import evaluate_entities, evaluate_intents, INTENT_TEST_DATA
from oceanlens.nlp import TRAINING_DATA


def make_netcdf(units="degree_C", values=None):
    values = np.array(values if values is not None else [[
        [
            [20.0, -999.0, 99.0, 24.0],
            [20.0, -999.0, 99.0, 24.0],
            [20.0, 22.0, 99.0, 24.0],
        ]
    ]], dtype=np.float32)
    ds = xr.Dataset(
        {"sst": (("time", "zlev", "lat", "lon"), values)},
        coords={
            "time": np.array(["2024-08-01"], dtype="datetime64[ns]"),
            "zlev": [0.0],
            "lat": [-10.0, 0.0, 10.0],
            "lon": [0.0, 90.0, 180.0, 270.0],
        },
    )
    ds["sst"].attrs["units"] = units
    ds["sst"].encoding["_FillValue"] = -999.0
    with NamedTemporaryFile(suffix=".nc") as fixture:
        ds.to_netcdf(fixture.name, engine="netcdf4")
        ds.close()
        fixture.seek(0)
        return fixture.read()


class MockResponse:
    def __init__(self, content, status=200):
        self.content = content
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error


BOXES = {
    "West box": {"lat_min": -1, "lat_max": 1, "lon_min": 0, "lon_max": 90},
    "Dateline box": {"lat_min": -1, "lat_max": 1, "lon_min": 270, "lon_max": 0},
}


def test_official_daily_url_uses_noaa_v21_archive():
    assert build_daily_url(date(2024, 8, 1)).endswith("/202408/oisst-avhrr-v02r01.20240801.nc")


def test_longitude_boxes_include_180_and_handle_both_wrap_conventions():
    grid = np.array([160, 170, 180, 190, 200, 350, 0, 10, 20])
    np.testing.assert_array_equal(_longitude_mask(grid, 170, -170),
                                  [False, True, True, True, False, False, False, False, False])
    np.testing.assert_array_equal(_longitude_mask(grid, 350, 10),
                                  [False, False, False, False, False, True, True, True, False])


def test_sst_average_uses_latitude_area_weights():
    values = np.array([[[[0.0, -999, -999, -999],
                         [20.0, -999, -999, -999],
                         [-999, -999, -999, -999]]]], dtype=np.float32)
    box = {"one region": {"lat_min": -10, "lat_max": 0, "lon_min": 0, "lon_max": 0}}
    result = parse_netcdf_bytes(make_netcdf(values=values), date(2024, 8, 1), box).iloc[0]
    expected = (0.0 * np.cos(np.deg2rad(10)) + 20.0) / (np.cos(np.deg2rad(10)) + 1)
    assert result.sst_c == pytest.approx(expected)
    assert result.observations == 2


def test_netcdf_parsing_geography_fill_and_celsius():
    frame = parse_netcdf_bytes(make_netcdf(), date(2024, 8, 1), BOXES)
    west = frame.set_index("region").loc["West box"]
    dateline = frame.set_index("region").loc["Dateline box"]
    assert west.sst_c == 20.0  # -999 fill and the distant 99°C grid cell are excluded.
    assert west.observations == 1
    assert west.weighted_sum == 20.0
    assert west.weight_sum == 1.0
    assert dateline.sst_c == 22.0  # Includes longitudes 270° and 0° only.
    assert dateline.observations == 2
    assert west.source == "NOAA OISST v2.1"


def test_kelvin_conversion():
    assert _to_celsius(np.array([293.15]), "K")[0] == pytest.approx(20.0)
    assert _to_celsius(np.array([20.0]), "degree_C")[0] == 20.0


def test_mock_http_fetch_and_temporal_filter_then_summary():
    payload = make_netcdf()
    urls = []

    def http_get(url, **kwargs):
        urls.append(url)
        return MockResponse(payload)

    query = parse_query("Compare average SST near India and Australia in August 2026")
    # Keep a small fixture-friendly period and boxes while exercising the same query schema.
    query.start_date = "2024-08-01"
    query.end_date = "2024-08-01"
    query.region_bboxes = BOXES
    query.locations = list(BOXES)
    fetched = fetch_noaa_observations(query.start_date, query.end_date, query.region_bboxes, http_get=http_get)
    assert len(urls) == 1
    assert len(fetched) == 2
    result = summarize_observations(query, fetched)
    assert result["records"] == 3
    assert result["average_c"] == pytest.approx((20 + 22 * 2) / 3)
    assert result["comparison_difference_c"] == pytest.approx(2.0)
    assert result["regional_average_c"] == {"Dateline box": 22.0, "West box": 20.0}
    assert result["retrieved_at"].endswith("+00:00")
    assert len(result["source_urls"]) == 1
    assert result["source_urls"][0].endswith("20240801.nc")
    assert result["units"] == "°C"


def test_missing_observations_returns_empty_and_bad_netcdf_errors():
    values = np.full((1, 1, 3, 4), -999.0, dtype=np.float32)
    assert parse_netcdf_bytes(make_netcdf(values=values), date(2024, 8, 1), BOXES).empty
    with pytest.raises(NOAADataError, match="Could not read NOAA NetCDF"):
        parse_netcdf_bytes(b"not netcdf", date(2024, 8, 1), BOXES)


def test_http_missing_file_and_unsupported_ranges_are_errors():
    def missing(url, **kwargs):
        return MockResponse(b"", status=404)

    with pytest.raises(NOAADataError, match="incomplete"):
        fetch_noaa_observations("2024-08-01", "2024-08-01", BOXES, http_get=missing)
    with pytest.raises(NOAADataError, match="begins on 1981-09-01"):
        fetch_noaa_observations("1981-08-31", "1981-08-31", BOXES, http_get=missing)
    with pytest.raises(NOAADataError, match="limited to"):
        fetch_noaa_observations("2024-01-01", "2024-04-10", BOXES, http_get=missing)


def test_analysis_applies_structured_temporal_and_geographic_query():
    query = OceanQuery("query", "regional_comparison", locations=["West box"],
                       start_date="2024-08-01", end_date="2024-08-01", operation="compare")
    frame = pd.DataFrame([
        {"date": "2024-08-01", "region": "West box", "sst_c": 20.0,
         "daily_min_c": 18.0, "daily_max_c": 21.0, "observations": 4,
         "weighted_sum": 80.0, "weight_sum": 4.0},
        {"date": "2024-08-01", "region": "Other", "sst_c": 40.0,
         "daily_min_c": 39.0, "daily_max_c": 41.0, "observations": 4},
    ])
    result = summarize_observations(query, frame)
    assert result["records"] == 4
    assert result["average_c"] == 20.0
    assert result["minimum_c"] == 18.0
    assert result["maximum_c"] == 21.0


def test_heldout_nlp_evaluation_reports_measured_metrics_without_phrase_leakage():
    training = {text.casefold() for text, _ in TRAINING_DATA}
    assert not training.intersection(text.casefold() for text, _ in INTENT_TEST_DATA)
    intent = evaluate_intents()
    assert intent["support"] == 20
    assert set(intent["labels"]) == {"average", "maximum", "minimum", "trend", "compare"}
    assert sum(map(sum, intent["confusion_matrix"])) == intent["support"]
    assert 0 <= intent["accuracy"] <= 1
    entities = evaluate_entities()
    assert entities["examples"] == 6
    assert set(entities["by_category"]) == {"locations", "parameters", "dates"}
    assert all(0 <= score["f1"] <= 1 for score in entities["by_category"].values())
