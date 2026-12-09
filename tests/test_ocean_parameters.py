from datetime import date
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import pytest
import requests
import xarray as xr

from oceanlens.chlorophyll import (ChlorophyllDataError, _longitude_segments,
                                   build_subset_url, fetch_chlorophyll_observations)
from oceanlens.chlorophyll_archive import (DATA_SOURCE as CHL_SOURCE, HistoricalChlorophyllError,
                                           filter_chlorophyll_archive, load_chlorophyll_archive,
                                           write_chlorophyll_archive)
from oceanlens.data import summarize_observations
from oceanlens.nlp import parse_query
from oceanlens.salinity import (SalinityDataError, build_daily_url,
                                fetch_salinity_observations)
from oceanlens.sources import fetch_parameter_observations


def make_grid_netcdf(variable, values, dates=None):
    coords = {"lat": [0.0, 10.0], "lon": [0.0, 90.0, 180.0, 270.0]}
    dims = ["lat", "lon"]
    if dates is not None:
        coords["time"] = np.asarray(dates, dtype="datetime64[ns]")
        dims = ["time", "lat", "lon"]
    ds = xr.Dataset({variable: (dims, np.asarray(values, dtype=np.float32))}, coords=coords)
    ds[variable].encoding["_FillValue"] = -999.0
    with NamedTemporaryFile(suffix=".nc") as fixture:
        ds.to_netcdf(fixture.name, engine="netcdf4")
        fixture.seek(0)
        return fixture.read()


class MockResponse:
    def __init__(self, content, status=200):
        self.content, self.status_code = content, status

    def raise_for_status(self):
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self
            raise error


def test_parameter_extraction_and_query_json_for_chlorophyll_and_salinity():
    chl = parse_query("Compare average chlorophyll-a around India and Australia in August 2024")
    salt = parse_query("Show mean sea surface salinity near India in August 2024")
    assert chl.parameter == "chlorophyll_a"
    assert chl.region_bboxes.keys() == {"India", "Australia"}
    assert salt.parameter == "sea_water_salinity"
    assert salt.to_dict()["parameter"] == "sea_water_salinity"
    with pytest.raises(ValueError, match="one parameter"):
        parse_query("Compare SST and salinity near India in 2024")


def test_chlorophyll_erddap_subset_parsing_summary_and_longitude_segments():
    payload = make_grid_netcdf("chlor_a", [[[1.0, 2.0, -999, -999], [3.0, 4.0, -999, -999]]], ["2024-08-16"])
    box = {"lat_min": -1, "lat_max": 11, "lon_min": 0, "lon_max": 90}
    seen = []

    def get(url, **kwargs):
        seen.append(url)
        return MockResponse(payload)

    result = fetch_chlorophyll_observations("2024-08-01", "2024-08-31", {"Fixture": box}, http_get=get)
    assert len(seen) == 1 and "chlor_a" in seen[0] and ".nc?" in seen[0]
    row = result.iloc[0]
    assert row.value == pytest.approx(2.4923457)
    assert row.observations == 4
    assert row.units == "mg m⁻³"
    assert row.date == pd.Timestamp("2024-08-16")
    assert _longitude_segments({"lon_min": 120, "lon_max": 290}) == [(120, 180), (-180, -70)]
    assert "erdMH1chlamday_R2022SQ" in build_subset_url(date(2024, 8, 1), date(2024, 8, 31), box)
    with pytest.raises(ChlorophyllDataError, match="Could not retrieve"):
        fetch_chlorophyll_observations("2024-08-01", "2024-08-31", {"Fixture": box},
                                       http_get=lambda *_a, **_k: MockResponse(b"", status=503),
                                       sleep_fn=lambda _: None)


@pytest.mark.parametrize("question,stat_key", [
    ("What was average chlorophyll-a around India from August through October 2024", "average"),
    ("Show chlorophyll-a trend around India from August through October 2024", "trend_per_year"),
])
def test_chlorophyll_average_and_trend_share_monthly_retrieval(question, stat_key):
    query = parse_query(question)
    assert query.parameter == "chlorophyll_a"
    assert (query.start_date, query.end_date) == ("2024-08-01", "2024-10-31")
    # Composite timestamps are mid-month; these partial-day bounds still select
    # the intersecting August/September/October monthly composites.
    query.start_date, query.end_date = "2024-08-20", "2024-10-10"
    box = {"lat_min": -1, "lat_max": 11, "lon_min": 0, "lon_max": 90}
    payloads = {
        "2024-08-01": make_grid_netcdf("chlor_a", [[[1, 2, -999, -999], [3, 4, -999, -999]]], ["2024-08-16"]),
        "2024-09-01": make_grid_netcdf("chlor_a", [[[2, 3, -999, -999], [4, 5, -999, -999]]], ["2024-09-16"]),
        "2024-10-01": make_grid_netcdf("chlor_a", [[[3, 4, -999, -999], [5, 6, -999, -999]]], ["2024-10-16"]),
    }
    requested_urls = []

    def get(url, **kwargs):
        requested_urls.append(url)
        for month_start, payload in payloads.items():
            if month_start in url:
                return MockResponse(payload)
        raise AssertionError(f"Unexpected monthly ERDDAP URL: {url}")

    observations = fetch_chlorophyll_observations(query.start_date, query.end_date,
                                                 {"India": box}, http_get=get, sleep_fn=lambda _: None)
    result = summarize_observations(query, observations)
    assert len(requested_urls) == 3
    assert len(result["daily"]) == 3
    assert result[stat_key] > 0
    assert result["units"] == "mg m⁻³"


def test_chlorophyll_retries_transient_erddap_failure_three_times():
    box = {"lat_min": -1, "lat_max": 11, "lon_min": 0, "lon_max": 90}
    payload = make_grid_netcdf("chlor_a", [[[1, 2, -999, -999], [3, 4, -999, -999]]], ["2024-08-16"])
    calls, waits, timeouts = [], [], []

    def flaky_get(url, *, timeout, **kwargs):
        calls.append(url)
        timeouts.append(timeout)
        if len(calls) < 4:
            raise requests.Timeout("temporary timeout")
        return MockResponse(payload)

    result = fetch_chlorophyll_observations("2024-08-01", "2024-08-31", {"India": box},
                                            http_get=flaky_get, sleep_fn=waits.append)
    assert len(result) == 1
    assert len(calls) == 4  # one initial request plus three retries
    assert waits == [1, 2, 4]
    assert all(timeout == (10, 90) for timeout in timeouts)


def test_salinity_daily_fetch_missing_data_and_url_pattern():
    payload = make_grid_netcdf("sss", [[[34.0, 35.0, -999, -999], [36.0, 37.0, -999, -999]]], ["2024-08-01"])
    box = {"lat_min": -1, "lat_max": 11, "lon_min": 0, "lon_max": 90}
    result = fetch_salinity_observations("2024-08-01", "2024-08-01", {"Fixture": box}, http_get=lambda *_a, **_k: MockResponse(payload))
    assert build_daily_url(date(2024, 8, 1)).endswith("SP_D2024214_Map_SATSSS_data_1day.nc")
    assert result.iloc[0].value == pytest.approx(35.4923457)
    assert result.iloc[0].observations == 4
    assert result.iloc[0].units == "1e-3"

    empty = make_grid_netcdf("sss", [[[-999.0] * 4, [-999.0] * 4]], ["2024-08-01"])
    with pytest.raises(SalinityDataError, match="incomplete"):
        fetch_salinity_observations("2024-08-01", "2024-08-01", {"Fixture": box}, http_get=lambda *_a, **_k: MockResponse(empty))


def test_nlp_to_parameter_retrieval_and_analysis():
    query = parse_query("Compare average salinity near India and Australia in August 2024")
    query.start_date = query.end_date = "2024-08-01"
    boxes = {
        "India": {"lat_min": -1, "lat_max": 1, "lon_min": 0, "lon_max": 90},
        "Australia": {"lat_min": 9, "lat_max": 11, "lon_min": 0, "lon_max": 90},
    }
    query.region_bboxes = boxes
    payload = make_grid_netcdf("sss", [[[34.0, 35.0, -999, -999], [36.0, 37.0, -999, -999]]], ["2024-08-01"])
    observations = fetch_parameter_observations(query.parameter, query.start_date, query.end_date, boxes,
                                                http_get=lambda *_a, **_k: MockResponse(payload))
    result = summarize_observations(query, observations)
    assert result["average"] == pytest.approx(35.4923457)
    assert set(result["regional_average_c"]) == {"India", "Australia"}
    assert result["comparison_difference"] == pytest.approx(2.0)
    assert result["units"] == "1e-3"


def make_local_chlorophyll_archive(path):
    rows = []
    for month, base in [(1, 1.0), (2, 2.0), (3, 3.0), (4, 4.0)]:
        for region, offset in [("India", 0.0), ("Australia", 10.0)]:
            value = base + offset
            rows.append({"date": pd.Timestamp(2024, month, 16), "region": region,
                         "value": value, "weighted_sum": value * 4, "weight_sum": 4.0,
                         "daily_min": value - 0.5, "daily_max": value + 0.5,
                         "observations": 4, "source": CHL_SOURCE,
                         "source_url": "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chlamday_R2022SQ",
                         "units": "mg m⁻³"})
    return write_chlorophyll_archive(pd.DataFrame(rows), path)


@pytest.mark.parametrize("question,expected", [
    ("What was average chlorophyll-a around India in 2024", 2.5),
    ("Compare chlorophyll-a between India and Australia in 2024", 10.0),
    ("What was minimum chlorophyll-a around India in 2024", 0.5),
    ("What was maximum chlorophyll-a around India in 2024", 4.5),
])
def test_offline_historical_chlorophyll_operations(question, expected, tmp_path, monkeypatch):
    archive = make_local_chlorophyll_archive(tmp_path / "historical_chl.nc")
    query = parse_query(question)
    query.start_date, query.end_date = "2024-01-01", "2024-04-30"
    # Prove the query dispatcher uses the local archive, with no network path.
    def forbidden_network(*_args, **_kwargs):
        raise AssertionError("offline chlorophyll analysis attempted network access")
    monkeypatch.setattr("requests.get", forbidden_network)
    locations = query.region_bboxes or {"India": {}, "Australia": {}}
    observations = fetch_parameter_observations(
        "chlorophyll_a", query.start_date, query.end_date, locations, archive_path=archive
    )
    result = summarize_observations(query, observations)
    if query.operation == "compare":
        assert result["comparison_difference"] == pytest.approx(expected)
        assert result["regional_average_c"]["Australia"] - result["regional_average_c"]["India"] == pytest.approx(expected)
    elif query.operation == "minimum":
        assert result["minimum"] == pytest.approx(expected)
    elif query.operation == "maximum":
        assert result["maximum"] == pytest.approx(expected)
    else:
        assert result["average"] == pytest.approx(expected)
    assert result["units"] == "mg m⁻³"
    assert result["source"] == CHL_SOURCE
    assert len(result["source_urls"]) == 1


def test_offline_chlorophyll_trend_and_unavailable_coverage(tmp_path):
    archive = make_local_chlorophyll_archive(tmp_path / "historical_chl.nc")
    query = parse_query("Show chlorophyll-a trend around India from January through April 2024")
    observations = filter_chlorophyll_archive(query.start_date, query.end_date, ["India"], path=archive)
    result = summarize_observations(query, observations)
    assert result["trend_per_year"] == pytest.approx(11.782258, rel=0.001)
    assert len(result["daily"]) == 4
    frame, metadata = load_chlorophyll_archive(archive)
    assert set(frame.region) == {"India", "Australia"}
    assert metadata["coverage_start"] == "2024-01-16"
    assert metadata["coverage_end"] == "2024-04-16"
    with pytest.raises(HistoricalChlorophyllError, match="coverage is 2024-01 through 2024-04"):
        filter_chlorophyll_archive("2025-01-01", "2025-01-31", ["India"], path=archive)


def test_missing_local_chlorophyll_archive_is_explicit_and_never_fetches_online(tmp_path):
    with pytest.raises(HistoricalChlorophyllError, match="not installed"):
        load_chlorophyll_archive(tmp_path / "missing.nc")
