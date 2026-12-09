from datetime import date

import pytest

from oceanlens.data import load_data, summarize
from oceanlens.nlp import OceanQuery, normalize_dates, parse_query


def test_intent_entities_and_dates():
    q = parse_query("Compare average SST in the Pacific and Atlantic in 2024")
    assert q.intent == "compare"
    assert q.operation == "compare"
    assert q.locations == ["Pacific Ocean", "Atlantic Ocean"]
    assert (q.start_date, q.end_date) == ("2024-01-01", "2024-12-31")
    assert q.to_dict()["parameter"] == "sea_surface_temperature"


def test_relative_date_anchor():
    assert normalize_dates("last year", date(2024, 12, 1)) == ("2023-01-01", "2023-12-31")
    assert normalize_dates("over the last 5 years", date(2024, 12, 1)) == ("2019-12-01", "2024-12-01")
    assert normalize_dates("from May through July 2024", date(2024, 12, 1)) == ("2024-05-01", "2024-07-31")
    assert normalize_dates("between 2021 and 2022", date(2024, 12, 1)) == ("2021-01-01", "2022-12-31")
    assert normalize_dates("August 1-15, 2026", date(2024, 12, 1)) == ("2026-08-01", "2026-08-15")
    with pytest.raises(ValueError, match="Invalid calendar date"):
        normalize_dates("2024-02-30", date(2024, 12, 1))


def test_india_australia_month_query_has_regions_and_bbox():
    q = parse_query("Compare average sea surface temperatures near India and Australia during August 2026")
    assert q.intent == "regional_comparison"
    assert q.operation == "compare"
    assert q.locations == ["India", "Australia"]
    assert (q.start_date, q.end_date) == ("2026-08-01", "2026-08-31")
    assert q.region_bboxes["India"]["lat_min"] == 6.5
    assert q.region_bboxes["Australia"]["lon_max"] == 153.7
    assert q.geography_method == "approximate_bbox"
    assert q.to_dict()["parameter"] == "sea_surface_temperature"


def test_query_validation_and_empty_input():
    with pytest.raises(ValueError):
        parse_query("  ")
    with pytest.raises(ValueError):
        OceanQuery("bad", "average", start_date="2024-12-31", end_date="2024-01-01").validate()
    with pytest.raises(ValueError, match="don't recognize"):
        parse_query("What was SST near Atlantis?")
    with pytest.raises(ValueError, match="don't recognize"):
        parse_query("What was SST in Atlantis in 2024?")
    with pytest.raises(ValueError, match="supports sea surface temperature"):
        parse_query("What was the ocean salinity near India in 2024?")


def test_analysis_returns_calculated_result():
    q = parse_query("What was the maximum SST in the Pacific in 2024?")
    out = summarize(q, load_data())
    assert out["records"] == 12
    assert out["maximum_c"] == out["data"].sst_c.max()
    assert out["region"] == "Pacific Ocean"


def test_out_of_range_is_explained():
    q = parse_query("Average SST in the Pacific in 2010")
    out = summarize(q, load_data())
    assert out["empty"] is True
