"""NOAA CoastWatch SMAP Level-3 daily sea-surface salinity access."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from typing import Mapping

import pandas as pd
import requests

from oceanlens.noaa import MAX_FETCH_DAYS
from oceanlens.remote_data import is_netcdf_payload, summarize_netcdf

DATA_SOURCE = "NOAA CoastWatch SMAP sea-surface salinity V5.0 NRT"
PRODUCT_URL = "https://oceanwatch.noaa.gov/cwn/products/sea-surface-salinity-near-real-time-smap.html"
BASE_URL = "https://www.star.nesdis.noaa.gov/data/socd1/coastwatch/products/smap/nc"
FIRST_AVAILABLE = date(2015, 4, 1)
REQUEST_TIMEOUT = (10, 60)


class SalinityDataError(RuntimeError):
    """Salinity data is unavailable or invalid."""


def build_daily_url(day: date) -> str:
    return f"{BASE_URL}/SP_D{day:%Y}{day.timetuple().tm_yday:03d}_Map_SATSSS_data_1day.nc"


def _fetch_day(day: date, bboxes: Mapping[str, Mapping[str, float]], http_get=None) -> pd.DataFrame:
    getter = http_get or requests.get
    url = build_daily_url(day)
    try:
        response = getter(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": "OceanLens/1.0"})
        response.raise_for_status()
        if not is_netcdf_payload(response.content):
            raise SalinityDataError(f"NOAA returned an invalid NetCDF file for {day}.")
        frame = summarize_netcdf(response.content, "sss", day, bboxes,
                                 source=DATA_SOURCE, units="1e-3")
        if frame.empty:
            raise SalinityDataError(f"NOAA returned no valid salinity cells for {day}.")
        frame["source_url"] = url
        return frame
    except SalinityDataError:
        raise
    except Exception as exc:
        raise SalinityDataError(f"Could not retrieve NOAA SMAP salinity for {day}: {exc}") from exc


def fetch_salinity_observations(start_date: str | date, end_date: str | date,
                                region_bboxes: dict[str, dict[str, float]], *, http_get=None) -> pd.DataFrame:
    start = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    end = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
    if start > end:
        raise SalinityDataError("Start date must not be after end date.")
    if start < FIRST_AVAILABLE:
        raise SalinityDataError("NOAA SMAP daily salinity begins on 2015-04-01.")
    if end > date.today():
        raise SalinityDataError("The requested end date is in the future.")
    count = (end - start).days + 1
    if count > MAX_FETCH_DAYS:
        raise SalinityDataError(f"This interactive salinity request is limited to {MAX_FETCH_DAYS} days.")
    if not region_bboxes:
        raise SalinityDataError("Choose at least one supported geographic region.")
    days = [start + timedelta(days=n) for n in range(count)]
    frames, errors = [], []
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = {pool.submit(_fetch_day, day, region_bboxes, http_get): day for day in days}
        for future in as_completed(futures):
            try:
                frames.append(future.result())
            except SalinityDataError as exc:
                errors.append(str(exc))
    if errors:
        raise SalinityDataError(f"NOAA salinity retrieval was incomplete ({len(errors)} of {count} dates failed): {'; '.join(errors[:3])}")
    result = pd.concat(frames, ignore_index=True).sort_values(["date", "region"]).reset_index(drop=True)
    expected = {(pd.Timestamp(day), region) for day in days for region in region_bboxes}
    found = set(zip(result.date, result.region))
    if expected - found:
        raise SalinityDataError("NOAA salinity retrieval omitted one or more region-days.")
    result["retrieved_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return result
