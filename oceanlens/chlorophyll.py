"""NASA Aqua MODIS Level-3 monthly chlorophyll-a via NOAA ERDDAP."""
from __future__ import annotations

from datetime import date
from calendar import monthrange
import time
from urllib.parse import quote

import pandas as pd
import requests

from oceanlens.remote_data import is_netcdf_payload, summarize_netcdf

DATA_SOURCE = "NASA Aqua MODIS Level-3 mapped chlorophyll-a (R2022 science quality)"
SOURCE_URL = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chlamday_R2022SQ"
PRODUCT_URL = "https://oceandata.sci.gsfc.nasa.gov/l3/"
FIRST_AVAILABLE = date(2002, 7, 16)
REQUEST_TIMEOUT = (10, 90)
MAX_RETRIES = 3  # retries after the initial attempt
MAX_MONTHS = 120


class ChlorophyllDataError(RuntimeError):
    """Chlorophyll-a data is unavailable or invalid."""


def build_subset_url(start: date, end: date, box: dict[str, float]) -> str:
    """Build a coordinate constrained NetCDF subset URL (coordinates are centers)."""
    # This ERDDAP dataset stores latitude in descending order and longitude
    # from -180..180. Longitude segments are split before building this URL.
    west, east = box["lon_min"], box["lon_max"]
    if west > east or east > 180 or west < -180 or abs(east - west) >= 360:
        west, east = -180.0, 180.0
    constraint = (f"chlor_a[({start.isoformat()}T00:00:00Z):1:({end.isoformat()}T23:59:59Z)]"
                  f"[({box['lat_max']}):1:({box['lat_min']})][({west}):1:({east})]")
    return f"{SOURCE_URL}.nc?{quote(constraint, safe='[]():,.-') }"


def _longitude_segments(box: dict[str, float]) -> list[tuple[float, float]]:
    west, east = box["lon_min"], box["lon_max"]
    if abs(east - west) >= 360:
        return [(-180, 180)]
    start = west % 360
    width = (east - west) if west <= east else (east - west) % 360
    if width < 0:
        width %= 360
    end = start + width
    chunks = [(start, min(end, 360))]
    if end > 360:
        chunks.append((0, end - 360))
    segments = []
    for low, high in chunks:
        if low < 180:
            segments.append((low, min(high, 180)))
        if high > 180:
            segments.append((max(low, 180) - 360, high - 360))
    return [(lo, hi) for lo, hi in segments if hi >= lo]


def fetch_chlorophyll_observations(start_date: str | date, end_date: str | date,
                                   region_bboxes: dict[str, dict[str, float]], *, http_get=None,
                                   sleep_fn=None) -> pd.DataFrame:
    start = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    end = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
    if start > end:
        raise ChlorophyllDataError("Start date must not be after end date.")
    if (start.year, start.month) < (FIRST_AVAILABLE.year, FIRST_AVAILABLE.month):
        raise ChlorophyllDataError("NASA Aqua MODIS monthly chlorophyll-a begins in July 2002.")
    if end > date.today():
        raise ChlorophyllDataError("The requested end date is in the future.")
    month_count = (end.year - start.year) * 12 + end.month - start.month + 1
    if month_count > MAX_MONTHS:
        raise ChlorophyllDataError(f"Chlorophyll requests are limited to {MAX_MONTHS} monthly composites.")
    if not region_bboxes:
        raise ChlorophyllDataError("Choose at least one supported geographic region.")
    getter = http_get or requests.get
    sleeper = sleep_fn or time.sleep
    months = pd.period_range(start=start.strftime("%Y-%m"), end=end.strftime("%Y-%m"), freq="M")
    pieces = []
    for region, box in region_bboxes.items():
        frames = []
        for west, east in _longitude_segments(box):
            segment = {**box, "lon_min": west, "lon_max": east}
            for month in months:
                month_start = month.start_time.date()
                month_end = month.end_time.date()
                url = build_subset_url(month_start, month_end, segment)
                payload = None
                for attempt in range(MAX_RETRIES + 1):
                    try:
                        response = getter(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": "OceanLens/1.0"})
                        response.raise_for_status()
                        if not is_netcdf_payload(response.content):
                            raise ValueError("ERDDAP returned an empty or invalid NetCDF response")
                        payload = response.content
                        break
                    except Exception as exc:
                        status = getattr(getattr(exc, "response", None), "status_code", None)
                        if status == 404:
                            raise ChlorophyllDataError(
                                f"NASA MODIS has no monthly chlorophyll-a composite for {month} ({region}; HTTP 404)."
                            ) from exc
                        if attempt == MAX_RETRIES:
                            raise ChlorophyllDataError(
                                f"Could not retrieve NASA MODIS chlorophyll-a for {region}, {month}, "
                                f"after {MAX_RETRIES} retries: {exc}"
                            ) from exc
                        sleeper(2 ** attempt)
                try:
                    frame = summarize_netcdf(payload, "chlor_a", None, {region: segment},
                                             source=DATA_SOURCE, units="mg m⁻³")
                except Exception as exc:
                    raise ChlorophyllDataError(f"Could not parse NASA MODIS chlorophyll-a for {region}, {month}: {exc}") from exc
                # The source timestamp labels the center of a monthly composite.
                # Keep the original timestamp, but select by month overlap with
                # the user's requested date interval, not exact day comparison.
                frame = frame[frame.date.dt.to_period("M") == month]
                if frame.empty:
                    raise ChlorophyllDataError(f"NASA MODIS returned no valid chlorophyll-a cells for {region}, {month}.")
                frame["source_url"] = url
                frames.append(frame)
        frame = pd.concat(frames, ignore_index=True)
        if not frame.empty:
            frame = frame.groupby(["date", "region"], as_index=False).agg(
                weighted_sum=("weighted_sum", "sum"), weight_sum=("weight_sum", "sum"),
                daily_min=("daily_min", "min"), daily_max=("daily_max", "max"),
                observations=("observations", "sum"), source=("source", "first"), units=("units", "first"),
                source_url=("source_url", lambda values: "; ".join(sorted(set(values)))))
            frame["value"] = frame.weighted_sum / frame.weight_sum
        if frame.empty:
            raise ChlorophyllDataError(f"No chlorophyll-a observations are available for {region} in that period.")
        pieces.append(frame)
    result = pd.concat(pieces, ignore_index=True).sort_values(["date", "region"]).reset_index(drop=True)
    coverage = result.groupby("region")["date"].apply(lambda values: set(values))
    if len(coverage) > 1 and any(value != coverage.iloc[0] for value in coverage.iloc[1:]):
        raise ChlorophyllDataError("NASA MODIS returned mismatched monthly coverage for the selected regions; comparison was stopped.")
    result["retrieved_at"] = pd.Timestamp.now(tz="UTC").isoformat()
    return result
