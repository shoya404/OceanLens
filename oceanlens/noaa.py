"""NOAA NCEI OISST v2.1 daily NetCDF access and geographic normalization."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from tempfile import NamedTemporaryFile
from typing import Mapping

import numpy as np
import pandas as pd
import requests
import xarray as xr

BASE_URL = "https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr"
DATA_SOURCE = "NOAA OISST v2.1"
FIRST_AVAILABLE = date(1981, 9, 1)
MAX_FETCH_DAYS = 92  # Bounds transfer size for an interactive dashboard query.
REQUEST_TIMEOUT = (10, 60)


class NOAADataError(RuntimeError):
    """Clear failure communicating with or interpreting NOAA data."""


def build_daily_url(day: date) -> str:
    """Return the official NCEI v2.1 AVHRR daily NetCDF URL."""
    stamp = day.strftime("%Y%m%d")
    return f"{BASE_URL}/{day:%Y%m}/oisst-avhrr-v02r01.{stamp}.nc"


def _validate_period(start: date, end: date) -> list[date]:
    if start > end:
        raise NOAADataError("Start date must not be after end date.")
    if start < FIRST_AVAILABLE:
        raise NOAADataError("NOAA OISST v2.1 begins on 1981-09-01.")
    if end > date.today():
        raise NOAADataError("The requested end date is in the future; NOAA observations are not available yet.")
    number_of_days = (end - start).days + 1
    if number_of_days > MAX_FETCH_DAYS:
        raise NOAADataError(f"This interactive NOAA request is limited to {MAX_FETCH_DAYS} days; narrow the date range.")
    return [start + timedelta(days=offset) for offset in range(number_of_days)]


def _request_day(day: date, http_get=None) -> bytes:
    getter = http_get or requests.get
    url = build_daily_url(day)
    try:
        response = getter(url, timeout=REQUEST_TIMEOUT, headers={"User-Agent": "OceanLens/1.0 (NOAA OISST demo)"})
        response.raise_for_status()
    except requests.RequestException as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status == 404:
            raise NOAADataError(f"NOAA has no archived OISST file for {day.isoformat()} (HTTP 404).") from exc
        raise NOAADataError(f"Could not retrieve NOAA OISST for {day.isoformat()}: {exc}") from exc
    payload = response.content
    if not payload or not payload.startswith(b"\x89HDF"):
        raise NOAADataError(f"NOAA returned an empty or invalid NetCDF file for {day.isoformat()}.")
    return payload


def _coordinate_name(ds: xr.Dataset, candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if candidate in ds.coords or candidate in ds.dims:
            return candidate
    raise NOAADataError(f"NetCDF file is missing required coordinates: {', '.join(candidates)}")


def _to_celsius(values: np.ndarray, units: str) -> np.ndarray:
    unit = units.strip().lower().replace("°", "degree_")
    if unit in {"k", "kelvin", "degree_k", "degrees_k"}:
        return values - 273.15
    if unit in {"f", "fahrenheit", "degree_f", "degrees_f"}:
        return (values - 32.0) * (5.0 / 9.0)
    if unit in {"", "c", "degree_c", "degrees_c", "degc", "celsius", "degree_celsius"}:
        return values
    raise NOAADataError(f"Unsupported SST units in NOAA NetCDF: {units!r}")


def _longitude_mask(longitudes: np.ndarray, lon_min: float, lon_max: float) -> np.ndarray:
    """Select an inclusive longitude bbox across either longitude convention.

    Supports NOAA's 0..360 grid, negative longitudes, and antimeridian boxes
    such as 170 to -170 without accidentally selecting the opposite 340° arc.
    """
    values = np.asarray(longitudes) % 360
    if abs(lon_max - lon_min) >= 360:
        return np.ones_like(values, dtype=bool)
    start = lon_min % 360
    if lon_min <= lon_max:
        width = lon_max - lon_min
    elif lon_min >= 0 and lon_max >= 0:
        width = (360 - lon_min) + lon_max
    else:
        width = (lon_max - lon_min) % 360
    if width >= 360:
        return np.ones_like(values, dtype=bool)
    end = (start + width) % 360
    if start <= end:
        return (values >= start) & (values <= end)
    return (values >= start) | (values <= end)


def parse_netcdf_bytes(
    payload: bytes,
    day: date,
    region_bboxes: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Parse one NetCDF day into one area summary per requested bbox.

    OISST SST is already in degree_C. xarray decodes the NetCDF packing and
    fill values; non-finite and explicit missing values are removed regardless.
    """
    try:
        # netCDF4's xarray backend requires a filesystem path. The temporary
        # file is deleted immediately after parsing and is never a data cache.
        with NamedTemporaryFile(suffix=".nc") as netcdf_file:
            netcdf_file.write(payload)
            netcdf_file.flush()
            with xr.open_dataset(netcdf_file.name, engine="netcdf4") as ds:
                if "sst" not in ds:
                    raise NOAADataError("NetCDF file does not contain the expected 'sst' variable.")
                lat_name = _coordinate_name(ds, ("lat", "latitude"))
                lon_name = _coordinate_name(ds, ("lon", "longitude"))
                if "time" in ds.coords:
                    file_dates = pd.to_datetime(np.asarray(ds["time"].values).reshape(-1)).date
                    if day not in set(file_dates):
                        raise NOAADataError(f"NetCDF timestamp does not match the requested date {day.isoformat()}.")
                data = ds["sst"].squeeze(drop=True)
                for dim in tuple(data.dims):
                    if dim not in {lat_name, lon_name}:
                        if data.sizes[dim] != 1:
                            raise NOAADataError(f"Unexpected non-singleton dimension {dim!r} in OISST data.")
                        data = data.isel({dim: 0})
                lats = np.asarray(ds[lat_name].values)
                lons = np.asarray(ds[lon_name].values)
                units = str(ds["sst"].attrs.get("units", "degree_C"))
                fill_values = [ds["sst"].attrs.get("_FillValue"), ds["sst"].attrs.get("missing_value")]
                rows = []
                for region, box in region_bboxes.items():
                    lat_mask = (lats >= box["lat_min"]) & (lats <= box["lat_max"])
                    lon_mask = _longitude_mask(lons, box["lon_min"], box["lon_max"])
                    if not lat_mask.any() or not lon_mask.any():
                        raise NOAADataError(f"Bounding box for {region} falls outside the NetCDF grid.")
                    subset = data.where(
                        xr.DataArray(lat_mask, dims=(lat_name,), coords={lat_name: ds[lat_name]})
                        & xr.DataArray(lon_mask, dims=(lon_name,), coords={lon_name: ds[lon_name]}),
                        drop=True,
                    )
                    subset = subset.transpose(lat_name, lon_name)
                    values = np.array(subset.values, dtype=float, copy=True)
                    for fill in fill_values:
                        if fill is not None:
                            values[values == float(fill)] = np.nan
                    # OISST uses -999 as its packed NetCDF missing sentinel.
                    values[values <= -100.0] = np.nan
                    values = _to_celsius(values, units)
                    valid = np.isfinite(values)
                    values = values[valid]
                    if values.size:
                        latitudes = np.asarray(subset[lat_name].values, dtype=float)
                        cell_weights = np.broadcast_to(np.cos(np.deg2rad(latitudes))[:, None], valid.shape)[valid]
                        rows.append({"date": pd.Timestamp(day), "region": region,
                                     "sst_c": float(np.average(values, weights=cell_weights)),
                                     "weighted_sum": float(np.dot(values, cell_weights)),
                                     "weight_sum": float(cell_weights.sum()),
                                     "daily_min_c": float(values.min()),
                                     "daily_max_c": float(values.max()), "observations": int(values.size),
                                     "source": DATA_SOURCE})
                return pd.DataFrame(rows, columns=["date", "region", "sst_c", "daily_min_c",
                                                   "daily_max_c", "observations", "weighted_sum",
                                                   "weight_sum", "source"])
    except NOAADataError:
        raise
    except Exception as exc:
        raise NOAADataError(f"Could not read NOAA NetCDF for {day.isoformat()}: {exc}") from exc


def fetch_noaa_observations(
    start_date: str | date,
    end_date: str | date,
    region_bboxes: Mapping[str, Mapping[str, float]],
    *,
    http_get=None,
) -> pd.DataFrame:
    """Fetch and normalize every requested daily file, failing atomically.

    The dashboard caches only a successful returned DataFrame. Any missing day,
    network error, or corrupt NetCDF raises NOAADataError and cannot be cached
    as a successful partial result.
    """
    start = date.fromisoformat(start_date) if isinstance(start_date, str) else start_date
    end = date.fromisoformat(end_date) if isinstance(end_date, str) else end_date
    days = _validate_period(start, end)
    if not region_bboxes:
        raise NOAADataError("Choose at least one supported geographic region.")
    pieces = []
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        future_to_day = {pool.submit(_request_day, day, http_get): day for day in days}
        for future in as_completed(future_to_day):
            day = future_to_day[future]
            try:
                pieces.append(parse_netcdf_bytes(future.result(), day, region_bboxes))
            except NOAADataError as exc:
                failures.append(str(exc))
    if failures:
        preview = "; ".join(failures[:3])
        extra = f" (+{len(failures) - 3} more errors)" if len(failures) > 3 else ""
        raise NOAADataError(f"NOAA retrieval was incomplete ({len(failures)} of {len(days)} dates failed): {preview}{extra}")
    nonempty = [piece for piece in pieces if not piece.empty]
    if not nonempty:
        raise NOAADataError("NOAA returned no valid ocean SST observations for the selected regions and dates.")
    result = pd.concat(nonempty, ignore_index=True).sort_values(["date", "region"]).reset_index(drop=True)
    expected = {(pd.Timestamp(day), region) for day in days for region in region_bboxes}
    present = set(zip(result["date"], result["region"]))
    missing = expected - present
    if missing:
        sample = ", ".join(f"{region} on {day:%Y-%m-%d}" for day, region in sorted(missing)[:3])
        raise NOAADataError(f"NOAA retrieval had empty regional dates ({len(missing)} of {len(expected)} pairs); missing {sample}.")
    if result.empty or not np.isfinite(result["sst_c"].to_numpy()).all():
        raise NOAADataError("NOAA data contained no usable SST values after missing-value filtering.")
    retrieved_at = pd.Timestamp.now(tz="UTC").isoformat()
    result["retrieved_at"] = retrieved_at
    result["source_url"] = result["date"].dt.date.map(build_daily_url)
    result["units"] = "°C"
    return result
