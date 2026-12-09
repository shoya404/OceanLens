"""Shared helpers for gridded satellite NetCDF products."""
from __future__ import annotations

from tempfile import NamedTemporaryFile
from datetime import date
from typing import Mapping

import numpy as np
import pandas as pd
import xarray as xr

from oceanlens.noaa import _longitude_mask


def is_netcdf_payload(payload: bytes) -> bool:
    """Accept NetCDF-3 classic and NetCDF-4/HDF5 responses."""
    return payload.startswith((b"CDF\x01", b"CDF\x02", b"CDF\x05", b"\x89HDF"))


def summarize_netcdf(payload: bytes, variable: str, expected_date: date | None,
                     bboxes: Mapping[str, Mapping[str, float]], *, source: str,
                     units: str, date_column: str = "date") -> pd.DataFrame:
    """Filter a NetCDF grid to boxes/dates and return weighted regional means."""
    try:
        with NamedTemporaryFile(suffix=".nc") as handle:
            handle.write(payload)
            handle.flush()
            with xr.open_dataset(handle.name, engine="netcdf4") as ds:
                if variable not in ds:
                    raise ValueError(f"missing expected variable {variable!r}")
                lat_name = next((name for name in ("lat", "latitude") if name in ds.coords or name in ds.dims), None)
                lon_name = next((name for name in ("lon", "longitude") if name in ds.coords or name in ds.dims), None)
                if not lat_name or not lon_name:
                    raise ValueError("missing latitude/longitude coordinates")
                field = ds[variable]
                time_name = next((name for name in ("time", "date") if name in field.dims or name in ds.coords), None)
                dates = [expected_date] if expected_date else []
                if time_name and time_name in field.dims:
                    dates = [pd.Timestamp(v).date() for v in np.asarray(ds[time_name].values).reshape(-1)]
                    if expected_date and expected_date not in dates:
                        raise ValueError(f"NetCDF does not include requested date {expected_date}")
                if not dates:
                    dates = [date.today()]
                latitudes, longitudes = np.asarray(ds[lat_name].values), np.asarray(ds[lon_name].values)
                rows = []
                for region, box in bboxes.items():
                    lat_mask = (latitudes >= box["lat_min"]) & (latitudes <= box["lat_max"])
                    lon_mask = _longitude_mask(longitudes, box["lon_min"], box["lon_max"])
                    if not lat_mask.any() or not lon_mask.any():
                        continue
                    for time_index, sample_date in enumerate(dates):
                        current = field.isel({time_name: time_index}) if time_name and time_name in field.dims else field
                        for dim in tuple(current.dims):
                            if dim not in {lat_name, lon_name}:
                                if current.sizes[dim] != 1:
                                    raise ValueError(f"unexpected non-singleton dimension {dim!r}")
                                current = current.isel({dim: 0})
                        current = current.transpose(lat_name, lon_name)
                        values = np.asarray(current.values, dtype=float)
                        values = values[np.ix_(lat_mask, lon_mask)]
                        for key in ("_FillValue", "missing_value"):
                            fill = ds[variable].attrs.get(key)
                            if fill is not None:
                                values[values == float(fill)] = np.nan
                        values[~np.isfinite(values)] = np.nan
                        valid = np.isfinite(values)
                        if not valid.any():
                            continue
                        weights = np.broadcast_to(np.cos(np.deg2rad(latitudes[lat_mask]))[:, None], values.shape)[valid]
                        actual = values[valid]
                        rows.append({date_column: pd.Timestamp(sample_date), "region": region,
                                     "value": float(np.average(actual, weights=weights)),
                                     "weighted_sum": float(np.dot(actual, weights)), "weight_sum": float(weights.sum()),
                                     "daily_min": float(actual.min()), "daily_max": float(actual.max()),
                                     "observations": int(actual.size), "source": source, "units": units})
                return pd.DataFrame(rows, columns=["date", "region", "value", "weighted_sum", "weight_sum",
                                                   "daily_min", "daily_max", "observations", "source", "units"])
    except Exception as exc:
        raise ValueError(f"Could not parse {source} NetCDF: {exc}") from exc
