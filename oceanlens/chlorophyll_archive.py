"""Offline access to a prepared NASA Aqua MODIS chlorophyll-a archive."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

DATA_SOURCE = "NASA Aqua MODIS Level-3 mapped chlorophyll-a (R2022 science quality)"
UNITS = "mg m⁻³"
ARCHIVE_PATH = Path(__file__).parent / "data" / "chlorophyll_historical.nc"
REQUIRED_COLUMNS = {
    "date", "region", "value", "weighted_sum", "weight_sum", "daily_min", "daily_max",
    "observations", "source", "source_url", "units",
}


class HistoricalChlorophyllError(RuntimeError):
    """The local chlorophyll archive is missing or cannot answer the query."""


def write_chlorophyll_archive(frame: pd.DataFrame, path: str | Path = ARCHIVE_PATH,
                              *, source_url: str = "") -> Path:
    """Persist actual normalized regional composites as a compact NetCDF file."""
    missing = REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise HistoricalChlorophyllError(f"Cannot write archive; missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise HistoricalChlorophyllError("Cannot write an empty chlorophyll archive.")
    stored = frame.copy().reset_index(drop=True)
    stored["date"] = pd.to_datetime(stored["date"])
    stored["region"] = stored["region"].astype(str)
    stored["source"] = stored["source"].astype(str)
    stored["source_url"] = stored["source_url"].astype(str)
    stored["units"] = stored["units"].astype(str)
    if set(stored["units"]) != {UNITS}:
        raise HistoricalChlorophyllError(f"Expected chlorophyll units {UNITS!r} in the local archive.")
    statistics = stored[["value", "daily_min", "daily_max"]].to_numpy(dtype=float)
    if not np.isfinite(statistics).all() or (statistics < 0.001).any() or (statistics > 100).any():
        raise HistoricalChlorophyllError("Cannot write missing or out-of-range chlorophyll statistics to the archive.")
    if (stored["observations"] <= 0).any() or (stored["weight_sum"] <= 0).any():
        raise HistoricalChlorophyllError("Cannot write chlorophyll composites without valid grid cells.")
    dataset = xr.Dataset(
        {
            "date": ("observation", stored["date"].to_numpy(dtype="datetime64[ns]")),
            "region": ("observation", stored["region"].to_numpy(dtype=str)),
            "chlor_a": ("observation", stored["value"].to_numpy(dtype=float)),
            "weighted_sum": ("observation", stored["weighted_sum"].to_numpy(dtype=float)),
            "weight_sum": ("observation", stored["weight_sum"].to_numpy(dtype=float)),
            "minimum": ("observation", stored["daily_min"].to_numpy(dtype=float)),
            "maximum": ("observation", stored["daily_max"].to_numpy(dtype=float)),
            "valid_cells": ("observation", stored["observations"].to_numpy(dtype=np.int64)),
            "source": ("observation", stored["source"].to_numpy(dtype=str)),
            "source_url": ("observation", stored["source_url"].to_numpy(dtype=str)),
            "units": ("observation", stored["units"].to_numpy(dtype=str)),
        },
        attrs={
            "title": "Historical NASA Aqua MODIS Level-3 chlorophyll-a regional summaries",
            "dataset_version": "R2022 science quality",
            "source": DATA_SOURCE,
            "source_url": source_url or ";".join(sorted(set(stored.source_url))),
            "units": UNITS,
            "temporal_resolution": "monthly composites; source timestamp is composite center",
            "geographic_filter": "approximate India and Australia bounding boxes",
            "coverage_start": stored.date.min().date().isoformat(),
            "coverage_end": stored.date.max().date().isoformat(),
        },
    )
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataset.to_netcdf(output, engine="netcdf4")
    except Exception as exc:
        raise HistoricalChlorophyllError(f"Could not write NetCDF archive {output}: {exc}") from exc
    finally:
        dataset.close()
    return output


def load_chlorophyll_archive(path: str | Path = ARCHIVE_PATH) -> tuple[pd.DataFrame, dict[str, str]]:
    """Read the packaged historical archive without making network requests."""
    archive = Path(path)
    if not archive.is_file():
        raise HistoricalChlorophyllError(
            f"Historical chlorophyll data is not installed. Expected local NetCDF archive: {archive}. "
            "Run scripts/prepare_chlorophyll_archive.py when network access is available."
        )
    try:
        with xr.open_dataset(archive, engine="netcdf4") as dataset:
            required_vars = {"date", "region", "chlor_a", "weighted_sum", "weight_sum", "minimum", "maximum", "valid_cells", "source", "source_url", "units"}
            missing = required_vars - set(dataset.variables)
            if missing:
                raise HistoricalChlorophyllError(f"Local archive is missing variables: {', '.join(sorted(missing))}")
            if dataset.attrs.get("dataset_version") != "R2022 science quality":
                raise HistoricalChlorophyllError("The local file is not the NASA MODIS R2022 science-quality archive.")
            frame = dataset.to_dataframe().reset_index(drop=True).rename(columns={
                "chlor_a": "value", "minimum": "daily_min", "maximum": "daily_max", "valid_cells": "observations",
            })
            metadata = {key: str(value) for key, value in dataset.attrs.items()}
    except HistoricalChlorophyllError:
        raise
    except Exception as exc:
        raise HistoricalChlorophyllError(f"Could not read local chlorophyll NetCDF archive: {exc}") from exc
    if frame.empty:
        raise HistoricalChlorophyllError("The local chlorophyll NetCDF archive contains no composites.")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["units"] = frame["units"].astype(str)
    frame["source"] = frame["source"].astype(str)
    frame["source_url"] = frame["source_url"].astype(str)
    valid = (
        np.isfinite(frame[["value", "weighted_sum", "weight_sum", "daily_min", "daily_max"]].to_numpy(dtype=float)).all(axis=1)
        & (frame["observations"].astype(float) > 0)
        & (frame["weight_sum"].astype(float) > 0)
        & (frame["units"] == UNITS)
        & frame["value"].between(0.001, 100)
        & frame["daily_min"].between(0.001, 100)
        & frame["daily_max"].between(0.001, 100)
    )
    frame = frame.loc[valid].copy()
    if frame.empty:
        raise HistoricalChlorophyllError("The local chlorophyll archive contains no valid mg m⁻³ composites.")
    return frame, metadata


def filter_chlorophyll_archive(start_date, end_date, locations=None, *, path: str | Path = ARCHIVE_PATH) -> pd.DataFrame:
    """Select local monthly composites by region and intersecting calendar months."""
    frame, _ = load_chlorophyll_archive(path)
    start = pd.Timestamp(start_date) if start_date else frame.date.min()
    end = pd.Timestamp(end_date) if end_date else frame.date.max()
    if start > end:
        raise HistoricalChlorophyllError("Start date must not be after end date.")
    start_period, end_period = start.to_period("M"), end.to_period("M")
    available_regions = set(frame.region)
    chosen_regions = list(locations) if locations else sorted(available_regions)
    unknown = set(chosen_regions) - available_regions
    if unknown:
        raise HistoricalChlorophyllError(f"The local archive has no data for: {', '.join(sorted(unknown))}.")
    selected = frame[
        frame.region.isin(chosen_regions)
        & (frame.date.dt.to_period("M") >= start_period)
        & (frame.date.dt.to_period("M") <= end_period)
    ].copy()
    if selected.empty:
        coverage = f"{frame.date.min():%Y-%m} through {frame.date.max():%Y-%m}"
        raise HistoricalChlorophyllError(
            f"Historical chlorophyll data is unavailable for {', '.join(chosen_regions)} "
            f"during {start:%Y-%m} through {end:%Y-%m}. Local archive coverage is {coverage}."
        )
    selected = selected.sort_values(["date", "region"]).reset_index(drop=True)
    dates_by_region = selected.groupby("region").date.apply(lambda values: set(values))
    if len(dates_by_region) > 1 and any(dates != dates_by_region.iloc[0] for dates in dates_by_region.iloc[1:]):
        raise HistoricalChlorophyllError("Local archive region coverage differs; regional comparison was stopped.")
    return selected
