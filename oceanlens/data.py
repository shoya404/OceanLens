"""Synthetic sample SST data and query execution."""
from __future__ import annotations
from pathlib import Path
from datetime import date
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent / "data" / "sample_sst.csv"
DATA_NOTICE = "Synthetic demonstration data; not live or historical scientific observations."
SAMPLE_REFERENCE_DATE = date(2024, 12, 1)

def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH, parse_dates=["date"])

def filter_data(df: pd.DataFrame, locations=None, start_date=None, end_date=None) -> pd.DataFrame:
    out = df.copy()
    if locations:
        out = out[out["region"].isin(locations)]
    if start_date:
        out = out[out.date >= pd.Timestamp(start_date)]
    if end_date:
        out = out[out.date <= pd.Timestamp(end_date)]
    return out

def summarize(query, df: pd.DataFrame | None = None) -> dict:
    df = load_data() if df is None else df
    view = filter_data(df, query.locations, query.start_date, query.end_date)
    if view.empty:
        return {"empty": True, "message": "No sample records match the selected region and dates.", "data": view}
    op = query.operation
    if op == "maximum":
        value = float(view.sst_c.max()); row = view.loc[view.sst_c.idxmax()]
        stats = {"maximum_c": value, "date": row.date.strftime("%Y-%m-%d"), "region": row.region}
    elif op == "minimum":
        value = float(view.sst_c.min()); row = view.loc[view.sst_c.idxmin()]
        stats = {"minimum_c": value, "date": row.date.strftime("%Y-%m-%d"), "region": row.region}
    elif op == "trend":
        monthly = view.groupby("date", as_index=False).sst_c.mean()
        slope = float(np.polyfit(np.arange(len(monthly)), monthly.sst_c, 1)[0] * 12) if len(monthly) > 1 else 0.0
        stats = {"average_c": float(view.sst_c.mean()), "trend_c_per_year": slope}
    else:
        stats = {"average_c": float(view.sst_c.mean())}
    regional = view.groupby("region", as_index=False).sst_c.mean().sort_values("sst_c", ascending=False)
    stats["records"] = int(len(view))
    stats["regional_average_c"] = {r.region: float(r.sst_c) for r in regional.itertuples()}
    stats["data"] = view
    stats["empty"] = False
    return stats

def summarize_observations(query, df: pd.DataFrame) -> dict:
    """Analyze normalized NOAA area observations without fetching data.

    NOAA inputs have one row per day and region, with a spatial mean plus the
    valid grid-cell count and daily spatial minimum/maximum. Weighted means
    therefore reflect the underlying valid grid-cell observations.
    """
    if df.empty:
        return {"empty": True, "message": "NOAA returned no valid observations for this region and period.", "data": df}
    working = df.copy()
    working["date"] = pd.to_datetime(working["date"])
    if query.locations:
        working = working[working["region"].isin(query.locations)]
    if query.start_date:
        working = working[working.date >= pd.Timestamp(query.start_date)]
    if query.end_date:
        working = working[working.date <= pd.Timestamp(query.end_date)]
    if working.empty:
        return {"empty": True, "message": "No NOAA observations match the selected region and dates.", "data": working}
    observation_counts = working["observations"].astype(float) if "observations" in working else pd.Series(1.0, index=working.index)
    weights = working["weight_sum"].astype(float) if "weight_sum" in working else observation_counts
    weighted_totals = working["weighted_sum"].astype(float) if "weighted_sum" in working else working["sst_c"].astype(float) * weights
    average = float(weighted_totals.sum() / weights.sum())
    minimum = float(working["daily_min_c"].min()) if "daily_min_c" in working else float(working["sst_c"].min())
    maximum = float(working["daily_max_c"].max()) if "daily_max_c" in working else float(working["sst_c"].max())
    regional = {}
    for region, group in working.groupby("region"):
        group_weights = group["weight_sum"].astype(float) if "weight_sum" in group else (group["observations"].astype(float) if "observations" in group else np.ones(len(group)))
        group_totals = group["weighted_sum"].astype(float) if "weighted_sum" in group else group["sst_c"].astype(float) * group_weights
        regional[region] = float(group_totals.sum() / group_weights.sum())
    daily = working.groupby(["date", "region"], as_index=False).agg(sst_c=("sst_c", "mean"))
    result = {"empty": False, "average_c": average, "minimum_c": minimum, "maximum_c": maximum,
              "records": int(observation_counts.sum()), "regional_average_c": regional,
              "comparison_difference_c": (max(regional.values()) - min(regional.values())) if len(regional) > 1 else None,
              "data": working, "daily": daily, "source": "NOAA OISST v2.1",
              "units": "°C", "start_date": working.date.min().date().isoformat(),
              "end_date": working.date.max().date().isoformat(),
              "regions": list(regional)}
    if "retrieved_at" in working:
        result["retrieved_at"] = str(working["retrieved_at"].iloc[0])
    if "source_url" in working:
        result["source_urls"] = sorted(working["source_url"].unique().tolist())
    if query.operation == "maximum":
        max_row = working.loc[working.get("daily_max_c", working["sst_c"]).idxmax()]
        result.update(maximum_c=maximum, region=max_row.region, date=max_row.date.strftime("%Y-%m-%d"))
    elif query.operation == "minimum":
        min_row = working.loc[working.get("daily_min_c", working["sst_c"]).idxmin()]
        result.update(minimum_c=minimum, region=min_row.region, date=min_row.date.strftime("%Y-%m-%d"))
    elif query.operation == "trend":
        means = daily.groupby("date", as_index=False).sst_c.mean()
        slope = float(np.polyfit(np.arange(len(means)), means.sst_c, 1)[0] * 365.25) if len(means) > 1 else 0.0
        result["trend_c_per_year"] = slope
    return result

def make_sample_csv(path: Path = DATA_PATH) -> None:
    """Create reproducible monthly illustrative values with seasonal variation."""
    dates = pd.date_range("2018-01-01", "2024-12-01", freq="MS")
    baselines = {"Pacific Ocean": 24.0, "Atlantic Ocean": 22.0, "Indian Ocean": 26.0, "Arctic Ocean": -1.0, "Southern Ocean": 3.0}
    rows = []
    for region_i, (region, base) in enumerate(baselines.items()):
        for i, dt in enumerate(dates):
            seasonal = 2.2 * np.sin(2 * np.pi * (dt.month - 1) / 12 + region_i * 0.4)
            trend = 0.018 * (dt.year - 2018)
            variation = 0.28 * np.sin(i * 1.71 + region_i)
            rows.append({"date": dt.strftime("%Y-%m-%d"), "region": region,
                         "sst_c": round(base + seasonal + trend + variation, 2)})
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
