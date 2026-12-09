"""Explicitly download real monthly Aqua MODIS data into a local NetCDF archive."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from oceanlens.chlorophyll import DATA_SOURCE, PRODUCT_URL, fetch_chlorophyll_observations
from oceanlens.chlorophyll_archive import ARCHIVE_PATH, write_chlorophyll_archive
from oceanlens.nlp import REGION_BBOXES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-date", required=True, help="First month date, e.g. 2002-07-01")
    parser.add_argument("--end-date", required=True, help="Last month date, e.g. 2025-12-31")
    parser.add_argument("--output", default=str(ARCHIVE_PATH), help="Local NetCDF output path")
    args = parser.parse_args()
    boxes = {name: REGION_BBOXES[name] for name in ("India", "Australia")}
    start, end = pd.Timestamp(args.start_date), pd.Timestamp(args.end_date)
    months = pd.period_range(start=start.strftime("%Y-%m"), end=end.strftime("%Y-%m"), freq="M")
    chunks = []
    for offset in range(0, len(months), 120):
        subset = months[offset:offset + 120]
        chunk_start = subset[0].start_time.date()
        chunk_end = subset[-1].end_time.date()
        chunks.append(fetch_chlorophyll_observations(chunk_start, chunk_end, boxes))
    observations = pd.concat(chunks, ignore_index=True).sort_values(["date", "region"]).reset_index(drop=True)
    output = write_chlorophyll_archive(observations, args.output, source_url=PRODUCT_URL)
    print(f"Saved {len(observations)} regional composites from {DATA_SOURCE} to {output}")
    print(f"Coverage: {observations.date.min():%Y-%m-%d} through {observations.date.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
