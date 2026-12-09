# OceanLens project context

## Architecture

- `app.py` provides the Streamlit interface, query submission, parameter-based source selection, and a 1-day bounded cache for successful query results.
- `oceanlens/nlp.py` trains a scikit-learn TF-IDF/logistic-regression intent classifier and uses spaCy `EntityRuler` plus custom temporal rules to produce validated `OceanQuery` objects.
- `oceanlens/noaa.py` downloads official NOAA/NCEI OISST v2.1 daily NetCDF files with `requests`, parses them with xarray/netCDF4, filters geographic boxes and dates, removes missing values, and returns normalized daily regional summaries.
- `oceanlens/chlorophyll.py` and `scripts/prepare_chlorophyll_archive.py` retrieve monthly NASA Aqua MODIS Level-3 mapped chlorophyll-a through NOAA ERDDAP only for explicit offline archive preparation. `oceanlens/chlorophyll_archive.py` reads and filters the saved NetCDF for user queries. `oceanlens/salinity.py` retrieves daily NOAA CoastWatch SMAP Level-3 salinity NetCDF files. `oceanlens/remote_data.py` parses and spatially summarizes remote grids; `oceanlens/sources.py` dispatches by validated query parameter.
- `oceanlens/data.py` loads the explicitly selected synthetic CSV and computes statistics for sample or NOAA data.
- `oceanlens/visuals.py` builds Plotly time-series and regional comparison charts.
- `oceanlens/evaluation.py` contains held-out intent and entity fixtures plus metric calculations; run with `python -m oceanlens.evaluation`.
- `tests/` covers the NLP, NOAA parsing/retrieval, geographic and temporal filtering, statistics, errors, and held-out evaluation.

## Completed features

- Live scientific data is selected by default: OISST for SST, NASA Aqua MODIS for chlorophyll-a, and NOAA SMAP for salinity. Synthetic records remain an explicit SST-only option and are labeled synthetic.
- NOAA daily NetCDF parsing includes missing-value filtering, Celsius normalization, latitude-area-weighted means, extrema, valid grid-cell counts, retrieval timestamp, date coverage, region names, units, and daily source URLs.
- Query parsing handles supported oceans/countries, temperature expressions, comparisons, ISO dates, month/year and date ranges, relative days/months/years, and rejects unsupported parameters or unrecognized locations in common place phrases.
- Bounding-box filtering handles 0/360 wrapping and 180° meridian crossing. Query and UI identify the geography method as approximate rectangular bounds.
- NOAA requests fail visibly on missing/incomplete files and are limited to 92 inclusive days. Failed fetches are not cached.
- Parameter extraction and validated JSON support SST (`sea_surface_temperature`), chlorophyll-a (`chlorophyll_a`), and sea-water salinity (`sea_water_salinity`). Live scientific sources route by parameter; the synthetic option remains SST-only and rejects other parameters.
- NASA MODIS chlorophyll-a uses the science-quality R2022 SQ monthly global 4km product, variable `chlor_a`, units `mg m-3`, coverage beginning July 2002. The query path is offline and reads `oceanlens/data/chlorophyll_historical.nc`; only the explicit preparation script contacts ERDDAP.
- Local chlorophyll storage contains actual regional summaries for India and Australia, including monthly composite dates, valid-cell counts, extrema, weighted statistics, units, and source URLs. Date filters use intersecting composite months because source timestamps are mid-month. Out-of-archive queries fail with a coverage message.
- Archive preparation downloads month subsets with a 90-second read timeout and three retries (1/2/4 second backoff), then stores the prepared results as NetCDF. Outbound DNS to NOAA ERDDAP failed in this environment, so no archive file is installed and no actual local observation period is available yet.
- NOAA SMAP salinity requests use daily V5.0 NRT NetCDF, variable `sss`, unit metadata `1e-3`, 0.25-degree Level-3 grid, coverage beginning April 2015. The same 92-day interactive limit applies.
- All real-data products use actual grid-cell values, filter missing cells, calculate cosine-latitude weighted regional means, extrema, trends and comparisons, and include source, units, retrieval timestamp and URL provenance. Chlorophyll comparisons fail if regional monthly coverage differs.
- Streamlit `AppTest` and the explicit synthetic-data workflow have been exercised without app exceptions.

## Important implementation decisions

- Official file pattern: `https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/YYYYMM/oisst-avhrr-v02r01.YYYYMMDD.nc`.
- Chlorophyll request endpoint: `https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chlamday_R2022SQ.nc` with time/latitude/longitude constraints; the dataset is NASA/GSFC OBPG R2022 science-quality MODIS Aqua Level-3 mapped data served by NOAA ERDDAP.
- Salinity file pattern: `https://www.star.nesdis.noaa.gov/data/socd1/coastwatch/products/smap/nc/SP_DYYYYDDD_Map_SATSSS_data_1day.nc`.
- OISST values are gridded daily analyses in °C, not raw point observations. Reported “observations” are valid grid-cell/day values inside selected boxes.
- Region bounds are approximate rectangles; no coastline or ocean-boundary polygon mask is implemented. Exact polygon filtering would require a vetted boundary dataset and additional geographic handling.
- Country comparisons require complete, matching region/date coverage. Any missing daily file or empty region-day fails the full retrieval rather than returning a partial comparison.
- Relative dates in synthetic mode use the sample dataset reference date (2024-12-01); NOAA mode uses the current date.
- No LLM is used. The existing scikit-learn and spaCy workflow remains the query parser.

## Current test and NLP evaluation status

- `PATH="$PWD/.venv/bin:$PATH" pytest -q`: **29 passed** (including local NetCDF loading, offline source routing, all chlorophyll operations, and missing-coverage errors).
- Streamlit `AppTest`: initial render and a chlorophyll query without an installed archive produced an explicit unavailable-data message without an exception.
- Intent holdout: 20 examples, four per class. Measured accuracy **0.800**, macro precision **0.843**, macro recall **0.800**, macro F1 **0.793**. Confusion matrix, in label order `[average, compare, maximum, minimum, trend]`:

  ```text
  [[3, 0, 0, 0, 1],
   [1, 2, 0, 0, 1],
   [0, 0, 3, 1, 0],
   [0, 0, 0, 4, 0],
   [0, 0, 0, 0, 4]]
  ```

- Entity holdout: six queries; exact-match precision/recall/F1 are **1.000** for locations (7 entities), parameters (6), and normalized dates (6). The entity set is small and these scores should not be read as broad generalization.

## Pending tasks and limitations

- Populate the local chlorophyll archive for India and Australia from NOAA ERDDAP when outbound DNS is available. No chlorophyll data coverage is installed in this checkout yet; user queries clearly report the archive as unavailable until then.
- Verify successful live NOAA SST/salinity downloads when network access is available; chlorophyll network use is limited to the explicit one-time archive preparation script.
- Chlorophyll-a source is monthly, so it cannot support daily chlorophyll analysis; intersecting calendar months are selected and source mid-month timestamps are retained.
- A local Streamlit server could not bind a socket in the managed environment; in-process `AppTest` succeeded.
- Expand the labeled NLP holdout with independently sourced queries, especially comparisons and unfamiliar phrasings; current intent accuracy is 80% on a small set.
- Add vetted geographic polygons if exact country/ocean boundaries become a requirement. Current bounds can include neighboring seas or regions.
- NOAA interactive history is capped at 92 days; longer trend queries need a regional subset/archive strategy.
