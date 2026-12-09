# OceanLens

OceanLens is a Streamlit demonstration that parses ocean-temperature questions with a scikit-learn intent classifier and spaCy entity rules, converts them to a structured query, retrieves NOAA observations, and computes results with Pandas/NumPy. Plotly provides the time-series and regional comparison charts.

## NOAA OISST v2.1 data

The default source is NOAA/NCEI's 0.25° daily Optimum Interpolation Sea Surface Temperature Climate Data Record (OISST v2.1). It combines satellite, ship, buoy, and Argo inputs on a global grid; gaps are interpolated as part of the NOAA analysis. The product covers 1981-09-01 to present and is updated daily. SST is distributed in degrees Celsius.

- Official product page: <https://www.ncei.noaa.gov/products/optimum-interpolation-sst>
- Official NCEI data archive: <https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/>
- Data citation: Huang et al. (2020), NOAA 0.25-degree Daily OISST v2.1, DOI <https://doi.org/10.25921/RE9P-PT57>.

OceanLens fetches one official daily NetCDF file per requested date from NCEI's AVHRR-only archive, using URLs of the form:

```text
https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/YYYYMM/oisst-avhrr-v02r01.YYYYMMDD.nc
```

`requests` downloads each date (up to five concurrent requests); `xarray` with the NetCDF4 backend parses each file. The application filters the 0.25° latitude/longitude grid to the selected bounding boxes, removes fill/missing values, converts Kelvin/Fahrenheit values if present (OISST v2.1 is already °C), and computes daily area summaries and period statistics. A request fails visibly if any daily file is missing, invalid, or unreachable; partial data is not reported as a complete retrieval and is not placed in Streamlit's successful-result cache.

Named-region bounding boxes are included in the structured query. Country extents are broad geographic boxes, not political boundary masks; ocean cells inside a box are selected and land/missing grid cells are excluded by NOAA's missing values. If the question has no named region, OceanLens uses a global box. Requests are limited to 92 inclusive days to keep interactive downloads bounded. Omitted dates default to the latest 30 days ending 14 days ago, allowing NOAA's final daily files to be archived.

## Install and run

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Run the automated tests without depending on live NOAA availability:

```bash
pytest -q
```

## Query examples

- Compare average sea surface temperatures near India and Australia during August 2026.
- What was the maximum SST in the Indian Ocean during August 2026?
- Find minimum sea surface temperature in the Pacific in 2024-08-03.
- Show temperature trends in Australia in August 2026.

Geographic names currently supported include India, Australia, Japan, Indonesia, China, Brazil, New Zealand, and the Pacific, Atlantic, Indian, Arctic, and Southern Oceans. Supported operations are average, minimum, maximum, trend, and regional comparison.

## Synthetic demonstration data

The bundled `oceanlens/data/sample_sst.csv` is deterministic **synthetic demonstration data**, not real observations. It remains available only when explicitly selected in the data-source menu. Synthetic data is labeled in the dashboard and is never substituted for a failed NOAA request.

## Limitations

- Country/ocean bounding boxes are approximate rectangular extents. They may include nearby land or adjacent seas; the gridded NOAA missing mask excludes land cells but does not implement coastlines or exact country boundaries.
- NOAA retrieval is daily-file based and capped at 92 days in the interactive app. Multi-year historical analysis would require a separately optimized regional archive/subset workflow.
- NCEI notes that data access can be delayed during its ongoing cloud migration. The dashboard reports fetch/parse failures rather than silently switching sources.
- OISST is an interpolated gridded analysis built from observations, not a direct point-observation archive. Results summarize grid cells inside the selected bbox.
