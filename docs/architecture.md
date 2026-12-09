# OceanLens technical architecture

This document describes the current implementation rather than an aspirational production architecture. The application is a small Python/Streamlit project. It has no database, background worker, external NLP service, or LLM API.

## Component map

```mermaid
flowchart TB
    APP[app.py<br/>Streamlit UI and orchestration]
    NLP[oceanlens/nlp.py<br/>scikit-learn + spaCy rules]
    SRC[oceanlens/sources.py<br/>validated parameter dispatch]
    NOAA[oceanlens/noaa.py<br/>OISST daily NetCDF fetch]
    SAL[oceanlens/salinity.py<br/>SMAP daily NetCDF fetch]
    REM[oceanlens/remote_data.py<br/>NetCDF parse/filter/normalize]
    CHLF[oceanlens/chlorophyll.py<br/>monthly ERDDAP fetch for preparation]
    ARCH[oceanlens/chlorophyll_archive.py<br/>offline local archive read/write]
    PREP[scripts/prepare_chlorophyll_archive.py]
    DATA[oceanlens/data.py<br/>sample data and calculations]
    VIS[oceanlens/visuals.py<br/>Plotly figures]
    EVAL[oceanlens/evaluation.py<br/>held-out evaluation]
    TEST[tests/]

    APP --> NLP
    APP --> SRC
    APP --> DATA
    SRC --> NOAA
    SRC --> SAL
    SRC --> ARCH
    NOAA --> REM
    SAL --> REM
    PREP --> CHLF
    PREP --> ARCH
    APP --> VIS
    DATA --> APP
    EVAL --> NLP
    TEST --> NLP
    TEST --> NOAA
    TEST --> SAL
    TEST --> ARCH
```

## Request lifecycle

```mermaid
sequenceDiagram
    actor User
    participant UI as Streamlit app.py
    participant NLP as oceanlens.nlp
    participant Router as oceanlens.sources
    participant Product as Product reader/fetcher
    participant Stats as oceanlens.data
    participant Charts as oceanlens.visuals

    User->>UI: Natural-language question
    UI->>NLP: parse_query(text, date context)
    NLP-->>UI: Validated OceanQuery and JSON interpretation
    UI->>Router: parameter + dates + region boxes
    alt SST or salinity
        Router->>Product: Fetch each requested date
        Product->>Product: Parse NetCDF; filter dates, bounds, and missing cells
    else Chlorophyll-a
        Router->>Product: Read local NetCDF archive
        Product->>Product: Filter supported regions and intersecting months
    end
    Product-->>UI: Normalized regional/date records and provenance
    UI->>Stats: Summarize selected operation
    Stats-->>UI: Statistics, counts, and analysis tables
    UI->>Charts: Build time series and regional comparison
    Charts-->>UI: Plotly figures
    UI-->>User: Interpretation, results, errors, and provenance
```

## NLP and structured query

`oceanlens/nlp.py` trains a TF-IDF vectorizer plus logistic-regression classifier from the module's labeled examples. A spaCy blank English pipeline is extended with an `EntityRuler` for parameter, location, and operation phrases. Additional deterministic rules normalize date expressions and resolve common forms. The parser constructs an `OceanQuery` object and validates parameter, intent, geographic region, and inclusive date range before source access. Its JSON representation is shown to the user for transparency.

The supported parameter identifiers are `sea_surface_temperature`, `chlorophyll_a`, and `sea_water_salinity`. Operations include average, regional comparison, minimum, maximum, and trend. The training/evaluation collections are intentionally small; evaluation results are reported in the repository README and are not broad accuracy guarantees.

## Data-source flows

### SST

`oceanlens.noaa` builds a date-specific NCEI AVHRR OISST v2.1 URL and uses `requests` to retrieve daily NetCDF. xarray/netCDF4 parse the `sst` grid. The module filters requested bounding boxes and dates, handles wrapped longitude conventions, removes fill/missing values, and returns regional/date summaries. Product SST is Celsius; generic conversion logic handles alternative Kelvin/Fahrenheit metadata as appropriate. Requests are limited to 92 inclusive days and an incomplete file/day fails the request.

### Salinity

`oceanlens.salinity` builds daily NOAA CoastWatch SMAP V5.0 NRT NetCDF URLs and delegates gridded parsing/filtering to `oceanlens.remote_data`. It reads `sss`, preserves source provenance and units, handles missing grid cells, and uses the same interactive 92-day cap. Availability is subject to remote endpoint response.

### Chlorophyll-a

Normal user requests do not access the network for chlorophyll. `oceanlens.chlorophyll` is used by the explicit archive-preparation script to fetch monthly subsets from NOAA CoastWatch ERDDAP for the NASA Aqua MODIS Level-3 mapped R2022 Science Quality chlorophyll-a product. `scripts/prepare_chlorophyll_archive.py` writes regional summaries to `oceanlens/data/chlorophyll_historical.nc` through `oceanlens.chlorophyll_archive`. The archive reader validates schema, product version and units, removes invalid values, filters requested regions and months, and rejects unavailable or mismatched regional coverage. The archive is not present in the inspected checkout; no installed chlorophyll coverage can be stated.

The generated archive contains monthly regional summaries for the approximate India and Australia boxes, rather than raw global grids. Its product timestamp represents a monthly composite. Query date selection therefore includes composites whose calendar month intersects the requested date range.

## Normalization, filtering, and statistics

`oceanlens.remote_data` parses NetCDF bytes from a temporary file with xarray/netCDF4, locates latitude/longitude coordinates, selects grid cells in configured boxes, filters fill/non-finite values, and calculates latitude-weighted means using cosine latitude. It returns date, region, value, weighted sum, weight, extrema, valid observation count, source, and units. NOAA-specific coordinate handling is shared for longitude wrapping.

`oceanlens.data` handles the bundled sample CSV and computes operation results from normalized observations. The same analysis path handles averages, extrema, comparison differences, and trends; query answers are calculated from the retrieved/loaded records and are not hardcoded. Comparisons requiring matched regions/dates fail if the required coverage is incomplete. Trend values reflect the implementation's time-series fit over returned regional summaries.

Region names map to approximate rectangular bounding boxes. There is no polygon boundary dataset or exact political/ocean mask. The box can include neighboring sea areas; valid ocean grid cells within the box are summarized. This geographic limitation is shown as approximate in the application/documentation.

## UI, cache, and errors

`app.py` provides source selection, natural-language input, example queries, interpreted query display, result statistics, charts, and provenance. The NOAA/SST/salinity and archive routing is outside the UI module. Successful parameter results are cached by Streamlit for a bounded period; failed retrievals raise/display explicit source errors and are not treated as successful cached results. The synthetic CSV is available through an explicit SST-only selection and is labeled synthetic.

Network failures, invalid NetCDF, missing dates, unsupported regions, empty filtered regions, missing local archive, and unavailable archive coverage are surfaced as errors. No real-data failure silently falls back to the synthetic file.

## Testing and verification boundaries

The pytest suite uses temporary NetCDF fixtures and mocked HTTP handlers to test parsing, routing, filtering, statistics, and failure handling without external service availability. It does not prove that the live endpoints are reachable. The documented suite result is from the inspected environment. Streamlit Community Cloud deployment has not been verified. In particular, its app needs the historical archive file to answer chlorophyll queries; the generated archive is ignored by Git and is not included in this repository checkout.
