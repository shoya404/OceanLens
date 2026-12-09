# OceanLens

OceanLens is a college demonstration application for asking oceanographic questions in plain English and analyzing gridded sea-surface temperature, salinity, and chlorophyll-a data. It combines a small scikit-learn intent classifier, spaCy rules, scientific NetCDF retrieval/processing, Pandas/NumPy statistics, and a Streamlit dashboard with Plotly visualizations.

> **Data integrity:** NOAA SST and SMAP salinity are retrieved from their published NetCDF endpoints when a query is run. Chlorophyll-a queries read a separately prepared local historical archive. The archive is not included in this checkout, so chlorophyll queries are unavailable until it is prepared. The bundled CSV is explicitly labeled synthetic and is available only as an SST demonstration source. Synthetic values are never presented as scientific observations or used as fallback data.

## Project overview

### Problem

Oceanographic data are distributed across products with different formats, units, spatial grids, temporal coverage, and access methods. Exploring a region often requires knowing those details and writing data-processing code before a basic comparison or trend can be calculated.

### Proposed solution and objectives

OceanLens demonstrates a compact, transparent workflow: interpret a natural-language request, validate its parameter/operation/region/time fields, retrieve or load the relevant scientific data, calculate statistics from valid grid cells, and show the result with data provenance. The project is intended for demonstration and learning; its region boxes and small NLP corpus are not a substitute for domain-specific production systems.

## Features

- Natural-language question input and a visible interpretation/structured-query panel.
- scikit-learn intent classification and spaCy `EntityRuler` plus custom extraction/normalization rules.
- Validated JSON query fields for parameter, operation, region(s), and date range.
- Retrieval and analysis for three parameters, with different coverage/access behavior:

| Parameter | Product/source | Access at query time | Units in OceanLens | Current limitation |
|---|---|---|---|---|
| Sea-surface temperature (SST) | NOAA/NCEI OISST v2.1, AVHRR-only daily NetCDF | Downloads daily files | °C | Maximum 92 inclusive days per request |
| Sea-water salinity | NOAA CoastWatch SMAP V5.0 NRT daily NetCDF | Downloads daily files | Product values interpreted using source unit metadata (`1e-3`, practical salinity scale) | Maximum 92 inclusive days; live availability depends on the endpoint |
| Chlorophyll-a | NASA Aqua MODIS Level-3 mapped R2022 Science Quality monthly product, served by NOAA CoastWatch ERDDAP | Reads only `oceanlens/data/chlorophyll_historical.nc`; a separate preparation script downloads it | mg m⁻³ | Local archive is absent from this checkout; archive supports India and Australia regional summaries only |

- Regional averages, minima, maxima, time-series trends, and regional comparisons, calculated from available valid gridded values.
- Missing-data filtering, approximate bounding-box spatial filtering, source/date/region/unit provenance, and explicit unavailable-data errors.
- Optional deterministic synthetic SST data for a clearly labeled demonstration.
- Plotly time-series and regional comparison visualizations.

The term “observation count” in the UI refers to valid gridded values or valid summarized cells represented by the selected product, not necessarily independent in-situ point measurements. OISST is an analyzed/interpolated gridded product.

## Technology stack

| Technology | Use |
|---|---|
| Python | Application and scientific-data processing language |
| scikit-learn | TF-IDF features and logistic-regression intent classifier |
| spaCy | Rule-based entity recognition with `EntityRuler`; no external language model is required |
| Requests | HTTP access to official NetCDF/ERDDAP endpoints |
| xarray + netCDF4 | Reading, selecting, and filtering gridded NetCDF data |
| Pandas + NumPy | Tabular normalization, missing-value handling, area-weighted calculations, and statistics |
| Streamlit | Interactive query dashboard |
| Plotly | Interactive time-series and comparison charts |
| pytest | Unit and workflow tests with mocked HTTP responses and temporary NetCDF fixtures |

## Architecture and workflow

```mermaid
flowchart LR
    U[User question] --> UI[Streamlit app.py]
    UI --> NLP[oceanlens.nlp<br/>TF-IDF classifier + spaCy rules]
    NLP --> Q[Validated OceanQuery JSON]
    Q --> S[oceanlens.sources<br/>parameter dispatch]
    S -->|SST| N[oceanlens.noaa<br/>NOAA OISST daily NetCDF]
    S -->|Salinity| SAL[oceanlens.salinity<br/>NOAA CoastWatch SMAP]
    S -->|Chlorophyll-a| ARCH[oceanlens.chlorophyll_archive<br/>local historical NetCDF]
    N --> R[Normalize, spatial/temporal filter]
    SAL --> R
    ARCH --> R
    R --> A[oceanlens.data<br/>statistics and trends]
    A --> V[oceanlens.visuals<br/>Plotly]
    V --> UI
    PREP[scripts/prepare_chlorophyll_archive.py] --> ERD[NOAA CoastWatch ERDDAP<br/>NASA Aqua MODIS R2022 SQ]
    ERD --> ARCH
```

More detail is in [docs/architecture.md](docs/architecture.md).

## NLP pipeline

1. **Intent classification:** `oceanlens/nlp.py` trains a TF-IDF/logistic-regression classifier from a small labeled example set. Supported operations are `average`, `regional_comparison`, `minimum`, `maximum`, and `trend`. Explicit operation words/rules can resolve or override classifier output.
2. **Entity extraction:** a spaCy English pipeline with a custom `EntityRuler` and deterministic rules identifies supported oceanographic parameters, named regions, analysis operations, and temporal expressions.
3. **Temporal normalization:** dates, months, years, and supported relative expressions are normalized to inclusive ISO date ranges. Omitted dates receive defaults based on the selected source/application path.
4. **Structured query:** extracted values are validated and represented by an `OceanQuery`, which can be serialized as JSON before retrieval. Invalid or unsupported fields result in a clear error rather than a guessed scientific answer.
5. **Data execution:** `oceanlens.sources` routes the validated parameter to its source-specific retrieval or local archive reader. The analysis layer computes statistics from normalized real observations; it does not contain answers for sample questions.

The classifier and rules are deliberately small and independently testable. Their evaluation sample is not large enough to imply general language understanding.

## Data sources, access, and provenance

### NOAA OISST v2.1 (SST)

- Product page: [NOAA/NCEI Optimum Interpolation SST](https://www.ncei.noaa.gov/products/optimum-interpolation-sst)
- Archive: [NCEI AVHRR-only OISST v2.1 daily files](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/)
- Citation: Huang et al. (2020), [NOAA 0.25-degree Daily OISST v2.1, DOI 10.25921/RE9P-PT57](https://doi.org/10.25921/RE9P-PT57).
- The implementation requests one date-specific NetCDF file per day with `requests`, then parses it with xarray/netCDF4. The archive uses a 0.25° grid; SST is in °C. The code filters the requested dates and bounding boxes, removes missing values, and computes latitude-weighted summaries. It caps a retrieval at 92 inclusive days and rejects incomplete requests.

### NOAA CoastWatch SMAP salinity

- The implementation uses NOAA CoastWatch's daily Level-3 SMAP V5.0 NRT NetCDF endpoint. Product files are requested by date and parsed with xarray/netCDF4; the source variable is `sss` and its source unit metadata is retained/interpreted as `1e-3` (practical salinity scale).
- Code documents a 0.25° grid and product availability beginning 2015-04-01. Actual availability for a requested date depends on the endpoint and is reported as an error if retrieval fails.
- Source landing area: [NOAA CoastWatch SMAP salinity products](https://www.star.nesdis.noaa.gov/data/socd1/coastwatch/products/smap/).

### NASA Aqua MODIS chlorophyll-a (historical/local)

- Science product: NASA Aqua MODIS Level-3 mapped R2022 Science Quality chlorophyll-a, served by NOAA CoastWatch ERDDAP. The source variable is `chlor_a`, nominal resolution is approximately 4 km, source coverage begins in July 2002, and the product is monthly. OceanLens reports `mg m⁻³`.
- Product information: [NASA OceanColor Level-3 data](https://oceandata.sci.gsfc.nasa.gov/l3/).
- ERDDAP dataset: [erdMH1chlamday_R2022SQ](https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chlamday_R2022SQ.html).
- `scripts/prepare_chlorophyll_archive.py` retrieves monthly regional subsets and writes `oceanlens/data/chlorophyll_historical.nc`. User queries do not make ERDDAP requests. The archive stores monthly summaries for the approximate India and Australia boxes, including valid-cell counts, weighted sums/statistics, composite dates, and source URLs. The installed archive's coverage is whatever dates were successfully prepared; no archive is present here and therefore no local observation period is currently available.
- To prepare it, see [Historical chlorophyll setup](#historical-chlorophyll-archive).

### Geographical filtering and provenance

The implementation uses named approximate rectangular bounding boxes, not political or ocean-boundary polygons. Longitude wrapping, including 0–360 values and antimeridian handling, is supported by the common remote-grid processing. The geographic interpretation should therefore be read as “valid product grid cells within this approximate box,” not exact country waters. Source, region, requested/observed date range, units, retrieval information, and counts are surfaced where provided by the source path. Synthetic data have a separate label and source identity.

## Example queries

Examples (actual availability depends on the requested date and selected source):

- **SST:** “What was the average sea-surface temperature in the Indian Ocean during August 2024?”
- **SST trend:** “Show the sea temperature trend near Australia from 2024-07-01 to 2024-08-15.”
- **Salinity comparison:** “Compare average salinity near India and Australia during August 2024.”
- **Chlorophyll-a average:** “What was the average chlorophyll-a concentration near India during August 2024?”
- **Chlorophyll-a comparison:** “Compare chlorophyll-a near India and Australia during August 2024.”

Chlorophyll examples require an installed local archive that includes the requested region and month. Named regions implemented by the NLP rules include India, Australia, Japan, Indonesia, China, Brazil, New Zealand, and the Pacific, Atlantic, Indian, Arctic, and Southern Oceans. See the parser for the current supported vocabulary.

## Installation and local execution

Use a supported Python version compatible with the dependencies (Python 3.12 is a practical choice for Streamlit Community Cloud; local development may use another compatible version).

```bash
git clone <your-fork-or-repository-url>
cd OceanLens
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard opens at the local address printed by Streamlit. No API key or secret is required by the current code. Live SST/salinity queries require network access to their public data endpoints.

### Historical chlorophyll archive

The archive is intentionally not fetched during a user query and is not included in this checkout. When network access is available, prepare it explicitly, choosing an end date that the ERDDAP product currently serves:

```bash
python scripts/prepare_chlorophyll_archive.py --start-date 2002-07-01 --end-date 2024-12-31
```

The script reports the actual archived date coverage and row count after successful preparation. The example end date is only an example and does not guarantee availability. Do not label or use the archive as live data: it is historical data prepared from the cited monthly product.

## Dependencies and configuration

Runtime packages and minimum versions are listed in [`requirements.txt`](requirements.txt). They cover data processing, NLP, UI, HTTP, and NetCDF functionality used by the source. `pytest` is included for development/test installation. The app currently requires no credentials or configuration secrets. Do not commit local secrets if future integrations add them.

## Tests and current verification

Run the automated suite from the repository root:

```bash
pytest -q
```

**Inspected checkout result:** `29 passed` (the test suite was run during preparation). Tests exercise NLP/query generation, local synthetic-data calculations, mocked HTTP/NetCDF behavior, geographic/time filters, missing values, source dispatch, the chlorophyll archive using temporary fixtures, all supported chlorophyll operations, and failure cases. Tests do not depend on live NOAA availability and do not establish that production endpoints can currently be reached. The local historical archive is absent, so its successful real-world download/coverage has not been verified in this checkout.

The measured small held-out NLP evaluation (`python -m oceanlens.evaluation`) currently reports 20 intent examples: accuracy 0.800, macro precision 0.843, macro recall 0.800, and macro F1 0.793. Entity exact-match scores on six queries are 1.000 for the tested location (7 entities), parameter (6), and normalized-date (6) cases. These are small, project-specific evaluation sets, not broad performance guarantees.

## Streamlit Community Cloud deployment

1. Push your own repository copy to GitHub when you are ready; this project has not been published by this preparation task.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and choose **Create app**.
3. Select the repository, branch, and `app.py` as the app file. The repository root contains `requirements.txt`.
4. Choose a Python version supported by Community Cloud and compatible with the dependency versions; Python 3.12 is the practical target documented here. Review build and runtime logs after deployment.
5. The app needs no secrets with the current configuration. If future changes require credentials, add them through Community Cloud's secrets interface and keep them out of Git.

Official guidance: [Deploy an app](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy), [app dependencies](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies), and [secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

**Chlorophyll deployment note:** the local archive file is excluded from Git by default because it is a generated scientific data file and may be large. A Cloud deployment without that file will show chlorophyll data as unavailable. Provision a verified archive to the deployed app or decide explicitly how to distribute it (including source terms and repository/storage size) before expecting chlorophyll queries to work there. Deployment has not been tested from this repository.

## Project structure

```text
.
├── app.py                         # Streamlit UI and workflow orchestration
├── oceanlens/
│   ├── nlp.py                     # intent, entities, temporal normalization, query JSON
│   ├── sources.py                 # parameter-based source dispatch
│   ├── noaa.py                    # NOAA OISST retrieval
│   ├── salinity.py                # NOAA CoastWatch SMAP retrieval
│   ├── chlorophyll.py             # monthly ERDDAP archive-preparation retrieval
│   ├── chlorophyll_archive.py     # local historical chlorophyll reader/filter
│   ├── remote_data.py             # NetCDF normalization and geographic processing
│   ├── data.py                    # synthetic sample access and statistics
│   ├── evaluation.py              # small held-out NLP evaluation
│   ├── visuals.py                 # Plotly visualizations
│   └── data/sample_sst.csv        # explicitly synthetic SST demonstration data
├── scripts/
│   └── prepare_chlorophyll_archive.py
├── tests/
├── docs/architecture.md           # detailed architecture
├── requirements.txt
├── CONTRIBUTING.md
└── PROJECT_CONTEXT.md             # working project notes
```

## Limitations and future improvements

- The India/Australia and other region filters are approximate bounding boxes; no vetted polygon mask is implemented.
- Interactive daily SST and salinity requests are capped at 92 days and require the remote endpoints to be reachable.
- There is no successful live NOAA/SMAP retrieval verified for this checkout, and the local chlorophyll archive has not been generated here.
- Chlorophyll data are monthly and only the India/Australia regional summaries are supported by the archive schema.
- The local archive preparation can take time and depends on ERDDAP date availability and connectivity; a partially unavailable period is not to be presented as complete coverage.
- The intent dataset and evaluation set are small; more varied held-out queries and stronger ambiguity handling would improve confidence.
- Area weighting uses cosine latitude approximations for gridded summaries; results are regional product summaries, not point-level observations.
- Network retrieval latency and remote service downtime can affect live queries.

Potential follow-up work includes a vetted polygon-boundary dataset, more independent NLP evaluation examples, a documented distributable archive workflow, and broader time-series retrieval strategies.

## Credits and references

- NOAA/NCEI, [Optimum Interpolation SST](https://www.ncei.noaa.gov/products/optimum-interpolation-sst) and [OISST v2.1 archive](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/).
- Huang et al. (2020), [NOAA 0.25-degree Daily OISST v2.1](https://doi.org/10.25921/RE9P-PT57).
- NASA Ocean Biology Processing Group, [OceanColor Level-3 products](https://oceandata.sci.gsfc.nasa.gov/l3/).
- NOAA CoastWatch, [ERDDAP chlorophyll-a dataset](https://coastwatch.pfeg.noaa.gov/erddap/griddap/erdMH1chlamday_R2022SQ.html) and [SMAP salinity data](https://www.star.nesdis.noaa.gov/data/socd1/coastwatch/products/smap/).
- Python ecosystem projects: [spaCy](https://spacy.io/), [scikit-learn](https://scikit-learn.org/), [xarray](https://xarray.dev/), [Streamlit](https://streamlit.io/), and [Plotly](https://plotly.com/python/).

## License recommendation

**Recommendation for consideration:** MIT is a straightforward permissive license for an educational code portfolio if you want others to reuse and adapt the original code. No license has been selected or included in this repository by this documentation change; the repository is not currently represented as MIT-licensed. Decide and add the appropriate license text before publication. Review the terms and redistribution conditions for third-party scientific data separately; a code license does not relicense NOAA/NASA source data.
