import json
from datetime import date, timedelta

import streamlit as st

from oceanlens.data import DATA_NOTICE, SAMPLE_REFERENCE_DATE, load_data, summarize, summarize_observations
from oceanlens.nlp import parse_query
from oceanlens.noaa import DATA_SOURCE, NOAADataError, fetch_noaa_observations
from oceanlens.chlorophyll import DATA_SOURCE as CHLOROPHYLL_SOURCE
from oceanlens.chlorophyll_archive import (ARCHIVE_PATH, HistoricalChlorophyllError,
                                           load_chlorophyll_archive)
from oceanlens.salinity import DATA_SOURCE as SALINITY_SOURCE, SalinityDataError
from oceanlens.sources import fetch_parameter_observations
from oceanlens.ui import apply_ui_styles
from oceanlens.visuals import regional_figure, time_series_figure

st.set_page_config(page_title="OceanLens", page_icon=":material/waves:", layout="wide")
apply_ui_styles()


@st.cache_data(ttl="1d", max_entries=12, show_spinner=False)
def cached_noaa_fetch(start_date: str, end_date: str, region_bboxes: dict):
    # Exceptions propagate and Streamlit does not cache failed retrievals.
    return fetch_noaa_observations(start_date, end_date, region_bboxes)


@st.cache_data(ttl="1d", max_entries=12, show_spinner=False)
def cached_parameter_fetch(parameter: str, start_date: str, end_date: str, region_bboxes: dict):
    # Only successful DataFrames are cached; source exceptions propagate.
    return fetch_parameter_observations(parameter, start_date, end_date, region_bboxes)


def clear_noaa_cache():
    cached_noaa_fetch.clear()
    cached_parameter_fetch.clear()
    st.session_state["refresh_noaa"] = True


with st.container(key="oceanlens_header", border=True):
    st.caption("OCEAN DATA EXPLORER · RESEARCH DEMONSTRATION")
    st.title(":material/waves: OceanLens")
    st.markdown("Explore sea-surface temperature, chlorophyll-a, and salinity through natural-language queries.")

EXAMPLES = [
    "Compare average sea surface temperatures near India and Australia during August 2026.",
    "What was the average sea surface temperature in the Pacific last year?",
    "Compare average SST in the Pacific and Atlantic in August 2026.",
    "What was the maximum ocean temperature in the Indian Ocean in August 2026?",
    "Show the temperature trend in the Arctic over the last 5 years.",
]
with st.sidebar:
    st.header("Query settings")
    source_choice = st.selectbox("Data source", ["Live scientific data", "Synthetic SST demonstration data"])
    chosen = st.selectbox("Example query", ["Choose an example…"] + EXAMPLES)
    st.markdown("Operations: average, minimum, maximum, trend, regional comparison")
    st.caption("Live sources are selected by parameter. SST and salinity requests are limited to 92 days; chlorophyll uses monthly composites.")

default_query = chosen if chosen != "Choose an example…" else ""
with st.container(key="query_panel", border=True):
    st.subheader("Ask the ocean")
    st.caption("Describe a parameter, region, time period, or comparison in plain language.")
    with st.form("ocean_query", border=False):
        question = st.text_input(
            "Ask an oceanographic question",
            value=default_query,
            placeholder="e.g. Compare India and Australia SST during August 2026",
        )
        run = st.form_submit_button("Analyze question", type="primary")
    if source_choice == "Live scientific data":
        st.button("Refresh scientific data", on_click=clear_noaa_cache, icon=":material/refresh:", key="refresh_data")
run = run or st.session_state.pop("refresh_noaa", False)

if run:
    try:
        reference_date = SAMPLE_REFERENCE_DATE if source_choice == "Synthetic SST demonstration data" else date.today()
        query = parse_query(question, reference_date=reference_date)
        if source_choice == "Synthetic SST demonstration data" and query.parameter != "sea_surface_temperature":
            raise ValueError("Synthetic demonstration data only contains SST; select live scientific data for chlorophyll-a or salinity.")
        parameter_names = {"sea_surface_temperature": "Sea-surface temperature", "chlorophyll_a": "Chlorophyll-a concentration", "sea_water_salinity": "Sea-water salinity"}
        parameter_name = parameter_names[query.parameter]
        unit = {"sea_surface_temperature": "°C", "chlorophyll_a": "mg m⁻³", "sea_water_salinity": "1e-3"}[query.parameter]
        source_name = {"sea_surface_temperature": DATA_SOURCE, "chlorophyll_a": CHLOROPHYLL_SOURCE, "sea_water_salinity": SALINITY_SOURCE}[query.parameter]
        with st.container(key="interpretation_panel", border=True):
            st.subheader("Query interpretation")
            panel_left, panel_right = st.columns(2)
            with panel_left:
                st.write(f"**Detected intent:** {query.intent}")
                st.write(f"**Analysis operation:** {query.operation}")
                st.write(f"**Parameter:** {parameter_name} ({unit})")
        if source_choice == "Live scientific data":
            boxes = query.region_bboxes or {"Global ocean": {"lat_min": -89.875, "lat_max": 89.875,
                                                               "lon_min": 0.0, "lon_max": 360.0}}
            query.region_bboxes = boxes
            if not query.start_date and not query.end_date:
                # Set a conservative default inside each source's final coverage.
                effective_end = date.today() - timedelta(days=14)
                if query.parameter == "chlorophyll_a":
                    # Science-quality monthly mapped files can lag the daily
                    # products substantially; default conservatively.
                    effective_end = (date.today() - timedelta(days=270)).replace(day=1) - timedelta(days=1)
                    effective_start = (effective_end.replace(day=1) - timedelta(days=335)).replace(day=1)
                else:
                    effective_start = effective_end - timedelta(days=29)
                query.start_date, query.end_date = effective_start.isoformat(), effective_end.isoformat()
            query.validate()
            selected_regions = query.locations or ["Global ocean"]
            with panel_left:
                st.write(f"**Selected region:** {', '.join(selected_regions)}")
                st.write(f"**Selected date range:** {query.start_date} to {query.end_date}")
            with panel_right:
                st.code(json.dumps(query.to_dict(), indent=2), language="json")
            with st.status(f"Retrieving {source_name} observations…", expanded=True) as status:
                try:
                    observations = cached_parameter_fetch(query.parameter, query.start_date, query.end_date, boxes)
                except (NOAADataError, HistoricalChlorophyllError, SalinityDataError):
                    status.update(label=f"{source_name} retrieval failed.", state="error")
                    raise
                status.update(label=f"Retrieved {len(observations)} regional time composites.", state="complete")
            result = summarize_observations(query, observations)
            if result["empty"]:
                st.error(result["message"])
            else:
                historical_label = "Historical Data · " if query.parameter == "chlorophyll_a" else ""
                st.success(f"{historical_label}Data source: {source_name} (real gridded observations).")
                with st.container(key="results_panel", border=True):
                    st.subheader("Statistical results")
                    metric_cols = st.columns(4)
                    for column, label, value in zip(
                        metric_cols,
                        [f"Average {parameter_name}", f"Minimum {parameter_name}", f"Maximum {parameter_name}", "Grid observations"],
                        [f"{result['average']:.3g} {unit}", f"{result['minimum']:.3g} {unit}", f"{result['maximum']:.3g} {unit}", f"{result['records']:,}"],
                    ):
                        with column:
                            with st.container(border=True):
                                st.metric(label, value)
                    if result["comparison_difference_c"] is not None:
                        st.metric("Difference between regional averages", f"{result['comparison_difference']:.3g} {unit}")
                    trend_key = "trend_c_per_year" if query.parameter == "sea_surface_temperature" else "trend_per_year"
                    if trend_key in result:
                        st.metric(f"Trend ({unit}/year)", f"{result[trend_key]:.3g} {unit}/year")
                with st.expander("Scientific data provenance", icon=":material/database:"):
                    st.write(f"**Dataset/version:** {result['source']}")
                    product_urls = {"sea_surface_temperature": "https://www.ncei.noaa.gov/products/optimum-interpolation-sst", "chlorophyll_a": "https://oceandata.sci.gsfc.nasa.gov/l3/", "sea_water_salinity": "https://oceanwatch.noaa.gov/cwn/products/sea-surface-salinity-near-real-time-smap.html"}
                    st.write(f"**Product information:** {product_urls[query.parameter]}")
                    st.write(f"**Retrieved (UTC):** {result.get('retrieved_at', 'Not recorded')}")
                    st.write(f"**Observation period:** {result['start_date']} to {result['end_date']}")
                    st.write(f"**Geographic regions:** {', '.join(result['regions'])}")
                    st.write(f"**Filtering:** approximate rectangular bounding boxes; no polygon coastline mask")
                    st.write(f"**Valid grid observations:** {result['records']:,} · **Units:** {result['units']}")
                    st.caption("Source URLs used for this result:")
                    st.code("\n".join(result.get("source_urls", [])), language="text")
                chart_col, regional_col = st.columns([1.5, 1])
                with chart_col:
                    cadence = "monthly composites" if query.parameter == "chlorophyll_a" else "daily regional mean"
                    with st.container(border=True):
                        st.plotly_chart(time_series_figure(result["daily"], title=f"{parameter_name} {cadence}", value_column=result["value_column"], units=unit),
                                        alt=f"{parameter_name} observations by selected region")
                with regional_col:
                    with st.container(border=True):
                        st.plotly_chart(regional_figure(result["regional_average_c"], title=f"Regional mean {parameter_name.lower()}", units=unit),
                                        alt=f"Average {parameter_name.lower()} for each selected region")
                with st.expander("Preview daily regional observations"):
                    st.dataframe(result["daily"], alt=f"{parameter_name} values by region and date")
        else:
            st.write(f"**Regions:** {', '.join(query.locations) if query.locations else 'All sample regions'}")
            st.write(f"**Date range:** {query.start_date or 'Dataset start'} to {query.end_date or 'Dataset end'}")
            with panel_right:
                st.code(json.dumps(query.to_dict(), indent=2), language="json")
            result = summarize(query, load_data())
            if result["empty"]:
                st.warning(result["message"])
            else:
                st.warning(DATA_NOTICE, title="Synthetic demonstration data")
                with st.container(key="results_panel", border=True):
                    st.subheader("Statistical results")
                    cols = st.columns(3)
                    if "average_c" in result:
                        with cols[0]:
                            with st.container(border=True):
                                st.metric("Average SST", f"{result['average_c']:.2f} °C")
                    if "maximum_c" in result:
                        with cols[0]:
                            with st.container(border=True):
                                st.metric("Maximum SST", f"{result['maximum_c']:.2f} °C")
                    if "minimum_c" in result:
                        with cols[1]:
                            with st.container(border=True):
                                st.metric("Minimum SST", f"{result['minimum_c']:.2f} °C")
                    with cols[2]:
                        with st.container(border=True):
                            st.metric("Records analyzed", f"{result['records']:,}")
                chart_col, regional_col = st.columns([1.5, 1])
                with chart_col:
                    with st.container(border=True):
                        st.plotly_chart(time_series_figure(result["data"], title="Synthetic demonstration SST"),
                                        alt="Synthetic sample sea surface temperature over time")
                with regional_col:
                    with st.container(border=True):
                        st.plotly_chart(regional_figure(result["regional_average_c"], title="Synthetic regional means"),
                                        alt="Synthetic average sea surface temperature by region")
                with st.expander("Preview matching sample records"):
                    st.dataframe(result["data"].head(20), alt="Synthetic sample SST records")
    except (NOAADataError, HistoricalChlorophyllError, SalinityDataError) as exc:
        st.error(f"Scientific data unavailable: {exc}", icon=":material/cloud_off:")
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Could not analyze the question: {exc}")

st.divider()
st.subheader("Dataset information", icon=":material/database:")
if source_choice == "Live scientific data":
    st.write("**Available scientific datasets:** NOAA OISST v2.1 (daily, 0.25°, °C); local Historical NASA Aqua MODIS chlorophyll-a NetCDF archive (monthly, 4 km, mg m⁻³); NOAA CoastWatch SMAP salinity (daily, 0.25°, 1e-3).")
    st.caption("SST and salinity are retrieved from their scientific sources. Chlorophyll-a queries read only the local archive and do not download data.")
    try:
        _, archive_metadata = load_chlorophyll_archive()
        st.caption(f"Historical chlorophyll archive: {archive_metadata.get('coverage_start')} through {archive_metadata.get('coverage_end')} · {ARCHIVE_PATH}")
    except HistoricalChlorophyllError:
        pass
else:
    df = load_data()
    info1, info2, info3 = st.columns(3)
    info1.metric("Sample records", f"{len(df):,}")
    info2.metric("Regions", str(df.region.nunique()))
    info3.metric("Coverage", f"{df.date.min():%b %Y} – {df.date.max():%b %Y}")
    st.warning(DATA_NOTICE, title="Synthetic demonstration data")
    st.caption("Source: bundled sample CSV · Unit: °C · These records are generated examples, not NOAA observations.")
