import json
from datetime import date, timedelta

import streamlit as st

from oceanlens.data import DATA_NOTICE, SAMPLE_REFERENCE_DATE, load_data, summarize, summarize_observations
from oceanlens.nlp import parse_query
from oceanlens.noaa import DATA_SOURCE, NOAADataError, fetch_noaa_observations
from oceanlens.visuals import regional_figure, time_series_figure

st.set_page_config(page_title="OceanLens", page_icon=":material/waves:", layout="wide")


@st.cache_data(ttl="1d", max_entries=12, show_spinner=False)
def cached_noaa_fetch(start_date: str, end_date: str, region_bboxes: dict):
    # Exceptions propagate and Streamlit does not cache failed retrievals.
    return fetch_noaa_observations(start_date, end_date, region_bboxes)


def clear_noaa_cache():
    cached_noaa_fetch.clear()
    st.session_state["refresh_noaa"] = True


st.title(":material/waves: OceanLens")
st.caption("Ask oceanographic questions and analyze gridded sea surface temperature observations.")

EXAMPLES = [
    "Compare average sea surface temperatures near India and Australia during August 2026.",
    "What was the average sea surface temperature in the Pacific last year?",
    "Compare average SST in the Pacific and Atlantic in August 2026.",
    "What was the maximum ocean temperature in the Indian Ocean in August 2026?",
    "Show the temperature trend in the Arctic over the last 5 years.",
]
with st.sidebar:
    st.header("Query settings")
    source_choice = st.selectbox("Data source", [DATA_SOURCE, "Synthetic demonstration data"])
    chosen = st.selectbox("Example query", ["Choose an example…"] + EXAMPLES)
    st.markdown("Operations: average, minimum, maximum, trend, regional comparison")
    st.caption("NOAA requests are limited to 92 days per query. A request without dates defaults to the latest 30 final days.")

default_query = chosen if chosen != "Choose an example…" else ""
with st.form("ocean_query", border=False):
    question = st.text_input(
        "Ask an ocean temperature question",
        value=default_query,
        placeholder="e.g. Compare India and Australia SST during August 2026",
    )
    run = st.form_submit_button("Analyze question", type="primary")
if source_choice == DATA_SOURCE:
    st.button("Refresh NOAA data", on_click=clear_noaa_cache, icon=":material/refresh:")
run = run or st.session_state.pop("refresh_noaa", False)

if run:
    try:
        reference_date = SAMPLE_REFERENCE_DATE if source_choice == "Synthetic demonstration data" else date.today()
        query = parse_query(question, reference_date=reference_date)
        st.subheader("Query interpretation")
        panel_left, panel_right = st.columns(2)
        with panel_left:
            st.write(f"**Detected intent:** {query.intent}")
            st.write(f"**Analysis operation:** {query.operation}")
            st.write("**Parameter:** Sea surface temperature (°C)")
        if source_choice == DATA_SOURCE:
            boxes = query.region_bboxes or {"Global ocean": {"lat_min": -89.875, "lat_max": 89.875,
                                                               "lon_min": 0.0, "lon_max": 360.0}}
            query.region_bboxes = boxes
            if not query.start_date and not query.end_date:
                # Final daily files are archived with a typical ~14-day delay.
                effective_end = date.today() - timedelta(days=14)
                effective_start = effective_end - timedelta(days=29)
                query.start_date, query.end_date = effective_start.isoformat(), effective_end.isoformat()
            query.validate()
            selected_regions = query.locations or ["Global ocean"]
            with panel_left:
                st.write(f"**Selected region:** {', '.join(selected_regions)}")
                st.write(f"**Selected date range:** {query.start_date} to {query.end_date}")
            with panel_right:
                st.code(json.dumps(query.to_dict(), indent=2), language="json")
            with st.status("Retrieving NOAA OISST v2.1 daily files…", expanded=True) as status:
                try:
                    observations = cached_noaa_fetch(query.start_date, query.end_date, boxes)
                except NOAADataError:
                    status.update(label="NOAA retrieval failed.", state="error")
                    raise
                status.update(label=f"Retrieved NOAA observations for {len(observations)} region-days.", state="complete")
            result = summarize_observations(query, observations)
            if result["empty"]:
                st.error(result["message"])
            else:
                st.success("Data source: NOAA OISST v2.1 (real gridded observations; 0.25° daily analysis).")
                st.subheader("Statistical results")
                metric_cols = st.columns(4)
                metric_cols[0].metric("Average SST", f"{result['average_c']:.2f} °C")
                metric_cols[1].metric("Minimum SST", f"{result['minimum_c']:.2f} °C")
                metric_cols[2].metric("Maximum SST", f"{result['maximum_c']:.2f} °C")
                metric_cols[3].metric("Grid observations", f"{result['records']:,}")
                if result["comparison_difference_c"] is not None:
                    st.metric("Difference between regional averages", f"{result['comparison_difference_c']:.2f} °C")
                with st.expander("NOAA data provenance"):
                    st.write(f"**Dataset/version:** {result['source']}")
                    st.write(f"**Source:** https://www.ncei.noaa.gov/products/optimum-interpolation-sst")
                    st.write(f"**Retrieved (UTC):** {result.get('retrieved_at', 'Not recorded')}")
                    st.write(f"**Observation dates:** {result['start_date']} to {result['end_date']}")
                    st.write(f"**Geographic regions:** {', '.join(result['regions'])}")
                    st.write(f"**Filtering:** approximate rectangular bounding boxes; no polygon coastline mask")
                    st.write(f"**Valid grid observations:** {result['records']:,} · **Units:** {result['units']}")
                    st.caption("Daily source file URLs used for this result:")
                    st.code("\n".join(result.get("source_urls", [])), language="text")
                chart_col, regional_col = st.columns([1.5, 1])
                with chart_col:
                    st.plotly_chart(time_series_figure(result["daily"], title="NOAA OISST daily regional mean"),
                                    alt="Daily NOAA sea surface temperature by selected region")
                with regional_col:
                    st.plotly_chart(regional_figure(result["regional_average_c"], title="NOAA regional mean SST"),
                                    alt="Average NOAA sea surface temperature for each selected region")
                with st.expander("Preview daily regional observations"):
                    st.dataframe(result["daily"], alt="Daily average sea surface temperature by region")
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
                st.subheader("Statistical results")
                cols = st.columns(3)
                if "average_c" in result:
                    cols[0].metric("Average SST", f"{result['average_c']:.2f} °C")
                if "maximum_c" in result:
                    cols[0].metric("Maximum SST", f"{result['maximum_c']:.2f} °C")
                if "minimum_c" in result:
                    cols[1].metric("Minimum SST", f"{result['minimum_c']:.2f} °C")
                cols[2].metric("Records analyzed", f"{result['records']:,}")
                chart_col, regional_col = st.columns([1.5, 1])
                with chart_col:
                    st.plotly_chart(time_series_figure(result["data"], title="Synthetic demonstration SST"),
                                    alt="Synthetic sample sea surface temperature over time")
                with regional_col:
                    st.plotly_chart(regional_figure(result["regional_average_c"], title="Synthetic regional means"),
                                    alt="Synthetic average sea surface temperature by region")
                with st.expander("Preview matching sample records"):
                    st.dataframe(result["data"].head(20), alt="Synthetic sample SST records")
    except NOAADataError as exc:
        st.error(f"NOAA data unavailable: {exc}", icon=":material/cloud_off:")
    except ValueError as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Could not analyze the question: {exc}")

st.divider()
st.subheader("Dataset information")
if source_choice == DATA_SOURCE:
    st.write(f"**Selected source:** {DATA_SOURCE} · NOAA NCEI AVHRR-only NetCDF · 0.25° grid · daily · 1981-09-01 to present")
    st.caption("NOAA files are fetched by date, parsed with xarray, filtered to geographic bounding boxes, and averaged over valid grid cells. SST is provided in °C.")
    st.caption("Official source: https://www.ncei.noaa.gov/products/optimum-interpolation-sst")
else:
    df = load_data()
    info1, info2, info3 = st.columns(3)
    info1.metric("Sample records", f"{len(df):,}")
    info2.metric("Regions", str(df.region.nunique()))
    info3.metric("Coverage", f"{df.date.min():%b %Y} – {df.date.max():%b %Y}")
    st.warning(DATA_NOTICE, title="Synthetic demonstration data")
    st.caption("Source: bundled sample CSV · Unit: °C · These records are generated examples, not NOAA observations.")
