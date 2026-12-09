import plotly.express as px

OCEAN_COLORS = ["#43d6d0", "#37a9d2", "#8ad6b6", "#f2be72", "#8ea8ff", "#e78dbe"]


def _style_figure(fig):
    fig.update_layout(
        template="plotly_dark",
        colorway=OCEAN_COLORS,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(4,17,30,0.28)",
        font=dict(color="#dcecf2", family="Arial, sans-serif"),
        title=dict(font=dict(size=17, color="#e9f8fb"), x=0.02, xanchor="left"),
        legend_title_text="Region",
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_xaxes(gridcolor="rgba(130,177,193,0.12)", zerolinecolor="rgba(130,177,193,0.18)")
    fig.update_yaxes(gridcolor="rgba(130,177,193,0.12)", zerolinecolor="rgba(130,177,193,0.18)")
    return fig


def time_series_figure(df, title="Sea surface temperature over time", value_column=None, units="°C"):
    value_column = value_column or ("sst_c" if "sst_c" in df else "value")
    monthly = df.groupby(["date", "region"], as_index=False)[value_column].mean()
    value_label = f"SST ({units})" if value_column == "sst_c" else f"Value ({units})"
    fig = px.line(monthly, x="date", y=value_column, color="region", markers=True,
                  labels={"date": "Date", value_column: value_label, "region": "Region"},
                  title=title)
    fig.update_traces(line=dict(width=2.5), marker=dict(size=6))
    return _style_figure(fig)

def regional_figure(regional_averages, title="Regional average sea surface temperature", units="°C"):
    import pandas as pd
    column = f"Average ({units})"
    frame = pd.DataFrame([{"Region": k, column: v} for k, v in regional_averages.items()])
    fig = px.bar(frame, x="Region", y=column, color="Region", title=title,
                 color_discrete_sequence=OCEAN_COLORS)
    fig.update_traces(marker_line_width=0, opacity=0.92)
    return _style_figure(fig)
