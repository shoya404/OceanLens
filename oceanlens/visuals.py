import plotly.express as px

def time_series_figure(df, title="Sea surface temperature over time", value_column=None, units="°C"):
    value_column = value_column or ("sst_c" if "sst_c" in df else "value")
    monthly = df.groupby(["date", "region"], as_index=False)[value_column].mean()
    value_label = f"SST ({units})" if value_column == "sst_c" else f"Value ({units})"
    fig = px.line(monthly, x="date", y=value_column, color="region", markers=True,
                  labels={"date": "Date", value_column: value_label, "region": "Region"},
                  title=title)
    fig.update_layout(legend_title_text="Region", margin=dict(l=20, r=20, t=55, b=20))
    return fig

def regional_figure(regional_averages, title="Regional average sea surface temperature", units="°C"):
    import pandas as pd
    column = f"Average ({units})"
    frame = pd.DataFrame([{"Region": k, column: v} for k, v in regional_averages.items()])
    return px.bar(frame, x="Region", y=column, color="Region", title=title)
