import plotly.express as px

def time_series_figure(df, title="Sea surface temperature over time"):
    monthly = df.groupby(["date", "region"], as_index=False).sst_c.mean()
    fig = px.line(monthly, x="date", y="sst_c", color="region", markers=True,
                  labels={"date": "Date", "sst_c": "SST (°C)", "region": "Region"},
                  title=title)
    fig.update_layout(legend_title_text="Region", margin=dict(l=20, r=20, t=55, b=20))
    return fig

def regional_figure(regional_averages, title="Regional average sea surface temperature"):
    import pandas as pd
    frame = pd.DataFrame([{"Region": k, "Average SST (°C)": v} for k, v in regional_averages.items()])
    return px.bar(frame, x="Region", y="Average SST (°C)", color="Region", title=title)
