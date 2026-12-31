"""Interactive view of the committed results. Run: streamlit run dashboard/app.py"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPORTS = Path(__file__).parent.parent / "reports"
# One fixed colour per site, so filtering never repaints the sites that stay.
COLOURS = {
    "malanville": "#257de0", "parakou": "#f47230", "dapaong": "#00b894",
    "davie": "#f2a600", "bumbuna": "#ee7fac", "kenema": "#008a17",
}  # fmt: skip
MEASURES = {
    "Simulated output (kWh per kWp per day)": "yield",
    "Global irradiation (kWh/m² per day)": "ghi",
    "Direct normal irradiation (kWh/m² per day)": "dni",
    "Diffuse irradiation (kWh/m² per day)": "dhi",
    "Clearness index": "clearness",
    "Daytime air temperature (°C)": "air_temperature",
}


@st.cache_data
def load() -> tuple[dict, dict[str, pd.DataFrame]]:
    results = json.loads((REPORTS / "results.json").read_text(encoding="utf-8"))
    daily = {
        key: pd.read_csv(REPORTS / "daily" / f"{key}.csv", parse_dates=["date"], index_col="date")
        for key in results["stations"]
    }
    return results, daily


st.set_page_config(page_title="Solar site assessment, West Africa", layout="wide")
st.title("Solar site assessment, West Africa")
if not (REPORTS / "results.json").exists():
    st.error("No results found. Run `make pipeline` first.")
    st.stop()
results, daily = load()
stations = results["stations"]

st.caption(
    "Ground measurements: World Bank / ESMAP via energydata.info, CC BY 4.0. "
    "Output is a simulation of a fixed-tilt system, not measured production."
)
chosen = st.multiselect(
    "Sites",
    results["ranking"]["base"],
    default=results["ranking"]["base"],
    format_func=lambda key: f"{stations[key]['name']}, {stations[key]['country']}",
)
if not chosen:
    st.info("Choose at least one site.")
    st.stop()

table = pd.DataFrame(
    {
        stations[key]["name"]: {
            "Output, kWh per kWp a year": stations[key]["annual_yield"]["base"],
            "GHI, kWh/m² a year": stations[key]["annual_ghi"],
            "DNI, kWh/m² a year": stations[key]["annual_dni"],
            "Diffuse share, %": 100 * stations[key]["diffuse_share"],
            "Valid days, %": 100 * stations[key]["valid_days"] / stations[key]["days"],
        }
        for key in chosen
    }
).T
st.dataframe(table.style.format("{:,.0f}"))

label = st.selectbox("Measure", list(MEASURES))
column = MEASURES[label]
figure = go.Figure()
for key in chosen:
    monthly = daily[key][column].resample("MS").agg(["mean", "count"])
    monthly = monthly.loc[monthly["count"] >= 20, "mean"]
    figure.add_scatter(
        x=monthly.index,
        y=monthly,
        name=stations[key]["name"],
        mode="lines",
        line={"color": COLOURS.get(key), "width": 2},
    )
figure.update_layout(
    hovermode="x unified", yaxis_title=label, margin={"t": 20}, legend={"orientation": "h"}
)
st.plotly_chart(figure, width="stretch")
st.caption("Monthly average of valid days. Months with fewer than 20 valid days are left out.")
