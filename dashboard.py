# Section 5 dashboard.  run from the repo root:  streamlit run dashboard.py
# you pick an hour, a forecast model, rho and how many cars are out. the page solves the LP
# for that hour right there, then shows what the plan does with the REAL demand.

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.repositioning.costs import ZONES_ZIP, cost_matrix, zone_centers
from src.repositioning.lp import operational_score, solve_hour

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results" / "repositioning"
ZIP = ZONES_ZIP  # same zip as run.py, so the live plan and the saved results use the same distances

st.set_page_config(page_title="NYC taxi repositioning", layout="wide")


@st.cache_data  # load once, not every time a slider moves
def load():
    fc = pd.read_parquet(RESULTS / "forecasts.parquet")
    summary_file = RESULTS / "ops_summary.csv"
    summary = pd.read_csv(summary_file) if summary_file.is_file() else None
    return fc, summary


@st.cache_data
def costs(boroughs):
    return cost_matrix(boroughs, ZIP)


fc, summary = load()
boroughs = fc.drop_duplicates("zone").set_index("zone").borough.astype(str)
C, cost_note = costs(boroughs)
models = [c[5:] for c in fc.columns if c.startswith("pred_")]

st.title("NYC yellow taxi: where should empty cars go next hour?")
st.caption(f"Travel cost: {cost_note}. Supply = drop-offs in the last hour. "
           "Demand = each model's forecast. Plans are judged with the real pickups.")
# the saved results remember which distances they were made with. if that's not what the
# page is using now, say so instead of mixing them
saved_note = summary.cost_source.iloc[0] if summary is not None and "cost_source" in summary else None
if saved_note is not None and saved_note != cost_note:
    st.warning(f"Saved results below used '{saved_note}' but this page uses '{cost_note}'. "
               "Re-run  python -m src.repositioning.run evaluate  so they match.")

# ---- the controls on the left ----
with st.sidebar:
    st.header("Choose")
    hours = sorted(fc.hour.unique())
    day = st.selectbox("Day", sorted({pd.Timestamp(h).date() for h in hours}))
    hod = st.slider("Hour of day", 0, 23, 18)
    hour = pd.Timestamp(day) + pd.Timedelta(hours=hod)
    model = st.selectbox("Forecast model", models, index=models.index("xgb") if "xgb" in models else 0)
    rho = st.slider("rho: miles one ride is worth", 0.5, 20.0, 5.0, 0.5)
    supply_factor = st.slider("Supply: share of free cars", 0.5, 1.5, 1.0, 0.1)

# ---- solve this hour ----
h = fc[fc.hour == hour].sort_values("zone")
actual = h.pickups_yellow.to_numpy(float)
supply = supply_factor * h.dropoffs_lag_1_yellow.to_numpy(float)


def plan(pred):
    x, _, _ = solve_hour(pred, supply, C, rho)
    return x, operational_score(x, supply, actual, C, rho)


x, sc = plan(h[f"pred_{model}"].to_numpy())       # plan with the chosen model
_, sc_perfect = plan(actual)                       # best case: we knew the future
sc_none = operational_score(np.diag(supply), supply, actual, C, rho)  # nobody moves

# ---- the numbers at the top ----
st.subheader(f"{hour:%A %d %b %Y, %H:00}  -  model: {model}")
k = st.columns(5)
k[0].metric("Real rides", f"{sc['rides']:,.0f}")
k[1].metric("Served", f"{sc['served']:,.0f}", f"{sc['served'] - sc_none['served']:+,.0f} vs do nothing")
k[2].metric("Unmet rides", f"{sc['unmet']:,.0f}", f"{sc['unmet'] - sc_perfect['unmet']:+,.0f} vs perfect",
            delta_color="inverse")
k[3].metric("Cars moved", f"{sc['cars_moved']:,.0f}")
k[4].metric("Empty miles", f"{sc['empty_miles']:,.0f}")

left, right = st.columns([3, 2])
names = h.zone_name.to_numpy()
moved = x.copy()
np.fill_diagonal(moved, 0)  # staying put isn't a move

with left:
    # map: one dot per zone (size = real rides), orange lines = the 60 biggest moves
    if ZIP.is_file():
        xy = zone_centers(ZIP)
        fig = go.Figure()
        src, dst = np.nonzero(moved > 0.5)
        order = np.argsort(-moved[src, dst])[:60]
        for i, z in zip(src[order], dst[order]):
            fig.add_trace(go.Scatter(
                x=[xy.x_ft.iloc[i], xy.x_ft.iloc[z]], y=[xy.y_ft.iloc[i], xy.y_ft.iloc[z]],
                mode="lines", line={"width": 1 + moved[i, z] / 10, "color": "#c77c2e"},
                hoverinfo="skip", showlegend=False))
        gap = h[f"pred_{model}"].to_numpy() - supply  # red = needs cars, blue = too many cars
        fig.add_trace(go.Scatter(
            x=xy.x_ft, y=xy.y_ft, mode="markers", text=names,
            marker={"size": 4 + np.sqrt(actual), "color": gap, "colorscale": "RdBu_r", "cmid": 0,
                    "colorbar": {"title": "predicted demand<br>minus free cars"}},
            showlegend=False))
        fig.update_layout(height=560, title="Zones (size = real rides) and the 60 biggest moves (orange)",
                          xaxis_visible=False, yaxis_visible=False, yaxis_scaleanchor="x")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Put taxi_zones.zip in PANEL_DIR to see the map.")

    # table of the biggest moves
    src, dst = np.nonzero(moved > 0.5)
    moves = pd.DataFrame({"from": names[src], "to": names[dst], "cars": moved[src, dst].round(1),
                          "miles each": C[src, dst].round(1)}).sort_values("cars", ascending=False)
    st.write("Biggest moves")
    st.dataframe(moves.head(15), hide_index=True, use_container_width=True)

with right:
    # busiest 12 zones: cars we had vs what the model predicted vs what really happened
    top = h.assign(name=names, predicted=h[f"pred_{model}"].round(0), real=actual,
                   free_cars=supply.round(0)).nlargest(12, "real")
    long = top.melt(id_vars="name", value_vars=["free_cars", "predicted", "real"],
                    var_name="", value_name="rides")
    st.plotly_chart(px.bar(long, x="rides", y="name", color="", barmode="group", orientation="h",
                           height=560, title="Busiest 12 zones: free cars vs predicted vs real"),
                    use_container_width=True)

# ---- all 672 test hours together ----
st.divider()
st.subheader("All test hours (4 weeks of 2024): does a better forecast give a better plan?")
if summary is not None:
    s = summary[(summary.rho == 5) & (summary.supply_factor == 1)]
    c1, c2 = st.columns(2)
    c1.plotly_chart(
        px.scatter(s[s.model != "do_nothing"], x="mae_log", y="unmet", text="model",
                   labels={"mae_log": "forecast error (MAE, log scale)", "unmet": "unmet real rides"},
                   title="rho = 5, normal supply").update_traces(textposition="top center"),
        use_container_width=True)
    c2.dataframe(s[["model", "mae_log", "service_rate", "unmet", "empty_miles", "total_cost"]]
                 .sort_values("total_cost").round(3), hide_index=True, use_container_width=True)
else:
    st.info("Run  python -m src.repositioning.run evaluate  to fill this part.")
