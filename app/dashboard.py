"""Streamlit dashboard. Run from the repo root:  streamlit run app/dashboard.py"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sqlalchemy import text

from common.db import get_engine
from ml.features import flag_anomalies

st.set_page_config(page_title="Rand Exchange Rate Tracker", page_icon="💱", layout="wide")

WINDOWS = {"3 months": 90, "6 months": 182, "1 year": 365, "3 years": 1095, "All": None}


def _database_url() -> str | None:
    url = os.getenv("DATABASE_URL")
    if url:
        return url
    try:
        return st.secrets["DATABASE_URL"]
    except Exception:
        return None


@st.cache_resource
def _engine():
    url = _database_url()
    if not url:
        st.error("DATABASE_URL is not set. Add it to your environment or to .streamlit/secrets.toml.")
        st.stop()
    return get_engine(url)


@st.cache_data(ttl=3600)
def load_rates() -> pd.DataFrame:
    q = text("SELECT rate_date, base, currency, base_per_unit FROM fx_rates ORDER BY rate_date")
    df = pd.read_sql(q, _engine(), parse_dates=["rate_date"])
    df["base_per_unit"] = df["base_per_unit"].astype(float)
    return df


@st.cache_data(ttl=3600)
def load_forecasts() -> pd.DataFrame:
    q = text("SELECT currency, model, target_date, predicted_base_per_unit, generated_at FROM fx_forecasts")
    df = pd.read_sql(q, _engine())
    df["predicted_base_per_unit"] = df["predicted_base_per_unit"].astype(float)
    return df


@st.cache_data(ttl=3600)
def load_metrics() -> pd.DataFrame:
    return pd.read_sql(text("SELECT * FROM model_metrics"), _engine())


rates = load_rates()
if rates.empty:
    st.warning("No data yet. Run `python -m etl.run` to load exchange rates.")
    st.stop()

base = rates["base"].iloc[0]
currencies = sorted(rates["currency"].unique())

st.title(f"{base} Exchange Rate Tracker")
st.caption(f"How many {base} one unit of foreign currency costs. Data through {rates['rate_date'].max():%d %b %Y}.")

with st.sidebar:
    st.header("View")
    currency = st.selectbox("Currency", currencies, index=currencies.index("USD") if "USD" in currencies else 0)
    window_label = st.selectbox("Time window", list(WINDOWS), index=2)
    show_ma = st.checkbox("Show moving averages", value=True)
    z_threshold = st.slider("Anomaly sensitivity (z-score)", 2.0, 5.0, 3.0, 0.5)

series = rates[rates["currency"] == currency].set_index("rate_date")["base_per_unit"]
days = WINDOWS[window_label]
view_start = series.index.max() - pd.Timedelta(days=days) if days else series.index.min()

# Compute on the full history so moving averages and anomaly scores are warmed up,
# then trim to the chosen window for display.
log_ret = np.log(series).diff()
anomalies = flag_anomalies(series, threshold=z_threshold)
vol_30d = log_ret.rolling(30).std() * np.sqrt(252) * 100

latest = series.iloc[-1]
day_chg = series.iloc[-1] / series.iloc[-2] - 1 if len(series) > 1 else np.nan
month_chg = series.iloc[-1] / series.iloc[-22] - 1 if len(series) > 22 else np.nan

c1, c2, c3, c4 = st.columns(4)
c1.metric(f"{currency} in {base}", f"{latest:,.4f}", f"{day_chg:+.2%} vs previous day" if pd.notna(day_chg) else None, delta_color="off")
c2.metric("Change over ~1 month", f"{month_chg:+.2%}" if pd.notna(month_chg) else "n/a")
c3.metric("30-day volatility (annualised)", f"{vol_30d.iloc[-1]:.1f}%" if pd.notna(vol_30d.iloc[-1]) else "n/a")
c4.metric("Unusual days in view", int(anomalies.loc[view_start:, "is_anomaly"].sum()))

# --- Price chart ---------------------------------------------------------
shown = series.loc[view_start:]
fig = go.Figure()
fig.add_trace(go.Scatter(x=shown.index, y=shown, name=currency, line=dict(width=2)))
if show_ma:
    for n in (20, 100):
        ma = series.rolling(n).mean().loc[view_start:]
        fig.add_trace(go.Scatter(x=ma.index, y=ma, name=f"{n}-day average", line=dict(width=1, dash="dot")))
flagged = anomalies.loc[view_start:]
flagged = flagged[flagged["is_anomaly"]]
if not flagged.empty:
    fig.add_trace(go.Scatter(
        x=flagged.index, y=flagged["rate"], mode="markers", name="Unusual move",
        marker=dict(size=9, symbol="diamond", line=dict(width=1, color="white")),
        customdata=flagged["z_score"], hovertemplate="%{x|%d %b %Y}<br>%{y:.4f}<br>z-score %{customdata:.1f}<extra></extra>",
    ))
fig.update_layout(title=f"{base} per 1 {currency}", height=440, margin=dict(l=10, r=10, t=50, b=10),
                  hovermode="x unified", legend=dict(orientation="h", y=-0.15))
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

with left:
    vol_fig = go.Figure(go.Scatter(x=vol_30d.loc[view_start:].index, y=vol_30d.loc[view_start:], line=dict(width=2)))
    vol_fig.update_layout(title="30-day rolling volatility (annualised %)", height=320, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(vol_fig, use_container_width=True)

with right:
    st.subheader("Unusual days")
    table = flagged[["rate", "log_return", "z_score"]].copy()
    table.index = table.index.strftime("%Y-%m-%d")
    table.columns = [f"{base} per {currency}", "Daily change", "Z-score"]
    table["Daily change"] = (np.exp(table["Daily change"]) - 1).map("{:+.2%}".format)
    table["Z-score"] = table["Z-score"].map("{:+.1f}".format)
    if table.empty:
        st.info("No unusual days in this window at the current sensitivity.")
    else:
        st.dataframe(table.sort_index(ascending=False), use_container_width=True, height=280)
    st.caption("A day is flagged when its return is far outside the typical size of the previous 60 days.")

# --- Forecasts -----------------------------------------------------------
st.divider()
st.header("Next business day forecast")

forecasts = load_forecasts()
metrics = load_metrics()
cur_fc = forecasts[forecasts["currency"] == currency]
cur_mt = metrics[metrics["currency"] == currency]

if cur_fc.empty or cur_mt.empty:
    st.info("No forecasts stored for this currency yet. Run `python -m ml.train`.")
else:
    target_date = cur_fc["target_date"].max()
    cur_fc = cur_fc[cur_fc["target_date"] == target_date]
    naive_mae = cur_mt.loc[cur_mt["model"] == "naive", "mae"].iloc[0]

    summary = cur_mt.copy()
    summary["vs naive (MAE)"] = (summary["mae"] / naive_mae - 1).map("{:+.1%}".format)
    summary["directional accuracy"] = summary["directional_accuracy"].map(lambda v: "n/a" if pd.isna(v) else f"{v:.1%}")
    summary = summary.merge(cur_fc[["model", "predicted_base_per_unit"]], on="model", how="left")
    summary = summary.rename(columns={"model": "Model", "mae": "MAE", "rmse": "RMSE",
                                      "predicted_base_per_unit": f"Forecast for {target_date:%d %b}"})
    summary = summary[["Model", f"Forecast for {target_date:%d %b}", "MAE", "RMSE", "vs naive (MAE)", "directional accuracy"]]

    st.dataframe(summary.style.format({f"Forecast for {target_date:%d %b}": "{:.4f}", "MAE": "{:.4f}", "RMSE": "{:.4f}"}),
                 hide_index=True, use_container_width=True)
    test_start, test_end, n_test = cur_mt["test_start"].iloc[0], cur_mt["test_end"].iloc[0], cur_mt["n_test"].iloc[0]
    st.caption(
        f"Scored on {n_test} held-out days ({test_start} to {test_end}) that the models never saw in training. "
        "'naive' means tomorrow equals today. A negative 'vs naive' figure means the model had a smaller error. "
        "Exchange rates are close to a random walk, so don't expect large improvements, and this is not financial advice."
    )

st.divider()
st.caption("Exchange rates: Frankfurter (frankfurter.dev).")
