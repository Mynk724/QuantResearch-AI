
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import duckdb
import plotly.graph_objects as go
import json
from pathlib import Path

# Page configuration

st.set_page_config(
    page_title="QuantResearch AI",
    page_icon="📊",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

with open(ROOT / "config/settings.json") as f:
    config = json.load(f)

st.title("QuantResearch AI")
st.caption(
    "Financial Analytics & Quantitative Research Platform"
)

# Sidebar

st.sidebar.header("Analysis Parameters")

ticker = st.sidebar.selectbox(
    "Select stock",
    config["default_tickers"]
)

period = st.sidebar.selectbox(
    "Historical period",
    ["1y", "2y", "5y"],
    index=0
)

# Data ingestion

@st.cache_data(ttl=3600)
def load_market_data(ticker, period):

    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df.dropna(
        subset=["Open", "High", "Low", "Close"]
    ).sort_index()

try:
    df = load_market_data(ticker, period)

except Exception:
    st.error("Market data retrieval failed.")
    st.stop()

if len(df) < 2:
    st.warning("Insufficient market data available.")
    st.stop()

# Financial calculations

df["Daily_Return"] = df["Close"].pct_change()

df["Cumulative_Return"] = (
    df["Close"] / df["Close"].iloc[0] - 1
)

df["Drawdown"] = (
    df["Close"] / df["Close"].cummax() - 1
)

latest_price = df["Close"].iloc[-1]

total_return = df["Cumulative_Return"].iloc[-1]

volatility = (
    df["Daily_Return"].std()
    * np.sqrt(config["trading_days_per_year"])
)

max_drawdown = df["Drawdown"].min()

# KPI dashboard

st.subheader("Financial Performance Overview")

c1, c2, c3, c4 = st.columns(4)

c1.metric("Latest adjusted close", f"₹{latest_price:,.2f}")
c2.metric("Period return", f"{total_return:.2%}")
c3.metric("Annualized volatility", f"{volatility:.2%}")
c4.metric("Maximum drawdown", f"{max_drawdown:.2%}")

st.caption(
    f"Latest observation: {df.index[-1].date()}"
    " | Historical adjusted market data"
)

# Candlestick visualization

st.subheader("Historical Price Analysis")

fig = go.Figure(
    data=[
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name=ticker
        )
    ]
)

fig.update_layout(
    height=450,
    xaxis_rangeslider_visible=False,
    yaxis_title="Adjusted price (INR)"
)

st.plotly_chart(fig, width="stretch")

# Return analysis

st.subheader("Cumulative Returns")

st.line_chart(df["Cumulative_Return"] * 100)

st.subheader("Drawdown Analysis")

st.area_chart(df["Drawdown"] * 100)

# SQL-based analytics

st.subheader("SQL Analytical Summary")

with duckdb.connect(":memory:") as conn:

    conn.register("market_data", df.reset_index())

    summary = conn.execute("""
        SELECT
            COUNT(*) AS trading_sessions,
            ROUND(AVG(Close), 2) AS average_price,
            ROUND(MAX(High), 2) AS highest_price,
            ROUND(MIN(Low), 2) AS lowest_price,
            ROUND(AVG(Volume), 0) AS average_volume,
            ROUND(AVG(Daily_Return) * 100, 4)
                AS avg_daily_return_pct
        FROM market_data
    """).df()

st.dataframe(summary, width="stretch")

# Raw data inspection

with st.expander("View Historical Dataset"):
    st.dataframe(
        df.sort_index(ascending=False),
        width="stretch"
    )

# Data export

st.download_button(
    label="Download Financial Dataset",
    data=df.to_csv().encode("utf-8"),
    file_name=f"{ticker}_historical_data.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "Data source: Yahoo Finance via yfinance. "
    "For educational and research purposes only. "
    "Not a real-time trading terminal."
)
