
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from dashboard.data_loader import (
    load_report,
    report_availability,
    select_company,
    available_columns
)

from analytics.advanced_valuation import (
    capm_rate,
    multistage_dcf,
    reverse_dcf
)

from analytics.dcf_valuation import (
    discounted_cash_flow
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="QuantResearch AI",
    page_icon="📊",
    layout="wide"
)

PAGES = [
    "Overview",
    "Market Research",
    "Fundamental Analysis",
    "Peer Comparison",
    "Relative Valuation",
    "DCF and Reverse DCF",
    "Monte Carlo",
    "Financial Scoring",
    "Research Quality"
]

st.sidebar.title("QuantResearch AI")
st.sidebar.caption("Financial Research Intelligence")

page = st.sidebar.radio(
    "Research module",
    PAGES
)

st.sidebar.caption(
    "Research prototype. No live trading or investment advice."
)

st.title(page)

market = load_report("market")
advanced = load_report("advanced")
scores = load_report("scores")

tickers = sorted(
    market["ticker"].dropna().unique().tolist()
) if not market.empty else []

ticker = st.sidebar.selectbox(
    "Company",
    tickers if tickers else ["No local data"]
)


def show_table(frame, columns=None):

    if frame.empty:

        st.info(
            "Research data unavailable for this selection."
        )
        return

    if columns:

        columns = available_columns(frame, columns)

        if not columns:
            st.info("Required metrics unavailable.")
            return

        frame = frame[columns]

    st.dataframe(
        frame,
        hide_index=True,
        width="stretch"
    )


def show_chart(frame, x, y, kind="bar", **kwargs):

    if (
        frame.empty
        or x not in frame.columns
        or y not in frame.columns
    ):
        return

    data = frame.dropna(subset=[x, y])

    if data.empty:
        return

    chart = getattr(px, kind)(
        data,
        x=x,
        y=y,
        **kwargs
    )

    chart.update_layout(
        template="plotly_white"
    )

    st.plotly_chart(
        chart,
        width="stretch"
    )


def format_number(value, percentage=False):

    try:

        value = float(value)

        if not np.isfinite(value):
            return "Unavailable"

        if percentage:
            return f"{value * 100:,.2f}%"

        return f"{value:,.2f}"

    except (TypeError, ValueError):

        return "Unavailable"


def company_metric(frame, column, label,
                   percentage=False):

    value = (
        frame.iloc[0].get(column, np.nan)
        if not frame.empty
        else np.nan
    )

    st.metric(
        label,
        format_number(value, percentage)
    )


def limitations():

    st.caption(
        "Provider-derived financial data has not been "
        "independently reconciled against audited statements. "
        "Historical point-in-time fundamentals are unavailable."
    )


if market.empty:

    st.warning(
        "Private research snapshot is not installed. "
        "The interactive valuation calculator remains available. "
        "Company-specific research requires an authorized "
        "local dataset."
    )


# ------------------------------------------------------------
# OVERVIEW
# ------------------------------------------------------------

if page == "Overview":

    st.subheader(
        "Multi-Asset Research Foundation"
    )

    a, b, c, d = st.columns(4)

    a.metric("Companies loaded", len(market))

    b.metric(
        "Advanced DCF coverage",
        int(
            advanced["advanced_status"]
            .eq("AVAILABLE").sum()
        ) if not advanced.empty else 0
    )

    c.metric(
        "Complete financial scores",
        int(
            scores["composite_score"].notna().sum()
        ) if not scores.empty else 0
    )

    simulation = load_report("simulation")

    d.metric(
        "Valid valuation simulations",
        f"{int(simulation['valid_draws'].sum()):,}"
        if not simulation.empty else "Unavailable"
    )

    st.subheader("Market risk overview")

    show_chart(
        market,
        "beta",
        "annualized_volatility",
        kind="scatter",
        color="industry",
        hover_name="ticker"
    )

    st.subheader("Research universe")

    show_table(
        market,
        [
            "ticker", "company_name", "industry",
            "cagr", "annualized_volatility",
            "beta", "research_status"
        ]
    )

    limitations()


# ------------------------------------------------------------
# MARKET RESEARCH
# ------------------------------------------------------------

elif page == "Market Research":

    selected = select_company(market, ticker)

    a, b, c, d = st.columns(4)

    with a:
        company_metric(selected, "cagr", "CAGR", True)

    with b:
        company_metric(
            selected,
            "annualized_volatility",
            "Annualized volatility",
            True
        )

    with c:
        company_metric(selected, "beta", "Market beta")

    with d:
        company_metric(
            selected,
            "maximum_drawdown",
            "Maximum drawdown",
            True
        )

    show_table(selected)

    show_chart(
        market,
        "ticker",
        "annualized_volatility",
        color="industry"
    )

    st.subheader("Historical market prices")

    db = ROOT / "database/quantresearch.duckdb"

    if db.is_file() and tickers:

        from analytics.data_access import FinancialDataAccess

        prices = FinancialDataAccess().market_prices(
            ticker=ticker
        )

        show_chart(
            prices,
            "trade_date",
            "adjusted_close",
            kind="line"
        )

    else:

        st.info("Local price database unavailable.")

    limitations()


# ------------------------------------------------------------
# FUNDAMENTAL ANALYSIS
# ------------------------------------------------------------

elif page == "Fundamental Analysis":

    latest = select_company(
        load_report("ratios"), ticker
    )

    historical = select_company(
        load_report("historical"), ticker
    )

    a, b, c, d = st.columns(4)

    with a:
        company_metric(latest, "roe", "ROE", True)

    with b:
        company_metric(latest, "roa", "ROA", True)

    with c:
        company_metric(
            latest, "roce_proxy", "ROCE proxy", True
        )

    with d:
        company_metric(
            latest, "revenue_yoy", "Revenue growth", True
        )

    st.subheader("Financial history")

    show_chart(
        historical,
        "reporting_date",
        "operating_revenue",
        kind="line"
    )

    show_chart(
        historical,
        "reporting_date",
        "free_cash_flow",
        kind="line"
    )

    st.subheader("Financial ratios")

    show_table(latest)

    st.subheader("Financial health flags")

    show_table(
        select_company(
            load_report("health"), ticker
        )
    )

    limitations()


# ------------------------------------------------------------
# PEER COMPARISON
# ------------------------------------------------------------

elif page == "Peer Comparison":

    st.subheader("Industry benchmarks")

    show_table(load_report("industry"))

    st.subheader("Company peer comparisons")

    show_table(
        select_company(
            load_report("peers"), ticker
        )
    )

    st.subheader("Relative valuation peers")

    show_table(
        select_company(
            load_report("valuation_peers"), ticker
        )
    )

    st.info(
        "Peer metrics require comparable reporting periods "
        "and sufficient eligible observations."
    )


# ------------------------------------------------------------
# RELATIVE VALUATION
# ------------------------------------------------------------

elif page == "Relative Valuation":

    relative = load_report("relative")

    selected = select_company(relative, ticker)

    a, b, c, d = st.columns(4)

    with a:
        company_metric(
            selected, "pe_proxy_multiple", "P/E proxy"
        )

    with b:
        company_metric(
            selected, "pb_proxy_multiple", "P/B proxy"
        )

    with c:
        company_metric(
            selected,
            "ev_normalized_ebitda_proxy_multiple",
            "EV/EBITDA proxy"
        )

    with d:
        company_metric(
            selected, "fcf_yield_proxy", "FCF yield", True
        )

    show_chart(
        relative,
        "revenue_yoy",
        "pe_proxy_multiple",
        kind="scatter",
        color="industry",
        hover_name="ticker"
    )

    show_table(selected)

    limitations()


# ------------------------------------------------------------
# DCF AND REVERSE DCF
# ------------------------------------------------------------

elif page == "DCF and Reverse DCF":

    st.subheader("Company valuation scenarios")

    show_table(
        select_company(
            load_report("dcf"), ticker
        )
    )

    st.subheader("Advanced valuation")

    show_table(
        select_company(advanced, ticker)
    )

    st.subheader("Original vs refined valuation")

    show_table(
        select_company(
            load_report("comparison"), ticker
        ),
        [
            "ticker", "original_value_gap",
            "advanced_value_gap",
            "original_terminal_share",
            "terminal_value_share",
            "advanced_status"
        ]
    )

    st.subheader("Interactive scenario calculator")

    st.caption(
        "Hypothetical inputs in consistent monetary units. "
        "FCF is treated as an exploratory equity cash flow proxy."
    )

    fcf = st.number_input(
        "Base annual FCF",
        min_value=0.01,
        value=1000.0
    )

    growth = st.slider(
        "Initial growth (%)",
        -20.0, 50.0, 8.0
    ) / 100

    rate = st.slider(
        "Discount rate (%)",
        4.0, 30.0, 12.0
    ) / 100

    terminal = st.slider(
        "Terminal growth (%)",
        0.0, 5.0, 3.0
    ) / 100

    market_cap = st.number_input(
        "Hypothetical market capitalization",
        min_value=0.01,
        value=20000.0
    )

    if rate <= terminal:

        st.error(
            "Discount rate must exceed terminal growth."
        )

    else:

        original = discounted_cash_flow(
            fcf, growth, rate, terminal
        )

        refined = multistage_dcf(
            fcf, growth, rate, terminal
        )

        a, b, c = st.columns(3)

        a.metric(
            "Constant-growth value proxy",
            format_number(
                original["equity_value_proxy"]
            )
        )

        b.metric(
            "Fading-growth value proxy",
            format_number(
                refined["equity_value_proxy"]
            )
        )

        c.metric(
            "Terminal value dependence",
            format_number(
                refined["terminal_value_share"],
                True
            )
        )

        implied, status = reverse_dcf(
            fcf, market_cap, rate, terminal
        )

        st.metric(
            "Market-implied initial growth",
            format_number(implied, True)
        )

        st.caption(f"Reverse DCF status: {status}")

        forecast = pd.DataFrame({
            "year": range(1, 6),
            "cash_flow": refined["forecast_cash_flows"]
        })

        show_chart(
            forecast, "year", "cash_flow", kind="line"
        )

        rates = np.linspace(
            max(terminal + 0.01, rate - 0.03),
            max(terminal + 0.02, rate + 0.03),
            7
        )

        terminals = np.linspace(0, 0.05, 6)

        matrix = []

        for r in rates:

            values = []

            for t in terminals:

                values.append(
                    multistage_dcf(
                        fcf, growth, float(r), float(t)
                    )["equity_value_proxy"]
                    if r > t else np.nan
                )

            matrix.append(values)

        figure = px.imshow(
            np.asarray(matrix),
            x=[f"{t:.1%}" for t in terminals],
            y=[f"{r:.1%}" for r in rates],
            labels={
                "x": "Terminal growth",
                "y": "Discount rate",
                "color": "Value proxy"
            },
            title="Interactive DCF sensitivity"
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

    st.subheader("CAPM calculator")

    beta = st.slider(
        "Company beta",
        0.1, 3.0, 1.0
    )

    rf = st.slider(
        "Risk-free rate (%)",
        1.0, 12.0, 6.5
    ) / 100

    erp = st.slider(
        "Equity risk premium (%)",
        1.0, 15.0, 5.5
    ) / 100

    st.metric(
        "Estimated cost of equity",
        format_number(
            capm_rate(beta, rf, erp), True
        )
    )

    limitations()


# ------------------------------------------------------------
# MONTE CARLO
# ------------------------------------------------------------

elif page == "Monte Carlo":

    simulation = select_company(
        load_report("simulation"), ticker
    )

    samples = select_company(
        load_report("simulation_samples"), ticker
    )

    a, b, c = st.columns(3)

    with a:
        company_metric(
            simulation, "p10_value", "P10 value proxy"
        )

    with b:
        company_metric(
            simulation, "p50_value", "Median value proxy"
        )

    with c:
        company_metric(
            simulation, "p90_value", "P90 value proxy"
        )

    if not samples.empty:

        figure = px.histogram(
            samples,
            x="value_to_market_cap",
            nbins=40,
            title="Sampled conditional valuation distribution"
        )

        st.plotly_chart(
            figure,
            width="stretch"
        )

    show_table(simulation)

    st.warning(
        "Simulation distributions are illustrative and "
        "uncalibrated. Quantiles are not confidence intervals. "
        "The fraction above market is not an estimated "
        "probability of future investment gains."
    )


# ------------------------------------------------------------
# FINANCIAL SCORING
# ------------------------------------------------------------

elif page == "Financial Scoring":

    industry = load_report("industry_scores")

    st.subheader("Broad-group research scores")

    if not scores.empty:

        group = st.selectbox(
            "Scoring group",
            sorted(
                scores["score_group"].dropna().unique()
            )
        )

        ranked = scores.loc[
            scores["score_group"].eq(group)
        ].sort_values(
            "composite_score",
            ascending=False
        )

        show_chart(
            ranked,
            "ticker",
            "composite_score"
        )

        show_table(ranked)

    st.subheader("Selected company score")

    show_table(
        select_company(scores, ticker)
    )

    st.subheader("Industry-adjusted score")

    show_table(
        select_company(industry, ticker)
    )

    st.subheader("Ranking stability")

    show_table(
        select_company(
            load_report("stability"), ticker
        )
    )

    st.subheader("Ranking agreement")

    show_table(
        load_report("agreement")
    )

    st.caption(
        "Scores use heuristic weights. They are not validated "
        "predictors of future returns."
    )


# ------------------------------------------------------------
# RESEARCH QUALITY
# ------------------------------------------------------------

elif page == "Research Quality":

    st.subheader("Research data availability")

    show_table(report_availability())

    st.subheader("Financial metric coverage")

    show_table(load_report("coverage"))

    st.subheader("Market data quality")

    show_table(
        market,
        [
            "ticker", "research_status",
            "pending_anomalies",
            "missing_return_intervals",
            "path_metrics_eligible"
        ]
    )

    st.subheader("Valuation eligibility")

    if not advanced.empty:

        counts = (
            advanced["advanced_status"]
            .value_counts()
            .rename_axis("status")
            .reset_index(name="companies")
        )

        show_table(counts)

    st.subheader("Documented assumptions and limitations")

    import json

    files = [
        "reports/eda/eda_limitations.json",
        "reports/financial_analysis/financial_limitations.json",
        "reports/valuation/valuation_limitations.json",
        "reports/dcf_scoring/dcf_scoring_limitations.json",
        "reports/advanced_valuation/advanced_valuation_limitations.json"
    ]

    for relative in files:

        path = ROOT / relative

        if path.is_file():

            with st.expander(path.stem):

                st.json(
                    json.loads(
                        path.read_text(encoding="utf-8")
                    )
                )

    limitations()

st.divider()

st.caption(
    "QuantResearch AI | Educational financial research "
    "prototype | No investment recommendations"
)


# PHASE_4_FACTOR_DASHBOARD
from dashboard.factor_research import render_factor_research

st.sidebar.divider()

if st.sidebar.checkbox(
    "Show Factor Research",
    value=False,
    key="show_factor_research"
):
    st.divider()
    render_factor_research()
