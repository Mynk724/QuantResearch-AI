from pathlib import Path
import json

import pandas as pd
import streamlit as st
import plotly.express as px

ROOT = Path(__file__).resolve().parents[1]


def load_factor_report(relative_path, root=None):

    base = Path(root) if root is not None else ROOT
    path = base / relative_path

    if not path.is_file():
        return pd.DataFrame()

    return pd.read_csv(path)


def load_factor_audit(root=None):

    base = Path(root) if root is not None else ROOT

    path = (
        base / "reports/factor_consolidation/"
        "factor_research_audit.json"
    )

    if not path.is_file():
        return {}

    return json.loads(path.read_text())


def render_factor_research():

    st.header("Factor Research")

    st.warning(
        "Exploratory validation results only. "
        "Reserved holdout confirmation and realistic "
        "portfolio backtesting remain pending."
    )

    audit = load_factor_audit()

    results = load_factor_report(
        "reports/factor_consolidation/"
        "frozen_candidate_results.csv"
    )

    if not audit or results.empty:

        st.info(
            "Private factor research reports are "
            "not available in this deployment."
        )

        st.markdown(
            "The research framework evaluates momentum, "
            "reversal, volatility, residual momentum "
            "and liquidity factors using chronological "
            "partitions and cross-sectional Rank IC."
        )

        return

    a, b, c = st.columns(3)

    a.metric(
        "Best exploratory Rank IC",
        f"{audit['best_rank_ic']:.4f}"
    )

    b.metric(
        "Best exploratory ICIR",
        f"{audit['best_icir']:.4f}"
    )

    c.metric(
        "Positive FDR-significant results",
        audit["positive_fdr_significant"]
    )

    horizon = st.selectbox(
        "Forward horizon (trading sessions)",
        sorted(results["horizon"].unique()),
        index=len(results["horizon"].unique()) - 1,
        key="factor_research_horizon"
    )

    selected = results.loc[
        results["horizon"] == horizon
    ].copy()

    st.plotly_chart(
        px.bar(
            selected,
            x="factor",
            y="mean",
            color="research_role",
            title="Frozen candidates: exploratory Rank IC",
            labels={
                "mean": "Mean Rank IC",
                "factor": "Factor"
            }
        ),
        width="stretch"
    )

    st.dataframe(
        selected[
            [
                c for c in [
                    "factor", "research_role",
                    "horizon", "observations",
                    "mean", "icir", "fdr_p"
                ]
                if c in selected.columns
            ]
        ],
        width="stretch",
        hide_index=True
    )

    coverage = load_factor_report(
        "reports/factor_enhancement/"
        "enhanced_factor_coverage.csv"
    )

    if not coverage.empty:

        st.subheader("Factor Coverage")

        st.plotly_chart(
            px.bar(
                coverage,
                x="coverage_pct",
                y="factor",
                orientation="h",
                labels={
                    "coverage_pct": "Coverage (%)"
                }
            ),
            width="stretch"
        )

    comparison = load_factor_report(
        "reports/factor_enhancement/"
        "common_sample_comparison.csv"
    )

    if not comparison.empty:

        st.subheader("Common-Sample Comparison")

        st.dataframe(
            comparison,
            width="stretch",
            hide_index=True
        )

    weights = load_factor_report(
        "reports/factor_enhancement/"
        "adaptive_factor_weights.csv"
    )

    if not weights.empty:

        st.subheader("Adaptive Factor Selection")

        st.dataframe(
            weights,
            width="stretch",
            hide_index=True
        )

    robustness = load_factor_report(
        "reports/factor_enhancement/"
        "nonoverlapping_summary.csv"
    )

    if not robustness.empty:

        st.subheader("Nonoverlapping Robustness")

        st.dataframe(
            robustness,
            width="stretch",
            hide_index=True
        )

    risks = load_factor_report(
        "reports/factor_consolidation/"
        "research_risk_register.csv"
    )

    if not risks.empty:

        st.subheader("Research Limitations")

        st.dataframe(
            risks,
            width="stretch",
            hide_index=True
        )

    st.caption(
        "Rank IC measures cross-sectional ranking "
        "association, not investment returns. "
        "ICIR is not a portfolio Sharpe ratio."
    )
