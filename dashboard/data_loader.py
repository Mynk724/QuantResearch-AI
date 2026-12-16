
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REPORTS = {
    "market":
        "reports/eda/market_summary.csv",

    "correlation":
        "reports/eda/stock_correlation_matrix.csv",

    "ratios":
        "reports/financial_analysis/latest_financial_ratios.csv",

    "historical":
        "reports/financial_analysis/historical_financial_ratios.csv",

    "health":
        "reports/financial_analysis/financial_health_flags.csv",

    "coverage":
        "reports/financial_analysis/ratio_coverage.csv",

    "peers":
        "reports/valuation/fundamental_peer_comparison.csv",

    "industry":
        "reports/valuation/industry_benchmarks.csv",

    "relative":
        "reports/valuation/latest_relative_valuations.csv",

    "valuation_peers":
        "reports/valuation/valuation_peer_comparison.csv",

    "dcf":
        "reports/dcf_scoring/dcf_scenarios.csv",

    "sensitivity":
        "reports/dcf_scoring/dcf_sensitivity.csv",

    "scores":
        "reports/dcf_scoring/financial_scores.csv",

    "stability":
        "reports/dcf_scoring/ranking_stability.csv",

    "advanced":
        "reports/advanced_valuation/advanced_dcf_results.csv",

    "simulation":
        "reports/advanced_valuation/monte_carlo_valuations.csv",

    "simulation_samples":
        "reports/advanced_valuation/monte_carlo_plot_samples.csv",

    "industry_scores":
        "reports/advanced_valuation/industry_adjusted_scores.csv",

    "comparison":
        "reports/advanced_valuation/dcf_model_comparison.csv",

    "agreement":
        "reports/advanced_valuation/industry_rank_agreement.csv"
}


def load_report(name, root=None):

    if name not in REPORTS:
        raise KeyError(name)

    base = Path(root) if root else ROOT

    path = base / REPORTS[name]

    if not path.is_file():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def report_availability(root=None):

    base = Path(root) if root else ROOT

    return pd.DataFrame([
        {
            "report": name,
            "available": (base / relative).is_file()
        }
        for name, relative in REPORTS.items()
    ])


def select_company(frame, ticker):

    if frame.empty or "ticker" not in frame:
        return pd.DataFrame()

    return frame.loc[
        frame["ticker"].eq(ticker)
    ].copy()


def available_columns(frame, columns):

    return [
        column for column in columns
        if column in frame.columns
    ]
