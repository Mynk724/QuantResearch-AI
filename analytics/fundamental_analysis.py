
import numpy as np
import pandas as pd


def latest_statement_metrics(fundamentals):

    # Select the latest reporting period per
    # company and statement, not per individual metric.
    # This avoids silently mixing different fiscal years
    # within the same statement.

    keys = [
        "ticker",
        "period_type",
        "statement_type"
    ]

    latest_dates = (
        fundamentals
        .groupby(keys)["reporting_date"]
        .transform("max")
    )

    return fundamentals[
        fundamentals["reporting_date"]
        == latest_dates
    ].copy()


def metric_coverage(
    fundamentals,
    latest,
    universe_size
):

    all_metrics = [
        "revenue",
        "operating_revenue",
        "net_income",
        "ebitda",
        "normalized_ebitda",
        "operating_income",
        "ebit",
        "diluted_eps",
        "basic_eps",
        "total_assets",
        "total_debt",
        "shareholder_equity",
        "total_liabilities",
        "cash_and_equivalents",
        "operating_cash_flow",
        "capital_expenditure",
        "free_cash_flow"
    ]

    historical = (
        fundamentals
        .groupby("canonical_metric")["ticker"]
        .nunique()
    )

    current = (
        latest
        .groupby("canonical_metric")["ticker"]
        .nunique()
    )

    result = pd.DataFrame({
        "metric": all_metrics
    })

    result["historical_companies"] = (
        result["metric"]
        .map(historical)
        .fillna(0)
        .astype(int)
    )

    result["latest_companies"] = (
        result["metric"]
        .map(current)
        .fillna(0)
        .astype(int)
    )

    result["historical_coverage_pct"] = (
        result["historical_companies"]
        / universe_size * 100
    )

    result["latest_coverage_pct"] = (
        result["latest_companies"]
        / universe_size * 100
    )

    return result


def fundamental_distributions(latest):

    # Separate currencies rather than aggregating
    # incompatible monetary units.

    result = (
        latest.groupby(
            [
                "canonical_metric",
                "currency"
            ]
        )["metric_value"]
        .agg(
            observations="count",
            mean="mean",
            median="median",
            std="std",
            minimum="min",
            maximum="max"
        )
        .reset_index()
    )

    return result


def fundamental_missingness(
    latest,
    instruments
):

    matrix = latest.pivot_table(
        index="ticker",
        columns="canonical_metric",
        values="metric_value",
        aggfunc="first"
    )

    matrix = matrix.reindex(
        instruments["ticker"]
    )

    return matrix.isna().astype(int)


def statement_period_alignment(latest):

    dates = (
        latest[
            [
                "ticker",
                "statement_type",
                "reporting_date"
            ]
        ]
        .drop_duplicates()
        .pivot(
            index="ticker",
            columns="statement_type",
            values="reporting_date"
        )
    )

    required = [
        "INCOME",
        "BALANCE_SHEET",
        "CASH_FLOW"
    ]

    dates = dates.reindex(columns=required)

    dates["all_statements_available"] = (
        dates[required].notna().all(axis=1)
    )

    dates["same_reporting_date"] = (
        dates["all_statements_available"]
        &
        dates[required].nunique(axis=1).eq(1)
    )

    return dates.reset_index()
