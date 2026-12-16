
import numpy as np
import pandas as pd

from analytics.momentum_factors import (
    cross_sectional_rank
)

VALUE_METRICS = {
    "earnings_yield_proxy": 1,
    "book_to_price_proxy": 1,
    "fcf_yield_proxy": 1
}

QUALITY_METRICS = {
    "roe": 1,
    "roa": 1,
    "roce_proxy": 1,
    "cash_conversion": 1,
    "debt_to_equity": -1
}

FINANCIAL_QUALITY_METRICS = {
    "roe": 1,
    "roa": 1,
    "equity_to_assets": 1
}

RISK_METRICS = {
    "volatility_21d": -1,
    "volatility_63d": -1,
    "volatility_252d": -1,
    "downside_deviation_63d": -1
}

WEIGHTS = {
    "momentum_score": 0.25,
    "value_score": 0.25,
    "quality_score": 0.25,
    "low_volatility_score": 0.25
}


def clean_numeric(values):

    values = pd.to_numeric(
        values, errors="coerce"
    ).astype(float)

    return values.where(np.isfinite(values))


def safe_ratio(numerator, denominator):

    numerator = clean_numeric(numerator)
    denominator = clean_numeric(denominator)

    result = numerator / denominator.where(
        denominator.gt(0)
    )

    return result.where(np.isfinite(result))


def rolling_volatility(returns, window):

    values = clean_numeric(returns)
    values = values.where(values.gt(-1))

    return values.rolling(
        window, min_periods=window
    ).std(ddof=1) * np.sqrt(252)


def downside_deviation(returns, window):

    values = clean_numeric(returns)
    values = values.where(values.gt(-1))

    squared = values.clip(upper=0).pow(2)

    return np.sqrt(
        squared.rolling(
            window, min_periods=window
        ).mean() * 252
    )


def rolling_beta(stock, benchmark, window=252):

    stock = clean_numeric(stock)
    benchmark = clean_numeric(benchmark)

    valid = stock.notna() & benchmark.notna()

    stock = stock.where(valid)
    benchmark = benchmark.where(valid)

    covariance = stock.rolling(
        window, min_periods=window
    ).cov(benchmark)

    variance = benchmark.rolling(
        window, min_periods=window
    ).var(ddof=1)

    return safe_ratio(covariance, variance)


def directed_rank(values, direction=1, minimum=10):

    if direction not in (-1, 1):
        raise ValueError("Invalid rank direction")

    return cross_sectional_rank(
        clean_numeric(values) * direction,
        minimum=minimum
    )


def dimension_score(frame, columns, minimum_fraction=1.0):

    if not columns:
        raise ValueError("No dimension metrics")

    required = int(
        np.ceil(len(columns) * minimum_fraction)
    )

    values = frame[columns]

    coverage = values.notna().sum(axis=1)

    return values.mean(axis=1).where(
        coverage.ge(required)
    )


def weighted_composite(frame, weights):

    if not np.isclose(sum(weights.values()), 1):
        raise ValueError("Weights must sum to one")

    if any(weight < 0 for weight in weights.values()):
        raise ValueError("Negative weight")

    columns = list(weights)

    values = frame[columns]

    complete = values.notna().all(axis=1)

    result = sum(
        values[name] * weight
        for name, weight in weights.items()
    )

    return result.where(complete)


def build_risk_factors(panel, benchmark):

    panel = panel.copy()
    benchmark = benchmark.copy()

    panel["trade_date"] = pd.to_datetime(
        panel["trade_date"]
    ).dt.normalize()

    benchmark["trade_date"] = pd.to_datetime(
        benchmark["trade_date"]
    ).dt.normalize()

    benchmark = benchmark.sort_values("trade_date")

    if benchmark["trade_date"].duplicated().any():
        raise ValueError("Duplicate benchmark dates")

    benchmark["benchmark_return"] = (
        benchmark["close"].pct_change(
            fill_method=None
        )
    )

    panel = panel.merge(
        benchmark[["trade_date", "benchmark_return"]],
        on="trade_date",
        how="left",
        validate="many_to_one"
    )

    frames = []

    for ticker, group in panel.groupby("ticker"):

        group = group.sort_values(
            "trade_date"
        ).copy()

        values = group["factor_return"]

        for window in (21, 63, 252):

            group[f"volatility_{window}d"] = (
                rolling_volatility(values, window)
            )

        group["downside_deviation_63d"] = (
            downside_deviation(values, 63)
        )

        group["beta_252d"] = rolling_beta(
            values,
            group["benchmark_return"],
            252
        )

        group["risk_adjusted_momentum"] = safe_ratio(
            group["momentum_12_1"],
            group["volatility_252d"]
        )

        frames.append(group)

    output = pd.concat(
        frames, ignore_index=True
    )

    for metric, direction in RISK_METRICS.items():

        output[f"{metric}_rank"] = (
            output.groupby("trade_date")[metric]
            .transform(
                lambda x: directed_rank(x, direction)
            )
        )

    output["risk_adjusted_momentum_rank"] = (
        output.groupby("trade_date")[
            "risk_adjusted_momentum"
        ].transform(directed_rank)
    )

    output["momentum_score"] = dimension_score(
        output,
        ["momentum_6_1_rank", "momentum_12_1_rank"]
    )

    output["low_volatility_score"] = dimension_score(
        output,
        [
            "volatility_63d_rank",
            "volatility_252d_rank",
            "downside_deviation_63d_rank"
        ]
    )

    output["historical_price_composite"] = (
        weighted_composite(
            output,
            {
                "momentum_score": 0.5,
                "low_volatility_score": 0.5
            }
        )
    )

    return output


def build_fundamental_scores(valuation):

    frame = valuation.copy()

    if frame["ticker"].duplicated().any():
        raise ValueError("Duplicate valuation tickers")

    frame["book_to_price_proxy"] = safe_ratio(
        pd.Series(1.0, index=frame.index),
        frame["pb_proxy_multiple"]
    )

    frame["value_score"] = np.nan
    frame["quality_score"] = np.nan
    frame["value_metric_coverage"] = 0.0
    frame["quality_metric_coverage"] = 0.0

    eligible = (
        frame["currency_consistent"].eq(True)
        & frame["statement_categories"].eq(3)
    )

    for financial in (True, False):

        mask = (
            eligible
            & frame["financial_services"].eq(financial)
        )

        group = frame.loc[mask].copy()

        if group.empty:
            continue

        value_metrics = (
            {
                "earnings_yield_proxy": 1,
                "book_to_price_proxy": 1
            }
            if financial else VALUE_METRICS
        )

        quality_metrics = (
            FINANCIAL_QUALITY_METRICS
            if financial else QUALITY_METRICS
        )

        value_ranks = []
        quality_ranks = []

        for metric, direction in value_metrics.items():

            name = f"value_rank_{metric}"

            values = group[metric].where(
                group["valuation_status"].eq("AVAILABLE")
            )

            group[name] = directed_rank(
                values, direction, minimum=4
            )

            value_ranks.append(name)

        for metric, direction in quality_metrics.items():

            name = f"quality_rank_{metric}"

            values = group[metric]

            if metric == "debt_to_equity":
                values = values.where(values.ge(0))

            group[name] = directed_rank(
                values, direction, minimum=4
            )

            quality_ranks.append(name)

        # Fixed metric sets within each broad group.
        # No silent redistribution of missing weights.

        frame.loc[group.index, "value_score"] = (
            dimension_score(group, value_ranks)
        )

        frame.loc[group.index, "quality_score"] = (
            dimension_score(group, quality_ranks)
        )

        frame.loc[
            group.index, "value_metric_coverage"
        ] = group[value_ranks].notna().mean(axis=1)

        frame.loc[
            group.index, "quality_metric_coverage"
        ] = group[quality_ranks].notna().mean(axis=1)

    frame["score_group"] = np.where(
        frame["financial_services"],
        "FINANCIAL_SERVICES",
        "NON_FINANCIAL"
    )

    return frame


def combine_current_scores(latest, fundamentals):

    fields = [
        "ticker",
        "score_group",
        "value_score",
        "quality_score",
        "value_metric_coverage",
        "quality_metric_coverage",
        "valuation_date",
        "reporting_date"
    ]

    result = latest.merge(
        fundamentals[fields],
        on="ticker",
        how="left",
        validate="one_to_one"
    )

    # Do not mix price signals with a different
    # valuation snapshot date.

    same_date = (
        pd.to_datetime(result["trade_date"]).dt.normalize()
        == pd.to_datetime(
            result["valuation_date"]
        ).dt.normalize()
    )

    result["current_multifactor_score"] = (
        weighted_composite(result, WEIGHTS)
        .where(same_date)
    )

    result["current_group_rank"] = (
        result.groupby("score_group")[
            "current_multifactor_score"
        ].rank(ascending=False, method="min")
    )

    result["composite_status"] = np.where(
        result["current_multifactor_score"].notna(),
        "AVAILABLE",
        "INSUFFICIENT_OR_MISALIGNED_INPUTS"
    )

    return result
