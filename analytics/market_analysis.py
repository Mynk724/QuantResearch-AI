
import numpy as np
import pandas as pd

from scipy import stats


TRADING_DAYS = 252


def annualized_volatility(returns):

    values = pd.Series(
        returns,
        dtype=float
    ).dropna()

    if len(values) < 2:

        return np.nan

    return float(
        values.std(ddof=1)
        * np.sqrt(TRADING_DAYS)
    )


def maximum_drawdown(prices):

    values = pd.Series(
        prices,
        dtype=float
    )

    if (
        values.empty
        or values.isna().any()
        or (values <= 0).any()
        or not np.isfinite(values).all()
    ):

        return np.nan

    drawdown = (
        values / values.cummax() - 1
    )

    return float(drawdown.min())


def historical_var(returns, confidence=0.95):

    values = pd.Series(
        returns,
        dtype=float
    ).dropna()

    if not 0 < confidence < 1:

        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    if len(values) < 100:

        return np.nan

    # Positive value represents a loss threshold.

    return float(
        -values.quantile(1 - confidence)
    )


def historical_cvar(returns, confidence=0.95):

    values = pd.Series(
        returns,
        dtype=float
    ).dropna()

    if not 0 < confidence < 1:

        raise ValueError(
            "Confidence must be between 0 and 1"
        )

    if len(values) < 100:

        return np.nan

    threshold = values.quantile(
        1 - confidence
    )

    tail = values[values <= threshold]

    return float(-tail.mean())


def benchmark_statistics(frame):

    paired = frame[
        [
            "stock_price_return",
            "benchmark_price_return"
        ]
    ].dropna()

    if len(paired) < 60:

        return {
            "beta": np.nan,
            "correlation": np.nan,
            "paired_observations": len(paired)
        }

    stock = paired["stock_price_return"]
    benchmark = paired["benchmark_price_return"]

    variance = benchmark.var(ddof=1)

    beta = (
        stock.cov(benchmark) / variance
        if variance > 0
        else np.nan
    )

    return {
        "beta": float(beta),
        "correlation": (
            float(stock.corr(benchmark))
            if variance > 0 and stock.var(ddof=1) > 0
            else np.nan
        ),
        "paired_observations": len(paired)
    }


def market_summary(
    prices,
    returns,
    aligned_returns
):

    records = []

    return_groups = {
        ticker: group
        for ticker, group in returns.groupby("ticker")
    }

    aligned_groups = {
        ticker: group
        for ticker, group in aligned_returns.groupby("ticker")
    }

    for ticker, group in prices.groupby("ticker"):

        group = group.sort_values("trade_date")

        r = return_groups[ticker].sort_values(
            "trade_date"
        )

        values = r["research_return"].dropna()

        expected = max(len(group) - 1, 0)

        missing_intervals = max(
            expected - len(values),
            0
        )

        pending = int(
            (
                r["verification_status"]
                == "PENDING_VERIFICATION"
            ).sum()
        )

        # Path-dependent metrics are withheld whenever
        # return intervals are missing or anomalies
        # remain unverified.

        path_eligible = (
            missing_intervals == 0
            and pending == 0
            and len(group) >= 2
        )

        total_return = np.nan
        cagr = np.nan
        drawdown = np.nan

        if path_eligible:

            first = group["adjusted_close"].iloc[0]
            last = group["adjusted_close"].iloc[-1]

            total_return = last / first - 1

            years = (
                group["trade_date"].iloc[-1]
                - group["trade_date"].iloc[0]
            ).days / 365.25

            if years >= 1:

                cagr = (
                    (last / first) ** (1 / years)
                    - 1
                )

            drawdown = maximum_drawdown(
                group["adjusted_close"]
            )

        jb_stat = np.nan
        jb_pvalue = np.nan

        if len(values) >= 100:

            jb = stats.jarque_bera(values)

            jb_stat = float(jb.statistic)
            jb_pvalue = float(jb.pvalue)

        aligned = aligned_groups.get(
            ticker,
            pd.DataFrame(columns=[
                "stock_price_return",
                "benchmark_price_return"
            ])
        )

        benchmark = benchmark_statistics(
            aligned
        )

        records.append({

            "ticker": ticker,

            "first_date": group["trade_date"].iloc[0],
            "last_date": group["trade_date"].iloc[-1],

            "price_observations": len(group),
            "return_observations": len(values),

            "missing_return_intervals": missing_intervals,
            "pending_anomalies": pending,

            "latest_close": group["close"].iloc[-1],

            "average_daily_volume": group["volume"].mean(),

            "mean_daily_return": values.mean(),

            "median_daily_return": values.median(),

            "annualized_volatility": (
                annualized_volatility(values)
            ),

            "total_return": total_return,
            "cagr": cagr,
            "maximum_drawdown": drawdown,

            "positive_return_fraction": (
                float((values > 0).mean())
                if len(values)
                else np.nan
            ),

            "skewness": (
                values.skew()
                if len(values) >= 3
                else np.nan
            ),

            "excess_kurtosis": (
                values.kurt()
                if len(values) >= 4
                else np.nan
            ),

            "jarque_bera_statistic": jb_stat,
            "jarque_bera_pvalue": jb_pvalue,

            "historical_var_95": (
                historical_var(values)
            ),

            "historical_cvar_95": (
                historical_cvar(values)
            ),

            "beta": benchmark["beta"],

            "benchmark_correlation": (
                benchmark["correlation"]
            ),

            "paired_observations": (
                benchmark["paired_observations"]
            ),

            "path_metrics_eligible": path_eligible,

            "research_status": (
                "PROVISIONAL_ANOMALIES"
                if pending > 0
                else "INCOMPLETE_RETURNS"
                if missing_intervals > 0
                else "NO_REGISTERED_ISSUES"
            )
        })

    return pd.DataFrame(records)
