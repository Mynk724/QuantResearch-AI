
import numpy as np
import pandas as pd

from analytics.momentum_factors import trailing_momentum

from analytics.statistical_research import (
    information_coefficient
)

FACTOR_NAMES = [
    "reversal_5d",
    "reversal_10d",
    "reversal_21d",
    "residual_momentum_63d",
    "residual_momentum_126d",
    "residual_momentum_252d",
    "volume_surprise",
    "volume_confirmed_momentum",
    "liquidity_score",
    "moving_average_reversal"
]


def finite_series(values):

    values = pd.to_numeric(
        values, errors="coerce"
    ).astype(float)

    return values.where(np.isfinite(values))


def reversal(returns, window):

    return -trailing_momentum(
        returns, window
    )


def lagged_market_beta(
    stock, market, window=63
):

    stock = finite_series(stock)
    market = finite_series(market)

    valid = stock.notna() & market.notna()

    stock = stock.where(valid)
    market = market.where(valid)

    covariance = stock.rolling(
        window, min_periods=window
    ).cov(market)

    variance = market.rolling(
        window, min_periods=window
    ).var()

    return (
        covariance / variance.where(
            variance > 1e-12
        )
    ).shift(1)


def residual_returns(
    stock, market, window=63
):

    beta = lagged_market_beta(
        stock, market, window
    )

    # Market-adjusted return, without intercept.
    # This is not a complete multifactor residual.

    return stock - beta * market


def residual_momentum(
    residual, window
):

    return residual.rolling(
        window, min_periods=window
    ).sum()


def volume_surprise(volume, window=21):

    volume = finite_series(volume)

    volume = volume.where(volume > 0)

    historical_mean = volume.shift(1).rolling(
        window, min_periods=window
    ).mean()

    return np.log(
        volume / historical_mean.where(
            historical_mean > 0
        )
    )


def liquidity_score(
    returns, close, volume, window=21
):

    close = finite_series(close)
    volume = finite_series(volume)

    traded_value = (
        close.where(close > 0)
        * volume.where(volume > 0)
    )

    illiquidity = (
        returns.abs()
        / traded_value.where(traded_value > 0)
    )

    return -illiquidity.rolling(
        window, min_periods=window
    ).mean()


def moving_average_reversal(
    close, window=21
):

    close = finite_series(close)
    close = close.where(close > 0)

    average = close.rolling(
        window, min_periods=window
    ).mean()

    return -(close / average - 1)


def build_company_factors(frame):

    frame = frame.sort_values(
        "trade_date"
    ).copy()

    returns = finite_series(
        frame["factor_return"]
    )

    market = finite_series(
        frame["market_return"]
    )

    for window in [5, 10, 21]:

        frame[f"reversal_{window}d"] = (
            reversal(returns, window)
        )

    residual = residual_returns(
        returns, market
    )

    for window in [63, 126, 252]:

        frame[
            f"residual_momentum_{window}d"
        ] = residual_momentum(
            residual, window
        )

    frame["volume_surprise"] = (
        volume_surprise(frame["volume"])
    )

    frame["volume_confirmed_momentum"] = (
        trailing_momentum(returns, 21)
        * frame["volume_surprise"].clip(
            lower=0, upper=3
        )
    )

    frame["liquidity_score"] = liquidity_score(
        returns,
        frame["close"],
        frame["volume"]
    )

    frame["moving_average_reversal"] = (
        moving_average_reversal(
            frame["adjusted_close"]
        )
    )

    return frame


def rank_factor(values, minimum=20):

    values = finite_series(values)

    n = values.notna().sum()

    if n < minimum or values.nunique() < 2:

        return pd.Series(
            np.nan, index=values.index
        )

    return (
        values.rank(method="average") - 1
    ) / (n - 1)


def select_factors(
    historical_ic,
    correlation,
    minimum_dates=60,
    minimum_ic=0.01,
    maximum_correlation=0.80,
    maximum_factors=4
):

    counts = historical_ic.count()
    means = historical_ic.mean()

    eligible = means.loc[
        counts.ge(minimum_dates)
        & means.ge(minimum_ic)
    ].sort_values(ascending=False)

    selected = []

    for factor in eligible.index:

        if all(
            pd.notna(correlation.loc[factor, old])
            and abs(
                correlation.loc[factor, old]
            ) < maximum_correlation
            for old in selected
        ):

            selected.append(factor)

        if len(selected) >= maximum_factors:
            break

    if not selected:
        return {}

    # Shrink towards equal weights.
    # Prevent one noisy historical estimate
    # from dominating the composite.

    strength = eligible.loc[selected]

    raw_weights = strength / strength.sum()

    weights = (
        0.5 * raw_weights
        + 0.5 / len(selected)
    )

    return weights.to_dict()


def weighted_score(frame, weights):

    if not weights:

        return pd.Series(
            np.nan, index=frame.index
        )

    if (
        any(weight < 0 for weight in weights.values())
        or not np.isclose(
            sum(weights.values()), 1
        )
    ):
        raise ValueError("Invalid factor weights")

    columns = list(weights)

    values = frame[columns]

    return values.mul(
        pd.Series(weights)
    ).sum(
        axis=1,
        min_count=len(columns)
    )
