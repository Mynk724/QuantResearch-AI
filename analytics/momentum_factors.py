
import numpy as np
import pandas as pd

MOMENTUM_WINDOWS = {
    "momentum_1m": (21, 0),
    "momentum_3m": (63, 0),
    "momentum_6m": (126, 0),
    "momentum_12m": (252, 0),
    "momentum_12_1": (252, 21),
    "momentum_6_1": (126, 21)
}

FORWARD_WINDOWS = (5, 21, 63)


def trailing_momentum(returns, lookback, skip=0):

    if not isinstance(lookback, int):
        raise ValueError("Invalid lookback")

    if not isinstance(skip, int):
        raise ValueError("Invalid skip")

    if lookback <= skip or skip < 0:
        raise ValueError("Invalid momentum window")

    values = pd.to_numeric(
        returns, errors="coerce"
    ).astype(float)

    values = values.where(
        np.isfinite(values) & values.gt(-1)
    )

    log_returns = np.log1p(values)

    window = lookback - skip

    result = np.expm1(
        log_returns.shift(skip).rolling(
            window,
            min_periods=window
        ).sum()
    )

    return result.where(np.isfinite(result))


def forward_return(returns, horizon):

    if not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("Invalid forward horizon")

    values = pd.to_numeric(
        returns, errors="coerce"
    ).astype(float)

    values = values.where(
        np.isfinite(values) & values.gt(-1)
    )

    result = np.expm1(
        np.log1p(values).rolling(
            horizon,
            min_periods=horizon
        ).sum().shift(-horizon)
    )

    return result.where(np.isfinite(result))


def build_factor_panel(
    prices,
    returns,
    benchmark,
    instruments
):

    prices = prices.copy()
    returns = returns.copy()
    benchmark = benchmark.copy()

    for frame in [prices, returns, benchmark]:
        frame["trade_date"] = pd.to_datetime(
            frame["trade_date"]
        ).dt.normalize()

    for frame in [prices, returns]:

        if frame.duplicated(
            ["ticker", "trade_date"]
        ).any():
            raise ValueError("Duplicate market keys")

    if benchmark["trade_date"].duplicated().any():
        raise ValueError("Duplicate benchmark dates")

    calendar = pd.DatetimeIndex(
        benchmark["trade_date"].sort_values()
    )

    frames = []

    for ticker in instruments["ticker"]:

        stock = prices.loc[
            prices["ticker"].eq(ticker)
        ].sort_values("trade_date")

        if stock.empty:
            continue

        stock_returns = returns.loc[
            returns["ticker"].eq(ticker)
        ].copy()

        stock = stock.merge(
            stock_returns[
                [
                    "trade_date",
                    "research_return",
                    "verification_status"
                ]
            ],
            on="trade_date",
            how="left",
            validate="one_to_one"
        )

        dates = calendar[
            (calendar >= stock["trade_date"].min())
            & (calendar <= stock["trade_date"].max())
        ]

        stock = stock.set_index(
            "trade_date"
        ).reindex(dates)

        stock.index.name = "trade_date"

        stock["ticker"] = ticker

        stock["price_available"] = (
            stock["adjusted_close"].notna()
        )

        previous_available = (
            stock["price_available"].shift(
                1, fill_value=False
            )
        )

        # A return spanning a missing trading session
        # is not treated as a valid daily return.

        valid = (
            stock["price_available"]
            & previous_available
            & stock["verification_status"].ne(
                "PENDING_VERIFICATION"
            )
        )

        stock["factor_return"] = (
            stock["research_return"].where(valid)
        )

        for name, (lookback, skip) in (
            MOMENTUM_WINDOWS.items()
        ):

            stock[name] = trailing_momentum(
                stock["factor_return"],
                lookback,
                skip
            ).where(stock["price_available"])

        for horizon in FORWARD_WINDOWS:

            stock[f"forward_return_{horizon}d"] = (
                forward_return(
                    stock["factor_return"],
                    horizon
                ).where(stock["price_available"])
            )

            stock[f"label_end_{horizon}d"] = (
                pd.Series(
                    stock.index,
                    index=stock.index
                ).shift(-horizon)
            )

        frames.append(stock.reset_index())

    if not frames:
        raise ValueError("Empty factor universe")

    panel = pd.concat(
        frames, ignore_index=True
    )

    metadata = instruments[
        ["ticker", "company_name", "industry"]
    ]

    panel = panel.merge(
        metadata,
        on="ticker",
        how="left",
        validate="many_to_one"
    )

    return panel.sort_values(
        ["ticker", "trade_date"]
    ).reset_index(drop=True)


def cross_sectional_rank(values, minimum=10):

    values = pd.to_numeric(
        values, errors="coerce"
    )

    values = values.where(np.isfinite(values))

    if values.notna().sum() < minimum:
        return pd.Series(
            np.nan, index=values.index
        )

    count = values.notna().sum()

    return (
        values.rank(method="average") - 1
    ) / (count - 1)


def add_momentum_ranks(panel):

    output = panel.copy()

    for name in MOMENTUM_WINDOWS:

        output[f"{name}_rank"] = (
            output.groupby("trade_date")[name]
            .transform(cross_sectional_rank)
        )

    return output
