
import numpy as np
import pandas as pd

MIN_HISTORY = 252
MIN_VALID_SESSIONS = 240
MIN_MEDIAN_VALUE = 1_000_000
MAX_ZERO_VOLUME_RATE = 0.10
MAX_EXTREME_RETURN = 0.50

WINDOWS = [5, 10, 21, 63, 126, 252]


def safe_divide(a, b):

    result = a / b.where(
        b.abs().gt(1e-12)
    )

    return result.replace(
        [np.inf, -np.inf],
        np.nan
    )

def reconstruct_eligibility(frame, calendar):

    frame = frame.copy()

    frame["trade_date"] = pd.to_datetime(
        frame["trade_date"]
    ).dt.normalize()

    frame = frame.sort_values(
        "trade_date"
    )

    if frame["trade_date"].duplicated().any():

        raise ValueError(
            "Duplicate source trading dates"
        )

    ticker = str(
        frame["ticker"].iloc[0]
    )

    first_date = frame[
        "trade_date"
    ].min()

    # Do not use the last observed date to determine
    # historical eligibility.

    dates = calendar[
        calendar >= first_date
    ]

    data = frame.set_index(
        "trade_date"
    ).reindex(dates)

    data.index.name = "trade_date"

    data["ticker"] = ticker

    adj = pd.to_numeric(
        data["adj_close"],
        errors="coerce"
    )

    close = pd.to_numeric(
        data["close"],
        errors="coerce"
    )

    volume = pd.to_numeric(
        data["volume"],
        errors="coerce"
    )

    observed = (
        adj.notna()
        & close.notna()
        & volume.notna()
        & np.isfinite(adj)
        & np.isfinite(close)
        & np.isfinite(volume)
        & adj.gt(0)
        & close.gt(0)
        & volume.ge(0)
    )

    adj = adj.where(observed)

    daily_return = adj.pct_change(
        fill_method=None
    )

    valid_return = (
        daily_return.notna()
        & np.isfinite(daily_return)
    )

    extreme = (
        daily_return.abs()
        .gt(MAX_EXTREME_RETURN)
        .fillna(False)
    )

    zero_volume = (
        observed & volume.eq(0)
    )

    traded_value = (
        close*volume
    ).where(observed)

    median_value_21 = traded_value.rolling(
        21,
        min_periods=15
    ).median()

    observed_252 = observed.astype(
        int
    ).rolling(
        252,
        min_periods=252
    ).sum()

    valid_returns_252 = valid_return.astype(
        int
    ).rolling(
        252,
        min_periods=252
    ).sum()

    extreme_252 = extreme.astype(
        int
    ).rolling(
        252,
        min_periods=252
    ).sum()

    zero_rate_21 = zero_volume.astype(
        float
    ).rolling(
        21,
        min_periods=21
    ).mean()

    elapsed_sessions = pd.Series(
        np.arange(1, len(data)+1),
        index=data.index
    )

    eligible = (
        observed
        & volume.gt(0)
        & elapsed_sessions.ge(MIN_HISTORY)
        & observed_252.ge(MIN_VALID_SESSIONS)
        & valid_returns_252.ge(
            MIN_VALID_SESSIONS-1
        )
        & median_value_21.ge(MIN_MEDIAN_VALUE)
        & zero_rate_21.le(MAX_ZERO_VOLUME_RATE)
        & extreme_252.eq(0)
    )

    output = pd.DataFrame({
        "ticker": ticker,
        "adj_close": adj,
        "close": close,
        "volume": volume,
        "observed_price": observed,
        "daily_return": daily_return,
        "extreme_return_observed": extreme,
        "median_traded_value_21": median_value_21,
        "observed_sessions_252": observed_252,
        "valid_returns_252": valid_returns_252,
        "extreme_returns_252": extreme_252,
        "zero_volume_rate_21": zero_rate_21,
        "elapsed_sessions": elapsed_sessions,
        "causal_eligible": eligible
    })

    if "exploratory_eligible" in data:

        output["previous_eligible"] = (
            data["exploratory_eligible"]
            .eq(True)
        )

    else:

        output["previous_eligible"] = False

    return output.reset_index()

def calculate_features(frame, market_return):

    frame = frame.sort_values(
        "trade_date"
    ).set_index("trade_date")

    price = pd.to_numeric(
        frame["adj_close"],
        errors="coerce"
    )

    close = pd.to_numeric(
        frame["close"],
        errors="coerce"
    )

    volume = pd.to_numeric(
        frame["volume"],
        errors="coerce"
    )

    returns = price.pct_change(
        fill_method=None
    )

    market = market_return.reindex(
        frame.index
    )

    excess = returns-market

    traded_value = close*volume

    traded_value = traded_value.where(
        traded_value.gt(0)
    )

    features = {}

    # 48 features:
    # 8 feature families x 6 lookback windows.

    for w in WINDOWS:

        rolling = returns.rolling(
            w,
            min_periods=w
        )

        average_price = price.rolling(
            w,
            min_periods=w
        ).mean()

        downside = returns.clip(
            upper=0
        )

        rolling_max = price.rolling(
            w,
            min_periods=w
        ).max()

        features[f"momentum_{w}"] = (
            price/price.shift(w)-1
        )

        features[f"sma_distance_{w}"] = (
            safe_divide(
                price,
                average_price
            )-1
        )

        features[f"volatility_{w}"] = (
            rolling.std()*np.sqrt(252)
        )

        features[
            f"downside_volatility_{w}"
        ] = np.sqrt(
            downside.pow(2).rolling(
                w,
                min_periods=w
            ).mean()*252
        )

        features[f"drawdown_{w}"] = (
            safe_divide(
                price,
                rolling_max
            )-1
        )

        positive = (
            returns.gt(0)
            .astype(float)
            .where(returns.notna())
        )

        features[
            f"positive_return_rate_{w}"
        ] = positive.rolling(
            w,
            min_periods=w
        ).mean()

        features[
            f"amihud_illiquidity_{w}"
        ] = safe_divide(
            returns.abs(),
            traded_value
        ).rolling(
            w,
            min_periods=w
        ).mean()

        features[
            f"relative_volume_{w}"
        ] = safe_divide(
            volume,
            volume.rolling(
                w,
                min_periods=w
            ).mean()
        )

    # 24 features:
    # 6 market-relative families x 4 windows.

    for w in [21, 63, 126, 252]:

        covariance = returns.rolling(
            w,
            min_periods=w
        ).cov(market)

        market_variance = market.rolling(
            w,
            min_periods=w
        ).var()

        beta = safe_divide(
            covariance,
            market_variance
        )

        correlation = returns.rolling(
            w,
            min_periods=w
        ).corr(market)

        asset_variance = returns.rolling(
            w,
            min_periods=w
        ).var()

        residual_variance = (
            asset_variance
            - safe_divide(
                covariance.pow(2),
                market_variance
            )
        ).clip(lower=0)

        features[f"market_beta_{w}"] = beta

        features[
            f"market_correlation_{w}"
        ] = correlation

        features[
            f"idiosyncratic_volatility_{w}"
        ] = np.sqrt(
            residual_variance*252
        )

        features[
            f"mean_excess_return_{w}"
        ] = excess.rolling(
            w,
            min_periods=w
        ).mean()

        features[
            f"return_skewness_{w}"
        ] = returns.rolling(
            w,
            min_periods=w
        ).skew()

        features[
            f"return_kurtosis_{w}"
        ] = returns.rolling(
            w,
            min_periods=w
        ).kurt()

    # 9 additional technical features.

    delta = price.diff()

    gains = delta.clip(lower=0)

    losses = -delta.clip(upper=0)

    avg_gain = gains.rolling(
        14,
        min_periods=14
    ).mean()

    avg_loss = losses.rolling(
        14,
        min_periods=14
    ).mean()

    total_movement = avg_gain+avg_loss

    features["rsi_14"] = (
        100*safe_divide(
            avg_gain,
            total_movement
        )
    )

    for w in [21, 63, 126]:

        features[
            f"price_zscore_{w}"
        ] = safe_divide(
            price-price.rolling(
                w,
                min_periods=w
            ).mean(),
            price.rolling(
                w,
                min_periods=w
            ).std()
        )

    features[
        "momentum_12m_skip_1m"
    ] = (
        price.shift(21)
        / price.shift(252)-1
    )

    features[
        "volatility_ratio_21_126"
    ] = safe_divide(
        features["volatility_21"],
        features["volatility_126"]
    )

    features[
        "momentum_difference_21_126"
    ] = (
        features["momentum_21"]
        - features["momentum_126"]
    )

    features["reversal_5"] = (
        -features["momentum_5"]
    )

    features["reversal_21"] = (
        -features["momentum_21"]
    )

    result = pd.DataFrame(
        features,
        index=frame.index
    )

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result

def alt_safe_divide(a, b):
    return a / b.where(b.abs() > 1e-12)

def alternative_features(stock, market_return):

    stock = stock.sort_values(
        "trade_date"
    ).set_index("trade_date")

    stock = stock.reindex(market_return.index)

    r = stock["daily_return"].astype(float)

    volume = stock["volume"].where(
        stock["volume"] >= 0
    ).astype(float)

    traded_value = (
        stock["close"].astype(float) * volume
    )

    r_lag = r.shift(1)
    m_lag = market_return.shift(1)

    paired = r_lag.notna() & m_lag.notna()

    r_hist = r_lag.where(paired)
    m_hist = m_lag.where(paired)

    beta = alt_safe_divide(
        r_hist.rolling(
            126, min_periods=100
        ).cov(m_hist),
        m_hist.rolling(
            126, min_periods=100
        ).var()
    )

    intercept = (
        r_hist.rolling(
            126, min_periods=100
        ).mean()
        - beta * m_hist.rolling(
            126, min_periods=100
        ).mean()
    )

    residual = r - intercept - beta * market_return

    positive_value = traded_value.where(
        traded_value > 0
    )

    illiquidity = alt_safe_divide(
        r.abs(), positive_value
    )

    output = pd.DataFrame(
        index=market_return.index
    )

    output["alt_residual_momentum_126"] = (
        residual.rolling(
            126, min_periods=126
        ).sum()
    )

    output["alt_illiquidity_change"] = (
        alt_safe_divide(
            illiquidity.rolling(
                21, min_periods=21
            ).mean(),
            illiquidity.shift(21).rolling(
                63, min_periods=50
            ).mean()
        ) - 1
    )

    return output.replace(
        [np.inf, -np.inf], np.nan
    ).astype("float32")


def market_regimes(benchmark, artifact):

    spec = artifact["regime_definition"]

    price = benchmark["benchmark_adj_close"]
    returns = benchmark["benchmark_return"]

    lag = spec["information_lag"]

    trend = price.pct_change(
        spec["trend_window"],
        fill_method=None
    ).shift(lag)

    volatility = returns.rolling(
        spec["volatility_window"]
    ).std().mul(np.sqrt(252)).shift(lag)

    threshold = volatility.rolling(
        spec["threshold_window"],
        min_periods=spec[
            "minimum_threshold_history"
        ]
    ).quantile(
        spec["threshold_quantile"]
    ).shift(lag)

    known = (
        trend.notna()
        & volatility.notna()
        & threshold.notna()
    )

    return pd.Series(
        np.select(
            [
                known & volatility.gt(threshold),
                known & trend.ge(0),
                known & trend.lt(0)
            ],
            ["stress", "expansion", "defensive"],
            default="unknown"
        ),
        index=benchmark.index
    )


def frozen_predictions(panel, regimes, artifact):

    panel = panel.sort_values(
        ["trade_date", "ticker"]
    ).reset_index(drop=True).copy()

    controls = artifact["controls"]
    selected = artifact["selected_features"]

    required = list(dict.fromkeys(
        controls + selected
    ))

    ranked = panel.groupby(
        "trade_date"
    )[required].rank(
        pct=True, method="average"
    ).astype("float32")

    residuals = np.full(
        (len(panel), len(selected)),
        np.nan,
        dtype=np.float32
    )

    for date, indices in panel.groupby(
        "trade_date", sort=False
    ).indices.items():

        idx = np.asarray(indices)

        C = ranked.iloc[idx][controls].to_numpy(
            dtype=float
        )

        F = ranked.iloc[idx][selected].to_numpy(
            dtype=float
        )

        control_valid = np.isfinite(C).all(axis=1)

        for j, feature in enumerate(selected):

            valid = (
                control_valid
                & np.isfinite(F[:, j])
            )

            if valid.sum() < 50:
                continue

            X = np.column_stack([
                np.ones(valid.sum()),
                C[valid]
            ])

            if np.linalg.matrix_rank(X) < X.shape[1]:
                continue

            coefficients = np.linalg.lstsq(
                X, F[valid, j], rcond=None
            )[0]

            residuals[idx[valid], j] = (
                F[valid, j] - X @ coefficients
            )

    residual_frame = pd.DataFrame(
        residuals, columns=selected
    )

    residual_ranks = residual_frame.groupby(
        panel["trade_date"]
    ).rank(
        pct=True, method="average"
    )

    for feature in selected:

        if artifact["directions"][feature] < 0:

            residual_ranks[feature] = (
                1-residual_ranks[feature]
            )

    incremental = residual_ranks.mean(
        axis=1, skipna=False
    )

    baseline = (
        1-ranked[artifact["baseline_feature"]]
    )

    regime = panel["trade_date"].map(
        regimes
    ).fillna("unknown")

    allocation = regime.map(
        artifact["regime_allocations"]
    ).astype(float)

    score = (
        (1-allocation)*baseline
        + allocation*incremental
    )

    return pd.DataFrame({
        "trade_date": panel["trade_date"],
        "ticker": panel["ticker"],
        "regime": regime,
        "original_baseline": baseline,
        "incremental_alpha": incremental,
        "accepted_score": score
    })
