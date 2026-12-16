
import numpy as np
import pandas as pd
import statsmodels.api as sm

from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

MIN_CROSS_SECTION = 20
MIN_INFERENCE_DATES = 60
BOOTSTRAP_DRAWS = 2000
HORIZONS = (5, 21, 63)

FACTOR_DIRECTIONS = {
    "momentum_1m": 1,
    "momentum_3m": 1,
    "momentum_6m": 1,
    "momentum_12m": 1,
    "momentum_12_1": 1,
    "momentum_6_1": 1,
    "volatility_21d": -1,
    "volatility_63d": -1,
    "volatility_252d": -1,
    "downside_deviation_63d": -1,
    "beta_252d": -1,
    "risk_adjusted_momentum": 1,
    "momentum_score": 1,
    "low_volatility_score": 1,
    "historical_price_composite": 1
}


def clean_pairs(x, y):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    valid = np.isfinite(x) & np.isfinite(y)

    return x[valid], y[valid]


def information_coefficient(
    x, y, rank=False, minimum=20
):

    x, y = clean_pairs(x, y)

    if len(x) < minimum:
        return np.nan

    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan

    if rank:

        x = rankdata(x)
        y = rankdata(y)

    return float(np.corrcoef(x, y)[0, 1])


def quantile_spread(x, y, minimum=20):

    x, y = clean_pairs(x, y)

    if len(x) < minimum or np.ptp(x) == 0:
        return np.nan

    ranks = rankdata(x, method="average")

    percentile = (ranks - 1) / (len(x) - 1)

    bottom = y[percentile <= 0.20]
    top = y[percentile >= 0.80]

    if len(bottom) < 3 or len(top) < 3:
        return np.nan

    return float(top.mean() - bottom.mean())


def chronological_boundaries(dates):

    dates = pd.DatetimeIndex(
        sorted(pd.unique(dates))
    )

    if len(dates) < 100:
        raise ValueError("Insufficient research dates")

    return (
        dates[int(len(dates) * 0.60)],
        dates[int(len(dates) * 0.80)]
    )


def eligible_partition(
    frame, horizon, start, end
):

    label = f"forward_return_{horizon}d"
    label_end = f"label_end_{horizon}d"

    return frame.loc[
        frame["trade_date"].ge(start)
        & frame["trade_date"].lt(end)
        & frame[label_end].lt(end)
        & frame[label_end].gt(frame["trade_date"])
        & frame[label].notna()
    ].copy()


def hac_mean_test(values, maxlags):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    empty = {
        "observations": len(values),
        "mean": np.nan,
        "std": np.nan,
        "icir": np.nan,
        "hac_t": np.nan,
        "hac_p": np.nan,
        "hac_ci_low": np.nan,
        "hac_ci_high": np.nan
    }

    if len(values) < MIN_INFERENCE_DATES:
        return empty

    std = values.std(ddof=1)

    if std <= 1e-12:
        return empty

    fit = sm.OLS(
        values, np.ones((len(values), 1))
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": min(maxlags, len(values) - 1),
            "use_correction": True
        },
        use_t=True
    )

    ci = fit.conf_int()[0]

    return {
        "observations": len(values),
        "mean": float(values.mean()),
        "std": float(std),
        "icir": float(values.mean() / std),
        "hac_t": float(fit.tvalues[0]),
        "hac_p": float(fit.pvalues[0]),
        "hac_ci_low": float(ci[0]),
        "hac_ci_high": float(ci[1])
    }


def block_bootstrap_ci(
    values,
    block_length,
    draws=2000,
    seed=42
):

    values = np.asarray(values, dtype=float)

    if not np.isfinite(values).all():
        return np.nan, np.nan

    n = len(values)

    if block_length < 1 or draws < 1:
        raise ValueError("Invalid bootstrap settings")

    # Require at least five block lengths of data.
    if n < max(60, 5 * block_length):
        return np.nan, np.nan

    rng = np.random.default_rng(seed)

    blocks = int(np.ceil(n / block_length))

    starts = rng.integers(
        0, n, size=(draws, blocks)
    )

    offsets = np.arange(block_length)

    indices = (
        starts[:, :, None] + offsets
    ) % n

    samples = values[
        indices.reshape(draws, -1)[:, :n]
    ]

    means = samples.mean(axis=1)

    low, high = np.quantile(
        means, [0.025, 0.975]
    )

    return float(low), float(high)


def apply_fdr(values):

    values = pd.Series(values, dtype=float)

    result = pd.Series(
        np.nan, index=values.index
    )

    valid = (
        values.notna()
        & values.between(0, 1)
    )

    if valid.any():

        result.loc[valid] = multipletests(
            values.loc[valid],
            method="fdr_bh"
        )[1]

    return result


def daily_factor_statistics(
    frame, factor, horizon, direction=1
):

    rows = []

    label = f"forward_return_{horizon}d"

    for date, group in frame.groupby("trade_date"):

        x = group[factor].to_numpy(
            dtype=float
        ) * direction

        y = group[label].to_numpy(dtype=float)

        valid = np.isfinite(x) & np.isfinite(y)

        rows.append({
            "trade_date": date,
            "factor": factor,
            "horizon": horizon,
            "companies": int(valid.sum()),
            "pearson_ic": information_coefficient(x, y),
            "rank_ic": information_coefficient(
                x, y, rank=True
            ),
            "quantile_spread": quantile_spread(x, y)
        })

    return pd.DataFrame(rows)


def robust_zscore(values, clip=3.0):

    values = pd.to_numeric(
        values, errors="coerce"
    ).astype(float)

    values = values.where(np.isfinite(values))

    median = values.median()

    mad = (values - median).abs().median()

    if not np.isfinite(mad) or mad <= 1e-12:

        return pd.Series(
            np.nan, index=values.index
        )

    return (
        0.67448975 * (values - median) / mad
    ).clip(-clip, clip)


def sector_neutral_rank(
    frame, factor, minimum=4
):

    output = pd.Series(
        np.nan, index=frame.index
    )

    for _, group in frame.groupby("industry"):

        values = pd.to_numeric(
            group[factor], errors="coerce"
        )

        values = values.where(np.isfinite(values))

        n = values.notna().sum()

        if n >= minimum:

            output.loc[group.index] = (
                values.rank(method="average") - 1
            ) / (n - 1)

    return output
