
import numpy as np
import pandas as pd

from scipy.optimize import brentq

RISK_FREE_RATE = 0.065
EQUITY_RISK_PREMIUM = 0.055

TERMINAL_GROWTH = 0.03
FORECAST_YEARS = 5

MIN_BETA_OBSERVATIONS = 252
MIN_HISTORY = 3

GROWTH_FLOOR = -0.05
GROWTH_CEILING = 0.20

N_SIMULATIONS = 10000
RANDOM_SEED = 42


def finite(value):
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def normalize_fcf(history, latest_revenue):

    if not finite(latest_revenue) or latest_revenue <= 0:
        return np.nan, 0, np.nan

    data = history.copy()

    data = data.loc[
        np.isfinite(data["free_cash_flow"])
        & np.isfinite(data["operating_revenue"])
        & data["operating_revenue"].gt(0)
    ]

    if len(data) < MIN_HISTORY:
        return np.nan, len(data), np.nan

    margins = (
        data["free_cash_flow"]
        / data["operating_revenue"]
    )

    median_margin = float(margins.median())

    normalized = latest_revenue * median_margin

    return (
        float(normalized),
        len(data),
        median_margin
    )


def capm_rate(beta, risk_free=RISK_FREE_RATE,
              erp=EQUITY_RISK_PREMIUM):

    if not all(finite(x) for x in [beta, risk_free, erp]):
        return np.nan

    if beta <= 0 or risk_free <= 0 or erp <= 0:
        return np.nan

    return float(risk_free + beta * erp)


def multistage_dcf(
    base_fcf,
    initial_growth,
    discount_rate,
    terminal_growth=TERMINAL_GROWTH,
    years=FORECAST_YEARS
):

    if not all(finite(x) for x in [
        base_fcf, initial_growth,
        discount_rate, terminal_growth
    ]):
        raise ValueError("Non-finite input")

    if base_fcf <= 0:
        raise ValueError("Positive FCF required")

    if initial_growth <= -1 or terminal_growth <= -1:
        raise ValueError("Invalid growth")

    if discount_rate <= 0 or discount_rate <= terminal_growth:
        raise ValueError("Invalid discount rate")

    if not isinstance(years, int) or years < 2:
        raise ValueError("Invalid forecast horizon")

    growth_path = np.linspace(
        initial_growth,
        terminal_growth,
        years + 1
    )[:-1]

    flows = base_fcf * np.cumprod(
        1 + growth_path
    )

    periods = np.arange(1, years + 1)

    forecast_pv = np.sum(
        flows / (1 + discount_rate) ** periods
    )

    terminal_value = (
        flows[-1] * (1 + terminal_growth)
        / (discount_rate - terminal_growth)
    )

    terminal_pv = terminal_value / (
        1 + discount_rate
    ) ** years

    value = forecast_pv + terminal_pv

    if not finite(value) or value <= 0:
        raise ValueError("Invalid calculated value")

    return {
        "equity_value_proxy": float(value),
        "forecast_pv": float(forecast_pv),
        "terminal_pv": float(terminal_pv),
        "terminal_value_share": float(
            terminal_pv / value
        ),
        "growth_path": growth_path.tolist(),
        "forecast_cash_flows": flows.tolist()
    }


def reverse_dcf(
    base_fcf,
    market_cap,
    discount_rate,
    terminal_growth=TERMINAL_GROWTH,
    lower=-0.50,
    upper=1.00
):

    if not finite(market_cap) or market_cap <= 0:
        return np.nan, "INVALID_MARKET_CAP"

    def objective(growth):

        return multistage_dcf(
            base_fcf,
            growth,
            discount_rate,
            terminal_growth
        )["equity_value_proxy"] / market_cap - 1

    try:

        low_value = objective(lower)
        high_value = objective(upper)

        if low_value * high_value > 0:
            return np.nan, "OUTSIDE_SEARCH_RANGE"

        root = brentq(
            objective,
            lower,
            upper,
            xtol=1e-10
        )

        return float(root), "AVAILABLE"

    except (ValueError, OverflowError):
        return np.nan, "INVALID_INPUT"


def monte_carlo_valuation(
    base_fcf,
    initial_growth,
    discount_rate,
    terminal_growth=TERMINAL_GROWTH,
    n=N_SIMULATIONS,
    seed=RANDOM_SEED
):

    # Validate central assumptions first.

    multistage_dcf(
        base_fcf,
        initial_growth,
        discount_rate,
        terminal_growth
    )

    if not isinstance(n, int) or n <= 0:
        raise ValueError("Invalid simulation count")

    rng = np.random.default_rng(seed)

    # Illustrative uncertainty distributions.
    # These are not empirically calibrated.

    growth = np.clip(
        rng.normal(initial_growth, 0.05, n),
        -0.30, 0.50
    )

    rate = rng.normal(
        discount_rate, 0.015, n
    )

    terminal = np.clip(
        rng.normal(terminal_growth, 0.005, n),
        0.0, 0.05
    )

    valid = (
        (rate > 0)
        & (rate - terminal >= 0.01)
    )

    growth = growth[valid]
    rate = rate[valid]
    terminal = terminal[valid]

    # Lognormal multiplier with mean approximately one.

    fcf_multiplier = rng.lognormal(
        mean=-0.5 * 0.15**2,
        sigma=0.15,
        size=valid.sum()
    )

    if len(rate) == 0:
        return np.array([]), n

    fractions = np.arange(5) / 5

    paths = (
        growth[:, None]
        + (terminal - growth)[:, None]
        * fractions
    )

    flows = (
        base_fcf
        * fcf_multiplier[:, None]
        * np.cumprod(1 + paths, axis=1)
    )

    periods = np.arange(1, 6)

    forecast_pv = np.sum(
        flows / (1 + rate[:, None]) ** periods,
        axis=1
    )

    terminal_pv = (
        flows[:, -1] * (1 + terminal)
        / (rate - terminal)
        / (1 + rate)**5
    )

    values = forecast_pv + terminal_pv

    values = values[
        np.isfinite(values) & (values > 0)
    ]

    return values, n - len(values)
