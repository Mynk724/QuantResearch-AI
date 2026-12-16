
import numpy as np
import pandas as pd

from analytics.financial_ratios import finite

SCENARIOS = {
    "BEAR": {
        "growth": 0.03,
        "discount_rate": 0.14,
        "terminal_growth": 0.02
    },
    "BASE": {
        "growth": 0.08,
        "discount_rate": 0.12,
        "terminal_growth": 0.03
    },
    "BULL": {
        "growth": 0.12,
        "discount_rate": 0.10,
        "terminal_growth": 0.04
    }
}


def discounted_cash_flow(
    base_fcf,
    growth,
    discount_rate,
    terminal_growth,
    years=5
):

    inputs = [
        base_fcf, growth,
        discount_rate, terminal_growth
    ]

    if not all(finite(x) for x in inputs):
        raise ValueError("Non-finite DCF input")

    if base_fcf <= 0:
        raise ValueError("Positive base FCF required")

    if growth <= -1:
        raise ValueError("Invalid forecast growth")

    if terminal_growth <= -1:
        raise ValueError("Invalid terminal growth")

    if discount_rate <= 0:
        raise ValueError("Positive discount rate required")

    if discount_rate <= terminal_growth:
        raise ValueError(
            "Discount rate must exceed terminal growth"
        )

    if not isinstance(years, int) or not 1 <= years <= 30:
        raise ValueError("Invalid forecast horizon")

    periods = np.arange(1, years + 1)

    forecast = base_fcf * (1 + growth) ** periods

    discounted = forecast / (
        (1 + discount_rate) ** periods
    )

    terminal_value = (
        forecast[-1] * (1 + terminal_growth)
        / (discount_rate - terminal_growth)
    )

    terminal_pv = terminal_value / (
        (1 + discount_rate) ** years
    )

    forecast_pv = discounted.sum()
    total = forecast_pv + terminal_pv

    if not np.isfinite(total) or total <= 0:
        raise ValueError("Invalid calculated value")

    return {
        "forecast_cash_flows": forecast.tolist(),
        "forecast_pv": float(forecast_pv),
        "terminal_value": float(terminal_value),
        "terminal_pv": float(terminal_pv),
        "equity_value_proxy": float(total),
        "terminal_value_share": float(
            terminal_pv / total
        )
    }


def dcf_eligibility(row):

    if row["financial_services"]:
        return "FINANCIAL_SERVICES_EXCLUDED"

    if row["valuation_status"] != "AVAILABLE":
        return "VALUATION_INPUT_INELIGIBLE"

    if not row["currency_consistent"]:
        return "CURRENCY_INCONSISTENCY"

    if (
        pd.isna(row["currency"])
        or row["currency"] != row["quote_currency"]
    ):
        return "CURRENCY_MISMATCH"

    if not finite(row["market_cap"]):
        return "MISSING_MARKET_CAP"

    if row["market_cap"] <= 0:
        return "INVALID_MARKET_CAP"

    if not finite(row["free_cash_flow"]):
        return "MISSING_FCF"

    if row["free_cash_flow"] <= 0:
        return "NON_POSITIVE_FCF"

    if (
        not finite(row["operating_cash_flow"])
        or row["operating_cash_flow"] <= 0
    ):
        return "UNSUITABLE_OPERATING_CASH_FLOW"

    return "AVAILABLE"


def evaluate_scenarios(frame):

    records = []

    for _, row in frame.iterrows():

        status = dcf_eligibility(row)

        for scenario, assumptions in SCENARIOS.items():

            record = {
                "ticker": row["ticker"],
                "industry": row["industry"],
                "currency": row["currency"],
                "valuation_date": row["valuation_date"],
                "reporting_date": row["reporting_date"],
                "scenario": scenario,
                "dcf_status": status,
                "base_fcf": row["free_cash_flow"],
                "market_cap": row["market_cap"],
                **assumptions,
                "forecast_years": 5,
                "forecast_pv": np.nan,
                "terminal_pv": np.nan,
                "terminal_value_share": np.nan,
                "equity_value_proxy": np.nan,
                "implied_value_gap": np.nan,
                "implied_value_per_share_proxy": np.nan
            }

            for year in range(1, 6):
                record[f"fcf_year_{year}"] = np.nan

            if status == "AVAILABLE":

                result = discounted_cash_flow(
                    row["free_cash_flow"],
                    **assumptions
                )

                for key in [
                    "forecast_pv",
                    "terminal_pv",
                    "terminal_value_share",
                    "equity_value_proxy"
                ]:
                    record[key] = result[key]

                for year, value in enumerate(
                    result["forecast_cash_flows"], 1
                ):
                    record[f"fcf_year_{year}"] = value

                record["implied_value_gap"] = (
                    result["equity_value_proxy"]
                    / row["market_cap"] - 1
                )

                shares = row["shares_outstanding"]

                if finite(shares) and shares > 0:

                    record[
                        "implied_value_per_share_proxy"
                    ] = (
                        result["equity_value_proxy"]
                        / shares
                    )

            records.append(record)

    return pd.DataFrame(records)


def sensitivity_grid(
    base_fcf,
    growth=0.08,
    discount_rates=None,
    terminal_growth_rates=None
):

    if discount_rates is None:
        discount_rates = [0.09, 0.10, 0.11,
                          0.12, 0.13, 0.14, 0.15]

    if terminal_growth_rates is None:
        terminal_growth_rates = [
            0.01, 0.02, 0.03, 0.04, 0.05
        ]

    records = []

    for rate in discount_rates:

        for terminal in terminal_growth_rates:

            value = np.nan

            if rate > terminal:

                value = discounted_cash_flow(
                    base_fcf,
                    growth,
                    rate,
                    terminal
                )["equity_value_proxy"]

            records.append({
                "discount_rate": rate,
                "terminal_growth": terminal,
                "equity_value_proxy": value
            })

    return pd.DataFrame(records)
