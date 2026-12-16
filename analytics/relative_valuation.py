
import numpy as np
import pandas as pd

from analytics.financial_ratios import (
    finite,
    safe_divide
)

VALUATION_METRICS = [
    "pe_proxy_multiple",
    "pb_proxy_multiple",
    "ps_proxy_multiple",
    "ev_normalized_ebitda_proxy_multiple",
    "earnings_yield_proxy",
    "fcf_yield_proxy"
]

MAX_STATEMENT_AGE_DAYS = 550

def calculate_valuation(frame):

    records = []

    for _, row in frame.iterrows():

        record = row.to_dict()

        for metric in VALUATION_METRICS:
            record[metric] = np.nan

        record["enterprise_value_proxy"] = np.nan

        age = (
            pd.Timestamp(row["valuation_date"])
            - pd.Timestamp(row["reporting_date"])
        ).days

        record["statement_age_days"] = age

        status = "AVAILABLE"

        if row["fetch_status"] != "SUCCESS":
            status = "MARKET_DATA_UNAVAILABLE"

        elif not finite(row["market_cap"]):
            status = "MARKET_CAP_UNAVAILABLE"

        elif row["market_cap"] <= 0:
            status = "INVALID_MARKET_CAP"

        elif (
            not row["currency_consistent"]
            or pd.isna(row["currency"])
            or pd.isna(row["quote_currency"])
            or row["currency"] != row["quote_currency"]
        ):
            status = "CURRENCY_MISMATCH"

        elif (
            pd.notna(row["provider_financial_currency"])
            and row["currency"]
            != row["provider_financial_currency"]
        ):
            status = "PROVIDER_CURRENCY_CONFLICT"

        elif row["statement_categories"] != 3:
            status = "INCOMPLETE_STATEMENTS"

        elif age < 0 or age > MAX_STATEMENT_AGE_DAYS:
            status = "STATEMENT_DATE_INELIGIBLE"

        record["valuation_status"] = status

        if status != "AVAILABLE":

            records.append(record)
            continue

        cap = row["market_cap"]
        income = row["net_income"]
        equity = row["shareholder_equity"]

        record["pe_proxy_multiple"] = safe_divide(
            cap, income
        )

        record["pb_proxy_multiple"] = safe_divide(
            cap, equity
        )

        # Negative earnings yield remains informative,
        # even when the P/E multiple is undefined.

        record["earnings_yield_proxy"] = safe_divide(
            income, cap
        )

        industrial = (
            not row["financial_services"]
            and pd.notna(row["industry"])
            and str(row["industry"]).strip() != ""
        )

        if industrial:

            record["ps_proxy_multiple"] = safe_divide(
                cap,
                row["operating_revenue"]
            )

            record["fcf_yield_proxy"] = safe_divide(
                row["free_cash_flow"],
                cap
            )

            debt = row["total_debt"]
            cash = row["cash_and_equivalents"]

            if (
                finite(debt)
                and finite(cash)
                and debt >= 0
                and cash >= 0
            ):

                ev = cap + debt - cash

                record["enterprise_value_proxy"] = ev

                if ev > 0:

                    record[
                        "ev_normalized_ebitda_proxy_multiple"
                    ] = safe_divide(
                        ev,
                        row["normalized_ebitda"]
                    )

        records.append(record)

    return pd.DataFrame(records)
