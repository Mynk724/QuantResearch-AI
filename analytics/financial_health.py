
import numpy as np
import pandas as pd

from analytics.financial_ratios import finite


def assess_financial_health(latest):

    records = []

    for _, row in latest.iterrows():

        flags = []
        evaluated = []

        if not row["currency_consistent"]:

            flags.append(
                "CURRENCY_INCONSISTENCY"
            )

        if row["statement_categories"] < 3:

            flags.append(
                "INCOMPLETE_STATEMENT_PERIOD"
            )

        if row["currency_consistent"]:

            if finite(row["shareholder_equity"]):

                evaluated.append("equity_position")

                if row["shareholder_equity"] <= 0:

                    flags.append(
                        "NON_POSITIVE_EQUITY"
                    )

            if finite(row["net_income"]):

                evaluated.append("profitability")

                if row["net_income"] < 0:

                    flags.append("NET_LOSS")

            if (
                not row["financial_services"]
                and row["industry_known"]
            ):

                if finite(row["operating_cash_flow"]):

                    evaluated.append(
                        "operating_cash_flow"
                    )

                    if row["operating_cash_flow"] < 0:

                        flags.append(
                            "NEGATIVE_OPERATING_CASH_FLOW"
                        )

                if finite(row["free_cash_flow"]):

                    evaluated.append("free_cash_flow")

                    if row["free_cash_flow"] < 0:

                        flags.append(
                            "NEGATIVE_FREE_CASH_FLOW"
                        )

                if finite(row["debt_to_equity"]):

                    evaluated.append("leverage")

                    # Exploratory screening threshold,
                    # not a calibrated default predictor.

                    if row["debt_to_equity"] > 2:

                        flags.append(
                            "DEBT_TO_EQUITY_ABOVE_2"
                        )

                if finite(row["cash_conversion"]):

                    evaluated.append(
                        "cash_conversion"
                    )

                    if row["cash_conversion"] < 0.8:

                        flags.append(
                            "CASH_CONVERSION_BELOW_0_8"
                        )

                if finite(
                    row["net_debt_to_normalized_ebitda"]
                ):

                    evaluated.append(
                        "net_debt_ebitda"
                    )

                    if (
                        row[
                            "net_debt_to_normalized_ebitda"
                        ] > 4
                    ):

                        flags.append(
                            "NET_DEBT_EBITDA_ABOVE_4"
                        )

        if not row["currency_consistent"]:

            status = "INSUFFICIENT_DATA"

        elif row["financial_services"]:

            status = "SPECIALIZED_REVIEW_REQUIRED"

        elif not row["industry_known"]:

            status = "SPECIALIZED_REVIEW_REQUIRED"

        elif (
            row["statement_categories"] < 3
            or len(evaluated) < 4
        ):

            status = "INSUFFICIENT_DATA"

        elif flags:

            status = "REVIEW_FLAGS_PRESENT"

        else:

            status = "NO_FLAGS_IN_TESTED_METRICS"

        records.append({

            "ticker": row["ticker"],

            "company_name": row["company_name"],

            "industry": row["industry"],

            "reporting_date": row["reporting_date"],

            "currency": row["currency"],

            "financial_services": (
                row["financial_services"]
            ),

            "evaluated_indicators": len(evaluated),

            "evaluated_indicator_names": (
                "|".join(evaluated)
            ),

            "flag_count": len(flags),

            "flags": "|".join(flags),

            "health_status": status
        })

    return pd.DataFrame(records)
