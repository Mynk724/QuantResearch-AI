
import numpy as np
import pandas as pd


METRICS = [

    "operating_revenue",
    "net_income",
    "normalized_ebitda",
    "operating_income",
    "ebit",
    "total_assets",
    "total_debt",
    "shareholder_equity",
    "total_liabilities",
    "cash_and_equivalents",
    "operating_cash_flow",
    "capital_expenditure",
    "free_cash_flow"
]


RATIO_COLUMNS = [

    "roe",
    "roa",
    "roce_proxy",
    "asset_turnover",
    "operating_margin_proxy",
    "net_margin_proxy",
    "normalized_ebitda_margin_proxy",
    "debt_to_equity",
    "debt_to_assets",
    "liabilities_to_assets",
    "equity_to_assets",
    "cash_to_debt",
    "fcf_margin_proxy",
    "ocf_margin_proxy",
    "cash_conversion",
    "capex_intensity",
    "net_debt_to_normalized_ebitda"
]


def finite(value):

    try:

        return bool(
            pd.notna(value)
            and np.isfinite(float(value))
        )

    except (ValueError, TypeError):

        return False


def safe_divide(
    numerator,
    denominator,
    positive_denominator=True
):

    if not (
        finite(numerator)
        and finite(denominator)
    ):

        return np.nan

    if denominator == 0:

        return np.nan

    if positive_denominator and denominator < 0:

        return np.nan

    result = numerator / denominator

    return (
        float(result)
        if np.isfinite(result)
        else np.nan
    )


def average_balance(
    current,
    previous,
    require_positive=True
):

    if not (
        finite(current)
        and finite(previous)
    ):

        return np.nan

    if require_positive and (
        current <= 0 or previous <= 0
    ):

        return np.nan

    return float(
        (current + previous) / 2
    )


def safe_growth(current, previous):

    # Percentage growth from a negative or zero base
    # is not reported as conventional YoY growth.

    if not (
        finite(current)
        and finite(previous)
    ):

        return np.nan

    if previous <= 0:

        return np.nan

    return float(
        (current - previous) / previous
    )


def annual_period_gap(current_date, previous_date):

    if pd.isna(current_date) or pd.isna(previous_date):

        return False

    days = (
        pd.Timestamp(current_date)
        - pd.Timestamp(previous_date)
    ).days

    # Allow normal annual reporting date variation.
    # Reject obvious missing or irregular fiscal periods.

    return 350 <= days <= 380


def growth_transition(current, previous):

    if not (
        finite(current)
        and finite(previous)
    ):

        return "UNAVAILABLE"

    if previous < 0 and current > 0:

        return "LOSS_TO_PROFIT"

    if previous > 0 and current < 0:

        return "PROFIT_TO_LOSS"

    if previous < 0 and current < 0:

        if current > previous:

            return "LOSS_NARROWED"

        if current < previous:

            return "LOSS_WIDENED"

        return "UNCHANGED_LOSS"

    if previous == 0:

        return "ZERO_BASE"

    if current == 0:

        return "ZERO_CURRENT"

    if current > previous:

        return "INCREASE"

    if current < previous:

        return "DECREASE"

    return "UNCHANGED"


def calculate_cagr(
    first_value,
    last_value,
    years
):

    if not all(
        finite(x)
        for x in [
            first_value,
            last_value,
            years
        ]
    ):

        return np.nan

    if (
        first_value <= 0
        or last_value <= 0
        or years <= 0
    ):

        return np.nan

    return float(
        (last_value / first_value)
        ** (1 / years) - 1
    )


def build_financial_panel(
    fundamentals,
    instruments
):

    if fundamentals.empty:

        raise ValueError(
            "No financial observations available"
        )

    frame = fundamentals.copy()

    frame["reporting_date"] = pd.to_datetime(
        frame["reporting_date"]
    )

    if not frame["period_type"].eq("ANNUAL").all():

        raise ValueError(
            "Financial ratio engine requires annual data"
        )

    key = [
        "ticker",
        "reporting_date",
        "canonical_metric"
    ]

    if frame.duplicated(key).any():

        raise ValueError(
            "Duplicate canonical observations"
        )

    records = []

    for (ticker, date), group in frame.groupby(
        ["ticker", "reporting_date"]
    ):

        currencies = (
            group["currency"]
            .dropna()
            .unique()
        )

        currency_valid = (
            len(currencies) == 1
            and group["currency"].notna().all()
            and group["currency"].str.strip().ne("").all()
        )

        row = {

            "ticker": ticker,

            "reporting_date": date,

            "currency": (
                currencies[0]
                if currency_valid
                else None
            ),

            "currency_consistent": currency_valid,

            "statement_categories": (
                group["statement_type"].nunique()
            ),

            "available_date": (
                group["available_date"].max()
            )
        }

        values = dict(
            zip(
                group["canonical_metric"],
                group["metric_value"]
            )
        )

        for metric in METRICS:

            row[metric] = values.get(
                metric,
                np.nan
            )

        records.append(row)

    panel = pd.DataFrame(records)

    panel = panel.merge(
        instruments[
            [
                "ticker",
                "company_name",
                "industry"
            ]
        ],
        on="ticker",
        how="left",
        validate="many_to_one"
    )

    # Conservative exclusion of all financial-services
    # companies from generic industrial leverage metrics.

    panel["financial_services"] = (
        panel["industry"]
        .fillna("")
        .str.lower()
        .str.contains("financial")
    )

    panel["industry_known"] = (
        panel["industry"].notna()
        & panel["industry"].fillna("").str.strip().ne("")
    )

    panel = panel.sort_values(
        ["ticker", "reporting_date"]
    ).reset_index(drop=True)

    return panel


def calculate_ratios(panel):

    output = []

    for ticker, company in panel.groupby("ticker"):

        company = company.sort_values(
            "reporting_date"
        )

        previous = None

        for _, row in company.iterrows():

            record = row.to_dict()

            for column in RATIO_COLUMNS:

                record[column] = np.nan

            record["net_debt_proxy"] = np.nan

            record["prior_period_eligible"] = False

            record["average_equity"] = np.nan
            record["average_assets"] = np.nan

            record["ratio_applicability"] = (
                "FINANCIAL_SERVICES_RESTRICTED"
                if row["financial_services"]
                else "GENERAL_CORPORATE"
                if row["industry_known"]
                else "UNKNOWN_INDUSTRY"
            )

            if not row["currency_consistent"]:

                record["ratio_applicability"] = (
                    "MIXED_CURRENCY"
                )

                output.append(record)

                previous = row

                continue

            industrial = (
                not row["financial_services"]
                and row["industry_known"]
            )

            eligible = (

                previous is not None

                and annual_period_gap(
                    row["reporting_date"],
                    previous["reporting_date"]
                )

                and previous["currency_consistent"]

                and row["currency"]
                == previous["currency"]
            )

            record["prior_period_eligible"] = (
                bool(eligible)
            )

            revenue = row["operating_revenue"]
            income = row["net_income"]
            equity = row["shareholder_equity"]
            assets = row["total_assets"]
            debt = row["total_debt"]
            liabilities = row["total_liabilities"]
            cash = row["cash_and_equivalents"]
            ocf = row["operating_cash_flow"]
            fcf = row["free_cash_flow"]
            capex = row["capital_expenditure"]
            ebitda = row["normalized_ebitda"]

            if eligible:

                avg_equity = average_balance(
                    equity,
                    previous["shareholder_equity"]
                )

                avg_assets = average_balance(
                    assets,
                    previous["total_assets"]
                )

                record["average_equity"] = avg_equity
                record["average_assets"] = avg_assets

                record["roe"] = safe_divide(
                    income,
                    avg_equity
                )

                record["roa"] = safe_divide(
                    income,
                    avg_assets
                )

                if industrial:

                    record["asset_turnover"] = (
                        safe_divide(
                            revenue,
                            avg_assets
                        )
                    )

                    # Capital employed proxy:
                    # interest-bearing debt + book equity.
                    # This is not assets minus current liabilities.

                    previous_debt = previous[
                        "total_debt"
                    ]

                    previous_equity = previous[
                        "shareholder_equity"
                    ]

                    if (
                        finite(debt)
                        and finite(equity)
                        and finite(previous_debt)
                        and finite(previous_equity)
                        and debt >= 0
                        and previous_debt >= 0
                        and equity > 0
                        and previous_equity > 0
                    ):

                        avg_capital = average_balance(
                            debt + equity,
                            previous_debt
                            + previous_equity
                        )

                        record["roce_proxy"] = (
                            safe_divide(
                                row["ebit"],
                                avg_capital
                            )
                        )

            record["equity_to_assets"] = (
                safe_divide(equity, assets)
            )

            record["liabilities_to_assets"] = (
                safe_divide(liabilities, assets)
            )

            if industrial:

                record["operating_margin_proxy"] = (
                    safe_divide(
                        row["operating_income"],
                        revenue
                    )
                )

                record["net_margin_proxy"] = (
                    safe_divide(income, revenue)
                )

                record[
                    "normalized_ebitda_margin_proxy"
                ] = safe_divide(ebitda, revenue)

                if finite(debt) and debt >= 0:

                    record["debt_to_equity"] = (
                        safe_divide(debt, equity)
                    )

                    record["debt_to_assets"] = (
                        safe_divide(debt, assets)
                    )

                    if finite(cash) and cash >= 0:

                        record["cash_to_debt"] = (
                            safe_divide(cash, debt)
                        )

                        net_debt = debt - cash

                        record["net_debt_proxy"] = (
                            net_debt
                        )

                        record[
                            "net_debt_to_normalized_ebitda"
                        ] = safe_divide(
                            net_debt,
                            ebitda
                        )

                record["fcf_margin_proxy"] = (
                    safe_divide(fcf, revenue)
                )

                record["ocf_margin_proxy"] = (
                    safe_divide(ocf, revenue)
                )

                record["cash_conversion"] = (
                    safe_divide(ocf, income)
                )

                # Capex is treated as spending magnitude.
                # Provider sign conventions require verification.

                if finite(capex):

                    record["capex_intensity"] = (
                        safe_divide(
                            abs(capex),
                            revenue
                        )
                    )

            output.append(record)

            previous = row

    return pd.DataFrame(output)


def calculate_growth(ratios):

    output = ratios.copy()

    growth_metrics = {

        "operating_revenue": "revenue_yoy",
        "net_income": "net_income_yoy",
        "free_cash_flow": "fcf_yoy",
        "total_assets": "assets_yoy",
        "shareholder_equity": "equity_yoy"
    }

    for column in growth_metrics.values():

        output[column] = np.nan

    output["profit_transition"] = "UNAVAILABLE"

    output["revenue_cagr"] = np.nan
    output["revenue_cagr_years"] = np.nan

    for ticker, company in output.groupby("ticker"):

        company = company.sort_values(
            "reporting_date"
        )

        indices = list(company.index)

        for position, idx in enumerate(indices):

            current = output.loc[idx]

            if position == 0:

                continue

            previous = output.loc[
                indices[position - 1]
            ]

            if not current["prior_period_eligible"]:

                continue

            for metric, column in growth_metrics.items():

                if (
                    metric == "free_cash_flow"
                    and current["financial_services"]
                ):

                    continue

                output.loc[idx, column] = (
                    safe_growth(
                        current[metric],
                        previous[metric]
                    )
                )

            output.loc[idx, "profit_transition"] = (
                growth_transition(
                    current["net_income"],
                    previous["net_income"]
                )
            )

            # CAGR uses a continuous sequence of valid
            # annual observations ending at the current year.

            chain = [idx]

            for earlier in range(
                position - 1,
                -1,
                -1
            ):

                earlier_idx = indices[earlier]

                later = output.loc[chain[-1]]
                earlier_row = output.loc[earlier_idx]

                if not later["prior_period_eligible"]:

                    break

                if not (
                    finite(
                        earlier_row["operating_revenue"]
                    )
                    and earlier_row["operating_revenue"] > 0
                ):

                    break

                chain.append(earlier_idx)

            # Require at least two annual growth intervals.

            if len(chain) >= 3:

                first = output.loc[chain[-1]]

                years = (
                    current["reporting_date"]
                    - first["reporting_date"]
                ).days / 365.25

                cagr = calculate_cagr(
                    first["operating_revenue"],
                    current["operating_revenue"],
                    years
                )

                output.loc[
                    idx,
                    "revenue_cagr"
                ] = cagr

                if finite(cagr):

                    output.loc[
                        idx,
                        "revenue_cagr_years"
                    ] = years

    return output


def latest_company_snapshot(frame):

    # Select one coherent reporting date per company.
    # Never backfill missing ratios from earlier years.

    return (
        frame.sort_values(
            ["ticker", "reporting_date"]
        )
        .groupby("ticker", as_index=False)
        .tail(1)
        .reset_index(drop=True)
    )
