
import numpy as np
import pandas as pd

WEIGHTS = {
    "profitability": 0.30,
    "growth": 0.25,
    "quality": 0.25,
    "valuation": 0.20
}

INDUSTRIAL_METRICS = {
    "profitability": {
        "roe": 1,
        "roa": 1,
        "roce_proxy": 1,
        "net_margin_proxy": 1
    },
    "growth": {
        "revenue_yoy": 1,
        "net_income_yoy": 1,
        "revenue_cagr": 1
    },
    "quality": {
        "debt_to_equity": -1,
        "cash_conversion": 1,
        "equity_to_assets": 1
    },
    "valuation": {
        "pe_proxy_multiple": -1,
        "pb_proxy_multiple": -1,
        "ev_normalized_ebitda_proxy_multiple": -1,
        "fcf_yield_proxy": 1
    }
}

# Financial businesses receive separate exploratory
# profiles. No industrial leverage or EV multiples.

FINANCIAL_METRICS = {
    "profitability": {
        "roe": 1,
        "roa": 1
    },
    "growth": {
        "net_income_yoy": 1,
        "revenue_yoy": 1
    },
    "quality": {
        "equity_to_assets": 1
    },
    "valuation": {
        "pe_proxy_multiple": -1,
        "pb_proxy_multiple": -1
    }
}

MIN_GROUP = 4
MIN_METRIC_COVERAGE = 0.60


def percentile_scores(values, direction=1):

    values = pd.to_numeric(
        values, errors="coerce"
    ).astype(float)

    values = values.where(
        np.isfinite(values)
    )

    if values.notna().sum() < MIN_GROUP:

        return pd.Series(
            np.nan,
            index=values.index
        )

    # Average ranks preserve ties.
    # Lowest rank maps to 0, highest to 100.

    n = values.notna().sum()

    ranks = values.rank(
        method="average",
        ascending=(direction == 1)
    )

    return 100 * (ranks - 1) / (n - 1)


def score_companies(frame):

    output = frame[
        [
            "ticker",
            "industry",
            "financial_services",
            "reporting_date"
        ]
    ].copy()

    output["score_group"] = np.where(
        frame["financial_services"],
        "FINANCIAL_SERVICES",
        "NON_FINANCIAL"
    )

    for dimension in WEIGHTS:

        output[f"{dimension}_score"] = np.nan
        output[f"{dimension}_coverage"] = 0.0

    output["composite_score"] = np.nan

    for group_name, group in output.groupby(
        "score_group"
    ):

        idx = group.index

        definitions = (
            FINANCIAL_METRICS
            if group_name == "FINANCIAL_SERVICES"
            else INDUSTRIAL_METRICS
        )

        source = frame.loc[idx].copy()

        valid_rows = (
            source["currency_consistent"]
            & source["statement_categories"].eq(3)
        )

        for dimension, metrics in definitions.items():

            scores = pd.DataFrame(index=idx)

            for metric, direction in metrics.items():

                values = source[metric].where(
                    valid_rows
                )

                if dimension == "valuation":

                    values = values.where(
                        source["valuation_status"]
                        .eq("AVAILABLE")
                    )

                scores[metric] = percentile_scores(
                    values,
                    direction
                )

            coverage = scores.notna().mean(axis=1)

            dimension_score = scores.mean(
                axis=1
            ).where(
                coverage >= MIN_METRIC_COVERAGE
            )

            output.loc[
                idx, f"{dimension}_score"
            ] = dimension_score

            output.loc[
                idx, f"{dimension}_coverage"
            ] = coverage

        score_columns = [
            f"{dimension}_score"
            for dimension in WEIGHTS
        ]

        complete = output.loc[
            idx, score_columns
        ].notna().all(axis=1)

        composite = sum(
            output.loc[idx, f"{dimension}_score"]
            * weight
            for dimension, weight in WEIGHTS.items()
        )

        output.loc[
            idx, "composite_score"
        ] = composite.where(complete)

    output["score_status"] = np.where(
        output["composite_score"].notna(),
        "AVAILABLE",
        "INSUFFICIENT_COVERAGE"
    )

    output["group_rank"] = output.groupby(
        "score_group"
    )["composite_score"].rank(
        ascending=False,
        method="min"
    )

    output["industry_rank"] = np.nan

    for industry, group in output.groupby("industry"):

        valid = group["composite_score"].notna()

        if valid.sum() >= MIN_GROUP:

            output.loc[
                group.index, "industry_rank"
            ] = group["composite_score"].rank(
                ascending=False,
                method="min"
            )

    return output
