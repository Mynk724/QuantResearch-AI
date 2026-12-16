
import numpy as np
import pandas as pd

from analytics.financial_scoring import (
    WEIGHTS,
    INDUSTRIAL_METRICS,
    FINANCIAL_METRICS,
    percentile_scores
)

MIN_COVERAGE = 0.60
MIN_INDUSTRY_SIZE = 4
MAX_PERIOD_GAP = 90


def industry_adjusted_scores(frame):

    output = frame[
        ["ticker", "industry", "financial_services"]
    ].copy()

    for dimension in WEIGHTS:

        output[f"{dimension}_score"] = np.nan
        output[f"{dimension}_coverage"] = 0.0

    output["industry_composite_score"] = np.nan

    for idx, row in frame.iterrows():

        if (
            pd.isna(row["industry"])
            or not row["currency_consistent"]
            or row["statement_categories"] != 3
        ):
            continue

        dates = pd.to_datetime(frame["reporting_date"])

        peers = frame.loc[
            frame["industry"].eq(row["industry"])
            & frame["financial_services"].eq(
                row["financial_services"]
            )
            & frame["currency_consistent"]
            & frame["statement_categories"].eq(3)
            & (
                (
                    dates - pd.Timestamp(
                        row["reporting_date"]
                    )
                ).abs().dt.days <= MAX_PERIOD_GAP
            )
        ]

        if len(peers) < MIN_INDUSTRY_SIZE:
            continue

        definitions = (
            FINANCIAL_METRICS
            if row["financial_services"]
            else INDUSTRIAL_METRICS
        )

        for dimension, metrics in definitions.items():

            metric_scores = []

            for metric, direction in metrics.items():

                values = peers[metric].copy()

                if dimension == "valuation":

                    values = values.where(
                        peers["valuation_status"]
                        .eq("AVAILABLE")
                        & peers["valuation_date"].eq(
                            row["valuation_date"]
                        )
                        & peers["quote_currency"].eq(
                            row["quote_currency"]
                        )
                    )

                scores = percentile_scores(
                    values, direction
                )

                value = scores.get(idx, np.nan)

                if pd.notna(value):
                    metric_scores.append(value)

            coverage = len(metric_scores) / len(metrics)

            output.loc[
                idx, f"{dimension}_coverage"
            ] = coverage

            if coverage >= MIN_COVERAGE:

                output.loc[
                    idx, f"{dimension}_score"
                ] = np.mean(metric_scores)

        dimensions = [
            output.loc[idx, f"{dimension}_score"]
            for dimension in WEIGHTS
        ]

        if all(pd.notna(value) for value in dimensions):

            output.loc[
                idx, "industry_composite_score"
            ] = sum(
                output.loc[idx, f"{dimension}_score"]
                * weight
                for dimension, weight in WEIGHTS.items()
            )

    output["industry_score_status"] = np.where(
        output["industry_composite_score"].notna(),
        "AVAILABLE",
        "INSUFFICIENT_COMPARABLE_PEERS"
    )

    output["industry_rank"] = output.groupby(
        "industry"
    )["industry_composite_score"].rank(
        ascending=False,
        method="min"
    )

    return output
