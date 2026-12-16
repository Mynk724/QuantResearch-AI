
import numpy as np
import pandas as pd

MIN_PEERS = 3
MAX_PERIOD_DIFFERENCE = 90

def robust_zscore(value, peers):

    peers = pd.Series(peers, dtype=float)
    peers = peers[np.isfinite(peers)]

    if len(peers) < MIN_PEERS:
        return np.nan

    if not np.isfinite(value):
        return np.nan

    median = peers.median()
    mad = (peers - median).abs().median()

    if mad <= 0:
        return np.nan

    return float(
        0.67448975 * (value - median) / mad
    )


def peer_percentile(value, peers):

    peers = pd.Series(peers, dtype=float)
    peers = peers[np.isfinite(peers)]

    if len(peers) < MIN_PEERS:
        return np.nan

    if not np.isfinite(value):
        return np.nan

    below = (peers < value).sum()
    equal = (peers == value).sum()

    return float(
        100 * (below + 0.5 * equal) / len(peers)
    )


def compare_peers(frame, metrics, valuation=False):

    records = []

    frame = frame.copy()

    frame["reporting_date"] = pd.to_datetime(
        frame["reporting_date"]
    )

    for _, row in frame.iterrows():

        for metric in metrics:

            value = row[metric]

            group = frame.loc[
                frame["industry"].eq(row["industry"])
                & frame["ticker"].ne(row["ticker"])
                & (
                    (
                        frame["reporting_date"]
                        - row["reporting_date"]
                    ).abs().dt.days
                    <= MAX_PERIOD_DIFFERENCE
                )
                & frame["currency_consistent"]
                & frame["statement_categories"].eq(3)
            ].copy()

            # For valuation, require the same valuation
            # snapshot date and quote currency.

            if valuation:

                group = group.loc[
                    group["valuation_date"].eq(
                        row["valuation_date"]
                    )
                    & group["quote_currency"].eq(
                        row["quote_currency"]
                    )
                ]

            peers = pd.to_numeric(
                group[metric],
                errors="coerce"
            )

            peers = peers[np.isfinite(peers)]

            count = len(peers)

            median = np.nan
            percentile = np.nan
            zscore = np.nan
            premium = np.nan

            if (
                not row["currency_consistent"]
                or row["statement_categories"] != 3
                or pd.isna(row["industry"])
                or not np.isfinite(value)
            ):
                status = "INPUT_UNAVAILABLE"

            elif count < MIN_PEERS:
                status = "INSUFFICIENT_PEERS"

            else:

                status = "AVAILABLE"

                median = float(peers.median())

                percentile = peer_percentile(
                    value, peers
                )

                zscore = robust_zscore(
                    value, peers
                )

                if (
                    valuation
                    and metric.endswith("_multiple")
                    and median > 0
                    and value > 0
                ):
                    premium = value / median - 1

            records.append({

                "ticker": row["ticker"],
                "industry": row["industry"],
                "metric": metric,
                "value": value,
                "peer_count": count,
                "peer_median": median,
                "peer_percentile": percentile,
                "robust_zscore": zscore,
                "relative_premium": premium,

                "outlier_flag": bool(
                    np.isfinite(zscore)
                    and abs(zscore) > 3.5
                ),

                "comparison_status": status
            })

    return pd.DataFrame(records)
