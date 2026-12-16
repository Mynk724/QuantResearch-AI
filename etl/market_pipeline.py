
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import time
import uuid

import numpy as np
import pandas as pd
import yfinance as yf

from database.connection import (
    get_connection,
    execute_query,
    initialize_database
)

OVERLAP_DAYS = 7
BATCH_SIZE = 10
MAX_RETRIES = 3
BENCHMARK = "^NSEI"
SOURCE = "Yahoo Finance"

PRICE_COLUMNS = [
    "open", "high", "low",
    "close", "adjusted_close", "volume"
]


def utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ============================================================
# 2.4A - EXTRACTION PLANNING
# ============================================================

def build_extraction_plan(
    db_path=None,
    overlap_days=OVERLAP_DAYS
):

    if overlap_days < 1:
        raise ValueError("Overlap must be positive")

    today = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    coverage = execute_query("""
        SELECT
            i.ticker,
            MAX(m.trade_date) AS last_date
        FROM instruments i
        LEFT JOIN clean_market_prices m
            ON i.ticker = m.ticker
        WHERE i.is_active = TRUE
        GROUP BY i.ticker
        ORDER BY i.ticker
    """, db_path=db_path)

    if coverage.empty:
        raise ValueError("No active instruments")

    if coverage["last_date"].isna().any():
        raise ValueError(
            "Initial historical ingestion required"
        )

    coverage["last_date"] = pd.to_datetime(
        coverage["last_date"]
    ).dt.date

    if any(d > today for d in coverage["last_date"]):
        raise ValueError("Future-dated stock records")

    coverage["start_date"] = coverage[
        "last_date"
    ].apply(
        lambda d: d - timedelta(days=overlap_days)
    )

    coverage["end_date"] = today

    benchmark = execute_query("""
        SELECT MAX(trade_date) AS last_date
        FROM benchmark_prices
        WHERE benchmark = ?
    """, [BENCHMARK], db_path=db_path)

    if pd.isna(benchmark.iloc[0, 0]):
        raise ValueError(
            "Initial benchmark ingestion required"
        )

    benchmark_last = pd.Timestamp(
        benchmark.iloc[0, 0]
    ).date()

    if benchmark_last > today:
        raise ValueError("Future-dated benchmark")

    return {
        "coverage": coverage,
        "tickers": coverage["ticker"].tolist(),
        "start": min(coverage["start_date"]),
        "end": today,
        "benchmark_start":
            benchmark_last - timedelta(days=overlap_days)
    }


# ============================================================
# 2.4B - DATA EXTRACTION
# ============================================================

def download_batch(tickers, start, end):

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:

            data = yf.download(
                tickers,
                start=str(start),
                end=str(end),
                interval="1d",
                auto_adjust=False,
                group_by="ticker",
                threads=False,
                progress=False,
                timeout=30
            )

            if data.empty:
                raise ValueError("Empty provider response")

            return data

        except Exception as exc:

            last_error = exc

            if attempt < MAX_RETRIES:
                time.sleep(2 ** attempt)

    raise RuntimeError(
        f"Extraction failed: {tickers}: {last_error}"
    )


def extract_ticker_frame(raw, ticker):

    if isinstance(raw.columns, pd.MultiIndex):

        if ticker in raw.columns.get_level_values(0):
            return raw[ticker].copy()

        if ticker in raw.columns.get_level_values(1):
            return raw.xs(
                ticker,
                axis=1,
                level=1
            ).copy()

        raise ValueError(f"Missing ticker: {ticker}")

    return raw.copy()


# ============================================================
# 2.4C - TRANSFORMATION AND VALIDATION
# ============================================================

def normalize_prices(frame, ticker):

    frame = frame.copy()

    frame = frame.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Adj Close": "adjusted_close",
        "Volume": "volume"
    })

    missing = set(PRICE_COLUMNS) - set(frame.columns)

    if missing:
        raise ValueError(
            f"{ticker}: Missing columns {missing}"
        )

    frame = frame[PRICE_COLUMNS].copy()

    frame["trade_date"] = pd.to_datetime(
        frame.index
    ).date

    frame["ticker"] = ticker
    frame["source"] = SOURCE

    for column in PRICE_COLUMNS:

        frame[column] = pd.to_numeric(
            frame[column],
            errors="coerce"
        )

    valid = (
        np.isfinite(frame[PRICE_COLUMNS]).all(axis=1)
        & (frame["open"] > 0)
        & (frame["high"] > 0)
        & (frame["low"] > 0)
        & (frame["close"] > 0)
        & (frame["adjusted_close"] > 0)
        & (frame["volume"] >= 0)
        & (frame["volume"] % 1 == 0)
        & (frame["high"] >= frame["low"])
        & (frame["high"] >= frame["open"])
        & (frame["high"] >= frame["close"])
        & (frame["low"] <= frame["open"])
        & (frame["low"] <= frame["close"])
        & frame["trade_date"].notna()
    )

    rejected = int((~valid).sum())

    clean = frame.loc[valid].copy()

    before = len(clean)

    clean = clean.drop_duplicates(
        subset=["ticker", "trade_date"],
        keep="last"
    )

    rejected += before - len(clean)

    clean["volume"] = clean["volume"].astype("int64")

    clean = clean.reset_index(drop=True)

    return clean, rejected


def extract_market_data(plan):

    frames = []
    rejected = 0
    extracted = 0

    tickers = plan["tickers"]

    windows = plan["coverage"].set_index(
        "ticker"
    )["start_date"].to_dict()

    for offset in range(0, len(tickers), BATCH_SIZE):

        batch = tickers[offset:offset + BATCH_SIZE]

        batch_start = min(
            windows[ticker] for ticker in batch
        )

        raw = download_batch(
            batch,
            batch_start,
            plan["end"]
        )

        for ticker in batch:

            frame = extract_ticker_frame(raw, ticker)

            extracted += len(frame)

            clean, bad = normalize_prices(frame, ticker)

            rejected += bad

            clean = clean[
                (clean["trade_date"] >= windows[ticker])
                & (clean["trade_date"] < plan["end"])
            ]

            if clean.empty:
                raise ValueError(
                    f"No valid observations for {ticker}"
                )

            frames.append(clean)

        print(
            f"  Extracted {min(offset + BATCH_SIZE, len(tickers))}"
            f"/{len(tickers)} instruments"
        )

        time.sleep(1)

    return (
        pd.concat(frames, ignore_index=True),
        rejected,
        extracted
    )


# ============================================================
# 2.4D - TRANSACTIONAL UPSERT
# ============================================================

def upsert_prices(con, frame, benchmark=False):

    if frame.empty:
        return 0, 0, 0

    frame = frame.copy()

    if benchmark:

        table = "benchmark_prices"
        key = "benchmark"

        frame = frame.rename(
            columns={"ticker": "benchmark"}
        )

        columns = [
            key, "trade_date",
            "open", "high", "low",
            "close", "volume", "source"
        ]

    else:

        table = "market_prices"
        key = "ticker"

        columns = [
            key, "trade_date",
            "open", "high", "low",
            "close", "adjusted_close",
            "volume", "source"
        ]

    frame = frame[columns]

    numeric_columns = [
        c for c in columns
        if c not in [key, "trade_date", "source"]
    ]

    # Avoid updates caused solely by tiny float differences.

    comparisons = []

    for c in numeric_columns:

        if c == "volume":
            comparisons.append(
                f"s.{c} IS DISTINCT FROM t.{c}"
            )

        else:
            comparisons.append(
                f"ABS(s.{c} - t.{c}) > "
                f"GREATEST(0.0001, ABS(t.{c}) * 0.000001)"
            )

    changed = " OR ".join(comparisons)

    join = (
        f"s.{key} = t.{key} "
        "AND s.trade_date = t.trade_date"
    )

    con.register("incoming_prices", frame)

    try:

        inserted = con.execute(f"""
            SELECT COUNT(*)
            FROM incoming_prices s
            LEFT JOIN {table} t ON {join}
            WHERE t.{key} IS NULL
        """).fetchone()[0]

        updated = con.execute(f"""
            SELECT COUNT(*)
            FROM incoming_prices s
            JOIN {table} t ON {join}
            WHERE {changed}
        """).fetchone()[0]

        assignments = ", ".join(
            f"{c} = s.{c}"
            for c in numeric_columns + ["source"]
        )

        if not benchmark:
            assignments += ", ingested_at = CURRENT_TIMESTAMP"

        con.execute(f"""
            UPDATE {table} AS t
            SET {assignments}
            FROM incoming_prices s
            WHERE {join}
              AND ({changed})
        """)

        column_sql = ", ".join(columns)

        con.execute(f"""
            INSERT INTO {table} ({column_sql})
            SELECT {column_sql}
            FROM incoming_prices
            ON CONFLICT ({key}, trade_date)
            DO NOTHING
        """)

        unchanged = len(frame) - inserted - updated

        return inserted, updated, unchanged

    finally:
        con.unregister("incoming_prices")


# ============================================================
# 2.4E - BENCHMARK SYNCHRONIZATION
# ============================================================

def extract_benchmark(plan):

    raw = download_batch(
        [BENCHMARK],
        plan["benchmark_start"],
        plan["end"]
    )

    frame = extract_ticker_frame(raw, BENCHMARK)

    clean, rejected = normalize_prices(
        frame,
        BENCHMARK
    )

    clean = clean[
        (clean["trade_date"] >= plan["benchmark_start"])
        & (clean["trade_date"] < plan["end"])
    ]

    if clean.empty:
        raise ValueError("No valid benchmark observations")

    return clean, rejected, len(frame)


# ============================================================
# 2.4F - ETL LOGGING
# ============================================================

def start_log(run_id, db_path=None):

    with get_connection(db_path=db_path) as con:

        con.execute("""
            INSERT INTO etl_logs (
                run_id, pipeline_name,
                started_at, status
            )
            VALUES (?, ?, ?, ?)
        """, [
            run_id,
            "incremental_market_etl",
            utc_now(),
            "RUNNING"
        ])


def finish_log(
    run_id,
    status,
    extracted=0,
    inserted=0,
    updated=0,
    error=None,
    db_path=None
):

    with get_connection(db_path=db_path) as con:

        con.execute("""
            UPDATE etl_logs
            SET completed_at = ?,
                status = ?,
                rows_extracted = ?,
                rows_inserted = ?,
                rows_updated = ?,
                error_message = ?
            WHERE run_id = ?
        """, [
            utc_now(),
            status,
            extracted,
            inserted,
            updated,
            error,
            run_id
        ])


# ============================================================
# 2.4G - PIPELINE ORCHESTRATION
# ============================================================

def run_incremental_etl(db_path=None):

    run_id = str(uuid.uuid4())

    start_log(run_id, db_path=db_path)

    extracted = 0

    try:

        print("2.4A | Building extraction plan")

        plan = build_extraction_plan(
            db_path=db_path
        )

        print("  Instruments:", len(plan["tickers"]))
        print("  Start:", plan["start"])
        print("  End exclusive:", plan["end"])

        print("2.4B-C | Extracting and validating stocks")

        stocks, stock_bad, stock_extracted = (
            extract_market_data(plan)
        )

        extracted += stock_extracted

        print("2.4E | Extracting benchmark")

        benchmark, benchmark_bad, benchmark_extracted = (
            extract_benchmark(plan)
        )

        extracted += benchmark_extracted

        rejected = stock_bad + benchmark_bad

        # Conservative policy: do not commit incomplete
        # or invalid provider batches.

        if rejected:
            raise ValueError(
                f"{rejected} invalid or duplicate rows"
            )

        print("2.4D | Starting atomic database update")

        with get_connection(db_path=db_path) as con:

            con.execute("BEGIN TRANSACTION")

            try:

                stock_stats = upsert_prices(
                    con,
                    stocks
                )

                benchmark_stats = upsert_prices(
                    con,
                    benchmark,
                    benchmark=True
                )

                unmatched = con.execute("""
                    SELECT COUNT(*)
                    FROM clean_market_prices m
                    LEFT JOIN benchmark_prices b
                        ON m.trade_date = b.trade_date
                        AND b.benchmark = '^NSEI'
                    WHERE b.trade_date IS NULL
                """).fetchone()[0]

                if unmatched:
                    raise ValueError(
                        f"Benchmark mismatch: {unmatched}"
                    )

                inserted = (
                    stock_stats[0] + benchmark_stats[0]
                )

                updated = (
                    stock_stats[1] + benchmark_stats[1]
                )

                unchanged = (
                    stock_stats[2] + benchmark_stats[2]
                )

                # Commit successful data changes and log
                # completion in the same transaction.

                con.execute("""
                    UPDATE etl_logs
                    SET completed_at = ?,
                        status = 'SUCCESS',
                        rows_extracted = ?,
                        rows_inserted = ?,
                        rows_updated = ?
                    WHERE run_id = ?
                """, [
                    utc_now(),
                    extracted,
                    inserted,
                    updated,
                    run_id
                ])

                con.execute("COMMIT")

            except Exception:

                con.execute("ROLLBACK")
                raise

        return {
            "status": "SUCCESS",
            "run_id": run_id,
            "instruments": len(plan["tickers"]),
            "rows_extracted": extracted,
            "rows_inserted": inserted,
            "rows_updated": updated,
            "rows_unchanged": unchanged,
            "rows_rejected": rejected,
            "benchmark_unmatched": unmatched,
            "stock_stats": stock_stats,
            "benchmark_stats": benchmark_stats
        }

    except Exception as exc:

        finish_log(
            run_id,
            "FAILED",
            extracted=extracted,
            error=str(exc)[:2000],
            db_path=db_path
        )

        raise
