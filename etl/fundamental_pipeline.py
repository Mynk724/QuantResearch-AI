
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
import time
import uuid

import numpy as np
import pandas as pd
import yfinance as yf

from database.connection import (
    get_connection,
    execute_query
)

SOURCE = "Yahoo Finance"
MAX_RETRIES = 2

STATEMENTS = {
    ("ANNUAL", "INCOME"): "income_stmt",
    ("QUARTERLY", "INCOME"): "quarterly_income_stmt",
    ("ANNUAL", "BALANCE_SHEET"): "balance_sheet",
    ("QUARTERLY", "BALANCE_SHEET"): "quarterly_balance_sheet",
    ("ANNUAL", "CASH_FLOW"): "cashflow",
    ("QUARTERLY", "CASH_FLOW"): "quarterly_cashflow"
}

KEY_COLUMNS = [
    "ticker",
    "reporting_date",
    "available_date",
    "period_type",
    "statement_type",
    "metric_name"
]

COLUMNS = KEY_COLUMNS + [
    "metric_value",
    "currency",
    "source"
]


def utc_now():

    return datetime.now(
        timezone.utc
    ).replace(tzinfo=None)


def normalize_statement(
    frame,
    ticker,
    period_type,
    statement_type,
    currency,
    available_date
):

    if frame is None or frame.empty:
        return pd.DataFrame(columns=COLUMNS), 0

    records = []
    rejected = 0

    for column_index, reporting_period in enumerate(
        frame.columns
    ):

        try:

            reporting_date = pd.Timestamp(
                reporting_period
            ).date()

            if pd.isna(reporting_date):
                raise ValueError("Missing reporting date")

        except Exception:

            rejected += len(frame.index)
            continue

        for row_index, metric in enumerate(frame.index):

            value = frame.iloc[
                row_index,
                column_index
            ]

            try:

                value = float(value)

                if not np.isfinite(value):
                    raise ValueError("Non-finite value")

                if reporting_date > available_date:
                    raise ValueError("Future reporting date")

                if not str(metric).strip():
                    raise ValueError("Missing metric name")

            except (ValueError, TypeError, OverflowError):

                rejected += 1
                continue

            records.append({
                "ticker": ticker,
                "reporting_date": reporting_date,
                "available_date": available_date,
                "period_type": period_type,
                "statement_type": statement_type,
                "metric_name": str(metric).strip(),
                "metric_value": value,
                "currency": currency,
                "source": SOURCE
            })

    result = pd.DataFrame(
        records,
        columns=COLUMNS
    )

    before = len(result)

    result = result.drop_duplicates(
        subset=KEY_COLUMNS,
        keep="last"
    )

    rejected += before - len(result)

    return result, rejected


def fetch_statement(company, attribute):

    last_error = None

    for attempt in range(MAX_RETRIES):

        try:

            frame = getattr(company, attribute)

            if frame is None or frame.empty:
                raise ValueError("Statement unavailable")

            return frame

        except Exception as exc:

            last_error = exc

            if attempt + 1 < MAX_RETRIES:
                time.sleep(2)

    raise RuntimeError(
        f"{attribute}: {last_error}"
    )


def extract_company(ticker):

    company = yf.Ticker(ticker)

    # Financial reporting currency must not be inferred
    # from the exchange trading currency.

    info = company.get_info()

    currency = info.get("financialCurrency")

    if not currency:

        raise ValueError(
            "Financial reporting currency unavailable"
        )

    available_date = datetime.now(
        ZoneInfo("Asia/Kolkata")
    ).date()

    frames = []
    failures = []
    rejected = 0
    successful_statements = 0

    for (
        period_type,
        statement_type
    ), attribute in STATEMENTS.items():

        try:

            raw = fetch_statement(
                company,
                attribute
            )

            clean, bad = normalize_statement(
                raw,
                ticker,
                period_type,
                statement_type,
                currency,
                available_date
            )

            rejected += bad

            if clean.empty:

                raise ValueError(
                    "No valid financial observations"
                )

            frames.append(clean)

            successful_statements += 1

        except Exception as exc:

            failures.append({
                "ticker": ticker,
                "statement": attribute,
                "error": str(exc)[:500]
            })

    result = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=COLUMNS)
    )

    return (
        result,
        successful_statements,
        rejected,
        failures
    )


def insert_fundamentals(con, frame):

    if frame.empty:
        return 0, 0

    frame = frame[COLUMNS].copy()

    if frame.duplicated(KEY_COLUMNS).any():

        raise ValueError(
            "Duplicate fundamental input keys"
        )

    con.register("incoming_fundamentals", frame)

    try:

        join = " AND ".join(
            f"s.{column} = t.{column}"
            for column in KEY_COLUMNS
        )

        # Preserve existing same-day observations.
        # Conflicting same-day revisions require review.

        conflicts = con.execute(f"""
            SELECT COUNT(*)
            FROM incoming_fundamentals s
            JOIN fundamentals t ON {join}
            WHERE s.metric_value
                  IS DISTINCT FROM t.metric_value
               OR s.currency
                  IS DISTINCT FROM t.currency
        """).fetchone()[0]

        if conflicts:

            raise ValueError(
                f"Conflicting same-day snapshots: {conflicts}"
            )

        inserted = con.execute(f"""
            SELECT COUNT(*)
            FROM incoming_fundamentals s
            LEFT JOIN fundamentals t ON {join}
            WHERE t.ticker IS NULL
        """).fetchone()[0]

        columns = ", ".join(COLUMNS)
        keys = ", ".join(KEY_COLUMNS)

        con.execute(f"""
            INSERT INTO fundamentals ({columns})
            SELECT {columns}
            FROM incoming_fundamentals
            ON CONFLICT ({keys})
            DO NOTHING
        """)

        return inserted, len(frame) - inserted

    finally:

        con.unregister("incoming_fundamentals")


def run_fundamental_etl(db_path=None):

    run_id = str(uuid.uuid4())

    with get_connection(db_path=db_path) as con:

        con.execute("""
            INSERT INTO etl_logs (
                run_id,
                pipeline_name,
                started_at,
                status
            )
            VALUES (?, ?, ?, ?)
        """, [
            run_id,
            "fundamental_etl",
            utc_now(),
            "RUNNING"
        ])

    extracted = 0

    try:

        universe = execute_query("""
            SELECT ticker
            FROM instruments
            WHERE is_active = TRUE
            ORDER BY ticker
        """, db_path=db_path)

        tickers = universe["ticker"].tolist()

        if not tickers:
            raise ValueError("No active instruments")

        frames = []
        failures = []
        rejected = 0
        statement_count = 0
        successful_companies = 0

        for index, ticker in enumerate(tickers, 1):

            try:

                data, statements, bad, errors = (
                    extract_company(ticker)
                )

                rejected += bad
                statement_count += statements
                failures.extend(errors)

                if not data.empty:

                    frames.append(data)
                    successful_companies += 1
                    extracted += len(data)

                print(
                    f"[{index}/{len(tickers)}] "
                    f"{ticker}: "
                    f"{statements}/6 statements, "
                    f"{len(data):,} observations"
                )

            except Exception as exc:

                failures.append({
                    "ticker": ticker,
                    "statement": "COMPANY",
                    "error": str(exc)[:500]
                })

                print(
                    f"[{index}/{len(tickers)}] "
                    f"{ticker}: FAILED - {exc}"
                )

            time.sleep(1)

        if not frames:

            raise RuntimeError(
                "No fundamental data retrieved"
            )

        incoming = pd.concat(
            frames,
            ignore_index=True
        )

        status = (
            "SUCCESS"
            if not failures
            else "COMPLETED_WITH_WARNINGS"
        )

        with get_connection(db_path=db_path) as con:

            con.execute("BEGIN TRANSACTION")

            try:

                inserted, unchanged = (
                    insert_fundamentals(
                        con,
                        incoming
                    )
                )

                con.execute("""
                    UPDATE etl_logs
                    SET completed_at = ?,
                        status = ?,
                        rows_extracted = ?,
                        rows_inserted = ?,
                        rows_updated = 0,
                        error_message = ?
                    WHERE run_id = ?
                """, [
                    utc_now(),
                    status,
                    extracted,
                    inserted,
                    (
                        f"Retrieval failures: {len(failures)}; "
                        f"Missing/invalid cells: {rejected}"
                    ),
                    run_id
                ])

                con.execute("COMMIT")

            except Exception:

                con.execute("ROLLBACK")
                raise

        return {
            "run_id": run_id,
            "status": status,
            "companies_requested": len(tickers),
            "companies_retrieved": successful_companies,
            "statements_requested": len(tickers) * 6,
            "statements_retrieved": statement_count,
            "rows_extracted": extracted,
            "rows_inserted": inserted,
            "rows_unchanged": unchanged,
            "missing_or_invalid_cells": rejected,
            "failures": failures
        }

    except Exception as exc:

        with get_connection(db_path=db_path) as con:

            con.execute("""
                UPDATE etl_logs
                SET completed_at = ?,
                    status = 'FAILED',
                    rows_extracted = ?,
                    error_message = ?
                WHERE run_id = ?
            """, [
                utc_now(),
                extracted,
                str(exc)[:2000],
                run_id
            ])

        raise
