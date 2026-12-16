
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from datetime import date

import pandas as pd

from database.connection import (
    initialize_database,
    get_connection,
    execute_query
)

from etl.market_pipeline import (
    normalize_prices,
    upsert_prices,
    build_extraction_plan,
    run_incremental_etl
)


class TestMarketETL(unittest.TestCase):

    def setUp(self):

        self.temp = tempfile.TemporaryDirectory()

        self.db = (
            Path(self.temp.name) / "test.duckdb"
        )

        initialize_database(db_path=self.db)

        with get_connection(db_path=self.db) as con:

            con.execute("""
                INSERT INTO instruments (
                    ticker, company_name, exchange
                )
                VALUES ('TEST.NS', 'Synthetic Test', 'NSE')
            """)

        self.raw = pd.DataFrame({
            "Open": [100.0, 105.0],
            "High": [110.0, 115.0],
            "Low": [95.0, 100.0],
            "Close": [105.0, 110.0],
            "Adj Close": [105.0, 110.0],
            "Volume": [1000, 1200]
        }, index=pd.to_datetime([
            "2025-01-02", "2025-01-03"
        ]))

        self.clean, _ = normalize_prices(
            self.raw,
            "TEST.NS"
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_01_valid_transformation(self):

        clean, rejected = normalize_prices(
            self.raw,
            "TEST.NS"
        )

        self.assertEqual(len(clean), 2)
        self.assertEqual(rejected, 0)

    def test_02_negative_price_rejected(self):

        raw = self.raw.copy()
        raw.iloc[0, 0] = -100

        clean, rejected = normalize_prices(
            raw, "TEST.NS"
        )

        self.assertEqual(rejected, 1)

    def test_03_invalid_ohlc_rejected(self):

        raw = self.raw.copy()
        raw.iloc[0, 1] = 80

        clean, rejected = normalize_prices(
            raw, "TEST.NS"
        )

        self.assertEqual(rejected, 1)

    def test_04_negative_volume_rejected(self):

        raw = self.raw.copy()
        raw.iloc[0, 5] = -100

        clean, rejected = normalize_prices(
            raw, "TEST.NS"
        )

        self.assertEqual(rejected, 1)

    def test_05_missing_value_rejected(self):

        raw = self.raw.copy()
        raw.iloc[0, 3] = float("nan")

        clean, rejected = normalize_prices(
            raw, "TEST.NS"
        )

        self.assertEqual(rejected, 1)

    def test_06_duplicate_input_detected(self):

        raw = pd.concat([
            self.raw,
            self.raw.iloc[[0]]
        ])

        clean, rejected = normalize_prices(
            raw, "TEST.NS"
        )

        self.assertEqual(len(clean), 2)
        self.assertEqual(rejected, 1)

    def test_07_initial_insert(self):

        with get_connection(db_path=self.db) as con:

            result = upsert_prices(con, self.clean)

            self.assertEqual(result, (2, 0, 0))

    def test_08_idempotent_rerun(self):

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            result = upsert_prices(con, self.clean)

            self.assertEqual(result, (0, 0, 2))

    def test_09_existing_price_revision(self):

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            revised = self.clean.copy()
            revised.loc[0, "close"] = 106.0

            result = upsert_prices(con, revised)

            self.assertEqual(result, (0, 1, 1))

            value = con.execute("""
                SELECT close
                FROM market_prices
                WHERE trade_date = DATE '2025-01-02'
            """).fetchone()[0]

            self.assertEqual(value, 106.0)

    def test_10_float_tolerance(self):

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            revised = self.clean.copy()
            revised.loc[0, "close"] += 0.000001

            result = upsert_prices(con, revised)

            self.assertEqual(result, (0, 0, 2))

    def test_11_transaction_rollback(self):

        with get_connection(db_path=self.db) as con:

            con.execute("BEGIN TRANSACTION")

            upsert_prices(con, self.clean)

            con.execute("ROLLBACK")

            count = con.execute("""
                SELECT COUNT(*) FROM market_prices
            """).fetchone()[0]

            self.assertEqual(count, 0)

    def test_12_benchmark_upsert(self):

        frame = self.clean.copy()
        frame["ticker"] = "^NSEI"

        with get_connection(db_path=self.db) as con:

            result = upsert_prices(
                con, frame, benchmark=True
            )

            self.assertEqual(result, (2, 0, 0))

            result = upsert_prices(
                con, frame, benchmark=True
            )

            self.assertEqual(result, (0, 0, 2))

    def test_13_extraction_plan(self):

        benchmark = self.clean.copy()
        benchmark["ticker"] = "^NSEI"

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            upsert_prices(
                con, benchmark, benchmark=True
            )

        plan = build_extraction_plan(
            db_path=self.db
        )

        self.assertEqual(
            plan["tickers"], ["TEST.NS"]
        )

        self.assertEqual(
            plan["start"], date(2024, 12, 27)
        )

    def test_14_failed_run_logged(self):

        with self.assertRaises(ValueError):

            run_incremental_etl(db_path=self.db)

        result = execute_query("""
            SELECT status
            FROM etl_logs
            WHERE pipeline_name =
                'incremental_market_etl'
        """, db_path=self.db)

        self.assertEqual(
            result.iloc[0, 0], "FAILED"
        )

    def test_15_mocked_successful_pipeline(self):

        benchmark = self.clean.copy()
        benchmark["ticker"] = "^NSEI"

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            upsert_prices(
                con, benchmark, benchmark=True
            )

        with patch(
            "etl.market_pipeline.extract_market_data",
            return_value=(self.clean, 0, 2)
        ), patch(
            "etl.market_pipeline.extract_benchmark",
            return_value=(benchmark, 0, 2)
        ):

            result = run_incremental_etl(
                db_path=self.db
            )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["rows_inserted"], 0)
        self.assertEqual(result["rows_updated"], 0)
        self.assertEqual(result["rows_unchanged"], 4)

    def test_16_alignment_failure_rollback(self):

        benchmark = self.clean.copy()
        benchmark["ticker"] = "^NSEI"

        with get_connection(db_path=self.db) as con:

            upsert_prices(con, self.clean)

            upsert_prices(
                con, benchmark, benchmark=True
            )

        extra = self.clean.iloc[[0]].copy()

        extra["trade_date"] = date(2025, 1, 6)

        stocks = pd.concat(
            [self.clean, extra],
            ignore_index=True
        )

        with patch(
            "etl.market_pipeline.extract_market_data",
            return_value=(stocks, 0, 3)
        ), patch(
            "etl.market_pipeline.extract_benchmark",
            return_value=(benchmark, 0, 2)
        ):

            with self.assertRaises(ValueError):

                run_incremental_etl(
                    db_path=self.db
                )

        count = execute_query("""
            SELECT COUNT(*) FROM market_prices
        """, db_path=self.db).iloc[0, 0]

        self.assertEqual(count, 2)

        status = execute_query("""
            SELECT status FROM etl_logs
        """, db_path=self.db).iloc[0, 0]

        self.assertEqual(status, "FAILED")
