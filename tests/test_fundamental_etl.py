
from pathlib import Path
from datetime import date
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from database.connection import (
    initialize_database,
    get_connection,
    execute_query
)

from etl.fundamental_pipeline import (
    normalize_statement,
    insert_fundamentals,
    run_fundamental_etl
)


class TestFundamentalETL(unittest.TestCase):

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
            pd.Timestamp("2025-03-31"): [
                1000.0, 200.0, -50.0
            ]
        }, index=[
            "Total Revenue",
            "EBITDA",
            "Net Income"
        ])

        self.available = date(2025, 6, 1)

        self.clean, _ = self.normalize(self.raw)

    def normalize(self, frame):

        return normalize_statement(
            frame,
            "TEST.NS",
            "ANNUAL",
            "INCOME",
            "INR",
            self.available
        )

    def tearDown(self):

        self.temp.cleanup()

    def test_01_valid_statement(self):

        clean, rejected = self.normalize(self.raw)

        self.assertEqual(len(clean), 3)
        self.assertEqual(rejected, 0)

    def test_02_negative_financial_values(self):

        self.assertIn(
            -50.0,
            self.clean["metric_value"].tolist()
        )

    def test_03_missing_value(self):

        raw = self.raw.copy()
        raw.iloc[0, 0] = float("nan")

        clean, rejected = self.normalize(raw)

        self.assertEqual(len(clean), 2)
        self.assertEqual(rejected, 1)

    def test_04_infinite_value(self):

        raw = self.raw.copy()
        raw.iloc[0, 0] = float("inf")

        clean, rejected = self.normalize(raw)

        self.assertEqual(len(clean), 2)
        self.assertEqual(rejected, 1)

    def test_05_future_reporting_period(self):

        raw = self.raw.copy()

        raw.columns = [
            pd.Timestamp("2027-03-31")
        ]

        clean, rejected = self.normalize(raw)

        self.assertEqual(len(clean), 0)
        self.assertEqual(rejected, 3)

    def test_06_empty_statement(self):

        clean, rejected = self.normalize(
            pd.DataFrame()
        )

        self.assertTrue(clean.empty)

    def test_07_duplicate_metrics(self):

        raw = pd.concat([
            self.raw,
            self.raw.iloc[[0]]
        ])

        clean, rejected = self.normalize(raw)

        self.assertEqual(len(clean), 3)
        self.assertEqual(rejected, 1)

    def test_08_database_insert(self):

        with get_connection(db_path=self.db) as con:

            result = insert_fundamentals(
                con, self.clean
            )

            self.assertEqual(result, (3, 0))

    def test_09_idempotent_rerun(self):

        with get_connection(db_path=self.db) as con:

            insert_fundamentals(con, self.clean)

            result = insert_fundamentals(
                con, self.clean
            )

            self.assertEqual(result, (0, 3))

    def test_10_same_day_revision_protected(self):

        revised = self.clean.copy()

        revised.loc[0, "metric_value"] = 2000

        with get_connection(db_path=self.db) as con:

            insert_fundamentals(con, self.clean)

            with self.assertRaises(ValueError):

                insert_fundamentals(con, revised)

    def test_11_new_snapshot_preserved(self):

        revised = self.clean.copy()

        revised["available_date"] = date(
            2025, 7, 1
        )

        revised.loc[0, "metric_value"] = 2000

        with get_connection(db_path=self.db) as con:

            insert_fundamentals(con, self.clean)

            result = insert_fundamentals(
                con, revised
            )

            self.assertEqual(result, (3, 0))

            count = con.execute("""
                SELECT COUNT(*) FROM fundamentals
            """).fetchone()[0]

            self.assertEqual(count, 6)

    def test_12_availability_filter(self):

        with get_connection(db_path=self.db) as con:

            insert_fundamentals(con, self.clean)

            count = con.execute("""
                SELECT COUNT(*)
                FROM fundamentals
                WHERE available_date <= DATE '2025-05-31'
            """).fetchone()[0]

            self.assertEqual(count, 0)

    def test_13_transaction_rollback(self):

        with get_connection(db_path=self.db) as con:

            con.execute("BEGIN TRANSACTION")

            insert_fundamentals(con, self.clean)

            con.execute("ROLLBACK")

            count = con.execute("""
                SELECT COUNT(*) FROM fundamentals
            """).fetchone()[0]

            self.assertEqual(count, 0)

    def test_14_successful_pipeline(self):

        with patch(
            "etl.fundamental_pipeline.extract_company",
            return_value=(self.clean, 6, 0, [])
        ), patch(
            "etl.fundamental_pipeline.time.sleep"
        ):

            result = run_fundamental_etl(
                db_path=self.db
            )

        self.assertEqual(result["status"], "SUCCESS")
        self.assertEqual(result["rows_inserted"], 3)

    def test_15_partial_coverage_warning(self):

        errors = [{
            "ticker": "TEST.NS",
            "statement": "cashflow",
            "error": "Unavailable"
        }]

        with patch(
            "etl.fundamental_pipeline.extract_company",
            return_value=(self.clean, 5, 0, errors)
        ), patch(
            "etl.fundamental_pipeline.time.sleep"
        ):

            result = run_fundamental_etl(
                db_path=self.db
            )

        self.assertEqual(
            result["status"],
            "COMPLETED_WITH_WARNINGS"
        )

    def test_16_failed_pipeline_logged(self):

        with patch(
            "etl.fundamental_pipeline.extract_company",
            side_effect=RuntimeError("Provider failure")
        ), patch(
            "etl.fundamental_pipeline.time.sleep"
        ):

            with self.assertRaises(RuntimeError):

                run_fundamental_etl(
                    db_path=self.db
                )

        result = execute_query("""
            SELECT status
            FROM etl_logs
        """, db_path=self.db)

        self.assertEqual(
            result.iloc[0, 0],
            "FAILED"
        )
