
import unittest

from database.connection import execute_query


class TestFinancialQuality(unittest.TestCase):

    def scalar(self, sql):

        return execute_query(sql).iloc[0, 0]

    def test_01_active_universe(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM instruments
            WHERE is_active = TRUE
        """), 50)

    def test_02_stock_duplicates(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*) FROM (
                SELECT ticker, trade_date
                FROM market_prices
                GROUP BY ALL
                HAVING COUNT(*) > 1
            )
        """), 0)

    def test_03_benchmark_duplicates(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*) FROM (
                SELECT benchmark, trade_date
                FROM benchmark_prices
                GROUP BY ALL
                HAVING COUNT(*) > 1
            )
        """), 0)

    def test_04_valid_stock_prices(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM market_prices
            WHERE open IS NULL
               OR high IS NULL
               OR low IS NULL
               OR close IS NULL
               OR adjusted_close IS NULL
               OR NOT isfinite(open)
               OR NOT isfinite(high)
               OR NOT isfinite(low)
               OR NOT isfinite(close)
               OR NOT isfinite(adjusted_close)
               OR LEAST(
                   open, high, low,
                   close, adjusted_close
               ) <= 0
        """), 0)

    def test_05_ohlc_consistency(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM market_prices
            WHERE high < low
               OR high < open
               OR high < close
               OR low > open
               OR low > close
        """), 0)

    def test_06_valid_volume(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM market_prices
            WHERE volume IS NULL OR volume < 0
        """), 0)

    def test_07_benchmark_alignment(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM clean_market_prices m
            LEFT JOIN benchmark_prices b
              ON m.trade_date = b.trade_date
              AND b.benchmark = '^NSEI'
            WHERE b.trade_date IS NULL
        """), 0)

    def test_08_holiday_exclusion(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM clean_market_prices m
            JOIN instruments i USING (ticker)
            JOIN exchange_holidays h
              ON i.exchange = h.exchange
              AND m.trade_date = h.holiday_date
        """), 0)

    def test_09_finite_research_returns(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM research_daily_returns
            WHERE research_return IS NOT NULL
              AND NOT isfinite(research_return)
        """), 0)

    def test_10_anomaly_masking(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM research_daily_returns
            WHERE treatment = 'EXCLUDE_RETURN'
              AND research_return IS NOT NULL
        """), 0)

    def test_11_fundamental_values(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM fundamentals
            WHERE metric_value IS NULL
               OR NOT isfinite(metric_value)
        """), 0)

    def test_12_availability_dates(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM fundamentals
            WHERE reporting_date IS NULL
               OR available_date IS NULL
               OR reporting_date > available_date
        """), 0)

    def test_13_financial_currency(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM fundamentals
            WHERE currency IS NULL
               OR TRIM(currency) = ''
        """), 0)

    def test_14_annual_statement_coverage(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM fundamental_statement_coverage
            WHERE period_type = 'ANNUAL'
              AND coverage_status = 'UNAVAILABLE'
        """), 0)

    def test_15_statement_coverage_grid(self):

        active = self.scalar("""
            SELECT COUNT(*)
            FROM instruments
            WHERE is_active = TRUE
        """)

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM fundamental_statement_coverage
        """), active * 6)

    def test_16_canonical_uniqueness(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*) FROM (
                SELECT
                    ticker,
                    reporting_date,
                    available_date,
                    period_type,
                    canonical_metric
                FROM canonical_fundamentals
                GROUP BY ALL
                HAVING COUNT(*) > 1
            )
        """), 0)

    def test_17_canonical_data_available(self):

        self.assertGreater(self.scalar("""
            SELECT COUNT(*)
            FROM canonical_fundamentals
        """), 0)

    def test_18_aligned_benchmark_returns(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM aligned_price_returns
            WHERE benchmark_price_return IS NULL
               OR NOT isfinite(benchmark_price_return)
        """), 0)

    def test_19_aligned_stock_returns(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*)
            FROM aligned_price_returns
            WHERE stock_price_return IS NOT NULL
              AND NOT isfinite(stock_price_return)
        """), 0)

    def test_20_fundamental_duplicates(self):

        self.assertEqual(self.scalar("""
            SELECT COUNT(*) FROM (
                SELECT
                    ticker,
                    reporting_date,
                    available_date,
                    period_type,
                    statement_type,
                    metric_name
                FROM fundamentals
                GROUP BY ALL
                HAVING COUNT(*) > 1
            )
        """), 0)
