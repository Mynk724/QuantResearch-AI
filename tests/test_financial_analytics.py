
import unittest

import numpy as np
import pandas as pd

from analytics.market_analysis import (
    annualized_volatility,
    maximum_drawdown,
    historical_var,
    historical_cvar,
    benchmark_statistics
)

from analytics.fundamental_analysis import (
    latest_statement_metrics,
    metric_coverage,
    statement_period_alignment
)

from analytics.data_access import (
    FinancialDataAccess
)


class TestFinancialAnalytics(unittest.TestCase):

    def test_01_zero_volatility(self):

        self.assertAlmostEqual(
            annualized_volatility(
                [0.01, 0.01, 0.01]
            ),
            0.0
        )

    def test_02_volatility_formula(self):

        values = pd.Series(
            [0.01, -0.02, 0.03]
        )

        expected = (
            values.std(ddof=1)
            * np.sqrt(252)
        )

        self.assertAlmostEqual(
            annualized_volatility(values),
            expected
        )

    def test_03_drawdown(self):

        self.assertAlmostEqual(
            maximum_drawdown(
                [100, 120, 90, 110]
            ),
            -0.25
        )

    def test_04_monotonic_drawdown(self):

        self.assertAlmostEqual(
            maximum_drawdown(
                [100, 110, 120]
            ),
            0.0
        )

    def test_05_invalid_price_path(self):

        self.assertTrue(
            np.isnan(
                maximum_drawdown(
                    [100, 0, 120]
                )
            )
        )

    def test_06_missing_price_path(self):

        self.assertTrue(
            np.isnan(
                maximum_drawdown(
                    [100, np.nan, 120]
                )
            )
        )

    def test_07_var_formula(self):

        values = np.linspace(
            -0.1, 0.1, 200
        )

        self.assertAlmostEqual(
            historical_var(values),
            -np.quantile(values, 0.05)
        )

    def test_08_cvar_tail(self):

        values = np.linspace(
            -0.1, 0.1, 200
        )

        threshold = np.quantile(
            values, 0.05
        )

        expected = -values[
            values <= threshold
        ].mean()

        self.assertAlmostEqual(
            historical_cvar(values),
            expected
        )

    def test_09_insufficient_var_data(self):

        self.assertTrue(
            np.isnan(
                historical_var([0.01, -0.02])
            )
        )

    def test_10_invalid_confidence(self):

        with self.assertRaises(ValueError):

            historical_var(
                np.zeros(200),
                confidence=1.5
            )

    def test_11_beta_formula(self):

        benchmark = np.linspace(
            -0.03, 0.03, 100
        )

        frame = pd.DataFrame({
            "stock_price_return": benchmark * 2,
            "benchmark_price_return": benchmark
        })

        result = benchmark_statistics(frame)

        self.assertAlmostEqual(
            result["beta"],
            2.0
        )

    def test_12_correlation_formula(self):

        benchmark = np.linspace(
            -0.03, 0.03, 100
        )

        frame = pd.DataFrame({
            "stock_price_return": -benchmark,
            "benchmark_price_return": benchmark
        })

        result = benchmark_statistics(frame)

        self.assertAlmostEqual(
            result["correlation"],
            -1.0
        )

    def test_13_constant_benchmark(self):

        frame = pd.DataFrame({
            "stock_price_return": np.arange(100),
            "benchmark_price_return": np.zeros(100)
        })

        result = benchmark_statistics(frame)

        self.assertTrue(
            np.isnan(result["beta"])
        )

    def test_14_insufficient_paired_data(self):

        frame = pd.DataFrame({
            "stock_price_return": [0.01, 0.02],
            "benchmark_price_return": [0.02, 0.03]
        })

        result = benchmark_statistics(frame)

        self.assertTrue(
            np.isnan(result["beta"])
        )

    def test_15_latest_statement_period(self):

        frame = pd.DataFrame({
            "ticker": ["TEST", "TEST", "TEST"],
            "period_type": ["ANNUAL"] * 3,
            "statement_type": ["INCOME"] * 3,
            "reporting_date": pd.to_datetime([
                "2024-03-31",
                "2025-03-31",
                "2025-03-31"
            ]),
            "canonical_metric": [
                "revenue",
                "revenue",
                "net_income"
            ],
            "metric_value": [100, 120, 20]
        })

        result = latest_statement_metrics(frame)

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result["reporting_date"].nunique(),
            1
        )

    def test_16_missing_metric_preserved(self):

        frame = pd.DataFrame({
            "ticker": ["TEST"],
            "canonical_metric": ["net_income"]
        })

        result = metric_coverage(
            frame,
            frame,
            1
        )

        eps = result.loc[
            result["metric"] == "diluted_eps",
            "latest_companies"
        ].iloc[0]

        self.assertEqual(eps, 0)

    def test_17_statement_alignment(self):

        frame = pd.DataFrame({
            "ticker": ["TEST"] * 3,
            "statement_type": [
                "INCOME",
                "BALANCE_SHEET",
                "CASH_FLOW"
            ],
            "reporting_date": pd.to_datetime([
                "2025-03-31",
                "2025-03-31",
                "2024-03-31"
            ])
        })

        result = statement_period_alignment(
            frame
        )

        self.assertFalse(
            bool(
                result["same_reporting_date"]
                .iloc[0]
            )
        )

    def test_18_invalid_period_type(self):

        access = FinancialDataAccess()

        with self.assertRaises(ValueError):

            access.fundamentals(
                period_type="INVALID"
            )
