
import unittest
import numpy as np
import pandas as pd

from analytics.advanced_valuation import (
    normalize_fcf,
    capm_rate,
    multistage_dcf,
    reverse_dcf,
    monte_carlo_valuation
)

from analytics.industry_scoring import (
    industry_adjusted_scores
)

from analytics.financial_scoring import (
    INDUSTRIAL_METRICS
)


class TestAdvancedValuation(unittest.TestCase):

    def test_01_normalization(self):

        data = pd.DataFrame({
            "free_cash_flow": [10, 20, 100],
            "operating_revenue": [100, 200, 100]
        })

        value, count, margin = normalize_fcf(data, 300)

        self.assertAlmostEqual(value, 30)
        self.assertEqual(count, 3)
        self.assertAlmostEqual(margin, 0.1)

    def test_02_insufficient_history(self):

        data = pd.DataFrame({
            "free_cash_flow": [10, 20],
            "operating_revenue": [100, 200]
        })

        self.assertTrue(
            np.isnan(normalize_fcf(data, 300)[0])
        )

    def test_03_invalid_revenue(self):

        self.assertTrue(
            np.isnan(normalize_fcf(pd.DataFrame(), 0)[0])
        )

    def test_04_capm_identity(self):

        self.assertAlmostEqual(
            capm_rate(1, 0.065, 0.055),
            0.12
        )

    def test_05_capm_beta(self):

        self.assertGreater(
            capm_rate(1.5),
            capm_rate(0.5)
        )

    def test_06_invalid_beta(self):

        self.assertTrue(np.isnan(capm_rate(-1)))

    def test_07_missing_beta(self):

        self.assertTrue(np.isnan(capm_rate(np.nan)))

    def test_08_perpetuity(self):

        result = multistage_dcf(100, 0, 0.1, 0)

        self.assertAlmostEqual(
            result["equity_value_proxy"], 1000
        )

    def test_09_growth_path(self):

        result = multistage_dcf(100, 0.15, 0.12, 0.03)

        self.assertEqual(len(result["growth_path"]), 5)

        self.assertTrue(
            (np.diff(result["growth_path"]) < 0).all()
        )

    def test_10_growth_recovery(self):

        result = multistage_dcf(100, -0.05, 0.12, 0.03)

        self.assertTrue(
            (np.diff(result["growth_path"]) > 0).all()
        )

    def test_11_negative_fcf(self):

        with self.assertRaises(ValueError):
            multistage_dcf(-100, 0.08, 0.12)

    def test_12_invalid_terminal(self):

        with self.assertRaises(ValueError):
            multistage_dcf(100, 0.08, 0.03, 0.03)

    def test_13_invalid_growth(self):

        with self.assertRaises(ValueError):
            multistage_dcf(100, -1, 0.12)

    def test_14_value_decomposition(self):

        result = multistage_dcf(100, 0.08, 0.12)

        self.assertAlmostEqual(
            result["equity_value_proxy"],
            result["forecast_pv"] + result["terminal_pv"]
        )

    def test_15_reverse_recovery(self):

        value = multistage_dcf(
            100, 0.15, 0.12
        )["equity_value_proxy"]

        growth, status = reverse_dcf(100, value, 0.12)

        self.assertEqual(status, "AVAILABLE")
        self.assertAlmostEqual(growth, 0.15, places=7)

    def test_16_reverse_outside_range(self):

        growth, status = reverse_dcf(100, 1e12, 0.12)

        self.assertEqual(status, "OUTSIDE_SEARCH_RANGE")
        self.assertTrue(np.isnan(growth))

    def test_17_reverse_invalid_cap(self):

        growth, status = reverse_dcf(100, 0, 0.12)

        self.assertEqual(status, "INVALID_MARKET_CAP")

    def test_18_simulation_count(self):

        values, rejected = monte_carlo_valuation(
            100, 0.08, 0.12, n=1000
        )

        self.assertEqual(len(values) + rejected, 1000)

    def test_19_simulation_reproducibility(self):

        a, _ = monte_carlo_valuation(
            100, 0.08, 0.12, n=1000, seed=42
        )

        b, _ = monte_carlo_valuation(
            100, 0.08, 0.12, n=1000, seed=42
        )

        np.testing.assert_array_equal(a, b)

    def test_20_simulation_positive_values(self):

        values, _ = monte_carlo_valuation(
            100, 0.08, 0.12, n=1000
        )

        self.assertTrue(len(values) > 0)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue((values > 0).all())

    def test_21_discount_rate_monotonicity(self):

        a = multistage_dcf(
            100, 0.08, 0.10
        )["equity_value_proxy"]

        b = multistage_dcf(
            100, 0.08, 0.15
        )["equity_value_proxy"]

        self.assertGreater(a, b)

    def test_22_cash_flow_scaling(self):

        a = multistage_dcf(
            100, 0.08, 0.12
        )["equity_value_proxy"]

        b = multistage_dcf(
            200, 0.08, 0.12
        )["equity_value_proxy"]

        self.assertAlmostEqual(b, 2 * a)

    def test_23_small_industry_group(self):

        frame = self.score_frame(3)

        scores = industry_adjusted_scores(frame)

        self.assertTrue(
            scores["industry_composite_score"].isna().all()
        )

    def test_24_valid_industry_scores(self):

        frame = self.score_frame(5)

        scores = industry_adjusted_scores(frame)

        self.assertTrue(
            scores["industry_composite_score"]
            .between(0, 100).all()
        )

    def test_25_ineligible_industry_input(self):

        frame = self.score_frame(5)

        frame.loc[0, "currency_consistent"] = False

        scores = industry_adjusted_scores(frame)

        self.assertTrue(
            np.isnan(
                scores.loc[0, "industry_composite_score"]
            )
        )

    def test_26_fiscal_alignment(self):

        frame = self.score_frame(5)

        frame.loc[0, "reporting_date"] = "2024-03-31"

        scores = industry_adjusted_scores(frame)

        self.assertTrue(
            np.isnan(
                scores.loc[0, "industry_composite_score"]
            )
        )

    def score_frame(self, n):

        rows = []

        for i in range(n):

            row = {
                "ticker": f"TEST{i}",
                "industry": "Manufacturing",
                "financial_services": False,
                "currency_consistent": True,
                "statement_categories": 3,
                "reporting_date": "2026-03-31",
                "valuation_date": "2026-12-16",
                "quote_currency": "INR",
                "valuation_status": "AVAILABLE"
            }

            for metrics in INDUSTRIAL_METRICS.values():

                for metric in metrics:
                    row[metric] = float(i + 1)

            rows.append(row)

        return pd.DataFrame(rows)
