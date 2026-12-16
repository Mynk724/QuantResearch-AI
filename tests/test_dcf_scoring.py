
import unittest
import numpy as np
import pandas as pd

from analytics.dcf_valuation import (
    discounted_cash_flow,
    sensitivity_grid,
    evaluate_scenarios,
    dcf_eligibility
)

from analytics.financial_scoring import (
    percentile_scores,
    score_companies,
    WEIGHTS
)


class TestDCFScoring(unittest.TestCase):

    def dcf(self, **changes):

        params = {
            "base_fcf": 100,
            "growth": 0.08,
            "discount_rate": 0.12,
            "terminal_growth": 0.03
        }

        params.update(changes)

        return discounted_cash_flow(**params)

    def sample(self):

        return {
            "ticker": "TEST.NS",
            "industry": "Manufacturing",
            "financial_services": False,
            "valuation_status": "AVAILABLE",
            "valuation_date": "2026-12-16",
            "reporting_date": "2026-03-31",
            "statement_categories": 3,
            "currency_consistent": True,
            "currency": "INR",
            "quote_currency": "INR",
            "market_cap": 1000,
            "shares_outstanding": 100,
            "free_cash_flow": 100,
            "operating_cash_flow": 150,
            "roe": 0.2,
            "roa": 0.1,
            "roce_proxy": 0.15,
            "net_margin_proxy": 0.1,
            "revenue_yoy": 0.1,
            "net_income_yoy": 0.12,
            "revenue_cagr": 0.08,
            "debt_to_equity": 0.5,
            "cash_conversion": 1.2,
            "equity_to_assets": 0.5,
            "pe_proxy_multiple": 15,
            "pb_proxy_multiple": 2,
            "ev_normalized_ebitda_proxy_multiple": 10,
            "fcf_yield_proxy": 0.05
        }

    def score_frame(self):

        rows = []

        for i in range(5):

            row = self.sample()

            row["ticker"] = f"TEST{i}.NS"
            row["roe"] += i * 0.01

            rows.append(row)

        return pd.DataFrame(rows)

    def test_01_perpetuity_identity(self):

        result = self.dcf(
            growth=0,
            terminal_growth=0,
            discount_rate=0.10
        )

        self.assertAlmostEqual(
            result["equity_value_proxy"], 1000
        )

    def test_02_forecast_year_one(self):

        self.assertAlmostEqual(
            self.dcf()["forecast_cash_flows"][0],
            108
        )

    def test_03_forecast_year_five(self):

        self.assertAlmostEqual(
            self.dcf()["forecast_cash_flows"][-1],
            100 * 1.08**5
        )

    def test_04_value_decomposition(self):

        result = self.dcf()

        self.assertAlmostEqual(
            result["equity_value_proxy"],
            result["forecast_pv"]
            + result["terminal_pv"]
        )

    def test_05_terminal_share(self):

        self.assertTrue(
            0 < self.dcf()["terminal_value_share"] < 1
        )

    def test_06_negative_fcf(self):

        with self.assertRaises(ValueError):
            self.dcf(base_fcf=-100)

    def test_07_zero_fcf(self):

        with self.assertRaises(ValueError):
            self.dcf(base_fcf=0)

    def test_08_missing_fcf(self):

        with self.assertRaises(ValueError):
            self.dcf(base_fcf=np.nan)

    def test_09_invalid_terminal_growth(self):

        with self.assertRaises(ValueError):
            self.dcf(terminal_growth=0.12)

    def test_10_invalid_discount_rate(self):

        with self.assertRaises(ValueError):
            self.dcf(discount_rate=0)

    def test_11_invalid_growth(self):

        with self.assertRaises(ValueError):
            self.dcf(growth=-1)

    def test_12_invalid_horizon(self):

        with self.assertRaises(ValueError):
            self.dcf(years=0)

    def test_13_discount_rate_monotonicity(self):

        self.assertGreater(
            self.dcf(discount_rate=0.10)[
                "equity_value_proxy"
            ],
            self.dcf(discount_rate=0.15)[
                "equity_value_proxy"
            ]
        )

    def test_14_growth_monotonicity(self):

        self.assertGreater(
            self.dcf(growth=0.12)["equity_value_proxy"],
            self.dcf(growth=0.03)["equity_value_proxy"]
        )

    def test_15_sensitivity_size(self):

        self.assertEqual(
            len(sensitivity_grid(100)), 35
        )

    def test_16_sensitivity_invalid_combination(self):

        result = sensitivity_grid(
            100,
            discount_rates=[0.05],
            terminal_growth_rates=[0.05]
        )

        self.assertTrue(
            result["equity_value_proxy"].isna().all()
        )

    def test_17_scenario_count(self):

        result = evaluate_scenarios(
            pd.DataFrame([self.sample()])
        )

        self.assertEqual(len(result), 3)

    def test_18_scenario_order(self):

        result = evaluate_scenarios(
            pd.DataFrame([self.sample()])
        ).set_index("scenario")

        self.assertLess(
            result.loc["BEAR", "equity_value_proxy"],
            result.loc["BASE", "equity_value_proxy"]
        )

        self.assertLess(
            result.loc["BASE", "equity_value_proxy"],
            result.loc["BULL", "equity_value_proxy"]
        )

    def test_19_financial_services_exclusion(self):

        row = self.sample()
        row["financial_services"] = True

        self.assertEqual(
            dcf_eligibility(row),
            "FINANCIAL_SERVICES_EXCLUDED"
        )

    def test_20_currency_exclusion(self):

        row = self.sample()
        row["quote_currency"] = "USD"

        self.assertEqual(
            dcf_eligibility(row),
            "CURRENCY_MISMATCH"
        )

    def test_21_negative_operating_cash_flow(self):

        row = self.sample()
        row["operating_cash_flow"] = -100

        self.assertEqual(
            dcf_eligibility(row),
            "UNSUITABLE_OPERATING_CASH_FLOW"
        )

    def test_22_missing_share_count(self):

        row = self.sample()
        row["shares_outstanding"] = np.nan

        result = evaluate_scenarios(
            pd.DataFrame([row])
        )

        self.assertTrue(
            result[
                "implied_value_per_share_proxy"
            ].isna().all()
        )

        self.assertTrue(
            result["equity_value_proxy"].notna().all()
        )

    def test_23_percentile_direction(self):

        values = pd.Series([1, 2, 3, 4])

        result = percentile_scores(values, 1)

        self.assertEqual(result.iloc[0], 0)
        self.assertEqual(result.iloc[-1], 100)

    def test_24_inverse_percentile(self):

        result = percentile_scores(
            pd.Series([1, 2, 3, 4]), -1
        )

        self.assertEqual(result.iloc[0], 100)
        self.assertEqual(result.iloc[-1], 0)

    def test_25_tied_scores(self):

        result = percentile_scores(
            pd.Series([2, 2, 2, 2])
        )

        self.assertTrue(result.eq(50).all())

    def test_26_small_scoring_group(self):

        result = percentile_scores(
            pd.Series([1, 2, 3])
        )

        self.assertTrue(result.isna().all())

    def test_27_missing_score_input(self):

        result = percentile_scores(
            pd.Series([1, 2, 3, 4, np.nan])
        )

        self.assertTrue(np.isnan(result.iloc[-1]))

    def test_28_score_weights(self):

        self.assertAlmostEqual(
            sum(WEIGHTS.values()), 1
        )

    def test_29_composite_calculation(self):

        result = score_companies(
            self.score_frame()
        )

        row = result.iloc[0]

        expected = sum(
            row[f"{dimension}_score"] * weight
            for dimension, weight in WEIGHTS.items()
        )

        self.assertAlmostEqual(
            row["composite_score"], expected
        )

    def test_30_insufficient_valuation(self):

        frame = self.score_frame()

        frame.loc[0, "valuation_status"] = (
            "CURRENCY_MISMATCH"
        )

        result = score_companies(frame)

        self.assertTrue(
            np.isnan(result.iloc[0]["composite_score"])
        )

    def test_31_separate_financial_groups(self):

        frame = self.score_frame()

        frame["financial_services"] = True

        result = score_companies(frame)

        self.assertTrue(
            result["score_group"]
            .eq("FINANCIAL_SERVICES").all()
        )

    def test_32_missing_dimension(self):

        frame = self.score_frame()

        frame["roe"] = np.nan
        frame["roa"] = np.nan
        frame["roce_proxy"] = np.nan

        result = score_companies(frame)

        self.assertTrue(
            result["composite_score"].isna().all()
        )
