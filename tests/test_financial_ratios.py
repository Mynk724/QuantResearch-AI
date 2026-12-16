
import unittest

import numpy as np
import pandas as pd

from analytics.financial_ratios import (
    safe_divide,
    safe_growth,
    average_balance,
    annual_period_gap,
    calculate_cagr,
    growth_transition,
    build_financial_panel,
    calculate_ratios,
    calculate_growth,
    latest_company_snapshot
)

from analytics.financial_health import (
    assess_financial_health
)


class TestFinancialRatios(unittest.TestCase):

    def synthetic_panel(self):

        rows = []

        for year, multiplier in [
            (2023, 1.0),
            (2024, 1.1),
            (2025, 1.21)
        ]:

            rows.append({

                "ticker": "TEST.NS",

                "company_name": "Test Company",

                "industry": "Manufacturing",

                "industry_known": True,

                "financial_services": False,

                "reporting_date": pd.Timestamp(
                    f"{year}-03-31"
                ),

                "currency": "INR",

                "currency_consistent": True,

                "statement_categories": 3,

                "operating_revenue": 1000 * multiplier,

                "net_income": 100 * multiplier,

                "operating_income": 150 * multiplier,

                "normalized_ebitda": 200 * multiplier,

                "ebit": 150 * multiplier,

                "total_assets": 1000 * multiplier,

                "total_debt": 300 * multiplier,

                "shareholder_equity": 500 * multiplier,

                "total_liabilities": 500 * multiplier,

                "cash_and_equivalents": 100 * multiplier,

                "operating_cash_flow": 120 * multiplier,

                "free_cash_flow": 80 * multiplier,

                "capital_expenditure": -40 * multiplier
            })

        return pd.DataFrame(rows)

    def test_01_safe_division(self):

        self.assertAlmostEqual(
            safe_divide(20, 100),
            0.2
        )

    def test_02_zero_denominator(self):

        self.assertTrue(
            np.isnan(safe_divide(20, 0))
        )

    def test_03_negative_denominator(self):

        self.assertTrue(
            np.isnan(safe_divide(20, -100))
        )

    def test_04_missing_input(self):

        self.assertTrue(
            np.isnan(safe_divide(np.nan, 100))
        )

    def test_05_negative_numerator(self):

        self.assertAlmostEqual(
            safe_divide(-20, 100),
            -0.2
        )

    def test_06_average_balance(self):

        self.assertEqual(
            average_balance(120, 100),
            110
        )

    def test_07_missing_opening_balance(self):

        self.assertTrue(
            np.isnan(
                average_balance(120, np.nan)
            )
        )

    def test_08_negative_equity_average(self):

        self.assertTrue(
            np.isnan(
                average_balance(120, -20)
            )
        )

    def test_09_valid_growth(self):

        self.assertAlmostEqual(
            safe_growth(120, 100),
            0.2
        )

    def test_10_negative_growth_base(self):

        self.assertTrue(
            np.isnan(safe_growth(20, -10))
        )

    def test_11_zero_growth_base(self):

        self.assertTrue(
            np.isnan(safe_growth(20, 0))
        )

    def test_12_loss_to_profit(self):

        self.assertEqual(
            growth_transition(20, -10),
            "LOSS_TO_PROFIT"
        )

    def test_13_profit_to_loss(self):

        self.assertEqual(
            growth_transition(-20, 10),
            "PROFIT_TO_LOSS"
        )

    def test_14_cagr_formula(self):

        self.assertAlmostEqual(
            calculate_cagr(100, 121, 2),
            0.1
        )

    def test_15_invalid_cagr(self):

        self.assertTrue(
            np.isnan(
                calculate_cagr(-100, 121, 2)
            )
        )

    def test_16_annual_period(self):

        self.assertTrue(
            annual_period_gap(
                "2025-03-31",
                "2024-03-31"
            )
        )

    def test_17_missing_annual_period(self):

        self.assertFalse(
            annual_period_gap(
                "2025-03-31",
                "2023-03-31"
            )
        )

    def test_18_roe_formula(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[1]["roe"],
            110 / 525
        )

    def test_19_roa_formula(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[1]["roa"],
            110 / 1050
        )

    def test_20_debt_to_equity(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[0]["debt_to_equity"],
            0.6
        )

    def test_21_roce_proxy(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[1]["roce_proxy"],
            165 / 840
        )

    def test_22_cash_conversion(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[0]["cash_conversion"],
            1.2
        )

    def test_23_capex_intensity(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertAlmostEqual(
            result.iloc[0]["capex_intensity"],
            0.04
        )

    def test_24_financial_services_exclusion(self):

        panel = self.synthetic_panel()

        panel["financial_services"] = True

        result = calculate_ratios(panel)

        self.assertTrue(
            result["debt_to_equity"].isna().all()
        )

        self.assertTrue(
            result["roce_proxy"].isna().all()
        )

        self.assertTrue(
            result["fcf_margin_proxy"].isna().all()
        )

    def test_25_currency_change(self):

        panel = self.synthetic_panel()

        panel.loc[1, "currency"] = "USD"

        result = calculate_ratios(panel)

        self.assertTrue(
            np.isnan(result.iloc[1]["roe"])
        )

        self.assertTrue(
            np.isnan(result.iloc[2]["roe"])
        )

    def test_26_mixed_currency(self):

        panel = self.synthetic_panel()

        panel.loc[0, "currency_consistent"] = False

        result = calculate_ratios(panel)

        self.assertTrue(
            np.isnan(
                result.iloc[0]["debt_to_equity"]
            )
        )

    def test_27_latest_snapshot(self):

        result = latest_company_snapshot(
            self.synthetic_panel()
        )

        self.assertEqual(len(result), 1)

        self.assertEqual(
            result.iloc[0]["reporting_date"].year,
            2025
        )

    def test_28_growth_engine(self):

        result = calculate_growth(
            calculate_ratios(
                self.synthetic_panel()
            )
        )

        self.assertAlmostEqual(
            result.iloc[1]["revenue_yoy"],
            0.1
        )

    def test_29_no_first_year_roe(self):

        result = calculate_ratios(
            self.synthetic_panel()
        )

        self.assertTrue(
            np.isnan(result.iloc[0]["roe"])
        )

    def test_30_financial_health_flags(self):

        panel = self.synthetic_panel()

        panel.loc[2, "net_income"] = -100

        result = assess_financial_health(
            latest_company_snapshot(
                calculate_ratios(panel)
            )
        )

        self.assertIn(
            "NET_LOSS",
            result.iloc[0]["flags"]
        )

    def test_31_duplicate_metrics_rejected(self):

        frame = pd.DataFrame({

            "ticker": ["TEST.NS", "TEST.NS"],

            "reporting_date": pd.to_datetime([
                "2025-03-31",
                "2025-03-31"
            ]),

            "canonical_metric": [
                "net_income",
                "net_income"
            ],

            "period_type": [
                "ANNUAL",
                "ANNUAL"
            ]
        })

        with self.assertRaises(ValueError):

            build_financial_panel(
                frame,
                pd.DataFrame()
            )

    def test_32_financial_services_health(self):

        panel = self.synthetic_panel()

        panel["financial_services"] = True

        result = assess_financial_health(
            latest_company_snapshot(
                calculate_ratios(panel)
            )
        )

        self.assertEqual(
            result.iloc[0]["health_status"],
            "SPECIALIZED_REVIEW_REQUIRED"
        )
