
import unittest
import numpy as np
import pandas as pd

from analytics.peer_analysis import (
    robust_zscore,
    peer_percentile,
    compare_peers
)

from analytics.relative_valuation import (
    calculate_valuation,
    VALUATION_METRICS
)


class TestRelativeValuation(unittest.TestCase):

    def sample(self):

        return pd.DataFrame([{

            "ticker": "TEST.NS",
            "industry": "Manufacturing",
            "financial_services": False,
            "currency_consistent": True,
            "currency": "INR",
            "quote_currency": "INR",
            "provider_financial_currency": "INR",
            "statement_categories": 3,
            "reporting_date": "2026-03-31",
            "valuation_date": "2026-12-16",
            "fetch_status": "SUCCESS",
            "market_cap": 1000.0,
            "net_income": 100.0,
            "shareholder_equity": 500.0,
            "operating_revenue": 2000.0,
            "total_debt": 200.0,
            "cash_and_equivalents": 100.0,
            "normalized_ebitda": 220.0,
            "free_cash_flow": 80.0

        }])

    def result(self, **changes):

        frame = self.sample()

        for key, value in changes.items():
            frame[key] = value

        return calculate_valuation(frame).iloc[0]

    def test_01_pe(self):
        self.assertAlmostEqual(
            self.result()["pe_proxy_multiple"], 10
        )

    def test_02_pb(self):
        self.assertAlmostEqual(
            self.result()["pb_proxy_multiple"], 2
        )

    def test_03_ps(self):
        self.assertAlmostEqual(
            self.result()["ps_proxy_multiple"], 0.5
        )

    def test_04_enterprise_value(self):
        self.assertAlmostEqual(
            self.result()["enterprise_value_proxy"], 1100
        )

    def test_05_ev_ebitda(self):
        self.assertAlmostEqual(
            self.result()[
                "ev_normalized_ebitda_proxy_multiple"
            ], 5
        )

    def test_06_earnings_yield(self):
        self.assertAlmostEqual(
            self.result()["earnings_yield_proxy"], 0.1
        )

    def test_07_fcf_yield(self):
        self.assertAlmostEqual(
            self.result()["fcf_yield_proxy"], 0.08
        )

    def test_08_negative_earnings(self):

        row = self.result(net_income=-100)

        self.assertTrue(
            np.isnan(row["pe_proxy_multiple"])
        )

        self.assertAlmostEqual(
            row["earnings_yield_proxy"], -0.1
        )

    def test_09_negative_equity(self):
        self.assertTrue(
            np.isnan(
                self.result(
                    shareholder_equity=-100
                )["pb_proxy_multiple"]
            )
        )

    def test_10_currency_mismatch(self):
        self.assertEqual(
            self.result(
                currency="USD"
            )["valuation_status"],
            "CURRENCY_MISMATCH"
        )

    def test_11_missing_market_cap(self):
        self.assertEqual(
            self.result(
                market_cap=np.nan
            )["valuation_status"],
            "MARKET_CAP_UNAVAILABLE"
        )

    def test_12_zero_market_cap(self):
        self.assertEqual(
            self.result(
                market_cap=0
            )["valuation_status"],
            "INVALID_MARKET_CAP"
        )

    def test_13_incomplete_statements(self):
        self.assertEqual(
            self.result(
                statement_categories=2
            )["valuation_status"],
            "INCOMPLETE_STATEMENTS"
        )

    def test_14_stale_statements(self):
        self.assertEqual(
            self.result(
                reporting_date="2023-03-31"
            )["valuation_status"],
            "STATEMENT_DATE_INELIGIBLE"
        )

    def test_15_future_statements(self):
        self.assertEqual(
            self.result(
                reporting_date="2027-03-31"
            )["valuation_status"],
            "STATEMENT_DATE_INELIGIBLE"
        )

    def test_16_financial_services(self):

        row = self.result(financial_services=True)

        self.assertTrue(
            np.isnan(row["ps_proxy_multiple"])
        )

        self.assertTrue(
            np.isnan(
                row["ev_normalized_ebitda_proxy_multiple"]
            )
        )

    def test_17_missing_debt(self):
        self.assertTrue(
            np.isnan(
                self.result(
                    total_debt=np.nan
                )["enterprise_value_proxy"]
            )
        )

    def test_18_negative_ebitda(self):
        self.assertTrue(
            np.isnan(
                self.result(
                    normalized_ebitda=-10
                )["ev_normalized_ebitda_proxy_multiple"]
            )
        )

    def test_19_robust_zscore(self):
        self.assertAlmostEqual(
            robust_zscore(4, [1, 2, 3]),
            1.3489795
        )

    def test_20_zero_mad(self):
        self.assertTrue(
            np.isnan(robust_zscore(4, [2, 2, 2]))
        )

    def test_21_percentile(self):
        self.assertAlmostEqual(
            peer_percentile(2, [1, 2, 3]), 50
        )

    def test_22_small_peer_group(self):
        self.assertTrue(
            np.isnan(peer_percentile(2, [1, 3]))
        )

    def test_23_provider_currency_conflict(self):
        self.assertEqual(
            self.result(
                provider_financial_currency="USD"
            )["valuation_status"],
            "PROVIDER_CURRENCY_CONFLICT"
        )

    def test_24_leave_one_out_peer_comparison(self):

        rows = []

        for i, value in enumerate([1, 2, 3, 4]):

            rows.append({

                "ticker": str(i),
                "industry": "Manufacturing",
                "reporting_date": "2026-03-31",
                "currency_consistent": True,
                "statement_categories": 3,
                "roe": value
            })

        result = compare_peers(
            pd.DataFrame(rows),
            ["roe"]
        )

        first = result.iloc[0]

        self.assertEqual(first["peer_count"], 3)
        self.assertEqual(first["peer_median"], 3)

    def test_25_failed_fetch(self):

        row = self.result(fetch_status="UNAVAILABLE")

        self.assertTrue(
            row[VALUATION_METRICS].isna().all()
        )

    def test_26_negative_fcf(self):

        row = self.result(free_cash_flow=-80)

        self.assertAlmostEqual(
            row["fcf_yield_proxy"], -0.08
        )
