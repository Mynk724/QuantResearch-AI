
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

import pandas as pd

from streamlit.testing.v1 import AppTest

from dashboard.data_loader import (
    load_report,
    report_availability,
    select_company,
    available_columns
)

ROOT = Path(__file__).resolve().parents[1]


class TestDashboard(unittest.TestCase):

    def test_01_missing_report(self):

        with tempfile.TemporaryDirectory() as temp:

            self.assertTrue(
                load_report("market", temp).empty
            )

    def test_02_unknown_report(self):

        with self.assertRaises(KeyError):
            load_report("unknown")

    def test_03_company_selection(self):

        frame = pd.DataFrame({
            "ticker": ["A", "B"],
            "value": [1, 2]
        })

        result = select_company(frame, "A")

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["value"], 1)

    def test_04_empty_company_selection(self):

        self.assertTrue(
            select_company(pd.DataFrame(), "A").empty
        )

    def test_05_available_columns(self):

        frame = pd.DataFrame({"a": [1]})

        self.assertEqual(
            available_columns(frame, ["a", "b"]),
            ["a"]
        )

    def test_06_missing_snapshot_availability(self):

        with tempfile.TemporaryDirectory() as temp:

            self.assertFalse(
                report_availability(temp)
                ["available"].any()
            )

    def test_07_overview(self):

        self.run_page("Overview")

    def test_08_market_research(self):

        self.run_page("Market Research")

    def test_09_fundamental_analysis(self):

        self.run_page("Fundamental Analysis")

    def test_10_peer_comparison(self):

        self.run_page("Peer Comparison")

    def test_11_relative_valuation(self):

        self.run_page("Relative Valuation")

    def test_12_dcf_calculator(self):

        self.run_page("DCF and Reverse DCF")

    def test_13_monte_carlo(self):

        self.run_page("Monte Carlo")

    def test_14_financial_scoring(self):

        self.run_page("Financial Scoring")

    def test_15_research_quality(self):

        self.run_page("Research Quality")

    def test_16_cloud_missing_snapshot(self):

        with patch(
            "dashboard.data_loader.load_report",
            return_value=pd.DataFrame()
        ):

            app = AppTest.from_file(
                str(ROOT / "app.py"),
                default_timeout=60
            ).run()

            self.assertEqual(len(app.exception), 0)

            self.assertGreater(len(app.warning), 0)

            app.sidebar.radio[0].set_value(
                "DCF and Reverse DCF"
            ).run()

            self.assertEqual(len(app.exception), 0)

            self.assertGreater(len(app.metric), 0)

    def test_17_invalid_dcf_assumptions(self):

        app = self.run_page("DCF and Reverse DCF")

        for slider in app.slider:

            if slider.label == "Discount rate (%)":
                slider.set_value(4.0)

            if slider.label == "Terminal growth (%)":
                slider.set_value(5.0)

        app.run()

        self.assertEqual(len(app.exception), 0)
        self.assertGreater(len(app.error), 0)

    def run_page(self, page):

        app = AppTest.from_file(
            str(ROOT / "app.py"),
            default_timeout=60
        ).run()

        app.sidebar.radio[0].set_value(page).run()

        self.assertEqual(
            len(app.exception),
            0,
            str(app.exception)
        )

        self.assertEqual(app.title[0].value, page)

        return app
