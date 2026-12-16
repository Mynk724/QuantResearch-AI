import json
import tempfile
import unittest

from pathlib import Path

import pandas as pd

from dashboard.factor_research import (
    load_factor_report,
    load_factor_audit
)


class TestFactorDashboard(unittest.TestCase):

    def test_01_missing_report(self):

        with tempfile.TemporaryDirectory() as directory:

            result = load_factor_report(
                "missing.csv",
                root=directory
            )

            self.assertTrue(result.empty)

    def test_02_report_loading(self):

        with tempfile.TemporaryDirectory() as directory:

            path = Path(directory) / "example.csv"

            pd.DataFrame({
                "factor": ["reversal"],
                "mean": [0.05]
            }).to_csv(path, index=False)

            result = load_factor_report(
                "example.csv",
                root=directory
            )

            self.assertEqual(len(result), 1)
            self.assertAlmostEqual(
                result.iloc[0]["mean"], 0.05
            )

    def test_03_missing_audit(self):

        with tempfile.TemporaryDirectory() as directory:

            self.assertEqual(
                load_factor_audit(root=directory),
                {}
            )

    def test_04_audit_loading(self):

        with tempfile.TemporaryDirectory() as directory:

            path = (
                Path(directory)
                / "reports/factor_consolidation"
            )

            path.mkdir(parents=True)

            (
                path / "factor_research_audit.json"
            ).write_text(
                json.dumps({"best_rank_ic": 0.05})
            )

            self.assertEqual(
                load_factor_audit(
                    root=directory
                )["best_rank_ic"],
                0.05
            )

    def test_05_dashboard_toggle(self):

        from streamlit.testing.v1 import AppTest

        root = Path(__file__).resolve().parents[1]

        app = AppTest.from_file(
            str(root / "app.py"),
            default_timeout=90
        ).run()

        toggle = next(
            item for item in app.checkbox
            if item.label == "Show Factor Research"
        )

        toggle.set_value(True).run()

        self.assertEqual(len(app.exception), 0)

        self.assertTrue(
            any(
                item.value == "Factor Research"
                for item in app.header
            )
        )

    def test_06_missing_snapshot_render(self):

        from unittest.mock import patch
        from streamlit.testing.v1 import AppTest

        with patch(
            "dashboard.factor_research.load_factor_audit",
            return_value={}
        ):

            app = AppTest.from_string(
                "from dashboard.factor_research "
                "import render_factor_research\n"
                "render_factor_research()",
                default_timeout=60
            ).run()

            self.assertEqual(len(app.exception), 0)
            self.assertGreater(len(app.info), 0)


if __name__ == "__main__":
    unittest.main()
