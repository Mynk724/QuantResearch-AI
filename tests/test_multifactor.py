
import unittest
import numpy as np
import pandas as pd

from analytics.multifactor import (
    safe_ratio,
    rolling_volatility,
    downside_deviation,
    rolling_beta,
    directed_rank,
    dimension_score,
    weighted_composite,
    combine_current_scores,
    WEIGHTS
)


class TestMultifactor(unittest.TestCase):

    def test_01_ratio(self):

        result = safe_ratio(
            pd.Series([2.0]),
            pd.Series([4.0])
        )

        self.assertAlmostEqual(result.iloc[0], 0.5)

    def test_02_zero_denominator(self):

        result = safe_ratio(
            pd.Series([1.0]),
            pd.Series([0.0])
        )

        self.assertTrue(result.isna().all())

    def test_03_negative_denominator(self):

        result = safe_ratio(
            pd.Series([1.0]),
            pd.Series([-1.0])
        )

        self.assertTrue(result.isna().all())

    def test_04_missing_numerator(self):

        result = safe_ratio(
            pd.Series([np.nan]),
            pd.Series([1.0])
        )

        self.assertTrue(result.isna().all())

    def test_05_constant_volatility(self):

        values = pd.Series([0.01] * 30)

        self.assertAlmostEqual(
            rolling_volatility(values, 21).iloc[-1],
            0.0
        )

    def test_06_volatility_formula(self):

        values = pd.Series([0.01, -0.01] * 20)

        expected = (
            values.iloc[-21:].std(ddof=1)
            * np.sqrt(252)
        )

        self.assertAlmostEqual(
            rolling_volatility(values, 21).iloc[-1],
            expected
        )

    def test_07_insufficient_volatility_history(self):

        values = pd.Series([0.01] * 10)

        self.assertTrue(
            rolling_volatility(values, 21).isna().all()
        )

    def test_08_missing_return(self):

        values = pd.Series([0.01] * 21)
        values.iloc[5] = np.nan

        self.assertTrue(
            rolling_volatility(values, 21).isna().all()
        )

    def test_09_downside_positive_returns(self):

        values = pd.Series([0.01] * 30)

        self.assertAlmostEqual(
            downside_deviation(values, 21).iloc[-1],
            0.0
        )

    def test_10_downside_negative_returns(self):

        values = pd.Series([-0.01] * 30)

        self.assertAlmostEqual(
            downside_deviation(values, 21).iloc[-1],
            0.01 * np.sqrt(252)
        )

    def test_11_downside_mixed_returns(self):

        values = pd.Series([0.01, -0.02])

        self.assertAlmostEqual(
            downside_deviation(values, 2).iloc[-1],
            np.sqrt((0.02**2 / 2) * 252)
        )

    def test_12_beta_identity(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 300)
        )

        self.assertAlmostEqual(
            rolling_beta(values, values).iloc[-1],
            1.0
        )

    def test_13_beta_scaling(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 300)
        )

        self.assertAlmostEqual(
            rolling_beta(2 * values, values).iloc[-1],
            2.0
        )

    def test_14_constant_benchmark(self):

        values = pd.Series([0.01] * 300)

        self.assertTrue(
            rolling_beta(values, values).isna().all()
        )

    def test_15_insufficient_beta_history(self):

        values = pd.Series([0.01] * 30)

        self.assertTrue(
            rolling_beta(values, values).isna().all()
        )

    def test_16_beta_missing_pair(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 252)
        )

        stock = values.copy()
        stock.iloc[10] = np.nan

        self.assertTrue(
            rolling_beta(stock, values).isna().all()
        )

    def test_17_positive_rank(self):

        result = directed_rank(
            pd.Series(range(10))
        )

        self.assertEqual(result.iloc[-1], 1)

    def test_18_inverse_rank(self):

        result = directed_rank(
            pd.Series(range(10)),
            direction=-1
        )

        self.assertEqual(result.iloc[0], 1)

    def test_19_invalid_rank_direction(self):

        with self.assertRaises(ValueError):

            directed_rank(
                pd.Series(range(10)), direction=0
            )

    def test_20_rank_ties(self):

        result = directed_rank(
            pd.Series([1] * 10)
        )

        self.assertTrue(result.eq(0.5).all())

    def test_21_dimension_complete(self):

        frame = pd.DataFrame({
            "a": [0.2],
            "b": [0.8]
        })

        self.assertAlmostEqual(
            dimension_score(frame, ["a", "b"]).iloc[0],
            0.5
        )

    def test_22_dimension_missing(self):

        frame = pd.DataFrame({
            "a": [0.2],
            "b": [np.nan]
        })

        self.assertTrue(
            dimension_score(frame, ["a", "b"])
            .isna().all()
        )

    def test_23_composite_formula(self):

        frame = pd.DataFrame({
            "a": [0.2],
            "b": [0.8]
        })

        self.assertAlmostEqual(
            weighted_composite(
                frame, {"a": 0.25, "b": 0.75}
            ).iloc[0],
            0.65
        )

    def test_24_composite_missing(self):

        frame = pd.DataFrame({
            "a": [0.2],
            "b": [np.nan]
        })

        self.assertTrue(
            weighted_composite(
                frame, {"a": 0.5, "b": 0.5}
            ).isna().all()
        )

    def test_25_invalid_weight_sum(self):

        with self.assertRaises(ValueError):

            weighted_composite(
                pd.DataFrame({"a": [1]}),
                {"a": 0.5}
            )

    def test_26_negative_weight(self):

        with self.assertRaises(ValueError):

            weighted_composite(
                pd.DataFrame({"a": [1], "b": [1]}),
                {"a": -0.5, "b": 1.5}
            )

    def test_27_default_weights(self):

        self.assertAlmostEqual(
            sum(WEIGHTS.values()), 1.0
        )

    def test_28_no_future_volatility(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 300)
        )

        full = rolling_volatility(values, 63)
        partial = rolling_volatility(
            values.iloc[:200], 63
        )

        np.testing.assert_allclose(
            full.iloc[:200],
            partial,
            equal_nan=True
        )

    def test_29_no_future_beta(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 300)
        )

        full = rolling_beta(
            values, values, 63
        )

        partial = rolling_beta(
            values.iloc[:200],
            values.iloc[:200],
            63
        )

        np.testing.assert_allclose(
            full.iloc[:200],
            partial,
            equal_nan=True
        )

    def test_30_snapshot_date_mismatch(self):

        latest = pd.DataFrame({
            "ticker": ["TEST.NS"],
            "trade_date": ["2026-12-16"],
            "momentum_score": [0.5],
            "low_volatility_score": [0.5]
        })

        fundamentals = pd.DataFrame({
            "ticker": ["TEST.NS"],
            "score_group": ["NON_FINANCIAL"],
            "value_score": [0.5],
            "quality_score": [0.5],
            "value_metric_coverage": [1.0],
            "quality_metric_coverage": [1.0],
            "valuation_date": ["2026-12-15"],
            "reporting_date": ["2026-03-31"]
        })

        result = combine_current_scores(
            latest, fundamentals
        )

        self.assertTrue(
            result["current_multifactor_score"]
            .isna().all()
        )
