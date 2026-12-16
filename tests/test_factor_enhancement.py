
import unittest
import numpy as np
import pandas as pd

from analytics.factor_enhancement import (
    reversal,
    lagged_market_beta,
    residual_returns,
    residual_momentum,
    volume_surprise,
    liquidity_score,
    moving_average_reversal,
    rank_factor,
    select_factors,
    weighted_score
)


class TestFactorEnhancement(unittest.TestCase):

    def test_01_positive_returns_reversal(self):

        result = reversal(
            pd.Series([0.01] * 30), 5
        )

        self.assertLess(result.iloc[-1], 0)

    def test_02_negative_returns_reversal(self):

        result = reversal(
            pd.Series([-0.01] * 30), 5
        )

        self.assertGreater(result.iloc[-1], 0)

    def test_03_reversal_formula(self):

        result = reversal(
            pd.Series([0.01] * 10), 5
        )

        self.assertAlmostEqual(
            result.iloc[-1],
            -(1.01**5 - 1)
        )

    def test_04_beta_scaling(self):

        market = pd.Series(
            np.random.default_rng(42).normal(
                0, 0.01, 150
            )
        )

        beta = lagged_market_beta(
            2 * market, market
        )

        self.assertAlmostEqual(
            beta.iloc[-1], 2
        )

    def test_05_beta_lag(self):

        market = pd.Series(
            np.random.default_rng(42).normal(
                0, 0.01, 150
            )
        )

        stock = market.copy()

        original = lagged_market_beta(
            stock, market
        )

        stock.iloc[-1] = 10

        changed = lagged_market_beta(
            stock, market
        )

        self.assertAlmostEqual(
            original.iloc[-1],
            changed.iloc[-1]
        )

    def test_06_constant_market(self):

        market = pd.Series([0.01] * 150)

        result = lagged_market_beta(
            market, market
        )

        self.assertTrue(result.isna().all())

    def test_07_residual_identity(self):

        market = pd.Series(
            np.random.default_rng(42).normal(
                0, 0.01, 150
            )
        )

        residual = residual_returns(
            market, market
        )

        self.assertAlmostEqual(
            residual.iloc[-1], 0
        )

    def test_08_residual_momentum(self):

        result = residual_momentum(
            pd.Series([0.01] * 100), 63
        )

        self.assertAlmostEqual(
            result.iloc[-1], 0.63
        )

    def test_09_residual_missing(self):

        values = pd.Series([0.01] * 100)
        values.iloc[-1] = np.nan

        result = residual_momentum(
            values, 63
        )

        self.assertTrue(
            np.isnan(result.iloc[-1])
        )

    def test_10_constant_volume(self):

        result = volume_surprise(
            pd.Series([100] * 50)
        )

        self.assertAlmostEqual(
            result.iloc[-1], 0
        )

    def test_11_volume_spike(self):

        volume = pd.Series([100] * 50)
        volume.iloc[-1] = 200

        result = volume_surprise(volume)

        self.assertAlmostEqual(
            result.iloc[-1], np.log(2)
        )

    def test_12_zero_volume(self):

        volume = pd.Series([100] * 50)
        volume.iloc[-1] = 0

        result = volume_surprise(volume)

        self.assertTrue(
            np.isnan(result.iloc[-1])
        )

    def test_13_liquidity_formula(self):

        result = liquidity_score(
            pd.Series([0.01] * 30),
            pd.Series([100] * 30),
            pd.Series([1000] * 30)
        )

        self.assertAlmostEqual(
            result.iloc[-1], -1e-7
        )

    def test_14_liquidity_zero_price(self):

        result = liquidity_score(
            pd.Series([0.01] * 30),
            pd.Series([0] * 30),
            pd.Series([1000] * 30)
        )

        self.assertTrue(result.isna().all())

    def test_15_moving_average_constant(self):

        result = moving_average_reversal(
            pd.Series([100] * 30)
        )

        self.assertAlmostEqual(
            result.iloc[-1], 0
        )

    def test_16_moving_average_decline(self):

        close = pd.Series([100] * 30)
        close.iloc[-1] = 90

        result = moving_average_reversal(close)

        self.assertGreater(result.iloc[-1], 0)

    def test_17_rank_bounds(self):

        result = rank_factor(
            pd.Series(np.arange(30))
        )

        self.assertEqual(result.min(), 0)
        self.assertEqual(result.max(), 1)

    def test_18_rank_constant(self):

        result = rank_factor(
            pd.Series([1] * 30)
        )

        self.assertTrue(result.isna().all())

    def test_19_rank_insufficient(self):

        result = rank_factor(
            pd.Series(np.arange(10))
        )

        self.assertTrue(result.isna().all())

    def test_20_selection_redundancy(self):

        ic = pd.DataFrame({
            "a": [0.05] * 100,
            "b": [0.04] * 100
        })

        correlation = pd.DataFrame(
            [[1, 0.95], [0.95, 1]],
            index=["a", "b"],
            columns=["a", "b"]
        )

        result = select_factors(
            ic, correlation
        )

        self.assertEqual(
            list(result), ["a"]
        )

    def test_21_selection_negative(self):

        ic = pd.DataFrame({
            "a": [-0.05] * 100
        })

        correlation = pd.DataFrame(
            [[1]], index=["a"], columns=["a"]
        )

        self.assertEqual(
            select_factors(ic, correlation),
            {}
        )

    def test_22_selection_insufficient(self):

        ic = pd.DataFrame({
            "a": [0.05] * 10
        })

        correlation = pd.DataFrame(
            [[1]], index=["a"], columns=["a"]
        )

        self.assertEqual(
            select_factors(ic, correlation),
            {}
        )

    def test_23_weight_normalization(self):

        ic = pd.DataFrame({
            "a": [0.05] * 100,
            "b": [0.03] * 100
        })

        correlation = pd.DataFrame(
            [[1, 0.2], [0.2, 1]],
            index=["a", "b"],
            columns=["a", "b"]
        )

        result = select_factors(
            ic, correlation
        )

        self.assertAlmostEqual(
            sum(result.values()), 1
        )

    def test_24_composite_formula(self):

        frame = pd.DataFrame({
            "a": [0.8],
            "b": [0.4]
        })

        result = weighted_score(
            frame, {"a": 0.5, "b": 0.5}
        )

        self.assertAlmostEqual(
            result.iloc[0], 0.6
        )

    def test_25_composite_missing(self):

        frame = pd.DataFrame({
            "a": [0.8],
            "b": [np.nan]
        })

        result = weighted_score(
            frame, {"a": 0.5, "b": 0.5}
        )

        self.assertTrue(
            np.isnan(result.iloc[0])
        )

    def test_26_composite_no_selection(self):

        frame = pd.DataFrame({"a": [0.8]})

        result = weighted_score(frame, {})

        self.assertTrue(result.isna().all())

    def test_27_invalid_weights(self):

        frame = pd.DataFrame({"a": [0.8]})

        with self.assertRaises(ValueError):

            weighted_score(
                frame, {"a": 0.5}
            )
