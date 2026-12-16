
import unittest
import numpy as np
import pandas as pd

from analytics.momentum_factors import (
    trailing_momentum,
    forward_return,
    cross_sectional_rank
)


class TestMomentumFactors(unittest.TestCase):

    def test_01_constant_returns(self):

        values = pd.Series([0.01] * 300)

        result = trailing_momentum(values, 21)

        self.assertAlmostEqual(
            result.iloc[-1], 1.01**21 - 1
        )

    def test_02_skip_period(self):

        values = pd.Series([0.01] * 300)

        result = trailing_momentum(values, 252, 21)

        self.assertAlmostEqual(
            result.iloc[-1], 1.01**231 - 1
        )

    def test_03_zero_returns(self):

        values = pd.Series([0.0] * 30)

        self.assertEqual(
            trailing_momentum(values, 21).iloc[-1],
            0
        )

    def test_04_negative_returns(self):

        values = pd.Series([-0.01] * 30)

        self.assertAlmostEqual(
            trailing_momentum(values, 21).iloc[-1],
            0.99**21 - 1
        )

    def test_05_insufficient_history(self):

        values = pd.Series([0.01] * 10)

        self.assertTrue(
            trailing_momentum(values, 21).isna().all()
        )

    def test_06_missing_return(self):

        values = pd.Series([0.01] * 21)
        values.iloc[10] = np.nan

        self.assertTrue(
            np.isnan(
                trailing_momentum(values, 21).iloc[-1]
            )
        )

    def test_07_invalid_return(self):

        values = pd.Series([0.01] * 21)
        values.iloc[10] = -1.5

        self.assertTrue(
            np.isnan(
                trailing_momentum(values, 21).iloc[-1]
            )
        )

    def test_08_invalid_window(self):

        with self.assertRaises(ValueError):
            trailing_momentum(pd.Series([0.01]), 5, 5)

    def test_09_negative_skip(self):

        with self.assertRaises(ValueError):
            trailing_momentum(pd.Series([0.01]), 5, -1)

    def test_10_forward_return(self):

        values = pd.Series([0.01] * 30)

        self.assertAlmostEqual(
            forward_return(values, 5).iloc[0],
            1.01**5 - 1
        )

    def test_11_forward_excludes_current(self):

        values = pd.Series([0.50, 0.10, 0.20])

        self.assertAlmostEqual(
            forward_return(values, 2).iloc[0],
            0.32
        )

    def test_12_forward_tail(self):

        values = pd.Series([0.01] * 30)

        self.assertTrue(
            forward_return(values, 5)
            .tail(5).isna().all()
        )

    def test_13_forward_missing(self):

        values = pd.Series([0.01, np.nan, 0.01])

        self.assertTrue(
            np.isnan(
                forward_return(values, 2).iloc[0]
            )
        )

    def test_14_invalid_horizon(self):

        with self.assertRaises(ValueError):
            forward_return(pd.Series([0.01]), 0)

    def test_15_rank_bounds(self):

        result = cross_sectional_rank(
            pd.Series(range(10))
        )

        self.assertEqual(result.min(), 0)
        self.assertEqual(result.max(), 1)

    def test_16_rank_ties(self):

        result = cross_sectional_rank(
            pd.Series([5] * 10)
        )

        self.assertTrue(result.eq(0.5).all())

    def test_17_insufficient_cross_section(self):

        result = cross_sectional_rank(
            pd.Series(range(5))
        )

        self.assertTrue(result.isna().all())

    def test_18_rank_missing(self):

        values = pd.Series(
            list(range(10)) + [np.nan]
        )

        result = cross_sectional_rank(values)

        self.assertTrue(np.isnan(result.iloc[-1]))

    def test_19_no_future_dependency(self):

        values = pd.Series(
            np.random.default_rng(42)
            .normal(0, 0.01, 300)
        )

        full = trailing_momentum(values, 63)

        truncated = trailing_momentum(
            values.iloc[:200], 63
        )

        np.testing.assert_allclose(
            full.iloc[:200],
            truncated,
            equal_nan=True
        )

    def test_20_skip_latest_month(self):

        values = pd.Series(
            [0.01] * 252
        )

        values.iloc[-21:] = 0.50

        self.assertAlmostEqual(
            trailing_momentum(
                values, 252, 21
            ).iloc[-1],
            1.01**231 - 1
        )
