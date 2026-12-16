
import unittest
import numpy as np
import pandas as pd

from analytics.statistical_research import (
    information_coefficient,
    quantile_spread,
    chronological_boundaries,
    eligible_partition,
    hac_mean_test,
    block_bootstrap_ci,
    apply_fdr,
    robust_zscore,
    sector_neutral_rank,
    daily_factor_statistics
)


class TestStatisticalResearch(unittest.TestCase):

    def test_01_positive_ic(self):

        x = np.arange(30)

        self.assertAlmostEqual(
            information_coefficient(x, x), 1
        )

    def test_02_negative_ic(self):

        x = np.arange(30)

        self.assertAlmostEqual(
            information_coefficient(x, -x), -1
        )

    def test_03_rank_ic(self):

        x = np.arange(30)

        self.assertAlmostEqual(
            information_coefficient(
                x, x**3, rank=True
            ), 1
        )

    def test_04_constant_factor(self):

        self.assertTrue(np.isnan(
            information_coefficient(
                np.ones(30), np.arange(30)
            )
        ))

    def test_05_constant_target(self):

        self.assertTrue(np.isnan(
            information_coefficient(
                np.arange(30), np.ones(30)
            )
        ))

    def test_06_insufficient_cross_section(self):

        self.assertTrue(np.isnan(
            information_coefficient(
                np.arange(10), np.arange(10)
            )
        ))

    def test_07_missing_pairs(self):

        x = np.arange(30, dtype=float)
        y = x.copy()
        x[0] = np.nan

        self.assertAlmostEqual(
            information_coefficient(x, y), 1
        )

    def test_08_infinite_pairs(self):

        x = np.arange(30, dtype=float)
        y = x.copy()
        x[0] = np.inf

        self.assertAlmostEqual(
            information_coefficient(x, y), 1
        )

    def test_09_positive_spread(self):

        x = np.arange(50)

        self.assertGreater(
            quantile_spread(x, x), 0
        )

    def test_10_negative_spread(self):

        x = np.arange(50)

        self.assertLess(
            quantile_spread(x, -x), 0
        )

    def test_11_constant_spread(self):

        self.assertTrue(np.isnan(
            quantile_spread(
                np.ones(50), np.arange(50)
            )
        ))

    def test_12_spread_insufficient_sample(self):

        self.assertTrue(np.isnan(
            quantile_spread(
                np.arange(10), np.arange(10)
            )
        ))

    def test_13_partition_boundaries(self):

        dates = pd.date_range(
            "2020-01-01", periods=100
        )

        a, b = chronological_boundaries(dates)

        self.assertEqual(a, dates[60])
        self.assertEqual(b, dates[80])

    def test_14_short_partition(self):

        with self.assertRaises(ValueError):

            chronological_boundaries(
                pd.date_range(
                    "2020-01-01", periods=10
                )
            )

    def test_15_cross_boundary_label(self):

        dates = pd.date_range(
            "2020-01-01", periods=10
        )

        frame = pd.DataFrame({
            "trade_date": dates,
            "label_end_5d": (
                dates + pd.Timedelta(days=5)
            ),
            "forward_return_5d": 0.01
        })

        result = eligible_partition(
            frame, 5, dates[0], dates[8]
        )

        self.assertEqual(len(result), 3)

    def test_16_invalid_label_order(self):

        frame = pd.DataFrame({
            "trade_date": [
                pd.Timestamp("2020-01-02")
            ],
            "label_end_5d": [
                pd.Timestamp("2020-01-01")
            ],
            "forward_return_5d": [0.1]
        })

        result = eligible_partition(
            frame, 5,
            pd.Timestamp("2020-01-01"),
            pd.Timestamp("2020-02-01")
        )

        self.assertTrue(result.empty)

    def test_17_hac_positive_mean(self):

        values = np.random.default_rng(42).normal(
            0.10, 0.02, 300
        )

        result = hac_mean_test(values, 20)

        self.assertGreater(result["mean"], 0)
        self.assertLess(result["hac_p"], 0.05)

    def test_18_hac_insufficient_sample(self):

        result = hac_mean_test(
            np.arange(10), 5
        )

        self.assertTrue(np.isnan(
            result["hac_p"]
        ))

    def test_19_hac_constant_series(self):

        result = hac_mean_test(
            np.ones(100), 5
        )

        self.assertTrue(np.isnan(
            result["hac_p"]
        ))

    def test_20_icir_formula(self):

        values = np.random.default_rng(42).normal(
            0.05, 0.1, 200
        )

        result = hac_mean_test(values, 5)

        self.assertAlmostEqual(
            result["icir"],
            values.mean() / values.std(ddof=1)
        )

    def test_21_bootstrap_order(self):

        values = np.arange(300, dtype=float)

        low, high = block_bootstrap_ci(
            values, 10, draws=200
        )

        self.assertLess(low, high)

    def test_22_bootstrap_reproducibility(self):

        values = np.arange(300, dtype=float)

        a = block_bootstrap_ci(
            values, 10, draws=200, seed=42
        )

        b = block_bootstrap_ci(
            values, 10, draws=200, seed=42
        )

        self.assertEqual(a, b)

    def test_23_bootstrap_insufficient_blocks(self):

        low, high = block_bootstrap_ci(
            np.arange(100), 63
        )

        self.assertTrue(np.isnan(low))
        self.assertTrue(np.isnan(high))

    def test_24_bootstrap_missing_values(self):

        values = np.arange(300, dtype=float)
        values[0] = np.nan

        low, high = block_bootstrap_ci(
            values, 10
        )

        self.assertTrue(np.isnan(low))
        self.assertTrue(np.isnan(high))

    def test_25_fdr_bounds(self):

        result = apply_fdr(
            [0.001, 0.02, 0.5]
        )

        self.assertTrue(
            result.between(0, 1).all()
        )

    def test_26_fdr_missing(self):

        result = apply_fdr(
            [0.01, np.nan, 0.5]
        )

        self.assertTrue(np.isnan(
            result.iloc[1]
        ))

    def test_27_fdr_not_smaller(self):

        values = pd.Series(
            [0.001, 0.01, 0.1, 0.5]
        )

        result = apply_fdr(values)

        self.assertTrue(
            result.ge(values).all()
        )

    def test_28_robust_z_bounds(self):

        result = robust_zscore(
            pd.Series([1, 2, 3, 4, 10000])
        )

        self.assertTrue(
            result.between(-3, 3).all()
        )

    def test_29_robust_z_constant(self):

        result = robust_zscore(
            pd.Series([1] * 20)
        )

        self.assertTrue(result.isna().all())

    def test_30_robust_z_median(self):

        result = robust_zscore(
            pd.Series([1, 2, 3, 4, 5])
        )

        self.assertEqual(result.iloc[2], 0)

    def test_31_sector_rank(self):

        frame = pd.DataFrame({
            "industry": ["A"] * 4 + ["B"] * 4,
            "factor": [1, 2, 3, 4, 10, 20, 30, 40]
        })

        result = sector_neutral_rank(
            frame, "factor"
        )

        self.assertEqual(result.iloc[3], 1)
        self.assertEqual(result.iloc[7], 1)

    def test_32_sector_small_group(self):

        frame = pd.DataFrame({
            "industry": ["A"] * 3,
            "factor": [1, 2, 3]
        })

        result = sector_neutral_rank(
            frame, "factor"
        )

        self.assertTrue(result.isna().all())

    def test_33_daily_factor_orientation(self):

        frame = pd.DataFrame({
            "trade_date": pd.Timestamp(
                "2020-01-01"
            ),
            "factor": np.arange(30),
            "forward_return_5d": -np.arange(30)
        })

        result = daily_factor_statistics(
            frame, "factor", 5, direction=-1
        )

        self.assertAlmostEqual(
            result["rank_ic"].iloc[0], 1
        )

    def test_34_daily_factor_separation(self):

        frame = pd.DataFrame({
            "trade_date": np.repeat(
                pd.date_range(
                    "2020-01-01", periods=2
                ), 30
            ),
            "factor": np.tile(np.arange(30), 2),
            "forward_return_5d": np.concatenate(
                [np.arange(30), -np.arange(30)]
            )
        })

        result = daily_factor_statistics(
            frame, "factor", 5
        )

        self.assertAlmostEqual(
            result["rank_ic"].iloc[0], 1
        )

        self.assertAlmostEqual(
            result["rank_ic"].iloc[1], -1
        )
