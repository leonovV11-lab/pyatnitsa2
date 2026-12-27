"""Hand-priced paths and differential checks on synthetic 5m candles."""

import math
import unittest

import numpy as np

from research_launch_check_paths import reference
from research_launch_paths import paths, targets


def flat(price=100.0):
    bars = np.ones((300, 9))
    bars[:, :4] = price
    return bars


class ReferenceTest(unittest.TestCase):
    def test_bad_inputs(self):
        bars = flat()
        for x in (bars[:-1], bars[:, :-1], bars[:, None, :]):
            with self.assertRaises(ValueError):
                reference(x, 100.0)
        for price in (0.0, -1.0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                reference(bars, price)
        for lag in (0, 2, 4):
            with self.assertRaises(ValueError):
                reference(bars, 100.0, lag)

    def test_warning_clock_and_barrier_order(self):
        bars = flat(0.07)
        bars[:, 1] = 1.0  # Ignore intrabar highs.
        bars[11, 3] = 0.0707
        bars[287, 3] = 0.0728
        bars[288, 3] = math.nan
        r = reference(bars, 0.07)
        self.assertTrue(r["early"])
        self.assertEqual((r["lead"], r["hit"]), (60, 1440))
        self.assertAlmostEqual(r["change24"], 0.04)
        bars[10, 3] = 0.0707
        r = reference(bars, 0.07)
        self.assertEqual((r["lead"], r["hit"]), (55, 1440))
        self.assertTrue(r["too_soon"])
        self.assertFalse(r["early"])
        bars[1, 3] = 0.06825
        r = reference(bars, 0.07)
        self.assertEqual((r["lead"], r["hit"]), (55, -1))

    def test_gaps_preserve_observed_events(self):
        for gap, lead, hit in ((0, -1, -1), (14, 60, -1), (16, 60, 80)):
            bars = flat()
            bars[11, 3], bars[15, 3] = 101, 104
            bars[gap, 3] = math.nan
            r = reference(bars, 100)
            self.assertEqual((r["lead"], r["hit"]), (lead, hit))
            self.assertEqual(r["early"], hit > 0)
            self.assertTrue(math.isnan(r["change24"]))

    def test_missed_order_does_not_erase_warning_or_retry(self):
        bars = flat()
        bars[11, 3] = 104
        for field, value, reason in (
            (0, math.nan, 0),
            (4, 0, 0),
            (5, 0, 0),
            (6, 0, 0),
            (0, 100.5 + 2e-12, 1),
            (0, 99.5 - 2e-12, 1),
        ):
            x = bars.copy()
            x[1, field] = value
            r = reference(x, 100)
            self.assertEqual((r["entry"], r["exit"], r["why"]), (-1, -1, reason))
            self.assertEqual((r["in_price"], r["out_price"], r["net"]), (0, 0, 0))
            self.assertTrue(r["early"])

    def test_entry_collar_stop_and_trail_use_fill_basis(self):
        for price in (99.5, 100.5, 100.5 + 5e-13):
            bars = flat()
            bars[1, 0] = price
            bars[1, 3] = price * 1.03
            bars[2, 3] = price * 1.06
            bars[3, 3] = price * 1.06 * 0.9875
            bars[4, 0], bars[5, 0] = 10, 104
            r = reference(bars, 100)
            self.assertEqual((r["entry"], r["exit"], r["why"]), (1, 5, 3))
            self.assertAlmostEqual(
                r["net"], 104 / price * 0.9985 * 0.998 / 1.0015 / 1.002 - 1
            )
            bars[3, 3] = price * 0.975  # Both rules fire, stop takes priority.
            self.assertEqual(reference(bars, 100)["why"], 2)

    def test_first_gap_forces_sale_with_bounded_retry(self):
        bars = flat()
        bars[3, 3] = 0
        bars[4, 3] = 90
        bars[5:10, 5] = 0
        bars[10, 0] = 88
        r = reference(bars, 100)
        self.assertEqual((r["exit"], r["why"], r["out_price"]), (10, 5, 88))
        bars[10, 6] = 0
        r = reference(bars, 100)
        self.assertEqual((r["exit"], r["why"], r["net"]), (11, 6, -1))

    def test_inclusive_price_at_outer_edge_of_tolerance(self):
        # Dividing the threshold back by the basis can put it a ULP outside.
        bars = flat(0.01)
        bars[11, 3] = 0.01 * (0.975 + 1e-14)
        self.assertEqual(reference(bars, 0.01)["why"], 2)
        bars[11, 3] = np.nextafter(bars[11, 3], math.inf)
        self.assertEqual(reference(bars, 0.01)["why"], 4)
        bars = flat(1.0)
        bars[11, 3] = 1.05
        bars[12:, 3] = 1.05 * (0.9875 + 1e-14)
        self.assertEqual(reference(bars, 1.0)["why"], 3)
        bars[12:, 3] = np.nextafter(bars[12, 3], math.inf)
        self.assertEqual(reference(bars, 1.0)["why"], 4)

    def test_stress_deadline_and_sixth_opening(self):
        bars = flat()
        bars[:3, 3] = 75
        bars[294:299, 0] = math.nan
        bars[299, 0] = 110
        r = reference(bars, 100, 3)
        self.assertEqual((r["entry"], r["exit"], r["why"]), (3, 299, 4))
        self.assertAlmostEqual(r["net"], 1.1 * 0.996 * 0.997 / 1.004 / 1.003 - 1)
        bars[299, 0] = math.nan
        r = reference(bars, 100, 3)
        self.assertEqual((r["exit"], r["why"], r["net"]), (300, 6, -1))
        bars[290, 3] = 97.5
        bars[294, 0] = 95
        r = reference(bars, 100, 3)
        self.assertEqual((r["exit"], r["why"]), (294, 2))

    def test_synthetic_markets_match_vectorized_results(self):
        rng = np.random.default_rng(6115)
        n = 192
        prices = 10 ** rng.uniform(-7, 5, n)
        bars = np.ones((300, n, 9))
        changes = rng.normal(size=(300, n)) * rng.uniform(0.0001, 0.01, n)
        bars[:, :, 3] = prices * np.exp(changes.cumsum(axis=0))
        bars[0, :, 0] = prices
        bars[1:, :, 0] = bars[:-1, :, 3]
        bars[:, :, 1] = np.maximum(bars[:, :, 0], bars[:, :, 3])
        bars[:, :, 2] = np.minimum(bars[:, :, 0], bars[:, :, 3])
        bars[rng.random((300, n)) < 0.002] = math.nan
        bars[rng.random((300, n)) < 0.04, 4:] = 0
        bars[30:, :5] = math.nan
        bars.flags.writeable = False
        for lag in (1, 3):
            batch = targets(bars, prices) | paths(bars, prices, lag=lag)
            rows = [reference(bars[:, j], prices[j], lag) for j in range(n)]
            self.assertEqual(rows[0].keys(), batch.keys())
            for key, actual in batch.items():
                expected = [row[key] for row in rows]
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-14, atol=1e-15, err_msg=f"{lag=} {key=}"
                )
