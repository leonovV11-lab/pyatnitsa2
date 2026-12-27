"""Adversarial tests of the warning clock and the separate spot execution clock."""

import unittest

import numpy as np

import research_launch_paths as p


def market(n=2):
    x = np.full((300, n, 9), 100.0)
    x[:, :, 5] = 5000.0
    return x, np.full(n, 100.0)


class TimingTest(unittest.TestCase):
    def test_early_time_uses_close_not_open(self):
        x, r = market(5)
        x[11:, 0, 3] = 101
        x[10:, 1, 3] = 101
        x[15:, :, 3] = 104
        x[9, 2, 3] = 97.5
        x[13, 3, 3] = np.nan
        x[16, 4, 3] = np.nan
        y = p.targets(x, r)
        np.testing.assert_array_equal(y["early"], [1, 0, 0, 0, 1])
        self.assertEqual(y["lead"][0], 60)
        self.assertEqual(y["lead"][1], 55)
        self.assertEqual(y["hit"][0], 80)
        self.assertEqual(y["too_soon"][1], True)
        self.assertTrue(np.isfinite(y["change24"][0]))

    def test_high_and_unfinished_future_not_accepted(self):
        x, r = market()
        x[:, 0, 1] = 106
        x[288:, :, 3] = 120.0
        self.assertFalse(p.targets(x, r)["early"].any())
        with self.assertRaises(ValueError):
            p.targets(x[:287], r)
        with self.assertRaises(ValueError):
            p.paths(x[:-1], r, lag=3)

    def test_price_collar_does_not_backfill(self):
        x, r = market(4)
        x[0, :, 0] = 90.0
        x[1, 0, 0] = 100.5
        x[1, 1, 0] = 100.5001
        x[1, 2, 5] = 0
        x[1, 3, 0] = np.nan
        y = p.paths(x, r)
        np.testing.assert_array_equal(y["entry"], [1, -1, -1, -1])
        np.testing.assert_array_equal(y["net"][1:], 0)
        self.assertEqual(y["exit"][0], 290)
        self.assertAlmostEqual(y["net"][0], 100 * p.SELL / (100.5 * p.BUY) - 1)

    def test_decimal_boundary_is_inclusive(self):
        x, r = market(3)
        r[:] = [0.07, 0.01, 0.03]
        x[:, :, :4] = r[None, :, None]
        x[11:, 0, 3] = 0.0707
        x[19:, 1, 3] = 0.0104
        x[3, 2, 3] = 0.02925
        self.assertEqual(p.targets(x, r)["lead"][0], 60)
        self.assertEqual(p.targets(x, r)["hit"][1], 100)
        self.assertEqual(p.paths(x, r)["why"][2], p.STOP)

    def test_closed_trailing_and_stop_with_gap_after_decision(self):
        x, r = market()
        x[4, 0, 3] = 103
        x[5, 0, 3] = 103 * 0.9875
        x[5, 1, 3] = 97.5
        x[6, :, 0] = 140
        x[7, :, 0] = [100, 88]
        y = p.paths(x, r)
        np.testing.assert_array_equal(y["exit"], [7, 7])
        np.testing.assert_array_equal(y["why"], [p.TRAIL, p.STOP])
        np.testing.assert_allclose(y["net"], np.array([1.0, 0.88]) * p.SELL / p.BUY - 1)

    def test_retry_gap_and_delisting(self):
        x, r = market(3)
        x[2, 0:2, 3] = 95.0
        x[4:10, 0, 5] = 0
        x[4:9, 1, 5] = 0
        x[3, 2, :] = np.nan
        y = p.paths(x, r)
        self.assertEqual(y["net"][0], -1.0)
        self.assertEqual(y["why"][0], p.LOST)
        self.assertEqual(y["exit"][1], 9)
        self.assertEqual(y["why"][2], p.GAP)
        self.assertEqual(y["exit"][2], 5)

    def test_stress_waits_at_both_ends(self):
        x, r = market(1)
        x[1, 0, 0] = 130
        x[294, 0, 0] = 105
        y = p.paths(x, r, lag=3)
        self.assertEqual(y["entry"][0], 3)
        self.assertEqual(y["exit"][0], 294)
        self.assertAlmostEqual(
            y["net"][0], 1.05 * (0.997 * 0.996) / (1.003 * 1.004) - 1
        )
        self.assertGreater(y["net"][0], 0)
        self.assertEqual(p.paths(x, r)["entry"][0], -1)

    def test_exit_does_not_depend_on_later_prices(self):
        x, r = market()
        x[12, :, 3] = 96.0
        y = p.paths(x, r)
        x[15:, :, :] = np.nan
        for name, v in p.paths(x, r).items():
            np.testing.assert_array_equal(v, y[name])

    def test_unobserved_entry_has_no_cash_effect(self):
        x, r = market(3)
        x[1:] = np.nan
        y = p.paths(x, r)
        np.testing.assert_array_equal(y["entry"], -1)
        np.testing.assert_array_equal(y["exit"], -1)
        np.testing.assert_array_equal(y["net"], 0.0)
        self.assertTrue((y["why"] == p.INACTIVE).all())
