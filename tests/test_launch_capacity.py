"""V13 tests of volume, timing, partial sales and outcome-aware labels."""

import unittest

import numpy as np

import research_launch_capacity as v


def bars(n=2, h=300):
    a = np.ones((h, n, 9))
    a[:, :, :4] = 100.0
    a[:, :, 4] = 100.0
    a[:, :, 5] = 10000.0
    return a


class Capacity(unittest.TestCase):
    def test_one_closed_hour_not_future(self):
        a = bars(2, 12)
        a[0, 1, 5] = 120000.0
        a[1:, 1, 5] = 0.0
        a[1:, 1, 6] = 0.0
        np.testing.assert_allclose(
            v.flow(a), [[1 / 12, 1 / 12, 1.0, 1.0], [1.0, 0.0, 1 / 12, 0.0]]
        )
        with self.assertRaises(ValueError):
            v.flow(bars(2, 13))

    def test_boundary_and_capacity(self):
        a = bars()
        a[0, 0, 3] = 100.5
        a[0, 1, 3] = 100.51
        a[1, :, 4:6] = [2.0, 202.0]
        r = v.paths(a, np.full(2, 100.0), np.full(2, 100.0), daily=True)
        self.assertAlmostEqual(r["entry_price"][0], 101.0)
        self.assertEqual(r["entry_cap"][0], 0.02)
        self.assertEqual(r["entry_cap"][1], 0.0)
        self.assertEqual(r["net"][1], 0.0)
        self.assertAlmostEqual(
            r["net"][0], (0.02 * 100 * v.SELL - 0.02 * 101 * v.BUY) / 100.0
        )
        self.assertEqual(r["due"][0], 290)

    def test_gap_prevents_entry_if_preflight_missing(self):
        for col in (3, 4, 5, 6):
            a = bars(1)
            a[0, 0, col] = np.nan
            p = v.paths(a, np.array([100.0]), np.array([100.0]), daily=True)
            self.assertEqual(p["entry_cap"][0], 0.0)

    def test_first_stop_sales_respect_future_bar_limit(self):
        a = bars(1)
        a[1, 0, 3] = 97.5
        a[2, 0, 4:6] = [8000.0, 8000.0]
        a[3:9, 0, 4:6] = [3.0, 270.0]
        p = v.paths(a, np.array([100.0]), np.array([100.0]), daily=True)
        self.assertEqual(p["due"][0], 3)
        np.testing.assert_allclose(p["sale_cap"][0], 0.03)
        self.assertAlmostEqual(p["net"][0], (0.18 * 90 * v.SELL - 100) / 100.0)
        self.assertAlmostEqual(p["unfilled"][0], 1 / v.BUY - 0.18)
        a[2, 0, :] = np.nan
        self.assertAlmostEqual(
            v.paths(a, np.array([100.0]), np.array([100.0]), daily=True)["net"][0],
            p["net"][0],
        )

    def test_time_limit_and_trailing_differ(self):
        a = bars(1, 825)
        a[1, 0, 3] = 103.0
        r = v.paths(a, np.array([100.0]), np.array([100.0]))
        self.assertEqual(r["due"][0], 817)
        q = v.paths(a[:300], np.array([100.0]), np.array([100.0]), daily=True)
        self.assertEqual(q["due"][0], 4)

    def test_cannot_size_from_future_or_use_a_short_path(self):
        with self.assertRaises(ValueError):
            v.paths(bars(), np.full(2, 100.0), np.full(2, 100.0))
        with self.assertRaises(ValueError):
            v.paths(bars(), np.full(2, 100.0), np.full(2, 0.0), daily=True)
