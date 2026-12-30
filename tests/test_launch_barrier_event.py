"""Race order, delayed execution and no use of candle highs or lows."""

import unittest
from decimal import Decimal

import numpy as np

from research_launch_adaptive_features import FACTORS, LIFE, TIME_EXIT, View
from research_launch_barrier_event import BarrierBook, cross, single
from research_launch_day_source import DAY
from research_launch_okx_fills import Grid
from research_launch_okx_source import START


def tape():
    return np.tile([100.0, 120.0, 80.0, 100.0, 5000.0, 500000.0, 1.0], (LIFE, 1))


def set_row(z, i, price):
    z[i, :4] = price
    z[i, 5] = 5000.0 * price


class Barrier(unittest.TestCase):
    def test_exact_decimal_boundary_is_inclusive(self):
        self.assertEqual(cross(105.0, 100.0), 1)
        self.assertEqual(cross(102.9, 98.0), 1)
        self.assertEqual(cross(98.0, 100.0), -1)
        self.assertEqual(cross(98.00001, 100.0), 0)
        self.assertEqual(cross(104.9999, 100.0), 0)
        self.assertRaises(ValueError, cross, 0.0, 1.0)

    def test_full_path_ignores_intrabar_high_and_low(self):
        z = tape()
        g = Grid(Decimal(".00001"), Decimal(".00001"), 1)
        a = single(g, 100.0, 100.0, z)
        self.assertEqual((a.event, a.trigger, a.last), (0, TIME_EXIT, TIME_EXIT + 2))
        self.assertLess(a.net, 0.0)
        set_row(z, 5, 106.0)
        set_row(z, 6, 80.0)
        set_row(z, 7, 90.0)
        b = single(g, 100.0, 100.0, z)
        self.assertEqual((b.event, b.trigger, b.last), (1, 6, 8))
        self.assertLess(b.net, -0.1)
        set_row(z, 3, 97.0)
        c = single(g, 100.0, 100.0, z)
        self.assertEqual((c.event, c.trigger, c.last), (-1, 4, 6))
        self.assertGreater(c.net, 0.0)

    def test_missing_future_is_distinct_from_missed_order(self):
        z = tape()
        g = Grid(Decimal(".00001"), Decimal(".00001"), 1)
        set_row(z, 0, 102.0)
        r = single(g, 100.0, 100.0, z)
        self.assertEqual((r.fill, r.net), (0.0, 0.0))
        self.assertTrue(np.isnan(r.event))
        z[14] = np.nan
        self.assertTrue(np.isnan(single(g, 100.0, 100.0, z).net))
        self.assertRaises(ValueError, single, g, 100.0, 100.0, z[:-1])

    def test_no_exit_liquidity_keeps_unsold_inventory(self):
        g = Grid(Decimal(".00001"), Decimal(".00001"), 1)
        z = tape()
        z[TIME_EXIT:, 4:] = 0.0
        r = single(g, 100.0, 100.0, z)
        self.assertEqual(r.fill, 1.0)
        self.assertGreater(r.left, 0)
        self.assertLess(r.net, -0.99)

    def test_model_and_portfolio_exit_agree_after_adverse_gap(self):
        g = Grid(Decimal(".00001"), Decimal(".00001"), 1)
        z = tape()
        set_row(z, 2, 106.0)
        set_row(z, 3, 109.0)
        set_row(z, 4, 96.0)
        b = BarrierBook("main", ("BTC",), (g,), START, START + DAY)
        q = View(
            START,
            ("BTC",),
            1,
            np.arange(1),
            np.array([100.0]),
            np.array([1e6]),
            np.array([100.0]),
            np.array([0.01]),
            np.ones(1),
            1.0,
            np.zeros((1, len(FACTORS))),
        )
        est = {k: np.ones(1) for k in ("rank", "expected", "p_fill", "p_win", "p_hit")}
        b.step(q, est, z[:6, None])
        self.assertEqual(len(b.deals), 1)
        self.assertEqual(b.deals[0]["reason"], "target")
        r = single(g, 100.0, 100.0, z)
        self.assertEqual(b.deals[0]["end"], START + r.last)
        self.assertAlmostEqual(b.deals[0]["pnl"], r.net * 100.0)
        self.assertLess(b.deals[0]["pnl"], 0.0)
        self.assertFalse(b.held)
