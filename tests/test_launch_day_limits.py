"""The relaxed diagnostic may never fall below a feasible cash outcome."""

import itertools
import unittest

import numpy as np

from research_launch_day_limits import dual, envelope, reset_orders
from research_launch_day_trade import BASE, execution, settle


class CashEnvelope(unittest.TestCase):
    def test_small_exhaustive_integer_orders(self):
        rng = np.random.default_rng(127)
        for _ in range(40):
            # Zero, one and two units offered. Fractional LP relaxation is allowed.
            x = np.tile([1.0, 2.0], (6, 1))
            y = rng.uniform(-1, 1, (6, 2))
            budget = 5.0
            actual = -1.0
            for q in itertools.product(range(3), repeat=6):
                if sum(q) <= budget and sum(v > 0 for v in q) <= 4:
                    actual = max(actual, sum(y[i, j - 1] for i, j in enumerate(q) if j))
            limit = dual(x, y, budget, 4)
            self.assertGreaterEqual(limit + 1e-10, actual)
            self.assertLessEqual(limit, np.maximum(0, y.max(1)).sum() + 1e-6)

    def test_dollars_and_count_both_matter(self):
        x = np.ones((20, 2)) * np.array([10.0, 40.0])
        y = 0.20 * x
        self.assertAlmostEqual(dual(x, y, 300, 16), 60.0, places=5)
        self.assertAlmostEqual(dual(x, y, 900, 16), 128.0, places=5)
        self.assertEqual(dual(x[:0], y[:0], 200, 16), 0)
        self.assertRaises(ValueError, dual, x[:, ::-1], y, 800, 16)
        self.assertRaises(ValueError, dual, x, y, -1, 16)

    def test_capacity_delay_and_exit_order(self):
        a = np.ones((36, 1, 9))
        a[:, :, 4:6] = 20000.0
        a[30:32, 0, 4] = 500
        a[30, 0, 5] = 400
        a[31, 0, 5] = 700
        a[32:, 0, 4:7] = 0
        a[30, 0, :4] = 0.8
        a[31, 0, :4] = 1.4
        route = execution(a, np.ones(1), BASE)
        hour = np.array([500000.0])
        # Five units sold at .8 before any can be sold at 1.4.
        bound = envelope(route, hour, 1000.0)
        self.assertAlmostEqual(bound, 11 * BASE.sell - 10 * BASE.buy, places=5)
        self.assertAlmostEqual(envelope(route, hour, 1000.0, free=True), 1.0, places=5)
        self.assertGreater(envelope(route, hour, 1000.0, flexible=True), bound)
        for budget in np.arange(10.0, 100.0):
            x = settle(route, np.array([budget]))
            self.assertLessEqual(x.pnl[0], bound + 1e-8)
        self.assertEqual(envelope(route, hour * 0, 1000.0), 0)

    def test_prefix_uses_the_same_lot_grid_as_sale_execution(self):
        # The first (cheap) bar can fill only 50,000 whole lots.
        # Giving it a fractional lot would force an unwarranted loss and
        # reduce the apparent maximum attainable on the next (dearer) bar.
        a = np.ones((36, 1, 9))
        a[:, 0, :4] = 100_000.0
        a[:, 0, 4] = 0.1
        a[30, 0, :4] = 90_000.0
        a[30, 0, 4] = 0.0500008
        a[31, 0, :4] = 120_000.0
        a[31, 0, 4] = 0.05
        a[:, 0, 5] = a[:, 0, 4] * a[:, 0, 3]
        a[32:, 0, 4:7] = 0.0
        route = execution(a, np.array([100_000.0]), BASE)
        actual = settle(route, np.array([101.0]))
        self.assertGreater(actual.pnl[0], 4.28)
        limit = envelope(route, np.array([101_000.0]), 1_100.0)
        self.assertGreaterEqual(limit, actual.pnl[0])
        self.assertAlmostEqual(limit, actual.pnl[0], places=7)

    def test_replay_same_ideas_in_order(self):
        reserve = np.array([80.0, 100.0, 50.0])
        mask = np.array([1, 0, 1], bool)
        original = np.array([0.01, 0.1, 0.03])
        ids = reset_orders(reserve, mask, original, reserve, 125)
        self.assertEqual(ids.tolist(), [2])
        self.assertRaises(
            ValueError, reset_orders, reserve, mask, original, reserve, -300
        )
