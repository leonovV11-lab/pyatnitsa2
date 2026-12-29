"""Match V18 entry prices while decoupling exit decisions."""

import unittest

import numpy as np

from research_launch_carry_fills import SCALE, buy, proceeds, sale
from research_launch_day_trade import BASE, HEAVY, execution, settle


def bars(price=20.0, volume=1000.0):
    a = np.ones((12, 9))
    a[:, :4] = price
    a[:, 4] = volume
    a[:, 5] = price * volume
    return a


class Fills(unittest.TestCase):
    def test_decimal_participation_never_loses_one_full_lot(self):
        for c, v, p, n in [
            (BASE, 0.010013, 99721.59, 10013),
            (HEAVY, 0.04001, 99676.48, 20005),
        ]:
            a = bars(p, v)
            f = buy(p, 100.0, a, c)
            self.assertEqual(f.status, "bought")
            self.assertEqual(f.lots, n)
            self.assertEqual(sale(100000, a[1], c).lots, n)
            a[1, 4] -= 1e-8
            self.assertEqual(sale(100000, a[1], c).lots, n - 1)

    def test_real_cost_and_limit(self):
        a = bars()
        f = buy(20.0, 100.0, a, BASE)
        self.assertEqual(f.status, "bought")
        self.assertLessEqual(-f.cash, 100)
        self.assertAlmostEqual(-f.cash, f.gross + f.impact + f.fee)
        self.assertEqual(f.lots, int(100 / (20 * BASE.buy) * SCALE))
        e = sale(f.lots, a[1], BASE)
        self.assertEqual(e.lots, f.lots)
        self.assertAlmostEqual(e.cash + e.fee + e.impact, e.gross)
        self.assertLess(e.cash + f.cash, 0.0)
        self.assertAlmostEqual(e.cash, proceeds(f.lots, 20.0, BASE))

    def test_quantity_rounds_and_residual_sells(self):
        a = bars(100, 29.0)
        f = buy(100.0, 90.0, a, BASE)
        self.assertEqual(f.lots, 29000000)
        self.assertTrue(f.partial)
        self.assertEqual(sale(20, a[1], BASE).lots, 20)
        a[1, 4:6] = [1e-7, 1e-5]
        self.assertEqual(sale(20, a[1], BASE).lots, 0)
        self.assertEqual(buy(100.0, 90.0, a, BASE).status, "small")
        a[0, 3] = 110.0
        self.assertEqual(buy(100.0, 90.0, a, BASE).status, "guard")

    def test_agrees_with_frozen_execution_layer(self):
        g = np.random.default_rng(913)
        n = 190
        v = g.uniform(0.01, 100000, n)
        grid = np.ones((36, n, 9))
        prices = v * g.uniform(0.993, 1.007, (36, n))
        grid[:, :, :4] = prices[:, :, None]
        grid[:, :, 4] = g.uniform(8.0, 25000.0, (36, n)) / v
        grid[:, :, 5] = grid[:, :, 4] * prices
        grid[3, 1:4, :] = np.nan
        grid[1, -3:, :] = np.nan
        for c in (BASE, HEAVY):
            amount = g.uniform(15, 100, n)
            plan = execution(grid, v, c)
            expected = settle(plan, amount)
            for i in range(n):
                f = buy(v[i], amount[i], grid[:12, i], c)
                self.assertEqual(f.status, expected.status[i])
                self.assertAlmostEqual(f.lots / SCALE, expected.units[i], 10)
                self.assertAlmostEqual(f.cash, -expected.cost[i], 9)
                other = grid[:12, i].copy()
                other[c.lag + 1 :] = np.nan
                self.assertEqual(f, buy(v[i], amount[i], other, c))

    def test_inclusive_and_one_step_above_limit(self):
        a = bars(100.0)
        a[1, :4] = 100.5 / 1.0015
        a[1, 5] = a[1, 4] * a[1, 0]
        self.assertEqual(buy(100.0, 90.0, a, BASE).status, "bought")
        a[1, 0] += 1e-8
        self.assertEqual(buy(100.0, 90.0, a, BASE).status, "limit")
