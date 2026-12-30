"""Do not mistake a hindsight envelope for a forecast."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np

from research_launch_day_trade import BASE
from research_launch_okx_depth import best, layer, opportunity, scope, simulate
from research_launch_okx_fills import HORIZON, Grid, extreme, outcome

GRID = Grid(D(1), D("0.01"), 1)
FREE = replace(BASE, fee=0.0, impact=0.0)


def bar(price, volume):
    return [price, price, price, price, volume, price * volume, int(volume > 0)]


def move():
    z = np.array([bar(1.0, 20000.0)] * HORIZON, dtype=float)
    z[-1] = bar(1.2, 100_000.0)
    return z


class DepthTests(unittest.TestCase):
    def test_optimal_exit_can_reorder_but_not_reuse_volume(self):
        z = move()
        z[-1] = bar(2.0, 100.0)
        z[-3] = bar(1.5, 200.0)
        z[-2] = bar(0.9, 1000.0)
        # First sell 1 at 2 and 2 at 1.50. The rest stays in cash.
        q = opportunity(GRID, 1.0, 200_000.0, z, FREE)
        self.assertAlmostEqual(q.profit(1000.0), 2.0)
        self.assertAlmostEqual(q.profit(15.0), 1.25)
        self.assertAlmostEqual(q.profit(4.0), 0.4)
        self.assertEqual(q.profit(0.0), 0.0)
        self.assertRaises(ValueError, q.profit, -1.0)

    def test_fees_are_in_different_currencies_and_volume_limits_base(self):
        z = move()
        g = Grid(D("0.001"), D("0.00001"), 10)
        z[1] = bar(1.0, 100.0)
        q = opportunity(g, 1.0, 200000.0, z, BASE)
        self.assertAlmostEqual(q.profit(1000.0), 0.998 * 1.1982 * 0.998 - 1.0015)
        z[-1] = bar(1.2, 10.0)
        q = opportunity(g, 1.0, 200000.0, z, BASE)
        self.assertAlmostEqual(
            q.profit(1000.0), 0.1 * (1.1982 * 0.998 - 1.0015 / 0.998)
        )
        z[0] = bar(1.01, 100.0)
        self.assertEqual(opportunity(g, 1.0, 200000.0, z, BASE).profit(1000.0), 0.0)
        z[0] = bar(1.0, 100.0)
        # tick of .01 puts a 1.0015 quote over the 1.005 cap
        self.assertEqual(opportunity(GRID, 1.0, 200000.0, z, BASE).profit(1000.0), 0.0)

    def test_turnover_budget_rank_and_balance(self):
        z = move()
        q = opportunity(GRID, 1.0, 1000.0, z, FREE)
        self.assertAlmostEqual(q.profit(1000), 0.20)
        v = opportunity(GRID, 1.0, 1_000_000.0, z, FREE)
        names = tuple("ABCDEFGHIJK")
        cases = [q] + [v] * 10
        value, chosen = best(names, cases, 1000)
        self.assertAlmostEqual(value, 180.0)
        self.assertEqual(chosen, tuple("BCDEFGHIJ"))
        self.assertAlmostEqual(simulate(names, [cases] * 4, 1000)[0], 1.18**4 - 1)
        self.assertRaises(ValueError, simulate, names, [cases] * 3, 1000)

    def test_ignore_missing_hour_and_never_treat_zeros_as_trade_capacity(self):
        past = np.array(
            [[bar(1.0, 10.0), bar(1.0, 0.0), bar(1.0, 10.0)]] * 12, dtype=float
        )
        past[0, 2] = np.nan
        prices, hour, ok = scope(past)
        self.assertEqual(ok.tolist(), [True, True, False])
        self.assertEqual(hour[0], 120.0)
        self.assertEqual(hour[1], 0.0)
        self.assertEqual(prices[0], 1.0)
        grid = (GRID, GRID, GRID)
        z = np.tile(move()[:, None, :], (1, 3, 1))
        curves = layer(grid, past, z, FREE, np.array([0]))
        self.assertEqual(sum(w.profit(100) > 0 for w in curves), 1)
        self.assertRaises(ValueError, layer, grid, past, z, FREE, np.array([2]))
        z[1, 0] = bar(1.0, 0.0)
        self.assertEqual(layer(grid, past, z, FREE, None)[0].profit(100), 0.0)

    def test_bound_dominates_exact_orders_including_rounding_and_gaps(self):
        gen = np.random.default_rng(360360)
        g = Grid(D("0.01"), D("0.0001"), 10)
        checked = profitable = 0
        for _ in range(180):
            z = move()
            z[1] = bar(float(gen.uniform(0.99, 1.006)), float(gen.uniform(10, 20000)))
            for j in range(-6, 0):
                z[j] = bar(float(gen.uniform(0.94, 1.10)), float(gen.uniform(0, 5000)))
            if gen.random() < 0.5:
                z[-1] = np.nan
            budget = float(gen.uniform(170, 3000))
            money = float(gen.uniform(9000, 100000))
            q = opportunity(g, 1.0, money, z, BASE)
            pnl = outcome(g, 1.0, min(0.1 * budget, 0.001 * money), z, BASE)
            actual = q.profit(budget)
            self.assertLessEqual(pnl.pnl, actual + 1e-8)
            self.assertLessEqual(actual, 0.1 * budget * extreme(1.0, z, BASE) + 1e-8)
            self.assertLessEqual(actual, q.profit(2 * budget) + 1e-8)
            checked += int(pnl.bought)
            profitable += int(pnl.pnl > 0)
        self.assertGreater(checked, 50)
        self.assertGreater(profitable, 10)
