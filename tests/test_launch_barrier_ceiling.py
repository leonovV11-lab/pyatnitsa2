"""Adversarial checks on the hypothetical, post-outcome profit ceilings."""

import importlib
import itertools
import unittest
from decimal import Decimal

import numpy as np

from research_launch_barrier_ceiling import (
    SCALE,
    Arc,
    capacities,
    ceilings,
    certificate,
    coarse,
    optimize,
)
from research_launch_barrier_event import cross
from research_launch_day_source import DAY
from research_launch_day_trade import BASE
from research_launch_okx_fills import Grid, live, mark, purchase, sell


def bars(days=2):
    return np.tile(
        [100.0, 100.0, 100.0, 100.0, 10000.0, 1000000.0, 1.0], (days * DAY, 1)
    )


def set_candle(a, t, r, vol=10000.0):
    a[t, :4] = r
    a[t, 4:] = [vol, vol * r, 1.0]


def realized(a, g, t, budget, tail):
    f = purchase(g, 100.0, budget, a[t], a[t + 1], BASE)
    path = np.zeros(len(a) // DAY)
    if not f.steps:
        return path
    left, trigger, last, cash, nav = f.steps + tail, 0, 0.0, f.cash, 0.0
    for j in range(t + 1, len(a)):
        if left >= g.minimum:
            if live(a[j]):
                last = float(a[j, 3])
            if not trigger and (
                j + 1 >= min(len(a) - 12, t + 132)
                or (live(a[j]) and cross(last, f.price))
            ):
                trigger = j + 1
            if trigger and j >= trigger + BASE.lag:
                s = sell(g, left, a[j], BASE)
                cash += s.cash
                left -= s.steps
        if (j + 1) % DAY == 0:
            v = cash + (mark(g, left, last, BASE) if left >= g.minimum else 0.0)
            path[j // DAY] = v - nav
            nav = v
    return path


class Upper(unittest.TestCase):
    def test_smaller_size_profitable_after_partial_large_exit_loss(self):
        g = Grid(Decimal(".01"), Decimal(".01"), 5)
        a = bars()
        set_candle(a, 1, 100.0)
        set_candle(a, 2, 107.0)
        set_candle(a, 4, 112.0, 44.0)
        set_candle(a, 5, 65.0)
        edges = ceilings(a, g, 0, 100.0, 100.0, 3)
        self.assertEqual(len(edges), 1)
        self.assertEqual((edges[0].begin, edges[0].end, edges[0].carry), (0, 1, False))
        self.assertLess(realized(a, g, 0, 100.0, 0)[0], 0.0)
        self.assertGreater(realized(a, g, 0, 40.0, 0)[0], 3.0)
        for amount, tail in itertools.product(range(10, 101, 2), range(5)):
            self.assertLessEqual(
                realized(a, g, 0, amount, tail)[0], edges[0].gain / SCALE
            )

    def test_midnight_inventory_and_mark_are_not_free_capital(self):
        t = DAY - 6
        g = Grid(Decimal(".01"), Decimal(".01"), 4)
        a = bars()
        set_candle(a, DAY - 1, 104.0)
        set_candle(a, DAY, 107.0)
        set_candle(a, DAY + 2, 109.0)
        edges = ceilings(a, g, t, 100.0, 100.0, 0)
        self.assertEqual(
            [(q.day, q.begin, q.end, q.carry) for q in edges],
            [(0, 47, 48, False), (1, 0, 1, True)],
        )
        self.assertLess(edges[1].gain / SCALE, 5.1)
        for amount, tail in itertools.product(range(10, 101, 3), range(4)):
            actual = realized(a, g, t, amount, tail)
            self.assertTrue(np.all(actual <= np.array([e.gain / SCALE for e in edges])))

    def test_mark_until_actual_release_even_if_long_after_trigger(self):
        a = bars(3)
        g = Grid(Decimal(".01"), Decimal(".01"), 4)
        set_candle(a, 2, 109.0)
        a[3 : 2 * DAY, 4:] = 0.0
        set_candle(a, 2 * DAY, 120.0)
        edges = ceilings(a, g, 0, 100.0, 100.0, 0)
        self.assertEqual(len(edges), 3)
        self.assertEqual([e.end for e in edges], [48, 48, 1])
        self.assertLess(edges[1].gain / SCALE, 0.001)
        self.assertGreater(edges[2].gain / SCALE, 9.0)
        self.assertEqual(ceilings(a, g, len(a) - 12, 100.0, 100.0, 0), [])

    def test_daily_integer_dual_proves_bound_for_any_nonnegative_prices(self):
        x = [
            Arc(0, 0, 10, 1, False, 10),
            Arc(0, 0, 10, 2, False, 11),
            Arc(0, 0, 10, 3, False, 14),
            Arc(0, 4, 6, 3, False, 8),
            Arc(0, 0, 3, 1, True, 7),
        ]
        self.assertEqual(coarse(x), 40)
        self.assertEqual(certificate(x, {}), 50)
        self.assertEqual(certificate(x, {("entry", 0, -1): 10}), 40)
        self.assertRaises(ValueError, certificate, x, {("entry", 0, -1): -10})
        self.assertRaises(ValueError, certificate, x, {("unknown", 0, 0): 9})
        self.assertEqual(capacities(("held", 0, -1)), 8)
        self.assertEqual(capacities(("asset", 0, 1)), 1)
        try:
            scipy = importlib.import_module("scipy")
        except ImportError:
            self.skipTest("optional scientific runtime")
        self.assertTrue(scipy.__version__)
        price = optimize(x)
        self.assertGreaterEqual(certificate(x, price), 32)
        self.assertLessEqual(certificate(x, price), 34)
