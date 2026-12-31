"""The event and annual books use the same funded and delayed order arithmetic."""

import unittest

import numpy as np

from research_launch_universe_cash import (
    BASE,
    FREE,
    V27,
    acquire,
    dispose,
    mark,
    profile,
)


class Fills(unittest.TestCase):
    def test_rounding_capacity_and_conservation(self):
        row = np.array([100.0, 102.0, 99.0, 101.0, 100.0, 10100.0])
        f = acquire(BASE, 101.0, 200.0, row, row)
        self.assertEqual(f.status, "bought")
        self.assertAlmostEqual(f.price, 101.1515)
        self.assertEqual(f.gross_steps, 100000000)
        self.assertEqual(f.steps, 99800000)
        self.assertAlmostEqual(f.cash, -101.1515)
        self.assertAlmostEqual(f.fee, 101.1515 * 0.002)
        self.assertAlmostEqual(f.gross - f.fee - f.impact - f.dust, f.cash)
        self.assertTrue(f.partial)
        s = dispose(BASE, f.steps, row)
        self.assertAlmostEqual(s.cash, mark(BASE, f.steps, 101.0))
        self.assertEqual(s.steps, f.steps)
        self.assertAlmostEqual(s.cash, s.gross - s.impact - s.fee)
        s = dispose(BASE, f.steps, row * 0.25)
        self.assertEqual(s.steps, 25000000)
        self.assertTrue(s.partial)

    def test_different_guards_lot_minimum_and_price(self):
        bar = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 10000.0])
        no = bar.copy()
        no[4:] = 0
        self.assertEqual(acquire(BASE, 100.0, 50.0, bar, no).status, "absent")
        self.assertEqual(acquire(BASE, 100.0, 50.0, no, bar).status, "guard")
        self.assertEqual(acquire(BASE, 100.0, 50.0, bar * 1.01, bar).status, "guard")
        self.assertEqual(acquire(BASE, 100.0, 50.0, bar, bar * 1.01).status, "limit")
        self.assertEqual(acquire(V27, 100.0, 50.0, bar, bar * 1.01).status, "bought")
        self.assertEqual(acquire(BASE, 100.0, 10.0, bar, bar).status, "small")
        self.assertEqual(acquire(FREE, 100.0, 10.0, bar, bar).status, "bought")
        self.assertEqual(profile("impulse", "late").lag, 2)
        self.assertEqual(profile("universe", "btc").slots, 1)
        self.assertRaises(ValueError, profile, "impulse", "btc")
        self.assertRaises(ValueError, acquire, BASE, 100.0, float("nan"), bar, bar)
        self.assertEqual(dispose(BASE, 10, no).steps, 0)

    def test_dust_and_microcoins_do_not_create_cash(self):
        for px in (1e-8, 0.000000875, 1.53, 99991.123, 120000000.0):
            bar = np.array([px] * 4 + [100000.0 / px, 100000.0])
            f = acquire(BASE, px, 999.0, bar, bar)
            self.assertEqual(f.status, "bought")
            self.assertLessEqual(-f.cash, 999.0)
            self.assertAlmostEqual(f.gross - f.fee - f.impact - f.dust, f.cash)
            self.assertLessEqual(dispose(BASE, f.steps, bar).cash, -f.cash)
