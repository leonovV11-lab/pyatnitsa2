"""Side-specific costs and 6h maturity under exchange quantity increments."""

import unittest
from dataclasses import replace

import numpy as np

from research_launch_day_trade import BASE, HEAVY
from research_launch_okx_fills import Grid, extreme, mark, outcome, purchase, sell
from research_launch_okx_source import active


def bars(price=10.0, qty=50000.0):
    a = np.ones((72, 7))
    a[:, :4] = price
    a[:, 4] = qty
    a[:, 5] = price * qty
    return a


class Orders(unittest.TestCase):
    def setUp(self):
        self.g = Grid.from_item(
            replace(active()["BTC"], lot="0.01", minimum="0.1", tick="0.01")
        )

    def test_base_fee_and_dust_do_not_create_a_saleable_lot(self):
        t = bars()
        f = purchase(self.g, 10.0, 100.0, t[0], t[1], BASE)
        self.assertEqual(f.status, "bought")
        self.assertAlmostEqual(f.price, 10.02)
        self.assertEqual(f.gross_steps, 998)
        self.assertEqual(f.steps, 996)
        self.assertAlmostEqual(f.base_fee, 0.01996)
        self.assertAlmostEqual(f.dust_qty, 0.00004)
        self.assertAlmostEqual(-f.cash, 9.98 * 10.02)
        self.assertAlmostEqual(f.gross - f.fee - f.impact - f.dust, f.cash)
        s = sell(self.g, f.steps, t[66], BASE)
        self.assertEqual(s.steps, f.steps)
        self.assertAlmostEqual(s.price, 9.98)
        self.assertAlmostEqual(s.cash, 9.96 * 9.98 * 0.998)
        self.assertAlmostEqual(s.cash, s.gross - s.fee - s.impact)
        self.assertAlmostEqual(mark(self.g, f.steps, 10.0, BASE), s.cash)

    def test_invalid_price_guard_small_and_missing_volume(self):
        z = bars()

        def status():
            return purchase(self.g, 10.0, 100.0, z[0], z[1], BASE).status

        z[0, 3] = 10.051
        self.assertEqual(status(), "guard")
        z[0, 3] = 10.0
        z[1, 0] = 10.04
        self.assertEqual(status(), "limit")
        z[1] = bars(qty=0.0)[0]
        self.assertEqual(status(), "absent")
        z[1] = bars(qty=1.0)[0]
        self.assertEqual(status(), "small")
        self.assertEqual(sell(self.g, 9, z[0], BASE).status, "small")
        self.assertEqual(mark(self.g, 9, 10.0, BASE), 0)

    def test_partial_exit_fee_rounding_and_terminal_loss(self):
        z = bars()
        z[66:] = bars(11, qty=51)[:6]
        a = outcome(self.g, 10.0, 100.0, z, BASE)
        self.assertEqual(a.sales, 6)
        self.assertEqual(a.left, 996 - 51 * 6)
        self.assertAlmostEqual(a.writeoff, a.left * 0.01 * 11)
        self.assertAlmostEqual(a.pnl, 3.06 * 10.98 * 0.998 - 9.98 * 10.02)
        self.assertAlmostEqual(a.pnl, a.gross - a.impact - a.fee - a.dust - a.writeoff)
        self.assertGreaterEqual(extreme(10.0, z, BASE), a.pnl / 100)

    def test_delay_guard_and_empty_slots_are_not_trades(self):
        z = bars()
        z[1:3] = np.nan
        self.assertFalse(outcome(self.g, 10.0, 100.0, z, BASE).bought)
        self.assertFalse(outcome(self.g, 10.0, 100.0, z, HEAVY).bought)
        z[:] = np.nan
        self.assertEqual(extreme(10.0, z, BASE), 0.0)
        self.assertRaises(ValueError, outcome, self.g, 10.0, 100.0, z[:-1], BASE)

    def test_ideal_bound_does_not_apply_future_guard_as_a_choice(self):
        z = bars()
        z[-1] = bars(14.0)[-1]
        p = extreme(10.0, z, BASE)
        self.assertAlmostEqual(
            p, 1.4 * (1 - BASE.fee) ** 2 * (1 - BASE.impact) / (1 + BASE.impact) - 1
        )
        self.assertAlmostEqual(extreme(10.0, z, BASE, free=True), 0.4)
        self.assertGreater(p, outcome(self.g, 10.0, 100.0, z, BASE).pnl / 100)
