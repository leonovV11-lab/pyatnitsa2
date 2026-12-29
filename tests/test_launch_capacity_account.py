import unittest

import numpy as np

from research_launch_capacity_account import Account, check
from research_launch_panel import WEEK
from research_launch_paths import BUY, SELL


def facts():
    return {
        "names": np.array(["A", "B", "C"]),
        "asset": np.array([0, 1, 2]),
        "tick": np.zeros(3, int),
        "reference": np.full(3, 100.0),
        "turnover": np.full(3, 100000.0),
        "entry_price": np.full(3, 100.0),
        "entry_cap": np.array([0.5, 0.0, 0.9]),
        "due": np.array([3, 0, 4]),
        "sale_price": np.full((3, 6), 110.0),
        "sale_cap": np.full((3, 6), 0.05),
        "why": np.array([4, 1, 2]),
    }


def marks():
    return {"marks": np.full((WEEK, 3), 100.0), "ids": np.arange(3)}


class AccountChecks(unittest.TestCase):
    def test_partial_does_not_consume_extra_cash_or_promote(self):
        b = Account(0, 1)
        x = facts()
        b.advance(0, x, marks(), {0: [0, 1, 2]})
        d = b.totals()
        self.assertEqual((d["signals"], d["trades"], d["writeoffs"]), (2, 1, 1))
        self.assertAlmostEqual(d["final"], 1000 - 0.5 * 100 * BUY + 0.30 * 110 * SELL)
        self.assertAlmostEqual(d["residual_mark"], 0.2 * 100 * SELL)
        self.assertEqual(d["partial"], 1)
        self.assertEqual(len(b.fills), 8)
        self.assertAlmostEqual(b.curve[1], 1000)
        self.assertAlmostEqual(b.curve[2], 1000 - 0.5 * 100 * (BUY - SELL))
        self.assertAlmostEqual(b.trades[0]["pnl"], d["final"] - 1000.0)
        self.assertEqual(b.orders[1]["status"], "outside")
        self.assertEqual(b.orders[0]["budget"], 100)
        self.assertLess(check(b, [(0, marks())])["max_error"], 1e-8)
        b.fills[1]["amount"] += 0.1
        with self.assertRaises((ValueError, AssertionError)):
            check(b, [(0, marks())])

    def test_no_forced_writeoff_if_fully_sold(self):
        b = Account(0, 1)
        x = facts()
        x["sale_cap"][:] = 5
        x["ceiling"] = np.full(3, 30.0)
        b.advance(0, x, marks(), {0: [0, 2]})
        d = b.totals()
        self.assertEqual((d["partial"], d["writeoffs"], d["winning_trades"]), (0, 0, 2))
        self.assertEqual(d["peak_slots"], 2)
        self.assertEqual(b.orders[0]["budget"], 30)
        self.assertEqual(b.weeks[0]["positions"], 0)
        self.assertLess(check(b, [(0, marks())])["max_error"], 1e-8)

    def test_weekly_mark_carry_does_not_reset_cash(self):
        b = Account(0, 2)
        x = facts()
        x["tick"][:] = WEEK - 48
        x["due"][0] = 54
        b.advance(0, x, marks(), {WEEK - 48: [0]})
        self.assertEqual(b.weeks[0]["positions"], 1)
        with self.assertRaises(ValueError):
            b.totals()
        b.advance(1, x, marks(), {})
        self.assertEqual(b.weeks[0]["end"], b.weeks[1]["begin"])
        self.assertLess(check(b, [(0, marks()), (1, marks())])["max_error"], 1e-8)

    def test_no_fill_and_no_attempt_have_different_denominators(self):
        b = Account(0, 2)
        b.advance(0, facts(), marks(), {0: [1]})
        b.advance(1, facts(), marks(), {})
        d = b.totals()
        self.assertEqual(
            (d["signals"], d["trades"], d["partial"], d["empty_weeks"], d["final"]),
            (1, 0, 0, 2, 1000),
        )
        self.assertEqual(check(b, [(0, marks()), (1, marks())])["marks"], 2 * WEEK + 1)
