"""Sell-initiated volume after activation, not candle touch."""

import unittest
from decimal import Decimal

import numpy as np

from research_launch_okx_fills import Grid
from research_launch_resting_tape import Trade, limit, summarize, targets, validate


def example():
    g = Grid(Decimal(".01"), Decimal(".1"), 1)
    guard = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 10000.0, 10000.0])
    trades = [
        Trade(1, 300005, "sell", Decimal(100), Decimal(1), "0"),
        Trade(2, 300005, "sell", Decimal("99.7"), Decimal(3), "0"),
        Trade(3, 300006, "sell", Decimal("99.8"), Decimal(4), "0"),
        Trade(4, 300030, "sell", Decimal("99.7"), Decimal(5), "1"),
        Trade(5, 300091, "buy", Decimal("99.5"), Decimal(2), "0"),
        Trade(6, 599999, "sell", Decimal("99.6"), Decimal(11), "0"),
    ]
    row = np.array([100.0, 100.0, 99.5, 99.6, 26.0, 0.0, 0.0])
    row[5:] = float(sum(t.price * t.size for t in trades))
    return g, guard, trades, row


class Tape(unittest.TestCase):
    def test_only_ordinary_sell_after_first_millisecond_can_fill(self):
        g, guard, trades, bar = example()
        bid = limit(g, 100.0, guard)
        self.assertEqual(bid, Decimal("99.8"))
        out = summarize(0, "ok", trades, bar, bid)
        self.assertTrue(out.covered)
        self.assertEqual((out.first, out.below, out.equal), (100, 11, 4))
        self.assertEqual(out.status, "ok")
        guard[3] = 99.9
        self.assertEqual(limit(g, 100.0, guard), Decimal("99.7"))

    def test_old_source_unknown_and_bad_aggregate_never_impute(self):
        g, guard, trades, bar = example()
        bid = limit(g, 100.0, guard)
        bad = trades.copy()
        bad[1] = Trade(2, 300005, "sell", Decimal("99.7"), Decimal(3), "")
        self.assertFalse(summarize(0, "ok", bad, bar, bid).covered)
        bar[4] += 1.0
        self.assertFalse(summarize(0, "ok", trades, bar, bid).covered)
        self.assertFalse(summarize(0, "empty", [], bar, bid).covered)
        bar[4:] = 0.0
        self.assertTrue(summarize(0, "empty", [], bar, bid).covered)
        self.assertFalse(summarize(0, "missing", [], bar, bid).covered)

    def test_outside_window_duplicate_missing_or_bad_print_fails(self):
        _, _, trades, _ = example()
        for rows in (
            trades + trades[-1:],
            trades[:-1] + [Trade(6, 600000, "sell", Decimal("99.6"), Decimal(11), "0")],
            trades[:3] + trades[4:],
            [Trade(7, 350000, "sell", Decimal(-1), Decimal(1), "0")],
        ):
            self.assertRaises(ValueError, validate, 0, rows)
        validate(0, trades)

    def test_all_preselected_candidates_even_those_not_ordered(self):
        z = {
            "tick": np.array([6, 6, 6, 12, 18]),
            "asset": np.array([1, 2, 3, 0, 0]),
            "raw_rank": np.array([0, 2, 1, 1, 1]),
        }
        self.assertEqual(targets(z, 30), [(6, 2, 2), (6, 3, 1), (12, 0, 1)])
