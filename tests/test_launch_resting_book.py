"""Display price, real missed orders and dust cannot turn into free profit."""

import unittest
from decimal import Decimal as D

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_flow_controls import at
from research_launch_okx_fills import Grid
from research_launch_resting_book import Resting, acquire
from research_launch_resting_tape import Fact, limit


def setup():
    g = Grid(D(".01"), D(".01"), 5)
    bar = np.array([100.0, 101.0, 99.0, 100.0, 10000.0, 1000000.0, 1000000.0])
    bid = limit(g, 100.0, bar)
    return g, bar, Fact("ok", bid, D(100), D(10), D(30))


class Maker(unittest.TestCase):
    def test_independent_volume_rules_and_subminimum_partial(self):
        g, bar, e = setup()
        self.assertEqual(e.bid, D("99.85"))
        for name, amount in (("strict", 10), ("thin", 5), ("touch", 40)):
            f = acquire(name, g, 100.0, 100.0, bar, bar, e)
            self.assertEqual(
                (f.status, f.gross_steps, f.steps, f.impact),
                ("bought", amount, amount - 1, 0.0),
            )
            self.assertTrue(f.partial)
            self.assertAlmostEqual(f.cash, -amount * 0.9985)
            self.assertAlmostEqual(f.fee, -f.cash * 0.002)
        f = acquire(
            "strict", g, 100.0, 100.0, bar, bar, Fact("ok", e.bid, D(100), D(1))
        )
        self.assertEqual((f.status, f.steps), ("bought", 0))
        self.assertLess(f.cash, 0.0)

    def test_reject_unmatched_window_crossing_and_empty_book(self):
        g, b, e = setup()
        for status, cap, trace in (
            ("queued", 100.0, Fact("ok", e.bid, D(100))),
            ("uncovered", 100.0, Fact("missing", e.bid)),
            ("crossed", 100.0, Fact("ok", e.bid, e.bid, D(50))),
            ("small", 9.0, e),
        ):
            self.assertEqual(
                acquire("strict", g, 100.0, cap, b, b, trace).status, status
            )
        self.assertRaises(ValueError, acquire, "unknown", g, 100.0, 100.0, b, b, e)
        self.assertRaises(
            ValueError,
            acquire,
            "strict",
            g,
            100.0,
            100.0,
            b,
            b,
            Fact("ok", D(95), D(100), D(100)),
        )
        self.assertEqual(acquire("strict", g, 95.0, 100.0, b, b, e).status, "guard")

    def test_tiny_purchase_uses_cash_and_can_be_reused_once(self):
        g, b, e = setup()
        t = origin("2026-11-22")
        names = ("BTC",)
        book = Resting("strict", names, (g,), t, t + DAY)
        for tick in range(t, t + DAY, 6):
            z = {
                "tick": np.array([tick]),
                "asset": np.array([0]),
                "hour": np.array([1e6]),
                "limit": np.array([100.0]),
                "price": np.array([100.0]),
                "beta": np.array([1.0]),
                "trail": np.array([0.01]),
                "x": np.zeros((1, 13)),
            }
            q, _ = at(z, tick, names)
            data: dict = {
                k: np.array([0.25]) for k in ("expected", "p_fill", "p_win", "p_hit")
            }
            data["rank"] = np.array([int(tick < t + 12)])
            data["evidence"] = {0: Fact("ok", e.bid, D(100), D(4 if tick == t else 12))}
            book.step(q, data, np.tile(b, (6, 1, 1)))
            if tick == t:
                self.assertEqual(book.tail, {0: 3})
                self.assertLess(book.cash, 1000.0)
                self.assertEqual(book.deals[0]["reason"], "tiny")
            if tick == t + 6:
                self.assertFalse(book.tail)
                self.assertEqual(book.orders[1]["prior_tiny"], 3)
                self.assertEqual(book.held[0].steps, 14)
        r = book.summary()
        self.assertEqual((r["bought"], r["remaining"], r["closed"]), (2, 0, 2))
        self.assertAlmostEqual(r["pnl"], sum(f["cash"] for f in book.fills))
