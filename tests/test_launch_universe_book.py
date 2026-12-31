"""Portfolio tests include overlap, delayed exits and the end of the sample."""

import unittest

import numpy as np

from research_launch_universe_book import Book
from research_launch_universe_features import DAY, HOUR, START


def quote(p, n=2):
    return np.tile([p, p, p, p, 10000.0, p * 10000.0], (n, 1))


def book(policy="early", length=DAY):
    return Book("impulse", policy, ("A-USDT", "BTC-USDT"), START, START + length)


class Portfolio(unittest.TestCase):
    def test_reservations_block_repeated_orders_and_apply_to_late_fill(self):
        b = book("late")
        b.request(START, 0, 100.0, 1e6)
        b.request(START, 0, 100.0, 1e6)
        b.advance(START, quote(100.0))
        b.request(START + 1, 0, 100.0, 1e6)
        self.assertEqual(len(b.orders), 1)
        b.advance(START + 1, quote(100.0))
        self.assertEqual(b.cash, 1000.0)
        b.advance(START + 2, quote(100.0))
        self.assertEqual(len(b.held), 1)
        self.assertLess(b.cash, 751)
        self.assertGreaterEqual(b.cash, 750)
        self.assertEqual(b.fills[0]["tick"], START + 3)
        self.assertEqual(b.orders[0]["status"], "bought")

    def test_trailing_stop_execution_later_than_trigger(self):
        b = book()
        b.request(START, 0, 100.0, 100000.0)
        for j in range(DAY):
            px = [100, 100, 110, 104, 93, 95][j] if j < 6 else 100
            b.advance(START + j, quote(px))
        q = b.summary()
        self.assertEqual((q["bought"], q["won"], q["days"]), (1, 0, 1))
        d = b.deals[0]
        self.assertEqual((d["reason"], d["end"]), ("trail", START + 6))
        self.assertLess(d["pnl"], 0.0)
        self.assertAlmostEqual(b.fills[-1]["price"], 95.0 * 0.9985)
        self.assertAlmostEqual(
            q["gross"] - q["fee"] - q["impact"] - q["dust"], q["final"] - 1000.0
        )
        self.assertAlmostEqual(b.days[0]["cash"], q["final"])

    def test_carry_crosses_midnight_accounting_once_and_no_new_last_hour(self):
        b = book(length=2 * DAY)
        for j in range(2 * DAY):
            t = START + j
            if j in (DAY - 2, 2 * DAY - HOUR):
                b.request(t, 1, 100.0, 50000.0)
            b.advance(t, quote(100.0 if j < DAY else 125.0))
        self.assertEqual(len(b.orders), 1)
        self.assertEqual([d["bought"] for d in b.days], [1, 0])
        self.assertEqual([d["won"] for d in b.days], [0, 1])
        self.assertEqual(b.days[0]["end"], b.days[1]["start"])
        self.assertGreater(b.days[0]["mark"], 0.0)
        self.assertEqual(b.summary()["hit"], 1)

    def test_unavailable_sale_is_written_off_and_tail_day_has_no_success_credit(self):
        b = book(length=DAY + 18)
        for j in range(DAY + 18):
            if j == DAY:
                b.request(START + j, 0, 100.0, 1e6)
            b.advance(
                START + j, quote(100.0) if j < DAY + 2 else np.full((2, 6), np.nan)
            )
        self.assertEqual(b.fills[-1]["side"], "writeoff")
        self.assertEqual(b.summary()["days"], 1)
        self.assertEqual(b.days[-1]["complete"], 0)
        self.assertEqual(b.summary()["hit"], 0)
        self.assertTrue(749.99 < b.summary()["final"] < 751)
        self.assertEqual(b.summary()["closed"], 1)

    def test_cooldown_and_funds_never_reused_while_pending(self):
        b = book()
        b.cash = 300.0
        b.request(START, 0, 100.0, 1e6)
        b.request(START, 1, 100.0, 1e6)
        self.assertEqual([o["reserve"] for o in b.orders], [250.0, 50.0])
        self.assertRaises(ValueError, b.advance, START + 1, quote(100.0))
