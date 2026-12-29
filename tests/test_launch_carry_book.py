"""Cash reservations, overnight marks, immutable exits and real lot accounting."""

import unittest

import numpy as np

from research_launch_carry_book import Book
from research_launch_carry_rank import Ranking
from research_launch_day_source import origin
from research_launch_day_trade import BASE

T = origin("2026-12-01")
NAMES = tuple([f"A{i:02d}USDT" for i in range(19)] + ["BTCUSDT"])


def rank(h, targets=(0,), ref=100.0, hour=2e6):
    vals = np.full(len(NAMES), ref)
    return Ranking(
        T + h * 12,
        NAMES,
        vals,
        vals * 0 + hour,
        vals * 0 + 2e7,
        np.arange(len(vals)),
        vals,
        vals,
        vals,
        vals,
        1.0,
        0.1,
        True,
        np.asarray(targets, dtype=int),
        np.array([0, 1]),
    )


def market(price=100.0, qty=10000.0):
    a = np.ones((12, len(NAMES), 9))
    a[:, :, :4] = price
    a[:, :, 4] = qty
    a[:, :, 5] = price * qty
    return a


class Holding(unittest.TestCase):
    def test_roll_position_and_charge_costs_once(self):
        b = Book("carry", T)
        for h in range(49):
            b.step(rank(h), market(), last=h == 48)
            if h == 23:
                d = b.days[0]
                self.assertEqual(d["open"], 1)
                self.assertLess(d["end"], 1000.0)
                self.assertLess(d["unrealized"], 0.0)
                self.assertEqual(d["realized"], 0.0)
                self.assertAlmostEqual(d["end"], d["cash"] + d["mark"])
        self.assertAlmostEqual(b.days[1]["pnl"], 0.0)
        self.assertEqual(len(b.orders), 1)
        self.assertEqual(len(b.fills), 2)
        self.assertAlmostEqual(b.cash, 1000.0 - b.fee - b.impact)
        self.assertAlmostEqual(b.cash, b.days[0]["end"])
        self.assertEqual(b.fills[0]["end_tick"], T + 2)
        self.assertEqual(b.fills[-1]["end_tick"], T + 48 * 12 + 7)
        self.assertEqual(len(b.held), 0)

    def test_mature_cash_may_only_be_reused_next_hour(self):
        b = Book("hourly", T)
        b.step(rank(0, range(9)), market())
        self.assertEqual(len(b.held), 9)
        self.assertAlmostEqual(sum(o["reserve"] for o in b.orders), 900.0)
        b.step(rank(1, range(9, 18)), market())
        self.assertEqual(len(b.held), 0)
        self.assertEqual(len(b.orders), 9)
        b.step(rank(2, range(9, 18)), market())
        self.assertEqual(len(b.held), 9)
        self.assertGreater(b.cash, 0.0)
        self.assertLess(sum(o["reserve"] for o in b.orders[9:]), 900.0)

    def test_partial_exit_never_cancelled_and_deal_reconciles(self):
        b = Book("hourly", T)
        b.step(rank(0), market())
        b.step(rank(1, ()), market(110.0, 2.0))
        self.assertIn(0, b.held)
        self.assertAlmostEqual(sum(x["units"] for x in b.fills[1:]), 0.12)
        self.assertEqual(len(b.fills), 7)
        b.step(rank(2), market(120.0))
        self.assertNotIn(0, b.held)
        self.assertAlmostEqual(b.deals[0]["pnl"], b.cash - 1000.0)
        self.assertAlmostEqual(b.realized, b.cash - 1000.0)
        self.assertEqual(b.fills[-1]["reason"], "rotation")
        self.assertTrue(b.deals[0]["pnl"] > 0)
        self.assertEqual(len(b.orders), 1)

    def test_forced_exit_and_market_eligibility(self):
        b = Book("forced", T)
        for h in range(3):
            b.step(rank(h), market())
        self.assertEqual(b.fills[-1]["end_tick"], T + 31)
        self.assertEqual(len(b.held), 0)
        r = rank(3)
        r.index[0] = 19
        b.step(r, market())
        self.assertEqual(len(b.orders), 1)

    def test_stale_write_off_on_exact_24h_boundary(self):
        b = Book("carry", T)
        frame = market()
        frame[2:, 0] = np.nan
        b.step(rank(0), frame)
        frame[:, 0] = np.nan
        for h in range(1, 24):
            b.step(rank(h), frame)
        self.assertIn(0, b.held)
        b.step(rank(24), frame)
        self.assertNotIn(0, b.held)
        self.assertEqual(b.fills[-1]["end_tick"], T + 2 + 288)
        self.assertEqual(b.fills[-1]["status"], "writeoff")
        self.assertEqual(b.fills[-1]["reason"], "stale")
        self.assertEqual(b.longest, 288)
        self.assertAlmostEqual(b.cash, 1000.0 + b.deals[0]["pnl"])

    def test_previous_failed_rotation_stays_active_through_last_hour(self):
        b = Book("hourly", T)
        b.step(rank(0), market())
        b.step(rank(1, ()), market(100.0, 0.0))
        a = market()
        a[6:] = np.nan
        b.step(rank(2, ()), a, last=True)
        self.assertEqual(b.fills[-1]["end_tick"], T + 26)
        self.assertEqual(b.fills[-1]["status"], "sold")

    def test_absent_btc_cannot_create_a_benchmark_purchase(self):
        from dataclasses import replace

        b = Book("btc", T)
        r = replace(rank(0), names=(*NAMES[:-1], "XYZUSDT"))
        b.step(r, market())
        self.assertEqual(len(b.orders), 0)

    def test_terminal_residue_and_pending_lag(self):
        b = Book("stress", T)
        b.step(rank(0), market())
        self.assertEqual(b.fills[0]["end_tick"], T + 4)
        b.step(rank(1), market(99.0, 2.0), last=True)
        self.assertEqual(len(b.fills), 8)
        self.assertEqual(b.fills[-1]["status"], "writeoff")
        self.assertEqual(b.fills[-1]["reason"], "terminal")
        self.assertEqual(len(b.held), 0)
        self.assertAlmostEqual(b.curve[-1], b.cash)
        self.assertRaises(ValueError, b.step, rank(2), market())

    def test_no_order_resized_from_future_liquidity(self):
        a, b = Book("carry", T), Book("carry", T)
        a.step(rank(0, hour=50_000), market())
        b.step(rank(0, hour=50_000), market(100.0, 20.0))
        self.assertEqual(a.orders[0]["reserve"], 50.0)
        self.assertEqual(b.orders[0]["reserve"], 50.0)
        self.assertLess(b.fills[0]["units"], a.fills[0]["units"])
        self.assertRaises(ValueError, a.step, rank(0), market())

    def test_btc_once_and_terminal_hour(self):
        b = Book("btc", T)
        b.step(rank(0), market(150.0))
        b.step(rank(1), market())
        b.step(rank(2), market(105.0), last=True)
        self.assertEqual(len(b.fills), 2)
        self.assertEqual(b.orders[1]["reserve"], 900.0)
        self.assertGreater(b.cash, 1000.0)
        self.assertEqual(b.orders[1]["symbol"], "BTCUSDT")
        self.assertEqual(b.fills[1]["notice_tick"], T + 24 + 6 - BASE.lag)

    def test_mark_and_drawdown_include_positions_and_intraday_lows(self):
        b = Book("carry", T)
        for h in range(24):
            b.step(rank(h), market(50.0 if h == 6 else (110.0 if h == 23 else 100.0)))
        self.assertGreater(b.days[0]["pnl"], 0.0)
        self.assertLess(b.days[0]["drawdown"], -0.048)
        self.assertGreater(b.days[0]["exit_cost"], 0.0)
        self.assertAlmostEqual(b.days[0]["end"], b.curve[-1])
