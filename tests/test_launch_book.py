import unittest

import numpy as np

import research_launch_book as b
from research_launch_panel import WEEK
from research_launch_paths import BUY, INACTIVE, LIMIT, SELL, STOP


def panel(events):
    tick, symbol, entry, exit_at, paid, received = map(np.array, zip(*events))
    rows = {
        "asset": symbol,
        "tick": tick,
        "reference": np.full(len(tick), 100.0),
        "turnover": np.full(len(tick), 500_000.0),
        "entry": entry,
        "exit": exit_at,
        "in_price": paid,
        "out_price": received,
        "why": np.where(entry < 0, INACTIVE, np.where(received < paid, STOP, LIMIT)),
        "names": np.array([f"C{i}USDT" for i in range(20)]),
    }
    return rows, {"ids": np.arange(20), "marks": np.full((WEEK, 20), 100.0)}


class PortfolioTest(unittest.TestCase):
    def test_partial_period_is_never_counted_as_a_completed_week(self):
        from research_launch_check_book import audit

        a = b.Account("full", 103, 104, days=6)
        rows, prices = panel(
            [(0, 0, 1, 5, 100.0, 180.0), (6 * 288 - 48, 1, 1, 10, 100.0, 120.0)]
        )
        orders = {0: [0], 6 * 288 - 48: [1]}
        a.advance(103, rows, prices, orders)
        check = audit([(103, rows, prices, orders)], 103, 104, "full", days=6)
        np.testing.assert_allclose(a.curve, check["curve"], atol=1e-9)
        self.assertEqual(len(a.curve), 1729)
        self.assertEqual(len(a.trades), 1)
        self.assertGreater(a.totals()["return"], 0.05)
        for k in ("weeks", "target_weeks", "fixed_target_weeks", "profitable_weeks"):
            self.assertEqual(a.totals()[k], 0)
        self.assertFalse(a.weeks[0]["reached"])
        self.assertFalse(check["weekly"][0]["reached"])
        for first, stop, days in [(0, 2, 6), (0, 1, 0), (0, 1, 8)]:
            with self.assertRaises(ValueError):
                b.Account("full", first, stop, days=days)
            with self.assertRaises(ValueError):
                audit([], first, stop, "full", days=days)

    def test_decision_offset_preserved_in_independent_replay(self):
        from research_launch_check_book import audit

        a = b.Account("full", 0, 1, phase=6)
        rows, prices = panel([(6, 0, 1, 10, 100.0, 102.0)])
        orders = {6: [0]}
        a.advance(0, rows, prices, orders)
        self.assertEqual(a.orders[0]["entry"], "2024-12-30T00:35+03:00")
        check = audit([(0, rows, prices, orders)], 0, 1, "full", phase=6)
        np.testing.assert_allclose(a.curve, check["curve"], atol=1e-10)
        with self.assertRaises(ValueError):
            b.Account("full", 0, 1, phase=-1)
        with self.assertRaises(ValueError):
            audit([], 0, 1, "full", phase=5)

    def test_no_substitute_for_missed_first_place(self):
        a = b.Account("full", 0, 1)
        rows, prices = panel(
            [
                (0, 0, -1, -1, 0.0, 0.0),
                (0, 1, 1, 30, 100.0, 93.0),
                (0, 2, 1, 40, 100.0, 180.0),
            ]
        )
        week = a.advance(0, rows, prices, {0: [0, 1, 2]})
        self.assertEqual([x["asset"] for x in a.orders], ["C0USDT", "C1USDT"])
        self.assertEqual(len(a.trades), 1)
        self.assertLess(week["end"], 1000)
        self.assertEqual(week["purchases"], 1)
        deal = a.trades[0]
        self.assertAlmostEqual(
            deal["pnl"], deal["gross"] - deal["impact"] - deal["fees"]
        )
        self.assertAlmostEqual(week["end"], 1000 + deal["pnl"])
        self.assertLessEqual(deal["cost"], 100.0)

    def test_open_position_marked_at_boundary_then_sold(self):
        a = b.Account("full", 0, 2)
        rows, prices = panel([(WEEK - 48, 1, 1, 70, 100.0, 109.0)])
        prices["marks"][-1, 1] = 130.0
        one = a.advance(0, rows, prices, {WEEK - 48: [0]})
        self.assertEqual(one["positions"], 1)
        self.assertGreater(one["end"], 1020)
        self.assertEqual(one["closed"], 0)
        rows2, prices2 = panel([(0, 1, 1, 20, 100.0, 111.0)])
        two = a.advance(1, rows2, prices2, {0: [0]})
        self.assertEqual(two["begin"], one["end"])
        self.assertLess(two["return"], 0.0)
        self.assertEqual(two["purchases"], 0)
        self.assertEqual(two["closed"], 1)
        self.assertEqual(len(a.trades), 1)
        self.assertAlmostEqual(two["end"], 1000 + a.trades[0]["pnl"])
        self.assertEqual(len(a.curve), 2 * WEEK + 1)

    def test_prior_exit_and_last_decision_do_not_enable_same_symbol(self):
        a = b.Account("full", 0, 1)
        ticks = [0, 48, 288, WEEK - 48]
        rows, px = panel([(t, 0, 1, 10, 100.0, 105.0) for t in ticks])
        a.advance(0, rows, px, {t: [i] for i, t in enumerate(ticks)})
        self.assertEqual(len(a.trades), 2)
        self.assertEqual(len(a.orders), 2)

    def test_notional_rounds_down_and_uses_past_turnover(self):
        a = b.Account("full", 0, 1)
        rows, px = panel([(0, 0, 1, 2, 100.0, 100.0), (0, 1, 1, 2, 100.0, 102.0)])
        rows["turnover"][:] = [10000, 20123]
        a.advance(0, rows, px, {0: [0, 1]})
        self.assertEqual(len(a.trades), 1)
        self.assertLessEqual(a.trades[0]["cost"], 20.123)
        self.assertAlmostEqual(
            a.trades[0]["pnl"], a.trades[0]["units"] * (102 * SELL - 100 * BUY)
        )

    def test_all_cash_and_untradeable_last_day(self):
        a = b.Account("full", 0, 1)
        rows, px = panel([(WEEK - 288, 0, 1, 20, 100.0, 110.0)])
        result = a.advance(0, rows, px, {WEEK - 288: [0]})
        self.assertEqual(result["end"], 1000.0)
        self.assertEqual(result["return"], 0.0)
        self.assertEqual(result["positions"], 0)
        self.assertFalse(a.orders)
        self.assertTrue((np.asarray(a.curve) == 1000.0).all())
        with self.assertRaises(ValueError):
            a.advance(0, rows, px, {})

    def test_no_future_proceeds_or_overallocation(self):
        a = b.Account("full", 0, 1)
        items = [
            (i * 48, k, 1, 290, 100.0, 100.0)
            for i in range(6)
            for k in range(i * 2, i * 2 + 2)
        ]
        rows, px = panel(items)
        a.advance(0, rows, px, {i * 48: [2 * i, 2 * i + 1] for i in range(6)})
        self.assertLessEqual(sum(x["cost"] for x in a.trades), 905.0)
        self.assertLessEqual(len(a.trades), 10)
        self.assertGreater(a.min_cash, 90)
        self.assertAlmostEqual(a.curve[-1], 1000 + sum(x["pnl"] for x in a.trades))

    def test_ranker_never_receives_outcome_columns(self):
        x = {
            "asset": np.array([1, 4, 2, 6]),
            "tick": np.zeros(4, int),
            "eligible": np.array([1, 1, 1, 0], bool),
            "late": np.array([0, 0, 0, 1], bool),
            "features": np.zeros((4, 35)),
        }
        f = {"rank": np.array([2, 1, 3]), "approved": np.array([False, True, True])}
        self.assertEqual(b.plan(x, f, "full", 0), {0: [1, 2]})
        self.assertEqual(b.plan(x, f, "ungated", 0), {0: [1, 0, 2]})
        self.assertEqual(b.plan(x, f, "after", 0), {0: [3]})
        self.assertEqual(b.plan(x, f, "lottery", 0), b.plan(x, f, "lottery", 0))
