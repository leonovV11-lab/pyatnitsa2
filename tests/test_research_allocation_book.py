import math
import unittest
from dataclasses import replace

import numpy as np
from test_research_allocation_data import sample

from research_allocation_book import replay
from research_allocation_data import (
    AGE,
    BLOCK,
    HOUR,
    WARM,
    WEEK,
    Orders,
    Rule,
    features,
)


def change(p, t, px, a=0):
    x = p.bars.copy()
    x[WARM + t :, a, :8] = px
    return replace(p, bars=x)


def run(
    p,
    policy="hold",
    seats=1,
    case="raw",
    forced=False,
    buy=None,
    sell=None,
    passive=False,
):
    r = Rule(50, "trend", "none", seats, policy)
    f = features(p, 2)
    q = [(buy if buy is not None else {0: (0,)}).get(i, ()) for i in range(p.steps)]
    leave = np.zeros((p.steps, 3), bool)
    for t, i in sell or []:
        leave[t, i] = True
    return replay(p, r, f, case, Orders(q, leave), forced, passive)


class SharedBook(unittest.TestCase):
    def test_partial_quantity_has_its_own_rounding_increment(self):
        p = change(change(sample(), 0, 99.9), 1, 112)
        b = run(p, "trim")
        self.assertEqual([x["qty"] for x in b["trades"][0]["fills"]], [5.005, 5.005])

    def test_stale_boundary_cannot_trigger_cash_lock(self):
        p = sample()
        x = p.bars.copy()
        x[WARM + WEEK - 1, 0, :8] = 70
        x[WARM + WEEK - 1, 0, 4] = np.nan
        x[WARM + WEEK - 1, 0, AGE] = 1
        b = run(replace(p, bars=x), "close")
        self.assertFalse(b["weeks"][1]["secured"])
        self.assertTrue(b["trades"][0]["terminal"])

    def test_passive_control_has_same_entry_liquidity_and_freshness(self):
        p = sample()
        x = p.bars.copy()
        x[WARM - 1, 0, 4] = np.nan
        x[WARM - 1, 0, AGE] = 1
        x[WARM - 4 : WARM, 1, 8] = 10000
        b = run(replace(p, bars=x), seats=3, passive=True)
        ts = {t["symbol"]: t["entry"] for t in b["trades"]}
        self.assertEqual(
            ts,
            {
                "BTC": p.first + BLOCK + HOUR,
                "ETH": p.first + BLOCK + HOUR,
                "LTC": p.first + HOUR,
            },
        )

    def test_share_can_trim_the_same_lot_again_in_the_following_week(self):
        p = change(change(change(sample(3), 1, 112), WEEK + 1, 140), 2 * WEEK + 1, 90)
        b = run(p, "share")
        self.assertEqual([w["halves"] for w in b["weeks"]], [1, 1, 0])
        self.assertEqual([f["qty"] for f in b["trades"][0]["fills"]], [5, 2.5, 2.5])
        self.assertEqual(b["summary"]["end"], 1135)
        self.assertEqual(run(p, "trim")["summary"]["end"], 1010)

    def test_partial_proceeds_are_counted_once(self):
        p = change(change(sample(), 1, 110), WEEK, 90)
        b = run(p, "trim")
        a, c = b["weeks"]
        self.assertEqual(
            (a["start_nav"], a["end_nav"], c["end_nav"]), (1000, 1100, 1000)
        )
        self.assertEqual((a["realized"], c["realized"]), (50, -50))
        self.assertTrue(a["hit"])
        self.assertEqual(b["summary"]["flat_hits"], 0)
        self.assertEqual(b["summary"]["trades"], 1)
        self.assertEqual(b["summary"]["sales"], 2)
        self.assertEqual([x["qty"] for x in b["trades"][0]["fills"]], [5.0, 5.0])
        self.assertEqual(b["trades"][0]["net"], 0)
        self.assertEqual(b["summary"]["gap"], 1)
        self.assertEqual(a["open_end"], 1)

    def test_threshold_uses_the_portfolio_not_the_winner(self):
        p = change(sample(), 1, 112)
        b = run(p, "close", seats=3, buy={0: (0, 1, 2)})
        self.assertFalse(b["weeks"][0]["hit"])
        self.assertEqual(b["weeks"][0]["sales"], 0)
        self.assertEqual(b["summary"]["trades"], 3)
        self.assertLessEqual(sum(t["debit"] for t in b["trades"]), 1000.0)
        q = change(p, 1, 121)
        b = run(q, "close", seats=3, buy={0: (0, 1, 2), 18: (1,)})
        self.assertTrue(b["weeks"][0]["hit"])
        self.assertEqual(b["summary"]["flat_hits"], 1)
        self.assertEqual(b["weeks"][0]["sales"], 3)
        self.assertEqual(b["summary"]["trades"], 3)
        self.assertEqual({t["exit_signal"] for t in b["trades"]}, {q.first + 2 * BLOCK})

    def test_price_can_fall_between_detection_and_execution(self):
        p = change(change(sample(), 1, 111), 2, 90)
        for policy, finish in [("close", 900), ("share", 900), ("trim", 900)]:
            b = run(p, policy)
            self.assertEqual(b["summary"]["end"], finish)
            self.assertFalse(b["weeks"][0]["hit"])
            self.assertEqual(
                b["trades"][0]["fills"][0]["time"], p.first + 2 * BLOCK + HOUR
            )
        x = p.bars.copy()
        x[WARM + 2, 0, 0] = np.nan
        b = run(replace(p, bars=x), "trim")
        self.assertEqual(
            b["trades"][0]["fills"][0]["time"], p.first + 2 * BLOCK + 2 * HOUR
        )

    def test_signal_cannot_spend_unsettled_money_or_reenter_immediately(self):
        b = run(
            sample(), sell=[(2, 0)], buy={0: (0,), 2: (1,), 3: (0,), 5: (0,), 6: (0,)}
        )
        self.assertEqual(
            [t["entry"] for t in b["trades"]],
            [sample().first + HOUR, sample().first + 6 * BLOCK + HOUR],
        )
        b = run(sample(), seats=3, buy={0: (0, 1, 2), 2: (0, 1, 2)})
        self.assertEqual(b["summary"]["trades"], 3)
        with self.assertRaises(ValueError):
            run(sample(), seats=3, buy={1: (1, 1)})

    def test_end_of_week_and_terminal_losses(self):
        p = change(sample(), 3, 107)
        a = run(p, "share", forced=True)
        self.assertEqual(a["weeks"][0]["open_end"], 0)
        self.assertEqual(a["summary"]["flat_hits"], 1)
        x = p.bars.copy()
        x[-1, 0, :] = np.nan
        b = run(replace(p, bars=x))
        self.assertTrue(b["trades"][0]["lost"])
        self.assertEqual(b["summary"]["end"], 0)
        self.assertEqual(b["summary"]["lost"], 1)
        self.assertFalse(b["weeks"][-1]["hit"])

    def test_unpriced_boundary_and_cooldown(self):
        p = change(sample(), 1, 109)
        x = p.bars.copy()
        x[WARM + WEEK - 1, 0, 4] = np.nan
        x[WARM + WEEK - 1, 0, AGE] = 1
        b = run(replace(p, bars=x))
        self.assertEqual(b["summary"]["hits"], 0)
        self.assertTrue(all(w["uncertain"] for w in b["weeks"]))
        a = run(p, "hold", sell=[(2, 0)])
        self.assertTrue(a["weeks"][0]["hit"])

    def test_previous_week_move_cannot_trigger_new_week(self):
        p = change(sample(), WEEK - 1, 110)
        b = run(p, "close")
        self.assertEqual(b["weeks"][0]["open_end"], 1)
        self.assertTrue(b["trades"][0]["terminal"])
        self.assertEqual(b["summary"]["flat_hits"], 0)

    def test_no_fill_if_first_price_missing_or_below_minimum(self):
        p = sample()
        x = p.bars.copy()
        x[WARM, 0, 0] = np.nan
        b = run(replace(p, bars=x), seats=1, buy={0: (0, 1)})
        self.assertEqual((b["summary"]["trades"], b["summary"]["missed"]), (0, 1))
        x = p.bars.copy()
        x[WARM - 4 : WARM, 0, 8] = 900
        b = run(replace(p, bars=x))
        self.assertEqual((b["summary"]["trades"], b["summary"]["skipped"]), (0, 1))

    def test_full_retry_costs_and_partial_order_sizes(self):
        p = change(sample(), 1, 120)
        x = p.bars.copy()
        x[WARM + 2, 0, :3] = np.nan
        b = run(replace(p, bars=x), case="base", sell=[(2, 0)])
        self.assertEqual(b["summary"]["missed"], 1)
        self.assertEqual(b["trades"][0]["exit"], p.first + 3 * BLOCK + HOUR)
        for case in ("base", "stress", "cost", "delay", "raw"):
            b = run(p, "trim", case=case)
            t = b["trades"][0]
            self.assertAlmostEqual(math.fsum(f["qty"] for f in t["fills"]), t["units"])
            self.assertAlmostEqual(math.fsum(f["net"] for f in t["fills"]), t["net"])
            self.assertAlmostEqual(
                t["cost"], math.fsum(w["charged"] for w in b["weeks"])
            )
            self.assertAlmostEqual(
                b["summary"]["gross"] - b["summary"]["cost"], b["summary"]["net"]
            )
            self.assertGreaterEqual(
                b["summary"]["draw_blocks"], b["summary"]["draw"] - 1e-10
            )

    def test_passive_uses_distinct_assets(self):
        b = run(sample(), passive=True, seats=3, buy={})
        self.assertEqual([t["symbol"] for t in b["trades"]], ["BTC", "ETH", "LTC"])
        self.assertTrue(all(t["terminal"] for t in b["trades"]))
        self.assertEqual(b["summary"]["hits"], 0)
