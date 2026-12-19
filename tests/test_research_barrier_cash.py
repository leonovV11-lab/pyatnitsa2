"""Portfolio-level net returns, liquidation timing and trade capacity."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
from test_research_barrier_data import fixture
from test_research_barrier_grid import change

from research_barrier_cash import CASES, exit_plan, replay
from research_barrier_data import BAR, HISTORY, WEEK
from research_barrier_grid import EXITS, Policy, slot_table
from research_barrier_mix import Basket
from research_barrier_signals import ENTRIES, Candidates


def fixed(p, asset=1, once=True):
    buys = np.zeros((ENTRIES, p.weeks, 28), np.uint8)
    if once:
        buys[:, 0, 0] = asset
    else:
        buys[:] = asset
    return Candidates(buys, np.ones((5, p.weeks), bool))


def single(side=0):
    return Basket("single", (Policy(0, 0, side).code,))


class CashTest(unittest.TestCase):
    def test_exact_price_touches_and_one_step_before(self):
        for stop, gain, trail, c, reason in (
            (0, 0.12, False, 112.0, "target"),
            (0, 0.12, False, np.nextafter(112.0, 0.0), "time"),
            (0.015, 0, False, 98.5, "stop"),
            (0.015, 0, False, np.nextafter(98.5, 100.0), "time"),
            (0, 0, True, 103.0, "trailing"),
        ):
            p = change(
                fixture(flat=True),
                {
                    (0, 1, 0): (100, 113, 97, c),
                    (0, 2, 0): (100, 111, 97, 100.425),
                    (0, 3, 0): (110, 111, 99, 100),
                },
            )
            side = EXITS.index((stop, gain, trail))
            a = replay([p], fixed(p), single(side), CASES["base"])
            t = a["trades"][0]
            self.assertEqual(t["reason"], reason)
            if reason == "target":
                self.assertEqual(a["summary"]["hits"], 1)
            elapsed = slot_table([p], 0, 84).elapsed[side, 0, 1]
            self.assertEqual(int(elapsed), (t["exit"] - t["entry"]) // BAR)

    def test_position_above_order_limit_is_split(self):
        p = change(fixture(flat=True), {(0, 85, 0): (107, 108, 98, 100)})
        p = replace(p, max_quote=(D(600),) * 5)
        t = replay([p], fixed(p), single(), CASES["base"])["trades"][0]
        self.assertEqual(t["sale_parts"], 2)
        self.assertGreater(t["credit"], 600)

    def test_open_can_be_used_if_later_fields_unusable(self):
        p = fixture(flat=True)
        x = p.x.copy()
        x[HISTORY + 1, 0, 1:] = np.nan
        p = replace(p, x=x)
        self.assertEqual(replay([p], fixed(p), single(), CASES["base"])["summary"]["trades"], 1)
        self.assertEqual(slot_table([p], 0, 84).elapsed[0, 0, 1], 84)

    def test_idle_and_missing_entry(self):
        p = fixture(flat=True)
        a = replay([p], fixed(p, 0), single(), CASES["base"])
        self.assertEqual(a["daily"], [1000.0] * 21)
        self.assertEqual(a["summary"]["idle"], 3)
        p = change(p, {(0, 1, 0): None})
        b = replay([p], fixed(p), single(), CASES["base"])
        self.assertEqual(b["summary"]["missed"], 1)
        self.assertFalse(b["trades"])

    def test_no_weekly_reset_and_real_costs(self):
        p = fixture(flat=True)
        x = replay([p], fixed(p, once=False), single(), CASES["base"])
        self.assertEqual(len(x["trades"]), 21)
        self.assertEqual(x["weeks"][1]["start_nav"], x["weeks"][0]["end_nav"])
        self.assertAlmostEqual(x["summary"]["gross"], 0.0)
        self.assertAlmostEqual(x["summary"]["cost"], -x["summary"]["net"])
        for t in x["trades"]:
            self.assertEqual(t["buy"], 100.15)
            self.assertEqual(t["sell"], 99.85)
            self.assertEqual(t["reason"], "time")
            self.assertLess(t["net"], 0)
        self.assertLess(x["summary"]["end"], 1000.0)
        self.assertGreater(x["summary"]["end"], 850.0)
        a = replay([p], fixed(p, once=False), single(), CASES["raw"])
        self.assertEqual(a["summary"]["total"], 0)

    def test_single_budget_threshold(self):
        p = change(fixture(flat=True), {(0, 85, 0): (107, 108, 98, 100)})
        z = fixed(p)
        z.buys[1] = 0
        a = replay([p], z, single(), CASES["base"])
        b = replay([p], z, Basket("equal", (0, 40)), CASES["base"])
        self.assertEqual(a["summary"]["hits"], 1)
        self.assertEqual(b["summary"]["hits"], 0)
        self.assertGreater(b["summary"]["total"], 0.03)
        self.assertLess(b["summary"]["total"], 0.033)

    def test_lost_share_does_not_dilute_next_purchase(self):
        p = change(fixture(flat=True), {(0, t, 0): None for t in range(85, 90)})
        p = replace(p, max_quote=(D(600),) * 5)
        z = fixed(p)
        z.buys[1, 0, 0] = 0
        z.buys[:2, 0, 4] = 2
        b = replay([p], z, Basket("equal", (0, 40)), CASES["raw"])
        self.assertEqual(b["trades"][1]["debit"], 500.0)

    def test_limits_apply_across_portfolio(self):
        p = fixture(flat=True)
        p = replace(p, max_quote=(D(600),) * 5)
        basket = Basket("tilt", (0, 40))
        z = fixed(p)
        b = replay([p], z, basket, CASES["base"], initial=D(8000))
        self.assertLessEqual(sum(t["debit"] for t in b["trades"]), 600)
        self.assertGreater(b["trades"][0]["debit"], 449)
        p = fixture(flat=True)
        a = replay([p], z, basket, CASES["base"], initial=D(8000))
        self.assertLessEqual(sum(t["debit"] for t in a["trades"]), 3200)
        self.assertGreater(sum(t["debit"] for t in a["trades"]), 3199)
        self.assertEqual(replay([p], z, single(), CASES["base"], initial=D(4))["summary"]["skipped"], 1)

    def test_confirm_then_sell_or_time_control(self):
        p = change(fixture(flat=True), {(0, 1, 0): (100, 111, 90, 109), (0, 3, 0): (90, 112, 89, 96)})
        z = fixed(p)
        plan = single(EXITS.index((0.03, 0.07, False)))
        a = replay([p], z, plan, CASES["base"])
        t = a["trades"][0]
        self.assertEqual(t["exit"], p.first + 3 * BAR)
        self.assertEqual(t["trigger"], p.first + 2 * BAR)
        self.assertEqual(t["reason"], "target")
        self.assertLess(t["net"], -100)
        control = replay([p], z, plan, CASES["base"], timed=True)
        self.assertEqual(control["trades"][0]["exit"], p.first + 85 * BAR)
        self.assertEqual(control["trades"][0]["entry"], t["entry"])
        self.assertEqual(control["trades"][0]["reason"], "time")

    def test_no_reentry_after_missing_exit_and_missing_mark(self):
        p = change(fixture(flat=True), {(0, t, 0): None for t in [95, 181, 182, 183, 184, 185]})
        plan = Basket("single", (Policy(4, 0, 0).code,))
        s = replay([p], fixed(p, once=False), plan, CASES["raw"])["summary"]
        self.assertEqual(s["lost"], 1)
        self.assertEqual(s["stale"], 1)
        self.assertEqual(s["trades"], 1)
        self.assertEqual(s["total"], -1)
        self.assertEqual(s["hits"], 0)

    def test_all_fast_exit_rules_match_independent_replay(self):
        p = fixture()
        p = change(p, {(0, t, 0): None for t in [9, 20, 21, 34, 48, 114, 115, 116, 117, 118, 248, 405, 565]})
        for end in (84, 564):
            table = slot_table([p], 0, end)
            for k, case in enumerate(("base", "stress")):
                c = CASES[case]
                for w in range(p.weeks):
                    for a in range(5):
                        start = HISTORY + w * WEEK + c.delay
                        for i in range(len(EXITS)):
                            plan = exit_plan(p, a, start, end, i, c.delay)
                            if not k:
                                self.assertEqual(table.elapsed[i, w, a + 1], plan.bar - start)
                            price = p.x[plan.bar, a, 0]
                            gross = price / p.x[start, a, 0] if np.isfinite(price) else 0
                            net = gross * float((1 - c.fee) * (1 - c.impact) / ((1 + c.fee) * (1 + c.impact)))
                            self.assertAlmostEqual(getattr(table, case)[i, w, a + 1], net, places=11)
