import math
import unittest
from dataclasses import replace

import numpy as np
from test_research_experts_data import history

from research_experts_book import replay
from research_experts_data import HIGH, LOW, MARK, WARM, Q


def change(p, t, px, k=0):
    x = p.x.copy()
    x[WARM + t :, k, :6] = px
    x[WARM + t :, k, MARK] = px
    return replace(p, x=x)


def simulate(p, targets, key="raw", mode="adaptive"):
    x = np.zeros((p.days, len(p.names)))
    for t, pos in targets.items():
        x[t:] = 0
        for i, v in pos.items():
            x[t:, i] = v
    return replay(p, x, key, mode)


class NetSpot(unittest.TestCase):
    def test_resize_uses_the_now_known_exit_price_to_avoid_stranding_a_dust_balance(
        self,
    ):
        p = change(history(2), 1, 90)
        b = simulate(p, {0: {0: 0.35}, 1: {0: 0.01}})
        self.assertAlmostEqual(b["summary"]["end"], 965.0)
        self.assertEqual(b["summary"]["lost"], 0)

    def test_missing_sale_does_not_reserve_budget_for_an_unavailable_ninth_slot(self):
        names = ("A", "B", "BTC", "C", "D", "E", "ETH", "F", "LTC")
        p = history(2, names)
        x = p.x.copy()
        x[WARM + 1, 7, 0] = np.nan
        first = {i: 0.1 for i in range(8)}
        after = {i: 0.1 for i in range(7)}
        after[0] = 0.3
        after[8] = 0.1
        b = simulate(replace(p, x=x), {0: first, 1: after})
        self.assertEqual(b["trades"][0]["buys"][1]["debit"], 200.0)
        self.assertEqual(b["summary"]["max_positions"], 8)

    def test_gap_between_closes_does_not_erase_fresh_intra_day_quotes(self):
        p = history(2)
        x = p.x.copy()
        x[WARM + 1 : WARM + 8, 0, :] = np.nan
        x[WARM + 1 : WARM + 8, 0, 1:3] = 110
        b = simulate(replace(p, x=x), {0: {0: 0.35}, 1: {}})
        self.assertEqual(b["summary"]["lost"], 0)
        self.assertEqual(b["summary"]["end"], 1000)
        self.assertTrue(b["weeks"][0]["uncertain"])
        self.assertEqual(b["weeks"][0]["end_nav"], 1035)

    def test_partial_sales_then_addition_use_average_basis_once(self):
        p = change(change(change(history(), 1, 110), 3, 120), 9, 90)
        b = simulate(p, {0: {0: 0.5}, 2: {0: 0.25}, 4: {0: 0.5}, 9: {}})
        self.assertEqual(len(b["trades"]), 1)
        t = b["trades"][0]
        self.assertEqual(len(t["buys"]), 2)
        self.assertEqual(len(t["fills"]), 2)
        self.assertLess(t["net"], 0)
        self.assertAlmostEqual(sum(x["basis"] for x in t["fills"]), t["debit"])
        self.assertAlmostEqual(sum(x["net"] for x in t["fills"]), t["net"])
        self.assertAlmostEqual(t["net"], b["summary"]["net"])
        self.assertAlmostEqual(
            b["weeks"][0]["realized"] + b["weeks"][1]["realized"], t["net"]
        )
        self.assertEqual(b["weeks"][1]["open_start"], 1)

    def test_same_day_spending_requires_a_prior_completed_sale(self):
        p = history()
        x = p.x.copy()
        x[WARM + 1, 0, 0] = np.nan
        b = simulate(replace(p, x=x), {0: {0: 1}, 1: {1: 1}})
        self.assertEqual(len(b["trades"]), 2)
        a, c = b["trades"]
        self.assertEqual(a["exit"], p.first + 49 * 3600)
        self.assertEqual(c["entry"], p.first + 51 * 3600)
        self.assertEqual(b["summary"]["missed"], 1)
        self.assertAlmostEqual(c["debit"], a["credit"])

    def test_minimum_and_trade_band(self):
        p = history()
        b = simulate(p, {0: {0: 0.4}, 3: {0: 0.38, 1: 0.02}, 6: {}})
        self.assertEqual(
            (b["summary"]["trades"], b["summary"]["purchases"], b["summary"]["sales"]),
            (1, 1, 1),
        )
        self.assertEqual(b["trades"][0]["exit"], p.first + 145 * 3600)
        p = change(p, 3, 200)
        b = simulate(p, {0: {0: 0.4}, 4: {0: 0.005}})
        self.assertEqual(len(b["trades"][0]["fills"]), 1)
        self.assertEqual(b["trades"][0]["exit"], p.first + 4 * 86400 + 3600)

    def test_invalid_budget_or_unknown_clock(self):
        p = history()
        for values in ({0: {0: 0.7, 1: 0.4}}, {0: {0: -0.1}}, {0: {0: math.nan}}):
            with self.assertRaises(ValueError):
                simulate(p, values)
        with self.assertRaises(ValueError):
            simulate(p, {}, mode="oracle")
        with self.assertRaises(ValueError):
            simulate(p, {}, key="secret")

    def test_missing_week_is_not_skipped(self):
        p = history(2)
        b = simulate(p, {})
        self.assertEqual(
            (b["summary"]["hits"], b["summary"]["n"], b["summary"]["idle"]), (0, 2, 2)
        )
        p = change(p, 1, 110)
        b = simulate(p, {0: {0: 1}})
        self.assertTrue(b["weeks"][0]["hit"])
        self.assertEqual(b["summary"]["flat_hits"], 0)
        self.assertAlmostEqual(b["summary"]["end"], 1100)
        z = simulate(p, {0: {0: 1}}, mode="settled")
        self.assertEqual(z["summary"]["flat_hits"], 1)
        self.assertTrue(all(w["open_end"] == 0 for w in z["weeks"]))

    def test_delisted_stake_cannot_be_recovered_later(self):
        p = history(3)
        x = p.x.copy()
        x[WARM + 1 : WARM + 8, 0, :] = np.nan
        x[WARM + 8 :, 0, :6] = 300
        x[WARM + 8 :, 0, MARK] = 300
        b = simulate(replace(p, x=x), {0: {0: 0.5}, 1: {}})
        self.assertEqual(b["summary"]["end"], 500)
        self.assertEqual(b["summary"]["lost"], 1)
        self.assertEqual(b["weeks"][1]["lost"], 1)
        self.assertEqual(b["summary"]["hits"], 0)
        self.assertTrue(b["weeks"][0]["uncertain"])
        self.assertTrue(b["weeks"][1]["uncertain"])
        self.assertTrue(b["trades"][0]["lost"])

    def test_limit_previous_quote_and_proportional_cash(self):
        p = history()
        x = p.x.copy()
        x[WARM - 1, 0, Q] = 200000
        x[WARM, 0, Q] = 1.0e8
        b = simulate(replace(p, x=x), {0: {0: 0.5, 1: 0.5}, 1: {}})
        self.assertEqual([t["debit"] for t in b["trades"]], [200.0, 500.0])
        self.assertEqual(b["summary"]["end"], 1000)

    def test_prices_prior_to_buy_and_after_sale_do_not_fill_signals(self):
        p = history()
        x = p.x.copy()
        x[WARM, 0, 0] = 75
        x[WARM, 0, LOW] = 75
        x[WARM + 1, 0, 2] = 150
        x[WARM + 1, 0, HIGH] = 150
        b = simulate(replace(p, x=x), {0: {0: 1}, 1: {}})
        self.assertEqual(b["summary"]["end"], 1000)
        b = simulate(p, {0: {0: 1}, 1: {}}, key="stress")
        t = b["trades"][0]
        self.assertEqual(t["entry"], p.first + 5 * 3600)
        self.assertEqual(t["exit"], p.first + 27 * 3600)
        self.assertLess(t["credit"], t["debit"])

    def test_weekly_schedule_and_final_writeoff(self):
        p = history(2)
        z = simulate(p, {0: {0: 1}, 1: {1: 1}}, mode="mondays")
        self.assertEqual(z["trades"][0]["exit"], p.first + 7 * 86400 + 3600)
        x = p.x.copy()
        x[-1, 0, 0] = np.nan
        b = simulate(replace(p, x=x), {0: {0: 1}})
        self.assertTrue(b["trades"][0]["lost"])
        self.assertEqual(b["summary"]["end"], 0)
