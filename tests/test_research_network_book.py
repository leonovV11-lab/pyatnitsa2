"""Monday valuations exclude future moves and include liquidation costs even without actual sales."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

from test_research_network_data import fixture, spec

from research_network_book import CASES, Entry, dispose, perfect, replay, trade
from research_network_data import WARM, features


def run(p, mode="passive", case="raw", lag=4):
    return replay(p, spec(), features(p, lag), mode, case)


class NetworkBookTest(unittest.TestCase):
    def test_positions_remain_open_over_mondays(self):
        p = fixture()
        x = p.hourly.copy()
        x[WARM + 5 :, :, :, :2] = 110
        x[WARM + 11 :, :, :, :2] = 121
        x[WARM + 16 :, :, :, :2] = 100
        b = run(replace(p, hourly=x))
        self.assertEqual(len(b["trades"]), 2)
        self.assertEqual([w["entries"] for w in b["weeks"]], [2, 0, 0])
        self.assertEqual([w["open_end"] for w in b["weeks"]], [2, 2, 0])
        self.assertEqual([w["end_nav"] for w in b["weeks"]], [1100.0, 1210.0, 1000.0])
        self.assertEqual(b["summary"]["hits"], 2)
        self.assertEqual(b["summary"]["idle"], 0)
        self.assertEqual(b["summary"]["active"], 3)
        self.assertEqual(b["summary"]["total"], 0)
        self.assertGreater(b["summary"]["draw"], 0.17)

    def test_marked_hits_and_closed_weeks_are_distinct(self):
        p = fixture()
        x = p.hourly.copy()
        x[WARM + 3 : WARM + 7, :, :, :2] = 106.0
        b = run(replace(p, hourly=x))
        self.assertEqual(b["weeks"][0]["realized"], 0.0)
        self.assertEqual(b["summary"]["hits"], 1)
        self.assertEqual(b["summary"]["flat_hits"], 0)
        self.assertEqual(b["summary"]["total"], 0)
        x = p.hourly.copy()
        x[WARM, 9, :, 1:] = float("nan")
        b = run(replace(p, hourly=x))
        self.assertEqual(b["trades"][0]["entry"], p.first + 9 * 3600)

    def test_cost_reserve_is_not_charged_every_day(self):
        b = run(fixture(), case="base")
        self.assertEqual(b["daily"][0], b["daily"][-1])
        self.assertLess(b["daily"][0], 994.0)
        self.assertGreater(b["daily"][0], 992.0)
        self.assertAlmostEqual(b["summary"]["cost"], -b["summary"]["net"])
        self.assertEqual(b["weeks"][1]["ratio"], 0)
        self.assertEqual(b["weeks"][1]["cost"], 0)
        self.assertEqual(b["weeks"][2]["net"], 0)
        self.assertAlmostEqual(sum(w["cost"] for w in b["weeks"]), b["summary"]["cost"])

    def test_delays_and_no_buy_after_terminal_decision(self):
        p = fixture()
        x = p.hourly.copy()
        x[WARM, 9:11] = float("nan")
        b = run(replace(p, hourly=x))
        self.assertEqual(b["trades"][0]["entry"], p.first + 11 * 3600)
        st = run(p, case="stress")
        self.assertEqual(st["trades"][0]["entry"], p.first + 11 * 3600)
        x = x.copy()
        x[WARM:-1, 9:12] = float("nan")
        b = run(replace(p, hourly=x))
        self.assertEqual(b["trades"], [])
        self.assertEqual(b["summary"]["idle"], 3)

    def test_missing_last_sale_is_lost_not_a_paper_profit(self):
        p = fixture()
        x = p.hourly.copy()
        x[-1, 9:12, 0] = float("nan")
        b = run(replace(p, hourly=x))
        self.assertEqual(b["summary"]["lost"], 1)
        self.assertEqual(b["summary"]["end"], 500.0)
        self.assertEqual(b["summary"]["draw"], 0.5)
        self.assertTrue(any(t["lost"] for t in b["trades"]))

    def test_stale_mark_has_known_age(self):
        p = fixture()
        x = p.hourly.copy()
        x[WARM + 6, 21:, :, 0:3] = float("nan")
        x[WARM + 7, :, :, :2] = 220
        b = run(replace(p, hourly=x))
        self.assertEqual(b["weeks"][0]["end_nav"], 1000.0)
        self.assertEqual(b["weeks"][0]["stale"], 2)
        self.assertEqual(b["weeks"][0]["age_max"], 3)

    def test_trade_consumes_only_its_own_slice_and_volume(self):
        self.assertIsNone(trade(100.0, D(1000), 9900.0, CASES["base"]))
        t = trade(100.0, D(1000), 100000.0, CASES["base"])
        self.assertIsInstance(t, Entry)
        if t is None:
            raise AssertionError
        self.assertLessEqual(t.cost, D(100))
        self.assertGreater(t.cost, D(99))
        self.assertLess(dispose(100.0, t.qty, CASES["base"])[1], t.cost)
        with self.assertRaises(ValueError):
            run(fixture(), case="other")

    def test_daily_perfect_information_upper_reference(self):
        p = fixture()
        data = perfect(p)
        self.assertEqual(data["hits"], 0)
        self.assertEqual(data["unpriced"], 0)
        self.assertEqual(data["complete"], 3)
        x = p.hourly.copy()
        x[WARM + 1, 9, 0, 0] = 106.0
        d = perfect(replace(p, hourly=x))
        self.assertEqual(d["hits"], 1)
        x = x.copy()
        x[WARM + 1, 9, 1, 0] = float("nan")
        x[WARM + 1, 9, 1, 1:] = float("nan")
        self.assertEqual(perfect(replace(p, hourly=x))["unpriced"], 1)
