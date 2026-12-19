"""One-minute checks change simulated fills and timestamps only, never issue new recommendations."""

import unittest

from test_research_barrier_cash import fixed, single
from test_research_barrier_data import fixture
from test_research_barrier_grid import change

from research_barrier_cash import CASES, Execution, replay
from research_barrier_grid import EXITS
from research_barrier_minutes import observations


class MinuteTest(unittest.TestCase):
    def test_strict_quarter_hour(self):
        stamp = 900
        row = {"stamp": stamp, "symbol": "BTC", "rows": [[stamp, 100, 102, 98, 101, 12, 1200]]}
        self.assertEqual(observations([row], 0), {(stamp, "BTC"): (100, 1200)})
        self.assertFalse(observations([row], 60))
        for bad in (
            [row, row],
            [dict(row, stamp=905)],
            [dict(row, rows=row["rows"] * 2)],
            [dict(row, rows=[[stamp + 900, 100, 102, 98, 101, 12, 1200]])],
        ):
            with self.assertRaises(ValueError):
                observations(bad, 0)
        with self.assertRaises(ValueError):
            Execution(420, {})

    def test_fixed_recommendation_missing_quote_no_fallback(self):
        p = change(fixture(flat=True), {(0, 1, 0): (100, 111, 90, 109), (0, 3, 0): (90, 112, 89, 96)})
        plan = single(EXITS.index((0.03, 0.07, False)))
        z = fixed(p)
        buy = (p.first + 900, "BTC")
        sell = (p.first + 2700, "BTC")
        marks: dict[tuple[int, str], float] = {buy: 108.0, sell: 110.0}
        original = replay([p], z, plan, CASES["base"])
        later = replay([p], z, plan, CASES["base"], execution=Execution(300, marks))
        t = later["trades"][0]
        self.assertEqual(t["trigger"], original["trades"][0]["trigger"])
        self.assertEqual(t["exit"], p.first + 3000)
        self.assertEqual(t["entry"], p.first + 1200)
        self.assertEqual((t["open"], t["close"]), (108, 110))
        self.assertGreater(t["net"], 0)
        missing = replay([p], z, plan, CASES["base"], execution=Execution(60, {sell: 110}))
        self.assertEqual(missing["summary"]["missed"], 1)
        lost = replay([p], z, plan, CASES["base"], execution=Execution(60, {buy: 108}))
        self.assertEqual(lost["summary"]["lost"], 1)
        self.assertEqual(lost["summary"]["hits"], 0)
