"""One fixed budget, cash in spare slots, two-hour sale grace, and no fabricated recovery after loss."""

import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
from test_research_breadth_data import fixture

from research_breadth_cash import Ledger, round_order, terms
from research_breadth_data import HISTORY, WEEK
from research_breadth_model import FILTERS, HORIZONS, METHODS
from research_breadth_search import Orders, Portfolio, Rule


def market():
    p = fixture()
    x = p.x.copy()
    x[:] = [100, 100, 100, 100, 100, 101, 99, 100, 2000000, 1000000]
    return replace(p, x=x)


def plans(p):
    data = {h: np.zeros((28, len(METHODS), len(FILTERS), 4), dtype="u2") for h in HORIZONS}
    return Orders(np.ones((28, len(p.names)), bool), (True, True), data)


def once(size=1, case="base", initial=1000):
    return Ledger(Portfolio("single", (Rule(0, 0, 0, size).code,)), case, initial=D(initial))


class LedgerTest(unittest.TestCase):
    def test_partial_writeoff_disqualifies_hit_and_pool(self):
        from research_breadth_search import History, portfolio_pool

        p = market()
        x = p.x.copy()
        x[HISTORY + 3, 0] = np.nan
        x[HISTORY + 3, 1, [0, 2, 5]] = 220
        p = replace(p, x=x)
        z = plans(p)
        z.orders[3][0, 0, 0, :2] = [1, 2]
        z.orders[3][4, 0, 0, 0] = 2
        z.orders[3][8, 1, 0, :4] = [2, 3, 4, 5]
        h = History(3)
        for w in range(3):
            h.append(p, w, z)
        rows = h.records(np.array([0, 3]))
        self.assertGreater(rows["total"][1], 0)
        self.assertEqual(rows["hits"][1], 0)
        self.assertEqual(rows["s_hits"][1], 0)
        self.assertTrue(rows["written_off"][1])
        self.assertNotIn(1, portfolio_pool(rows, 3, limit=20))
        self.assertEqual(rows["entries"][0], 1)
        self.assertEqual(rows["active"][0], 1)

    def test_empty_sleeve_does_not_reserve_turnover(self):
        p = market()
        x = p.x.copy()
        x[HISTORY + 3, 0] = np.nan
        x[HISTORY + 3, 1, 8:] = [300000, 100000]
        x[HISTORY + 7, 1, [0, 5]] = 120
        p = replace(p, x=x)
        z = plans(p)
        z.orders[3][0, 0, 0, 0] = 1
        z.orders[3][4, :2, 0, 0] = 2
        b = Ledger(Portfolio("equal", (0, 15)), "raw")
        b.append(p, 0, z)
        self.assertEqual(b.finish()["summary"]["end"], 560)

    def test_rounding_against_each_fill(self):
        for v in ("0.000000391234", "44301.93", "12.341", "5.3456"):
            x = D(v)
            self.assertLessEqual(round_order(x, False), x)
            self.assertGreaterEqual(round_order(x, True), x)
            self.assertLess(float(round_order(x, True) / x), 1.00101)
        self.assertEqual(terms("stress").delay, 3)
        with self.assertRaises(ValueError):
            terms("invalid")

    def test_full_portfolio_goal_with_unused_seats(self):
        p = market()
        x = p.x.copy()
        x[HISTORY + 3, 0, [0, 5]] = 110
        p = replace(p, x=x)
        z = plans(p)
        z.orders[3][0, 0, 0, 0] = 1
        for size in (1, 2, 4):
            b = once(size)
            b.append(p, 0, z)
            r = b.finish()
            self.assertEqual(r["summary"]["hits"], int(size == 1))
            self.assertAlmostEqual(r["summary"]["total"], 0.092 / size, delta=0.0016)
            self.assertEqual(r["weeks"][0]["entries"], 1)
            self.assertLessEqual(r["trades"][0]["debit"], 1000 / size)

    def test_shared_turnover_including_two_rules(self):
        p = market()
        b = Ledger(Portfolio("equal", (0, 15)), "base", initial=D(8000))
        z = plans(p)
        z.orders[3][0, :2, 0, 0] = 1
        b.append(p, 0, z)
        rows = b.finish()["trades"]
        self.assertEqual(len(rows), 2)
        self.assertLessEqual(sum(t["debit"] for t in rows), 2000)
        self.assertGreater(sum(t["debit"] for t in rows), 1996)
        z.orders[3][0, 0, 0, :2] = 1
        with self.assertRaises(ValueError):
            once(2).append(p, 0, z)

    def test_missing_open_grace_and_writeoff(self):
        p = market()
        x = p.x.copy()
        x[HISTORY] = np.nan
        x[HISTORY + 4 + 3] = np.nan
        x[HISTORY + 4 + 3, 0, 2] = 100
        x[HISTORY + 12 + 3] = np.nan
        b = once(case="raw")
        z = plans(p)
        z.orders[3][:, 0, 0, 0] = 1
        z.orders[3][8, 0, 0, 0] = 0
        p = replace(p, x=x)
        b.append(p, 0, z)
        b.append(p, 1, z)
        a = b.finish()
        self.assertEqual(a["summary"]["missed"], 1)
        self.assertEqual(a["summary"]["lost"], 1)
        self.assertEqual(a["summary"]["trades"], 2)
        self.assertEqual(a["trades"][0]["exit"] - a["trades"][0]["entry"], 20 * 3600)
        self.assertEqual(a["summary"]["total"], -1)
        self.assertEqual(a["summary"]["idle"], 1)

    def test_no_reuse_of_same_slot_proceeds(self):
        p = market()
        x = p.x.copy()
        x[HISTORY + 3, 0, [0, 5]] = 200
        p = replace(p, x=x)
        z = plans(p)
        z.orders[3][0, 0, 0, :2] = [1, 2]
        b = once(2, case="raw")
        b.append(p, 0, z)
        a = b.finish()
        self.assertEqual([t["debit"] for t in a["trades"]], [500.0, 500.0])
        self.assertEqual(a["summary"]["end"], 1500.0)
        with self.assertRaises(ValueError):
            b.append(p, 0, z)

    def test_open_mark_and_weekly_compounding(self):
        p = market()
        x = p.x.copy()
        x[HISTORY + 3, 0, 6:8] = 80
        p = replace(p, x=x)
        z = plans(p)
        z.orders[24][0, 0, 0, 0] = 1
        b = Ledger(Portfolio("single", (Rule(12, 0, 0, 1).code,)), "base")
        b.append(p, 0, z)
        b.append(p, 1, z)
        a = b.finish()
        self.assertGreater(a["summary"]["draw"], 0.20)
        self.assertAlmostEqual(a["weeks"][0]["end_nav"], a["weeks"][1]["start_nav"])
        self.assertLess(a["weeks"][1]["end_nav"], a["weeks"][0]["end_nav"])
        self.assertEqual(len(a["daily"]), 14)
        self.assertLess(a["trades"][0]["exit"], p.first + WEEK * 21600)
