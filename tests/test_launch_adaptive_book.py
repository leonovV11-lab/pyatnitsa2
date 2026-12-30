import unittest
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
from test_launch_adaptive_label import G, bar

from research_launch_adaptive_book import Book
from research_launch_adaptive_features import FACTORS, STEP, View
from research_launch_day_source import DAY
from research_launch_okx_fills import Grid
from research_launch_okx_source import START

NAMES = tuple("ABCDEFGHIJ")


def q(t, names=NAMES):
    n = len(names)
    a = np.ones(n)
    return View(
        t,
        names,
        n,
        np.arange(n),
        a,
        a * 500000,
        a * 200,
        a * 0.05,
        a,
        0.5,
        np.zeros((n, len(FACTORS))),
    )


def scores(n=10, pick=0):
    a = np.zeros(n, dtype=int)
    a[:pick] = np.arange(1, pick + 1)
    return {
        "rank": a,
        "all_rank": np.arange(1, n + 1),
        "p_win": np.full(n, 0.55),
        "p_fill": np.full(n, 0.8),
        "expected": np.full(n, 0.01),
    }


def frame(n=10):
    return np.tile(bar(), (STEP, n, 1))


def make(policy="adaptive", grid=G):
    return Book(policy, NAMES, (grid,) * 10, START, START + DAY)


def finish(book):
    while book.next < book.stop:
        book.step(q(book.next), scores(), frame())
    return book.summary()


class TestBook(unittest.TestCase):
    def test_budget_slot_count_and_specific_forecast_selection(self):
        b = make()
        for _ in range(6):
            b.step(q(b.next), scores(pick=10), frame())
        self.assertEqual(len(b.held), 8)
        self.assertEqual(len(b.orders), 8)
        self.assertTrue(b.cash >= 200.0)
        self.assertEqual(len({o["symbol"] for o in b.orders}), 8)
        self.assertRaises(ValueError, b.summary)
        doc = finish(b)
        self.assertEqual(doc["bought"], 8)
        self.assertEqual(doc["closed"], 8)
        self.assertEqual(doc["remaining"], 0)
        self.assertLess(doc["final"], 1000.0)
        self.assertEqual(doc["exit_time"], 8)
        self.assertAlmostEqual(
            doc["proceeds"], sum(f["cash"] for f in b.fills if f["status"] == "sold")
        )
        self.assertAlmostEqual(doc["purchases"] + doc["cash"], 1000 + doc["proceeds"])
        self.assertEqual(len(b.curve), DAY + 1)
        self.assertAlmostEqual(doc["cash"], 1000 + sum(v["cash"] for v in b.fills))
        self.assertAlmostEqual(doc["realized"], sum(z["pnl"] for z in b.deals))
        self.assertRaises(ValueError, b.step, q(b.next), scores(), frame())

    def test_exact_touch_and_later_sale(self):
        for px, touched in [(1.11305, True), (1.11306, False), (1.11304, True)]:
            b = make()
            p = frame()
            p[2, 0] = bar(1.13)
            p[3, 0] = bar(px)
            p[4:, 0] = bar(1.13)
            b.step(replace(q(START), trail=np.full(10, 0.015)), scores(pick=1), p)
            self.assertEqual(bool(b.exits), touched)
            if touched:
                self.assertEqual(b.exits[0]["trigger"], START + 4)

    def test_trailing_is_signalled_on_close_then_delayed(self):
        path = frame()
        path[3, 0] = bar(1.1)
        path[4, 0] = bar(1.0)
        path[5, 0] = bar(1.50)
        for policy in ("adaptive", "fixed"):
            b = make(policy)
            b.step(q(START), scores(pick=1), path)
            self.assertEqual(len(b.fills), 1)
            b.step(q(b.next), scores(), frame())
            if policy == "fixed":
                self.assertEqual(len(b.fills), 1)
            else:
                self.assertEqual(b.exits[0]["trigger"], START + 5)
                self.assertEqual(b.exits[0]["reason"], "trail")
                self.assertEqual(b.fills[1]["end"], START + 7)
                self.assertLess(b.fills[1]["price"], 1.0)
            doc = finish(b)
            self.assertEqual(doc["closed"], 1)

    def test_insufficient_volume_is_inventory_not_cash(self):
        b = make()
        b.step(q(b.next), scores(pick=1), frame())
        inactive = frame()
        inactive[:, 0] = bar(0.15, 0)
        while b.next < b.stop:
            b.step(q(b.next), scores(), inactive)
        r = b.summary()
        self.assertLess(r["cash"], 901.0)
        self.assertGreater(r["final"], 998.0)
        self.assertEqual(r["remaining"], 1)
        self.assertEqual(r["closed"], 0)
        self.assertGreater(r["max_stale"], 0)
        self.assertEqual(b.days[0]["hit"], 0)
        self.assertEqual(r["realized"], 0.0)

    def test_retain_dust_and_never_double_count(self):
        g = Grid(D(1), D("0.00001"), 10)
        b = make(grid=g)
        p = frame()
        p[2, 0] = bar(1.3)
        p[3, 0] = bar(1.1)
        p[5, 0] = bar(1.0, 9200.0)
        b.step(q(START), scores(pick=1), p)
        self.assertTrue(0 < b.tail[0] < 10)
        n = b.tail[0]
        before = b.cash
        b.step(q(START + STEP), scores(pick=1), frame())
        self.assertEqual(b.held[0].steps, n + b.fills[-1]["steps"])
        self.assertLessEqual(
            b.orders[-1]["reserve"] + n * 1.005, min(100.0, before * 0.1) + 1e-10
        )
        self.assertEqual(b.tail.get(0, 0), 0)
        self.assertLess(b.cash, before)
        doc = finish(b)
        self.assertEqual(doc["closed"], 2)
        self.assertEqual(doc["tiny"], 0)
        self.assertAlmostEqual(
            doc["pnl"], doc["gross"] - doc["impact"] - doc["fee"] - doc["dust"]
        )

    def test_cannot_resume_with_wrong_clock_or_duplicate_rank(self):
        b = make()
        self.assertRaises(ValueError, b.step, q(START + STEP), scores(), frame())
        self.assertRaises(
            ValueError, b.step, replace(q(START), names=("X",)), scores(), frame()
        )
        z = scores(pick=2)
        z["rank"][0] = 2
        self.assertRaises(ValueError, b.step, q(START), z, frame())
        self.assertEqual(b.next, START)
        self.assertFalse(b.orders)

    def test_cutoff_stress_and_forced(self):
        b = make("stress")
        b.step(q(START), scores(pick=1), frame())
        self.assertEqual(b.fills[0]["end"], START + 4)
        rank = make("rank")
        rank.step(q(START), scores(), frame())
        self.assertEqual(len(rank.orders), 2)
        b = make()
        while b.next < b.stop - 18:
            b.step(q(b.next), scores(), frame())
        b.step(q(b.next), scores(pick=1), frame())
        b.step(q(b.next), scores(pick=2), frame())
        doc = finish(b)
        self.assertEqual(doc["bought"], 1)
        self.assertEqual(doc["exit_end"], 1)
        self.assertEqual(b.exits[0]["trigger"], b.stop - 12)
        self.assertLess(b.fills[-1]["end"], b.stop)
