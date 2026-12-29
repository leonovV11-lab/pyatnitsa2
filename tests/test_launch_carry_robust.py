"""Removing an opportunity must change later capital and preserve any other ranks."""

import unittest

import numpy as np

from research_launch_carry_book import Book
from research_launch_carry_rank import Ranking
from research_launch_carry_robust import Omit, dependence
from research_launch_day_source import origin

T = origin("2026-12-01")
NAMES = ("AAAUSDT", "BBBUSDT", "BTCUSDT")


def ranking(h):
    v = np.full(3, 10.0)
    idx = np.arange(3)
    return Ranking(
        T + 12 * h,
        NAMES,
        v,
        v * 1e5,
        v * 2e5,
        idx,
        v,
        v,
        v,
        v,
        1.0,
        0.1,
        True,
        idx,
        idx,
    )


class Omission(unittest.TestCase):
    def test_omission_is_after_selection_and_not_repeated(self):
        q = Book("carry", T)
        a = Omit(T, NAMES[0], T)
        b = Omit(T, NAMES[0], None)
        for h in range(48):
            z = np.ones((12, 3, 9))
            z[:, :, :4] = 10.0
            z[:, :, 4] = 10000.0
            z[:, :, 5] = 100000.0
            if h == 23:
                z[:, 1, :4] = 11.0
                z[:, 1, 5] = 110000.0
            for book in (q, a, b):
                book.step(ranking(h), z, last=h == 47)
        self.assertEqual(a.removed, 1)
        self.assertEqual(b.removed, 2)
        self.assertEqual(q.orders[1]["reserve"], a.orders[0]["reserve"])
        self.assertEqual(q.orders[1]["symbol"], a.orders[0]["symbol"])
        self.assertEqual(a.orders[-1]["tick"], T + 288)
        self.assertNotEqual(a.orders[-1]["reserve"], q.orders[0]["reserve"])
        self.assertLess(a.cash, b.cash)

    def test_omitting_a_day_is_a_descriptive_statistic(self):
        rows = [{"fraction": 0.2}, {"fraction": -0.1}, {"fraction": 0.0}]
        z = dependence(rows)
        self.assertAlmostEqual(z["total"], 0.08)
        self.assertAlmostEqual(z["without_best_day"], -0.1)
        self.assertEqual(z["longest_hit_run"], 1)
        self.assertLessEqual(z["median"], 0.0)
        self.assertRaises(ValueError, dependence, [])
