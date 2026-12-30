"""Disjoint calendars, newly listed instruments and chained packets."""

import unittest

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_flow_history import calendar, join_check, labels, members, unpack
from research_launch_okx_source import RANGES, TICK_MS, active, first_tick


class HistoryTest(unittest.TestCase):
    def test_periods_are_disjoint_even_including_both_warmups(self):
        t, a, b = calendar("T")
        w, c, d = calendar("D")
        self.assertEqual(
            (a, b, c, d),
            tuple(
                map(origin, ["2026-08-01", "2026-09-20", "2026-10-20", "2026-12-29"])
            ),
        )
        self.assertEqual(
            (a - t, b - a, c - w, d - c), (697 * 12, 50 * DAY, 697 * 12, 70 * DAY)
        )
        self.assertLessEqual(b, w)
        self.assertRaises(ValueError, calendar, "U")
        n = t
        for label in labels():
            p, n2 = RANGES[label]
            self.assertEqual(n, p)
            n = n2
        self.assertEqual(n, b)

    def test_auction_hour_is_not_tradeable(self):
        for coin, t in {
            "AEON": 1785150000000,
            "CP": 1788359400000,
            "DOS": 1786615200000,
            "GRVT": 1785420000000,
            "PONS": 1789482600000,
            "SLX": 1783684800000,
            "VVV": 1789480800000,
        }.items():
            i = active()[coin]
            segment = next(
                s
                for s in labels()
                if RANGES[s][0] <= i.listed // TICK_MS < RANGES[s][1]
            )
            self.assertEqual(first_tick(i, segment), t // TICK_MS)
            self.assertIn(coin, members(segment))
            for s in labels():
                if i.listed // TICK_MS >= RANGES[s][1]:
                    self.assertNotIn(coin, members(s))
        self.assertRaises(ValueError, members, "U")

    def test_join_refuses_changed_overlap_even_when_only_missingness_differs(self):
        a = np.ones((12, 2, 7))
        a[4, 0] = np.nan
        b = a.copy()
        join_check(a, b)
        b[4, 0] = 1
        self.assertRaises(ValueError, join_check, a, b)
        self.assertRaises(ValueError, join_check, a[:0], b[:0])
        self.assertRaises(ValueError, join_check, a, b[:-1])

    def test_verified_page_set_must_match_dates_and_membership(self):
        self.assertRaises(ValueError, unpack, {"market": {}}, labels()[0])
