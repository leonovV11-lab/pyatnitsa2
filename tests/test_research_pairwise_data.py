"""Input validation, missing prices and position timing."""

import unittest
from dataclasses import replace

import numpy as np
from test_research_options_data import market

from research_experts_data import DAY, WARM
from research_joint_data import TEST
from research_pairwise_data import NAMES, PERIOD, START, Bybit, calendar, cohort, window


class Panels(unittest.TestCase):
    def test_registered_dates(self):
        self.assertEqual(START + PERIOD * 7 * DAY, TEST)
        self.assertEqual(PERIOD, 104)
        self.assertEqual(len(NAMES), len(set(NAMES)))
        self.assertEqual(len(NAMES), 38)
        p = market(n=6, weeks=3, first=TEST)
        x = Bybit("bybit", TEST, p.names, p.x)
        self.assertEqual(window(x, 1).venue, "bybit")
        self.assertEqual(window(x, 1).days, 7)
        np.testing.assert_equal(window(x, 1).x, p.x[7 : 7 + 7 + WARM])
        with self.assertRaises(ValueError):
            window(x, -1)
        with self.assertRaises(ValueError):
            window(x, 3)
        with self.assertRaises(ValueError):
            replace(x, venue="binance")
        with self.assertRaises(ValueError):
            replace(x, names=x.names[::-1])
        y = p.x.copy()
        y[0, 0, 0] = 50000
        with self.assertRaises(ValueError):
            replace(x, x=y)

    def test_windows_and_past(self):
        p = market(n=6, weeks=105, first=START)
        cal = calendar(p, START, TEST)
        self.assertEqual(cal.days, 728)
        self.assertEqual(cal.names, p.names)
        self.assertEqual(cal.first, START)
        self.assertEqual(len(cal.x), WARM + 728)
        with self.assertRaises(ValueError):
            calendar(p, START - DAY, TEST)
        with self.assertRaises(ValueError):
            calendar(p, START + DAY, TEST)
        with self.assertRaises(ValueError):
            calendar(p, TEST, TEST)
        with self.assertRaises(ValueError):
            calendar(p, START, TEST + 14 * DAY)
        with self.assertRaises(ValueError):
            cohort(p)
