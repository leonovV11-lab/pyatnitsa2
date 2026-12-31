"""Causal, blocked six-hour market cross-sections."""

from __future__ import annotations

import unittest

import numpy as np

from research_launch_strength_features import (
    HISTORY,
    STEP,
    packet,
    ranking,
    screen,
)

NAMES = tuple(
    sorted(["BTC-USDT", "AAA-USDT", "BBB-USDT"] + [f"C{k:02}-USDT" for k in range(30)])
)


def history(names=NAMES):
    n = len(names)
    h = np.zeros((HISTORY, n, 6))
    h[:, :, 0] = 100
    h[:, :, 1:] = [400000, 72, 150000, 1, 1]
    # AAA doubled in a single day, BBB compounded across several.
    for k in range(8):
        h[4 * k + 27, :, 0] = 100 * 1.01**k
        h[4 * k + 27, 0, 0] = 100 * (2 if k == 7 else 1)
        h[4 * k + 27, 1, 0] = 100 * 1.03**k
    return h


class Strength(unittest.TestCase):
    def test_mask_missing_not_absent_and_one_trade_ages_out(self):
        x = np.ones((STEP, 4, 6))
        x[1, 0] = np.nan
        x[-12:, 1, 4:] = 0
        x[-2, 2, 4:] = 0
        z = packet(x)
        self.assertFalse(np.isfinite(z[0, 1]))
        np.testing.assert_array_equal(z[1], [1, 60, 60, 0, 0, 0])
        np.testing.assert_array_equal(z[2], [1, 71, 71, 11, 0, 1])
        np.testing.assert_array_equal(z[3], [1, 72, 72, 12, 1, 1])
        self.assertRaises(ValueError, packet, x[:-1])
        self.assertRaises(ValueError, packet, x[:, :, :5])

    def test_best_day_exclusion_and_lexical_ranks(self):
        z, p, table = screen(NAMES, history())
        self.assertEqual(list(p["persistent"]), [1])
        self.assertEqual(p["raw"], [0, 1])
        self.assertEqual(p["liquid"], [0])
        self.assertEqual(p["btc"], [2])
        self.assertEqual([x["symbol"] for x in table], [*NAMES[:30]])
        self.assertEqual(int(z["liquid"].sum()), 33)
        self.assertAlmostEqual(table[1]["absolute"], 6 * np.log(1.03))
        self.assertAlmostEqual(table[1]["relative"], 6 * np.log(1.03 / 1.01))
        self.assertEqual(table[0]["absolute"], 0)
        self.assertEqual(table[1]["rank"], 1)
        self.assertEqual(table[0]["rank"], 0)

    def test_calendar_requires_eight_recent_closes_and_live_days(self):
        h = history()
        h[0, 0, 1] = np.nan
        h[27, 1, 5] = 0
        h[0:4, 2, 2] = 5
        h[-1, 3, 4] = 0
        h[-1, 4, 3] = 99999
        h[:, 5, 1] = 249999
        h[0:4, 6, 2] = 6
        h[-1, 6, 3] = 100000
        z, p, _ = screen(NAMES, h)
        self.assertFalse(z["full"][0])
        self.assertTrue(z["full"][1:].all())
        self.assertFalse(z["liquid"][:6].any())
        self.assertTrue(z["liquid"][6])
        self.assertEqual(p["persistent"], [])
        self.assertEqual(p["btc"], [])
        self.assertRaises(ValueError, screen, NAMES, h[1:])
        self.assertRaises(ValueError, screen, NAMES[::-1], h)

    def test_weak_market_small_group_and_zero_scores(self):
        h = history()
        h[-1, 2, 0] = 99
        _, p, _ = screen(NAMES, h)
        self.assertEqual(p["persistent"], [])
        self.assertEqual(p["ungated"], [1])
        self.assertEqual(p["raw"], [])
        self.assertEqual(p["liquid"], [])
        _, p, _ = screen(NAMES[:19], h[:, :19])
        self.assertEqual(p["ungated"], [])
        _, p, tab = screen(NAMES, np.full_like(h, np.nan))
        self.assertFalse(any(p.values()))
        self.assertEqual(tab, [])

    def test_distinct_best_days_and_no_future_data(self):
        x = np.ones((8, 3))
        x[1:, 0] = [2, 2, 2, 2, 2, 3, 3]
        x[1:, 1:] = np.tile(np.array([1.9, 1.9, 1.9, 1.9, 1.9, 1.9, 1.9])[:, None], 2)
        total, absolute, relative = ranking(x)
        self.assertAlmostEqual(total[0], np.log(3))
        self.assertAlmostEqual(absolute[0], np.log(1.5))
        self.assertAlmostEqual(relative[0], np.log(2 / 1.9))
        self.assertRaises(ValueError, ranking, x[:-1])
        x[2, 1] = 0
        self.assertRaises(ValueError, ranking, x)


if __name__ == "__main__":
    unittest.main()
