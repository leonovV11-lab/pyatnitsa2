"""Point-in-time checks on the hourly, cross-sectional attention rule."""

import unittest
from pathlib import Path

import numpy as np

from research_launch_universe_features import (
    AFTER,
    DAY,
    FIRST,
    HOUR,
    LOOKBACK,
    OBSERVED,
    START,
    STOP,
    Tile,
    hours,
    range_for,
    screen,
    tiles,
)


def sample():
    names = tuple([f"A{i:02d}-USDT" for i in range(20)] + ["BTC-USDT"])
    a = np.tile([100.0, 101.0, 99.0, 100.0, 50.0, 5000.0], (LOOKBACK, len(names), 1))
    a[-12:, :, 3] = 101.0
    a[-12:, :, 5] = 5050.0
    a[-12:, 1:3, 4:6] *= 5
    return names, a


class Breadth(unittest.TestCase):
    def test_peak_without_price_lead(self):
        names, raw = sample()
        x, cut = screen(START, names, hours(raw))
        self.assertEqual(
            (cut["liquid"], cut["rising"], cut["broad"], cut["leader"]), (21, 21, 1, 1)
        )
        self.assertEqual(x["group"].tolist()[1:3], [31, 15])
        self.assertEqual(x["asset"].tolist(), list(range(21)))
        self.assertAlmostEqual(x["ratio"][1], 5.05)
        self.assertAlmostEqual(x["r6"][1], 0.01)
        self.assertAlmostEqual(x["r24"][1], 0.01)
        self.assertAlmostEqual(x["hour"][1], 303000)
        self.assertAlmostEqual(x["limit"][1], 303.0)
        self.assertNotIn("net", x)
        self.assertTrue(0 <= cut["placebo"] < 21)
        self.assertEqual(screen(START, names, hours(raw))[1], cut)

    def test_ahead_of_market_too_late_and_btc_risk_filter(self):
        names, a = sample()
        a[-12:, 1, 1] = 110.0
        a[-12:, 1, 3] = 110.0
        a[-12:, 1, 5] = 27500.0
        _, cut = screen(START, names, hours(a))
        self.assertEqual(cut["leader"], 2)
        a[-1, -1, 3] = 100.0
        _, cut = screen(START, names, hours(a))
        self.assertEqual((cut["broad"], cut["leader"]), (0, -1))
        a[-1, -1, 3] = 101.0
        a[-12:, 2, 3] = 99.0
        self.assertEqual(screen(START, names, hours(a))[1]["leader"], -1)

    def test_no_inactive_quotes_or_missing_history(self):
        names, a = sample()
        a[0, 0] = np.nan
        a[-1, 1, 4:6] = 0
        a[-12:-9, 2, 4:6] = 0
        a[-12:-10, 3, 4:6] = 0
        a[-12:, 4, 4:6] *= 0.02
        a[:-12, 5, 4:6] = 0
        q, cut = screen(START, names, hours(a))
        self.assertEqual(q["asset"][:2].tolist(), [3, 6])
        self.assertEqual(cut["leader"], -1)
        self.assertEqual(cut["broad"], 0)
        q, empty = screen(START, names, hours(np.full_like(a, np.nan)))
        self.assertEqual(
            (empty["liquid"], empty["placebo"], len(q["price"])), (0, -1, 0)
        )
        self.assertRaises(ValueError, hours, a[:-1])
        self.assertRaises(ValueError, screen, START, names, hours(a)[1:])

    def test_history_and_execution_clock_only_meet_at_decision(self):
        names, a = sample()
        b = np.concatenate((a, np.full((AFTER + HOUR, len(names), 6), 998.0)))
        tile = Tile(START, START + HOUR, names, b)
        q, c = tile.decision(START)
        self.assertEqual(c["leader"], 1)
        self.assertTrue((q["price"] == 101.0).all())
        self.assertTrue((tile.forward(START, AFTER) == 998.0).all())
        self.assertRaises(ValueError, tile.decision, START + HOUR)
        self.assertRaises(ValueError, tile.decision, START + 1)
        self.assertEqual(START - FIRST, 30 * DAY)
        self.assertEqual(STOP - START, 365 * DAY)
        self.assertEqual(START - OBSERVED, 528 * HOUR)
        self.assertGreaterEqual(OBSERVED - FIRST, LOOKBACK)
        self.assertEqual(AFTER, 25 * HOUR)
        self.assertEqual(range_for(FIRST), ("2025-06-01", 60))
        self.assertEqual(range_for(STOP - 1), ("2026-07-01", 59))
        self.assertRaises(ValueError, range_for, STOP)
        self.assertRaises(ValueError, range_for, FIRST - 1)
        self.assertRaises(ValueError, lambda: list(tiles(Path("."), {}, FIRST, STOP)))
