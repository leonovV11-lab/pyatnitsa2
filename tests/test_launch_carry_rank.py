"""V19 point-in-time strength and eligibility regression tests."""

import unittest

import numpy as np

from research_launch_carry_rank import HOURS, WINDOW, History, decide
from research_launch_day_source import origin

T = origin("2026-12-01")
NAMES = ("AAAUSDT", "BBBUSDT", "BTCUSDT", "ZZZUSDT")


def inputs(names=NAMES):
    c = np.tile(np.linspace(90.0, 100.0, WINDOW)[:, None], (1, len(names)))
    paid = np.full((24, len(names)), 30000.0)
    ok = np.ones(len(names), bool)
    return c, paid, ok


class Ranking(unittest.TestCase):
    def test_time_alignment_last_day_and_gates(self):
        c, p, a = inputs()
        c[-1, 0] = 200.0
        b = decide(T, NAMES, c, p, a)
        self.assertEqual(b.targets.tolist(), [1, 2, 3, 0])
        self.assertAlmostEqual(b.week[0], c[-25, 0] / c[-193, 0] - 1)
        self.assertAlmostEqual(b.month[0], c[-25, 0] / c[-697, 0] - 1)
        self.assertAlmostEqual(b.btc, c[-1, 2] / c[-673, 2] - 1)
        self.assertEqual(b.price[0], 200)
        self.assertAlmostEqual(
            b.vol[0], np.std(np.diff(np.log(c[-169:, 0]))) * np.sqrt(24)
        )
        self.assertGreater(b.score[1], b.score[0])
        c[-1, 2] = 70
        self.assertEqual(decide(T, NAMES, c, p, a).targets.size, 0)

    def test_exact_turnover_and_one_satoshi_below(self):
        history = History(NAMES)
        bar = np.ones((HOURS, 4, 9))
        for i in range(WINDOW):
            bar[:, :, 3] = 10 + i / 20
            bar[:, :, 5] = 1000.0
            bar[-1, :, 5] = 12899.08 if i == WINDOW - 1 else 9700.04
            if i == WINDOW - 1:
                bar[-1, 1, 5] -= 1e-8
                bar[:, 2:4, 5] = 1660.01
                bar[-1, 2:4, 5] = 1739.89
                bar[-1, 3, 5] -= 1e-8
            if i == WINDOW - 2:
                bar[:, 2:, 5] = 3000.0
            history.observe(T - (WINDOW - i) * HOURS, bar)
        b = history.snapshot(T)
        self.assertEqual(b.index.tolist(), [0, 2])

    def test_screened_coverage_removes_ambiguous_listings_before_breadth(self):
        from research_launch_carry_rank import screened

        names = tuple(
            sorted(
                (
                    "ARBUSDT",
                    "BNBUSDT",
                    "BTCUSDT",
                    "SHIBUSDT",
                    "KORUBUSDT",
                    "KGSTUSDT",
                    "UUSDT",
                    "PAXGUSDT",
                    "USDSBUSDT",
                )
            )
        )
        c, p, a = inputs(names)
        b = decide(T, names, c, p, a)
        narrow = screened(b)
        self.assertEqual(
            {names[i] for i in narrow.index},
            {"ARBUSDT", "BNBUSDT", "BTCUSDT", "SHIBUSDT"},
        )
        self.assertEqual(narrow.index.tolist(), narrow.targets.tolist())
        self.assertEqual(len(b.index), len(names))

    def test_sparse_history_and_odd_breadth(self):
        c, p, a = inputs()
        p[-8, -1] = np.nan
        c[-193, 0:2] = 120.0
        b = decide(T, NAMES, c, p, a)
        self.assertEqual(b.index.tolist(), [0, 1, 2])
        self.assertFalse(b.open)
        self.assertAlmostEqual(b.breadth, 1 / 3)
        c[-193, 0] = 91.0
        self.assertTrue(decide(T, NAMES, c, p, a).open)
        c[30:64, 0] = np.nan
        self.assertIn(0, decide(T, NAMES, c, p, a).index)
        c[64, 0] = np.nan
        self.assertNotIn(0, decide(T, NAMES, c, p, a).index)
        c[30:67, 0] = 90.0
        c[-697, 1] = np.nan
        self.assertNotIn(1, decide(T, NAMES, c, p, a).index)

    def test_flat_market_ties_unsupported_and_illiquid(self):
        names = tuple(sorted(NAMES + ("USDCUSDT", "UPUSDT")))
        c, p, a = inputs(names)
        p[-1, 0] = 19999.0
        a[1] = False
        c[-169:, 2] = 100.0
        b = decide(T, names, c, p, a)
        self.assertEqual(b.index.tolist(), [2, 3, 5])
        self.assertEqual(b.vol[2], 0.0)
        self.assertEqual(b.liquid.tolist(), [2, 3, 5])
        self.assertRaises(ValueError, decide, T + 1, names, c, p, a)
        self.assertRaises(ValueError, decide, T, names[::-1], c, p, a)

    def test_closed_hour_only_no_retroactive_change(self):
        hist = History(NAMES)
        u = T - WINDOW * HOURS
        hour = np.ones((12, 4, 9))
        hour[:, :, 5] = 4000.0
        with self.assertRaises(ValueError):
            hist.snapshot(T)
        for h in range(WINDOW):
            hour[:, :, 3] = 100 + h / 20
            hist.observe(u + h * HOURS, hour)
        b = hist.snapshot(T)
        targets = b.targets.copy()
        before = b.price.copy()
        with self.assertRaises(ValueError):
            hist.observe(T + 12, hour)
        hour[:, :, 3] = 0.3
        hour[2, 0, :] = np.nan
        hour[-1, 1, 6] = 0.0
        hist.observe(T, hour)
        self.assertEqual(b.price.tolist(), before.tolist())
        self.assertEqual(b.targets.tolist(), targets.tolist())
        self.assertEqual(hist.snapshot(T + 12).index.tolist(), [2, 3])
        self.assertRaises(ValueError, hist.snapshot, T)

    def test_volatile_names_are_not_ranked_ahead_only_by_price(self):
        c, p, a = inputs()
        c[-15:-1:2, 1] *= 1.3
        b = decide(T, NAMES, c, p, a)
        self.assertEqual(b.targets.tolist(), [0, 2, 3, 1])
        self.assertEqual(b.liquid.tolist(), [0, 1, 2, 3])
