"""Counterfactuals must keep the same clock, trading costs and volume limits."""

import unittest

import numpy as np

from research_launch_day_source import DAY, origin
from research_launch_diagnostic_cases import isolated, moves, week_ci
from research_launch_universe_book import Book

T = origin("2025-08-01")
N = ("A-USDT",)


def market():
    return np.tile([100.0, 100.0, 100.0, 100.0, 1000.0, 100000.0], (DAY, 1))


def reference(x, t, hour):
    b = Book("impulse", "early", N, T, T + DAY)
    for j in range(DAY):
        if j == t:
            b.request(j + T, 0, 100.0, hour)
        b.advance(j + T, x[j : j + 1])
    return b


class Cases(unittest.TestCase):
    def test_prefix_bound_and_isolated_match_actual_small_wallet(self):
        for t in (0, 120, DAY - 14, DAY - 13, DAY - 12):
            x = market()
            x[t + 3 :] = [120.0, 120.0, 120.0, 120.0, 20.0, 2400.0]
            x[t + 10 :] = [60.0, 60.0, 60.0, 60.0, 100.0, 6000.0]
            b = reference(x, t, 1e5)
            r = isolated(x, t, 100.0, 1e5)
            self.assertAlmostEqual(r["pnl"], b.summary()["net"], places=8)
            self.assertEqual(r["status"], "closing" if t >= DAY - 12 else "bought")
            if b.deals:
                self.assertEqual(r["reason"], b.deals[0]["reason"])
            self.assertGreaterEqual(r["upper"], max(0.0, r["pnl"]))
            for h in [2000, 5000, 10000]:
                self.assertGreaterEqual(
                    r["upper"] + 1e-8, reference(x, t, h).summary()["net"]
                )

    def test_guard_low_reserve_or_limit_and_writeoff(self):
        x = market()
        self.assertEqual(isolated(x, 0, 100, 500)["status"], "reserve")
        x[0, 3] = 103.0
        self.assertEqual(isolated(x, 0, 100, 100000)["status"], "guard")
        x[0, 3] = 100.0
        x[1, :] = [110.0, 110.0, 110.0, 110.0, 1000.0, 110000.0]
        self.assertEqual(isolated(x, 0, 100, 100000)["status"], "limit")
        x = market()
        x[2:] = np.nan
        r = isolated(x, 0, 100.0, 1e5)
        self.assertEqual(r["pnl"], -r["spent"])
        self.assertEqual(r["reason"], "time")
        self.assertEqual(r["proceeds"], 0.0)

    def test_utc_crossings_are_not_backfilled_by_late_signals(self):
        x = market()
        x[:2, 4:] = 0
        x[3, :] = [110.0, 111.0, 110.0, 111.0, 10.0, 1110.0]
        x[4, :] = [140.0, 142.0, 140.0, 141.0, 10.0, 1410.0]
        t = T + 36
        rows = list(moves(t, N, x[:, None, :], ({0: t + 4}, {0: t + 5}, {0: t + 3})))
        self.assertEqual([p["level"] for p in rows], [10, 20, 40])
        self.assertEqual([p["tick"] - t for p in rows], [4, 5, 5])
        self.assertEqual(
            [(p["alert"], p["year"], p["reset"]) for p in rows],
            [(-1, -1, t + 3), (t + 4, -1, t + 3), (t + 4, -1, t + 3)],
        )
        self.assertEqual(rows[0]["first"], t + 2)
        x[100] = np.nan
        self.assertEqual(list(moves(t, N, x[:, None, :], ({}, {}, {}))), [])
        self.assertRaises(ValueError, list, moves(T, N, x[:, None, :], ({}, {}, {})))

    def test_resample_real_whole_weeks_and_include_last_day(self):
        self.assertEqual(week_ci([0.01] * 365), week_ci([0.01] * 365))
        lo, hi = week_ci([0.01] * 365)
        self.assertAlmostEqual(lo, 0.01)
        self.assertAlmostEqual(hi, 0.01)
        self.assertGreater(week_ci([0.0] * 364 + [1.0])[1], 0)
