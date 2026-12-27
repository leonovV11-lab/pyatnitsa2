"""Synthetic checks for the independent V11 decision and exit clocks."""

import unittest

import numpy as np

from research_launch_check_recovery import attempt, decision
from research_launch_panel import COLUMNS


def snapshot(n=1):
    features = np.zeros((n, len(COLUMNS)))
    for key, value in {
        "r4h": -0.03,
        "residual_4h": -0.025,
        "r1h": -0.005,
        "turnover_change": 0.3,
        "flow_change": 0.2,
        "r15m": 0.001,
        "flow_15m": 0.01,
    }.items():
        features[:, COLUMNS.index(key)] = value
    return features


class Selection(unittest.TestCase):
    def test_all_candidates_with_three_sort_keys(self):
        f = snapshot(6)
        f[:, COLUMNS.index("flow_change")] = [0.2, 0.1, 0.2, 0.1, 0.5, 0.9]
        f[-1, COLUMNS.index("r4h")] = 0
        f.setflags(write=False)
        symbols = ("Z", "B", "A", "C", "D", "F")
        turnover = np.array([50, 200, 50, 400, 10, 2000], dtype=np.uint64)
        self.assertEqual(decision(f, symbols, turnover), [4, 2, 0, 3, 1])
        self.assertEqual(decision(snapshot(0), (), np.empty(0)), [])

    def test_inclusive_percentages_and_strict_positive_changes(self):
        for name, bound, side in (
            ("r4h", -0.03, 1),
            ("residual_4h", -0.025, 1),
            ("r1h", -0.005, -1),
            ("r1h", 0.0075, 1),
        ):
            with self.subTest(field=name, bound=bound):
                f = snapshot(3)
                f[:, COLUMNS.index(name)] = [
                    bound,
                    bound + side * 1e-14,
                    bound + side * 2e-14,
                ]
                self.assertEqual(decision(f, ("A", "B", "C"), np.ones(3)), [0, 1])
        for name in ("turnover_change", "flow_change", "r15m", "flow_15m"):
            with self.subTest(field=name):
                f = snapshot(4)
                f[:, COLUMNS.index(name)] = [-1, 0, 1e-14, np.nextafter(1e-14, 1.0)]
                self.assertEqual(decision(f, ("A", "B", "C", "D"), np.ones(4)), [3])

    def test_malformed_panel(self):
        for f, names, turn in (
            (snapshot()[:, :-1], ("A",), np.ones(1)),
            (snapshot(), (), np.ones(1)),
            (snapshot(), ("A",), np.ones((1, 1))),
            (snapshot(), ("A",), np.array([np.nan])),
            (snapshot(2), ("A", "A"), np.ones(2)),
        ):
            with self.assertRaises(ValueError):
                decision(f, names, turn)


class Exit(unittest.TestCase):
    def setUp(self):
        self.x = np.full((300, 9), 100.0)

    def test_unfilled_is_zero_and_never_replaced(self):
        for col, value, reason in (
            (0, 100.5001, 1),
            (0, 99.4999, 1),
            (0, np.nan, 0),
            (4, 0, 0),
            (5, 0, 0),
            (6, 0, 0),
        ):
            with self.subTest(col=col, value=value):
                x = self.x.copy()
                x[1, col] = value
                self.assertEqual(
                    attempt(x, 100),
                    {
                        "entry": -1,
                        "exit": -1,
                        "in_price": 0.0,
                        "out_price": 0.0,
                        "why": reason,
                        "net": 0.0,
                    },
                )

    def test_first_fill_close_arms_and_sale_may_lose(self):
        x = self.x
        x[1, 3] = 101.5
        x[2, 3] = 100 * (1.002 * 1.0015) / (0.998 * 0.9985)
        x[3, 0] = 130
        x[4, 0] = 98
        x[5:] = np.nan
        x.setflags(write=False)
        self.assertEqual(
            attempt(x, 100),
            {
                "entry": 1,
                "exit": 4,
                "in_price": 100.0,
                "out_price": 98.0,
                "why": 7,
                "net": 98 * (0.998 * 0.9985) / (100 * (1.002 * 1.0015)) - 1,
            },
        )

    def test_paid_open_and_completed_closes_only(self):
        x = self.x
        x[0, 3] = 130
        x[:, 1] = 190
        x[1, 0] = 100.5
        x[1, 3] = 101.5
        x[289, 3] = 60
        self.assertEqual(attempt(x, 100)["why"], 4)
        x[5, 3] = 102.1
        x[6, 3] = 101.1
        got = attempt(x, 100)
        self.assertEqual((got["why"], got["exit"]), (7, 8))

    def test_protection_decimal_boundaries(self):
        x = self.x * 0.0007
        paid = x[1, 0]
        x[1, 3] = paid * (1.015 - 2e-14)
        self.assertEqual(attempt(x, paid)["why"], 4)
        x[1, 3] = paid * (1.015 - 1e-14)
        ratio = (1.002 * 1.0015) / (0.998 * 0.9985)
        x[2, 3] = paid * (ratio + 2e-14)
        x[3, 3] = paid * (ratio + 1e-14)
        self.assertEqual(attempt(x, paid)["exit"], 5)

    def test_priority_and_last_bar(self):
        x = self.x
        x[1, 3] = 103
        for close, why in ((np.nan, 5), (0, 5), (97.5, 2), (100, 3), (103 * 0.9875, 3)):
            x[2, 3] = close
            got = attempt(x, 100)
            self.assertEqual((got["why"], got["exit"]), (why, 4))
        x[1:288, 3] = 101.5
        got = attempt(x, 100)
        self.assertEqual((got["why"], got["exit"]), (7, 290))

    def test_stress_threshold_and_latency(self):
        x = self.x
        x[3, 3] = 101.5
        x[4, 3] = 101.1
        x[8, 0] = 99
        self.assertEqual(attempt(x, 100)["exit"], 7)
        got = attempt(x, 100, 3)
        self.assertEqual((got["entry"], got["exit"], got["why"]), (3, 8, 7))
        self.assertAlmostEqual(got["net"], 0.99 * 0.996 * 0.997 / (1.004 * 1.003) - 1)

    def test_last_allowed_sale_or_writeoff(self):
        for lag, due in ((1, 290), (3, 294)):
            x = self.x.copy()
            x[lag, 0] = 99.5
            x[due : due + 5, 4] = 0
            sold = attempt(x, 100, lag)
            self.assertEqual((sold["exit"], sold["why"]), (due + 5, 4))
            x[due + 5, 5] = 0
            lost = attempt(x, 100, lag)
            self.assertEqual(
                (lost["exit"], lost["why"], lost["net"], lost["out_price"]),
                (due + 6, 6, -1.0, 0.0),
            )

    def test_bad_clock_or_reference(self):
        for x, ref, lag in (
            (self.x[:-1], 100, 1),
            (self.x, 100, 2),
            (self.x, 0, 1),
            (self.x, np.nan, 3),
        ):
            with self.assertRaises(ValueError):
                attempt(x, ref, lag)
